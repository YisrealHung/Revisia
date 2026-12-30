// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// How the IMU enters tracking and mapping ([C] Sec. V). With an RGB-D camera the scale is known and
// stays fixed at 1, as the paper does for stereo.
#include <algorithm>
#include <cstdio>

#include "system.hpp"
namespace revisia {
void System::enableImu(const ImuCalib& c) { imuOn_ = true; imu_ = c; }
void System::addImu(double ts, const Vec3& g, const Vec3& a) { imuBuf_.push_back({ts, g, a}); }

// Integrates from t0 to t1 with the mean of neighbouring samples, cut at the interval's ends.
void System::integrate(double t0, double t1, Preintegrated& p) {
  const auto at = [&](size_t i, double t) {
    const auto &x = imuBuf_[i], &y = imuBuf_[i + 1];
    const double w = std::clamp((t - x.ts) / (y.ts - x.ts), 0.0, 1.0);
    return ImuSample{t, x.g + w * (y.g - x.g), x.a + w * (y.a - x.a)};
  };
  double end = t0;
  for (size_t i = 0; i + 1 < imuBuf_.size(); ++i) {
    const double a = std::max(t0, imuBuf_[i].ts), b = std::min(t1, imuBuf_[i + 1].ts);
    if (b <= a) continue;
    const auto x = at(i, a), y = at(i, b);
    p.add(0.5 * (x.g + y.g), 0.5 * (x.a + y.a), b - a);
    end = b;
  }
  // The last sample may be slightly older than the frame: hold it.
  if (end < t1 && !imuBuf_.empty() && t1 - end < 0.02) p.add(imuBuf_.back().g, imuBuf_.back().a, t1 - end);
}

void System::prepareImu(Frame& f) {
  sinceFrame_ = Preintegrated(last_.body.b, imu_.noise);
  integrate(last_.ts, f.ts, sinceFrame_);
  if (sinceKf_)
    for (auto& s : sinceFrame_.samples) sinceKf_->add(s.gyro, s.accel, s.dt);
  while (imuBuf_.size() > 2 && imuBuf_[1].ts < f.ts) imuBuf_.pop_front();
}

bool System::predictPose(Frame& f, SE3& T) {
  SE3 out;
  BodyState b;
  if (last_.hasBody) predict(sinceFrame_, atlas.active->gravity, imu_, last_.Tcw, last_.body, out, b);
  else if (lastKf_ && lastKf_->hasBody && !lastKf_->bad && sinceKf_) predict(*sinceKf_, atlas.active->gravity, imu_, lastKf_->Tcw, lastKf_->body, out, b);
  else return false;
  T = out;
  f.body = b;
  f.hasBody = true;
  return true;
}

// Visual pose without an initialised IMU; otherwise the two-frame problem. When the map changed since
// the last frame, the frame is tied to the last keyframe instead, as in the scheme [C] adopts.
int System::optimizeFrame(Frame& f) {
  if (!imuReady()) return optimizePose(f, f.Tcw, f.outlier, cams_, cfg_);
  const SE3 start = f.Tcw;
  const long epoch = mapEpoch_;
  int n = -1;
  if (last_.hasBody && prior_.valid && priorEpoch_ == epoch && sinceFrame_.dt > 0) {
    SE3 T1 = last_.Tcw;
    BodyState s1 = last_.body, s2 = f.body;
    if (!f.hasBody) s2 = s1;
    n = optimizeInertialPose(f, f.Tcw, s2, T1, s1, sinceFrame_, prior_, atlas.active->gravity, imu_, f.outlier, cams_, cfg_);
    f.body = s2;
  } else if (lastKf_->hasBody && !lastKf_->bad && lastKf_->map == atlas.active && sinceKf_ && sinceKf_->dt > 0) {
    SE3 T1 = lastKf_->Tcw;
    BodyState s1 = lastKf_->body, s2 = f.hasBody ? f.body : s1;
    prior_.valid = false;
    n = optimizeInertialPose(f, f.Tcw, s2, T1, s1, *sinceKf_, prior_, atlas.active->gravity, imu_, f.outlier, cams_, cfg_);
    f.body = s2;
  }
  if (n < 0 || !f.Tcw.t.allFinite() || !f.body.v.allFinite()) {
    f.Tcw = start;
    f.hasBody = prior_.valid = false;
    return optimizePose(f, f.Tcw, f.outlier, cams_, cfg_);
  }
  f.hasBody = true;
  priorEpoch_ = epoch;
  return n;
}

// Short-term lost: project the points around the last keyframe at the predicted pose and search a
// large window ([C] Sec. V-D).
bool System::recoverWithImu(Frame& f) {
  std::fill(f.mps.begin(), f.mps.end(), nullptr);
  if (lastKf_->bad || !predictPose(f, f.Tcw)) return false;
  std::vector<MapPoint*> pts;
  std::unordered_set<MapPoint*> have;
  // The whole map: the camera may have turned to a place mapped long ago.
  for (auto* k : atlas.active->kfs)
    for (auto* p : k->mps)
      if (p && !p->bad && have.insert(p).second) pts.push_back(p);
  const auto m = searchProjected(f, f.Tcw, pts, cams_, cfg_, {4 * cfg_.motionRadius, cfg_.hammingGuided, cfg_.ratioGuided, true});
  int n = 0;
  for (size_t i = 0; i < m.size(); ++i)
    if (m[i] >= 0) f.mps[m[i]] = pts[i], ++n;
  if (n < cfg_.minInertialInliers) return false;
  if (optimizePose(f, f.Tcw, f.outlier, cams_, cfg_) < cfg_.minInertialInliers) return false;
  dropOutliers(f);
  prior_.valid = false;
  f.hasBody = false;
  if (!trackLocalMap(f)) return false;
  return true;
}

void System::linkImu(KeyFrame* k, Frame& f) {
  if (sinceKf_ && lastKf_ && !lastKf_->bad && lastKf_->map == k->map && sinceKf_->dt > 0) {
    k->prevKf = lastKf_;
    lastKf_->nextKf = k;
    k->pre = std::move(sinceKf_);
  }
  if (f.hasBody) k->body = f.body, k->hasBody = true;
  sinceKf_ = std::make_unique<Preintegrated>(f.body.b, imu_.noise);
}

namespace {
std::vector<KeyFrame*> chainBack(KeyFrame* k, size_t n) {
  std::vector<KeyFrame*> c{k};
  while (c.size() < n && c.back()->prevKf && c.back()->pre && c.back()->prevKf->map == k->map && !c.back()->prevKf->bad)
    c.push_back(c.back()->prevKf);
  std::reverse(c.begin(), c.end());
  return c;
}
}  // namespace

void System::imuMapping(KeyFrame* k) {
  std::vector<KeyFrame*> chain;
  std::vector<SE3> Twb;
  std::vector<Preintegrated> pre;
  Map* m;
  int stage;
  bool init = false, refine = false;
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    if (k->bad) return;
    m = k->map;
    stage = m->imuStage;
    chain = chainBack(k, 200);
    const double age = k->ts - m->imuTime;
    if (!stage) init = chain.size() >= 10 && k->ts - chain.front()->ts >= 2.0;  // [C] 10 keyframes, 2 s
    else refine = k->ts - m->imuRefined >= 10 && m->kfs.size() <= 100 && age <= 75;  // [C]
    if (init || refine)
      for (size_t i = 0; i < chain.size(); ++i) {
        Twb.push_back(chain[i]->Tcw.inverse() * imu_.Tbc.inverse());
        if (i) pre.push_back(*chain[i]->pre);
      }
  }
  if (init || refine) {
    const auto e = inertialOnly(Twb, pre, true, refine ? &chain.back()->body.b : nullptr);
    if (init && (!e.ok || e.bias.g.norm() > 0.2 || e.bias.a.norm() > 1.5)) return;  // [own] try again later
    Atlas::Lock lk(atlas, __func__, __LINE__);
    if (e.ok) {
      m->gravity = e.Rwg * Vec3(0, 0, -kGravity);
      m->imuRefined = k->ts;
      if (init) {
        for (size_t i = 0; i < chain.size(); ++i) {
          chain[i]->body = {e.v[i], e.bias};
          chain[i]->hasBody = true;
          if (chain[i]->pre) chain[i]->pre->reintegrate(e.bias);
        }
        for (KeyFrame *a = k, *b = k->nextKf; b && b->pre && !b->bad; a = b, b = b->nextKf) {  // still queued
          SE3 T;
          b->pre->reintegrate(e.bias);
          predict(*b->pre, m->gravity, imu_, a->Tcw, a->body, T, b->body);
          b->hasBody = true;
        }
      }
    }
  }
  if (init) {
    inertialBA(chain, true, 10, nullptr);  // step 3
    Atlas::Lock lk(atlas, __func__, __LINE__);
    if (sinceKf_) sinceKf_->reintegrate(lastKf_->body.b);
    m->imuStage = 1;
    m->imuTime = m->imuRefined = k->ts;
    char s[160];
    std::snprintf(s, sizeof s, "IMU initialised from %zu keyframes: gyro bias %.4f %.4f %.4f, accel bias %.3f %.3f %.3f", chain.size(),
                  k->body.b.g.x(), k->body.b.g.y(), k->body.b.g.z(), k->body.b.a.x(), k->body.b.a.y(), k->body.b.a.z());
    event(s);
    return;
  }
  if (!stage) return;
  const double age = k->ts - m->imuTime;
  if ((stage == 1 && age >= 5) || (stage == 2 && age >= 15)) {  // [C]
    std::vector<KeyFrame*> all;
    {
      Atlas::Lock lk(atlas, __func__, __LINE__);
      all.assign(m->kfs.begin(), m->kfs.end());
    }
    if (int(all.size()) <= cfg_.maxInertialFullBA) inertialBA(all, true, 10, nullptr);
    Atlas::Lock lk(atlas, __func__, __LINE__);
    m->imuStage = stage + 1;
    event("inertial BA, stage " + std::to_string(stage + 1));
  } else if (queueEmpty()) {
    inertialBA(chainBack(k, 10), false, 8, &stopBA_);
  }
}

// [C] eq. 4. A window keeps the keyframe before it and all outside observers fixed; the whole map
// keeps its root pose fixed.
bool System::inertialBA(const std::vector<KeyFrame*>& chain, bool wholeMap, int iterations, const std::atomic<bool>* stop) {
  BAProblem p;
  InertialProblem q;
  std::deque<Preintegrated> pres;  // copies: tracking may cull or extend the originals
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    std::vector<KeyFrame*> opt, fix;
    KeyFrame* before = !wholeMap && chain.front()->prevKf && chain.front()->pre && !chain.front()->prevKf->bad ? chain.front()->prevKf : nullptr;
    if (before && before->hasBody) fix.push_back(before);
    for (auto* k : chain) {
      if (k->bad || !k->processed) continue;
      if (k == k->map->root || (!wholeMap && fix.empty() && opt.empty())) fix.push_back(k);
      else opt.push_back(k);
    }
    if (opt.empty()) return false;
    p.build(opt, fix, cfg_, wholeMap ? std::function<bool(KeyFrame*)>() : [](KeyFrame*) { return true; });
    q.gravity = chain.back()->map->gravity;
    q.calib = imu_;
    std::unordered_map<KeyFrame*, int> idx;
    for (size_t i = 0; i < p.kfs.size(); ++i) idx[p.kfs[i]] = int(i);
    q.state.assign(p.kfs.size(), -1);
    const std::unordered_set<KeyFrame*> in(chain.begin(), chain.end());
    for (size_t i = 0; i < p.kfs.size(); ++i) {
      KeyFrame* k = p.kfs[i];
      if (!k->hasBody || (!in.count(k) && k != before)) continue;
      q.state[i] = int(q.states.size());
      q.states.push_back(k->body);
      q.fixed.push_back(k == before);
    }
    for (size_t i = 0; i < p.kfs.size(); ++i) {
      KeyFrame* k = p.kfs[i];
      if (!k->pre || !k->prevKf || q.state[i] < 0) continue;
      auto it = idx.find(k->prevKf);
      if (it == idx.end() || q.state[it->second] < 0) continue;
      pres.push_back(*k->pre);
      q.edges.push_back({it->second, int(i), &pres.back()});
    }
  }
  auto r = solveInertialBA(p, q, cams_, iterations / 2, true, stop);
  if (r.aborted && wholeMap) return false;
  markOutliers(p, cams_);
  if (!r.aborted) {
    r = solveInertialBA(p, q, cams_, iterations, false, stop);
    markOutliers(p, cams_);
  }
  if (wholeMap && r.aborted) return false;
  // The full BA after a loop runs in its own thread and must not meet local mapping halfway.
  std::unique_lock<std::mutex> mm(atlas.mappingMutex, std::defer_lock);
  if (stop == &stopGlobal_ && !cfg_.synchronous) mm.lock();
  Atlas::Lock lk(atlas, __func__, __LINE__);
  if (stop && wholeMap && *stop) return false;
  if (wholeMap) {
    std::unordered_map<KeyFrame*, SE3> T;
    std::unordered_map<MapPoint*, Vec3> X;
    for (size_t i = 0; i < p.kfs.size(); ++i)
      if (!p.kfs[i]->bad) T[p.kfs[i]] = p.T[i];
    for (size_t i = 0; i < p.pts.size(); ++i) X[p.pts[i]] = p.X[i];
    atlas.applyCorrection(chain.back()->map, T, X);
  } else applyBA(p, true);
  for (size_t i = 0; i < p.kfs.size(); ++i)
    if (q.state[i] >= 0 && !q.fixed[q.state[i]] && !p.kfs[i]->bad) p.kfs[i]->body = q.states[q.state[i]];
  for (auto* k : p.kfs)  // integrate again where the bias has moved away from the linearisation point
    if (k->pre && k->prevKf && k->prevKf->hasBody &&
        ((k->pre->bias.g - k->prevKf->body.b.g).norm() > 0.005 || (k->pre->bias.a - k->prevKf->body.b.a).norm() > 0.05))
      k->pre->reintegrate(k->prevKf->body.b);
  ++mapEpoch_;
  ++stats.inertialBA;
  return true;
}
}  // namespace revisia
