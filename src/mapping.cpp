// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// Local mapping, [A] Sec. VI and [B] Sec. III-C.
#include <algorithm>
#include <chrono>

#include "system.hpp"
namespace revisia {
namespace {
double nowMs() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

bool System::queueEmpty() { std::lock_guard<std::mutex> q(mapQm_); return mapQueue_.empty(); }

void System::mappingLoop() {
  while (true) {
    KeyFrame* k;
    {
      std::unique_lock<std::mutex> q(mapQm_);
      mapCv_.wait(q, [&] { return quit_ || !mapQueue_.empty(); });
      if (mapQueue_.empty()) return;
      k = mapQueue_.front();
      mapQueue_.pop_front();
      mapBusy_ = true;
      stopBA_ = false;
    }
    mapKeyFrame(k);
    { std::lock_guard<std::mutex> q(loopQm_); loopQueue_.push_back(k); }
    loopCv_.notify_one();
    { std::lock_guard<std::mutex> q(mapQm_); mapBusy_ = false; }
    mapCv_.notify_all();
  }
}

void System::mapKeyFrame(KeyFrame* k) {
  const double t0 = nowMs();
  std::lock_guard<std::mutex> mm(atlas.mappingMutex);
  BowVector bow;
  FeatureVector fv;
  voc_.transform(k->desc, bow, fv);  // descriptors never change: no lock needed
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    if (k->bad) return;
    k->bow = std::move(bow);
    k->fv = std::move(fv);
    atlas.updateConnections(k);
    k->processed = true;
    for (auto* p : k->mps)
      if (p && !p->bad) {
        if (p->firstKf == k->id) recent_.push_back({p, k->id});
        atlas.refreshPoint(p);
      }
    cullRecentPoints(k);
  }
  triangulate(k);
  if (queueEmpty()) fuseNeighbors(k);
  if (queueEmpty()) {
    if (!imuOn_ || !k->map->imuStage) localBA(k);
    cullKeyFrames(k);
  }
  if (imuOn_) imuMapping(k);
  ++mapEpoch_;
  stats.mapMs += nowMs() - t0;
}

void System::cullRecentPoints(KeyFrame* k) {  // [A] Sec. VI-B
  std::vector<std::pair<MapPoint*, long>> keep;
  for (auto& [p, born] : recent_) {
    if (p->bad) continue;
    const long age = k->id - born;
    // [own] A point measured with depth is fixed by one view, so a second one confirms it.
    auto it = p->obs.find(p->ref);
    const bool depth = it != p->obs.end() && p->ref->uR[it->second] >= 0;
    const int need = depth ? 2 : 3;
    if (p->found < 0.25 * p->visible) atlas.erasePoint(p);
    else if (age >= 2 && int(p->obs.size()) < need) atlas.erasePoint(p);
    else if (age < 3) keep.push_back({p, born});
  }
  recent_.swap(keep);
}

void System::triangulate(KeyFrame* k) {  // [A] Sec. VI-C
  std::vector<KeyFrame*> nb;
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    nb = k->bestCovis(size_t(cfg_.triangulateNeighbors));
  }
  const auto free = [](const KeyFrame* f) { return [f](int i) { return !f->mps[i] || f->mps[i]->bad; }; };
  for (size_t n = 0; n < nb.size(); ++n) {
    if (n && !queueEmpty()) return;
    Atlas::Lock lk(atlas, __func__, __LINE__);  // per neighbour, so that tracking can get in between
    KeyFrame* o = nb[n];
    if (o->bad || !o->processed) continue;
    const SE3 Tok = o->Tcw * k->Tcw.inverse();  // k camera -> o camera
    if (Tok.t.norm() < cam_.baseline) continue;  // [own] shorter than the depth baseline
    const Mat3 E = skew(Tok.t) * Tok.q.toRotationMatrix();
    const auto sigma2 = [&](const cv::KeyPoint& kp) { return std::pow(cfg_.scale, 2.0 * kp.octave); };
    const auto epipolar = [&](int i, int j) {
      const Vec3 l = E * cam_.ray(k->kps[i].pt.x, k->kps[i].pt.y);
      const Vec3 b = cam_.ray(o->kps[j].pt.x, o->kps[j].pt.y);
      const double den = std::pow(l.x() / cam_.fx, 2) + std::pow(l.y() / cam_.fy, 2);
      return den > 0 && std::pow(b.dot(l), 2) / den < kChi1 * sigma2(o->kps[j]);
    };
    const auto m = searchByBow(*k, *o, free(k), free(o), cfg_.hammingStrict, 0.9f, epipolar);
    const SE3 Twk = k->Tcw.inverse(), Two = o->Tcw.inverse();
    for (auto& [i, j] : m) {
      const Vec3 a = cam_.ray(k->kps[i].pt.x, k->kps[i].pt.y), b = cam_.ray(o->kps[j].pt.x, o->kps[j].pt.y);
      const double c = (Twk.q * a).normalized().dot((Two.q * b).normalized());
      Vec3 X;
      if (c < 0.9998) {  // [own] at least 1.15 degrees of parallax
        Eigen::Matrix4d A;
        Eigen::Matrix<double, 3, 4> P1, P2;
        P1 << k->Tcw.q.toRotationMatrix(), k->Tcw.t;
        P2 << o->Tcw.q.toRotationMatrix(), o->Tcw.t;
        A.row(0) = a.x() * P1.row(2) - P1.row(0);
        A.row(1) = a.y() * P1.row(2) - P1.row(1);
        A.row(2) = b.x() * P2.row(2) - P2.row(0);
        A.row(3) = b.y() * P2.row(2) - P2.row(1);
        const Eigen::Vector4d h = Eigen::JacobiSVD<Eigen::Matrix4d>(A, Eigen::ComputeFullV).matrixV().col(3);
        if (std::abs(h[3]) < 1e-12) continue;
        X = h.head<3>() / h[3];
      } else if (k->depth[i] > 0) X = Twk * k->unproject(cam_, i);  // far point, now seen twice
      else if (o->depth[j] > 0) X = Two * o->unproject(cam_, j);
      else continue;
      const auto good = [&](const KeyFrame* f, int q) {
        const Vec3 pc = f->Tcw * X;
        if (pc.z() < 0.05) return false;
        Vec3 r = Vec3(f->kps[q].pt.x, f->kps[q].pt.y, f->uR[q]) - cam_.project(pc);
        if (f->uR[q] < 0) r.z() = 0;
        return r.squaredNorm() < (f->uR[q] < 0 ? kChi2 : kChi3) * sigma2(f->kps[q]);
      };
      if (!good(k, i) || !good(o, j)) continue;
      // The change of distance must agree with the change of scale level.
      const double rd = (X - Two.t).norm() / (X - Twk.t).norm();
      const double rs = std::pow(cfg_.scale, k->kps[i].octave - o->kps[j].octave);
      const double lim = 1.5 * cfg_.scale;  // [own]
      if (rd * lim < rs || rd > rs * lim) continue;
      MapPoint* p = atlas.createPoint(X, k, i);
      atlas.observe(p, o, j);
      atlas.refreshPoint(p);
      recent_.push_back({p, k->id});
    }
  }
}

int System::fuse(KeyFrame* k, const std::vector<MapPoint*>& pts, float radius, bool keepGiven) {
  std::vector<MapPoint*> todo;
  for (auto* p : pts)
    if (p && !p->bad && !p->obs.count(k)) todo.push_back(p);
  const auto m = searchProjected(*k, k->Tcw, todo, cam_, cfg_, {radius, cfg_.hammingStrict, 1.f, false});
  int n = 0;
  for (size_t i = 0; i < m.size(); ++i) {
    if (m[i] < 0 || todo[i]->bad) continue;
    MapPoint* have = k->mps[m[i]];
    if (have && !have->bad) {
      if (have == todo[i]) continue;
      if (keepGiven || todo[i]->obs.size() > have->obs.size()) atlas.replacePoint(have, todo[i]);
      else atlas.replacePoint(todo[i], have);
    } else {
      atlas.observe(todo[i], k, m[i]);
      atlas.refreshPoint(todo[i]);
    }
    ++n;
  }
  return n;
}

void System::fuseNeighbors(KeyFrame* k) {
  std::vector<KeyFrame*> nb;
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    nb = k->bestCovis(size_t(cfg_.triangulateNeighbors));
  }
  std::unordered_set<MapPoint*> theirs;
  for (auto* o : nb) {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    if (o->bad) continue;
    fuse(o, k->mps, 3, false);
    for (auto* p : o->mps)
      if (p && !p->bad) theirs.insert(p);
  }
  Atlas::Lock lk(atlas, __func__, __LINE__);
  std::vector<MapPoint*> v(theirs.begin(), theirs.end());
  std::sort(v.begin(), v.end(), [](auto* a, auto* b) { return a->id < b->id; });
  fuse(k, v, 3, false);
  atlas.updateConnections(k);
}

void System::localBA(KeyFrame* k) {  // [A] Sec. VI-D, [B] eq. 4
  BAProblem p;
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    std::vector<KeyFrame*> opt{k}, fix;
    for (auto* o : k->bestCovis(size_t(cfg_.baMaxKeyFrames) - 1)) opt.push_back(o);
    KeyFrame* root = k->map->root;
    auto it = std::find(opt.begin(), opt.end(), root);
    if (it != opt.end()) opt.erase(it), fix.push_back(root);
    if (opt.empty()) return;
    p.build(opt, fix, cfg_, [](KeyFrame*) { return true; });
    if (std::find(p.fixed.begin(), p.fixed.end(), 1) == p.fixed.end()) {
      size_t oldest = 0;
      for (size_t i = 1; i < p.kfs.size(); ++i)
        if (p.kfs[i]->id < p.kfs[oldest]->id) oldest = i;
      p.fixed[oldest] = 1;
    }
  }
  const double t0 = nowMs();
  auto r = solveBA(p, cam_, 5, true, &stopBA_);
  markOutliers(p, cam_);
  if (!r.aborted) {
    r = solveBA(p, cam_, 10, false, &stopBA_);
    markOutliers(p, cam_);
  }
  const double ms = nowMs() - t0;
  ++stats.localBA;
  stats.localBAAborted += r.aborted;
  stats.localBAms += ms;
  stats.localBAmsMax = std::max(stats.localBAmsMax, ms);
  Atlas::Lock lk(atlas, __func__, __LINE__);
  applyBA(p, true);
}

void System::applyBA(BAProblem& p, bool eraseOutliers) {
  for (size_t i = 0; i < p.kfs.size(); ++i)
    if (!p.fixed[i] && !p.kfs[i]->bad) p.kfs[i]->setPose(p.T[i]);
  if (eraseOutliers)
    for (auto& o : p.obs)
      if (o.out && !p.pts[o.p]->bad && p.pts[o.p]->obs.count(p.kfs[o.k])) atlas.unobserve(p.pts[o.p], p.kfs[o.k]);
  for (size_t i = 0; i < p.pts.size(); ++i) {
    if (p.pts[i]->bad) continue;
    p.pts[i]->pos = p.X[i];
    atlas.refreshNormal(p.pts[i]);
  }
}

void System::cullKeyFrames(KeyFrame* k) {  // [A] Sec. VI-E
  std::vector<KeyFrame*> near;
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    near = k->bestCovis();
  }
  for (auto* c : near) {
    Atlas::Lock lk(atlas, __func__, __LINE__);  // one at a time, so that tracking can get in between
    if (c->bad || c == c->map->root || !c->processed) continue;
    int total = 0, redundant = 0;
    for (size_t i = 0; i < c->mps.size(); ++i) {
      const MapPoint* p = c->mps[i];
      if (!p || p->bad) continue;
      ++total;
      int others = 0;
      for (auto& [o, j] : p->obs)
        if (o != c && o->kps[j].octave <= c->kps[i].octave && ++others >= 3) break;
      redundant += others >= 3;
    }
    if (total && redundant > cfg_.cullRedundant * total && atlas.cullKeyFrame(c)) ++stats.culledKf;
  }
}
}  // namespace revisia
