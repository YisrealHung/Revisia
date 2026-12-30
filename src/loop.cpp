// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// Place recognition, loop closing, map merging and full BA: [C] Sec. VI, [B] Sec. III-D.
#include <algorithm>
#include <cstdio>
#include <random>

#include "system.hpp"
namespace revisia {
System::System(const Config& cfg, const Cameras& cams, const Vocabulary& voc) : cfg_(cfg), cams_(cams), voc_(voc) {
  // Every camera has a thread of its own. OpenCV's would only compete with them, most of all while they wait
  // for work. With two there is still room for both.
  if (cams_.size() > 2) cv::setNumThreads(1);
  if (!cams_.empty()) cfg_.features = std::min(cfg.features, cfg.featuresTotal / int(cams_.size()));
  for (size_t c = 0; c < cams_.size(); ++c) orb_.emplace_back(cfg_), orbRight_.emplace_back(cfg_);
  atlas.cfg = cfg;
  atlas.cams = cams;
  if (!cfg_.synchronous) {
    mapThread_ = std::thread([this] { mappingLoop(); });
    loopThread_ = std::thread([this] { loopLoop(); });
  }
}
System::~System() { finish(); }

void System::finish() {
  if (mapThread_.joinable()) {
    {
      std::unique_lock<std::mutex> q(mapQm_);
      mapCv_.wait(q, [&] { return mapQueue_.empty() && !mapBusy_; });
    }
    {
      std::unique_lock<std::mutex> q(loopQm_);
      loopCv_.wait(q, [&] { return loopQueue_.empty() && !loopBusy_; });
    }
    { std::scoped_lock q(mapQm_, loopQm_); quit_ = true; }
    mapCv_.notify_all();
    loopCv_.notify_all();
    mapThread_.join();
    loopThread_.join();
  }
  if (globalThread_.joinable()) globalThread_.join();  // let the last full BA complete
}

void System::event(const std::string& s) {
  char t[32];
  std::snprintf(t, sizeof t, "%.3f ", now_.load());
  std::lock_guard<std::mutex> lk(eventM_);
  events.push_back(t + s);
}

bool System::refined(const FrameLog& f, SE3& Tcw, int& mapId) {
  if (!f.ok) return false;
  KeyFrame* r = f.ref;
  SE3 T = f.Tcr;
  Atlas::resolveRef(r, T);
  if (r->bad) return false;
  Tcw = T * r->Tcw;
  mapId = r->map->id;
  return true;
}

void System::loopLoop() {
  while (true) {
    KeyFrame* k;
    {
      std::unique_lock<std::mutex> q(loopQm_);
      loopCv_.wait(q, [&] { return quit_ || !loopQueue_.empty(); });
      if (loopQueue_.empty()) return;
      k = loopQueue_.front();
      loopQueue_.pop_front();
      loopBusy_ = true;
    }
    recognize(k);
    { std::lock_guard<std::mutex> q(loopQm_); loopBusy_ = false; }
    loopCv_.notify_all();
  }
}

void System::recognize(KeyFrame* ka) {
  enum { None, Loop, Merge } todo = None;
  Candidate c;
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    if (ka->bad) return;
    if (!cfg_.loopClosing || ka->map != atlas.active) { atlas.db.add(ka); return; }
    ++ka->hold;
    if (pending_.km) {  // step 5: go on verifying with each new keyframe, without a new query
      SE3 T = ka->Tcw * pending_.G;
      if (!pending_.km->bad && pending_.km->map->kfs.size() &&
          refineInWindow(lk, ka, pending_, T, cfg_.placeRadius1) >= cfg_.placeVerifyMatches) {
        pending_.G = ka->Tcw.inverse() * T;
        ++pending_.verified;
      } else if (++pending_.fails >= cfg_.placeVerifyMaxFails || pending_.km->bad) {
        --pending_.km->hold;
        pending_ = Candidate();
      }
    } else {
      std::unordered_set<KeyFrame*> skip{ka};
      for (auto& [o, w] : ka->covis) {
        skip.insert(o);
        for (auto& [q, w2] : o->covis) skip.insert(q);  // [own] also neighbours of neighbours
      }
      int tried = 0, rejected = 0;
      for (auto& [s, km] : atlas.db.query(ka->bow)) {
        if (skip.count(km)) continue;
        if (++tried > cfg_.placeCandidates) break;
        for (auto& [o, w] : km->covis) skip.insert(o);  // one candidate per place
        lk.unlock();  // let tracking in between candidates
        std::this_thread::yield();
        lk.lock(), lk.give(__LINE__);
        if (ka->bad || km->bad) continue;
        ++stats.candidates;
        const bool aligned = alignCandidate(lk, ka, km, c);
        if (c.implausible || (aligned && !plausible(ka, c))) {  // look further: the right place may be next
          if (++stats.implausible, ++rejected <= 2 * cfg_.placeCandidates) --tried;
          continue;
        }
        if (!aligned) continue;
        c.verified = 1;
        for (auto* k : ka->bestCovis(5)) {
          lk.give(__LINE__);
          if (c.verified >= cfg_.placeVerifyKeyFrames) break;
          c.verified += countInWindow(k, c, k->Tcw * c.G) >= cfg_.placeVerifyMatches;
        }
        ++km->hold;
        pending_ = c;
        break;
      }
    }
    if (pending_.km && pending_.verified >= cfg_.placeVerifyKeyFrames && imuOn_ && ka->map->imuStage == 3 &&
        pending_.km->map->imuStage == 3) {  // step 6: the correction may not tilt the map
      const Vec3 a = ka->map->gravity.normalized(), m = pending_.G.q * pending_.km->map->gravity.normalized();
      if (std::acos(std::min(1.0, a.dot(m))) * 57.2958 > cfg_.placeMaxTilt) {
        event("place rejected: roll or pitch does not agree with gravity");
        --pending_.km->hold;
        pending_ = Candidate();
      }
    }
    if (pending_.km && !plausible(ka, pending_)) {
      ++stats.implausible;
      --pending_.km->hold;
      pending_ = Candidate();
    }
    if (pending_.km && pending_.verified >= cfg_.placeVerifyKeyFrames) {
      c = pending_;
      pending_ = Candidate();
      todo = c.km->map == ka->map ? Loop : Merge;
      if (todo == Loop && ka->id - lastLoopKf_ < 10) todo = None;  // [own] the last one is still settling
    }
  }
  if (todo == Loop) closeLoop(ka, c);
  if (todo == Merge) mergeMaps(ka, c);
  Atlas::Lock lk(atlas, __func__, __LINE__);
  if (c.km && c.km != pending_.km && c.verified >= cfg_.placeVerifyKeyFrames) --c.km->hold;
  --ka->hold;
  if (!ka->bad) atlas.db.add(ka);
}

// Whether the odometry between the two keyframes can be as wrong as the candidate says. Nothing is known
// across a loss of tracking or between maps, so there any place is possible.
bool System::plausible(const KeyFrame* ka, const Candidate& c, double slack) const {
  const KeyFrame* km = c.km;
  if (ka->map != km->map || ka->odometry != km->odometry) return true;
  const SE3 T = ka->Tcw * c.G;
  const double way = std::abs(ka->travelled - km->travelled), turn = std::abs(ka->turned - km->turned);
  const double moved = (T.center() - ka->Tcw.center()).norm(), turned = logQ(T.q * ka->Tcw.q.conjugate()).norm() * 57.2958;
  const bool ok = moved <= slack * (cfg_.loopDriftBase + cfg_.loopDrift * way) &&
                  turned <= slack * (cfg_.loopTurnBase + cfg_.loopTurn * turn + cfg_.loopTurnWay * way);
  if (cfg_.trace) std::fprintf(stderr, "place %.2f -> %.2f would move %.2f m %.1f deg after %.1f m %.0f deg: %s\n", ka->ts, km->ts, moved, turned, way, turn, ok ? "possible" : "rejected");
  return ok;
}

// Steps 2 to 4 of [C] Sec. VI-A. T_am maps points of the matched world into Ka's camera.
bool System::alignCandidate(Atlas::Lock& lk, KeyFrame* ka, KeyFrame* km, Candidate& c) {
  c = Candidate();
  c.km = km;
  c.window = km->bestCovis(size_t(cfg_.placeWindow));
  c.window.insert(c.window.begin(), km);
  std::unordered_set<MapPoint*> seen;
  for (auto* k : c.window)
    for (auto* p : k->mps)
      if (p && !p->bad && seen.insert(p).second) c.pts.push_back(p);
  std::vector<int> used(ka->kps.size(), 0);
  std::vector<std::pair<int, MapPoint*>> m;
  const auto has = [](const KeyFrame* f) { return [f](int i) { return f->mps[i] && !f->mps[i]->bad; }; };
  for (auto* k : c.window) {
    lk.give(__LINE__);
    for (auto& [i, j] : searchByBow(*ka, *k, has(ka), has(k), cfg_.hammingStrict, cfg_.ratioBow)) {
      if (used[i]++ || ka->mps[i] == k->mps[j]) continue;
      m.push_back({i, k->mps[j]});
    }
  }
  const auto trace = [&](const char* stage, int n) {
    if (cfg_.trace)
      std::fprintf(stderr, "place %.2f -> %.2f map %d/%d %s %d (bow %zu)\n", ka->ts, km->ts, ka->map->id, km->map->id,
                   stage, n, m.size());
    return false;
  };
  if (int(m.size()) < cfg_.placeBowMatches) return trace("bow", int(m.size()));
  std::vector<Vec3> A, X;
  for (auto& [i, p] : m) {
    const MapPoint* own = ka->mps[i];  // may be gone since
    A.push_back(own ? ka->Tcw * own->pos : Vec3::Constant(1e6)), X.push_back(p->pos);
  }
  lk.unlock();  // from here on copies, and what a keyframe never changes
  const auto inliers = [&](const SE3& T, std::vector<int>* id) {
    int n = 0;
    for (size_t q = 0; q < m.size(); ++q) {
      const Camera& cam = cams_[ka->cam[m[q].first]];
      const Vec3 pc = cam.fromRig(T * X[q]);
      if (pc.z() < 0.05) continue;
      const auto& kp = ka->kps[m[q].first];
      const Vec3 uv = cam.project(pc);
      const double e = std::pow(uv.x() - kp.pt.x, 2) + std::pow(uv.y() - kp.pt.y, 2);
      if (e > 4 * kChi2 * std::pow(cfg_.scale, 2.0 * kp.octave)) continue;  // [own] 2x looser: 3 noisy points
      ++n;
      if (id) id->push_back(int(q));
    }
    return n;
  };
  std::mt19937 rng(unsigned(ka->id * 7919 + km->id));
  SE3 best;
  int bn = 0;
  for (int it = 0; it < 300; ++it) {
    const size_t a = rng() % m.size(), b = rng() % m.size(), d = rng() % m.size();
    if (a == b || b == d || a == d) continue;
    SE3 T;
    if (!alignRigid({X[a], X[b], X[d]}, {A[a], A[b], A[d]}, T)) continue;
    const int n = inliers(T, nullptr);
    if (n > bn) bn = n, best = T;
  }
  lk.lock(), lk.give(__LINE__);
  if (ka->bad || km->bad) return false;
  if (bn < cfg_.placeRansacInliers) return trace("ransac", bn);
  std::vector<int> id;
  inliers(best, &id);
  std::vector<Vec3> a2, x2;
  for (int q : id) a2.push_back(A[q]), x2.push_back(X[q]);
  SE3 T;
  if (!alignRigid(x2, a2, T) || inliers(T, nullptr) < bn) T = best;
  c.G = ka->Tcw.inverse() * T;
  if (!plausible(ka, c, 2)) {  // [own] far off already: not worth the search
    c.implausible = true;
    return false;
  }
  int n = refineInWindow(lk, ka, c, T, cfg_.placeRadius1);
  if (n < cfg_.placeGuidedInliers) return trace("guided1", n);
  n = refineInWindow(lk, ka, c, T, cfg_.placeRadius2);
  if (n < cfg_.placeGuidedInliers) return trace("guided2", n);
  trace("aligned", n);
  c.G = ka->Tcw.inverse() * T;
  return true;
}

int System::refineInWindow(Atlas::Lock& lk, KeyFrame* ka, const Candidate& c, SE3& T, float radius) {
  std::vector<BiObs> obs;
  const auto info = [&](const cv::KeyPoint& k) { return std::pow(cfg_.scale, -2.0 * k.octave); };
  const ProjSearch s{radius, cfg_.hammingGuided, cfg_.ratioGuided, false};
  const auto m = searchProjected(*ka, T, c.pts, cams_, cfg_, s);
  for (size_t i = 0; i < m.size(); ++i)
    if (m[i] >= 0 && !c.pts[i]->bad)
      obs.push_back({c.pts[i]->pos, SE3(), ka->cam[m[i]], ka->kps[m[i]].pt.x, ka->kps[m[i]].pt.y, ka->uR[m[i]],
                     info(ka->kps[m[i]]), false, false});
  // Reverse: Ka's points into every window keyframe. searchProjected works in Ka's world, so the
  // window pose is expressed there: Tw * T^-1 * Ta.
  std::vector<MapPoint*> own;
  for (auto* p : ka->mps)
    if (p && !p->bad) own.push_back(p);
  for (auto* w : c.window) {
    lk.give(__LINE__);
    if (w->bad) continue;
    const auto r = searchProjected(*w, w->Tcw * T.inverse() * ka->Tcw, own, cams_, cfg_, s);
    for (size_t i = 0; i < r.size(); ++i)
      if (r[i] >= 0 && !own[i]->bad)
        obs.push_back({ka->Tcw * own[i]->pos, w->Tcw, w->cam[r[i]], w->kps[r[i]].pt.x, w->kps[r[i]].pt.y, w->uR[r[i]],
                       info(w->kps[r[i]]), true, false});
  }
  lk.unlock();
  const int n = optimizeBidirectional(T, obs, cams_);
  lk.lock(), lk.give(__LINE__);
  return n;
}

int System::countInWindow(KeyFrame* k, const Candidate& c, const SE3& T) {
  const auto m = searchProjected(*k, T, c.pts, cams_, cfg_, {cfg_.placeRadius2, cfg_.hammingGuided, cfg_.ratioGuided, false});
  return int(std::count_if(m.begin(), m.end(), [](int i) { return i >= 0; }));
}

// Relative poses come from `before`, except for the new links across the loop or the two maps,
// which come from the corrected poses ([A] Sec. VII-D, Appendix).
void System::essentialGraph(Map* m, const std::unordered_map<KeyFrame*, SE3>& before,
                            const std::unordered_set<KeyFrame*>& fixedSet,
                            const std::set<std::pair<KeyFrame*, KeyFrame*>>& bridges) {
  std::vector<KeyFrame*> kfs;
  std::vector<SE3> T;
  std::vector<char> fixed;
  std::vector<GraphEdge> edges;
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    std::unordered_map<KeyFrame*, int> idx;
    for (auto* k : m->kfs) {
      idx[k] = int(kfs.size());
      kfs.push_back(k);
      T.push_back(k->Tcw);
      fixed.push_back(fixedSet.count(k) > 0);
    }
    const auto old = [&](KeyFrame* k) { auto it = before.find(k); return it == before.end() ? k->Tcw : it->second; };
    const auto add = [&](KeyFrame* a, KeyFrame* b) {
      if (!idx.count(a) || !idx.count(b)) return;
      const bool bridge = bridges.count({a, b}) || bridges.count({b, a});
      const SE3 r = bridge ? a->Tcw * b->Tcw.inverse() : old(a) * old(b).inverse();
      edges.push_back({idx[a], idx[b], r});
    };
    for (auto* k : kfs) {
      if (k->parent) add(k, k->parent);
      for (auto& [o, w] : k->covis)
        if (o->id < k->id && o != k->parent && k != o->parent &&
            (w >= cfg_.essentialMin || bridges.count({k, o}) || bridges.count({o, k})))
          add(k, o);
      for (auto* o : k->loopEdges)
        if (o->id < k->id && !k->covis.count(o) && o != k->parent && k != o->parent) add(k, o);
    }
  }
  const auto r = solvePoseGraph(T, fixed, edges, 20);
  char s[128];
  std::snprintf(s, sizeof s, "essential graph: %zu keyframes, %zu edges, %d iterations, cost %.3g -> %.3g", kfs.size(),
                edges.size(), r.iterations, r.before, r.after);
  event(s);
  Atlas::Lock lk(atlas, __func__, __LINE__);
  std::unordered_map<KeyFrame*, SE3> out;
  for (size_t i = 0; i < kfs.size(); ++i) out[kfs[i]] = T[i];
  atlas.applyCorrection(m, out, {});
  ++mapEpoch_;
}

void System::closeLoop(KeyFrame* ka, Candidate& c) {
  stopGlobalBA();
  Map* map;
  {
    std::lock_guard<std::mutex> mm(atlas.mappingMutex);
    std::unordered_map<KeyFrame*, SE3> before;
    std::unordered_set<KeyFrame*> fixed;
    std::set<std::pair<KeyFrame*, KeyFrame*>> bridges;
    {
      Atlas::Lock lk(atlas, __func__, __LINE__);
      if (ka->bad || c.km->bad) return;
      map = ka->map;
      for (auto* k : map->kfs) before[k] = k->Tcw;
      atlas.updateConnections(ka);
      std::unordered_set<KeyFrame*> wm(c.window.begin(), c.window.end());
      std::vector<KeyFrame*> wa{ka};
      for (auto* k : ka->bestCovis())
        if (!wm.count(k)) wa.push_back(k);
      std::unordered_map<KeyFrame*, std::unordered_set<KeyFrame*>> links;
      for (auto* k : wa)
        for (auto& [o, w] : k->covis) links[k].insert(o);
      // Move Ka's window onto the matched side.
      const std::unordered_set<MapPoint*> matched(c.pts.begin(), c.pts.end());
      std::unordered_set<MapPoint*> moved;
      const SE3 Ginv = c.G.inverse();
      for (auto* k : wa) {
        for (auto* p : k->mps)
          if (p && !p->bad && !matched.count(p) && moved.insert(p).second) p->pos = Ginv * p->pos;
        k->setPose(k->Tcw * c.G);
      }
      for (auto* p : moved) atlas.refreshNormal(p);
      int fused = 0;
      for (auto* k : wa) fused += fuse(k, c.pts, 4, true);
      for (auto* k : wa) {
        atlas.updateConnections(k);
        for (auto& [o, w] : k->covis)
          if (!links[k].count(o) && std::find(wa.begin(), wa.end(), o) == wa.end()) bridges.insert({k, o});
      }
      bridges.insert({ka, c.km});
      ka->loopEdges.insert(c.km);
      c.km->loopEdges.insert(ka);
      fixed.insert(c.km);  // [A] the loop keyframe removes the gauge freedom
      char s[160];
      std::snprintf(s, sizeof s, "loop closed: kf %ld - %ld, moved %.3f m %.2f deg, %d points fused, %zu links", ka->id,
                    c.km->id, (ka->Tcw.center() - before[ka].center()).norm(),
                    logQ(ka->Tcw.q * before[ka].q.conjugate()).norm() * 57.2958, fused, bridges.size());
      event(s);
      lastLoopKf_ = ka->id;
      ++stats.loops;
    }
    essentialGraph(map, before, fixed, bridges);
  }
  if (cfg_.globalBA) startGlobalBA(map);
}

void System::mergeMaps(KeyFrame* ka, Candidate& c) {  // [C] Sec. VI-B
  stopGlobalBA();
  std::lock_guard<std::mutex> mm(atlas.mappingMutex);
  std::unordered_map<KeyFrame*, SE3> before;
  std::vector<KeyFrame*> wa, wm;
  std::set<std::pair<KeyFrame*, KeyFrame*>> bridges;
  BAProblem ba;
  Map *Ma, *Mm;
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    if (ka->bad || c.km->bad || ka->map != atlas.active) return;
    Ma = ka->map;
    Mm = c.km->map;
    // 1. Bring the active map into the frame of the matched one. With a rigid transform the whole
    //    map can move at once; [C] moves the window first because of Sim(3) in the monocular case.
    if (Ma->saved && (!Mm->saved || Ma->id < Mm->id)) {
      // [own] The coordinates of a saved map must not change: move the matched map to them instead,
      // after which the two agree, and let it take over the number.
      const SE3 back = c.G.inverse();
      for (auto* k : Mm->kfs) k->setPose(k->Tcw * back);
      for (auto* p : Mm->mps) p->pos = c.G * p->pos, p->normal = c.G.q * p->normal;
      Mm->gravity = c.G.q * Mm->gravity;
      std::swap(Ma->id, Mm->id);
      c.G = SE3();
    }
    Mm->saved = Mm->saved || Ma->saved;
    Ma->saved = false;
    const SE3 Ginv = c.G.inverse();
    for (auto* k : Ma->kfs) k->setPose(k->Tcw * c.G);
    if (Ma->imuStage > Mm->imuStage) {  // keep the better inertial calibration
      Mm->gravity = Ginv.q * Ma->gravity;
      Mm->imuStage = Ma->imuStage;
      Mm->imuTime = Ma->imuTime;
      Mm->imuRefined = Ma->imuRefined;
    }
    for (auto* p : Ma->mps) p->pos = Ginv * p->pos, p->normal = Ginv.q * p->normal;
    atlas.updateConnections(ka);
    wa = ka->bestCovis(size_t(cfg_.baMaxKeyFrames) - 1);
    wa.insert(wa.begin(), ka);
    wm = c.km->bestCovis(size_t(cfg_.baMaxKeyFrames) - 1);
    wm.insert(wm.begin(), c.km);
    // 2. One map from here on. Ma's spanning tree is turned so that it hangs from Ka.
    const std::unordered_set<KeyFrame*> fromA(Ma->kfs.begin(), Ma->kfs.end());
    for (auto* k : Ma->kfs) k->map = Mm, Mm->kfs.insert(k);
    for (auto* p : Ma->mps) p->map = Mm, Mm->mps.insert(p);
    Ma->kfs.clear();
    Ma->mps.clear();
    Ma->root = nullptr;
    std::vector<KeyFrame*> path{ka};
    while (path.back()->parent) path.push_back(path.back()->parent);
    for (size_t i = path.size(); i-- > 1;) atlas.setParent(path[i], nullptr);
    atlas.setParent(ka, nullptr);
    for (size_t i = 1; i < path.size(); ++i) atlas.setParent(path[i], path[i - 1]);
    atlas.setParent(ka, c.km);
    atlas.active = Mm;
    for (auto* k : Mm->kfs) before[k] = k->Tcw;
    std::vector<MapPoint*> pts;
    std::unordered_set<MapPoint*> seen;
    for (auto* k : wm)
      for (auto* p : k->mps)
        if (p && !p->bad && seen.insert(p).second) pts.push_back(p);
    int fused = 0;
    for (auto* k : wa) fused += fuse(k, pts, 4, true);  // the matched map's points are kept
    const std::unordered_set<KeyFrame*> inM(wm.begin(), wm.end());
    for (auto* k : wa) {
      atlas.updateConnections(k);
      for (auto& [o, w] : k->covis)
        if (inM.count(o)) bridges.insert({k, o});
    }
    bridges.insert({ka, c.km});
    ka->loopEdges.insert(c.km);
    c.km->loopEdges.insert(ka);
    // 3. Welding BA: both windows move, the rest of the matched map holds them in place.
    std::vector<KeyFrame*> opt(wa), fix;
    for (auto* k : wm) (k == Mm->root ? fix : opt).push_back(k);
    ba.build(opt, fix, cfg_, [&](KeyFrame* k) { return !fromA.count(k); });
    if (std::find(ba.fixed.begin(), ba.fixed.end(), 1) == ba.fixed.end())
      for (size_t i = 0; i < ba.kfs.size(); ++i) ba.fixed[i] = ba.kfs[i] == c.km;
    char s[160];
    std::snprintf(s, sizeof s, "map %d merged into %d: kf %ld - %ld, %d points fused, window %zu + %zu", Ma->id, Mm->id,
                  ka->id, c.km->id, fused, wa.size(), wm.size());
    event(s);
    ++stats.merges;
  }
  solveBA(ba, cams_, 5, true, nullptr);
  markOutliers(ba, cams_);
  solveBA(ba, cams_, 10, false, nullptr);
  markOutliers(ba, cams_);
  std::unordered_set<KeyFrame*> fixed(wa.begin(), wa.end());
  fixed.insert(wm.begin(), wm.end());
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    applyBA(ba, true);
  }
  essentialGraph(Mm, before, fixed, bridges);  // 4. the welded area stays, the rest follows
  lastLoopKf_ = ka->id;
}

void System::startGlobalBA(Map* m) {
  if (cfg_.synchronous) { stopGlobal_ = false; runGlobalBA(m); return; }
  stopGlobalBA();
  stopGlobal_ = false;
  globalThread_ = std::thread([this, m] { runGlobalBA(m); });
}
void System::stopGlobalBA() {  // [B] a new loop aborts a running full BA
  stopGlobal_ = true;
  if (globalThread_.joinable()) globalThread_.join();
}
void System::runGlobalBA(Map* m) {
  if (imuOn_ && m->imuStage) {
    std::vector<KeyFrame*> chain;
    {
      Atlas::Lock lk(atlas, __func__, __LINE__);
      if (int(m->kfs.size()) > cfg_.maxInertialFullBA) return;
      chain.assign(m->kfs.begin(), m->kfs.end());
    }
    if (inertialBA(chain, true, 10, &stopGlobal_)) ++stats.globalBA, event("full inertial BA over " + std::to_string(chain.size()) + " keyframes");
    return;
  }
  BAProblem p;
  {
    Atlas::Lock lk(atlas, __func__, __LINE__);
    std::vector<KeyFrame*> opt;
    for (auto* k : m->kfs)
      if (k != m->root && k->processed) opt.push_back(k);
    if (opt.empty()) return;
    p.build(opt, {m->root}, cfg_, nullptr);
  }
  BAReport r = solveBA(p, cams_, 5, true, &stopGlobal_);
  if (!r.aborted) {
    markOutliers(p, cams_);
    r = solveBA(p, cams_, 10, false, &stopGlobal_);
  }
  if (r.aborted || stopGlobal_) return;
  std::lock_guard<std::mutex> mm(atlas.mappingMutex);
  Atlas::Lock lk(atlas, __func__, __LINE__);
  if (stopGlobal_) return;
  std::unordered_map<KeyFrame*, SE3> T;
  std::unordered_map<MapPoint*, Vec3> X;
  for (size_t i = 0; i < p.kfs.size(); ++i)
    if (!p.kfs[i]->bad) T[p.kfs[i]] = p.T[i];
  for (size_t i = 0; i < p.pts.size(); ++i) X[p.pts[i]] = p.X[i];
  atlas.applyCorrection(m, T, X);
  ++mapEpoch_;
  ++stats.globalBA;
  event("full BA over " + std::to_string(p.kfs.size()) + " keyframes, " + std::to_string(p.pts.size()) + " points");
}
}  // namespace revisia
