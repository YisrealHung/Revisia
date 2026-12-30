// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "map.hpp"

#include <algorithm>
#include <functional>
namespace revisia {
MapPoint::MapPoint() : obs(kfLess) {}

void FrameData::buildGrid(const Cameras& cams) {
  grids.assign(cams.size(), {});
  for (size_t c = 0; c < cams.size(); ++c) {
    grids[c].w = cams[c].width / kCell + 1;
    grids[c].h = cams[c].height / kCell + 1;
    grids[c].cells.resize(size_t(grids[c].w) * grids[c].h);
  }
  for (size_t i = 0; i < kps.size(); ++i) {
    Grid& g = grids[cam[i]];
    const int x = int(kps[i].pt.x) / kCell, y = int(kps[i].pt.y) / kCell;
    if (kps[i].pt.x >= 0 && kps[i].pt.y >= 0 && x < g.w && y < g.h) g.cells[size_t(y) * g.w + x].push_back(int(i));
  }
}

std::vector<KeyFrame*> KeyFrame::bestCovis(size_t n, int minWeight) const {
  std::vector<std::pair<int, KeyFrame*>> v;
  for (auto& [k, w] : covis)
    if (!k->bad && w >= minWeight) v.push_back({w, k});
  std::sort(v.begin(), v.end(), [](auto& a, auto& b) {
    return a.first != b.first ? a.first > b.first : a.second->id > b.second->id;
  });
  std::vector<KeyFrame*> out;
  for (size_t i = 0; i < std::min(n, v.size()); ++i) out.push_back(v[i].second);
  return out;
}
int KeyFrame::trackedPoints(int minObs) const {
  int n = 0;
  for (auto* p : mps) n += p && !p->bad && int(p->obs.size()) >= minObs;
  return n;
}

void KeyFrameDatabase::add(KeyFrame* k) {
  if (!in_.insert(k).second) return;
  for (auto& [w, v] : k->bow) index_[w].push_back({k, v});
  last_ = std::max(last_, long(k->id));
}
void KeyFrameDatabase::erase(KeyFrame* k) {
  if (!in_.erase(k)) return;
  for (auto& [w, v] : k->bow) {
    auto& e = index_[w];
    const auto it = std::find_if(e.begin(), e.end(), [&](const Entry& x) { return x.k == k; });
    if (it != e.end()) *it = e.back(), e.pop_back();
  }
}
// The map is locked meanwhile, and with a thousand keyframes there are a million entries to add up.
std::vector<std::pair<double, KeyFrame*>> KeyFrameDatabase::query(const BowVector& b) const {
  std::vector<double> sum(size_t(last_ + 1), 0);
  std::vector<KeyFrame*> found;
  for (auto& [w, v] : b) {
    const auto it = index_.find(w);
    if (it == index_.end()) continue;
    for (const Entry& e : it->second) {
      double& s = sum[size_t(e.k->id)];
      if (s == 0) found.push_back(e.k);
      s += std::min(v, e.weight);
    }
  }
  std::vector<std::pair<double, KeyFrame*>> out;
  for (auto* k : found)
    if (!k->bad) out.push_back({sum[size_t(k->id)], k});
  std::sort(out.begin(), out.end(), [](auto& a, auto& c) { return a.first != c.first ? a.first > c.first : a.second->id < c.second->id; });
  return out;
}

Map* Atlas::newMap() {
  maps_.push_back(std::make_unique<Map>());
  maps_.back()->id = nextMap_++;
  return active = maps_.back().get();
}
void Atlas::dropMap(Map* m) {
  for (auto* k : m->kfs) k->bad = true, db.erase(k);
  for (auto* p : m->mps) p->bad = true;
  m->kfs.clear();
  m->mps.clear();
  m->root = nullptr;
}

KeyFrame* Atlas::createKeyFrame(const FrameData& f, long frameId) {
  kfStore_.push_back(std::make_unique<KeyFrame>());
  KeyFrame* k = kfStore_.back().get();
  static_cast<FrameData&>(*k) = f;
  std::fill(k->mps.begin(), k->mps.end(), nullptr);
  k->id = nextKf_++;
  k->frameId = frameId;
  k->map = active;
  active->kfs.insert(k);
  if (!active->root) active->root = k;
  return k;
}
MapPoint* Atlas::createPoint(const Vec3& X, KeyFrame* ref, int kp) {
  mpStore_.push_back(std::make_unique<MapPoint>());
  MapPoint* p = mpStore_.back().get();
  p->id = nextMp_++;
  p->pos = X;
  p->ref = ref;
  p->map = ref->map;
  p->firstKf = p->lastSeenKf = ref->id;
  p->map->mps.insert(p);
  observe(p, ref, kp);
  refreshPoint(p);
  return p;
}
void Atlas::observe(MapPoint* p, KeyFrame* k, int kp) {
  if (p->obs.count(k)) return;
  p->obs[k] = kp;
  k->mps[kp] = p;
}
void Atlas::unobserve(MapPoint* p, KeyFrame* k) {
  auto it = p->obs.find(k);
  if (it == p->obs.end()) return;
  if (k->mps[it->second] == p) k->mps[it->second] = nullptr;
  p->obs.erase(it);
  if (p->obs.empty()) { erasePoint(p); return; }
  if (p->ref == k) p->ref = p->obs.begin()->first;
}
void Atlas::erasePoint(MapPoint* p) {
  p->bad = true;
  for (auto& [k, i] : p->obs)
    if (k->mps[i] == p) k->mps[i] = nullptr;
  p->obs.clear();
  p->map->mps.erase(p);
}
void Atlas::replacePoint(MapPoint* from, MapPoint* to) {
  if (from == to || from->bad || to->bad) return;
  for (auto& [k, i] : from->obs) {
    k->mps[i] = nullptr;
    if (!to->obs.count(k)) to->obs[k] = i, k->mps[i] = to;
  }
  to->visible += from->visible;
  to->found += from->found;
  from->obs.clear();
  from->bad = true;
  from->replaced = to;
  from->map->mps.erase(from);
  refreshPoint(to);
}
void Atlas::refreshNormal(MapPoint* p) {
  if (p->bad || p->obs.empty()) return;
  Vec3 n(0, 0, 0);
  for (auto& [k, i] : p->obs) n += (p->pos - k->center(cams, i)).normalized();
  if (n.norm() > 1e-9) p->normal = n.normalized();
  auto it = p->obs.find(p->ref);
  if (it == p->obs.end()) it = p->obs.begin(), p->ref = it->first;
  const double d = (p->pos - p->ref->center(cams, it->second)).norm();
  p->dMax = d * std::pow(cfg.scale, p->ref->kps[it->second].octave) / cams[p->ref->cam[it->second]].zoom;
  p->dMin = p->dMax / std::pow(cfg.scale, cfg.levels - 1);
}
void Atlas::refreshPoint(MapPoint* p) {
  if (p->bad || p->obs.empty()) return;
  std::vector<const Desc*> d;
  // [own] at most 16 observations, spread evenly: the comparison is quadratic.
  const size_t stride = (p->obs.size() + 15) / 16;
  size_t c = 0;
  for (auto& [k, i] : p->obs)
    if (c++ % stride == 0) d.push_back(&k->desc[i]);
  size_t best = 0;
  int bestMed = 999;
  std::vector<int> h(d.size());
  for (size_t i = 0; i < d.size(); ++i) {
    for (size_t j = 0; j < d.size(); ++j) h[j] = hamming(*d[i], *d[j]);
    std::nth_element(h.begin(), h.begin() + h.size() / 2, h.end());
    if (h[h.size() / 2] < bestMed) bestMed = h[h.size() / 2], best = i;
  }
  p->desc = *d[best];
  refreshNormal(p);
}

void Atlas::setParent(KeyFrame* k, KeyFrame* p) {
  if (k->parent) k->parent->children.erase(k);
  k->parent = p;
  if (p) p->children.insert(k);
}
void Atlas::updateConnections(KeyFrame* k) {
  std::unordered_map<KeyFrame*, int> n;
  for (auto* p : k->mps)
    if (p && !p->bad)
      for (auto& [o, i] : p->obs)
        if (o != k && !o->bad) ++n[o];
  for (auto& [o, w] : k->covis) o->covis.erase(k);
  k->covis.clear();
  KeyFrame* best = nullptr;
  for (auto& [o, w] : n)
    if (!best || w > n[best] || (w == n[best] && o->id > best->id)) best = o;
  for (auto& [o, w] : n)
    if (w >= cfg.covisMin || o == best) k->covis[o] = w, o->covis[k] = w;
  if (!k->processed && k->map->root != k) {  // first time: link to the one sharing most points
    KeyFrame* p = nullptr;
    for (auto& [o, w] : n)
      if (o->id < k->id && o->map == k->map && (!p || w > n[p] || (w == n[p] && o->id > p->id))) p = o;
    if (p) setParent(k, p);
  }
}
bool Atlas::cullKeyFrame(KeyFrame* k) {
  if (k->bad || k->hold > 0 || k == k->map->root || !k->loopEdges.empty() || !k->parent) return false;
  if (k->prevKf || k->nextKf) {  // the IMU chain must not get long gaps [own]
    if (!k->nextKf || !k->prevKf || !k->pre || !k->nextKf->pre) return false;
    if (k->nextKf->ts - k->prevKf->ts > 0.5) return false;
    k->pre->append(*k->nextKf->pre);
    k->nextKf->pre = std::move(k->pre);
    k->nextKf->prevKf = k->prevKf;
    k->prevKf->nextKf = k->nextKf;
  }
  k->Tcp = k->Tcw * k->parent->Tcw.inverse();
  const auto mps = k->mps;
  for (auto* p : mps)
    if (p) unobserve(p, k);
  for (auto& [o, w] : k->covis) o->covis.erase(k);
  k->covis.clear();
  const auto ch = k->children;
  for (auto* c : ch) setParent(c, k->parent);
  k->parent->children.erase(k);  // k keeps its parent pointer for resolveRef
  k->bad = true;
  k->map->kfs.erase(k);
  db.erase(k);
  return true;
}
void Atlas::resolveRef(KeyFrame*& ref, SE3& Tcr) {
  while (ref && ref->bad && ref->parent) Tcr = Tcr * ref->Tcp, ref = ref->parent;
}

void Atlas::applyCorrection(Map* m, const std::unordered_map<KeyFrame*, SE3>& poses,
                            const std::unordered_map<MapPoint*, Vec3>& points) {
  std::unordered_map<KeyFrame*, SE3> T;
  std::function<const SE3&(KeyFrame*)> get = [&](KeyFrame* k) -> const SE3& {
    auto it = T.find(k);
    if (it != T.end()) return it->second;
    auto p = poses.find(k);
    SE3 r;
    if (p != poses.end()) r = p->second;
    else if (k->parent) r = k->Tcw * k->parent->Tcw.inverse() * get(k->parent);
    else r = k->Tcw;
    return T[k] = r;
  };
  for (auto* k : m->kfs) get(k);
  for (auto* p : m->mps) {
    auto it = points.find(p);
    if (it != points.end()) p->pos = it->second;
    else if (T.count(p->ref)) p->pos = T[p->ref].inverse() * (p->ref->Tcw * p->pos);
  }
  for (auto* k : m->kfs) k->setPose(T[k]);
  for (auto* p : m->mps) refreshNormal(p);
}
}  // namespace revisia
