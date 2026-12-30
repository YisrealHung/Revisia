// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// Saving the Atlas to a file and loading it again. [own]: the papers describe no file.
//
// Layout, little-endian: magic (8 bytes), size and FNV-1a hash of the payload (8 + 8), payload.
// Stored is what was measured or optimised. Everything that follows from it is computed again when
// loading: the bag of words (so the vocabulary may change), covisibility, normals, descriptors.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "system.hpp"
namespace revisia {
namespace {
constexpr char kMagic[9] = "REVIMAP1";      // one camera
constexpr char kMagicRig[9] = "REVIMAP2";   // several: their number, their mounts, and the camera of every feature

uint64_t fnv(const char* d, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ uint8_t(d[i])) * 1099511628211ull;
  return h;
}

struct Writer {
  std::string s;
  template <class T>
  void put(const T& v) {
    static_assert(std::is_arithmetic_v<T>);
    s.append(reinterpret_cast<const char*>(&v), sizeof v);
  }
  void pose(const SE3& T) {
    for (double v : {T.q.x(), T.q.y(), T.q.z(), T.q.w(), T.t.x(), T.t.y(), T.t.z()}) put(v);
  }
};

struct Reader {
  const std::string& s;
  size_t at = 0;
  bool ok = true;
  template <class T>
  T get() {
    T v{};
    if (!ok || s.size() - at < sizeof v) { ok = false; return v; }
    std::memcpy(&v, s.data() + at, sizeof v);
    at += sizeof v;
    return v;
  }
  // A count of items that take at least `bytes` each: a damaged file must not ask for more than it holds.
  size_t count(size_t bytes) {
    const auto n = get<uint32_t>();
    if (!ok || n > (s.size() - at) / bytes) { ok = false; return 0; }
    return n;
  }
  int index(size_t n) {  // -1 for none
    const auto i = get<int32_t>();
    if (i < -1 || i >= int64_t(n)) { ok = false; return -1; }
    return i;
  }
  SE3 pose() {
    double v[7];
    for (double& x : v) x = get<double>(), ok = ok && std::isfinite(x);
    const Quat q(v[3], v[0], v[1], v[2]);
    if (!ok || std::abs(q.norm() - 1) > 1e-3) { ok = false; return SE3(); }
    return SE3(q, Vec3(v[4], v[5], v[6]));
  }
};

// What has to be the same for the stored features to fit the camera.
std::vector<double> signature(const Cameras& cams, const Config& g) {
  std::vector<double> v;
  if (cams.size() > 1) v.push_back(double(cams.size()));
  for (auto& c : cams) {
    for (double x : {c.fx, c.fy, c.cx, c.cy, c.baseline, double(c.width), double(c.height), double(g.levels), double(g.scale)}) v.push_back(x);
    v.insert(v.end(), c.dist.begin(), c.dist.end());
    if (cams.size() > 1)
      for (double x : {c.mount.q.x(), c.mount.q.y(), c.mount.q.z(), c.mount.q.w(), c.mount.t.x(), c.mount.t.y(), c.mount.t.z()}) v.push_back(x);
  }
  return v;
}

struct LoadedKf { FrameData f; int parent = -1; std::vector<int> loops; };
struct LoadedPoint { Vec3 pos; int ref = -1, visible = 1, found = 1; std::vector<std::pair<int, int>> obs; };
struct LoadedMap { int root = -1; std::vector<LoadedKf> kfs; std::vector<LoadedPoint> pts; };
}  // namespace

bool System::saveMap(const std::string& path, std::string* why) {
  const auto fail = [&](const std::string& s) { if (why) *why = s; return false; };
  Writer w;
  {
    std::lock_guard<std::mutex> mm(atlas.mappingMutex);
    std::lock_guard<std::mutex> lk(atlas.mutex);
    std::vector<const Map*> maps;
    for (auto& m : atlas.maps())
      if (!m->kfs.empty() && (m->saved || int(m->kfs.size()) >= cfg_.minMapKeyFrames)) maps.push_back(m.get());
    // The first one becomes map 0. Loaded maps keep their order; of new ones the largest comes first.
    std::sort(maps.begin(), maps.end(), [](auto* a, auto* b) {
      if (a->saved != b->saved) return a->saved;
      if (!a->saved && a->kfs.size() != b->kfs.size()) return a->kfs.size() > b->kfs.size();
      return a->id < b->id;
    });
    if (maps.empty()) return fail("there is no map with enough keyframes");
    if (why) *why = std::to_string(maps.size());
    for (double v : signature(cams_, cfg_)) w.put(v);
    w.put(uint32_t(maps.size()));
    for (auto* m : maps) {
      std::unordered_map<const KeyFrame*, int> idx;
      for (auto* k : m->kfs) idx.emplace(k, int(idx.size()));
      const auto at = [&](const KeyFrame* k) { auto it = idx.find(k); return int32_t(it == idx.end() ? -1 : it->second); };
      w.put(at(m->root));
      w.put(uint32_t(m->kfs.size()));
      for (auto* k : m->kfs) {
        w.put(k->ts);
        w.pose(k->Tcw);
        w.put(at(k->parent));
        w.put(uint32_t(k->loopEdges.size()));
        for (auto* o : k->loopEdges) w.put(at(o));
        w.put(uint32_t(k->kps.size()));
        for (size_t i = 0; i < k->kps.size(); ++i) {
          const auto& p = k->kps[i];
          w.put(p.pt.x), w.put(p.pt.y), w.put(p.angle), w.put(uint8_t(p.octave)), w.put(k->depth[i]);
          for (uint64_t d : k->desc[i]) w.put(d);
          if (cams_.size() > 1) w.put(k->cam[i]);
        }
      }
      std::vector<const MapPoint*> pts;
      for (auto* p : m->mps)
        if (!p->bad && !p->obs.empty()) pts.push_back(p);
      std::sort(pts.begin(), pts.end(), [](auto* a, auto* b) { return a->id < b->id; });
      w.put(uint32_t(pts.size()));
      for (auto* p : pts) {
        for (int i = 0; i < 3; ++i) w.put(p->pos[i]);
        w.put(at(p->ref)), w.put(int32_t(p->visible)), w.put(int32_t(p->found));
        w.put(uint32_t(p->obs.size()));
        for (auto& [k, i] : p->obs) w.put(at(k)), w.put(int32_t(i));
      }
    }
  }
  // Write next to the old file and swap: a crash while writing leaves the old map as it was.
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary);
    const uint64_t n = w.s.size(), h = fnv(w.s.data(), w.s.size());
    f.write(cams_.size() > 1 ? kMagicRig : kMagic, 8).write(reinterpret_cast<const char*>(&n), 8).write(reinterpret_cast<const char*>(&h), 8);
    f.write(w.s.data(), std::streamsize(n));
    f.close();
    if (!f) return std::remove(tmp.c_str()), fail("cannot write " + tmp);
  }
  std::error_code e;
  std::filesystem::rename(tmp, path, e);
  if (e) return std::remove(tmp.c_str()), fail("cannot replace " + path + ": " + e.message());
  return true;
}

bool System::loadMap(const std::string& path, std::string* why) {
  const auto fail = [&](const std::string& s) { if (why) *why = s; return false; };
  if (imuOn_) return fail("a saved map cannot be used together with an IMU");
  if (frameId_ || atlas.active) return fail("the map must be loaded before the first image");
  std::ifstream f(path, std::ios::binary);
  if (!f) return fail("cannot open " + path);
  char magic[8];
  uint64_t n = 0, h = 0;
  f.read(magic, 8).read(reinterpret_cast<char*>(&n), 8).read(reinterpret_cast<char*>(&h), 8);
  const bool one = f && !std::memcmp(magic, kMagic, 8), rig = f && !std::memcmp(magic, kMagicRig, 8);
  if (!one && !rig) return fail("not a Revisia map file");
  if (rig != (cams_.size() > 1)) return fail("the map was made with another number of cameras");
  std::error_code e;
  if (std::filesystem::file_size(path, e) != n + 24 || e) return fail("the file is cut short or damaged");
  std::string s(n, '\0');
  f.read(s.data(), std::streamsize(n));
  if (!f || fnv(s.data(), s.size()) != h) return fail("the file is damaged");

  // Read and check everything first, so that a bad file changes nothing.
  Reader r{s};
  for (double v : signature(cams_, cfg_))
    if (std::abs(r.get<double>() - v) > 1e-6 * std::max(1.0, std::abs(v))) return fail("the map was made with other camera settings");
  std::vector<LoadedMap> maps(r.count(12));
  for (auto& m : maps) {
    m.root = r.get<int32_t>();
    m.kfs.resize(r.count(72));
    const size_t nk = m.kfs.size();
    if (m.root < 0 || m.root >= int64_t(nk)) r.ok = false;
    for (size_t q = 0; q < nk && r.ok; ++q) {
      auto& [d, parent, loops] = m.kfs[q];
      d.ts = r.get<double>();
      d.Tcw = r.pose();
      parent = r.index(nk);
      if ((parent < 0) != (int(q) == m.root)) r.ok = false;
      loops.resize(r.count(4));
      for (int& o : loops) o = r.index(nk);
      const size_t c = r.count(rig ? 50 : 49);
      d.kps.resize(c), d.depth.resize(c), d.desc.resize(c), d.uR.assign(c, -1), d.cam.assign(c, 0), d.mps.assign(c, nullptr);
      for (size_t i = 0; i < c; ++i) {
        auto& p = d.kps[i];
        p.pt.x = r.get<float>(), p.pt.y = r.get<float>(), p.angle = r.get<float>(), p.octave = r.get<uint8_t>();
        p.class_id = int(i);
        p.size = 31 * float(std::pow(cfg_.scale, p.octave));
        d.depth[i] = r.get<float>();
        if (p.octave >= cfg_.levels || !std::isfinite(p.pt.x) || !std::isfinite(p.pt.y) || !std::isfinite(d.depth[i])) r.ok = false;
        for (auto& x : d.desc[i]) x = r.get<uint64_t>();
        if (rig) d.cam[i] = r.get<uint8_t>();
        if (d.cam[i] >= cams_.size()) { r.ok = false; break; }
        if (d.depth[i] > 0) d.uR[i] = float(p.pt.x - cams_[d.cam[i]].bf() / d.depth[i]);
      }
    }
    // Every keyframe must reach the root: a circle would hang the corrections.
    std::vector<char> good(nk, 0);
    if (r.ok) good[size_t(m.root)] = 1;
    for (size_t q = 0; q < nk && r.ok; ++q) {
      std::vector<size_t> way;
      size_t k = q;
      while (!good[k] && way.size() <= nk) way.push_back(k), k = size_t(m.kfs[k].parent);
      if (!good[k]) r.ok = false;
      for (size_t x : way) good[x] = 1;
    }
    m.pts.resize(r.count(40));
    for (auto& p : m.pts) {
      if (!r.ok) break;
      for (int i = 0; i < 3; ++i) p.pos[i] = r.get<double>();
      p.ref = r.index(nk), p.visible = r.get<int32_t>(), p.found = r.get<int32_t>();
      p.obs.resize(r.count(8));
      if (!p.pos.allFinite() || p.ref < 0 || p.obs.empty()) r.ok = false;
      for (auto& [k, i] : p.obs) {
        k = r.index(nk), i = r.get<int32_t>();
        if (k < 0 || i < 0 || !r.ok || size_t(i) >= m.kfs[size_t(k)].f.kps.size()) { r.ok = false; break; }
      }
    }
  }
  if (!r.ok || r.at != s.size() || maps.empty()) return fail("the file is damaged");

  std::lock_guard<std::mutex> mm(atlas.mappingMutex);
  std::lock_guard<std::mutex> lk(atlas.mutex);
  Map* first = nullptr;
  for (auto& m : maps) {
    cv::parallel_for_(cv::Range(0, int(m.kfs.size())), [&](const cv::Range& q) {
      for (int i = q.start; i < q.end; ++i) {
        auto& d = m.kfs[size_t(i)].f;
        voc_.transform(d.desc, d.bow, d.fv);
        d.buildGrid(cams_);
      }
    });
    Map* map = atlas.newMap();
    map->saved = true;
    if (!first) first = map;
    std::vector<KeyFrame*> k;
    for (auto& x : m.kfs) k.push_back(atlas.createKeyFrame(x.f, -1));
    map->root = k[size_t(m.root)];
    for (size_t i = 0; i < k.size(); ++i) {
      k[i]->processed = true;
      if (m.kfs[i].parent >= 0) atlas.setParent(k[i], k[size_t(m.kfs[i].parent)]);
      for (int o : m.kfs[i].loops)
        if (o >= 0) k[i]->loopEdges.insert(k[size_t(o)]), k[size_t(o)]->loopEdges.insert(k[i]);
    }
    for (auto& x : m.pts) {
      const auto own = std::find_if(x.obs.begin(), x.obs.end(), [&](auto& o) { return o.first == x.ref; });
      const auto& o0 = own != x.obs.end() ? *own : x.obs.front();
      if (k[size_t(o0.first)]->mps[size_t(o0.second)]) continue;  // one point per feature
      MapPoint* p = atlas.createPoint(x.pos, k[size_t(o0.first)], o0.second);
      for (auto& [a, i] : x.obs)
        if (!k[size_t(a)]->mps[size_t(i)]) atlas.observe(p, k[size_t(a)], i);
      p->visible = std::max(1, x.visible), p->found = std::max(1, x.found);
      p->firstKf = p->lastSeenKf = k.back()->id;
      atlas.refreshPoint(p);
    }
    for (auto* q : k) atlas.updateConnections(q), atlas.db.add(q);
  }
  // Start as if tracking had just been lost in the first map: the first images are looked up in it.
  atlas.active = first;
  lastKf_ = *first->kfs.rbegin();
  state_ = State::Lost;
  lostSince_ = -1;
  hasVelocity_ = false;
  char t[120];
  std::snprintf(t, sizeof t, "loaded %zu maps, map 0 with %zu keyframes and %zu points", maps.size(), first->kfs.size(), first->mps.size());
  event(t);
  return true;
}
}  // namespace revisia
