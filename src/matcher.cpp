// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "matcher.hpp"
namespace revisia {
std::vector<int> searchProjected(const FrameData& f, const SE3& T, const std::vector<MapPoint*>& pts,
                                 const Camera& cam, const Config& cfg, const ProjSearch& s,
                                 std::vector<char>* visible) {
  std::vector<int> out(pts.size(), -1);
  if (visible) visible->assign(pts.size(), 0);
  std::vector<int> owner(f.kps.size(), -1), dist(f.kps.size(), 999);
  const Vec3 c = T.center();
  const double logS = std::log(cfg.scale);
  for (size_t i = 0; i < pts.size(); ++i) {
    const MapPoint* p = pts[i];
    if (!p || p->bad) continue;
    const Vec3 pc = T * p->pos;
    if (pc.z() < 0.05) continue;
    const Vec3 uv = cam.project(pc);
    if (!cam.inImage(uv.x(), uv.y())) continue;
    const Vec3 ray = p->pos - c;
    const double d = ray.norm();
    if (d < p->dMin / 1.2 || d > p->dMax * 1.2) continue;
    if (ray.dot(p->normal) < 0.5 * d) continue;  // 60 degrees
    if (visible) (*visible)[i] = 1;
    const int L = std::clamp(int(std::lround(std::log(p->dMax / d) / logS)), 0, cfg.levels - 1);
    const double r = s.radius * std::pow(cfg.scale, L);
    int best = -1, bd = 999, bl = -1, sd = 999, sl = -1;
    f.forArea(uv.x(), uv.y(), r, L - 1, L + 1, [&](int k) {
      if (s.onlyFree && f.mps[k] && !f.mps[k]->bad) return;
      if (f.uR[k] >= 0 && std::abs(f.uR[k] - uv.z()) > r) return;
      const int h = hamming(p->desc, f.desc[k]);
      if (h < bd) sd = bd, sl = bl, bd = h, bl = f.kps[k].octave, best = k;
      else if (h < sd) sd = h, sl = f.kps[k].octave;
    });
    if (best < 0 || bd > s.maxHamming) continue;
    if (bl == sl && bd > s.ratio * sd) continue;
    if (bd >= dist[best]) continue;
    if (owner[best] >= 0) out[size_t(owner[best])] = -1;
    owner[best] = int(i);
    dist[best] = bd;
    out[i] = best;
  }
  return out;
}

std::vector<std::pair<int, int>> searchByBow(const FrameData& a, const FrameData& b, const KpFilter& useA,
                                             const KpFilter& useB, int maxHamming, float ratio,
                                             const PairFilter& pairOk) {
  std::vector<int> owner(b.kps.size(), -1), dist(b.kps.size(), 999);
  for (auto& [node, ia] : a.fv) {
    auto it = b.fv.find(node);
    if (it == b.fv.end()) continue;
    for (int i : ia) {
      if (!useA(i)) continue;
      int best = -1, bd = 999, sd = 999;
      for (int j : it->second) {
        const int h = hamming(a.desc[i], b.desc[j]);
        if (h >= sd || !useB(j)) continue;
        if (pairOk && !pairOk(i, j)) continue;
        if (h < bd) sd = bd, bd = h, best = j;
        else sd = h;
      }
      if (best < 0 || bd > maxHamming || bd > ratio * sd || bd >= dist[best]) continue;
      owner[best] = i;
      dist[best] = bd;
    }
  }
  // Keep the matches whose rotation lies near the most common one.
  std::array<int, 36> hist{};
  auto rot = [&](int i, int j) {
    float d = a.kps[i].angle - b.kps[j].angle;
    return d < 0 ? d + 360.f : d;
  };
  for (size_t j = 0; j < owner.size(); ++j)
    if (owner[j] >= 0) ++hist[int(rot(owner[j], int(j)) / 10) % 36];
  int peak = 0, pv = -1;
  for (int h = 0; h < 36; ++h) {
    const int v = hist[(h + 35) % 36] + hist[h] + hist[(h + 1) % 36];
    if (v > pv) pv = v, peak = h;
  }
  std::vector<std::pair<int, int>> out;
  for (size_t j = 0; j < owner.size(); ++j) {
    if (owner[j] < 0) continue;
    float d = std::abs(rot(owner[j], int(j)) - (peak * 10 + 5));
    if (std::min(d, 360 - d) <= 25) out.push_back({owner[j], int(j)});
  }
  return out;
}
}  // namespace revisia
