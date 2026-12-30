// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "matcher.hpp"

#include <opencv2/core/utility.hpp>
namespace revisia {
std::vector<int> searchProjected(const FrameData& f, const SE3& T, const std::vector<MapPoint*>& pts,
                                 const Cameras& cams, const Config& cfg, const ProjSearch& s,
                                 std::vector<char>* visible) {
  std::vector<int> out(pts.size(), -1);
  if (visible) visible->assign(pts.size(), 0);
  std::vector<int> owner(f.kps.size(), -1), dist(f.kps.size(), 999);
  std::vector<Vec3> centers;
  for (auto& cam : cams) centers.push_back(cam.center(T));
  const double logS = std::log(cfg.scale);
  // The best keypoint of every point on its own, then in order who gets it.
  std::vector<std::pair<int, int>> found(pts.size(), {-1, 999});  // keypoint, distance
  const auto look = [&](size_t i) {
    const MapPoint* p = pts[i];
    if (!p || p->bad) return;
    const Vec3 pr = T * p->pos;
    auto& [match, md] = found[i];
    for (size_t c = 0; c < cams.size(); ++c) {  // where cameras overlap, the best one counts
      const Camera& cam = cams[c];
      const Vec3 pc = cam.fromRig(pr);
      if (pc.z() < 0.05) continue;
      const Vec3 uv = cam.project(pc);
      if (!cam.inImage(uv.x(), uv.y())) continue;
      const Vec3 ray = p->pos - centers[c];
      const double d = ray.norm();
      const double dMax = p->dMax * cam.zoom;
      if (d < p->dMin * cam.zoom / 1.2 || d > dMax * 1.2) continue;
      if (ray.dot(p->normal) < 0.5 * d) continue;  // 60 degrees
      if (visible) (*visible)[i] = 1;
      const int L = std::clamp(int(std::lround(std::log(dMax / d) / logS)), 0, cfg.levels - 1);
      const double r = s.radius * std::pow(cfg.scale, L);
      int best = -1, bd = 999, bl = -1, sd = 999, sl = -1;
      f.forArea(c, uv.x(), uv.y(), r, L - 1, L + 1, [&](int k) {
        if (s.onlyFree && f.mps[k] && !f.mps[k]->bad) return;
        if (f.uR[k] >= 0 && std::abs(f.uR[k] - uv.z()) > r) return;
        const int h = hamming(p->desc, f.desc[k]);
        if (h < bd) sd = bd, sl = bl, bd = h, bl = f.kps[k].octave, best = k;
        else if (h < sd) sd = h, sl = f.kps[k].octave;
      });
      if (best < 0 || bd > s.maxHamming) continue;
      if (bl == sl && bd > s.ratio * sd) continue;
      if (bd < md) match = best, md = bd;
    }
  };
  if (pts.size() * cams.size() < 4000) {
    for (size_t i = 0; i < pts.size(); ++i) look(i);
  } else {
    cv::parallel_for_(cv::Range(0, int(pts.size())), [&](const cv::Range& r) {
      for (int i = r.start; i < r.end; ++i) look(size_t(i));
    }, 8);
  }
  for (size_t i = 0; i < pts.size(); ++i) {
    const auto [match, md] = found[i];
    if (match < 0 || md >= dist[match]) continue;
    if (owner[match] >= 0) out[size_t(owner[match])] = -1;
    owner[match] = int(i);
    dist[match] = md;
    out[i] = match;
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
  // Keep the matches whose rotation lies near the most common one. Each pair of cameras has its own.
  const size_t nb = std::max<size_t>(1, b.grids.size()), pairs = std::max<size_t>(1, a.grids.size()) * nb;
  std::vector<std::array<int, 36>> hists(pairs, std::array<int, 36>{});
  const auto pairOf = [&](int i, size_t j) { return size_t(a.cam[size_t(i)]) * nb + b.cam[j]; };
  auto rot = [&](int i, int j) {
    float d = a.kps[i].angle - b.kps[j].angle;
    return d < 0 ? d + 360.f : d;
  };
  for (size_t j = 0; j < owner.size(); ++j)
    if (owner[j] >= 0) ++hists[pairOf(owner[j], j)][int(rot(owner[j], int(j)) / 10) % 36];
  std::vector<int> peaks(pairs, 0);
  for (size_t q = 0; q < pairs; ++q) {
    const auto& hist = hists[q];
    int pv = -1;
    for (int h = 0; h < 36; ++h) {
      const int v = hist[(h + 35) % 36] + hist[h] + hist[(h + 1) % 36];
      if (v > pv) pv = v, peaks[q] = h;
    }
  }
  std::vector<std::pair<int, int>> out;
  for (size_t j = 0; j < owner.size(); ++j) {
    if (owner[j] < 0) continue;
    float d = std::abs(rot(owner[j], int(j)) - (peaks[pairOf(owner[j], j)] * 10 + 5));
    if (std::min(d, 360 - d) <= 25) out.push_back({owner[j], int(j)});
  }
  return out;
}
}  // namespace revisia
