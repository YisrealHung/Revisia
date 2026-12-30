// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "stereo.hpp"

namespace revisia {
namespace {
constexpr int kHalf = 5;  // [own] patch of 11 x 11 pixels at the scale level of the feature

// Position x in the right image where the patch around (u, v) of the left one is found, starting from x.
// Both patches are compared without their mean, so that a different exposure does not matter.
// [B] asks for a "patch correlation". A parabola through the scores of whole pixels pulls the result
// towards whole pixels; Gauss-Newton steps on the interpolated image do not.
bool refine(const cv::Mat& L, const cv::Mat& R, int u, int v, double& x, const Config& cfg) {
  constexpr int side = 2 * kHalf + 1, n = side * side;
  if (u < kHalf || v < kHalf || u + kHalf >= L.cols || v + kHalf >= L.rows || v + kHalf >= R.rows) return false;
  std::array<float, n> a, b, g;
  float ma = 0;
  for (int i = 0, y = -kHalf; y <= kHalf; ++y)
    for (int j = -kHalf; j <= kHalf; ++j, ++i) ma += a[i] = L.at<uchar>(v + y, u + j);
  ma /= n;
  float va = 0;
  for (float& p : a) p -= ma, va += p * p;
  const auto score = [&](int c) {  // normalised correlation at whole pixels
    float mb = 0, sb = 0, ab = 0;
    for (int i = 0, y = -kHalf; y <= kHalf; ++y) {
      const uchar* p = R.ptr<uchar>(v + y) + c - kHalf;
      for (int j = 0; j < side; ++j, ++i) mb += p[j], sb += float(p[j]) * p[j], ab += a[i] * p[j];
    }
    sb -= mb * mb / n;
    return sb > 0 ? ab / std::sqrt(sb * va) : -1.f;
  };
  const int c0 = int(std::lround(x)), range = cfg.stereoSearch;
  int best = -1;
  float s = -1;
  for (int c = std::max(kHalf, c0 - range); c <= std::min(R.cols - kHalf - 1, c0 + range); ++c)
    if (const float q = score(c); q > s) s = q, best = c;
  if (best < 0 || std::abs(best - c0) == range) return false;  // the best place is outside
  x = best;
  float ncc = 0;
  for (int it = 0; it < 8; ++it) {
    const int c = int(std::floor(x));
    if (c - kHalf < 1 || c + kHalf + 2 >= R.cols) return false;
    const float f = float(x - c);
    float mb = 0, mg = 0;
    for (int i = 0, y = -kHalf; y <= kHalf; ++y) {
      const uchar* p = R.ptr<uchar>(v + y) + c - kHalf;
      for (int j = 0; j < side; ++j, ++i) {
        b[i] = (1 - f) * p[j] + f * p[j + 1];
        g[i] = 0.5f * ((1 - f) * (p[j + 1] - p[j - 1]) + f * (p[j + 2] - p[j]));
        mb += b[i], mg += g[i];
      }
    }
    mb /= n, mg /= n;
    float vb = 0, ab = 0, gg = 0, ga = 0, gb = 0;
    for (int i = 0; i < n; ++i) {
      const float q = b[i] - mb, h = g[i] - mg;
      vb += q * q, ab += a[i] * q, gg += h * h, ga += h * a[i], gb += h * q;
    }
    if (vb <= 0 || gg < cfg.stereoMinGradient * n) return false;  // an edge along the row fixes no position
    ncc = ab / std::sqrt(va * vb);
    const double d = (ga * std::sqrt(vb / va) - gb) / gg;  // equal contrast for both patches
    x += d;
    if (std::abs(x - best) > 1.5) return false;
    if (std::abs(d) < 0.01) break;
  }
  return ncc >= cfg.stereoMinCorrelation;
}
}  // namespace

std::vector<float> matchStereo(const OrbImage& left, const OrbImage& right, const Camera& cam, const Config& cfg) {
  std::vector<float> out(left.kps.size(), -1);
  std::vector<std::vector<int>> rows(size_t(cam.height));
  for (size_t j = 0; j < right.kps.size(); ++j) {
    const int y = cvRound(right.kps[j].pt.y);
    if (y >= 0 && y < cam.height) rows[size_t(y)].push_back(int(j));
  }
  const double dMin = cam.bf() / cfg.stereoMaxDepth, dMax = cam.bf() / cfg.stereoMinDepth;
  cv::parallel_for_(cv::Range(0, int(left.kps.size())), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      const auto& k = left.kps[size_t(i)];
      const double s = std::pow(cfg.scale, k.octave);
      const int tol = int(std::ceil(1.5 * s));  // [own] both corners are whole pixels of their level
      int best = -1, bd = 999, sd = 999;
      const auto near = [&](int j) { return std::abs(right.kps[size_t(j)].pt.x - right.kps[size_t(best)].pt.x) < 2 * s; };
      for (int y = std::max(0, cvRound(k.pt.y) - tol); y <= std::min(cam.height - 1, cvRound(k.pt.y) + tol); ++y)
        for (int j : rows[size_t(y)]) {
          const auto& r = right.kps[size_t(j)];
          const double d = k.pt.x - r.pt.x;
          if (std::abs(r.octave - k.octave) > 1 || d < dMin - 2 * s || d > dMax + 2 * s) continue;
          const int h = hamming(left.desc[size_t(i)], right.desc[size_t(j)]);
          if (h < bd) {  // the same corner found again nearby or at the next level is no rival
            if (best >= 0 && !near(j)) sd = bd;
            bd = h, best = j;
          } else if (h < sd && !near(j)) sd = h;
        }
      if (best < 0 || bd > cfg.hammingStrict || bd > cfg.ratioGuided * sd) continue;
      const auto toLevel = [&](float p) { return (p + 0.5) / s - 0.5; };
      const double u = toLevel(k.pt.x);
      double x = toLevel(right.kps[size_t(best)].pt.x);
      const size_t l = size_t(k.octave);
      const int ui = int(std::lround(u));
      if (!refine(left.pyramid[l], right.pyramid[l], ui, int(std::lround(toLevel(k.pt.y))), x, cfg)) continue;
      double d = (ui - x) * s;
      // The patch of a coarse level is large (40 px at level 7) and next to a depth edge it takes in the
      // foreground, which looks nearer than the point is. A finer level sees less of it.
      if (const int fine = std::max(0, k.octave - cfg.stereoFinerLevels); fine < k.octave) {
        const double q = std::pow(cfg.scale, fine);
        const int uf = int(std::lround((k.pt.x + 0.5) / q - 0.5)), vf = int(std::lround((k.pt.y + 0.5) / q - 0.5));
        double xf = uf - d / q;
        if (!refine(left.pyramid[size_t(fine)], right.pyramid[size_t(fine)], uf, vf, xf, cfg)) continue;
        d = (uf - xf) * q;
      }
      if (d >= dMin && d <= dMax) out[size_t(i)] = float(d);
    }
  }, 4);
  return out;
}
}  // namespace revisia
