// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "stereo.hpp"

namespace revisia {
namespace {
// The inner loops are built twice; the processor decides at the start which one is used. Whole numbers
// only, so the result is the same.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define REVISIA_WIDE __attribute__((target_clones("avx2", "default")))
#else
#define REVISIA_WIDE
#endif

constexpr int kHalf = 5;  // [own] patch of 11 x 11 pixels at the scale level of the feature

// Sum of the products of the (side x side) patch a with the one around each of `count` neighbouring places.
// rows[y] is the first pixel of row y of the patch around the first place.
template <int side, int fixed>
inline __attribute__((always_inline)) void sumProducts(const uint8_t* a, const uchar* const* rows, int count, int* __restrict ab) {
  const int n = fixed ? fixed : count;
  for (int i = 0; i < n; ++i) ab[i] = 0;
  for (int y = 0; y < side; ++y)
    for (int j = 0; j < side; ++j) {
      const unsigned short p = *a++;
      const uchar* __restrict q = rows[y] + j;
      for (int i = 0; i < n; ++i) ab[i] += (unsigned short)(p * q[i]);
    }
}
REVISIA_WIDE void products11x16(const uint8_t* a, const uchar* const* rows, int* ab) { sumProducts<11, 16>(a, rows, 16, ab); }
REVISIA_WIDE void products11(const uint8_t* a, const uchar* const* rows, int count, int* ab) { sumProducts<11, 0>(a, rows, count, ab); }
REVISIA_WIDE void products9(const uint8_t* a, const uchar* const* rows, int count, int* ab) { sumProducts<9, 0>(a, rows, count, ab); }

// Sums of the pixels and of their squares over the same patches. The buffers hold count + side numbers.
REVISIA_WIDE void sumPixels(const uchar* const* rows, int side, int count, int* __restrict b, int* __restrict bb) {
  const int width = count + side - 1;
  for (int i = 0; i < width; ++i) b[i] = bb[i] = 0;
  for (int y = 0; y < side; ++y) {
    const uchar* __restrict r = rows[y];
    for (int i = 0; i < width; ++i) {
      const unsigned short q = r[i];
      b[i] += q, bb[i] += (unsigned short)(q * q);
    }
  }
  int s = 0, ss = 0;
  for (int i = 0; i < side - 1; ++i) s += b[i], ss += bb[i];
  for (int i = 0; i < count; ++i) {
    const int first = b[i], first2 = bb[i];
    s += b[i + side - 1], ss += bb[i + side - 1];
    b[i] = s, bb[i] = ss;
    s -= first, ss -= first2;
  }
}

// Position x in the right image where the patch around (u, v) of the left one is found, starting from x.
// Both patches are compared without their mean, so that a different exposure does not matter.
// [B] asks for a "patch correlation". A parabola through the scores of whole pixels pulls the result
// towards whole pixels; Gauss-Newton steps on the interpolated image do not.
bool refine(const cv::Mat& L, const cv::Mat& R, int u, int v, double& x, const Config& cfg) {
  constexpr int side = 2 * kHalf + 1, n = side * side;
  if (u < kHalf || v < kHalf || u + kHalf >= L.cols || v + kHalf >= L.rows || v + kHalf >= R.rows) return false;
  std::array<float, n> a, b, g;
  std::array<uint8_t, n> whole;
  float ma = 0;
  for (int i = 0, y = -kHalf; y <= kHalf; ++y)
    for (int j = -kHalf; j <= kHalf; ++j, ++i) ma += a[i] = whole[size_t(i)] = L.at<uchar>(v + y, u + j);
  ma /= n;
  float va = 0;
  for (float& p : a) p -= ma, va += p * p;
  const int c0 = int(std::lround(x)), range = cfg.stereoSearch;
  int best = -1;
  float s = -1;
  const int from = std::max(kHalf, c0 - range), count = std::min(R.cols - kHalf - 1, c0 + range) - from + 1;
  if (count <= 0 || count > 32) return false;
  std::array<const uchar*, side> rows;
  for (int y = 0; y < side; ++y) rows[size_t(y)] = R.ptr<uchar>(v - kHalf + y) + from - kHalf;
  std::array<int, 32 + side> sb, sbb;
  std::array<int, 32> sab;
  sumPixels(rows.data(), side, count, sb.data(), sbb.data());
  if (count <= 16 && from + 16 + kHalf <= R.cols) products11x16(whole.data(), rows.data(), sab.data());
  else products11(whole.data(), rows.data(), count, sab.data());
  for (int i = 0; i < count; ++i) {  // normalised correlation at whole pixels
    const float mb = float(sb[size_t(i)]), vb = float(sbb[size_t(i)]) - mb * mb / n;
    const float q = vb > 0 ? (float(sab[size_t(i)]) - ma * mb) / std::sqrt(vb * va) : -1.f;
    if (q > s) s = q, best = from + i;
  }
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

constexpr int kRow = 4;  // [own] patch of 9 x 9 pixels for the search along the row

// Normalised correlation of the patch around (u, v) of A with those around (from + i, v) of B, for all i < count.
void correlateRow(const cv::Mat& A, const cv::Mat& B, int u, int v, int from, int count, std::vector<float>& out) {
  constexpr int side = 2 * kRow + 1, n = side * side;
  thread_local std::vector<int> ab, b, bb;
  ab.resize(size_t(count)), b.resize(size_t(count + side)), bb.resize(size_t(count + side));
  std::array<uint8_t, n> a;
  std::array<const uchar*, side> rows;
  int sa = 0, aa = 0;
  for (int y = 0, i = 0; y < side; ++y) {
    const uchar* p = A.ptr<uchar>(v - kRow + y) + u - kRow;
    rows[size_t(y)] = B.ptr<uchar>(v - kRow + y) + from - kRow;
    for (int j = 0; j < side; ++j, ++i) a[size_t(i)] = p[j], sa += p[j], aa += p[j] * p[j];
  }
  products9(a.data(), rows.data(), count, ab.data());
  sumPixels(rows.data(), side, count, b.data(), bb.data());
  out.resize(size_t(count));
  const float va = float(n * aa - sa * sa);
  for (size_t i = 0; i < size_t(count); ++i) {
    const float vb = float(n * bb[i] - b[i] * b[i]);
    out[i] = va > 0 && vb > 0 ? float(n * ab[i] - sa * b[i]) / std::sqrt(va * vb) : -1;
  }
}

// Disparity (px of the full image) of a feature found by searching its whole row, or -1. A place that looks
// nearly as good elsewhere, or that fits another place of the left image better, is no match.
double searchRow(const OrbImage& left, const OrbImage& right, const cv::KeyPoint& k, double dMin, double dMax, const Config& cfg) {
  const int l = std::min(cfg.levels - 1, std::max(k.octave, cfg.stereoRowLevel));
  const double s = std::pow(cfg.scale, l);
  const cv::Mat &A = left.pyramid[size_t(l)], &B = right.pyramid[size_t(l)];
  const int u = int(std::lround((k.pt.x + 0.5) / s - 0.5)), v = int(std::lround((k.pt.y + 0.5) / s - 0.5));
  if (u < kRow || v < kRow || u + kRow >= A.cols || v + kRow >= A.rows) return -1;
  // Half as far again as allowed: what is too near is then found there and not mistaken for something else.
  const int near = int(std::ceil(1.5 * dMax / s)) + 1, far = std::max(0, int(std::floor(dMin / s)) - 1);
  const int from = std::max(kRow, u - near), to = u - far;
  if (to < from) return -1;
  thread_local std::vector<float> q;
  correlateRow(A, B, u, v, from, to - from + 1, q);
  const int best = int(std::max_element(q.begin(), q.end()) - q.begin());
  const float score = q[size_t(best)];
  if (score < 0.5f) return -1;
  float other = -1;
  for (int i = 0; i < int(q.size()); ++i)
    if (std::abs(i - best) > 2) other = std::max(other, q[size_t(i)]);
  if (1 - score > cfg.stereoRowRatio * (1 - other)) return -1;
  const int c = from + best, back = std::max(kRow, c + far), end = std::min(A.cols - kRow - 1, c + near);
  if (back > end) return -1;
  correlateRow(B, A, c, v, back, end - back + 1, q);
  if (std::abs(back + int(std::max_element(q.begin(), q.end()) - q.begin()) - u) > 1) return -1;
  return (u - c) * s;
}
}  // namespace

std::vector<float> matchStereo(const OrbImage& left, const OrbImage& right, const Camera& cam, const Config& cfg) {
  std::vector<float> out(left.kps.size(), -1);
  if (cfg.stereoByRow && right.pyramid.size() != left.pyramid.size()) return out;
  std::vector<std::vector<int>> rows(size_t(cam.height));
  for (size_t j = 0; j < right.kps.size(); ++j) {
    const int y = cvRound(right.kps[j].pt.y);
    if (y >= 0 && y < cam.height) rows[size_t(y)].push_back(int(j));
  }
  const double dMin = cam.bf() / cam.zMax, dMax = cam.bf() / cam.zMin;
  cv::parallel_for_(cv::Range(0, int(left.kps.size())), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      const auto& k = left.kps[size_t(i)];
      const double s = std::pow(cfg.scale, k.octave);
      const size_t l = size_t(k.octave);
      const auto toLevel = [&](float p) { return (p + 0.5) / s - 0.5; };
      double x = 0;
      if (cfg.stereoByRow) {
        const double d = searchRow(left, right, k, dMin, dMax, cfg);
        if (d < 0) continue;
        x = toLevel(float(k.pt.x - d));
      } else {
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
      x = toLevel(right.kps[size_t(best)].pt.x);
      }
      const double u = toLevel(k.pt.x);
      const int ui = int(std::lround(u));
      // The search along the row has compared a large patch already.
      if (!(cfg.stereoByRow && k.octave > 0) && !refine(left.pyramid[l], right.pyramid[l], ui, int(std::lround(toLevel(k.pt.y))), x, cfg)) continue;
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
