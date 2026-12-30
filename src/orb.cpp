// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "orb.hpp"

#include <cstring>
#include <numeric>
#include <opencv2/imgproc.hpp>
namespace revisia {
namespace {
constexpr int kBorder = 19;  // room for the 31 px orientation and descriptor patch
constexpr int kHalf = 15;
}  // namespace

OrbExtractor::OrbExtractor(const Config& c) : cfg_(c) {
  const double f = 1.0 / c.scale;
  double n = c.features * (1 - f) / (1 - std::pow(f, c.levels));
  for (int l = 0; l < c.levels; ++l, n *= f) {
    quota_.push_back(std::max(1, int(std::lround(n))));
    scale_.push_back(std::pow(c.scale, float(l)));
    orb_.push_back(cv::ORB::create(100000, 1.2f, 1, kBorder, 0, 2, cv::ORB::FAST_SCORE, 31, 20));
  }
  for (int v = 0; v <= kHalf; ++v) umax_.push_back(int(std::sqrt(kHalf * kHalf - v * v + 0.5)));
}

void OrbExtractor::level(const cv::Mat& img, int l, std::vector<cv::KeyPoint>& kps,
                         std::vector<Desc>& desc) {
  const int w = img.cols - 2 * kBorder, h = img.rows - 2 * kBorder;
  if (w < 20 || h < 20) return;
  const double side = std::sqrt(double(w) * h * cfg_.cornersPerCell / quota_[l]);
  const int nx = std::max(1, int(w / side)), ny = std::max(1, int(h / side));
  std::vector<std::vector<cv::KeyPoint>> cells(size_t(nx) * ny);
  for (int y = 0; y < ny; ++y)
    for (int x = 0; x < nx; ++x) {
      const int x0 = kBorder + x * w / nx, x1 = kBorder + (x + 1) * w / nx;
      const int y0 = kBorder + y * h / ny, y1 = kBorder + (y + 1) * h / ny;
      const cv::Mat roi = img(cv::Range(y0 - 3, y1 + 3), cv::Range(x0 - 3, x1 + 3));
      auto& c = cells[size_t(y) * nx + x];
      cv::FAST(roi, c, cfg_.fastThreshold, true);
      if (int(c.size()) < cfg_.cornersPerCell) cv::FAST(roi, c, cfg_.fastThresholdMin, true);
      for (auto& k : c) k.pt += cv::Point2f(float(x0 - 3), float(y0 - 3));
      std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return a.response > b.response; });
    }
  // Smallest per-cell cap that reaches the quota, so that full cells make up for empty ones.
  size_t cap = 1, total = 0, most = 0;
  for (auto& c : cells) most = std::max(most, c.size());
  for (; cap <= most; ++cap) {
    total = 0;
    for (auto& c : cells) total += std::min(cap, c.size());
    if (int(total) >= quota_[l]) break;
  }
  std::vector<cv::KeyPoint> last;
  for (auto& c : cells)
    for (size_t i = 0; i < std::min(cap, c.size()); ++i) (i + 1 == cap ? last : kps).push_back(c[i]);
  std::sort(last.begin(), last.end(), [](auto& a, auto& b) { return a.response > b.response; });
  for (auto& k : last)
    if (int(kps.size()) < quota_[l]) kps.push_back(k);

  // Orientation by the intensity centroid of the round patch.
  for (size_t i = 0; i < kps.size(); ++i) {
    const int cx = cvRound(kps[i].pt.x), cy = cvRound(kps[i].pt.y);
    int m10 = 0, m01 = 0;
    for (int v = -kHalf; v <= kHalf; ++v) {
      const uchar* p = img.ptr<uchar>(cy + v) + cx;
      int row = 0;
      for (int u = -umax_[std::abs(v)]; u <= umax_[std::abs(v)]; ++u) { m10 += u * p[u]; row += p[u]; }
      m01 += v * row;
    }
    kps[i].angle = cv::fastAtan2(float(m01), float(m10));
    kps[i].octave = 0;
    kps[i].class_id = int(i);
    kps[i].size = 31;
  }
  cv::Mat d;
  orb_[l]->compute(img, kps, d);
  desc.resize(kps.size());
  for (size_t i = 0; i < kps.size(); ++i) {
    std::memcpy(desc[i].data(), d.ptr(int(i)), 32);
    kps[i].octave = l;
    // cv::resize maps pixel centres, so level coordinates need the half-pixel shift.
    kps[i].pt = (kps[i].pt + cv::Point2f(0.5f, 0.5f)) * scale_[l] - cv::Point2f(0.5f, 0.5f);
    kps[i].size = 31 * scale_[l];
  }
}

std::vector<cv::Mat> OrbExtractor::makePyramid(const cv::Mat& gray) const {
  std::vector<cv::Mat> pyr{gray};
  for (int l = 1; l < cfg_.levels; ++l) {
    cv::Mat m;
    cv::resize(pyr.back(), m, cv::Size(cvRound(gray.cols / scale_[l]), cvRound(gray.rows / scale_[l])), 0, 0,
               cv::INTER_LINEAR);
    pyr.push_back(m);
  }
  return pyr;
}

void OrbExtractor::extract(const cv::Mat& gray, std::vector<cv::KeyPoint>& kps, std::vector<Desc>& desc,
                           std::vector<cv::Mat>* pyramid) {
  std::vector<cv::Mat> pyr = makePyramid(gray);
  std::vector<std::vector<cv::KeyPoint>> k(cfg_.levels);
  std::vector<std::vector<Desc>> d(cfg_.levels);
  cv::parallel_for_(cv::Range(0, cfg_.levels), [&](const cv::Range& r) {
    for (int l = r.start; l < r.end; ++l) level(pyr[l], l, k[l], d[l]);
  }, 4);
  kps.clear();
  desc.clear();
  for (int l = 0; l < cfg_.levels; ++l) {
    kps.insert(kps.end(), k[l].begin(), k[l].end());
    desc.insert(desc.end(), d[l].begin(), d[l].end());
  }
  if (pyramid) *pyramid = std::move(pyr);
}
}  // namespace revisia
