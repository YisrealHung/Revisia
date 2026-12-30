// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <opencv2/features2d.hpp>

#include "common.hpp"
namespace revisia {
// ORB features spread over the image as in [A] Sec. V-A: a grid per scale level, a lower FAST
// threshold where a cell has too few corners, and a per-cell quota that adapts to empty cells.
class OrbExtractor {
 public:
  explicit OrbExtractor(const Config& c);
  std::vector<cv::Mat> makePyramid(const cv::Mat& gray) const;
  void extract(const cv::Mat& gray, std::vector<cv::KeyPoint>& kps, std::vector<Desc>& desc,
               std::vector<cv::Mat>* pyramid = nullptr);

 private:
  void level(const cv::Mat& img, int l, std::vector<cv::KeyPoint>& kps, std::vector<Desc>& desc);
  Config cfg_;
  std::vector<int> quota_;
  std::vector<float> scale_;
  std::vector<cv::Ptr<cv::ORB>> orb_;
  std::vector<int> umax_;
};
}  // namespace revisia
