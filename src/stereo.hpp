// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "orb.hpp"
namespace revisia {
struct OrbImage {
  std::vector<cv::Mat> pyramid;
  std::vector<cv::KeyPoint> kps;
  std::vector<Desc> desc;
};
// Disparity of every left keypoint in pixels of the full image, -1 without a match [B] Sec. III-A.
// The images must be rectified: a point lies on the same row in both.
std::vector<float> matchStereo(const OrbImage& left, const OrbImage& right, const Camera& cam, const Config& cfg);
}  // namespace revisia
