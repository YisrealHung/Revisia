// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <functional>

#include "map.hpp"
namespace revisia {
struct ProjSearch {
  float radius = 4;       // pixels at level 0, grows with the predicted level
  int maxHamming = 85;
  float ratio = 0.85f;
  bool onlyFree = true;   // skip keypoints that already have a map point
};
// Guided search: project points with T and find the best keypoint near each ([A] Sec. V-D, the
// five checks), in every camera. Returns the keypoint index per point or -1; a keypoint is used at most once.
std::vector<int> searchProjected(const FrameData& f, const SE3& T, const std::vector<MapPoint*>& pts,
                                 const Cameras& cams, const Config& cfg, const ProjSearch& s,
                                 std::vector<char>* visible = nullptr);

using KpFilter = std::function<bool(int)>;
using PairFilter = std::function<bool(int, int)>;
// Descriptor matching inside common vocabulary nodes with a check that all matches turn alike.
std::vector<std::pair<int, int>> searchByBow(const FrameData& a, const FrameData& b, const KpFilter& useA,
                                             const KpFilter& useB, int maxHamming, float ratio,
                                             const PairFilter& pairOk = nullptr);
}  // namespace revisia
