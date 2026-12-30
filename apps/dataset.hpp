// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>

#include "common.hpp"
struct Entry { double ts; std::string rgb, second; };
inline std::vector<std::pair<double, std::string>> readList(const std::string& p) {
  std::vector<std::pair<double, std::string>> v;
  std::ifstream f(p);
  std::string l;
  while (std::getline(f, l)) {
    if (l.empty() || l[0] == '#') continue;
    std::istringstream s(l);
    double t;
    std::string n;
    if (s >> t >> n) v.push_back({t, n});
  }
  return v;
}
// Colour and depth images of a TUM-format folder paired by the nearest time, at most 20 ms apart.
// Stereo: the right images are listed in right.txt.
inline std::vector<Entry> readTum(const std::string& dir, bool stereo = false) {
  const auto c = readList(dir + "/rgb.txt"), d = readList(dir + (stereo ? "/right.txt" : "/depth.txt"));
  std::vector<Entry> out;
  size_t j = 0;
  for (auto& [t, n] : c) {
    while (j + 1 < d.size() && std::abs(d[j + 1].first - t) <= std::abs(d[j].first - t)) ++j;
    if (!d.empty() && std::abs(d[j].first - t) < 0.02) out.push_back({t, dir + "/" + n, dir + "/" + d[j].second});
  }
  return out;
}
struct Rig { revisia::Camera cam; double depthScale = 0.0002, zMin = 0.3, zMax = 10; };
inline bool readRig(const std::string& p, Rig& r) {
  std::ifstream f(p);
  std::string l, all;
  while (std::getline(f, l))
    if (l.empty() || l[0] != '#') all += l + "\n";
  std::istringstream s(all);
  auto& c = r.cam;
  s >> c.fx >> c.fy >> c.cx >> c.cy;
  for (auto& k : c.dist) s >> k;
  s >> c.width >> c.height >> r.depthScale >> r.zMin >> r.zMax >> c.baseline;
  return bool(s);
}
inline bool readPair(const Entry& e, const Rig& r, cv::Mat& gray, cv::Mat& second) {
  gray = cv::imread(e.rgb, cv::IMREAD_GRAYSCALE);
  if (r.cam.stereo) {
    second = cv::imread(e.second, cv::IMREAD_GRAYSCALE);
    return !gray.empty() && gray.size() == second.size();
  }
  const cv::Mat d = cv::imread(e.second, cv::IMREAD_UNCHANGED);
  if (gray.empty() || d.empty()) return false;
  d.convertTo(second, CV_32F, r.depthScale);
  second.setTo(0, (second < float(r.zMin)) | (second > float(r.zMax)));
  return true;
}
