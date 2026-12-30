// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <fstream>
#include <future>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <string>

#include "system.hpp"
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
struct Source { std::string dir; double depthScale = 0.0002, zMin = 0.3, zMax = 10; };
struct Rig { revisia::Cameras cams; std::vector<Source> from; };
inline std::string withoutComments(const std::string& p) {
  std::ifstream f(p);
  std::string l, all;
  while (std::getline(f, l))
    if (l.empty() || l[0] != '#') all += l + "\n";
  return all;
}
inline bool readCamera(const std::string& p, revisia::Camera& c, Source& r) {
  std::istringstream s(withoutComments(p));
  s >> c.fx >> c.fy >> c.cx >> c.cy;
  for (auto& k : c.dist) s >> k;
  s >> c.width >> c.height >> r.depthScale >> r.zMin >> r.zMax >> c.baseline;
  c.zMin = r.zMin, c.zMax = r.zMax;
  return bool(s);
}
// The file of one camera, or of a rig: one line per camera, the first being the one whose pose is reported,
//   camera NAME FILE x y z qx qy qz qw [stereo]
// with the pose of the camera in any frame common to all. FILE lies next to the rig file; the images are
// in FOLDER/NAME. Returns what is wrong, or nothing.
inline std::string readRig(const std::string& p, const std::string& folder, bool stereo, Rig& r) {
  std::istringstream s(withoutComments(p));
  std::string l;
  std::vector<revisia::SE3> Twc;
  if (!(s >> l)) return "cannot read " + p;
  if (l != "camera") {
    r.cams.resize(1), r.from.resize(1);
    r.from[0].dir = folder;
    if (!readCamera(p, r.cams[0], r.from[0])) return "cannot read " + p;
    r.cams[0].stereo = stereo;
  } else {
    s.seekg(0);
    while (std::getline(s, l)) {
      if (l.find_first_not_of(" \t\r") == std::string::npos) continue;
      std::istringstream f(l);
      std::string word, name, file, kind;
      double v[7];
      f >> word >> name >> file;
      for (double& x : v) f >> x;
      const revisia::Quat q(v[6], v[3], v[4], v[5]);
      if (!f || word != "camera" || std::abs(q.norm() - 1) > 1e-3) return "cannot understand the line: " + l;
      if (f >> kind && kind != "stereo") return "cannot understand the line: " + l;
      r.cams.emplace_back(), r.from.emplace_back();
      const auto slash = p.find_last_of('/');
      const std::string path = file[0] == '/' || slash == std::string::npos ? file : p.substr(0, slash + 1) + file;
      if (!readCamera(path, r.cams.back(), r.from.back())) return "cannot read " + path;
      r.cams.back().stereo = stereo || kind == "stereo";
      r.from.back().dir = folder + "/" + name;
      Twc.push_back(revisia::SE3(q, {v[0], v[1], v[2]}));
    }
    if (r.cams.size() > 4) return "at most four cameras";
    r.cams = revisia::makeRig(r.cams, Twc);
  }
  for (auto& c : r.cams)
    if (c.stereo)
      for (double k : c.dist)
        if (k != 0) return "stereo needs rectified images, so the distortion must be 0";
  return "";
}
// The images of all cameras at one moment, at most 5 ms apart. A camera without one has empty names.
struct Moment { double ts; std::vector<Entry> views; };
inline std::vector<Moment> readImages(const Rig& r) {
  std::vector<std::pair<Entry, size_t>> all;
  for (size_t c = 0; c < r.cams.size(); ++c)
    for (auto& e : readTum(r.from[c].dir, r.cams[c].stereo)) all.push_back({e, c});
  std::stable_sort(all.begin(), all.end(), [](auto& a, auto& b) { return a.first.ts < b.first.ts; });
  std::vector<Moment> out;
  for (auto& [e, c] : all) {
    if (out.empty() || e.ts - out.back().ts > 0.005 || !out.back().views[c].rgb.empty())
      out.push_back({e.ts, std::vector<Entry>(r.cams.size())});
    out.back().views[c] = e;
  }
  for (auto& m : out)
    if (!m.views[0].rgb.empty()) m.ts = m.views[0].ts;
  return out;
}
inline revisia::View readView(const Entry& e, const revisia::Camera& cam, const Source& r) {
  revisia::View v;
  if (e.rgb.empty()) return v;
  v.gray = cv::imread(e.rgb, cv::IMREAD_GRAYSCALE);
  if (cam.stereo) {
    v.second = cv::imread(e.second, cv::IMREAD_GRAYSCALE);
    return v.gray.size() == v.second.size() ? v : revisia::View();
  }
  const cv::Mat d = cv::imread(e.second, cv::IMREAD_UNCHANGED);
  if (v.gray.empty() || d.empty()) return {};
  d.convertTo(v.second, CV_32F, r.depthScale);
  v.second.setTo(0, (v.second < float(r.zMin)) | (v.second > float(r.zMax)));
  return v;
}
inline std::vector<revisia::View> readViews(const Moment& m, const Rig& r) {
  std::vector<std::future<revisia::View>> others;
  for (size_t c = 1; c < r.cams.size(); ++c)
    others.push_back(std::async(std::launch::async, [&, c] { return readView(m.views[c], r.cams[c], r.from[c]); }));
  std::vector<revisia::View> v{readView(m.views[0], r.cams[0], r.from[0])};
  for (auto& o : others) v.push_back(o.get());
  return v;
}
