// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// revisia_run FOLDER RIG VOCAB OUT [--fast] [--sync] [--trace] [--no-loop] [--no-gba] [--split T] [--max N]
//   [--load MAP] [--localize] [--save MAP] [--stereo] [--features N]
// RIG describes one camera, or up to four: see dataset.hpp.
// Frames are fed at camera speed unless --fast or --sync is given.
#include <chrono>
#include <cstdio>
#include <future>
#include <thread>

#include "dataset.hpp"
#include "system.hpp"
using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
static void writePose(FILE* f, double ts, const revisia::SE3& Tcw, int map) {
  const revisia::SE3 T = Tcw.inverse();
  std::fprintf(f, "%.6f %.6f %.6f %.6f %.7f %.7f %.7f %.7f %d\n", ts, T.t.x(), T.t.y(), T.t.z(), T.q.x(), T.q.y(), T.q.z(),
               T.q.w(), map);
}
int main(int argc, char** argv) {
  if (argc < 5) return std::fprintf(stderr, "usage: revisia_run FOLDER RIG VOCAB OUT [options]\n"), 2;
  revisia::Config cfg;
  bool fast = false;
  double split = -1;
  bool stereo = false;
  size_t maxN = SIZE_MAX;
  std::string loadPath, savePath, why;
  for (int i = 5; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--fast") fast = true;
    else if (a == "--sync") cfg.synchronous = fast = true;
    else if (a == "--trace") cfg.trace = true;
    else if (a == "--stereo") stereo = true;
    else if (a == "--no-loop") cfg.loopClosing = false;
    else if (a == "--stereo-features") cfg.stereoByRow = false;
    else if (a == "--loop-drift" && i + 1 < argc) cfg.loopDrift = std::stod(argv[++i]);
    else if (a == "--no-gba") cfg.globalBA = false;
    else if (a == "--kf-min-obs" && i + 1 < argc) cfg.kfRefMinObs = std::stoi(argv[++i]);
    else if (a == "--features" && i + 1 < argc) cfg.features = std::stoi(argv[++i]), cfg.featuresTotal = 4 * cfg.features;
    else if (a == "--split" && i + 1 < argc) split = std::stod(argv[++i]);
    else if (a == "--load" && i + 1 < argc) loadPath = argv[++i];
    else if (a == "--save" && i + 1 < argc) savePath = argv[++i];
    else if (a == "--localize") cfg.localizeOnly = true;
    else if (a == "--max" && i + 1 < argc) maxN = std::stoul(argv[++i]);
    else return std::fprintf(stderr, "unknown option %s\n", a.c_str()), 2;
  }
  if (cfg.localizeOnly && (loadPath.empty() || !savePath.empty()))
    return std::fprintf(stderr, "--localize needs --load and does not change the map, so --save is of no use\n"), 2;
  Rig rig;
  revisia::Vocabulary voc;
  why = readRig(argv[2], argv[1], stereo, rig);
  if (!why.empty()) return std::fprintf(stderr, "%s\n", why.c_str()), 1;
  if (!voc.load(argv[3])) return std::fprintf(stderr, "cannot read vocabulary %s\n", argv[3]), 1;
  auto data = readImages(rig);
  if (data.size() > maxN) data.resize(maxN);
  if (data.empty()) return std::fprintf(stderr, "no images in %s\n", argv[1]), 1;
  revisia::System sys(cfg, rig.cams, voc);
  if (!loadPath.empty()) {
    const auto t = Clock::now();
    if (!sys.loadMap(loadPath, &why)) return std::fprintf(stderr, "cannot load the map: %s\n", why.c_str()), 1;
    std::printf("map loaded in %.0f ms\n", since(t));
  }
  std::vector<double> ms;
  int late = 0, tracked = 0;
  const auto load = [&](size_t i) { return readViews(data[i], rig); };
  auto next = std::async(std::launch::async, load, size_t(0));
  const auto start = Clock::now();
  for (size_t i = 0; i < data.size(); ++i) {
    const auto img = next.get();
    if (i + 1 < data.size()) next = std::async(std::launch::async, load, i + 1);
    if (std::all_of(img.begin(), img.end(), [](auto& v) { return v.gray.empty(); })) continue;
    if (!fast) {
      const auto due = start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(data[i].ts - data[0].ts));
      if (Clock::now() > due + std::chrono::milliseconds(33)) ++late;
      std::this_thread::sleep_until(due);
    }
    if (split > 0 && data[i].ts - data[0].ts >= split) sys.startNewMap(), split = -1;
    const auto t = Clock::now();
    tracked += sys.track(img, data[i].ts).ok;
    ms.push_back(since(t));
  }
  const double wall = since(start) / 1000;
  if (!loadPath.empty()) {
    size_t known = 0;
    double first = -1;
    for (auto& f : sys.log())
      if (f.ok && f.mapId == 0 && f.diag.onMap) {
        if (!known++) first = f.ts - data[0].ts;
      }
    std::printf("on saved map 0: %zu of %zu frames, the first after %.2f s\n", known, sys.log().size(), first);
  }
  sys.finish();
  if (!savePath.empty()) {
    const auto t = Clock::now();
    if (!sys.saveMap(savePath, &why)) return std::fprintf(stderr, "cannot save the map: %s\n", why.c_str()), 1;
    std::printf("map saved in %.0f ms\n", since(t));
    if (why != "1") std::printf("WARNING: %s unconnected maps saved; only poses in map 0 are in its coordinates\n", why.c_str());
  }
  const std::string out = argv[4];
  FILE *on = std::fopen((out + ".on").c_str(), "w"), *ref = std::fopen((out + ".ref").c_str(), "w");
  if (!on || !ref) return std::fprintf(stderr, "cannot write %s\n", argv[4]), 1;
  for (auto& f : sys.log()) {
    if (f.ok) writePose(on, f.ts, f.online, f.mapId);
    revisia::SE3 T;
    int m;
    if (sys.refined(f, T, m)) writePose(ref, f.ts, T, m);
  }
  FILE* csv = std::fopen((out + ".frames.csv").c_str(), "w");
  if (!csv) return std::fprintf(stderr, "cannot write %s\n", argv[4]), 1;
  std::fprintf(csv, "ts,ok,map,motion_attempt,motion_matches,motion_inliers,local_kfs,local_points,local_visible,"
                    "local_matches,inliers,inliers_depth,inliers_old10kf,relocalized,keyframe,ms_extract,ms_motion,"
                    "ms_local,ms_total,on_map\n");
  for (auto& f : sys.log()) {
    const auto& d = f.diag;
    std::fprintf(csv, "%.6f,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%d\n", f.ts, f.ok, f.mapId,
                 d.motionAttempt, d.motionMatches, d.motionInliers, d.localKfs, d.localPoints, d.localVisible,
                 d.localMatches, d.inliers, d.inliersDepth, d.inliersOld, d.relocalized, d.keyframe, d.msExtract,
                 d.msMotion, d.msLocal, d.msTotal, f.ok && d.onMap);
  }
  std::fclose(csv);
  std::fclose(on);
  std::fclose(ref);
  std::sort(ms.begin(), ms.end());
  double mean = 0;
  for (double x : ms) mean += x / double(ms.size());
  const auto& s = sys.stats;
  size_t kf = 0, mp = 0;
  for (auto& m : sys.atlas.maps()) {
    if (!m->kfs.empty()) std::printf("map %d: %zu keyframes, %zu points\n", m->id, m->kfs.size(), m->mps.size());
    kf += m->kfs.size();
    mp += m->mps.size();
  }
  for (auto& e : sys.events) std::printf("event %s\n", e.c_str());
  std::printf("frames %zu tracked %d (%.1f%%) late %d wall %.1f s\n", ms.size(), tracked, 100.0 * tracked / double(ms.size()), late, wall);
  std::printf("track ms mean %.2f median %.2f p95 %.2f max %.2f\n", mean, ms[ms.size() / 2], ms[ms.size() * 95 / 100], ms.back());
  std::printf("keyframes made %d culled %d left %zu points %zu\n", s.keyframes, s.culledKf, kf, mp);
  std::printf("local BA %d aborted %d mean %.1f ms max %.1f ms; mapping mean %.1f ms\n", s.localBA, s.localBAAborted,
              s.localBA ? s.localBAms / s.localBA : 0, s.localBAmsMax, s.keyframes ? s.mapMs / s.keyframes : 0);
  std::vector<std::pair<double, std::string>> holds;
  for (auto& [k, h] : sys.atlas.holds) {
    char b[160];
    std::snprintf(b, sizeof b, "lock %s:%d n %ld mean %.2f ms max %.1f ms", k.first.c_str(), k.second, h.n, h.sum / double(h.n), h.max);
    holds.push_back({h.max, b});
  }
  std::sort(holds.rbegin(), holds.rend());
  for (size_t i = 0; i < std::min<size_t>(8, holds.size()); ++i) std::printf("%s\n", holds[i].second.c_str());
  std::printf("implausible places rejected %d\n", s.implausible);
  std::printf("candidates %d loops %d merges %d full BA %d lost %d relocalized %d new maps %d dropped %d\n", s.candidates,
              s.loops, s.merges, s.globalBA, s.lost, s.relocalized, s.newMaps, s.dropped);
}
