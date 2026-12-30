// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// End-to-end checks on rendered images: a camera turns a full circle inside a textured room.
// Usage: revisia_system_tests loop|stereo|merge|kidnap|imu|dark, or with a saved map reload|localize|rejoin|absorb,
// or with several cameras
//   rig     two RGB-D and two stereo cameras with other lenses, looking to all sides
//   swap    two cameras; the rig is put back turned around, so that each sees what only the other has mapped
//   rigmap  as reload, with two cameras
// or on the way along a wall whose pattern repeats every 2 m
//   repeat  no place comes twice, so no loop may be closed
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <opencv2/imgproc.hpp>
#include <random>

#include "system.hpp"
using namespace revisia;
static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)

// Box room, 6 x 3 x 5 m. Each wall has its own random pattern of patches in several sizes.
struct Room {
  Camera cam;
  cv::Mat wall[6];
  static constexpr double hy = 1.5, hz = 2.5, ppm = 200;
  double hx = 3, period = 0;  // with a period the walls repeat along x
  explicit Room(unsigned seed, double halfLength = 3, double every = 0) : hx(halfLength), period(every) {
    std::mt19937 r(seed);
    for (auto& w : wall) {
      w = cv::Mat(int(2 * hz * ppm), int(6 * ppm), CV_8U, cv::Scalar(120));
      for (int i = 0; i < 2600; ++i) {
        const int s = 6 + int(r() % 50);
        cv::rectangle(w, cv::Rect(int(r() % w.cols), int(r() % w.rows), s, 6 + int(r() % 50)), cv::Scalar(double(r() % 256)), -1);
      }
      cv::GaussianBlur(w, w, {3, 3}, 0.8);
    }
  }
  void render(const SE3& Tcw, cv::Mat& gray, cv::Mat& depth, std::mt19937& r) const { render(cam, Tcw, gray, depth, r); }
  void render(const Camera& cam, const SE3& Tcw, cv::Mat& gray, cv::Mat& depth, std::mt19937& r) const {
    gray.create(cam.height, cam.width, CV_8U);
    depth.create(cam.height, cam.width, CV_32F);
    const SE3 Twc = Tcw.inverse();
    const Mat3 R = Twc.q.toRotationMatrix();
    const Vec3 o = Twc.t, h(hx, hy, hz);
    std::normal_distribution<float> n(0, 1);
    for (int y = 0; y < cam.height; ++y)
      for (int x = 0; x < cam.width; ++x) {
        const Vec3 d = R * cam.ray(x, y);
        double t = 1e9;
        int a = 0;
        for (int i = 0; i < 3; ++i) {
          if (std::abs(d[i]) < 1e-9) continue;
          const double q = ((d[i] > 0 ? h[i] : -h[i]) - o[i]) / d[i];
          if (q < t) t = q, a = i;
        }
        Vec3 p = o + t * d;
        if (period > 0) p.x() -= period * std::floor(p.x() / period);
        const int u = (a + 1) % 3, v = (a + 2) % 3;
        const cv::Mat& w = wall[2 * a + (d[a] > 0)];
        const double fc = std::clamp((p[u] + 3) * ppm, 0.0, w.cols - 1.001), fq = std::clamp((p[v] + 2.5) * ppm, 0.0, w.rows - 1.001);
        const int c = int(fc), q = int(fq);  // bilinear: nearest-pixel lookup would move the corners
        const double a1 = fc - c, b1 = fq - q;
        const double g = (1 - b1) * ((1 - a1) * w.at<uchar>(q, c) + a1 * w.at<uchar>(q, c + 1)) +
                         b1 * ((1 - a1) * w.at<uchar>(q + 1, c) + a1 * w.at<uchar>(q + 1, c + 1));
        gray.at<uchar>(y, x) = cv::saturate_cast<uchar>(g + 2 * n(r));
        depth.at<float>(y, x) = float(t) + 0.002f * float(t * t) * n(r);
      }
  }
};

static void checkMap(const System& s) {
  for (auto* k : s.atlas.active->kfs) {  // the spanning tree must reach the root from every keyframe
    int steps = 0;
    const KeyFrame* q = k;
    for (; q->parent && steps < 10000; q = q->parent, ++steps)
      CHECK(q->parent->children.count(const_cast<KeyFrame*>(q)) && !q->parent->bad);
    CHECK(q == s.atlas.active->root);
  }
  for (auto* p : s.atlas.active->mps)
    for (auto& [k, i] : p->obs) CHECK(!k->bad && k->mps[size_t(i)] == p && k->map == s.atlas.active);
}

// A map of the first 81 images (about 170 degrees of the turn) is saved, then used by a second system.
// Poses are compared in the coordinates of the first one.
//   reload    starts inside the map and extends it
//   localize  the same with the map fixed: the unmapped part is bridged from frame to frame
//   rejoin    starts outside the map, so a new map is made and later merged into the saved one
//   absorb    makes a new map outside, is moved back into the saved map, and meets the new one again
static void savedMap(const std::string& mode, Config cfg, const Cameras& cams, const Vocabulary& voc, const std::vector<SE3>& gt,
                     const std::vector<std::vector<View>>& views) {
  const std::string path = (std::filesystem::temp_directory_path() / ("revisia_test_" + mode + ".map")).string();
  std::string why;
  System a(cfg, cams, voc);
  for (size_t i = 0; i <= 80; ++i) CHECK(a.track(views[i], double(i) / 30).ok);
  a.finish();
  CHECK(a.saveMap(path, &why));
  const size_t kfs = a.atlas.active->kfs.size(), pts = a.atlas.active->mps.size();
  if (mode == "localize") cfg.localizeOnly = true;
  if (mode == "rejoin" || mode == "absorb") cfg.lostSecondsNewMap = 0.2;
  {  // files that must be refused, without harm
    std::ifstream f(path, std::ios::binary);
    const std::string s((std::istreambuf_iterator<char>(f)), {});
    const auto refused = [&](std::string t, const Cameras& with) {
      std::ofstream(path + ".bad", std::ios::binary).write(t.data(), std::streamsize(t.size()));
      System x(cfg, with, voc);
      return !x.loadMap(path + ".bad", &why) && !x.atlas.active;
    };
    std::string flipped = s;
    flipped[s.size() / 2] = char(flipped[s.size() / 2] ^ 1);
    Cameras other = cams, more = cams;
    other.back().fx += 1;
    more.push_back(cams[0]);
    CHECK(refused("", cams) && refused(s.substr(0, 20), cams) && refused(s.substr(0, s.size() - 9), cams));
    CHECK(refused(flipped, cams) && refused(s + "x", cams) && refused(s, other) && refused(s, more));
    std::filesystem::remove(path + ".bad");
  }
  System b(cfg, cams, voc);
  CHECK(b.loadMap(path, &why));
  if (failures) return void(std::printf("%s\n", why.c_str()));
  CHECK(b.atlas.active->kfs.size() == kfs && b.atlas.active->mps.size() == pts);
  for (auto i = a.atlas.active->kfs.begin(), j = b.atlas.active->kfs.begin(); i != a.atlas.active->kfs.end(); ++i, ++j)
    CHECK(((*i)->Tcw.center() - (*j)->Tcw.center()).norm() < 1e-9 && (*i)->bow == (*j)->bow);
  checkMap(b);
  std::vector<size_t> way;
  const size_t from = mode == "rejoin" || mode == "absorb" ? 110 : 20;
  if (mode == "absorb") {
    for (size_t i = 110; i <= 140; ++i) way.push_back(i);
    for (size_t i = 20; i < gt.size(); ++i) way.push_back(i);
  } else for (size_t i = from; i < gt.size(); ++i) way.push_back(i);
  double worst = 0, worstBeside = 0;
  int none = 0, other = 0, beside = 0, late = 0;
  for (size_t n = 0; n < way.size(); ++n) {
    const size_t i = way[n];
    const auto r = b.track(views[i], 100 + double(n) / 30);
    if (!r.ok) { ++none; continue; }
    if (r.mapId != 0) { ++other; continue; }
    const double e = (r.Tcw.center() - (gt[i] * gt[0].inverse()).center()).norm();
    if (r.onMap) worst = std::max(worst, e);
    else ++beside, worstBeside = std::max(worstBeside, e), late += n + 40 > way.size();
  }
  b.finish();
  for (auto& e : b.events) std::printf("  %s\n", e.c_str());
  std::printf("%s: %zu frames, no pose %d, in another map %d, beside the map %d; worst error %.4f m on the map, %.4f m beside it; "
              "keyframes %zu -> %zu, merges %d\n", mode.c_str(), way.size(), none, other, beside, worst, worstBeside, kfs,
              b.atlas.active->kfs.size(), b.stats.merges);
  checkMap(b);
  CHECK(b.atlas.active->id == 0 && worst < 0.05);
  if (mode == "reload" || mode == "rigmap") CHECK(none == 0 && other == 0 && b.stats.newMaps == 0 && b.atlas.active->kfs.size() > kfs);
  if (mode == "localize") {
    CHECK(none == 0 && other == 0 && beside > 20 && late == 0 && worstBeside < 0.1);
    CHECK(b.stats.keyframes == 0 && b.atlas.active->kfs.size() == kfs && b.atlas.active->mps.size() == pts);
  }
  if (mode == "rejoin" || mode == "absorb") CHECK(b.stats.newMaps == 1 && b.stats.merges == 1 && other > 0 && none < 10);
  std::filesystem::remove(path);
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "loop";
  const unsigned s0 = argc > 3 ? unsigned(std::atoi(argv[3])) : 9;
  const bool repeat = mode == "repeat";
  Room room = repeat ? Room(s0, 12, 2) : Room(s0);
  std::mt19937 rng(s0);
  const int N = 250;
  std::vector<SE3> gt;
  std::vector<std::vector<View>> views(N);
  const auto pose = [&](double t) {  // Twc: 1.45 turns on a small circle, looking outwards
    if (repeat) return SE3(expQ({0, 0.05 * std::sin(t), 0}), {-5 + 1.2 * t, 0.05 * std::sin(2 * t), 0.3 * std::sin(0.7 * t)});
    const double a = 2 * M_PI * 1.45 * t * 30 / (N - 1);
    return SE3(expQ({0, a, 0}), {0.8 * std::sin(a), 0.1 * std::sin(3 * a), 0.8 * std::cos(a)});
  };
  Cameras cams{room.cam};
  const bool rig = mode == "rig" || mode == "swap" || mode == "rigmap";
  if (rig) {
    cams.resize(mode == "rig" ? 4 : 2);
    std::vector<SE3> Twc;
    const Vec3 at[4] = {{0, 0, 0.2}, {0, 0.05, -0.2}, {-0.15, 0, 0}, {0.15, -0.05, 0}};
    const Vec3 turn[4] = {{0, 0, 0}, {0.05, 3.1, 0}, {0, -1.6, 0.05}, {0.03, 1.5, 0}};
    for (size_t c = 0; c < cams.size(); ++c) {
      Twc.push_back(SE3(expQ(turn[c]), at[c]));
      if (c % 2 && mode == "rig") cams[c].fx = cams[c].fy = 377, cams[c].baseline = 0.095, cams[c].stereo = true;
    }
    cams = makeRig(cams, Twc);
    for (int i = 0; i < N; ++i) {
      gt.push_back(pose(i / 30.0).inverse());
      if (mode == "swap" && i >= 60) gt[size_t(i)] = SE3(expQ({0, M_PI, 0}), {0, 0, 0}) * pose((i - 45) / 30.0).inverse();
    }
    cv::parallel_for_(cv::Range(0, N), [&](const cv::Range& q) {
      for (int i = q.start; i < q.end; ++i) {
        std::mt19937 r(s0 * 1000 + unsigned(i));
        for (auto& cam : cams) {
          View v;
          cv::Mat unused;
          room.render(cam, cam.pose(gt[size_t(i)]), v.gray, v.second, r);
          if (cam.stereo) {
            cv::Mat right;
            room.render(cam, SE3(Quat::Identity(), {-cam.baseline, 0, 0}) * cam.pose(gt[size_t(i)]), right, unused, r);
            v.second = right;
          }
          views[size_t(i)].push_back(v);
        }
      }
    });
  }
  for (int i = 0; i < N && !rig; ++i) {
    gt.push_back(pose(i / 30.0).inverse());
    views[i].resize(1);
    room.render(gt[i], views[i][0].gray, views[i][0].second, rng);
    if (mode == "stereo") {  // the image of a second camera to the right takes the place of the depth
      cv::Mat right, unused;
      room.render(SE3(Quat::Identity(), {-room.cam.baseline, 0, 0}) * gt[i], right, unused, rng);
      views[i][0].second = right;
    }
  }
  if (mode == "stereo") cams[0].stereo = true;
  Config cfg;
  cfg.synchronous = true;
  cfg.trace = argc > 2 && !std::strcmp(argv[2], "trace");
  if (argc > 2 && !cfg.trace) cfg.kfRefMinObs = std::atoi(argv[2]);
  Vocabulary voc;
  {  // train on another room, as in real use
    Room other(77);
    OrbExtractor orb(cfg);
    std::vector<std::vector<Desc>> d(40);
    std::vector<cv::KeyPoint> k;
    cv::Mat g, z;
    for (int i = 0; i < 40; ++i) other.render(pose(i * 4 / 30.0).inverse(), g, z, rng), orb.extract(g, k, d[size_t(i)]);
    voc.train(d, 10, 4);
  }
  if (mode == "reload" || mode == "localize" || mode == "rejoin" || mode == "absorb" || mode == "rigmap") {
    savedMap(mode, cfg, cams, voc, gt, views);
    std::printf(failures ? "%d checks failed\n" : "passed\n", failures);
    return failures != 0;
  }
  System sys(cfg, cams, voc);
  const bool imu = mode == "imu" || mode == "dark";
  ImuCalib calib;
  calib.Tbc = SE3(expQ({0.2, -1.1, 0.4}), {0.05, -0.02, 0.03});
  const ImuBias bias{{0.02, -0.01, 0.015}, {0.12, -0.08, 0.1}};
  const Vec3 gw(0, kGravity, 0);  // the camera y axis points down
  if (imu) sys.enableImu(calib);
  const auto body = [&](double t) { return pose(t) * calib.Tbc.inverse(); };
  std::normal_distribution<double> nd(0, 1);
  const auto rnd = [&](double s) { return Vec3(s * nd(rng), s * nd(rng), s * nd(rng)); };
  double nextImu = 0;
  const auto feedImu = [&](double until) {  // 200 Hz
    for (; nextImu <= until + 1e-9; nextImu += 0.005) {
      const double t = nextImu, h = 1e-3;
      const SE3 B = body(t);
      const Vec3 w = logQ(body(t - h).q.conjugate() * body(t + h).q) / (2 * h);
      const Vec3 a = (body(t + h).t - 2 * B.t + body(t - h).t) / (h * h);
      sys.addImu(t, w + bias.g + rnd(calib.noise.gyro * std::sqrt(200.0)),
                 B.q.conjugate() * (a - gw) + bias.a + rnd(calib.noise.accel * std::sqrt(200.0)));
    }
  };
  int predicted = 0;
  double darkErr = 0;
  const SE3 start = gt[0];
  int lost = 0;
  double worst = 0;
  for (int i = 0; i < N; ++i) {
    if (mode == "swap" && i >= 60 && i < 70) { sys.track(std::vector<View>(2), i / 30.0); continue; }  // no images at all
    if (mode == "merge" && i == 60) sys.startNewMap();
    if (mode == "kidnap" && i >= 60 && i < 70) {  // 10 black frames, then back at an old place
      lost += !sys.track(cv::Mat::zeros(480, 640, CV_8U), cv::Mat::zeros(480, 640, CV_32F), i / 30.0).ok;
      continue;
    }
    const int j = mode == "kidnap" && i >= 70 ? i - 55 : i;
    if (imu) feedImu(i / 30.0);
    if (mode == "dark" && i >= 150 && i < 180) {  // one second without an image
      const auto r = sys.track(cv::Mat::zeros(480, 640, CV_8U), cv::Mat::zeros(480, 640, CV_32F), i / 30.0);
      CHECK(r.ok && r.predicted);
      predicted += r.predicted;
      if (r.ok) darkErr = std::max(darkErr, (r.Tcw.center() - (gt[i] * start.inverse()).center()).norm());
      continue;
    }
    const auto r = sys.track(views[j], i / 30.0);
    CHECK(r.ok);
    if (cfg.trace && r.ok && i % 10 == 0) {
      const SE3 E = r.Tcw * (gt[j] * start.inverse()).inverse();
      std::fprintf(stderr, "frame %d map %d inliers %d error %.4f m %.3f deg\n", i, r.mapId, r.inliers,
                   (r.Tcw.center() - (gt[j] * start.inverse()).center()).norm(), logQ(E.q).norm() * 57.2958);
    }
    if (r.ok && mode != "merge") worst = std::max(worst, (r.Tcw.center() - (gt[j] * start.inverse()).center()).norm());
  }
  sys.finish();
  double err = 0, sum = 0;
  int at = 0;
  int n = 0;
  SE3 T;
  for (int i = 0, m; i < N; ++i) {
    const int j = mode == "kidnap" && i >= 70 ? i - 55 : i;
    if (!sys.refined(sys.log()[size_t(i)], T, m)) continue;
    ++n;
    const double e = (T.center() - (gt[j] * start.inverse()).center()).norm();
    sum += e * e;
    if (e > err) err = e, at = i;
  }
  for (auto& e : sys.events) std::printf("  %s\n", e.c_str());
  std::printf("%s: refined rms %.4f max %.4f m (frame %d) over %d frames, online max %.4f m, loops %d merges %d relocalized %d\n", mode.c_str(),
              std::sqrt(sum / std::max(1, n)), err, at, n, worst, sys.stats.loops, sys.stats.merges, sys.stats.relocalized);
  // Regression limits: over 12 runs (4 rooms, 3 modes) rms was 0.7-1.4 cm and max 2.0-4.0 cm;
  // with loop checks broken max was 12-147 cm.
  CHECK(std::sqrt(sum / std::max(1, n)) < 0.02);
  CHECK(err < 0.05);
  if (mode == "loop" || mode == "stereo") CHECK(sys.stats.loops >= 1 && n == N);
  if (imu) {
    const Map* m = sys.atlas.active;
    const KeyFrame* k = *m->kfs.rbegin();
    const double tilt = std::acos(std::min(1.0, m->gravity.normalized().dot((start.q * gw).normalized()))) * 57.2958;
    std::printf("  stage %d gravity %.3f deg gyro bias error %.5f accel bias error %.4f, predicted %d frames, worst %.4f m, inertial BA %d\n",
                m->imuStage, tilt, (k->body.b.g - bias.g).norm(), (k->body.b.a - bias.a).norm(), predicted, darkErr, sys.stats.inertialBA);
    CHECK(m->imuStage >= 2 && sys.stats.newMaps == 0 && n == N);
    CHECK(tilt < 1 && (k->body.b.g - bias.g).norm() < 0.005 && (k->body.b.a - bias.a).norm() < 0.1);
    if (mode == "dark") CHECK(predicted == 30 && darkErr < 0.1);
  }
  if (repeat) std::printf("  implausible places rejected: %d\n", sys.stats.implausible);
  if (repeat) CHECK(sys.stats.loops == 0 && sys.stats.implausible > 0 && n == N);
  if (mode == "rig") CHECK(n == N && sys.stats.newMaps == 0);
  if (mode == "swap") CHECK(sys.stats.relocalized == 1 && sys.stats.newMaps == 0);
  if (mode == "merge") CHECK(sys.stats.merges == 1 && n == N);
  if (mode == "kidnap") CHECK(lost == 10 && sys.stats.relocalized == 1 && sys.stats.newMaps == 0);
  checkMap(sys);
  std::printf(failures ? "%d checks failed\n" : "passed\n", failures);
  return failures != 0;
}
