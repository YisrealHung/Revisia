// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// End-to-end checks on rendered images: a camera turns a full circle inside a textured room.
// Usage: revisia_system_tests loop|merge|kidnap|imu|dark
#include <cstdio>
#include <cstring>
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
  static constexpr double hx = 3, hy = 1.5, hz = 2.5, ppm = 200;
  explicit Room(unsigned seed) {
    std::mt19937 r(seed);
    for (auto& w : wall) {
      w = cv::Mat(int(2 * hz * ppm), int(2 * hx * ppm), CV_8U, cv::Scalar(120));
      for (int i = 0; i < 2600; ++i) {
        const int s = 6 + int(r() % 50);
        cv::rectangle(w, cv::Rect(int(r() % w.cols), int(r() % w.rows), s, 6 + int(r() % 50)), cv::Scalar(double(r() % 256)), -1);
      }
      cv::GaussianBlur(w, w, {3, 3}, 0.8);
    }
  }
  void render(const SE3& Tcw, cv::Mat& gray, cv::Mat& depth, std::mt19937& r) const {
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
        const Vec3 p = o + t * d;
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

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "loop";
  const unsigned s0 = argc > 3 ? unsigned(std::atoi(argv[3])) : 9;
  Room room(s0);
  std::mt19937 rng(s0);
  const int N = 250;
  std::vector<SE3> gt;
  std::vector<cv::Mat> gray(N), depth(N);
  const auto pose = [&](double t) {  // Twc: 1.45 turns on a small circle, looking outwards
    const double a = 2 * M_PI * 1.45 * t * 30 / (N - 1);
    return SE3(expQ({0, a, 0}), {0.8 * std::sin(a), 0.1 * std::sin(3 * a), 0.8 * std::cos(a)});
  };
  for (int i = 0; i < N; ++i) {
    gt.push_back(pose(i / 30.0).inverse());
    room.render(gt[i], gray[i], depth[i], rng);
  }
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
    for (int i = 0; i < 40; ++i) other.render(gt[size_t(i * 4)], g, z, rng), orb.extract(g, k, d[size_t(i)]);
    voc.train(d, 10, 4);
  }
  System sys(cfg, room.cam, voc);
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
    const auto r = sys.track(gray[j], depth[j], i / 30.0);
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
  if (mode == "loop") CHECK(sys.stats.loops >= 1 && n == N);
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
  if (mode == "merge") CHECK(sys.stats.merges == 1 && n == N);
  if (mode == "kidnap") CHECK(lost == 10 && sys.stats.relocalized == 1 && sys.stats.newMaps == 0);
  // The spanning tree must reach the root from every keyframe.
  for (auto* k : sys.atlas.active->kfs) {
    int steps = 0;
    const KeyFrame* q = k;
    for (; q->parent && steps < 10000; q = q->parent, ++steps)
      CHECK(q->parent->children.count(const_cast<KeyFrame*>(q)) && !q->parent->bad);
    CHECK(q == sys.atlas.active->root);
  }
  for (auto* p : sys.atlas.active->mps)
    for (auto& [k, i] : p->obs) CHECK(!k->bad && k->mps[size_t(i)] == p && k->map == sys.atlas.active);
  std::printf(failures ? "%d checks failed\n" : "passed\n", failures);
  return failures != 0;
}
