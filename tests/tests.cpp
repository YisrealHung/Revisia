// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// Checks with known answers. No framework: prints every failure and returns the count.
#include <cstdio>
#include <opencv2/imgproc.hpp>
#include <random>

#include "imu.hpp"
#include "matcher.hpp"
#include "optimizer.hpp"
#include "stereo.hpp"
using namespace revisia;
static int failures = 0;
#define CHECK(c) do { if (!(c)) { ++failures; std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); } } while (0)
static std::mt19937 rng(3);
static double uni(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
static double gauss(double s) { return std::normal_distribution<double>(0, s)(rng); }
static Vec6 noise(double r, double t) { Vec6 d; for (int i = 0; i < 6; ++i) d[i] = gauss(i < 3 ? r : t); return d; }
static double dist(const SE3& a, const SE3& b) { return (a.center() - b.center()).norm(); }
static double angle(const SE3& a, const SE3& b) { return logQ(a.q * b.q.conjugate()).norm(); }

static void testLie() {
  for (int i = 0; i < 200; ++i) {
    const Vec3 w = Vec3(gauss(1), gauss(1), gauss(1)).normalized() * uni(0, 3.1);
    CHECK((logQ(expQ(w)) - w).norm() < 1e-9);
  }
  const SE3 a(expQ({.1, .2, -.3}), {1, 2, 3});
  CHECK((a.inverse() * (a * Vec3(4, 5, 6)) - Vec3(4, 5, 6)).norm() < 1e-12);
}

// A camera on an arc in front of a cloud of points; every keypoint is noise-free or 0.5 px.
// With `rig`, two more cameras look back and sideways, one of them with another focal length.
struct Scene {
  Cameras cams{Camera()};
  Config cfg;
  std::vector<SE3> T;
  std::vector<Vec3> X;
  Atlas atlas;
  std::vector<KeyFrame*> kfs;
  std::vector<MapPoint*> mps;
  Scene(int nk, int np, double px, double depthShare = 0.7, bool rig = false) {
    if (rig) {
      cams.resize(3);
      cams[1].fx = cams[1].fy = 377;
      cams = makeRig(cams, {SE3(expQ({0.1, 0, 0}), {0.2, 0, 0}), SE3(expQ({0, 3.1, 0}), {-0.2, 0, 0}), SE3(expQ({0, 0, 0.2}) * expQ({0, 1.6, 0}), {0, 0.1, 0.1})});
    }
    atlas.cfg = cfg;
    atlas.cams = cams;
    atlas.newMap();
    for (int i = 0; i < np; ++i) {
      const Vec3 p(uni(-2, 2), uni(-1.5, 1.5), uni(2, 5));
      X.push_back(cams[size_t(i) % cams.size()].toRig(p));
    }
    for (int k = 0; k < nk; ++k) T.push_back(SE3(expQ({0, 0.03 * k, 0}), {-0.1 * k, 0.01 * k, 0.02 * k}));
    std::vector<std::vector<std::pair<int, int>>> seen(X.size());
    for (int k = 0; k < nk; ++k) {
      FrameData f;
      f.Tcw = T[k];
      for (size_t c = 0; c < cams.size(); ++c)
      for (int i = 0; i < np; ++i) {
        const Camera& cam = cams[c];
        const Vec3 pc = cam.pose(T[k]) * X[i];
        const Vec3 uv = cam.project(pc);
        if (pc.z() < 0.3 || !cam.inImage(uv.x(), uv.y())) continue;
        const float u = float(uv.x() + gauss(px)), v = float(uv.y() + gauss(px));
        cv::KeyPoint kp(u, v, 31, 0, 1, 0);
        const bool d = uni(0, 1) < depthShare;
        f.kps.push_back(kp);
        f.cam.push_back(uint8_t(c));
        f.uR.push_back(d ? float(uv.z() + gauss(px)) : -1.f);
        f.depth.push_back(d ? float(pc.z()) : -1.f);
        f.desc.push_back({uint64_t(i) * 0x9E3779B97F4A7C15ull, uint64_t(i) * 77777777777ull, ~uint64_t(i), uint64_t(i) << 40});
        seen[i].push_back({k, int(f.kps.size()) - 1});
      }
      f.mps.assign(f.kps.size(), nullptr);
      f.buildGrid(cams);
      kfs.push_back(atlas.createKeyFrame(f, k));
      if (k) atlas.setParent(kfs[k], kfs[k - 1]);
    }
    for (int i = 0; i < np; ++i) {
      if (seen[i].size() < 2) continue;
      MapPoint* p = atlas.createPoint(X[i], kfs[seen[i][0].first], seen[i][0].second);
      for (auto& [k, j] : seen[i]) atlas.observe(p, kfs[k], j);
      atlas.refreshPoint(p);
      mps.push_back(p);
    }
    for (auto* k : kfs) atlas.updateConnections(k);
  }
};

static void testPose(bool rig) {
  Scene s(3, 400, 0.5, 0.7, rig);
  FrameData f = *s.kfs[2];
  for (size_t i = 0; i < f.kps.size(); i += 5) f.kps[i].pt.x += 60;  // 20 % wrong matches
  SE3 T = s.T[2].plus(noise(0.03, 0.05));
  std::vector<char> out;
  const int n = optimizePose(f, T, out, s.cams, s.cfg);
  CHECK(dist(T, s.T[2]) < 0.005);
  CHECK(angle(T, s.T[2]) < 0.002);
  CHECK(n > 0.7 * double(f.kps.size()));
  int wrong = 0, total = 0;
  for (size_t i = 0; i < f.kps.size(); i += 5)
    if (f.mps[i]) ++total, wrong += !out[i];
  CHECK(total > 20 && wrong == 0);
}

static void testBA(bool rig) {
  Scene s(8, 300, 0.0, 0.7, rig);
  for (size_t k = 2; k < s.kfs.size(); ++k) s.kfs[k]->Tcw = s.T[k].plus(noise(0.01, 0.03));
  for (auto* p : s.mps) p->pos += Vec3(gauss(.03), gauss(.03), gauss(.05));
  BAProblem p;
  p.build({s.kfs.begin() + 1, s.kfs.end()}, {s.kfs[0]}, s.cfg, nullptr);
  const auto r = solveBA(p, s.cams, 30, true, nullptr);
  CHECK(r.after < 1e-3 * r.before);
  double worst = 0;
  for (size_t i = 0; i < p.kfs.size(); ++i) worst = std::max(worst, dist(p.T[i], s.T[size_t(p.kfs[i]->frameId)]));
  CHECK(worst < 1e-3);
  std::atomic<bool> stop{true};
  CHECK(solveBA(p, s.cams, 5, true, &stop).aborted);
}

static void testPoseGraph() {  // a square walked with drift, closed by one edge
  std::vector<SE3> gt, est;
  for (int i = 0; i < 80; ++i) {
    const int side = i / 20;
    const Vec3 c[4] = {{0, 0, 0}, {4, 0, 0}, {4, 0, 4}, {0, 0, 4}}, d[4] = {{1, 0, 0}, {0, 0, 1}, {-1, 0, 0}, {0, 0, -1}};
    const SE3 Twc(expQ({0, -1.5708 * side, 0}), c[side] + d[side] * (0.2 * (i % 20)));
    gt.push_back(Twc.inverse());
  }
  std::vector<GraphEdge> e;
  est.push_back(gt[0]);
  for (int i = 1; i < 80; ++i) {
    Vec6 drift;
    drift << 0, 0.002, 0, 0.004, 0, 0.002;
    const SE3 rel = (gt[i] * gt[i - 1].inverse()).plus(drift);
    est.push_back(rel * est.back());
    e.push_back({i, i - 1, rel});
  }
  e.push_back({79, 0, gt[79] * gt[0].inverse()});
  const auto rms = [&](const std::vector<SE3>& T) {
    double x = 0;
    for (int i = 0; i < 80; ++i) x += std::pow(dist(T[i], gt[i]), 2);
    return std::sqrt(x / 80);
  };
  const double before = rms(est);
  std::vector<char> fixed(80, 0);
  fixed[0] = 1;
  const auto r = solvePoseGraph(est, fixed, e, 30);
  CHECK(r.iterations < 30);
  CHECK(rms(est) < 0.4 * before);
  CHECK(dist(est[79], gt[79]) < 0.05);
}

static void testAlign() {
  const SE3 T(expQ({1, -0.5, 2}), {3, -1, 0.5});
  std::vector<Vec3> a, b;
  for (int i = 0; i < 3; ++i) a.push_back({uni(-1, 1), uni(-1, 1), uni(1, 3)}), b.push_back(T * a.back());
  SE3 E;
  CHECK(alignRigid(a, b, E) && dist(E, T) < 1e-9 && angle(E, T) < 1e-9);
  CHECK(!alignRigid({{0, 0, 1}, {0, 0, 2}, {0, 0, 3}}, b, E));
}

static void testBidirectional(bool rig) {
  Scene s(4, 300, 0.3, 0.7, rig);
  const SE3 G(expQ({0, 0.4, 0}), {2, 0, 1});  // Ka's world differs from the matched world
  std::vector<BiObs> o;
  for (int k : {2, 3})
    for (size_t i = 0; i < s.kfs[k]->kps.size(); ++i) {
      const auto* p = s.kfs[k]->mps[i];
      if (!p) continue;
      const auto& kp = s.kfs[k]->kps[i];
      if (k == 3) o.push_back({p->pos, SE3(), s.kfs[k]->cam[i], kp.pt.x, kp.pt.y, s.kfs[k]->uR[i], 1, false, false});
      else o.push_back({s.T[3] * p->pos, s.T[2], s.kfs[k]->cam[i], kp.pt.x, kp.pt.y, s.kfs[k]->uR[i], 1, true, false});
    }
  auto rev = o;
  rev.erase(std::remove_if(rev.begin(), rev.end(), [](auto& x) { return !x.reverse; }), rev.end());
  SE3 T = s.T[3].plus(noise(0.03, 0.05));
  CHECK(optimizeBidirectional(T, o, s.cams) > 100);
  CHECK(dist(T, s.T[3]) < 0.01);
  T = s.T[3].plus(noise(0.03, 0.05));
  rev.push_back(o.back());  // the reverse term alone must also converge: its Jacobian is separate
  for (int i = 0; i < 6; ++i) rev.push_back(o[o.size() - 2 - size_t(i)]);
  optimizeBidirectional(T, rev, s.cams);
  CHECK(dist(T, s.T[3]) < 0.01);
}

// Where a point is seen by several cameras or by one, and that the numbers of a rig agree with each other.
static void testRig() {
  Scene s(2, 600, 0.0, 1.0, true);
  const KeyFrame& k = *s.kfs[1];
  const Vec3 X(0.3, -0.2, 0.1);
  for (auto& c : s.cams) {
    CHECK((c.toRig(c.fromRig(X)) - X).norm() < 1e-12);
    CHECK((c.center(k.Tcw) - c.pose(k.Tcw).center()).norm() < 1e-12);
    const Vec3 p = c.toRig({0.4, -0.3, 2});
    const Mat3 J = c.rigJacobian(p);
    for (int i = 0; i < 3; ++i) {
      Vec3 d = Vec3::Zero();
      d[i] = 1e-5;
      CHECK((J.col(i) - (c.project(c.fromRig(p + d)) - c.project(c.fromRig(p - d))) / 2e-5).norm() < 1e-4);
    }
  }
  std::array<int, 3> per{};
  for (size_t i = 0; i < k.kps.size(); ++i) {
    ++per[k.cam[i]];
    if (k.mps[i]) CHECK((k.Tcw.inverse() * k.unproject(s.cams, int(i)) - k.mps[i]->pos).norm() < 1e-4);
  }
  CHECK(per[0] > 100 && per[1] > 100 && per[2] > 100);
  // Every point is found again at its own keypoint, in whichever camera it lies.
  FrameData f = k;
  std::fill(f.mps.begin(), f.mps.end(), nullptr);
  const auto m = searchProjected(f, f.Tcw, s.mps, s.cams, s.cfg, ProjSearch());
  int right = 0;
  for (size_t i = 0; i < m.size(); ++i) {
    const auto it = s.mps[i]->obs.find(s.kfs[1]);
    right += m[i] >= 0 && it != s.mps[i]->obs.end() && f.desc[size_t(m[i])] == k.desc[size_t(it->second)];
  }
  std::printf("rig: %d of %zu points found again\n", right, s.mps.size());
  CHECK(right > 0.95 * double(s.mps.size()));
}

static void testVocabulary() {
  std::vector<Desc> proto;
  for (int i = 0; i < 400; ++i) proto.push_back({rng() * 4294967296ull + rng(), rng() * 4294967296ull + rng(), rng() * 4294967296ull + rng(), rng() * 4294967296ull + rng()});
  const auto image = [&](int place) {
    std::vector<Desc> d;
    for (int i = 0; i < 40; ++i) {
      Desc x = proto[size_t(place * 40 + i)];
      for (int b = 0; b < 8; ++b) x[rng() % 4] ^= uint64_t(1) << (rng() % 64);
      d.push_back(x);
    }
    return d;
  };
  std::vector<std::vector<Desc>> train;
  for (int r = 0; r < 5; ++r)
    for (int p = 0; p < 10; ++p) train.push_back(image(p));
  Vocabulary v;
  v.train(train, 6, 4);
  CHECK(v.words() > 100);
  std::vector<BowVector> db(10);
  FeatureVector fv;
  for (int p = 0; p < 10; ++p) v.transform(image(p), db[size_t(p)], fv);
  for (int p = 0; p < 10; ++p) {
    BowVector q;
    v.transform(image(p), q, fv);
    int best = 0;
    for (int i = 0; i < 10; ++i)
      if (Vocabulary::score(q, db[size_t(i)]) > Vocabulary::score(q, db[size_t(best)])) best = i;
    CHECK(best == p);
    CHECK(std::abs(Vocabulary::score(q, q) - 1) < 1e-5);
  }
  CHECK(v.save("voc_test.bin"));
  Vocabulary w;
  CHECK(w.load("voc_test.bin") && w.words() == v.words());
  std::remove("voc_test.bin");
}

static void testMapEditing() {
  Scene s(12, 400, 0.0);
  auto& a = s.atlas;
  // Culling: children move to the grandparent and frames that refer to it keep their pose.
  KeyFrame* k = s.kfs[5];
  KeyFrame *ref = k, *up = k->parent;
  const auto kids = k->children;
  SE3 Tcr(expQ({0, .1, 0}), {.1, 0, 0});
  const SE3 pose = Tcr * k->Tcw;
  CHECK(a.cullKeyFrame(k));
  for (auto* c : kids) CHECK(c->parent == up);
  Atlas::resolveRef(ref, Tcr);
  CHECK(ref == up && dist(Tcr * ref->Tcw, pose) < 1e-9);
  CHECK(!a.cullKeyFrame(a.active->root));
  for (auto* p : a.active->mps) CHECK(!p->obs.count(k) && !p->ref->bad);
  // Correction: a keyframe without its own result follows its parent, points follow their reference.
  std::unordered_map<KeyFrame*, SE3> T;
  const SE3 G(expQ({0, .3, 0}), {1, 2, 3});
  KeyFrame* skip = s.kfs[11];
  for (auto* f : a.active->kfs)
    if (f != skip) T[f] = f->Tcw * G;
  MapPoint* p = *a.active->mps.begin();
  const Vec3 before = p->pos;
  const SE3 sk = skip->Tcw * G;
  a.applyCorrection(a.active, T, {});
  CHECK(dist(skip->Tcw, sk) < 1e-9);
  CHECK((p->pos - G.inverse() * before).norm() < 1e-9);
  // Fusing two points keeps one with all observations.
  auto it = a.active->mps.begin();
  MapPoint *x = *it++, *y = *it;
  a.replacePoint(x, y);
  CHECK(x->bad && x->replaced == y && x->obs.empty());
  for (auto& [f, i] : y->obs) CHECK(f->mps[size_t(i)] == y);
}

// A smooth hand-held style motion with an ideal IMU plus known biases. The world is tilted, so the
// gravity direction has to be found; optionally the poses are given at the wrong scale.
static void testInertial(bool fixScale) {
  const Quat tilt = expQ({0.3, -0.2, 0});
  const Vec3 g = tilt * Vec3(0, 0, -kGravity);
  const auto pos = [](double t) { return Vec3(0.5 * std::sin(1.7 * t), 0.3 * std::sin(2.3 * t + 1), 0.4 * std::cos(1.3 * t)); };
  const auto att = [](double t) { return expQ({0.4 * std::sin(1.1 * t), 0.5 * std::sin(0.9 * t), 0.3 * std::cos(1.5 * t)}); };
  const ImuBias truth{{0.01, -0.02, 0.015}, {0.1, -0.05, 0.08}};
  const double h = 0.001, scale = fixScale ? 1.0 : 2.5;
  std::vector<SE3> T;
  std::vector<Preintegrated> pre;
  std::vector<Vec3> vel;
  for (int k = 0; k <= 10; ++k) {  // [C]: 10 poses in about 2 s
    const double t0 = 0.2 * k;
    T.push_back(SE3(att(t0), pos(t0) / scale));
    vel.push_back((pos(t0 + 1e-5) - pos(t0 - 1e-5)) / 2e-5);
    if (k == 10) break;
    Preintegrated p;
    for (int i = 0; i < 200; ++i) {
      const double t = t0 + (i + 0.5) * h, d = 1e-4;
      const Vec3 w = logQ(att(t - h / 2).conjugate() * att(t + h / 2)) / h;
      const Vec3 a = (pos(t + d) - 2 * pos(t) + pos(t - d)) / (d * d);
      p.add(w + truth.g, att(t - h / 2).conjugate() * (a - g) + truth.a, h);
    }
    pre.push_back(p);
  }
  const auto e = inertialOnly(T, pre, fixScale);
  CHECK(e.ok && e.iterations < 100);
  const double tiltErr = std::acos(std::min(1.0, (e.Rwg * Vec3(0, 0, -1)).dot(g.normalized()))) * 57.2958;
  double dv = 0;
  for (size_t i = 0; i < vel.size(); ++i) dv = std::max(dv, (e.v[i] - vel[i]).norm());
  std::printf("inertial-only (%s): gravity %.3f deg, scale %.4f of %.1f, gyro bias %.5f, accel bias %.4f, velocity %.4f\n",
              fixScale ? "metric" : "free scale", tiltErr, e.scale, scale, (e.bias.g - truth.g).norm(),
              (e.bias.a - truth.a).norm(), dv);
  CHECK(tiltErr < 0.5);
  CHECK((e.bias.g - truth.g).norm() < 1e-3);
  CHECK(std::abs(e.scale / scale - 1) < 0.02);
  CHECK(dv < 0.03);
}

// A textured wall at a known disparity; the right camera has another exposure.
static void testStereo(bool byRow) {
  Camera cam;
  cam.stereo = true;
  Config cfg;
  cfg.stereoByRow = byRow;
  cv::Mat wall(480, 900, CV_8U, cv::Scalar(120));
  for (int i = 0; i < 2500; ++i)
    cv::rectangle(wall, cv::Rect(int(uni(0, 880)), int(uni(0, 460)), int(uni(5, 40)), int(uni(5, 40))), cv::Scalar(uni(20, 200)), -1);
  cv::GaussianBlur(wall, wall, {5, 5}, 1.2);
  const auto view = [&](double shift, double gain, double offset) {
    cv::Mat m;
    cv::warpAffine(wall, m, cv::Matx23d(1, 0, -shift, 0, 1, 0), {640, 480}, cv::INTER_CUBIC);
    m.convertTo(m, CV_8U, gain, offset);
    return m;
  };
  OrbExtractor orb(cfg);
  const auto features = [&](const cv::Mat& m) { OrbImage o; orb.extract(m, o.kps, o.desc, &o.pyramid); return o; };
  const OrbImage left = features(view(100, 1, 0));
  // warpAffine moves by whole 1/32 pixels.
  for (double d : {3.0, 7.3125, 20.65625, 60.5}) {
    const auto m = matchStereo(left, features(view(100 + d, 1.15, 8)), cam, cfg);
    std::vector<double> e;
    int wrong = 0;
    for (float x : m)
      if (x > 0) e.push_back(x - d), wrong += std::abs(x - d) > 1;
    std::sort(e.begin(), e.end());
    CHECK(e.size() > 400);
    if (e.empty()) return;
    std::printf("stereo (%s) at %.2f px: %zu matches, median error %.3f px, %d wrong\n", byRow ? "row" : "features", d, e.size(), e[e.size() / 2], wrong);
    CHECK(std::abs(e[e.size() / 2]) < 0.06 && wrong < int(e.size()) / 50);
  }
  // Nearer than the shortest depth allowed: no match is better than a wrong one.
  int n = 0;
  for (float x : matchStereo(left, features(view(100 + cam.bf() / cam.zMin + 40, 1, 0)), cam, cfg)) n += x > 0;
  std::printf("stereo (%s) nearer than allowed: %d matches\n", byRow ? "row" : "features", n);
  CHECK(n < 20);
  for (float x : matchStereo(left, OrbImage(), cam, cfg)) CHECK(x < 0);
}

int main() {
  testStereo(false);
  testStereo(true);
  testInertial(true);
  testInertial(false);
  testLie();
  for (bool rig : {false, true}) testPose(rig), testBA(rig), testBidirectional(rig);
  testRig();
  testPoseGraph();
  testAlign();
  testVocabulary();
  testMapEditing();
  std::printf(failures ? "%d checks failed\n" : "all tests passed\n", failures);
  return failures;
}
