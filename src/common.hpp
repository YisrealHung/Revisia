// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// Basic types. Written from the papers only; see README.md for the sources:
//   [A] ORB-SLAM (2015)  [B] ORB-SLAM2 (2016)  [C] ORB-SLAM3 (2020)
//   [own] a value or rule the papers do not give, chosen here.
#pragma once
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <opencv2/core.hpp>
#include <vector>

namespace revisia {
using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;
using Vec6 = Eigen::Matrix<double, 6, 1>;
using Quat = Eigen::Quaterniond;

inline Mat3 skew(const Vec3& v) {
  Mat3 m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}
inline Quat expQ(const Vec3& w) {
  const double a = w.norm();
  if (a < 1e-10) return Quat(1, 0.5 * w.x(), 0.5 * w.y(), 0.5 * w.z()).normalized();
  return Quat(Eigen::AngleAxisd(a, w / a));
}
inline Vec3 logQ(Quat q) {
  if (q.w() < 0) q.coeffs() *= -1;
  const double n = q.vec().norm();
  if (n < 1e-10) return 2.0 * q.vec();
  return 2.0 * std::atan2(n, q.w()) / n * q.vec();
}

// Rigid transform; Tcw maps world points into the camera.
struct SE3 {
  Quat q{1, 0, 0, 0};
  Vec3 t{0, 0, 0};
  SE3() = default;
  SE3(const Quat& q_, const Vec3& t_) : q(q_.normalized()), t(t_) {}
  SE3 operator*(const SE3& o) const { return SE3(q * o.q, q * o.t + t); }
  Vec3 operator*(const Vec3& p) const { return q * p + t; }
  SE3 inverse() const { const Quat i = q.conjugate(); return SE3(i, -(i * t)); }
  // Camera centre in the world when this is Tcw.
  Vec3 center() const { return -(q.conjugate() * t); }
  // Left update by d = (rotation, translation).
  SE3 plus(const Vec6& d) const {
    const Quat e = expQ(d.head<3>());
    return SE3(e * q, e * t + d.tail<3>());
  }
};

struct Camera {
  double fx = 525, fy = 525, cx = 319.5, cy = 239.5;
  std::array<double, 5> dist{};  // k1 k2 p1 p2 k3
  int width = 640, height = 480;
  double baseline = 0.08;  // [B] about 8 cm for Kinect and Xtion; with stereo the distance of the two lenses
  bool stereo = false;     // the second image is that of the right camera instead of depth; both rectified
  double bf() const { return fx * baseline; }
  Vec3 ray(double u, double v) const { return Vec3((u - cx) / fx, (v - cy) / fy, 1.0); }
  // (u, v, virtual right u) [B] eq. 1 and 3
  Vec3 project(const Vec3& p) const {
    const double iz = 1.0 / p.z(), u = fx * p.x() * iz + cx;
    return Vec3(u, fy * p.y() * iz + cy, u - bf() * iz);
  }
  // d(u, v, uR) / d(camera point)
  Mat3 projectJacobian(const Vec3& p) const {
    const double iz = 1.0 / p.z(), iz2 = iz * iz;
    Mat3 j;
    j << fx * iz, 0, -fx * p.x() * iz2, 0, fy * iz, -fy * p.y() * iz2, fx * iz, 0,
        -fx * p.x() * iz2 + bf() * iz2;
    return j;
  }
  bool inImage(double u, double v) const { return u >= 0 && v >= 0 && u < width && v < height; }

  double zMin = 0.3, zMax = 40;  // [own] metres; stereo looks for depths in between

  // [own] Several cameras fixed to each other. The pose Tcw of a frame is that of the first camera, whose
  // coordinates are those of the rig; `mount` maps them into this camera.
  void setMount(const SE3& T) {
    mount = T;
    turn = T.q.toRotationMatrix();
    first = false;
  }
  SE3 mount;
  double zoom = 1;  // focal length relative to the first camera: how much larger things look
  Mat3 turn = Mat3::Identity();
  bool first = true;
  Vec3 fromRig(const Vec3& p) const { return first ? p : Vec3(turn * p + mount.t); }
  Vec3 toRig(const Vec3& p) const { return first ? p : Vec3(turn.transpose() * (p - mount.t)); }
  SE3 pose(const SE3& Tcw) const { return first ? Tcw : mount * Tcw; }
  Vec3 center(const SE3& Tcw) const { return first ? Tcw.center() : Vec3(Tcw.q.conjugate() * (toRig(Vec3::Zero()) - Tcw.t)); }
  // d(u, v, uR) / d(rig point)
  Mat3 rigJacobian(const Vec3& p) const {
    return first ? projectJacobian(p) : Mat3(projectJacobian(fromRig(p)) * turn);
  }
};
using Cameras = std::vector<Camera>;
// Twc: the poses of the cameras in any frame common to them.
inline Cameras makeRig(Cameras cams, const std::vector<SE3>& Twc) {
  for (size_t c = 1; c < cams.size(); ++c) {
    cams[c].setMount(Twc[c].inverse() * Twc[0]);
    cams[c].zoom = cams[c].fx / cams[0].fx;
  }
  return cams;
}

struct Config {
  // Features
  int features = 1000;         // [A] per camera
  int featuresTotal = 2000;    // [own] shared by all cameras, so that several stay fast enough
  int levels = 8;              // [A]
  float scale = 1.2f;          // [A]
  int cornersPerCell = 5;      // [A]
  int fastThreshold = 20;      // [own]
  int fastThresholdMin = 7;    // [own] used where a cell has too few corners
  // Descriptor distances out of 256 bits. Unrelated ORB pairs lie near 128.
  int hammingStrict = 60;      // [own] matching without a position prediction
  int hammingGuided = 85;      // [own] matching inside a small window
  float ratioBow = 0.75f;      // [own]
  float ratioGuided = 0.85f;   // [own]
  // Depth
  double closeFactor = 40;     // [B] close if depth < 40 baselines
  int closeTracked = 100;      // [B] tau_t, over all cameras
  int closeCreatable = 70;     // [B] tau_c
  int initMinDepthPoints = 300;  // [own]
  // Stereo
  bool stereoByRow = true;          // [own] search the patch along the row instead of matching features of both images
  int stereoRowLevel = 4;           // the coarsest search is done at this scale level or the feature's own
  float stereoRowRatio = 0.8f;      // (1 - best score) / (1 - score of the best other place)
  int stereoSearch = 4;               // [own] pixels at the scale level, around the matched corner
  int stereoFinerLevels = 4;          // [own] the last refinement is done this many levels below that of the feature
  float stereoMinGradient = 4;        // [own] mean squared slope along the row, grey levels per pixel
  float stereoMinCorrelation = 0.9f;  // [own]
  // Tracking
  float motionRadius = 12;     // [own] pixels at level 0
  float localRadius = 4;       // [own]
  int minMotionMatches = 20;   // [own]
  int minMotionInliers = 12;   // [own]
  int minLocalInliers = 30;    // [own] without IMU
  int minInertialInliers = 15; // [C] with IMU: fewer points means visually lost
  int kfMinPoints = 50;        // [A]
  double kfRefRatio = 0.9;     // [A]
  int kfRefMinObs = 1;         // [A] counts every point; 2 = only points seen by two keyframes (no gain on fr1)
  int kfMaxGapFrames = 20;     // [A]
  int minRelocInliers = 50;    // [own]
  double lostSecondsNewMap = 1.0;  // [own] visual case; [C] gives no number
  int minMapKeyFrames = 5;     // [own] smaller maps are dropped, not stored
  int maxLocalKeyFrames = 60;  // [own] bounds K1 u K2
  // Mapping
  int covisMin = 15;           // [A]
  int essentialMin = 100;      // [A]
  int triangulateNeighbors = 10;  // [own]
  int baMaxKeyFrames = 25;     // [own] optimised poses in local BA
  int baThreads = 2;           // [own]
  double cullRedundant = 0.9;  // [A]
  // Place recognition: [C] says "a threshold" for each of these
  int placeCandidates = 3;     // [C]
  int placeWindow = 5;         // [own] best covisible keyframes of a candidate
  int placeBowMatches = 20;    // [own]
  int placeRansacInliers = 15; // [own]
  int placeGuidedInliers = 50; // [own]
  float placeRadius1 = 8;      // [own]
  float placeRadius2 = 4;      // [own] [C]: second pass uses a smaller window
  int placeVerifyMatches = 30; // [own]
  int placeVerifyKeyFrames = 3;   // [C]
  int placeVerifyMaxFails = 2;    // [C]
  // [own] A loop may not correct more than the drift that the way since then can have caused: repeated
  // things such as shelves look alike, however well they match.
  double loopDrift = 0.03, loopDriftBase = 0.2;             // metres per metre, metres
  double loopTurn = 0.03, loopTurnBase = 3, loopTurnWay = 0.1;  // degrees per degree turned, degrees, degrees per metre
  double placeMaxTilt = 2.0;   // [own] degrees; [C]: roll and pitch below a threshold
  int maxInertialFullBA = 150; // [own] keyframes; [C]: full inertial BA only below a threshold
  bool loopClosing = true;
  bool globalBA = true;
  bool localizeOnly = false;   // [B] Sec. III-F: keep a loaded map as it is, no new keyframes
  double minMapCover = 0.5;    // [own] part of the image the map must cover to decide the pose alone
  int relocalizeEvery = 5;     // [own] frames between attempts to get back on the map in that mode
  bool trace = false;          // print why place recognition candidates fail
  bool synchronous = false;    // run all threads' work inline, for repeatable tests
};

// chi-square 95 % for 1, 2 and 3 degrees of freedom
constexpr double kChi1 = 3.841, kChi2 = 5.991, kChi3 = 7.815;

using Desc = std::array<uint64_t, 4>;
inline int hamming(const Desc& a, const Desc& b) {
  return __builtin_popcountll(a[0] ^ b[0]) + __builtin_popcountll(a[1] ^ b[1]) +
         __builtin_popcountll(a[2] ^ b[2]) + __builtin_popcountll(a[3] ^ b[3]);
}
}  // namespace revisia
