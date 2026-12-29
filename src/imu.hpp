// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// IMU preintegration (Forster et al., the theory [C] cites) and the inertial-only estimation of
// [C] Sec. V-B. Not connected to the tracker yet.
#pragma once
#include "common.hpp"
namespace revisia {
constexpr double kGravity = 9.81;
struct ImuNoise {  // continuous-time densities
  double gyro = 1.7e-4, accel = 2e-3;
};
struct ImuBias { Vec3 g{0, 0, 0}, a{0, 0, 0}; };
struct BodyState { Vec3 v{0, 0, 0}; ImuBias b; };  // velocity in the world, biases
Mat3 rightJacobian(const Vec3& w);

// Motion between two keyframes in the body frame of the first one.
struct Preintegrated {
  using Mat9 = Eigen::Matrix<double, 9, 9>;
  explicit Preintegrated(const ImuBias& b = {}, const ImuNoise& n = {}) : bias(b), noise(n) {}
  void add(const Vec3& gyro, const Vec3& accel, double dt);   // keeps the sample for reintegrate
  void reintegrate(const ImuBias& b);                         // from the samples, with a new bias
  void append(const Preintegrated& next);                     // when the keyframe in between is culled
  struct Sample { Vec3 gyro, accel; double dt; };
  std::vector<Sample> samples;
  // First-order update for a bias other than the one used while integrating.
  Quat rotation(const ImuBias& b) const;
  Vec3 velocity(const ImuBias& b) const;
  Vec3 position(const ImuBias& b) const;
  ImuBias bias;
  ImuNoise noise;
  double dt = 0;
  Quat dR{1, 0, 0, 0};
  Vec3 dv{0, 0, 0}, dp{0, 0, 0};
  Mat9 cov = Mat9::Zero();  // order: rotation, velocity, position
  Mat3 JRg = Mat3::Zero(), JVg = Mat3::Zero(), JVa = Mat3::Zero(), JPg = Mat3::Zero(), JPa = Mat3::Zero();
};

struct InertialEstimate {
  bool ok = false;
  double scale = 1, cost = 0;
  Quat Rwg{1, 0, 0, 0};  // gravity in the world is Rwg * (0, 0, -9.81)
  ImuBias bias;
  std::vector<Vec3> v;   // metric body velocities in the world, one per keyframe
  int iterations = 0;
};
// Step 2 of [C] Sec. V-B: poses are fixed; gravity direction, biases and velocities (and the scale
// unless the sensor gives it) come from the IMU alone. pre[i] spans keyframes i and i + 1.
InertialEstimate inertialOnly(const std::vector<SE3>& Twb, const std::vector<Preintegrated>& pre, bool fixScale,
                              const ImuBias* knownBias = nullptr,  // given: only gravity, scale and velocities
                              double sigmaGyroBias = 0.02, double sigmaAccelBias = 0.2);  // [own] prior widths
}  // namespace revisia
