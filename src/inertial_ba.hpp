// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// Visual-inertial optimisation: [C] eq. 4 over a window of keyframes, and the two-frame problem
// used for tracking ([C] Sec. V-C).
#pragma once
#include "imu.hpp"
#include "optimizer.hpp"
namespace revisia {
struct ImuCalib {
  SE3 Tbc;            // first camera -> body
  ImuNoise noise;
  double gyroWalk = 2e-5, accelWalk = 3e-3;  // random walk densities of the biases
};

// 15 whitened residuals between two body states: rotation, velocity, position, bias changes.
using Vec15 = Eigen::Matrix<double, 15, 1>;
Vec15 inertialResidual(const Preintegrated& p, const Eigen::Matrix<double, 9, 9>& whiten, const ImuCalib& c,
                       const Vec3& gravity, const SE3& Tcw1, const BodyState& s1, const SE3& Tcw2, const BodyState& s2);
Eigen::Matrix<double, 9, 9> whitening(const Preintegrated& p);

struct InertialProblem {
  Vec3 gravity{0, 0, -kGravity};
  ImuCalib calib;
  std::vector<int> state;         // per keyframe of the BAProblem: index into states, or -1
  std::vector<BodyState> states;
  std::vector<char> fixed;        // per state
  struct Edge { int k1, k2; const Preintegrated* pre; };  // indices of keyframes
  std::vector<Edge> edges;
};
BAReport solveInertialBA(BAProblem& p, InertialProblem& q, const Cameras& cams, int iterations, bool robust,
                         const std::atomic<bool>* stop);

// Gaussian knowledge about (pose, state) from everything before the window.
struct StatePrior {
  bool valid = false;
  SE3 Tcw;
  BodyState s;
  Eigen::Matrix<double, 15, 15> info = Eigen::Matrix<double, 15, 15>::Zero();
};
// Optimises the current and the previous frame; map points stay fixed. `prior` holds the previous
// frame on entry and the current one (previous marginalised out) on return. Returns visual inliers.
int optimizeInertialPose(const FrameData& f, SE3& Tcw, BodyState& s, SE3& TcwPrev, BodyState& sPrev,
                         const Preintegrated& pre, StatePrior& prior, const Vec3& gravity, const ImuCalib& calib,
                         std::vector<char>& outlier, const Cameras& cams, const Config& cfg);
// Dead reckoning from a body state.
void predict(const Preintegrated& pre, const Vec3& gravity, const ImuCalib& c, const SE3& Tcw1, const BodyState& s1,
             SE3& Tcw2, BodyState& s2);
}  // namespace revisia
