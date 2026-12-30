// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <functional>

#include "map.hpp"
namespace revisia {
// Motion-only BA ([B] eq. 2). Marks outliers; returns the number of inliers.
int optimizePose(const FrameData& f, SE3& T, std::vector<char>& outlier, const Cameras& cams, const Config& cfg);

struct BAProblem {
  std::vector<KeyFrame*> kfs;
  std::vector<SE3> T;
  std::vector<char> fixed;
  std::vector<MapPoint*> pts;
  std::vector<Vec3> X;
  struct Obs { int k, p, cam; double u, v, ur, info; bool out; };
  std::vector<Obs> obs;  // grouped by point
  // All points seen by `opt` are optimised. Other keyframes that see them join with a fixed pose
  // if allowFixed accepts them. Call with the atlas locked.
  void build(const std::vector<KeyFrame*>& opt, const std::vector<KeyFrame*>& fix, const Config& cfg,
             const std::function<bool(KeyFrame*)>& allowFixed);
};
struct BAReport { double before = 0, after = 0; int iterations = 0; bool aborted = false; };
// More unknowns and terms behind the poses, e.g. inertial ones. H and b cover 6 per free pose in
// order, then `dim` extra unknowns; only the lower triangle of H is used.
struct BAExtra {
  int dim = 0;
  std::function<double(const std::vector<SE3>&, bool atTrial)> cost;
  std::function<void(const std::vector<SE3>&, Eigen::MatrixXd& H, Eigen::VectorXd& b)> linearize;
  std::function<void(const Eigen::VectorXd& step)> propose;
  std::function<void()> accept;
};
// Levenberg-Marquardt with the points eliminated (Schur complement); Huber cost while robust.
BAReport solveBA(BAProblem& p, const Cameras& cams, int iterations, bool robust, const std::atomic<bool>* stop,
                 BAExtra* extra = nullptr);
void markOutliers(BAProblem& p, const Cameras& cams);

struct GraphEdge { int i, j; SE3 Tij; };  // Tij = Ti * Tj^-1
// Pose graph with identity weights ([A] eq. 9); SE(3) because RGB-D scale is observable ([B]).
BAReport solvePoseGraph(std::vector<SE3>& T, const std::vector<char>& fixed, const std::vector<GraphEdge>& e,
                        int iterations);

// Horn / Kabsch without scale: T * a = b.
bool alignRigid(const std::vector<Vec3>& a, const std::vector<Vec3>& b, SE3& T);

struct BiObs {
  Vec3 X;        // point
  SE3 Tw;        // used only for reverse terms: window keyframe pose
  int cam;       // the camera that saw it
  double u, v, ur, info;
  bool reverse;  // false: X in the matched world seen by Ka; true: X in Ka's camera seen by Tw
  bool out;
};
// Bidirectional reprojection error over the pose of Ka in the matched world ([C] Sec. VI-A step 4).
int optimizeBidirectional(SE3& T, std::vector<BiObs>& obs, const Cameras& cams);
}  // namespace revisia
