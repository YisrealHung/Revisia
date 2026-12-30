// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "inertial_ba.hpp"
namespace revisia {
using Mat15 = Eigen::Matrix<double, 15, 15>;
using Mat1530 = Eigen::Matrix<double, 15, 30>;
using Vec30 = Eigen::Matrix<double, 30, 1>;

Eigen::Matrix<double, 9, 9> whitening(const Preintegrated& p) {
  Eigen::Matrix<double, 9, 9> c = p.cov;
  c.diagonal().array() += 1e-10;
  return Eigen::Matrix<double, 9, 9>(c.llt().matrixL()).inverse();
}

Vec15 inertialResidual(const Preintegrated& p, const Eigen::Matrix<double, 9, 9>& whiten, const ImuCalib& c,
                       const Vec3& g, const SE3& Tcw1, const BodyState& s1, const SE3& Tcw2, const BodyState& s2) {
  const SE3 Tcb = c.Tbc.inverse(), B1 = Tcw1.inverse() * Tcb, B2 = Tcw2.inverse() * Tcb;
  const Quat Rt = B1.q.conjugate();
  const double t = p.dt;
  Eigen::Matrix<double, 9, 1> r;
  r << logQ(p.rotation(s1.b).conjugate() * Rt * B2.q), Rt * (s2.v - s1.v - g * t) - p.velocity(s1.b),
      Rt * (B2.t - B1.t - s1.v * t - 0.5 * g * t * t) - p.position(s1.b);
  Vec15 out;
  const double q = std::sqrt(std::max(t, 1e-6));
  out << whiten * r, (s2.b.g - s1.b.g) / (c.gyroWalk * q), (s2.b.a - s1.b.a) / (c.accelWalk * q);
  return out;
}

namespace {
void stepState(SE3& T, BodyState& s, int k, double d) {  // one of the 15 parameters of a frame
  if (k < 6) { Vec6 x = Vec6::Zero(); x[k] = d; T = T.plus(x); }
  else if (k < 9) s.v[k - 6] += d;
  else if (k < 12) s.b.g[k - 9] += d;
  else s.b.a[k - 12] += d;
}
void stepState(SE3& T, BodyState& s, const Vec15& d) {
  T = T.plus(d.head<6>());
  s.v += d.segment<3>(6);
  s.b.g += d.segment<3>(9);
  s.b.a += d.segment<3>(12);
}
// Numeric Jacobian over both frames. There are few inertial terms, so this costs little.
Mat1530 inertialJacobian(const Preintegrated& p, const Eigen::Matrix<double, 9, 9>& w, const ImuCalib& c,
                         const Vec3& g, const SE3& T1, const BodyState& s1, const SE3& T2, const BodyState& s2) {
  Mat1530 J;
  const double h = 1e-6;
  for (int k = 0; k < 30; ++k) {
    SE3 a1 = T1, a2 = T2, b1 = T1, b2 = T2;
    BodyState u1 = s1, u2 = s2, v1 = s1, v2 = s2;
    if (k < 15) stepState(a1, u1, k, h), stepState(b1, v1, k, -h);
    else stepState(a2, u2, k - 15, h), stepState(b2, v2, k - 15, -h);
    J.col(k) = (inertialResidual(p, w, c, g, a1, u1, a2, u2) - inertialResidual(p, w, c, g, b1, v1, b2, v2)) / (2 * h);
  }
  return J;
}
}  // namespace

BAReport solveInertialBA(BAProblem& p, InertialProblem& q, const Cameras& cams, int iterations, bool robust,
                         const std::atomic<bool>* stop) {
  // Unknowns: 6 per free pose, then 9 per free body state. The points are eliminated by solveBA's
  // hook, which hands over the reduced system to be completed with the inertial terms.
  int np = 0, ns = 0;
  std::vector<int> pose(p.kfs.size(), -1), st(q.states.size(), -1);
  for (size_t i = 0; i < pose.size(); ++i)
    if (!p.fixed[i]) pose[i] = 6 * np++;
  for (size_t i = 0; i < st.size(); ++i)
    if (!q.fixed[i]) st[i] = 6 * np + 9 * ns++;
  std::vector<Eigen::Matrix<double, 9, 9>> w;
  for (auto& e : q.edges) w.push_back(whitening(*e.pre));
  std::vector<BodyState> trial = q.states;
  BAExtra x;
  x.dim = 9 * ns;
  x.cost = [&](const std::vector<SE3>& T, bool atTrial) {
    const auto& s = atTrial ? trial : q.states;
    double c = 0;
    for (size_t n = 0; n < q.edges.size(); ++n) {
      const auto& e = q.edges[n];
      c += inertialResidual(*e.pre, w[n], q.calib, q.gravity, T[e.k1], s[q.state[e.k1]], T[e.k2], s[q.state[e.k2]]).squaredNorm();
    }
    return c;
  };
  x.linearize = [&](const std::vector<SE3>& T, Eigen::MatrixXd& H, Eigen::VectorXd& b) {
    for (size_t n = 0; n < q.edges.size(); ++n) {
      const auto& e = q.edges[n];
      const auto &s1 = q.states[q.state[e.k1]], &s2 = q.states[q.state[e.k2]];
      const Vec15 r = inertialResidual(*e.pre, w[n], q.calib, q.gravity, T[e.k1], s1, T[e.k2], s2);
      const Mat1530 J = inertialJacobian(*e.pre, w[n], q.calib, q.gravity, T[e.k1], s1, T[e.k2], s2);
      const Eigen::Matrix<double, 30, 30> JJ = J.transpose() * J;
      const Vec30 Jr = J.transpose() * r;
      const int at[4] = {pose[e.k1], st[q.state[e.k1]], pose[e.k2], st[q.state[e.k2]]};
      const int off[4] = {0, 6, 15, 21}, len[4] = {6, 9, 6, 9};
      for (int i = 0; i < 4; ++i) {
        if (at[i] < 0) continue;
        b.segment(at[i], len[i]) -= Jr.segment(off[i], len[i]);
        for (int j = 0; j < 4; ++j)
          if (at[j] >= 0 && at[i] >= at[j]) H.block(at[i], at[j], len[i], len[j]) += JJ.block(off[i], off[j], len[i], len[j]);
      }
    }
  };
  x.propose = [&](const Eigen::VectorXd& d) {
    trial = q.states;
    for (size_t i = 0; i < trial.size(); ++i) {
      if (st[i] < 0) continue;
      trial[i].v += d.segment<3>(st[i]);
      trial[i].b.g += d.segment<3>(st[i] + 3);
      trial[i].b.a += d.segment<3>(st[i] + 6);
    }
  };
  x.accept = [&] { q.states = trial; };
  return solveBA(p, cams, iterations, robust, stop, &x);
}

void predict(const Preintegrated& pre, const Vec3& g, const ImuCalib& c, const SE3& Tcw1, const BodyState& s1,
             SE3& Tcw2, BodyState& s2) {
  const SE3 B1 = Tcw1.inverse() * c.Tbc.inverse();
  const double t = pre.dt;
  const SE3 B2(B1.q * pre.rotation(s1.b), B1.t + s1.v * t + 0.5 * g * t * t + B1.q * pre.position(s1.b));
  s2.v = s1.v + g * t + B1.q * pre.velocity(s1.b);
  s2.b = s1.b;
  Tcw2 = (B2 * c.Tbc).inverse();
}

int optimizeInertialPose(const FrameData& f, SE3& T2, BodyState& s2, SE3& T1, BodyState& s1, const Preintegrated& pre,
                         StatePrior& prior, const Vec3& g, const ImuCalib& calib, std::vector<char>& outlier,
                         const Cameras& cams, const Config& cfg) {
  using Mat30 = Eigen::Matrix<double, 30, 30>;
  outlier.assign(f.kps.size(), 0);
  std::vector<int> id;
  for (size_t i = 0; i < f.kps.size(); ++i)
    if (f.mps[i]) id.push_back(int(i));
  const auto w = whitening(pre);
  const auto visual = [&](const SE3& T, bool robust, Eigen::Matrix<double, 6, 6>* H, Vec6* b) {
    double c = 0;
    for (int i : id) {
      if (outlier[i]) continue;
      const Camera& cam = cams[f.cam[i]];
      const Vec3 pr = T * f.mps[i]->pos, pc = cam.fromRig(pr);
      if (pc.z() < 0.02) { c += 100; continue; }
      Vec3 r = Vec3(f.kps[i].pt.x, f.kps[i].pt.y, f.uR[i]) - cam.project(pc);
      if (f.uR[i] < 0) r.z() = 0;
      const double info = std::pow(cfg.scale, -2.0 * f.kps[i].octave), x = info * r.squaredNorm();
      const double lim = f.uR[i] < 0 ? kChi2 : kChi3;
      const double wt = robust && x > lim ? std::sqrt(lim / x) : 1;
      c += robust && x > lim ? 2 * std::sqrt(lim * x) - lim : x;
      if (!H) continue;
      Mat3 jp = cam.rigJacobian(pr);
      if (f.uR[i] < 0) jp.row(2).setZero();
      Eigen::Matrix<double, 3, 6> J;
      J << -jp * skew(pr), jp;
      *H += wt * info * J.transpose() * J;
      *b += wt * info * J.transpose() * r;
    }
    return c;
  };
  const auto priorError = [&](const SE3& T, const BodyState& s) {
    Vec15 e;  // the update that takes the prior mean to (T, s)
    const Quat dq = T.q * prior.Tcw.q.conjugate();
    e << logQ(dq), T.t - dq * prior.Tcw.t, s.v - prior.s.v, s.b.g - prior.s.b.g, s.b.a - prior.s.b.a;
    return e;
  };
  const auto cost = [&](const SE3& a, const BodyState& sa, const SE3& b, const BodyState& sb, bool robust) {
    double c = visual(b, robust, nullptr, nullptr) + inertialResidual(pre, w, calib, g, a, sa, b, sb).squaredNorm();
    if (prior.valid) { const Vec15 e = priorError(a, sa); c += e.dot(prior.info * e); }
    return c;
  };
  const auto linearize = [&](bool robust, Mat30& H, Vec30& b) {
    const Mat1530 J = inertialJacobian(pre, w, calib, g, T1, s1, T2, s2);
    H = J.transpose() * J;
    b = -J.transpose() * inertialResidual(pre, w, calib, g, T1, s1, T2, s2);
    Eigen::Matrix<double, 6, 6> Hv = Eigen::Matrix<double, 6, 6>::Zero();
    Vec6 bv = Vec6::Zero();
    visual(T2, robust, &Hv, &bv);
    H.block<6, 6>(15, 15) += Hv;
    b.segment<6>(15) += bv;
    if (prior.valid) {
      Mat15 Jp;  // numeric: the prior error is nonlinear in the rotation only
      for (int k = 0; k < 15; ++k) {
        SE3 a = T1, c = T1;
        BodyState u = s1, v = s1;
        stepState(a, u, k, 1e-6);
        stepState(c, v, k, -1e-6);
        Jp.col(k) = (priorError(a, u) - priorError(c, v)) / 2e-6;
      }
      H.topLeftCorner<15, 15>() += Jp.transpose() * prior.info * Jp;
      b.head<15>() -= Jp.transpose() * prior.info * priorError(T1, s1);
    }
  };
  int inliers = 0;
  Mat30 H;
  Vec30 b;
  for (int round = 0; round < 3; ++round) {
    const bool robust = round < 2;
    double c = cost(T1, s1, T2, s2, robust), lambda = 1e-5;
    linearize(robust, H, b);
    for (int it = 0; it < 6; ++it) {
      Mat30 A = H;
      A.diagonal() *= 1 + lambda;
      A.diagonal().array() += 1e-8;
      if (!prior.valid) A.topLeftCorner<15, 15>().diagonal().array() += 1e12;  // previous state fixed
      const Vec30 d = A.ldlt().solve(b);
      if (!d.allFinite()) break;
      SE3 a = T1, e = T2;
      BodyState u = s1, v = s2;
      stepState(a, u, Vec15(d.head<15>()));
      stepState(e, v, Vec15(d.tail<15>()));
      const double cn = cost(a, u, e, v, robust);
      if (cn < c) {
        const bool done = c - cn < 1e-4 * c;
        T1 = a, s1 = u, T2 = e, s2 = v, c = cn;
        lambda *= 0.2;
        linearize(robust, H, b);
        if (done) break;
      } else if ((lambda *= 10) > 1e4) break;
    }
    inliers = 0;
    for (int i : id) {
      const Camera& cam = cams[f.cam[i]];
      const Vec3 pc = cam.fromRig(T2 * f.mps[i]->pos);
      Vec3 r = Vec3(f.kps[i].pt.x, f.kps[i].pt.y, f.uR[i]) - cam.project(pc);
      if (f.uR[i] < 0) r.z() = 0;
      outlier[i] = pc.z() < 0.02 || std::pow(cfg.scale, -2.0 * f.kps[i].octave) * r.squaredNorm() > (f.uR[i] < 0 ? kChi2 : kChi3);
      inliers += !outlier[i];
    }
  }
  linearize(false, H, b);
  if (!prior.valid) H.topLeftCorner<15, 15>().diagonal().array() += 1e12;
  const Mat15 A = H.topLeftCorner<15, 15>() + 1e-8 * Mat15::Identity();
  Mat15 info = H.bottomRightCorner<15, 15>() - H.bottomLeftCorner<15, 15>() * A.ldlt().solve(Mat15(H.topRightCorner<15, 15>()));
  prior.info = 0.5 * (info + info.transpose());
  prior.Tcw = T2;
  prior.s = s2;
  prior.valid = true;
  return inliers;
}
}  // namespace revisia
