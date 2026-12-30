// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "optimizer.hpp"

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <functional>
namespace revisia {
using Mat6 = Eigen::Matrix<double, 6, 6>;
using Mat36 = Eigen::Matrix<double, 3, 6>;
using Mat63 = Eigen::Matrix<double, 6, 3>;
namespace {
// Residual (observed - predicted) in pixels; the third row is zero without depth.
// The point is in rig coordinates.
bool residual(const Camera& cam, const Vec3& pr, double u, double v, double ur, Vec3& r) {
  const Vec3 pc = cam.fromRig(pr);
  if (pc.z() < 0.02) return false;
  r = Vec3(u, v, ur) - cam.project(pc);
  if (ur < 0) r.z() = 0;
  return true;
}
double chiLimit(double ur) { return ur < 0 ? kChi2 : kChi3; }
double huber(double chi2, double lim, double& w) {
  if (chi2 <= lim) { w = 1; return chi2; }
  const double e = std::sqrt(chi2), d = std::sqrt(lim);
  w = d / e;
  return 2 * d * e - lim;
}
Mat36 poseJacobian(const Mat3& jp, const Vec3& pc) {  // d projection / d (rotation, translation)
  Mat36 j;
  j << -jp * skew(pc), jp;
  return j;
}
}  // namespace

int optimizePose(const FrameData& f, SE3& T, std::vector<char>& outlier, const Cameras& cams, const Config& cfg) {
  outlier.assign(f.kps.size(), 0);
  std::vector<int> id;
  std::vector<double> info;
  for (size_t i = 0; i < f.kps.size(); ++i)
    if (f.mps[i]) id.push_back(int(i)), info.push_back(std::pow(cfg.scale, -2.0 * f.kps[i].octave));
  if (id.size() < 4) return 0;
  auto cost = [&](const SE3& P, bool robust, Mat6* H, Vec6* b) {
    double c = 0;
    if (H) H->setZero(), b->setZero();
    for (size_t n = 0; n < id.size(); ++n) {
      const int i = id[n];
      if (outlier[i]) continue;
      const Vec3 pc = P * f.mps[i]->pos;
      Vec3 r;
      if (!residual(cams[f.cam[i]], pc, f.kps[i].pt.x, f.kps[i].pt.y, f.uR[i], r)) { c += 100; continue; }
      const double lim = chiLimit(f.uR[i]);
      double w = 1;
      const double x = info[n] * r.squaredNorm();
      c += robust ? huber(x, lim, w) : x;
      if (!H) continue;
      Mat3 jp = cams[f.cam[i]].rigJacobian(pc);
      if (f.uR[i] < 0) jp.row(2).setZero();
      const Mat36 J = poseJacobian(jp, pc);
      H->noalias() += w * info[n] * J.transpose() * J;
      b->noalias() += w * info[n] * J.transpose() * r;
    }
    return c;
  };
  int inliers = 0;
  for (int round = 0; round < 4; ++round) {  // re-select the inliers after each round
    const bool robust = round < 3;
    double lambda = 1e-4;
    Mat6 H;
    Vec6 b;
    double c = cost(T, robust, &H, &b);
    for (int it = 0; it < 10; ++it) {
      Mat6 A = H;
      A.diagonal() *= 1 + lambda;
      A.diagonal().array() += 1e-9;
      const Vec6 d = A.ldlt().solve(b);
      if (!d.allFinite()) break;
      const SE3 P = T.plus(d);
      const double cn = cost(P, robust, nullptr, nullptr);
      if (cn < c) {
        const bool done = (c - cn) < 1e-5 * c;
        T = P;
        lambda = std::max(1e-9, lambda * 0.2);
        c = cost(T, robust, &H, &b);
        if (done) break;
      } else if ((lambda *= 8) > 1e6) break;
    }
    inliers = 0;
    for (size_t n = 0; n < id.size(); ++n) {
      const int i = id[n];
      Vec3 r;
      const bool ok = residual(cams[f.cam[i]], T * f.mps[i]->pos, f.kps[i].pt.x, f.kps[i].pt.y, f.uR[i], r) &&
                      info[n] * r.squaredNorm() < chiLimit(f.uR[i]);
      outlier[i] = !ok;
      inliers += ok;
    }
    if (inliers < 4) return inliers;
  }
  return inliers;
}

void BAProblem::build(const std::vector<KeyFrame*>& opt, const std::vector<KeyFrame*>& fix, const Config& cfg,
                      const std::function<bool(KeyFrame*)>& allowFixed) {
  static long stamp = 0;  // guarded by the map lock
  const long s = ++stamp;
  std::vector<double> info;
  for (int l = 0; l < cfg.levels; ++l) info.push_back(std::pow(cfg.scale, -2.0 * l));
  auto add = [&](KeyFrame* k, bool f) {
    if (k->bad || k->mark == s) return;
    k->mark = s;
    k->index = int(kfs.size());
    kfs.push_back(k);
    T.push_back(k->Tcw);
    fixed.push_back(f);
  };
  for (auto* k : fix) add(k, true);
  for (auto* k : opt) add(k, false);
  const size_t n = kfs.size();
  for (size_t a = 0; a < n; ++a)
    for (auto* p : kfs[a]->mps) {
      if (!p || p->bad || p->mark == s) continue;
      p->mark = s;
      const size_t first = obs.size();
      for (auto& [k, i] : p->obs) {
        if (k->bad) continue;
        if (k->mark != s) {
          if (!allowFixed || !allowFixed(k)) continue;
          add(k, true);
        }
        obs.push_back({k->index, int(pts.size()), k->cam[i], k->kps[i].pt.x, k->kps[i].pt.y, k->uR[i],
                       info[size_t(k->kps[i].octave)], false});
      }
      if (obs.size() - first < 2) { obs.resize(first); continue; }  // a single view adds nothing
      pts.push_back(p);
      X.push_back(p->pos);
    }
}

BAReport solveBA(BAProblem& p, const Cameras& cams, int iterations, bool robust, const std::atomic<bool>* stop,
                 BAExtra* extra) {
  BAReport rep;
  std::vector<int> var(p.kfs.size(), -1);
  int nv = 0;
  for (size_t k = 0; k < var.size(); ++k)
    if (!p.fixed[k]) var[k] = nv++;
  const int np = int(p.X.size());
  if (!nv || p.obs.empty()) return rep;
  std::vector<int> start(np + 1, 0);
  for (auto& o : p.obs) ++start[o.p + 1];
  for (int i = 0; i < np; ++i) start[i + 1] += start[i];

  auto cost = [&](const std::vector<SE3>& T, const std::vector<Vec3>& X) {
    double c = 0, w;
    for (auto& o : p.obs) {
      if (o.out) continue;
      Vec3 r;
      if (!residual(cams[o.cam], T[o.k] * X[o.p], o.u, o.v, o.ur, r)) { c += 1000; continue; }
      const double x = o.info * r.squaredNorm();
      c += robust ? huber(x, chiLimit(o.ur), w) : x;
    }
    return c;
  };
  std::vector<Mat6> Hc(nv);
  Eigen::VectorXd bc(6 * nv);
  std::vector<Mat3> Hp(np), Hi(np);
  std::vector<Vec3> bp(np);
  std::vector<Mat63> W(p.obs.size()), Y(p.obs.size());
  double c = cost(p.T, p.X) + (extra ? extra->cost(p.T, false) : 0), lambda = 1e-4;
  rep.before = c;
  bool relin = true;
  const int dim = 6 * nv + (extra ? extra->dim : 0);
  Eigen::MatrixXd S(dim, dim), He;
  Eigen::VectorXd be;
  for (int it = 0; it < iterations; ++it) {
    if (stop && *stop) { rep.aborted = true; break; }
    if (relin) {
      for (auto& m : Hc) m.setZero();
      bc.setZero();
      for (int i = 0; i < np; ++i) Hp[i].setZero(), bp[i].setZero();
      std::vector<Mat3> R(p.T.size());
      for (size_t k = 0; k < R.size(); ++k) R[k] = p.T[k].q.toRotationMatrix();
      for (size_t n = 0; n < p.obs.size(); ++n) {
        auto& o = p.obs[n];
        W[n].setZero();
        if (o.out) continue;
        const Vec3 pc = R[o.k] * p.X[o.p] + p.T[o.k].t;
        Vec3 r;
        if (!residual(cams[o.cam], pc, o.u, o.v, o.ur, r)) continue;
        double w = 1;
        if (robust) huber(o.info * r.squaredNorm(), chiLimit(o.ur), w);
        w *= o.info;
        Mat3 jc = cams[o.cam].rigJacobian(pc);
        if (o.ur < 0) jc.row(2).setZero();
        const Mat3 Jp = jc * R[o.k];
        Hp[o.p].noalias() += w * Jp.transpose() * Jp;
        bp[o.p].noalias() += w * Jp.transpose() * r;
        const int v = var[o.k];
        if (v < 0) continue;
        const Mat36 J = poseJacobian(jc, pc);
        Hc[v].noalias() += w * J.transpose() * J;
        bc.segment<6>(6 * v).noalias() += w * J.transpose() * r;
        W[n].noalias() = w * J.transpose() * Jp;
      }
      if (extra) {
        He = Eigen::MatrixXd::Zero(dim, dim);
        be = Eigen::VectorXd::Zero(dim);
        extra->linearize(p.T, He, be);
      }
      relin = false;
    }
    S.setZero();
    Eigen::VectorXd b = Eigen::VectorXd::Zero(dim);
    b.head(6 * nv) = bc;
    if (extra) {
      S = He;
      S.diagonal() *= 1 + lambda;
      S.diagonal().tail(extra->dim).array() += 1e-6;
      b += be;
    }
    for (int v = 0; v < nv; ++v) {
      Mat6 h = Hc[v];
      h.diagonal() *= 1 + lambda;
      h.diagonal().array() += 1e-6;
      S.block<6, 6>(6 * v, 6 * v) += h;
    }
    for (int i = 0; i < np; ++i) {
      Mat3 h = Hp[i];
      h.diagonal() *= 1 + lambda;
      h.diagonal().array() += 1e-6;
      Hi[i] = h.inverse();
      const Vec3 hb = Hi[i] * bp[i];
      for (int n = start[i]; n < start[i + 1]; ++n) {
        const int v = var[p.obs[n].k];
        if (v < 0 || p.obs[n].out) continue;
        Y[n].noalias() = W[n] * Hi[i];
        b.segment<6>(6 * v).noalias() -= W[n] * hb;
        for (int m = start[i]; m <= n; ++m) {
          const int u = var[p.obs[m].k];
          if (u < 0 || p.obs[m].out) continue;
          if (v >= u) S.block<6, 6>(6 * v, 6 * u).noalias() -= Y[n] * W[m].transpose();
          else S.block<6, 6>(6 * u, 6 * v).noalias() -= W[m] * Y[n].transpose();
        }
      }
    }
    Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Lower> llt(S);
    ++rep.iterations;
    bool ok = llt.info() == Eigen::Success;
    if (ok) {
      const Eigen::VectorXd d = llt.solve(b);
      ok = d.allFinite();
      if (ok) {
        std::vector<SE3> T = p.T;
        std::vector<Vec3> X = p.X;
        for (size_t k = 0; k < T.size(); ++k)
          if (var[k] >= 0) T[k] = T[k].plus(d.segment<6>(6 * var[k]));
        for (int i = 0; i < np; ++i) {
          Vec3 r = bp[i];
          for (int n = start[i]; n < start[i + 1]; ++n)
            if (var[p.obs[n].k] >= 0 && !p.obs[n].out)
              r.noalias() -= W[n].transpose() * d.segment<6>(6 * var[p.obs[n].k]);
          X[i] += Hi[i] * r;
        }
        if (extra) extra->propose(d);
        const double cn = cost(T, X) + (extra ? extra->cost(T, true) : 0);
        ok = cn < c;
        if (ok) {
          if (extra) extra->accept();
          const bool done = (c - cn) < 1e-4 * c;
          p.T.swap(T);
          p.X.swap(X);
          c = cn;
          lambda = std::max(1e-9, lambda * 0.2);
          relin = true;
          if (done) break;
        }
      }
    }
    if (!ok && (lambda *= 8) > 1e8) break;
  }
  rep.after = c;
  return rep;
}

void markOutliers(BAProblem& p, const Cameras& cams) {
  for (auto& o : p.obs) {
    Vec3 r;
    o.out = !residual(cams[o.cam], p.T[o.k] * p.X[o.p], o.u, o.v, o.ur, r) || o.info * r.squaredNorm() > chiLimit(o.ur);
  }
}

BAReport solvePoseGraph(std::vector<SE3>& T, const std::vector<char>& fixed, const std::vector<GraphEdge>& edges,
                        int iterations) {
  BAReport rep;
  std::vector<int> var(T.size(), -1);
  int nv = 0;
  for (size_t i = 0; i < T.size(); ++i)
    if (!fixed[i]) var[i] = nv++;
  if (!nv) return rep;
  auto err = [](const GraphEdge& e, const SE3& a, const SE3& b) {
    const SE3 E = e.Tij * b * a.inverse();
    Vec6 r;
    r << logQ(E.q), E.t;
    return r;
  };
  auto cost = [&](const std::vector<SE3>& P) {
    double c = 0;
    for (auto& e : edges) c += err(e, P[e.i], P[e.j]).squaredNorm();
    return c;
  };
  double c = rep.before = cost(T), lambda = 1e-6;
  using Sparse = Eigen::SparseMatrix<double>;
  Eigen::SimplicialLDLT<Sparse> ldlt;
  bool analysed = false;
  while (rep.iterations < iterations) {
    ++rep.iterations;
    std::vector<Eigen::Triplet<double>> tr;
    Eigen::VectorXd b = Eigen::VectorXd::Zero(6 * nv);
    auto block = [&](int r, int s, const Mat6& m) {
      for (int x = 0; x < 6; ++x)
        for (int y = 0; y < 6; ++y)
          if (r > s || x >= y) tr.emplace_back(6 * r + x, 6 * s + y, m(x, y));
    };
    for (auto& e : edges) {
      const int vi = var[e.i], vj = var[e.j];
      if (vi < 0 && vj < 0) continue;
      const Vec6 r = err(e, T[e.i], T[e.j]);
      Mat6 Ji = Mat6::Zero(), Jj = Mat6::Zero();
      const double h = 1e-6;
      for (int k = 0; k < 6; ++k) {
        Vec6 d = Vec6::Zero();
        d[k] = h;
        if (vi >= 0) Ji.col(k) = (err(e, T[e.i].plus(d), T[e.j]) - err(e, T[e.i].plus(-d), T[e.j])) / (2 * h);
        if (vj >= 0) Jj.col(k) = (err(e, T[e.i], T[e.j].plus(d)) - err(e, T[e.i], T[e.j].plus(-d))) / (2 * h);
      }
      if (vi >= 0) block(vi, vi, Ji.transpose() * Ji), b.segment<6>(6 * vi) -= Ji.transpose() * r;
      if (vj >= 0) block(vj, vj, Jj.transpose() * Jj), b.segment<6>(6 * vj) -= Jj.transpose() * r;
      if (vi >= 0 && vj >= 0) {
        if (vi > vj) block(vi, vj, Ji.transpose() * Jj);
        else block(vj, vi, Jj.transpose() * Ji);
      }
    }
    for (int k = 0; k < 6 * nv; ++k) tr.emplace_back(k, k, 1e-9);
    Sparse H(6 * nv, 6 * nv);
    H.setFromTriplets(tr.begin(), tr.end());
    bool stepped = false, done = false;
    while (lambda < 1e8) {
      Sparse A = H;
      for (int k = 0; k < 6 * nv; ++k) A.coeffRef(k, k) *= 1 + lambda;
      if (!analysed) ldlt.analyzePattern(A), analysed = true;
      ldlt.factorize(A);
      if (ldlt.info() == Eigen::Success) {
        const Eigen::VectorXd d = ldlt.solve(b);
        std::vector<SE3> P = T;
        for (size_t i = 0; i < P.size(); ++i)
          if (var[i] >= 0) P[i] = P[i].plus(d.segment<6>(6 * var[i]));
        const double cn = cost(P);
        if (cn < c) {
          done = (c - cn) < 1e-6 * c;
          T.swap(P);
          c = cn;
          lambda = std::max(1e-12, lambda * 0.1);
          stepped = true;
          break;
        }
      }
      lambda *= 10;
    }
    if (!stepped || done) break;
  }
  rep.after = c;
  return rep;
}

bool alignRigid(const std::vector<Vec3>& a, const std::vector<Vec3>& b, SE3& T) {
  if (a.size() < 3) return false;
  Vec3 ca(0, 0, 0), cb(0, 0, 0);
  for (size_t i = 0; i < a.size(); ++i) ca += a[i], cb += b[i];
  ca /= double(a.size());
  cb /= double(a.size());
  Mat3 M = Mat3::Zero();
  for (size_t i = 0; i < a.size(); ++i) M += (b[i] - cb) * (a[i] - ca).transpose();
  Eigen::JacobiSVD<Mat3> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
  if (svd.singularValues()[1] < 1e-8) return false;  // the points lie on a line
  Mat3 D = Mat3::Identity();
  D(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? -1 : 1;
  const Mat3 R = svd.matrixU() * D * svd.matrixV().transpose();
  T = SE3(Quat(R), cb - R * ca);
  return true;
}

int optimizeBidirectional(SE3& T, std::vector<BiObs>& obs, const Cameras& cams) {
  auto point = [&](const BiObs& o, const SE3& P) { return o.reverse ? o.Tw * (P.inverse() * o.X) : P * o.X; };
  auto cost = [&](const SE3& P, Mat6* H, Vec6* b) {
    double c = 0;
    if (H) H->setZero(), b->setZero();
    for (auto& o : obs) {
      if (o.out) continue;
      const Vec3 pc = point(o, P);
      Vec3 r;
      if (!residual(cams[o.cam], pc, o.u, o.v, o.ur, r)) { c += 100; continue; }
      double w = 1;
      c += huber(o.info * r.squaredNorm(), chiLimit(o.ur), w);
      if (!H) continue;
      Mat3 jc = cams[o.cam].rigJacobian(pc);
      if (o.ur < 0) jc.row(2).setZero();
      Mat36 J;
      if (!o.reverse) J = poseJacobian(jc, pc);
      else {  // P^-1 X with P <- exp(d) P moves by -R^T (skew(-X) w + t)
        const Mat3 A = jc * (o.Tw.q * P.q.conjugate()).toRotationMatrix();
        J << A * skew(o.X), -A;
      }
      H->noalias() += w * o.info * J.transpose() * J;
      b->noalias() += w * o.info * J.transpose() * r;
    }
    return c;
  };
  int inliers = 0;
  for (int round = 0; round < 3; ++round) {
    Mat6 H;
    Vec6 b;
    double c = cost(T, &H, &b), lambda = 1e-4;
    for (int it = 0; it < 10; ++it) {
      Mat6 A = H;
      A.diagonal() *= 1 + lambda;
      A.diagonal().array() += 1e-9;
      const Vec6 d = A.ldlt().solve(b);
      if (!d.allFinite()) break;
      const SE3 P = T.plus(d);
      const double cn = cost(P, nullptr, nullptr);
      if (cn < c) {
        const bool done = c - cn < 1e-5 * c;
        T = P;
        lambda *= 0.2;
        c = cost(T, &H, &b);
        if (done) break;
      } else if ((lambda *= 8) > 1e6) break;
    }
    inliers = 0;
    for (auto& o : obs) {
      Vec3 r;
      o.out = !residual(cams[o.cam], point(o, T), o.u, o.v, o.ur, r) || o.info * r.squaredNorm() > chiLimit(o.ur);
      inliers += !o.out && !o.reverse;
    }
    if (inliers < 6) break;
  }
  return inliers;
}
}  // namespace revisia
