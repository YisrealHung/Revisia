// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "imu.hpp"
namespace revisia {
Mat3 rightJacobian(const Vec3& w) {
  const double a = w.norm();
  const Mat3 K = skew(w);
  if (a < 1e-6) return Mat3::Identity() - 0.5 * K;
  return Mat3::Identity() - (1 - std::cos(a)) / (a * a) * K + (a - std::sin(a)) / (a * a * a) * K * K;
}

void Preintegrated::reintegrate(const ImuBias& b) {
  Preintegrated p(b, noise);
  for (auto& s : samples) p.add(s.gyro, s.accel, s.dt);
  *this = std::move(p);
}
void Preintegrated::append(const Preintegrated& next) {
  for (auto& s : next.samples) add(s.gyro, s.accel, s.dt);
}
void Preintegrated::add(const Vec3& gyro, const Vec3& accel, double h) {
  if (h <= 0) return;
  samples.push_back({gyro, accel, h});
  const Vec3 a = accel - bias.a, w = (gyro - bias.g) * h;
  const Mat3 R = dR.toRotationMatrix(), Ra = R * skew(a), Jr = rightJacobian(w);
  const Quat step = expQ(w);
  const Mat3 St = step.conjugate().toRotationMatrix();
  Mat9 A = Mat9::Identity();
  A.block<3, 3>(0, 0) = St;
  A.block<3, 3>(3, 0) = -Ra * h;
  A.block<3, 3>(6, 0) = -0.5 * Ra * h * h;
  A.block<3, 3>(6, 3) = Mat3::Identity() * h;
  Eigen::Matrix<double, 9, 6> B = Eigen::Matrix<double, 9, 6>::Zero();
  B.block<3, 3>(0, 0) = Jr * h;
  B.block<3, 3>(3, 3) = R * h;
  B.block<3, 3>(6, 3) = 0.5 * R * h * h;
  Eigen::Matrix<double, 6, 1> q;
  q << Vec3::Constant(noise.gyro * noise.gyro / h), Vec3::Constant(noise.accel * noise.accel / h);
  cov = A * cov * A.transpose() + B * q.asDiagonal() * B.transpose();
  dp += dv * h + 0.5 * h * h * (R * a);  // position, velocity, rotation: each uses the old values
  JPa += JVa * h - 0.5 * h * h * R;
  JPg += JVg * h - 0.5 * h * h * Ra * JRg;
  dv += h * (R * a);
  JVa -= h * R;
  JVg -= h * Ra * JRg;
  JRg = St * JRg - Jr * h;
  dR = (dR * step).normalized();
  dt += h;
}
Quat Preintegrated::rotation(const ImuBias& b) const { return dR * expQ(JRg * (b.g - bias.g)); }
Vec3 Preintegrated::velocity(const ImuBias& b) const { return dv + JVg * (b.g - bias.g) + JVa * (b.a - bias.a); }
Vec3 Preintegrated::position(const ImuBias& b) const { return dp + JPg * (b.g - bias.g) + JPa * (b.a - bias.a); }

InertialEstimate inertialOnly(const std::vector<SE3>& Twb, const std::vector<Preintegrated>& pre, bool fixScale,
                              const ImuBias* knownBias, double sigmaG, double sigmaA) {
  using Vec9 = Eigen::Matrix<double, 9, 1>;
  InertialEstimate e;
  const int n = int(Twb.size());
  if (n < 4 || int(pre.size()) != n - 1) return e;
  std::vector<Preintegrated::Mat9> root;  // whitening
  for (auto& p : pre) {
    if (p.dt <= 0) return e;
    Preintegrated::Mat9 c = p.cov;
    c.diagonal().array() += 1e-12;
    root.push_back(Preintegrated::Mat9(c.llt().matrixL()).inverse());
  }
  if (knownBias) e.bias = *knownBias;
  // First guess: velocities from the poses, gravity from the mean specific force.
  Vec3 f(0, 0, 0);
  for (int i = 0; i < n; ++i) {
    const int a = std::max(0, i - 1), b = std::min(n - 1, i + 1);
    double t = 0;
    for (int j = a; j < b; ++j) t += pre[j].dt;
    e.v.push_back((Twb[b].t - Twb[a].t) / t);
    if (i + 1 < n) f += Twb[i].q * pre[i].dv;
  }
  if (f.norm() < 1e-6) return e;
  e.Rwg = Quat::FromTwoVectors(Vec3(0, 0, 1), f.normalized());
  // Residuals with velocities kept up to scale, as the state Y of the paper.
  const auto residual = [&](const InertialEstimate& x, int i) {
    const Vec3 g = x.Rwg * Vec3(0, 0, -kGravity);
    const Quat Rt = Twb[i].q.conjugate();
    const double t = pre[i].dt;
    Vec9 r;
    r << logQ(pre[i].rotation(x.bias).conjugate() * Rt * Twb[i + 1].q),
        Rt * (x.scale * (x.v[i + 1] - x.v[i]) - g * t) - pre[i].velocity(x.bias),
        Rt * (x.scale * (Twb[i + 1].t - Twb[i].t - x.v[i] * t) - 0.5 * g * t * t) - pre[i].position(x.bias);
    return Vec9(root[i] * r);
  };
  // Parameters: scale, 2 gravity angles, 6 biases, then the velocities.
  const auto step = [&](InertialEstimate& x, int k, double d) {
    if (k == 0) x.scale *= std::exp(d);                                      // [C] eq. 10
    else if (k < 3) x.Rwg = x.Rwg * expQ(Vec3(k == 1 ? d : 0, k == 2 ? d : 0, 0));  // [C] eq. 9
    else if (k < 6) x.bias.g[k - 3] += d;
    else if (k < 9) x.bias.a[k - 6] += d;
    else x.v[size_t(k - 9) / 3][(k - 9) % 3] += d;
  };
  const auto cost = [&](const InertialEstimate& x) {
    double c = x.bias.g.squaredNorm() / (sigmaG * sigmaG) + x.bias.a.squaredNorm() / (sigmaA * sigmaA);
    for (int i = 0; i + 1 < n; ++i) c += residual(x, i).squaredNorm();
    return c;
  };
  const int dim = 9 + 3 * n;
  double c = cost(e), lambda = 1e-3;
  Eigen::MatrixXd H(dim, dim);
  Eigen::VectorXd b(dim);
  bool relin = true;
  for (; e.iterations < 100; ++e.iterations) {
    if (relin) {
      H.setZero();
      b.setZero();
      for (int k = 0; k < 3; ++k) {
        H(3 + k, 3 + k) += 1 / (sigmaG * sigmaG);
        b[3 + k] -= e.bias.g[k] / (sigmaG * sigmaG);
        H(6 + k, 6 + k) += 1 / (sigmaA * sigmaA);
        b[6 + k] -= e.bias.a[k] / (sigmaA * sigmaA);
      }
      for (int i = 0; i + 1 < n; ++i) {
        const Vec9 r = residual(e, i);
        Eigen::Matrix<double, 9, 15> J;
        std::array<int, 15> id;
        for (int k = 0; k < 15; ++k) {
          id[k] = k < 9 ? k : 9 + 3 * i + (k - 9);
          InertialEstimate p = e, m = e;
          step(p, id[k], 1e-6);
          step(m, id[k], -1e-6);
          J.col(k) = (residual(p, i) - residual(m, i)) / 2e-6;
        }
        if (fixScale) J.col(0).setZero();
        if (knownBias) J.middleCols<6>(3).setZero();
        const Eigen::Matrix<double, 15, 15> JJ = J.transpose() * J;
        const Eigen::Matrix<double, 15, 1> Jr = J.transpose() * r;
        for (int p = 0; p < 15; ++p) {
          b[id[p]] -= Jr[p];
          for (int q = 0; q < 15; ++q) H(id[p], id[q]) += JJ(p, q);
        }
      }
      relin = false;
    }
    Eigen::MatrixXd A = H;
    A.diagonal() *= 1 + lambda;
    A.diagonal().array() += 1e-9;
    const Eigen::VectorXd d = A.ldlt().solve(b);
    InertialEstimate x = e;
    if (d.allFinite())
      for (int k = fixScale ? 1 : 0; k < dim; ++k)
        if (!knownBias || k < 3 || k >= 9) step(x, k, d[k]);
    const double cn = d.allFinite() ? cost(x) : 1e300;
    if (cn < c) {
      const bool done = c - cn < 1e-8 * c;
      const int it = e.iterations;
      e = x;
      e.iterations = it;
      c = cn;
      lambda = std::max(1e-12, lambda * 0.1);
      relin = true;
      if (done) break;
    } else if ((lambda *= 10) > 1e10) break;
  }
  e.Rwg.normalize();
  for (auto& v : e.v) v *= e.scale;
  e.cost = c;
  e.ok = e.v[0].allFinite();
  return e;
}
}  // namespace revisia
