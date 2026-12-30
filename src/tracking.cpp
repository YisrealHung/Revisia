// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <future>
#include <opencv2/calib3d.hpp>

#include "system.hpp"
namespace revisia {
namespace {
double nowMs() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace
Frame System::makeFrame(const std::vector<View>& views, double ts) {
  struct Part { std::vector<cv::KeyPoint> kps; std::vector<Desc> desc; std::vector<float> depth; };
  const auto see = [&](size_t c) {
    Part p;
    if (c >= views.size() || views[c].gray.empty() || views[c].second.empty()) return p;
    const Camera& cam = cams_[c];
    const cv::Mat &gray = views[c].gray, &second = views[c].second;
    std::vector<float> disparity;
    if (cam.stereo) {
      OrbImage a, b;
      auto right = std::async(std::launch::async, [&] {
        if (cfg_.stereoByRow) b.pyramid = orbRight_[c].makePyramid(second);
        else orbRight_[c].extract(second, b.kps, b.desc, &b.pyramid);
      });
      orb_[c].extract(gray, a.kps, a.desc, &a.pyramid);
      right.get();
      disparity = matchStereo(a, b, cam, cfg_);
      p.kps = std::move(a.kps), p.desc = std::move(a.desc);
    } else {
      orb_[c].extract(gray, p.kps, p.desc);
    }
    const size_t n = p.kps.size();
    p.depth.assign(n, -1);
    for (size_t i = 0; i < n; ++i) {
      if (cam.stereo) {
        if (disparity[i] > 0) p.depth[i] = float(cam.bf() / disparity[i]);
        continue;
      }
      const int x = cvRound(p.kps[i].pt.x), y = cvRound(p.kps[i].pt.y);
      if (x < 0 || y < 0 || x >= second.cols || y >= second.rows) continue;
      const float d = second.at<float>(y, x);
      if (d > 0) p.depth[i] = d;
    }
    const auto& D = cam.dist;
    if (n && (D[0] != 0 || D[1] != 0 || D[2] != 0 || D[3] != 0 || D[4] != 0)) {
      std::vector<cv::Point2f> a(n), b;
      for (size_t i = 0; i < n; ++i) a[i] = p.kps[i].pt;
      const cv::Matx33d K(cam.fx, 0, cam.cx, 0, cam.fy, cam.cy, 0, 0, 1);
      cv::undistortPoints(a, b, K, cv::Mat(1, 5, CV_64F, const_cast<double*>(D.data())), cv::noArray(), K);
      for (size_t i = 0; i < n; ++i) p.kps[i].pt = b[i];
    }
    return p;
  };
  std::vector<std::future<Part>> others;
  for (size_t c = 1; c < cams_.size(); ++c) others.push_back(std::async(std::launch::async, see, c));
  Frame f;
  f.ts = ts;
  for (size_t c = 0; c < cams_.size(); ++c) {
    const Part p = c ? others[c - 1].get() : see(0);
    f.kps.insert(f.kps.end(), p.kps.begin(), p.kps.end());
    f.desc.insert(f.desc.end(), p.desc.begin(), p.desc.end());
    f.depth.insert(f.depth.end(), p.depth.begin(), p.depth.end());
    f.cam.insert(f.cam.end(), p.kps.size(), uint8_t(c));
  }
  const size_t n = f.kps.size();
  f.uR.assign(n, -1);
  f.mps.assign(n, nullptr);
  f.outlier.assign(n, 0);
  for (size_t i = 0; i < n; ++i)
    if (f.depth[i] > 0) f.uR[i] = float(f.kps[i].pt.x - cams_[f.cam[i]].bf() / f.depth[i]);  // [B] eq. 1
  f.buildGrid(cams_);
  return f;
}

TrackResult System::track(const std::vector<View>& views, double ts) {
  now_ = ts;
  diag_ = FrameDiag();
  const double t0 = nowMs();
  Frame f = makeFrame(views, ts);
  diag_.msExtract = nowMs() - t0;
  ++frameId_;
  KeyFrame* inserted = nullptr;
  TrackResult res;
  {
    ++atlas.trackingWaits;
    std::unique_lock<std::mutex> lk(atlas.mutex);
    --atlas.trackingWaits;
    bool ok = false;
    if (state_ == State::NoMap) {
      ok = !cfg_.localizeOnly && initialize(f);
      if (ok) inserted = lastKf_;
    } else {
      if (last_.ref) {
        Atlas::resolveRef(last_.ref, last_.Tcr);
        const SE3 now = last_.Tcr * last_.ref->Tcw;  // follow corrections made since the last frame
        last_.body.v = (now.q.conjugate() * last_.Tcw.q) * last_.body.v;
        last_.Tcw = now;
      }
      if (state_ == State::Lost && lostSince_ < 0) lostSince_ = ts;  // first image after loading a map
      if (imuOn_) prepareImu(f);
      if (state_ == State::Ok) {
        const double t1 = nowMs();
        ok = trackMotion(f);
        diag_.msMotion = nowMs() - t1;
        ok = ok && trackLocalMap(f);
        if (ok && !diag_.onMap && frameId_ % cfg_.relocalizeEvery == 0) {  // beside the map: look for it
          Frame g = f;
          Map* const now = atlas.active;
          std::fill(g.mps.begin(), g.mps.end(), nullptr);
          if (relocalize(g) && trackLocalMap(g) && diag_.onMap) {
            f = std::move(g);
            diag_.relocalized = true;
            ++stats.relocalized;
            lastRelocFrame_ = frameId_;
            hasVelocity_ = false;
            event("back on map " + std::to_string(atlas.active->id));
          } else diag_.onMap = false, atlas.active = now;
        }
        if (imuReady()) {  // [C] short-term lost: go on with the IMU for up to 5 s
          if (!ok) ok = recoverWithImu(f);
          if (ok) visualLostSince_ = -1;
          else {
            if (visualLostSince_ < 0) visualLostSince_ = ts, event("short-term lost, using the IMU");
            if (ts - visualLostSince_ < 5.0 && predictPose(f, f.Tcw)) {
              ok = diag_.predicted = true;
              std::fill(f.mps.begin(), f.mps.end(), nullptr);
              f.ref = last_.ref;
              prior_.valid = false;
            }
            else visualLostSince_ = -1;
          }
        }
      }
      if (!ok) {
        std::fill(f.mps.begin(), f.mps.end(), nullptr);
        ok = relocalize(f) && trackLocalMap(f);
        if (ok) {
          diag_.relocalized = true;
          ++stats.relocalized;
          lastRelocFrame_ = frameId_;
          hasVelocity_ = false;
          event("relocalized in map " + std::to_string(atlas.active->id));
        }
      }
      if (ok) {
        if (state_ == State::Ok && lastRelocFrame_ != frameId_) {
          velocity_ = f.Tcw * last_.Tcw.inverse();
          hasVelocity_ = true;
          travelled_ += velocity_.center().norm();
          turned_ += logQ(velocity_.q).norm() * 57.2958;
        } else ++odometry_;
        state_ = State::Ok;
        if (!diag_.predicted && needKeyFrame(f)) inserted = insertKeyFrame(f);
      } else {
        if (state_ == State::Ok) {
          state_ = State::Lost;
          lostSince_ = ts;
          ++stats.lost;
          event("tracking lost");
        }
        // With an IMU the 5 s are over: a new map at once.
        if (!cfg_.localizeOnly && (ts - lostSince_ > cfg_.lostSecondsNewMap || imuReady())) {
          leaveMap();
          ok = initialize(f);
          if (ok) inserted = lastKf_;
        }
      }
    }
    res.ok = ok;
    res.predicted = diag_.predicted;
    FrameLog l;
    l.ts = ts;
    l.ok = ok;
    if (ok) {
      f.Tcr = f.Tcw * f.ref->Tcw.inverse();
      res.Tcw = l.online = f.Tcw;
      res.mapId = l.mapId = atlas.active->id;
      for (size_t i = 0; i < f.mps.size(); ++i) res.inliers += f.mps[i] != nullptr;
      l.ref = f.ref;
      l.Tcr = f.Tcr;
      res.onMap = diag_.onMap;
      if (cfg_.localizeOnly) makeTemporaryPoints(f);
      last_ = std::move(f);
    }
    diag_.keyframe = inserted != nullptr;
    diag_.msTotal = nowMs() - t0;
    l.diag = diag_;
    log_.push_back(l);
  }
  if (inserted) {
    if (cfg_.synchronous) {
      mapKeyFrame(inserted);
      recognize(inserted);
    } else {
      { std::lock_guard<std::mutex> q(mapQm_); mapQueue_.push_back(inserted); }
      mapCv_.notify_one();
    }
  }
  return res;
}

bool System::initialize(Frame& f) {
  int n = 0;
  for (float d : f.depth) n += d > 0;
  if (n < cfg_.initMinDepthPoints) return false;
  if (!atlas.active || !atlas.active->kfs.empty()) atlas.newMap();
  f.Tcw = SE3();
  KeyFrame* k = atlas.createKeyFrame(f, frameId_);
  for (size_t i = 0; i < f.kps.size(); ++i)  // [B] all points with depth start the map
    if (f.depth[i] > 0) f.mps[i] = atlas.createPoint(f.unproject(cams_, int(i)), k, int(i));
  ++stats.keyframes;
  k->travelled = travelled_, k->turned = turned_, k->odometry = ++odometry_;
  f.ref = lastKf_ = k;
  if (imuOn_) sinceKf_ = std::make_unique<Preintegrated>(ImuBias(), imu_.noise), prior_.valid = false, visualLostSince_ = -1;
  lastKfFrame_ = frameId_;
  hasVelocity_ = false;
  state_ = State::Ok;
  return true;
}

int System::dropOutliers(Frame& f) {
  int n = 0;
  for (size_t i = 0; i < f.mps.size(); ++i) {
    if (f.mps[i] && (f.outlier[i] || f.mps[i]->bad)) f.mps[i] = nullptr;
    n += f.mps[i] != nullptr;
  }
  return n;
}

// [B] Sec. III-F: with a fixed map, the close points of the last image carry the pose on where the
// map has none. They live for one frame only.
void System::makeTemporaryPoints(Frame& f) {
  std::deque<MapPoint> next;
  const SE3 Twc = f.Tcw.inverse();
  for (size_t i = 0; i < f.kps.size(); ++i) {
    if (f.mps[i] && f.mps[i]->ref) continue;  // a point of the map
    f.mps[i] = nullptr;
    if (f.depth[i] <= 0 || f.depth[i] > cfg_.closeFactor * cams_[f.cam[i]].baseline) continue;
    MapPoint& p = next.emplace_back();
    p.pos = Twc * f.unproject(cams_, int(i));
    p.desc = f.desc[i];
    const Vec3 ray = p.pos - f.center(cams_, int(i));
    const double d = ray.norm();
    p.normal = ray / d;
    p.dMax = d * std::pow(cfg_.scale, f.kps[i].octave) / cams_[f.cam[i]].zoom;
    p.dMin = p.dMax / std::pow(cfg_.scale, cfg_.levels - 1);
    f.mps[i] = &p;
  }
  temporary_.swap(next);
}

// Part of the images, in cells that hold any feature, where inliers of the map lie. A few points at
// one edge, as when leaving the map, fix the pose badly however many they are.
double System::mapCover(const Frame& f) const {
  constexpr int nx = 8, ny = 6;
  std::vector<char> cell(cams_.size() * nx * ny, 0);
  for (size_t i = 0; i < f.kps.size(); ++i) {
    const Camera& cam = cams_[f.cam[i]];
    const int x = std::clamp(int(f.kps[i].pt.x * nx / float(cam.width)), 0, nx - 1);
    const int y = std::clamp(int(f.kps[i].pt.y * ny / float(cam.height)), 0, ny - 1);
    cell[size_t((f.cam[i] * ny + y) * nx + x)] |= f.mps[i] && f.mps[i]->ref && !f.outlier[i] ? 3 : 1;
  }
  const auto known = std::count(cell.begin(), cell.end(), 3);
  return double(known) / double(std::max<long>(1, known + std::count(cell.begin(), cell.end(), 1)));
}

bool System::trackMotion(Frame& f) {
  std::vector<MapPoint*> pts;
  std::unordered_set<MapPoint*> seen;
  for (auto* p : last_.mps) {
    while (p && p->replaced) p = p->replaced;
    if (p && !p->bad && seen.insert(p).second) pts.push_back(p);
  }
  // Constant velocity first; then a wide search around the last pose ([A] Sec. V-B).
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (attempt == 0 && !hasVelocity_ && !imuReady()) continue;
    f.Tcw = attempt == 0 ? velocity_ * last_.Tcw : last_.Tcw;
    if (attempt == 0 && imuReady()) predictPose(f, f.Tcw);
    std::fill(f.mps.begin(), f.mps.end(), nullptr);
    ProjSearch s{cfg_.motionRadius * (attempt ? 2.5f : 1.f), cfg_.hammingGuided, cfg_.ratioGuided, true};
    const auto m = searchProjected(f, f.Tcw, pts, cams_, cfg_, s);
    int n = 0;
    for (size_t i = 0; i < m.size(); ++i)
      if (m[i] >= 0) f.mps[m[i]] = pts[i], ++n;
    diag_.motionMatches = n;
    diag_.motionInliers = 0;
    if (n < cfg_.minMotionMatches) continue;
    diag_.motionInliers = optimizePose(f, f.Tcw, f.outlier, cams_, cfg_);
    if (diag_.motionInliers < cfg_.minMotionInliers) continue;
    diag_.motionAttempt = attempt;
    dropOutliers(f);
    return true;
  }
  return false;
}

// [A] Sec. V-C over all maps of the Atlas ([C] Sec. III). [C] uses MLPnP so that any camera model
// works; this version has a pinhole camera only and uses SQPnP inside RANSAC.
bool System::relocalize(Frame& f) {
  if (f.bow.empty()) voc_.transform(f.desc, f.bow, f.fv);
  auto all = atlas.db.query(f.bow);
  std::vector<KeyFrame*> cand;
  std::unordered_set<KeyFrame*> covered;
  for (auto& [s, k] : all) {
    if (s < 0.75 * all.front().first || cand.size() >= 5) break;  // [A] 75 % of the best score
    if (covered.count(k)) continue;
    cand.push_back(k);
    for (auto& [o, w] : k->covis) covered.insert(o);
  }
  for (auto* k : cand) {
    const auto all = searchByBow(*k, f, [&](int i) { return k->mps[i] && !k->mps[i]->bad; },
                               [](int) { return true; }, cfg_.hammingStrict, cfg_.ratioBow);
    for (size_t c = 0; c < cams_.size(); ++c) {  // one camera finds the pose, then all refine it
      const Camera& cam = cams_[c];
      const cv::Matx33d K(cam.fx, 0, cam.cx, 0, cam.fy, cam.cy, 0, 0, 1);
      std::vector<std::pair<int, int>> m;
      for (auto& [i, j] : all)
        if (f.cam[j] == c) m.push_back({i, j});
      if (m.size() < 15) continue;
      std::vector<cv::Point3d> X;
      std::vector<cv::Point2d> x;
      for (auto& [i, j] : m) {
        const Vec3& p = k->mps[i]->pos;
        X.emplace_back(p.x(), p.y(), p.z());
        x.emplace_back(f.kps[j].pt.x, f.kps[j].pt.y);
      }
      cv::Mat rv, tv;
      std::vector<int> in;
      if (!cv::solvePnPRansac(X, x, K, cv::noArray(), rv, tv, false, 200, 4.f, 0.99, in, cv::SOLVEPNP_SQPNP) ||
          in.size() < 10)
        continue;
      f.Tcw = SE3(expQ(Vec3(rv.at<double>(0), rv.at<double>(1), rv.at<double>(2))),
                  Vec3(tv.at<double>(0), tv.at<double>(1), tv.at<double>(2)));
      if (c) f.Tcw = cam.mount.inverse() * f.Tcw;
      std::fill(f.mps.begin(), f.mps.end(), nullptr);
      for (int i : in) f.mps[m[i].second] = k->mps[m[i].first];
      if (optimizePose(f, f.Tcw, f.outlier, cams_, cfg_) < 10) continue;
      dropOutliers(f);
      // Guided search for the rest of the points seen around the candidate.
      std::unordered_set<MapPoint*> have(f.mps.begin(), f.mps.end());
      std::vector<MapPoint*> pts;
      auto window = k->bestCovis(10);
      window.push_back(k);
      for (auto* w : window)
        for (auto* p : w->mps)
          if (p && !p->bad && have.insert(p).second) pts.push_back(p);
      const auto g = searchProjected(f, f.Tcw, pts, cams_, cfg_, {10, cfg_.hammingGuided, cfg_.ratioGuided, true});
      for (size_t i = 0; i < g.size(); ++i)
        if (g[i] >= 0) f.mps[g[i]] = pts[i];
      if (optimizePose(f, f.Tcw, f.outlier, cams_, cfg_) < cfg_.minRelocInliers) continue;
      dropOutliers(f);
      if (k->map != atlas.active) {  // continue in the map that was recognised
        Map* old = atlas.active;
        atlas.active = k->map;
        if (!old->saved && int(old->kfs.size()) < cfg_.minMapKeyFrames) atlas.dropMap(old), ++stats.dropped;
      }
      f.ref = k;
      return true;
    }
  }
  std::fill(f.mps.begin(), f.mps.end(), nullptr);
  return false;
}

bool System::trackLocalMap(Frame& f) {  // [A] Sec. V-D
  const double t0 = nowMs();
  diag_.onMap = true;
  std::vector<MapPoint*> temp(f.mps.size(), nullptr);  // set aside: they must not take a map point's feature
  bool haveTemp = false;
  if (cfg_.localizeOnly)
    for (size_t i = 0; i < f.mps.size(); ++i)
      if (f.mps[i] && !f.mps[i]->ref) temp[i] = f.mps[i], f.mps[i] = nullptr, haveTemp = true;
  std::map<KeyFrame*, int, bool (*)(KeyFrame*, KeyFrame*)> votes(kfLess);
  for (auto*& p : f.mps) {
    while (p && p->replaced) p = p->replaced;
    if (p && p->bad) p = nullptr;
    if (p)
      for (auto& [k, i] : p->obs) ++votes[k];
  }
  if (votes.empty() && !haveTemp) return false;
  if (votes.empty()) f.ref = last_.ref;
  std::vector<KeyFrame*> k1;
  int best = 0;
  for (auto& [k, n] : votes) {
    if (k->bad) continue;
    k1.push_back(k);
    if (n > best) best = n, f.ref = k;
  }
  std::sort(k1.begin(), k1.end(), [&](auto* a, auto* b) {
    return votes[a] != votes[b] ? votes[a] > votes[b] : a->id > b->id;
  });
  std::vector<KeyFrame*> local;
  std::unordered_set<KeyFrame*> in;
  for (auto* k : k1)
    if (int(local.size()) < cfg_.maxLocalKeyFrames && in.insert(k).second) local.push_back(k);
  const size_t n1 = local.size();
  for (size_t i = 0; i < n1; ++i)
    for (auto* k : local[i]->bestCovis(10))
      if (int(local.size()) < cfg_.maxLocalKeyFrames && in.insert(k).second) local.push_back(k);
  ++localStamp_;
  for (auto* p : f.mps)
    if (p) p->taken = localStamp_, ++p->visible;
  std::vector<MapPoint*> pts;
  for (auto* k : local)
    for (auto* p : k->mps)
      if (p && !p->bad && p->taken != localStamp_) p->taken = localStamp_, pts.push_back(p);
  const float wide = frameId_ - lastRelocFrame_ < 3 || state_ != State::Ok ? 2.f : 1.f;
  std::vector<char> visible;
  const auto m = searchProjected(f, f.Tcw, pts, cams_, cfg_,
                                 {cfg_.localRadius * wide, cfg_.hammingGuided, cfg_.ratioGuided, true}, &visible);
  for (size_t i = 0; i < m.size(); ++i) {
    pts[i]->visible += visible[i];
    diag_.localVisible += visible[i];
    if (m[i] >= 0) f.mps[m[i]] = pts[i], ++diag_.localMatches;
  }
  diag_.localKfs = int(local.size());
  diag_.localPoints = int(pts.size());
  if (cfg_.localizeOnly) {
    // The map alone decides the pose where it covers enough of the image, so that no drift enters.
    // Elsewhere its points and the temporary ones are used together.
    const SE3 start = f.Tcw;
    const auto fromMap = f.mps;
    const auto matched = f.mps.size() - size_t(std::count(f.mps.begin(), f.mps.end(), nullptr));
    if (int(matched) < cfg_.minLocalInliers || optimizeFrame(f) < cfg_.minLocalInliers || mapCover(f) < cfg_.minMapCover) {
      f.Tcw = start;
      f.mps = fromMap;
      for (size_t i = 0; i < f.mps.size(); ++i)
        if (!f.mps[i]) f.mps[i] = temp[i];
      optimizeFrame(f);
      diag_.onMap = false;
    }
  } else optimizeFrame(f);
  const int n = dropOutliers(f);
  diag_.inliers = n;
  diag_.inliersDepth = diag_.inliersOld = 0;
  for (size_t i = 0; i < f.mps.size(); ++i) {
    MapPoint* p = f.mps[i];
    if (!p) continue;
    ++p->found;
    diag_.inliersDepth += f.uR[i] >= 0;
    diag_.inliersOld += lastKf_->id - p->lastSeenKf > 10;
    p->lastSeenKf = lastKf_->id;
  }
  diag_.msLocal = nowMs() - t0;
  return n >= (imuReady() ? cfg_.minInertialInliers : cfg_.minLocalInliers);
}

bool System::needKeyFrame(const Frame& f) {
  if (cfg_.localizeOnly) return false;
  const bool relocated = frameId_ - lastRelocFrame_ <= cfg_.kfMaxGapFrames;  // [A] condition 1
  if (relocated && atlas.active->kfs.size() > size_t(cfg_.kfMaxGapFrames)) return false;
  int tracked = 0, compared = 0, close = 0, creatable = 0;
  const int minObs = atlas.active->kfs.size() > 2 ? cfg_.kfRefMinObs : 1;
  for (size_t i = 0; i < f.mps.size(); ++i) {
    const bool c = f.depth[i] > 0 && f.depth[i] < cfg_.closeFactor * cams_[f.cam[i]].baseline;
    if (f.mps[i]) ++tracked, close += c, compared += int(f.mps[i]->obs.size()) >= minObs;
    else creatable += c;
  }
  const int ref = f.ref->trackedPoints(minObs);
  const bool needClose = close < cfg_.closeTracked && creatable > cfg_.closeCreatable;  // [B]
  const long gap = frameId_ - lastKfFrame_;
  size_t queued;
  { std::lock_guard<std::mutex> q(mapQm_); queued = mapQueue_.size(); }
  const bool idle = cfg_.synchronous ? gap >= 3 : queued == 0 && !mapBusy_;
  if (needClose && queued < 3 && gap >= 2) { stopBA_ = true; return true; }
  // [C] keyframes at 4 Hz until the IMU is initialised; [own] every 0.5 s later, so that the chain holds.
  if (imuOn_ && queued < 3 && f.ts - lastKf_->ts >= (atlas.active->imuStage ? 0.5 : 0.25)) return true;
  if (tracked < cfg_.kfMinPoints || compared >= cfg_.kfRefRatio * ref) return false;  // [A] 3 and 4
  if (idle) return true;
  if (gap > cfg_.kfMaxGapFrames && queued < 3) { stopBA_ = true; return true; }
  return false;
}

KeyFrame* System::insertKeyFrame(Frame& f) {
  KeyFrame* k = atlas.createKeyFrame(f, frameId_);
  for (size_t i = 0; i < f.mps.size(); ++i)
    if (f.mps[i]) atlas.observe(f.mps[i], k, int(i));
  const SE3 Twc = f.Tcw.inverse();
  for (size_t c = 0; c < cams_.size(); ++c) {
    std::vector<std::pair<float, int>> d;
    for (size_t i = 0; i < f.mps.size(); ++i)
      if (f.cam[i] == c && f.depth[i] > 0) d.push_back({f.depth[i], int(i)});
    std::sort(d.begin(), d.end());
    int n = 0;
    for (auto& [z, i] : d) {  // all close points, or the 100 nearest where few are close
      if (z > cfg_.closeFactor * cams_[c].baseline && n >= cfg_.closeTracked) break;
      ++n;
      if (!f.mps[i]) f.mps[i] = atlas.createPoint(Twc * f.unproject(cams_, i), k, i);
    }
  }
  k->travelled = travelled_, k->turned = turned_, k->odometry = odometry_;
  atlas.setParent(k, f.ref);  // provisional; local mapping links it by shared points
  if (imuOn_) linkImu(k, f);
  f.ref = lastKf_ = k;
  lastKfFrame_ = frameId_;
  ++stats.keyframes;
  return k;
}

void System::leaveMap() {
  Map* m = atlas.active;
  // [C] a map lost within 15 s after the IMU initialisation is not reliable.
  if ((!m->saved && int(m->kfs.size()) < cfg_.minMapKeyFrames) || (m->imuStage > 0 && now_ - m->imuTime < 15)) {
    atlas.dropMap(m);
    ++stats.dropped;
    event("map " + std::to_string(m->id) + " dropped");
  }
  atlas.newMap();
  ++stats.newMaps;
  state_ = State::NoMap;
  event("new map " + std::to_string(atlas.active->id));
}
void System::startNewMap() {
  std::lock_guard<std::mutex> lk(atlas.mutex);
  if (state_ != State::NoMap) leaveMap();
}
}  // namespace revisia
