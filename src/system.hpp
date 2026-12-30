// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// The four threads of [C] Fig. 1: tracking (the caller), local mapping, loop and map merging,
// and full BA.
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <string>
#include <thread>

#include "inertial_ba.hpp"
#include "map.hpp"
#include "matcher.hpp"
#include "optimizer.hpp"
#include "orb.hpp"
#include "stereo.hpp"
namespace revisia {
// second: depth in metres (CV_32F), or the right image (CV_8U) if the camera is stereo.
struct View { cv::Mat gray, second; };
struct TrackResult {
  bool ok = false;
  bool predicted = false;  // from the IMU alone: too few map points were seen
  bool onMap = true;       // false: carried on from frame to frame beside a fixed map, so it drifts
  int mapId = -1, inliers = 0;
  SE3 Tcw;
};
// What each tracking stage did, to trace a difference between two systems to a stage.
struct FrameDiag {
  int motionAttempt = -1;                      // 0 velocity, 1 wide search, -1 neither
  int motionMatches = 0, motionInliers = 0;    // of the last attempt made
  int localKfs = 0, localPoints = 0, localVisible = 0, localMatches = 0;
  int inliers = 0, inliersDepth = 0, inliersOld = 0;  // old: not tracked for more than 10 keyframes
  bool relocalized = false, keyframe = false, predicted = false, onMap = true;
  double msExtract = 0, msMotion = 0, msLocal = 0, msTotal = 0;  // msTotal includes waiting for the lock
};
struct FrameLog {
  double ts = 0;
  bool ok = false;
  int mapId = -1;
  SE3 online;             // pose as reported at the time
  KeyFrame* ref = nullptr;
  SE3 Tcr;
  FrameDiag diag;
};
struct Stats {
  int keyframes = 0, culledKf = 0, localBA = 0, localBAAborted = 0, loops = 0, merges = 0, globalBA = 0,
      relocalized = 0, lost = 0, newMaps = 0, dropped = 0, candidates = 0, implausible = 0, inertialBA = 0;
  double localBAms = 0, localBAmsMax = 0, mapMs = 0;
};

class System {
 public:
  // One to four cameras that expose together. Poses are those of the first one.
  System(const Config& cfg, const Cameras& cams, const Vocabulary& voc);
  System(const Config& cfg, const Camera& cam, const Vocabulary& voc) : System(cfg, Cameras{cam}, voc) {}
  ~System();
  void enableImu(const ImuCalib& c);  // before the first frame
  // Samples in time order; all samples up to the time of a frame must arrive before that frame.
  void addImu(double ts, const Vec3& gyro, const Vec3& accel);
  // One entry per camera; an empty one, or one with an empty image, is a camera that gave none this time.
  TrackResult track(const std::vector<View>& views, double ts);
  TrackResult track(const cv::Mat& gray, const cv::Mat& second, double ts) { return track({{gray, second}}, ts); }
  void startNewMap();  // as after a long loss; the old map stays in the Atlas
  void finish();       // wait until all queued work is done and stop the threads
  const std::vector<FrameLog>& log() const { return log_; }
  // The maps as a file (mapfile.cpp). Save after finish(); load before the first image. After loading,
  // the first images are looked up in the maps; a pose with mapId 0 is in the coordinates of the
  // first saved map. If they are not recognised, a new map is started and merged once it is.
  // After a successful save, *why is the number of maps in the file; more than one means that parts of
  // the site were not connected and have coordinates of their own.
  bool saveMap(const std::string& path, std::string* why = nullptr);
  bool loadMap(const std::string& path, std::string* why = nullptr);
  // Pose of a logged frame after all corrections; false if its map was dropped.
  bool refined(const FrameLog& f, SE3& Tcw, int& mapId);
  Stats stats;
  Atlas atlas;
  std::vector<std::string> events;  // loops, merges, losses with their time

 private:
  enum class State { NoMap, Ok, Lost };
  Frame makeFrame(const std::vector<View>& views, double ts);
  // tracking.cpp, all with the atlas locked
  bool initialize(Frame& f);
  bool trackMotion(Frame& f);
  bool relocalize(Frame& f);
  bool trackLocalMap(Frame& f);
  bool needKeyFrame(const Frame& f);
  KeyFrame* insertKeyFrame(Frame& f);
  void leaveMap();
  int dropOutliers(Frame& f);
  void makeTemporaryPoints(Frame& f);
  double mapCover(const Frame& f) const;
  // inertial.cpp
  void integrate(double t0, double t1, Preintegrated& p);
  bool imuReady() const { return imuOn_ && atlas.active && atlas.active->imuStage > 0; }
  void prepareImu(Frame& f);
  bool predictPose(Frame& f, SE3& Tcw);
  int optimizeFrame(Frame& f);
  bool recoverWithImu(Frame& f);
  void linkImu(KeyFrame* k, Frame& f);
  void imuMapping(KeyFrame* k);
  bool inertialBA(const std::vector<KeyFrame*>& chain, bool wholeMap, int iterations, const std::atomic<bool>* stop);
  // mapping.cpp
  void mappingLoop();
  void mapKeyFrame(KeyFrame* k);
  void cullRecentPoints(KeyFrame* k);
  void triangulate(KeyFrame* k);
  void fuseNeighbors(KeyFrame* k);
  int fuse(KeyFrame* k, const std::vector<MapPoint*>& pts, float radius, bool keepGiven);
  void localBA(KeyFrame* k);
  void cullKeyFrames(KeyFrame* k);
  void applyBA(BAProblem& p, bool eraseOutliers);
  bool queueEmpty();
  // loop.cpp
  struct Candidate {
    bool implausible = false;  // would move the map more than its drift allows
    KeyFrame* km = nullptr;
    std::vector<KeyFrame*> window;
    std::vector<MapPoint*> pts;
    SE3 G;  // matched world -> current world
    int verified = 0, fails = 0;
  };
  void loopLoop();
  void recognize(KeyFrame* ka);
  // These let tracking in between, so the map may change a little under them.
  bool alignCandidate(Atlas::Lock& lk, KeyFrame* ka, KeyFrame* km, Candidate& c);
  bool plausible(const KeyFrame* ka, const Candidate& c, double slack = 1) const;
  int refineInWindow(Atlas::Lock& lk, KeyFrame* ka, const Candidate& c, SE3& Tam, float radius);
  int countInWindow(KeyFrame* k, const Candidate& c, const SE3& T);
  void closeLoop(KeyFrame* ka, Candidate& c);
  void mergeMaps(KeyFrame* ka, Candidate& c);
  void essentialGraph(Map* m, const std::unordered_map<KeyFrame*, SE3>& before,
                      const std::unordered_set<KeyFrame*>& fixed,
                      const std::set<std::pair<KeyFrame*, KeyFrame*>>& bridges);
  void startGlobalBA(Map* m);
  void stopGlobalBA();
  void runGlobalBA(Map* m);
  void event(const std::string& s);

  Config cfg_;
  Cameras cams_;
  const Vocabulary& voc_;
  std::vector<OrbExtractor> orb_, orbRight_;  // per camera: they run at the same time
  State state_ = State::NoMap;
  Frame last_;
  std::deque<MapPoint> temporary_;  // localizeOnly: points of last_ from its depth, in no map (ref is null)
  FrameDiag diag_;
  SE3 velocity_;
  bool hasVelocity_ = false;
  long localStamp_ = 0;
  double travelled_ = 0, turned_ = 0;
  int odometry_ = 0;
  long frameId_ = 0, lastKfFrame_ = 0, lastRelocFrame_ = -1000;
  double lostSince_ = 0;
  std::vector<FrameLog> log_;
  KeyFrame* lastKf_ = nullptr;

  bool imuOn_ = false;
  ImuCalib imu_;
  struct ImuSample { double ts; Vec3 g, a; };
  std::deque<ImuSample> imuBuf_;
  std::unique_ptr<Preintegrated> sinceKf_;  // from the last keyframe to the current frame
  Preintegrated sinceFrame_;                // from the previous frame to the current one
  StatePrior prior_;
  std::atomic<long> mapEpoch_{0};           // counts changes of the map by the other threads
  long priorEpoch_ = -1;
  double visualLostSince_ = -1;             // short-term lost ([C] Sec. V-D)

  std::deque<KeyFrame*> mapQueue_, loopQueue_;
  std::mutex mapQm_, loopQm_, eventM_;
  std::condition_variable mapCv_, loopCv_;
  std::atomic<bool> mapBusy_{false}, loopBusy_{false}, stopBA_{false}, quit_{false}, stopGlobal_{false};
  std::vector<std::pair<MapPoint*, long>> recent_;
  Candidate pending_;
  long lastLoopKf_ = -1000;
  std::atomic<double> now_{0};
  std::thread mapThread_, loopThread_, globalThread_;
};
}  // namespace revisia
