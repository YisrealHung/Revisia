// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// Frames, keyframes, map points, maps and the Atlas ([A] Sec. III, [C] Sec. III).
// Everything reachable from Atlas is guarded by Atlas::mutex.
#pragma once
#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "imu.hpp"
#include "vocabulary.hpp"
namespace revisia {
struct KeyFrame;
struct Map;

struct MapPoint {
  long id = 0;
  Vec3 pos{0, 0, 0};
  Vec3 normal{0, 0, 1};               // mean viewing direction
  Desc desc{};                        // observed descriptor closest to all others
  double dMin = 0, dMax = 0;          // distances where the ORB scale levels of the first camera can see it
  std::map<KeyFrame*, int, bool (*)(KeyFrame*, KeyFrame*)> obs;
  KeyFrame* ref = nullptr;
  Map* map = nullptr;
  int visible = 1, found = 1;
  long firstKf = 0, lastSeenKf = 0;  // newest keyframe id when created / when last tracked
  bool bad = false;
  long mark = 0;       // scratch for BAProblem::build, valid under the lock
  long taken = 0;      // the same for System::trackLocalMap
  MapPoint* replaced = nullptr;
  MapPoint();
};

// What a frame and a keyframe have in common.
struct FrameData {
  double ts = 0;
  std::vector<cv::KeyPoint> kps;  // undistorted positions, camera after camera
  std::vector<uint8_t> cam;       // which camera saw each
  std::vector<float> uR, depth;   // < 0 without depth
  std::vector<Desc> desc;
  std::vector<MapPoint*> mps;
  SE3 Tcw;
  BowVector bow;
  FeatureVector fv;
  static constexpr int kCell = 16;
  struct Grid { int w = 0, h = 0; std::vector<std::vector<int>> cells; };
  std::vector<Grid> grids;  // per camera
  void buildGrid(const Cameras& cams);
  template <class F>
  void forArea(size_t c, double u, double v, double r, int lo, int hi, F&& f) const {
    const Grid& g = grids[c];
    const int x0 = std::max(0, int((u - r) / kCell)), x1 = std::min(g.w - 1, int((u + r) / kCell));
    const int y0 = std::max(0, int((v - r) / kCell)), y1 = std::min(g.h - 1, int((v + r) / kCell));
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x)
        for (int i : g.cells[size_t(y) * g.w + x]) {
          const auto& k = kps[i];
          if (k.octave < lo || k.octave > hi) continue;
          if (std::abs(k.pt.x - u) < r && std::abs(k.pt.y - v) < r) f(i);
        }
  }
  Vec3 unproject(const Cameras& cams, int i) const {  // rig coordinates, needs depth
    const Camera& c = cams[cam[i]];
    return c.toRig(c.ray(kps[i].pt.x, kps[i].pt.y) * double(depth[i]));
  }
  Vec3 center(const Cameras& cams, int i) const { return cams[cam[i]].center(Tcw); }  // of the camera that saw i
};

struct Frame : FrameData {
  std::vector<char> outlier;
  BodyState body;
  bool hasBody = false;
  KeyFrame* ref = nullptr;
  SE3 Tcr;  // pose relative to ref, so that map corrections carry over
};

struct KeyFrame : FrameData {
  long id = 0, frameId = 0;
  Map* map = nullptr;
  std::unordered_map<KeyFrame*, int> covis;
  KeyFrame* parent = nullptr;
  std::set<KeyFrame*> children, loopEdges;
  bool bad = false, processed = false;
  // Way and turning since tracking began, in metres and degrees. Comparable only between keyframes with the
  // same `odometry`: each start and each relocalisation begins a new one.
  double travelled = 0, turned = 0;
  int odometry = -1;
  int hold = 0;    // > 0 while another thread needs it
  long mark = 0;   // scratch for BAProblem::build, valid under the lock
  int index = 0;
  SE3 Tcp;         // relative to the parent, kept when culled
  // Inertial chain: pre spans prevKf -> this.
  KeyFrame *prevKf = nullptr, *nextKf = nullptr;
  std::unique_ptr<Preintegrated> pre;
  BodyState body;
  bool hasBody = false;
  void setPose(const SE3& T) {  // the velocity turns with the pose
    body.v = (T.q.conjugate() * Tcw.q) * body.v;
    Tcw = T;
  }
  std::vector<KeyFrame*> bestCovis(size_t n = SIZE_MAX, int minWeight = 0) const;
  int trackedPoints(int minObs) const;
};
inline bool kfLess(KeyFrame* a, KeyFrame* b) { return a->id < b->id; }

struct Map {
  int id = 0;
  std::set<KeyFrame*, bool (*)(KeyFrame*, KeyFrame*)> kfs{kfLess};
  std::unordered_set<MapPoint*> mps;
  KeyFrame* root = nullptr;
  bool saved = false;     // came from a file: never dropped, and its coordinates are kept when merging
  // Inertial state of the map ([C] Sec. V-B). Gravity is kept as a vector instead of turning the map.
  Vec3 gravity{0, 0, -kGravity};
  int imuStage = 0;       // 0 none, 1 initialised, 2 after the BA at 5 s, 3 mature (after 15 s)
  double imuTime = 0, imuRefined = 0;
};

// Inverted index over the keyframes of all maps.
class KeyFrameDatabase {
 public:
  void add(KeyFrame* k);
  void erase(KeyFrame* k);
  std::vector<std::pair<double, KeyFrame*>> query(const BowVector& b) const;  // best first

 private:
  struct Entry { KeyFrame* k; float weight; };
  std::unordered_map<int, std::vector<Entry>> index_;
  std::unordered_set<KeyFrame*> in_;
  long last_ = -1;  // highest id
};

class Atlas {
 public:
  std::mutex mutex;         // all map data
  std::mutex mappingMutex;  // held while map structure must not change; take before mutex
  // Locks the map and records how long each place holds it: tracking waits for that long.
  class Lock {
   public:
    Lock(Atlas& a, const char* where, int line) : a_(a), key_(where, line), l_(a.mutex, std::defer_lock) { lock(); }
    ~Lock() { if (l_.owns_lock()) unlock(); }
    void lock() {
      while (a_.trackingWaits > 0) std::this_thread::sleep_for(std::chrono::microseconds(20));  // tracking goes first
      l_.lock();
      t_ = Clock::now();
    }
    void give(int line) {  // in the middle of long work: let tracking in if it waits
      if (a_.trackingWaits > 0) unlock(), lock();
      key_.second = line;
    }
    void unlock() {
      const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t_).count();
      auto& h = a_.holds[key_];
      ++h.n, h.sum += ms, h.max = std::max(h.max, ms);
      l_.unlock();
    }

   private:
    using Clock = std::chrono::steady_clock;
    Atlas& a_;
    std::pair<std::string, int> key_;
    std::unique_lock<std::mutex> l_;
    Clock::time_point t_;
  };
  std::atomic<int> trackingWaits{0};
  struct Hold { long n = 0; double sum = 0, max = 0; };
  std::map<std::pair<std::string, int>, Hold> holds;
  Map* active = nullptr;
  KeyFrameDatabase db;
  Config cfg;
  Cameras cams;

  Map* newMap();
  void dropMap(Map* m);
  const std::vector<std::unique_ptr<Map>>& maps() const { return maps_; }

  KeyFrame* createKeyFrame(const FrameData& f, long frameId);
  MapPoint* createPoint(const Vec3& X, KeyFrame* ref, int kp);
  void observe(MapPoint* p, KeyFrame* k, int kp);
  void unobserve(MapPoint* p, KeyFrame* k);
  void erasePoint(MapPoint* p);
  void replacePoint(MapPoint* from, MapPoint* to);
  void refreshPoint(MapPoint* p);          // descriptor, normal and distances
  void refreshNormal(MapPoint* p);
  void updateConnections(KeyFrame* k);
  bool cullKeyFrame(KeyFrame* k);
  void setParent(KeyFrame* k, KeyFrame* p);
  // New poses for some keyframes. Others follow their parent in the spanning tree; points not
  // listed follow their reference keyframe ([B] Sec. III-D).
  void applyCorrection(Map* m, const std::unordered_map<KeyFrame*, SE3>& poses,
                       const std::unordered_map<MapPoint*, Vec3>& points);
  static void resolveRef(KeyFrame*& ref, SE3& Tcr);  // walk up if the reference was culled

 private:
  std::vector<std::unique_ptr<Map>> maps_;
  std::deque<std::unique_ptr<KeyFrame>> kfStore_;  // never freed: other threads hold pointers
  std::deque<std::unique_ptr<MapPoint>> mpStore_;
  long nextKf_ = 0, nextMp_ = 0;
  int nextMap_ = 0;
};
}  // namespace revisia
