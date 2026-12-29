// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#include "vocabulary.hpp"

#include <fstream>
#include <numeric>
#include <random>
#include <set>
namespace revisia {
namespace {
// k-means on bits: the centre is the per-bit majority.
std::vector<std::vector<int>> cluster(const std::vector<Desc>& all, const std::vector<int>& ids, int k,
                                      std::mt19937& rng, std::vector<Desc>& centers) {
  centers.clear();
  std::vector<int> best(ids.size(), 256);
  centers.push_back(all[ids[rng() % ids.size()]]);
  while (int(centers.size()) < k) {  // k-means++ seeding
    double sum = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
      best[i] = std::min(best[i], hamming(all[ids[i]], centers.back()));
      sum += double(best[i]) * best[i];
    }
    if (sum <= 0) break;
    double r = std::uniform_real_distribution<double>(0, sum)(rng);
    size_t i = 0;
    for (; i + 1 < ids.size(); ++i)
      if ((r -= double(best[i]) * best[i]) <= 0) break;
    centers.push_back(all[ids[i]]);
  }
  std::vector<int> label(ids.size(), -1);
  for (int it = 0; it < 12; ++it) {
    bool changed = false;
    std::vector<std::array<int, 256>> bits(centers.size());
    for (auto& b : bits) b.fill(0);
    std::vector<int> n(centers.size(), 0);
    for (size_t i = 0; i < ids.size(); ++i) {
      int b = 0, bd = 999;
      for (size_t c = 0; c < centers.size(); ++c) {
        const int d = hamming(all[ids[i]], centers[c]);
        if (d < bd) bd = d, b = int(c);
      }
      changed |= label[i] != b;
      label[i] = b;
      ++n[b];
      for (int j = 0; j < 256; ++j) bits[b][j] += int(all[ids[i]][j / 64] >> (j % 64) & 1);
    }
    if (!changed) break;
    for (size_t c = 0; c < centers.size(); ++c) {
      if (!n[c]) continue;
      Desc d{};
      for (int j = 0; j < 256; ++j)
        if (2 * bits[c][j] > n[c]) d[j / 64] |= uint64_t(1) << (j % 64);
      centers[c] = d;
    }
  }
  std::vector<std::vector<int>> out(centers.size());
  for (size_t i = 0; i < ids.size(); ++i) out[label[i]].push_back(ids[i]);
  std::vector<std::vector<int>> kept;
  std::vector<Desc> keptC;
  for (size_t c = 0; c < out.size(); ++c)
    if (!out[c].empty()) kept.push_back(std::move(out[c])), keptC.push_back(centers[c]);
  centers = keptC;
  return kept;
}
}  // namespace

void Vocabulary::train(const std::vector<std::vector<Desc>>& images, int k, int depth, unsigned seed) {
  std::vector<Desc> all;
  for (auto& im : images) all.insert(all.end(), im.begin(), im.end());
  nodes_.assign(1, Node());
  words_ = 0;
  std::mt19937 rng(seed);
  struct Job { int node, level; std::vector<int> ids; };
  std::vector<Job> jobs(1);
  jobs[0] = {0, 0, std::vector<int>(all.size())};
  std::iota(jobs[0].ids.begin(), jobs[0].ids.end(), 0);
  for (size_t j = 0; j < jobs.size(); ++j) {
    Job job = std::move(jobs[j]);
    if (job.level == depth || job.ids.size() <= 1) { nodes_[job.node].word = words_++; continue; }
    std::vector<Desc> centers;
    auto parts = cluster(all, job.ids, k, rng, centers);
    if (parts.size() < 2) { nodes_[job.node].word = words_++; continue; }
    nodes_[job.node].first = int(nodes_.size());
    nodes_[job.node].count = int(parts.size());
    for (size_t c = 0; c < parts.size(); ++c) {
      jobs.push_back({int(nodes_.size()), job.level + 1, std::move(parts[c])});
      nodes_.push_back(Node());
      nodes_.back().d = centers[c];
    }
  }
  std::vector<int> seen(words_, 0);
  for (auto& im : images) {
    std::set<int> w;
    int g;
    for (auto& d : im) w.insert(nodes_[descend(d, g)].word);
    for (int x : w) ++seen[x];
  }
  for (auto& n : nodes_)
    if (n.word >= 0) n.idf = float(std::log(double(images.size()) / std::max(1, seen[n.word])));
}

int Vocabulary::descend(const Desc& d, int& group) const {
  int n = 0, level = 0;
  group = 0;
  while (nodes_[n].count) {
    int b = -1, bd = 999;
    for (int c = nodes_[n].first; c < nodes_[n].first + nodes_[n].count; ++c) {
      const int h = hamming(d, nodes_[c].d);
      if (h < bd) bd = h, b = c;
    }
    n = b;
    if (++level <= kGroupLevel) group = n;
  }
  return n;
}

void Vocabulary::transform(const std::vector<Desc>& d, BowVector& bow, FeatureVector& fv) const {
  bow.clear();
  fv.clear();
  double sum = 0;
  for (size_t i = 0; i < d.size(); ++i) {
    int g;
    const Node& n = nodes_[descend(d[i], g)];
    fv[g].push_back(int(i));
    if (n.idf > 0) bow[n.word] += n.idf, sum += n.idf;
  }
  if (sum > 0)
    for (auto& [w, v] : bow) v = float(v / sum);
}

double Vocabulary::score(const BowVector& a, const BowVector& b) {
  double s = 0;
  auto i = a.begin();
  auto j = b.begin();
  while (i != a.end() && j != b.end()) {
    if (i->first == j->first) s += std::min(i->second, j->second), ++i, ++j;
    else if (i->first < j->first) ++i;
    else ++j;
  }
  return s;  // equals 1 - |a - b|_1 / 2 for L1-normalised vectors
}

bool Vocabulary::save(const std::string& p) const {
  std::ofstream f(p, std::ios::binary);
  const int n = int(nodes_.size());
  f.write("REVIVOC1", 8).write(reinterpret_cast<const char*>(&n), 4).write(reinterpret_cast<const char*>(&words_), 4);
  f.write(reinterpret_cast<const char*>(nodes_.data()), std::streamsize(sizeof(Node)) * n);
  return bool(f);
}
bool Vocabulary::load(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  char m[8];
  int n = 0;
  if (!f.read(m, 8) || std::string(m, 8) != "REVIVOC1") return false;
  f.read(reinterpret_cast<char*>(&n), 4).read(reinterpret_cast<char*>(&words_), 4);
  if (!f || n <= 0) return false;
  nodes_.resize(size_t(n));
  return bool(f.read(reinterpret_cast<char*>(nodes_.data()), std::streamsize(sizeof(Node)) * n));
}
}  // namespace revisia
