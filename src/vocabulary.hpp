// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <map>
#include <string>
#include <unordered_map>

#include "common.hpp"
namespace revisia {
using BowVector = std::map<int, float>;                   // word -> weight, L1-normalised
using FeatureVector = std::map<int, std::vector<int>>;    // tree node -> feature indices

// Tree of binary words with tf-idf weights, after the bag-of-words method the papers use
// (Galvez-Lopez and Tardos 2012). Trained here from our own images; no third-party file.
class Vocabulary {
 public:
  void train(const std::vector<std::vector<Desc>>& images, int k, int depth, unsigned seed = 1);
  bool save(const std::string& path) const;
  bool load(const std::string& path);
  void transform(const std::vector<Desc>& d, BowVector& bow, FeatureVector& fv) const;
  static double score(const BowVector& a, const BowVector& b);  // 0..1
  int words() const { return words_; }
  bool empty() const { return nodes_.empty(); }

 private:
  struct Node {
    Desc d{};
    int first = -1, count = 0, word = -1;
    float idf = 0;
  };
  static constexpr int kGroupLevel = 2;  // [A] match only inside a node at level 2
  int descend(const Desc& d, int& group) const;
  std::vector<Node> nodes_;
  int words_ = 0;
};
}  // namespace revisia
