// Copyright 2026 Revisia contributors. SPDX-License-Identifier: Apache-2.0
// revisia_vocab OUT STEP FOLDER... : train the vocabulary from every STEP-th image of TUM-format folders.
#include <cstdio>

#include "dataset.hpp"
#include "orb.hpp"
#include "vocabulary.hpp"
int main(int argc, char** argv) {
  if (argc < 4) return std::fprintf(stderr, "usage: revisia_vocab OUT STEP FOLDER...\n"), 2;
  std::vector<std::string> files;
  for (int a = 3; a < argc; ++a) {
    const auto v = readList(std::string(argv[a]) + "/rgb.txt");
    for (size_t i = 0; i < v.size(); i += size_t(std::stoi(argv[2]))) files.push_back(std::string(argv[a]) + "/" + v[i].second);
  }
  std::vector<std::vector<revisia::Desc>> images(files.size());
  cv::parallel_for_(cv::Range(0, int(files.size())), [&](const cv::Range& r) {
    revisia::OrbExtractor orb{revisia::Config()};
    std::vector<cv::KeyPoint> k;
    for (int i = r.start; i < r.end; ++i) {
      const cv::Mat g = cv::imread(files[size_t(i)], cv::IMREAD_GRAYSCALE);
      if (!g.empty()) orb.extract(g, k, images[size_t(i)]);
    }
  });
  size_t n = 0;
  for (auto& i : images) n += i.size();
  revisia::Vocabulary voc;
  voc.train(images, 10, 5);
  std::printf("%zu images, %zu descriptors, %d words\n", images.size(), n, voc.words());
  return voc.save(argv[1]) ? 0 : 1;
}
