// sherpa-ncnn/csrc/test-argmax.cc
//
// Copyright (c) 2026 tyui99

#include <cstdint>
#include <vector>

#include "sherpa-ncnn/csrc/math.h"

int main() {
  // Cover partial blocks, each possible maximum and ties across blocks.
  for (int32_t size = 1; size <= 65; ++size) {
    std::vector<float> logits(size, -2.f);
    if (sherpa_ncnn::ArgMax(logits.data(), size) != 0) {
      return 1;
    }
    for (int32_t i = 0; i < size; ++i) {
      for (int32_t j = i; j < size; ++j) {
        logits[i] = -1.f;
        logits[j] = -1.f;
        if (sherpa_ncnn::ArgMax(logits.data(), size) != i) {
          return 1;
        }
        // A later peak can beat the first logit but lose to the best so far.
        logits[i] = 0.f;
        if (sherpa_ncnn::ArgMax(logits.data(), size) != i) {
          return 1;
        }
        logits[j] = 1.f;
        if (sherpa_ncnn::ArgMax(logits.data(), size) != j) {
          return 1;
        }
        logits[i] = -2.f;
        logits[j] = -2.f;
      }
    }
  }
  return 0;
}
