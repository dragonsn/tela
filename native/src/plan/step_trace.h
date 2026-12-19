#pragma once
#include <vector>

namespace h3::step_trace {
struct Sample {
  int step, steps, rows, min_rows;
  float topk, warmup;
  bool sparse;
};
// Only the synchronous serve video worker enables collection, scoped to one job.
inline thread_local std::vector<Sample>* sink = nullptr;
struct Capture {
  std::vector<Sample> samples;
  Capture() { sink = &samples; }
  ~Capture() { sink = nullptr; }
};
}
