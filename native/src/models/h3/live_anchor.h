#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <utility>

namespace h3::live_anchor {

constexpr int channels = 24, history = 7;
using Reference = std::array<std::pair<float, float>, channels>;

inline Reference measure(std::span<const float> video, int t) {
  if (t <= history || video.empty() || video.size() % (channels * t))
    throw std::runtime_error("invalid anchor geometry");
  const auto plane = video.size() / (channels * t);
  const auto n = (t - history) * plane;
  Reference result;
  for (int c = 0; c < channels; ++c) {
    double sum = 0, squares = 0;
    for (float x : video.subspan((c * t + history) * plane, n)) {
      sum += x;
      squares += double(x) * x;
    }
    const auto mean = float(sum / n);
    const auto sd = float(std::sqrt(std::max(0., squares - sum * sum / n) / (n - 1)));
    if (!std::isfinite(mean) || !std::isfinite(sd))
      throw std::runtime_error("non-finite anchor statistics");
    result[c] = {mean, sd};
  }
  return result;
}

inline void apply(std::span<float> video, int t, const Reference& ref, float strength) {
  if (!(strength >= 0 && strength <= 1)) throw std::runtime_error("invalid anchor strength");
  const auto current = measure(video, t);
  const auto plane = video.size() / (channels * t);
  for (int c = 0; c < channels; ++c) {
    const auto [mu, sd] = current[c];
    const auto [target, spread] = ref[c];
    if (!std::isfinite(target) || !std::isfinite(spread) || spread < 0)
      throw std::runtime_error("invalid anchor reference");
    const float gain = std::clamp(spread / std::max(sd, 1e-5f), .82f, 1.15f);
    for (int k = history; k < t; ++k) {
      const float weight = strength * std::min(1.f, (1 + k - history) / 10.f);
      for (float& x : video.subspan((c * t + k) * plane, plane))
        x += weight * ((x - mu) * gain + target - x);
    }
  }
}

}  // namespace h3::live_anchor
