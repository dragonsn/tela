#pragma once

#include "core/safetensors.h"
#include "h3/engine.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace h3::cli::serve_detail {

inline void write_tail(const std::filesystem::path& path, const h3_outputs& out, const h3_output_spec& spec) {
  constexpr int keep = 2;
  const int c = spec.latent_c, t = spec.latent_t, h = spec.latent_h, w = spec.latent_w;
  if (!spec.family || std::string_view(spec.family) != "h3" || !out.latent ||
      c <= 0 || t <= keep || h <= 0 || w <= 0 || out.latent_floats != std::size_t(c) * t * h * w)
    throw std::runtime_error("handoff: invalid H3 output");
  const std::size_t plane = std::size_t(h) * w;
  std::vector<float> tail(std::size_t(c) * keep * plane);
  for (int i = 0; i < c; ++i) {
    const auto* src = out.latent + ((std::size_t(i) + 1) * t - keep) * plane;
    std::copy_n(src, keep * plane, tail.data() + std::size_t(i) * keep * plane);
  }
  if (!std::ranges::all_of(tail, [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("handoff: non-finite latent");
  const TensorView video{Dtype::f32, {c, keep, h, w}, reinterpret_cast<const std::byte*>(tail.data()),
                         tail.size() * sizeof(float)};
  write_safetensors(path, std::vector<std::pair<std::string, TensorView>>{{"video", video}},
                    std::vector<std::pair<std::string, std::string>>{{"h3_handoff", "keyframe-v1"}});
}

}
