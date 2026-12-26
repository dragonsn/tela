#include "models/h3/continuation.h"

#include "core/safetensors.h"
#include "models/h3/pack.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>

namespace h3::continuation {
namespace {

constexpr int k_history = 7;
constexpr auto k_format = "tela.h3.av.v1";

void validate(int t, int audio_t) {
  if (t < k_history || t > 1000000 || (t - 2) % 5 || audio_t != engine::window_audio_ticks(t))
    throw std::runtime_error("latent context requires 17j+5 video frames (at least 22) and matching generated audio");
}

void pin(std::span<const float> src, std::size_t extent, std::vector<float>& clean, std::vector<float>& mask,
         std::size_t target, std::size_t count, float scale) {
  if (!target || !extent || count >= target || clean.empty() || clean.size() % target || clean.size() / target != src.size() / extent)
    throw std::runtime_error("latent context target must contain new frames and match the source geometry");
  mask.assign(clean.size(), 1.f);
  for (std::size_t lane = 0; lane < clean.size() / target; ++lane) {
    const auto tail = src.subspan((lane + 1) * extent - count, count);
    for (std::size_t i = 0; i < count; ++i) {
      const float value = tail[i] * scale;
      if (!std::isfinite(value)) throw std::runtime_error("nonfinite context latent");
      clean[lane * target + i] = value;
      mask[lane * target + i] = 0.f;
    }
  }
}

}

void save(const std::filesystem::path& path, const model::Request& r, const model::Result& result,
          std::uint64_t seed) {
  validate(r.video_t, r.audio_t);
  if (result.video.size() != std::size_t(model::latent_channels) * r.video_t * r.video_h * r.video_w ||
      result.audio.size() != std::size_t(model::audio_in) * model::audio_streams * r.audio_t)
    throw std::runtime_error("incomplete video or audio latent");
  const auto vb = result.video.size() * sizeof(float), ab = result.audio.size() * sizeof(float);
  const TensorSpec specs[] = {
      {"video", "F32", {1, model::latent_channels, r.video_t, r.video_h, r.video_w}, vb},
      {"audio", "F32", {1, model::audio_in, model::audio_streams, r.audio_t}, ab}};
  const nlohmann::json meta = {{"format", k_format}, {"frames", engine::window_pixel_frames(r.video_t)},
      {"T", r.video_t}, {"fps", 24}, {"audio_hz", 40}, {"cadence", "17:5"}, {"seed", seed},
      {"audio_scale", r.audio_scale}};
  const std::pair<std::string, std::string> header[] = {{"tela", meta.dump()}};
  SafetensorsStreamWriter writer(path, specs, header);
  writer.write_host(result.video.data(), vb);
  writer.write_host(result.audio.data(), ab);
  writer.finish();
}

void load(const std::filesystem::path& path, model::Request& r) {
  validate(r.video_t, r.audio_t);
  if (!r.mask_video.empty() || !r.mask_audio.empty() || r.sigmas.empty() || r.sigmas.front() != 1.f)
    throw std::runtime_error("--context-latent requires full denoise, generated audio and no other masks");
  const Safetensors file(path);
  if (!file.metadata().contains("tela")) throw std::runtime_error("missing Tela latent metadata");
  const auto meta = nlohmann::json::parse(file.metadata().at("tela"));
  const int t = meta.at("T").get<int>();
  if (t < k_history || t > 1000000 || meta.at("format") != k_format || meta.at("cadence") != "17:5" ||
      meta.at("fps") != 24 || meta.at("audio_hz") != 40 || meta.at("frames") != engine::window_pixel_frames(t))
    throw std::runtime_error("incompatible H3 latent metadata");
  const int a = engine::window_audio_ticks(t);
  validate(t, a);
  const float scale = meta.at("audio_scale").get<float>();
  if (!(scale > 0 && std::isfinite(scale))) throw std::runtime_error("invalid latent audio scale");
  expect_tensor(file, "video", Dtype::f32, {1, model::latent_channels, t, r.video_h, r.video_w});
  expect_tensor(file, "audio", Dtype::f32, {1, model::audio_in, model::audio_streams, a});
  const auto hw = std::size_t(r.video_h) * r.video_w;
  pin(read_as<float>(file, "video"), t * hw, r.clean_video, r.mask_video, r.video_t * hw, k_history * hw, 1.f);
  pin(read_as<float>(file, "audio"), a, r.clean_audio, r.mask_audio, r.audio_t,
      engine::window_audio_ticks(k_history), r.audio_scale / scale);
}

void trim(engine::Decoded& d) {
  const int frames = engine::window_pixel_frames(k_history);
  const auto bytes = std::size_t(frames) * d.width * d.height * 3;
  const auto samples = std::size_t(frames) * d.audio_rate / 24 * 2;
  if (d.frame_count <= frames || d.frames.size() <= bytes || d.audio.size() <= samples)
    throw std::runtime_error("latent continuation requires decoded video and audio beyond history");
  d.frames.erase(d.frames.begin(), d.frames.begin() + bytes);
  d.audio.erase(d.audio.begin(), d.audio.begin() + samples);
  d.frame_count -= frames;
}

}
