#pragma once

#include "models/h3/dit.h"
#include "models/h3/stages.h"

namespace h3::continuation {

void save(const std::filesystem::path& path, const model::Request& request, const model::Result& result,
          std::uint64_t seed);
void load(const std::filesystem::path& path, model::Request& request);
void trim(engine::Decoded& decoded);
void append_live(engine::Decoded& out, const engine::Decoded& clip, int frames);
void trim_live_latent(std::vector<float>& video, int& t, int frames);

}
