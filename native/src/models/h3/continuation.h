#pragma once

#include "models/h3/dit.h"
#include "models/h3/stages.h"

namespace h3::continuation {

void save(const std::filesystem::path& path, const model::Request& request, const model::Result& result,
          std::uint64_t seed);
void load(const std::filesystem::path& path, model::Request& request);
void trim(engine::Decoded& decoded);

}
