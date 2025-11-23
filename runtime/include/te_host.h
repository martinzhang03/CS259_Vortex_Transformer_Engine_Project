#pragma once

// Copyright © 2019-2025
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <cstdint>
#include <vector>

namespace vortex::te {

enum class Fp8Format : uint8_t {
  E4M3 = 0,
  E5M2 = 1,
};

struct TensorDesc {
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t ld   = 0;
};

struct GemmConfig {
  TensorDesc a;
  TensorDesc b;
  TensorDesc c;
  bool accumulate_in_fp32 = true;
};

struct TileShape {
  uint32_t rows = 16;
  uint32_t cols = 16;
};

struct ScaleConfig {
  Fp8Format format = Fp8Format::E4M3;
  TileShape a_tile{};
  TileShape b_tile{};
  float epsilon = 1e-6f;
};

struct TileGrid {
  uint32_t rows = 0;
  uint32_t cols = 0;
};

struct TileStats {
  float amax = 0.0f;
  float scale = 1.0f;
};

struct GemmStats {
  Fp8Format format = Fp8Format::E4M3;
  TileGrid a_grid{};
  TileGrid b_grid{};
  TileGrid c_grid{};
  std::vector<TileStats> a_tiles;
  std::vector<TileStats> b_tiles;
  std::vector<float> c_amax;
};

uint16_t float_to_fp16(float value);
float fp16_to_float(uint16_t value);

uint8_t float_to_fp8(float value, Fp8Format format);
float fp8_to_float(uint8_t value, Fp8Format format);

void quantize_fp8_matrix(const TensorDesc& desc,
                         const TileShape& tile_shape,
                         const TileGrid& grid,
                         const std::vector<TileStats>& tile_stats,
                         const uint16_t* src,
                         uint8_t* dst,
                         Fp8Format format);

void run_golden_fp16_gemm(const GemmConfig& config,
                          const uint16_t* A,
                          const uint16_t* B,
                          uint16_t* C);

void run_reference_fp8_gemm(const GemmConfig& config,
                            const ScaleConfig& scale_cfg,
                            const uint16_t* A,
                            const uint16_t* B,
                            uint16_t* C,
                            GemmStats* stats_out);

}  // namespace vortex::te

