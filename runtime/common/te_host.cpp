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

#include <te_host.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace vortex::te {
namespace detail {

struct Fp32Bits {
  union {
    uint32_t bits;
    float value;
  };
};

struct Fp8Desc {
  int exp_bits;
  int mant_bits;
  int bias;
  int exp_max;
};

const Fp8Desc& fp8_desc(Fp8Format fmt) {
  static const Fp8Desc kE4M3{4, 3, 7, 0xF};
  static const Fp8Desc kE5M2{5, 2, 15, 0x1F};
  switch (fmt) {
  case Fp8Format::E4M3:
    return kE4M3;
  case Fp8Format::E5M2:
    return kE5M2;
  default:
    throw std::invalid_argument("Unsupported FP8 format");
  }
}

float fp16_to_float(uint16_t value) {
  uint32_t sign = (value & 0x8000) << 16;
  uint32_t exp  = (value >> 10) & 0x1f;
  uint32_t mant = value & 0x03ff;

  Fp32Bits out{};
  if (exp == 0) {
    if (mant == 0) {
      out.bits = sign;
      return out.value;
    }
    int32_t exp32 = -14;
    while ((mant & 0x0400) == 0) {
      mant <<= 1;
      --exp32;
    }
    mant &= 0x03ff;
    out.bits = sign | (static_cast<uint32_t>(exp32 + 127) << 23) | (mant << 13);
    return out.value;
  }
  if (exp == 0x1f) {
    out.bits = sign | 0x7f800000 | (mant << 13);
    return out.value;
  }
  int32_t exp32 = static_cast<int32_t>(exp) - 15;
  out.bits = sign | (static_cast<uint32_t>(exp32 + 127) << 23) | (mant << 13);
  return out.value;
}

uint16_t float_to_fp16(float value) {
  Fp32Bits in{};
  in.value = value;

  uint32_t f = in.bits;
  uint32_t sign = (f >> 16) & 0x8000;
  int32_t exponent = static_cast<int32_t>((f >> 23) & 0xff) - 127 + 15;
  uint32_t mantissa = f & 0x007fffff;

  if (exponent <= 0) {
    if (exponent < -10) {
      return sign;
    }
    mantissa |= 0x00800000;
    uint32_t shift = 1 - exponent;
    uint32_t rounding = 1u << (shift + 12);
    uint32_t mant16 = (mantissa + rounding) >> (shift + 13);
    return static_cast<uint16_t>(sign | mant16);
  }

  if (exponent >= 0x1f) {
    if (((f >> 23) & 0xff) == 0xff && mantissa != 0) {
      return static_cast<uint16_t>(sign | 0x7c00 | (mantissa >> 13) | 1);
    }
    return static_cast<uint16_t>(sign | 0x7c00);
  }

  uint32_t rounding = 0x00001000;
  mantissa += rounding;
  if (mantissa & 0x00800000) {
    mantissa = 0;
    ++exponent;
    if (exponent >= 0x1f) {
      return static_cast<uint16_t>(sign | 0x7c00);
    }
  }

  return static_cast<uint16_t>(sign | (exponent << 10) | (mantissa >> 13));
}

uint8_t float_to_fp8(float value, const Fp8Desc& desc) {
  if (std::isnan(value)) {
    return static_cast<uint8_t>((desc.exp_max << desc.mant_bits) | (1u << (desc.mant_bits - 1)));
  }
  if (std::isinf(value)) {
    uint8_t sign = (std::signbit(value) ? 1 : 0) << 7;
    return sign | static_cast<uint8_t>(desc.exp_max << desc.mant_bits);
  }
  if (value == 0.0f) {
    return static_cast<uint8_t>((std::signbit(value) ? 1 : 0) << 7);
  }

  Fp32Bits in{};
  in.value = value;

  uint32_t sign = (in.bits >> 31) & 0x1;
  int32_t  exp  = ((in.bits >> 23) & 0xff) - 127;
  uint32_t mant = in.bits & 0x7fffff;

  int32_t new_exp = exp + desc.bias;
  const int mant_shift = 23 - desc.mant_bits;

  uint8_t result = static_cast<uint8_t>(sign << 7);
  if (new_exp >= desc.exp_max) {
    return result | static_cast<uint8_t>(desc.exp_max << desc.mant_bits);
  }

  if (new_exp <= 0) {
    int32_t shift = 1 - new_exp;
    if (shift > 24) {
      return result;
    }
    uint32_t mantissa = (mant | 0x800000) >> (shift + mant_shift);
    mantissa &= ((1u << desc.mant_bits) - 1u);
    if (mantissa == 0) {
      return result;
    }
    return result | static_cast<uint8_t>(mantissa);
  }

  uint32_t rounded = mant + (1u << (mant_shift - 1));
  uint32_t mantissa = rounded >> mant_shift;
  if (mantissa == (1u << desc.mant_bits)) {
    mantissa = 0;
    ++new_exp;
    if (new_exp >= desc.exp_max) {
      return result | static_cast<uint8_t>(desc.exp_max << desc.mant_bits);
    }
  }

  uint32_t mant_mask = (1u << desc.mant_bits) - 1u;
  return result | static_cast<uint8_t>((new_exp << desc.mant_bits) | (mantissa & mant_mask));
}

float fp8_to_float(uint8_t code, const Fp8Desc& desc) {
  uint32_t sign = (code >> 7) & 0x1;
  uint32_t exp  = (code >> desc.mant_bits) & ((1u << desc.exp_bits) - 1u);
  uint32_t mant = code & ((1u << desc.mant_bits) - 1u);

  if (exp == 0 && mant == 0) {
    return sign ? -0.0f : 0.0f;
  }
  if (exp == desc.exp_max) {
    if (mant == 0) {
      return sign ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    }
    return std::numeric_limits<float>::quiet_NaN();
  }

  float significand = 1.0f;
  int32_t exponent = static_cast<int32_t>(exp) - desc.bias;
  if (exp == 0) {
    significand = static_cast<float>(mant) / static_cast<float>(1u << desc.mant_bits);
    exponent = 1 - desc.bias;
  } else {
    significand += static_cast<float>(mant) / static_cast<float>(1u << desc.mant_bits);
  }

  float value = std::ldexp(significand, exponent);
  return sign ? -value : value;
}

float fp8_max_value(Fp8Format fmt) {
  const auto& desc = fp8_desc(fmt);
  uint8_t max_code = static_cast<uint8_t>(((desc.exp_max - 1) << desc.mant_bits) | ((1u << desc.mant_bits) - 1u));
  return fp8_to_float(max_code, desc);
}

uint32_t ceil_div(uint32_t value, uint32_t step) {
  if (step == 0)
    throw std::invalid_argument("step must be non-zero");
  return (value + step - 1) / step;
}

size_t tile_index(uint32_t row, uint32_t col, uint32_t block_rows, uint32_t block_cols, uint32_t tiles_per_row) {
  return static_cast<size_t>(row / block_rows) * tiles_per_row + (col / block_cols);
}

void validate_config(const GemmConfig& cfg) {
  if (!cfg.a.rows || !cfg.a.cols || !cfg.b.rows || !cfg.b.cols || !cfg.c.rows || !cfg.c.cols) {
    throw std::invalid_argument("Tensor dimensions must be non-zero");
  }
  if (cfg.a.cols != cfg.b.rows) {
    throw std::invalid_argument("GEMM mismatch: A.cols != B.rows");
  }
  if (cfg.a.rows != cfg.c.rows || cfg.b.cols != cfg.c.cols) {
    throw std::invalid_argument("GEMM mismatch: output dimensions do not match");
  }
  if (!cfg.a.ld || !cfg.b.ld || !cfg.c.ld) {
    throw std::invalid_argument("Leading dimensions must be non-zero");
  }
}

void validate_tiles(const GemmConfig& cfg, const ScaleConfig& scale_cfg) {
  if (!scale_cfg.a_tile.rows || !scale_cfg.a_tile.cols || !scale_cfg.b_tile.rows || !scale_cfg.b_tile.cols) {
    throw std::invalid_argument("Tile dimensions must be non-zero");
  }
  if (scale_cfg.a_tile.cols != scale_cfg.b_tile.rows) {
    throw std::invalid_argument("Tile mismatch: A tile cols must equal B tile rows (shared K)");
  }
  if (scale_cfg.a_tile.rows > cfg.a.rows || scale_cfg.a_tile.cols > cfg.a.cols) {
    throw std::invalid_argument("A tile larger than tensor dimensions");
  }
  if (scale_cfg.b_tile.cols > cfg.b.cols) {
    throw std::invalid_argument("B tile columns exceed tensor size");
  }
}

float quantize_and_dequantize(float value, const TileStats& stats, const Fp8Desc& desc) {
  float safe_scale = std::max(stats.scale, std::numeric_limits<float>::min());
  float scaled = value / safe_scale;
  uint8_t fp8 = float_to_fp8(scaled, desc);
  float dequant = fp8_to_float(fp8, desc) * safe_scale;
  return dequant;
}

void compute_tile_stats(const uint16_t* matrix,
                        uint32_t rows,
                        uint32_t cols,
                        uint32_t ld,
                        TileGrid grid,
                        const TileShape& tile,
                        float epsilon,
                        float fp8_max,
                        std::vector<TileStats>* stats_out) {
  stats_out->assign(grid.rows * grid.cols, {});
  for (uint32_t br = 0; br < grid.rows; ++br) {
    uint32_t row_start = br * tile.rows;
    uint32_t row_end = std::min(row_start + tile.rows, rows);
    for (uint32_t bc = 0; bc < grid.cols; ++bc) {
      uint32_t col_start = bc * tile.cols;
      uint32_t col_end = std::min(col_start + tile.cols, cols);

      float amax = 0.0f;
      for (uint32_t r = row_start; r < row_end; ++r) {
        for (uint32_t c = col_start; c < col_end; ++c) {
          float val = fp16_to_float(matrix[r * ld + c]);
          amax = std::max(amax, std::fabs(val));
        }
      }

      auto& stat = stats_out->at(br * grid.cols + bc);
      stat.amax = amax;
      float denom = std::max(fp8_max, std::numeric_limits<float>::min());
      stat.scale = std::max(std::max(amax, epsilon) / denom, std::numeric_limits<float>::min());
    }
  }
}

} // namespace detail

uint16_t float_to_fp16(float value) {
  return detail::float_to_fp16(value);
}

float fp16_to_float(uint16_t value) {
  return detail::fp16_to_float(value);
}

uint8_t float_to_fp8(float value, Fp8Format format) {
  return detail::float_to_fp8(value, detail::fp8_desc(format));
}

float fp8_to_float(uint8_t value, Fp8Format format) {
  return detail::fp8_to_float(value, detail::fp8_desc(format));
}

void quantize_fp8_matrix(const TensorDesc& desc,
                         const TileShape& tile_shape,
                         const TileGrid& grid,
                         const std::vector<TileStats>& tile_stats,
                         const uint16_t* src,
                         uint8_t* dst,
                         Fp8Format format) {
  if (nullptr == src || nullptr == dst) {
    throw std::invalid_argument("quantize_fp8_matrix: null buffer");
  }
  if (grid.rows == 0 || grid.cols == 0) {
    throw std::invalid_argument("quantize_fp8_matrix: invalid tile grid");
  }
  if (tile_shape.rows == 0 || tile_shape.cols == 0) {
    throw std::invalid_argument("quantize_fp8_matrix: invalid tile shape");
  }
  if (tile_stats.size() != static_cast<size_t>(grid.rows * grid.cols)) {
    throw std::invalid_argument("quantize_fp8_matrix: tile stats size mismatch");
  }

  const auto& desc_info = detail::fp8_desc(format);

  for (uint32_t row = 0; row < desc.rows; ++row) {
    for (uint32_t col = 0; col < desc.cols; ++col) {
      uint32_t tile_row = row / tile_shape.rows;
      uint32_t tile_col = col / tile_shape.cols;
      tile_row = std::min(tile_row, grid.rows - 1);
      tile_col = std::min(tile_col, grid.cols - 1);
      size_t tile_index = tile_row * grid.cols + tile_col;
      const auto& stats = tile_stats.at(tile_index);
      float safe_scale = std::max(stats.scale, std::numeric_limits<float>::min());
      float value = fp16_to_float(src[row * desc.ld + col]);
      float scaled = value / safe_scale;
      uint8_t code = detail::float_to_fp8(scaled, desc_info);
      dst[row * desc.ld + col] = code;
    }
  }
}

void run_golden_fp16_gemm(const GemmConfig& config,
                          const uint16_t* A,
                          const uint16_t* B,
                          uint16_t* C) {
  detail::validate_config(config);
  uint32_t M = config.a.rows;
  uint32_t N = config.b.cols;
  uint32_t K = config.a.cols;

  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float acc = config.accumulate_in_fp32 ? 0.0f : fp16_to_float(C[m * config.c.ld + n]);
      for (uint32_t k = 0; k < K; ++k) {
        float a_val = fp16_to_float(A[m * config.a.ld + k]);
        float b_val = fp16_to_float(B[k * config.b.ld + n]);
        acc += a_val * b_val;
      }
      C[m * config.c.ld + n] = float_to_fp16(acc);
    }
  }
}

void run_reference_fp8_gemm(const GemmConfig& config,
                            const ScaleConfig& scale_cfg,
                            const uint16_t* A,
                            const uint16_t* B,
                            uint16_t* C,
                            GemmStats* stats_out) {
  detail::validate_config(config);
  detail::validate_tiles(config, scale_cfg);

  const auto& desc = detail::fp8_desc(scale_cfg.format);
  float fp8_max = detail::fp8_max_value(scale_cfg.format);

  TileGrid a_grid{detail::ceil_div(config.a.rows, scale_cfg.a_tile.rows),
                  detail::ceil_div(config.a.cols, scale_cfg.a_tile.cols)};
  TileGrid b_grid{detail::ceil_div(config.b.rows, scale_cfg.b_tile.rows),
                  detail::ceil_div(config.b.cols, scale_cfg.b_tile.cols)};
  TileGrid c_grid{detail::ceil_div(config.c.rows, scale_cfg.a_tile.rows),
                  detail::ceil_div(config.c.cols, scale_cfg.b_tile.cols)};

  std::vector<TileStats> a_tiles;
  std::vector<TileStats> b_tiles;
  std::vector<float> c_amax(c_grid.rows * c_grid.cols, 0.0f);

  detail::compute_tile_stats(A, config.a.rows, config.a.cols, config.a.ld, a_grid, scale_cfg.a_tile,
                             scale_cfg.epsilon, fp8_max, &a_tiles);
  detail::compute_tile_stats(B, config.b.rows, config.b.cols, config.b.ld, b_grid, scale_cfg.b_tile,
                             scale_cfg.epsilon, fp8_max, &b_tiles);

  uint32_t M = config.a.rows;
  uint32_t N = config.b.cols;
  uint32_t K = config.a.cols;

  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float acc = config.accumulate_in_fp32 ? 0.0f : fp16_to_float(C[m * config.c.ld + n]);
      for (uint32_t k = 0; k < K; ++k) {
        size_t a_idx = detail::tile_index(m, k, scale_cfg.a_tile.rows, scale_cfg.a_tile.cols, a_grid.cols);
        size_t b_idx = detail::tile_index(k, n, scale_cfg.b_tile.rows, scale_cfg.b_tile.cols, b_grid.cols);

        float a_val = fp16_to_float(A[m * config.a.ld + k]);
        float b_val = fp16_to_float(B[k * config.b.ld + n]);

        a_val = detail::quantize_and_dequantize(a_val, a_tiles[a_idx], desc);
        b_val = detail::quantize_and_dequantize(b_val, b_tiles[b_idx], desc);
        acc += a_val * b_val;
      }

      C[m * config.c.ld + n] = float_to_fp16(acc);
      size_t c_idx = detail::tile_index(m, n, scale_cfg.a_tile.rows, scale_cfg.b_tile.cols, c_grid.cols);
      c_amax[c_idx] = std::max(c_amax[c_idx], std::fabs(acc));
    }
  }

  if (stats_out) {
    stats_out->format = scale_cfg.format;
    stats_out->a_grid = a_grid;
    stats_out->b_grid = b_grid;
    stats_out->c_grid = c_grid;
    stats_out->a_tiles = std::move(a_tiles);
    stats_out->b_tiles = std::move(b_tiles);
    stats_out->c_amax = std::move(c_amax);
  }
}

} // namespace vortex::te

