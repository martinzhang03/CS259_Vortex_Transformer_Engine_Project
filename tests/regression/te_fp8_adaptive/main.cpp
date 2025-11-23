#include "common.h"
#include <chrono>
#include <cmath>
#include <iostream>
#include <rvfloats.h>
#include <string.h>
#include <tensor_cfg.h>
#include <unistd.h>
#include <util.h>
#include <vector>
#include <vortex.h>
#include <te_host.h>

#define FLOAT_ULP 6
#define MAX_ERRORS 100

#define RT_CHECK(_expr)                                      \
  do {                                                       \
    int _ret = _expr;                                        \
    if (0 == _ret)                                           \
      break;                                                 \
    printf("Error: '%s' returned %d!\n", #_expr, (int)_ret); \
    cleanup();                                               \
    exit(-1);                                                \
  } while (false)

using namespace vortex;
namespace vt = vortex::tensor;
namespace te = vortex::te;

using cfg = vt::wmma_config_t<NUM_THREADS, vt::ITYPE, vt::OTYPE>;

using itype_t = typename vt::ITYPE::dtype;
using otype_t = typename vt::OTYPE::dtype;

const char *kernel_file = "kernel.vxbin";

uint32_t xm = 128;
uint32_t xn = 128;
uint32_t xk = 128;

vx_device_h device = nullptr;
vx_buffer_h A_buffer = nullptr;
vx_buffer_h B_buffer = nullptr;
vx_buffer_h C_buffer = nullptr;
vx_buffer_h krnl_buffer = nullptr;
vx_buffer_h args_buffer = nullptr;
kernel_arg_t kernel_args = {};

static void show_usage() {
  std::cout << "Vortex TE FP8 Adaptive Test." << std::endl;
  std::cout << "Usage: [-m: m] [-n N] [-k: K] [-h: help]" << std::endl;
}

static void parse_args(int argc, char **argv) {
  int c;
  while ((c = getopt(argc, argv, "m:n:k:h")) != -1) {
    switch (c) {
    case 'm':
      xm = atoi(optarg);
      break;
    case 'n':
      xn = atoi(optarg);
      break;
    case 'k':
      xk = atoi(optarg);
      break;
    case 'h':
      show_usage();
      exit(0);
      break;
    default:
      show_usage();
      exit(-1);
    }
  }
}

void cleanup() {
  if (device) {
    vx_mem_free(A_buffer);
    vx_mem_free(B_buffer);
    vx_mem_free(C_buffer);
    vx_mem_free(krnl_buffer);
    vx_mem_free(args_buffer);
    vx_dev_close(device);
  }
}

int main(int argc, char *argv[]) {
  parse_args(argc, argv);

  std::srand(50);

  // open device connection
  std::cout << "open device connection" << std::endl;
  RT_CHECK(vx_dev_open(&device));

  uint64_t isa_flags;
  RT_CHECK(vx_dev_caps(device, VX_CAPS_ISA_FLAGS, &isa_flags));
  bool has_ext = (isa_flags & VX_ISA_EXT_TCU) != 0;
  if (!has_ext) {
    std::cout << "TCU extension not supported!" << std::endl;
    cleanup();
    return -1;
  }

  uint64_t NT;
  RT_CHECK(vx_dev_caps(device, VX_CAPS_NUM_THREADS, &NT));
  if (NT != NUM_THREADS) {
    std::cout << "Error: device warp size (" << NT << ") must match NUM_THREADS=" << NUM_THREADS << "!" << std::endl;
    return -1;
  }

  uint32_t M = xm;
  uint32_t N = xn;
  uint32_t K = xk;

  if ((M % cfg::tileM) != 0) {
    std::cout << "Error: M must be a multiple of tensor tileM!" << std::endl;
    return -1;
  }

  if ((N % cfg::tileN) != 0) {
    std::cout << "Error: N must be a multiple of tensor tileN!" << std::endl;
    return -1;
  }

  if ((K % cfg::tileK) != 0) {
    std::cout << "Error: K must be a multiple of tensor tileK!" << std::endl;
    return -1;
  }

  size_t sizeA = M * K;
  size_t sizeB = K * N;
  size_t sizeC = M * N;

  std::cout << "input data type: " << vt::ITYPE::name << " (id=" << vt::ITYPE::id << ")" << std::endl;
  std::cout << "output data type: " << vt::OTYPE::name << " (id=" << vt::OTYPE::id << ")" << std::endl;
  std::cout << "WMMA Core Dimension: M=" << cfg::tcM << ", N=" << cfg::tcN << ", K=" << cfg::tcK << std::endl;
  std::cout << "WMMA Tile Dimension: M=" << cfg::tileM << ", N=" << cfg::tileN << ", K=" << cfg::tileK << std::endl;
  std::cout << "matrix A: " << M << "x" << K << std::endl;
  std::cout << "matrix B: " << K << "x" << N << std::endl;
  std::cout << "matrix C: " << M << "x" << N << std::endl;

  // set block size to warp size
  kernel_args.grid_dim[0] = N / cfg::tileN;
  kernel_args.grid_dim[1] = M / cfg::tileM;
  kernel_args.block_dim[0] = NT;
  kernel_args.block_dim[1] = 1;

  kernel_args.M = M;
  kernel_args.N = N;
  kernel_args.K = K;

  // allocate device memory (FP8 buffers since kernel loads FP8 fragments)
  std::cout << "allocate device memory" << std::endl;
  RT_CHECK(vx_mem_alloc(device, sizeA * sizeof(uint8_t), VX_MEM_READ, &A_buffer));
  RT_CHECK(vx_mem_address(A_buffer, &kernel_args.A_addr));
  RT_CHECK(vx_mem_alloc(device, sizeB * sizeof(uint8_t), VX_MEM_READ, &B_buffer));
  RT_CHECK(vx_mem_address(B_buffer, &kernel_args.B_addr));
  RT_CHECK(vx_mem_alloc(device, sizeC * sizeof(float), VX_MEM_WRITE, &C_buffer));
  RT_CHECK(vx_mem_address(C_buffer, &kernel_args.C_addr));

  // generate source data: FP16 for golden, then quantize to FP8 for kernel
  std::vector<uint16_t> h_A_fp16(sizeA);
  std::vector<uint16_t> h_B_fp16(sizeB);
  std::vector<uint8_t> h_A(sizeA);
  std::vector<uint8_t> h_B(sizeB);
  for (uint32_t i = 0; i < sizeA; ++i) {
    float val = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    h_A_fp16[i] = te::float_to_fp16(val);
    h_A[i] = te::float_to_fp8(val, te::Fp8Format::E4M3);
  }
  for (uint32_t i = 0; i < sizeB; ++i) {
    float val = static_cast<float>(rand()) / RAND_MAX * 2.0f - 1.0f;
    h_B_fp16[i] = te::float_to_fp16(val);
    h_B[i] = te::float_to_fp8(val, te::Fp8Format::E4M3);
  }

  // upload matrix A buffer
  std::cout << "upload matrix A buffer" << std::endl;
  RT_CHECK(vx_copy_to_dev(A_buffer, h_A.data(), 0, sizeA * sizeof(uint8_t)));

  // upload matrix B buffer
  std::cout << "upload matrix B buffer" << std::endl;
  RT_CHECK(vx_copy_to_dev(B_buffer, h_B.data(), 0, sizeB * sizeof(uint8_t)));

  // upload program
  std::cout << "upload program" << std::endl;
  RT_CHECK(vx_upload_kernel_file(device, kernel_file, &krnl_buffer));

  // upload kernel argument
  std::cout << "upload kernel argument" << std::endl;
  RT_CHECK(vx_upload_bytes(device, &kernel_args, sizeof(kernel_arg_t), &args_buffer));

  auto time_start = std::chrono::high_resolution_clock::now();

  // start device
  std::cout << "start device" << std::endl;
  RT_CHECK(vx_start(device, krnl_buffer, args_buffer));

  // wait for completion
  std::cout << "wait for completion" << std::endl;
  RT_CHECK(vx_ready_wait(device, VX_MAX_TIMEOUT));

  auto time_end = std::chrono::high_resolution_clock::now();
  double elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(time_end - time_start).count();
  printf("Elapsed time: %lg ms\n", elapsed);

  // download destination buffer
  std::vector<float> h_C(sizeC);
  std::cout << "download destination buffer" << std::endl;
  RT_CHECK(vx_copy_from_dev(h_C.data(), C_buffer, 0, sizeC * sizeof(float)));

  // verify result using TE FP8 reference model
  std::cout << "verify result" << std::endl;
  int errors = 0;
  {
    std::vector<uint16_t> h_ref(sizeC, 0);
    te::GemmConfig gemm_cfg;
    gemm_cfg.a.rows = M;
    gemm_cfg.a.cols = K;
    gemm_cfg.a.ld = K;
    gemm_cfg.b.rows = K;
    gemm_cfg.b.cols = N;
    gemm_cfg.b.ld = N;
    gemm_cfg.c.rows = M;
    gemm_cfg.c.cols = N;
    gemm_cfg.c.ld = N;
    gemm_cfg.accumulate_in_fp32 = true;
    
    te::ScaleConfig scale_cfg;
    scale_cfg.format = te::Fp8Format::E4M3;
    scale_cfg.a_tile.rows = 16;
    scale_cfg.a_tile.cols = 16;
    scale_cfg.b_tile.rows = 16;
    scale_cfg.b_tile.cols = 16;
    
    te::GemmStats stats;
    te::run_reference_fp8_gemm(gemm_cfg, scale_cfg, h_A_fp16.data(), h_B_fp16.data(), h_ref.data(), &stats);

    const float tol = 1.0f; // FP8 has lower precision, and simx doesn't implement per-tile scaling yet
    for (uint32_t i = 0; i < h_ref.size(); ++i) {
      float golden = te::fp16_to_float(h_ref[i]);
      float actual = h_C[i];
      float diff = std::fabs(golden - actual);
      if (diff > tol) {
        if (errors < MAX_ERRORS) {
          printf("*** error[%u]: golden=%f actual=%f diff=%f\n", i, golden, actual, diff);
        }
        ++errors;
      }
    }
  }

  // cleanup
  std::cout << "cleanup" << std::endl;
  cleanup();

  if (errors != 0) {
    std::cout << "Found " << std::dec << errors << " / " << sizeC << " errors!" << std::endl;
    std::cout << "FAILED!" << std::endl;
    return errors;
  }

  std::cout << "PASSED!" << std::endl;

  return 0;
}

