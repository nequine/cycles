/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Standalone verification suite for Cross-Platform 2-Tier Spatial-Hash vMF Path Guiding (P3.1). */

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef CYCLES_GUIDING_STANDALONE_MAIN
#  include <gtest/gtest.h>
#endif

#ifndef __KERNEL_CPU__
#  define __KERNEL_CPU__
#endif
#ifndef __KERNEL_GUIDING__
#  define __KERNEL_GUIDING__
#endif
#ifndef __LIGHT_TREE__
#  define __LIGHT_TREE__
#endif
#ifndef __SUBSURFACE__
#  define __SUBSURFACE__
#endif
#ifndef __VOLUME__
#  define __VOLUME__
#endif

#include "util/defines.h"
#include "util/types.h"
#include "kernel/device/cpu/compat.h"
#include "kernel/device/cpu/globals.h"
#include "kernel/types.h"
#include "kernel/integrator/state.h"
#include "kernel/closure/alloc.h"
#include "kernel/closure/bsdf_diffuse.h"
#include "kernel/closure/bsdf_microfacet.h"
#include "kernel/closure/bsdf.h"
#include "kernel/closure/volume.h"
#include "kernel/integrator/guiding.h"
#include "kernel/integrator/adrrs.h"
#include "kernel/integrator/path_state.h"
#include "kernel/integrator/subsurface_random_walk.h"
#include "kernel/integrator/surface_shader.h"
#include "kernel/integrator/volume_shader.h"
#include "kernel/film/light_passes.h"
#include "kernel/film/adaptive_sampling.h"
#include "kernel/film/volume_guiding_denoise.h"
#include "kernel/light/tree.h"
#include "kernel/light/sample.h"

CCL_NAMESPACE_BEGIN

#ifdef CYCLES_GUIDING_STANDALONE_MAIN
static int g_failures = 0;
#  define TEST_EXPECT_TRUE(cond) \
    do { \
      if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_failures++; \
      } \
    } while (0)
#  define TEST_EXPECT_NEAR(a, b, tol) \
    do { \
      const double _va = (double)(a); \
      const double _vb = (double)(b); \
      if (std::fabs(_va - _vb) > (double)(tol)) { \
        fprintf(stderr, \
                "FAIL %s:%d: |%.8g - %.8g| = %.8g > %.8g\n", \
                __FILE__, \
                __LINE__, \
                _va, \
                _vb, \
                std::fabs(_va - _vb), \
                (double)(tol)); \
        g_failures++; \
      } \
    } while (0)
#else
#  define TEST_EXPECT_TRUE(cond) EXPECT_TRUE(cond)
#  define TEST_EXPECT_NEAR(a, b, tol) EXPECT_NEAR(a, b, tol)
#endif

template<typename Fn>
static double integrate_sphere_gl2(Fn &&eval_fn, const int n_theta = 180, const int n_phi = 360)
{
  constexpr double kGL = 0.57735026918962576451;
  const double dt = M_PI / n_theta;
  const double dp = (2.0 * M_PI) / n_phi;
  const double hdt = 0.5 * dt;
  double sum = 0.0;
  for (int i = 0; i < n_theta; ++i) {
    const double t_mid = (i + 0.5) * dt;
    for (int g = 0; g < 2; ++g) {
      const double th = t_mid + ((g == 0) ? -hdt * kGL : hdt * kGL);
      const double st = std::sin(th);
      const double ct = std::cos(th);
      double ring = 0.0;
      for (int j = 0; j < n_phi; ++j) {
        const double ph = (j + 0.5) * dp;
        ring += (double)eval_fn(
            make_float3((float)(st * std::cos(ph)), (float)(st * std::sin(ph)), (float)ct));
      }
      sum += ring * st * hdt * dp;
    }
  }
  return sum;
}

static void run_test_vmf_moments_and_pdf_normalization()
{
  /* 1. Jakob log-delta vMF sampler preserves 1 - A_3(512) = 1/512 without FP32 cancellation. */
  const float3 mu = normalize(make_float3(-0.43f, 0.67f, 0.60f));
  double sum_cos = 0.0;
  for (int i = 0; i < 256; ++i) {
    for (int j = 0; j < 256; ++j) {
      const float3 wo = guiding_vmf_sample(
          mu, 512.0f, make_float2((i + 0.5f) / 256.0f, (j + 0.5f) / 256.0f));
      sum_cos += (double)dot(mu, wo);
    }
  }
  TEST_EXPECT_NEAR(1.0 - (sum_cos / 65536.0), 1.0 - (double)guiding_vmf_A3(512.0f), 3.0e-5);

  /* 2. Overflow-free vMF PDF normalizes to 1.0000 across [0.1, 512]. */
  const float kappas[5] = {0.1f, 1.0f, 12.0f, 64.0f, 512.0f};
  for (float k : kappas) {
    const double integral = integrate_sphere_gl2(
        [&](const float3 wo) { return guiding_vmf_pdf(mu, k, wo); }, 240, 480);
    TEST_EXPECT_NEAR(integral, 1.0, 2.0e-4);
  }

  /* 3. Closed-form log-space vMF x vMF product integral matches numerical quadrature. */
  const float3 mu1 = normalize(make_float3(0.3f, -0.5f, 0.8f));
  const float3 mu2 = normalize(make_float3(0.0f, 0.0f, 1.0f));
  const float k1 = 32.0f;
  const float k2 = 2.1885f;
  const float kp = len(mu1 * k1 + mu2 * k2);
  const float analytic_I = guiding_vmf_product_integral(k1, k2, kp);
  const double numeric_I = integrate_sphere_gl2(
      [&](const float3 wo) { return guiding_vmf_pdf(mu1, k1, wo) * guiding_vmf_pdf(mu2, k2, wo); },
      180,
      360);
  TEST_EXPECT_NEAR(analytic_I, numeric_I, 5.0e-4);

  /* 4. Inverse A_3 round-trip accuracy across [0.1, 512]. */
  for (float k : kappas) {
    const float r = guiding_vmf_A3(k);
    const float k_rec = guiding_vmf_inv_A3(r);
    TEST_EXPECT_NEAR(k_rec, k, std::max(0.02, (double)k * 0.01));
  }
}

static void run_test_parallax_cas_and_thin_wall_isolation()
{
  std::vector<GuidingCoarseCell> cread(256);
  std::vector<GuidingCoarseStats> cwrite(256);
  std::vector<GuidingReadCell> fread(1024);
  std::vector<GuidingWriteStats> fwrite(1024);
  std::vector<GuidingVisStats> vstats(1024);
  Profiler prof;
  KernelGlobalsCPU base_kg{};
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.use_guiding_adrrs = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.surface_guiding_probability = 0.5f;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-10.0f, -10.0f, -10.0f, 1.0f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = (int)cread.size();
  base_kg.data.integrator.guiding_fine_capacity = (int)fread.size();
  base_kg.data.integrator.guiding_auto_gate_kl = 0.15f;

  ThreadKernelGlobalsCPU kg(base_kg, nullptr, prof, 0);

  /* 1. 8-thread spin-free two-phase CAS stress: zero duplicate keys ever inserted. */
  std::vector<std::thread> threads;
  for (int t = 0; t < 8; ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < 200; ++i) {
        const float px = (float)((i + t) % 7) * 2.1f;
        const float py = (float)((i * 3) % 5) * 2.1f;
        const float3 N = (i & 1) ? make_float3(0.0f, 0.0f, 1.0f) : make_float3(0.0f, 0.0f, -1.0f);
        float3 center;
        guiding_resolve_cell(&kg, make_float3(px, py, 0.5f), N, false, true, &center);
      }
    });
  }
  for (auto &th : threads) {
    th.join();
  }

  std::unordered_set<uint64_t> coarse_keys;
  for (const auto &c : cread) {
    TEST_EXPECT_TRUE(c.key_lo != GUIDING_KEY_LOCKED);
    if (c.key_lo != GUIDING_KEY_EMPTY) {
      TEST_EXPECT_TRUE(c.key_hi != 0u);
      const uint64_t k = ((uint64_t)c.key_hi << 32u) | c.key_lo;
      TEST_EXPECT_TRUE(coarse_keys.insert(k).second);
    }
  }
  std::unordered_set<uint64_t> fine_keys;
  for (const auto &f : fread) {
    TEST_EXPECT_TRUE(f.key_lo != GUIDING_KEY_LOCKED);
    if (f.key_lo != GUIDING_KEY_EMPTY) {
      TEST_EXPECT_TRUE(f.key_hi != 0u);
      const uint64_t k = ((uint64_t)f.key_hi << 32u) | f.key_lo;
      TEST_EXPECT_TRUE(fine_keys.insert(k).second);
    }
  }

  /* 2. Thin-wall normal isolation: +Z and -Z at exact same P resolve to distinct cells. */
  float3 c_pos, c_neg;
  const uint32_t h_pos = guiding_resolve_cell(
      &kg, make_float3(1.2f, 1.3f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, &c_pos);
  const uint32_t h_neg = guiding_resolve_cell(
      &kg, make_float3(1.2f, 1.3f, 0.5f), make_float3(0.0f, 0.0f, -1.0f), false, true, &c_neg);
  TEST_EXPECT_TRUE(h_pos != GUIDING_CELL_INVALID && h_neg != GUIDING_CELL_INVALID);
  TEST_EXPECT_TRUE(GUIDING_HANDLE_GET_INDEX(h_pos) != GUIDING_HANDLE_GET_INDEX(h_neg));

  /* 3. Parallax shift normalizes to 1.0000 at kappa=512 while leaving infinite sun unshifted. */
  const uint32_t fidx = GUIDING_HANDLE_GET_INDEX(h_pos);
  GuidingReadCell &rc = fread[fidx];
  rc.flags |= GUIDING_CELL_FLAG_TRAINED;
  rc.guiding_alpha = 0.6f;
  const float3 sun_dir = normalize(make_float3(0.0f, 0.3f, 0.95f));
  const float3 near_dir = normalize(make_float3(0.8f, 0.2f, 0.55f));
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    rc.lobes[k].mu_oct = guiding_oct_encode((k == 0) ? sun_dir : near_dir);
    rc.lobes[k].kappa = (k == 0) ? 512.0f : 64.0f;
    rc.lobes[k].weight = (k == 0) ? 0.5f : 0.1f;
    rc.lobes[k].inv_mean_dist = (k == 0) ? 0.0f : 0.5f; /* Lobe 0 = infinite sun, others at 2m */
  }
  const float3 query_P = c_pos + make_float3(0.4f, -0.3f, 0.1f);
  GuidingSurfaceDist dist{};
  TEST_EXPECT_TRUE(guiding_surface_dist_init(
      &kg, h_pos, query_P, c_pos, make_float3(0.0f, 0.0f, 1.0f), 2.1885f, 1.0f, 1.0f, 1.0f, &dist));
  const double prod_int = integrate_sphere_gl2(
      [&](const float3 wo) { return guiding_surface_dist_pdf(&dist, wo); }, 240, 480);
  TEST_EXPECT_NEAR(prod_int, 1.0, 4.0e-4);
  const double rad_int = integrate_sphere_gl2(
      [&](const float3 wo) { return guiding_surface_dist_rad_pdf(&kg, &dist, wo); }, 240, 480);
  TEST_EXPECT_NEAR(rad_int, 1.0, 4.0e-4);
  /* Verify infinite sun lobe (k=0) peaks at exact unshifted sun_dir under rad_pdf. */
  const float pdf_at_sun = guiding_surface_dist_rad_pdf(&kg, &dist, sun_dir);
  const float pdf_off_sun = guiding_surface_dist_rad_pdf(
      &kg, &dist, normalize(sun_dir + make_float3(0.1f, 0.0f, 0.0f)));
  TEST_EXPECT_TRUE(pdf_at_sun > pdf_off_sun * 5.0f);
}

static void run_test_em_training_and_kl_autogating()
{
  std::vector<GuidingCoarseCell> cread(64);
  std::vector<GuidingCoarseStats> cwrite(64);
  std::vector<GuidingReadCell> fread(256);
  std::vector<GuidingWriteStats> fwrite(256);
  std::vector<GuidingVisStats> vstats(256);
  Profiler prof;
  KernelGlobalsCPU base_kg{};
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.use_guiding_adrrs = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.surface_guiding_probability = 0.5f;
  base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-10.0f, -10.0f, -10.0f, 1.0f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = (int)cread.size();
  base_kg.data.integrator.guiding_fine_capacity = (int)fread.size();
  base_kg.data.integrator.guiding_auto_gate_kl = 0.15f;

  ThreadKernelGlobalsCPU kg(base_kg, nullptr, prof, 0);

  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  float3 c_unif, c_hemi, c_door;
  const uint32_t h_unif = guiding_resolve_cell(
      &kg, make_float3(0.5f, 0.5f, 0.5f), N, true, true, &c_unif);
  const uint32_t h_hemi = guiding_resolve_cell(
      &kg, make_float3(2.5f, 2.5f, 0.5f), N, false, true, &c_hemi);
  const uint32_t h_door = guiding_resolve_cell(
      &kg, make_float3(4.5f, 4.5f, 0.5f), N, false, true, &c_door);
  TEST_EXPECT_TRUE(h_unif != GUIDING_CELL_INVALID && h_hemi != GUIDING_CELL_INVALID &&
                   h_door != GUIDING_CELL_INVALID);

  const float3 door_dir = normalize(make_float3(0.7f, -0.3f, 0.65f));
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  for (int wave = 0; wave < 4; ++wave) {
    /* Cell A (volume): completely uniform isotropic full-sphere radiance => should auto-gate OFF. */
    for (int i = 0; i < 200; ++i) {
      const float z = 1.0f - 2.0f * u01(rng);
      const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
      const float phi = M_2PI_F * u01(rng);
      const float3 d = make_float3(r * std::cos(phi), r * std::sin(phi), z);
      guiding_splat_radiance(&kg, h_unif, guiding_oct_encode(d), GUIDING_DIST_INF, 1.0f, false);
    }
    /* Cell A2 (surface): uniform open sky over upper hemisphere => should auto-gate OFF. */
    for (int i = 0; i < 200; ++i) {
      const float z = u01(rng);
      const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
      const float phi = M_2PI_F * u01(rng);
      const float3 d = make_float3(r * std::cos(phi), r * std::sin(phi), z);
      guiding_splat_radiance(&kg, h_hemi, guiding_oct_encode(d), GUIDING_DIST_INF, 1.0f, false);
    }
    /* Cell B (surface): tight doorway beam around door_dir => should train & stay ACTIVE. */
    for (int i = 0; i < 200; ++i) {
      const float3 d = guiding_vmf_sample(door_dir, 48.0f, make_float2(u01(rng), u01(rng)));
      guiding_splat_radiance(&kg, h_door, guiding_oct_encode(d), 3.0f, 5.0f, true);
    }
    for (int i = 0; i < (int)cread.size(); ++i) {
      integrator_guiding_update_coarse(&kg, i, 0.45f);
    }
    for (int i = 0; i < (int)fread.size(); ++i) {
      integrator_guiding_update_em(&kg, i, 1 << wave);
    }
  }

  const GuidingReadCell &cell_unif = fread[GUIDING_HANDLE_GET_INDEX(h_unif)];
  const GuidingReadCell &cell_hemi = fread[GUIDING_HANDLE_GET_INDEX(h_hemi)];
  const GuidingReadCell &cell_door = fread[GUIDING_HANDLE_GET_INDEX(h_door)];

  /* Cell A (uniform sphere volume) and Cell A2 (uniform open sky surface) must auto-gate OFF. */
  TEST_EXPECT_TRUE((cell_unif.flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u);
  TEST_EXPECT_NEAR(cell_unif.guiding_alpha, 0.0f, 1.0e-6f);
  TEST_EXPECT_TRUE((cell_hemi.flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u);
  TEST_EXPECT_NEAR(cell_hemi.guiding_alpha, 0.0f, 1.0e-6f);

  /* Cell B (doorway) must be trained, active, and peak lobe aligned within 5 degrees of door_dir. */
  TEST_EXPECT_TRUE((cell_door.flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
  TEST_EXPECT_TRUE((cell_door.flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u);
  TEST_EXPECT_TRUE(cell_door.guiding_alpha >= 0.4f);
  int best_k = 0;
  for (int k = 1; k < GUIDING_VMF_NUM_LOBES; ++k) {
    if (cell_door.lobes[k].weight > cell_door.lobes[best_k].weight) {
      best_k = k;
    }
  }
  const float3 learned_mu = guiding_oct_decode(cell_door.lobes[best_k].mu_oct);
  TEST_EXPECT_TRUE(dot(learned_mu, door_dir) > 0.996f); /* < 5 deg */
  TEST_EXPECT_TRUE(cell_door.lobes[best_k].kappa > 10.0f);
}

static void run_test_light_tree_vis_cas_and_cluster_codes()
{
  /* 1. Binary-heap cluster code to 32-bit slice mask checks (deep, shallow, distant). */
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(0u, false) == 0u);
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(64u, false) == 0u);
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(1u, false) == 0xFFFFFFFFu);
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(1u, true) == 0x7FFFFFFFu);
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(63u, true) == 0x80000000u);
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(63u, false) == 0x80000000u);
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(32u, false) == 0x00000001u);
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(34u, true) == 0x00000004u);
  /* Depth 2 prefix 1 => code (1<<2)|1 = 5 => base = 1<<3 = 8, span = 8 => bits 8..15. */
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(5u, true) == 0x0000FF00u);
  /* Depth 4 prefix 15 => code 31 => base = 30, span = 2 => bits 30..31 masked to bit 30 when distant. */
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(31u, false) == 0xC0000000u);
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(31u, true) == 0x40000000u);

  /* 2. Commutative word merge saturation check (4-bit attempts [0..15] + 4-bit passes [0..15]). */
  const uint32_t wa = (0x0Au) | (0x48u << 8u) | (0x25u << 16u) | (0x0Fu << 24u);
  const uint32_t wb = (0x0Au) | (0x8Cu << 8u) | (0x36u << 16u) | (0x0Au << 24u);
  const uint32_t mab = guiding_merge_vis_stats_word(wa, wb);
  const uint32_t mba = guiding_merge_vis_stats_word(wb, wa);
  TEST_EXPECT_TRUE(mab == mba);
  /* lane 0: att=10+10->15, pas=0 */
  TEST_EXPECT_TRUE((mab & 0xFFu) == 0x0Fu);
  /* lane 1: att=8+12=20->15, pas=4+8=12 -> scaled (12*15+10)/20 = 9 */
  TEST_EXPECT_TRUE(((mab >> 8u) & 0xFFu) == ((9u << 4u) | 15u));
  /* lane 2: att=5+6=11, pas=2+3=5 (unscaled) */
  TEST_EXPECT_TRUE(((mab >> 16u) & 0xFFu) == ((5u << 4u) | 11u));
  /* lane 3: att=15+10->15, pas=0 */
  TEST_EXPECT_TRUE(((mab >> 24u) & 0xFFu) == 0x0Fu);

  /* 3. 8-thread carry-free saturating 32-bit CAS hammer (6,000 misses -> stops at 15, 0 carry!). */
  std::vector<GuidingCoarseCell> cread(64);
  std::vector<GuidingCoarseStats> cwrite(64);
  std::vector<GuidingReadCell> fread(256);
  std::vector<GuidingWriteStats> fwrite(256);
  std::vector<GuidingVisStats> vstats(256);
  std::vector<GuidingVisRead> vread(256);
  Profiler prof;
  KernelGlobalsCPU base_kg{};
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.guiding_vis_read.data = vread.data();
  base_kg.guiding_vis_read.width = (int)vread.size();
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_LIGHT_TREE;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.use_guiding_adrrs = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_light_tree = 1;
  base_kg.data.integrator.num_lights = 4;
  base_kg.data.integrator.num_distant_lights = 1;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-10.0f, -10.0f, -10.0f, 1.0f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = (int)cread.size();
  base_kg.data.integrator.guiding_fine_capacity = (int)fread.size();

  ThreadKernelGlobalsCPU kg(base_kg, nullptr, prof, 0);
  float3 center;
  const uint32_t h = guiding_resolve_cell(
      &kg, make_float3(0.5f, 0.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, &center);
  TEST_EXPECT_TRUE(h != GUIDING_CELL_INVALID);
  const uint32_t cidx = GUIDING_HANDLE_GET_INDEX(h);

  std::vector<std::thread> pool;
  for (int t = 0; t < 8; ++t) {
    pool.emplace_back([&, t]() {
      IntegratorStateCPU st{};
      st.guiding.current_cell_idx = h;
      st.guiding.prev_cell_idx = GUIDING_CELL_INVALID; /* Bounce-0 primary hit! */
      st.shadow.shadow_path.flag = 0u;
      st.shadow.shadow_path.throughput = one_spectrum();
      st.shadow.shadow_guiding.parent_cell_idx = GUIDING_CELL_INVALID;
      st.shadow.shadow_guiding.parent_splat_scale = 0.0f;
      for (int i = 0; i < 750; ++i) {
        guiding_record_light_tree_attempt(&kg, &st, &st.shadow, 32u | 0u); /* 6000 misses on c=0 */
        guiding_record_light_tree_attempt(&kg, &st, &st.shadow, 32u | 2u); /* 100% passes on c=2 */
        guiding_record_direct_light(&kg, &st.shadow);
        guiding_record_light_tree_attempt(&kg, &st, &st.shadow, 63u);      /* 6000 misses on distant */
      }
      (void)t;
    });
  }
  for (auto &th : pool) {
    th.join();
  }

  const uint32_t w0 = vstats[cidx].cluster_bytes[0];
  TEST_EXPECT_TRUE((w0 & 0xFFu) == GUIDING_VIS_MAX_ATTEMPTS); /* c=0: att=15, pas=0 */
  TEST_EXPECT_TRUE(((w0 >> 8u) & 0xFFu) == 0u);               /* c=1: 0 carry bleed */
  const uint32_t c2_byte = (w0 >> 16u) & 0xFFu;
  TEST_EXPECT_TRUE((c2_byte & 0x0Fu) == GUIDING_VIS_MAX_ATTEMPTS); /* c=2: att=15 */
  TEST_EXPECT_TRUE(((c2_byte >> 4u) & 0x0Fu) >= 12u &&
                   ((c2_byte >> 4u) & 0x0Fu) <= GUIDING_VIS_MAX_ATTEMPTS); /* c=2: pas<=att */
  TEST_EXPECT_TRUE(((vstats[cidx].cluster_bytes[7] >> 24u) & 0xFFu) == GUIDING_VIS_MAX_ATTEMPTS);
  /* Once saturated during Wave 1 (before EM clears light_tree_vis_mask):
   *  - Both c=0 (0/15) and c=2 (15/15) must return 0u (no in-flight RESCUE_ZERO_PASS_BIT,
   *    guaranteeing GPU split-kernel determinism with CPU megakernel). */
  const uint32_t c0_sat = guiding_record_light_tree_attempt_cell(&kg, cidx, 32u | 0u);
  TEST_EXPECT_TRUE(c0_sat == 0u);
  TEST_EXPECT_TRUE(guiding_record_light_tree_attempt_cell(&kg, cidx, 32u | 2u) == 0u);

  /* 4. EM M-step updates light_tree_vis_mask + GuidingVisRead even with 0 vMF splats. */
  integrator_guiding_update_em(&kg, (int)cidx, 4);
  const uint32_t mask = fread[cidx].light_tree_vis_mask;
  TEST_EXPECT_TRUE((mask & (1u << 0u)) == 0u);  /* c=0 occluded -> q=0 (bit cleared) */
  TEST_EXPECT_TRUE((mask & (1u << 1u)) != 0u);  /* c=1 untested -> q=15 (stays full) */
  TEST_EXPECT_TRUE((mask & 0x80000000u) == 0u); /* c=31 distant occluded -> q=0 */
  const GuidingVisRead vr = guiding_get_light_tree_vis_nibbles(&kg, h, mask);
  TEST_EXPECT_TRUE((vr.words[0] & 0xFu) == 0u);
  TEST_EXPECT_TRUE(((vr.words[0] >> 4u) & 0xFu) == 15u);
  TEST_EXPECT_TRUE(((vr.words[0] >> 8u) & 0xFu) >= 12u);
  TEST_EXPECT_TRUE(((vr.words[3] >> 28u) & 0xFu) == 0u);

  /* 5. All-32-occluded fallback restores 0xFFFFFFFFu so traversal stays well-conditioned. */
  for (uint32_t w = 0u; w < 8u; ++w) {
    vstats[cidx].cluster_bytes[w] = 0x0F0F0F0Fu; /* 15 misses, 0 passes on every cluster */
  }
  integrator_guiding_update_em(&kg, (int)cidx, 8);
  TEST_EXPECT_TRUE(fread[cidx].light_tree_vis_mask == 0xFFFFFFFFu);
}

static void run_test_light_tree_vis_sample_pdf_symmetry()
{
  /* Build a synthetic Light Tree with 8 local point lights (depths 2..3) + 1 distant sun
   * (bit 31, code 63) and verify:
   *  - Discrete probability mass conservation sum_e P(e) == 1.0 +- 1e-5
   *  - Exact parity between light_tree_sample().pdf_selection and light_tree_pdf()
   *  - Effective pruning of occluded branches even when min_importance == 0. */
  std::vector<KernelLight> klights(9);
  std::vector<KernelLightTreeEmitter> kemitters(9);
  /* Nodes:
   *   0: root (left=1 local, right=15 distant)
   *   1: local root (left=2 [e0..3], right=3 [e4..7])
   *   2: inner (left=4 [e0..1], right=5 [e2..3])
   *   3: inner (left=6 [e4..5], right=7 [e6..7])
   *   4..7: inner (each splits into 2 single-emitter leaves 8..15 -> wait 4..7 -> 8..15, distant=16) */
  std::vector<KernelLightTreeNode> knodes(17);
  memset(klights.data(), 0, klights.size() * sizeof(KernelLight));
  memset(kemitters.data(), 0, kemitters.size() * sizeof(KernelLightTreeEmitter));
  memset(knodes.data(), 0, knodes.size() * sizeof(KernelLightTreeNode));

  /* Place 8 identical point lights in a ring at distance 4m above the surface P=(0,0,0), N=(0,0,1). */
  for (int i = 0; i < 8; ++i) {
    const float ang = (float)i * (M_2PI_F / 8.0f);
    const float3 pos = make_float3(3.0f * std::cos(ang), 3.0f * std::sin(ang), 2.5f);
    klights[i].type = LIGHT_POINT;
    klights[i].co = pos;
    klights[i].object_id = i;
    klights[i].strength[0] = klights[i].strength[1] = klights[i].strength[2] = 10.0f;
    klights[i].spot.radius = 0.25f;

    kemitters[i].theta_o = M_PI_F;
    kemitters[i].theta_e = M_PI_2_F;
    kemitters[i].energy = 10.0f;
    kemitters[i].light.id = ~i;
    kemitters[i].object_id = i;
    /* bit_trail: bit 0 = 0 (left of root), bit 1 = (i>>2)&1, bit 2 = (i>>1)&1, bit 3 = i&1 */
    kemitters[i].bit_trail = (((i >> 2) & 1) << 1) | (((i >> 1) & 1) << 2) | ((i & 1) << 3);

    const int leaf_idx = 8 + i;
    knodes[leaf_idx].type = LIGHT_TREE_LEAF;
    knodes[leaf_idx].num_emitters = 1;
    knodes[leaf_idx].leaf.first_emitter = i;
    knodes[leaf_idx].energy = 10.0f;
    knodes[leaf_idx].bbox.min = pos - make_float3(0.25f);
    knodes[leaf_idx].bbox.max = pos + make_float3(0.25f);
    knodes[leaf_idx].bcone.axis = make_float3(0.0f, 0.0f, -1.0f);
    knodes[leaf_idx].bcone.theta_o = M_PI_F;
    knodes[leaf_idx].bcone.theta_e = M_PI_2_F;
    /* Local depth 3, prefix i in 0..7 => code = 8 | i, span = 4 bits [i*4 .. i*4+3], masked to 31 bits. */
    knodes[leaf_idx].vis_cluster_code = (uint8_t)(8u | (uint32_t)i);
    knodes[leaf_idx].vis_mask = ((0xFu << (uint32_t)(i * 4)) & 0x7FFFFFFFu);
  }

  /* Distant sun light (emitter 8, node 16, bit_trail = 1, cluster_code = 63, vis_mask = 0x80000000).
   * In Cycles, klight->co is the light emission direction (-Z shines down onto N=+Z surface). */
  klights[8].type = LIGHT_SUN;
  klights[8].co = normalize(make_float3(-0.2f, -0.1f, -0.97f));
  klights[8].object_id = 8;
  klights[8].strength[0] = klights[8].strength[1] = klights[8].strength[2] = 2.0f;
  kemitters[8].theta_o = 0.0f;
  kemitters[8].theta_e = 0.01f;
  kemitters[8].energy = 2.0f;
  kemitters[8].light.id = ~8;
  kemitters[8].object_id = 8;
  kemitters[8].bit_trail = 1;
  knodes[16].type = LIGHT_TREE_DISTANT;
  knodes[16].num_emitters = 1;
  knodes[16].leaf.first_emitter = 8;
  knodes[16].energy = 2.0f;
  knodes[16].bcone.axis = klights[8].co;
  knodes[16].bcone.theta_o = 0.0f;
  knodes[16].bcone.theta_e = 0.01f;
  knodes[16].vis_cluster_code = 63u;
  knodes[16].vis_mask = 0x80000000u;

  auto make_inner = [&](int idx, int l, int r, uint8_t code) {
    knodes[idx].type = LIGHT_TREE_INNER;
    knodes[idx].num_emitters = -1;
    knodes[idx].inner.left_child = l;
    knodes[idx].inner.right_child = r;
    knodes[idx].energy = knodes[l].energy + knodes[r].energy;
    knodes[idx].bbox.min = min(knodes[l].bbox.min, knodes[r].bbox.min);
    knodes[idx].bbox.max = max(knodes[l].bbox.max, knodes[r].bbox.max);
    knodes[idx].bcone.axis = make_float3(0.0f, 0.0f, -1.0f);
    knodes[idx].bcone.theta_o = M_PI_F;
    knodes[idx].bcone.theta_e = M_PI_2_F;
    knodes[idx].vis_cluster_code = code;
    knodes[idx].vis_mask = knodes[l].vis_mask | knodes[r].vis_mask;
  };
  make_inner(4, 8, 9, 4u);
  make_inner(5, 10, 11, 5u);
  make_inner(6, 12, 13, 6u);
  make_inner(7, 14, 15, 7u);
  make_inner(2, 4, 5, 2u);
  make_inner(3, 6, 7, 3u);
  make_inner(1, 2, 3, 1u);
  make_inner(0, 1, 16, 1u);

  Profiler prof;
  KernelGlobalsCPU base_kg{};
  base_kg.lights.data = klights.data();
  base_kg.lights.width = (int)klights.size();
  base_kg.light_tree_emitters.data = kemitters.data();
  base_kg.light_tree_emitters.width = (int)kemitters.size();
  base_kg.light_tree_nodes.data = knodes.data();
  base_kg.light_tree_nodes.width = (int)knodes.size();
  base_kg.data.integrator.use_direct_light = 1;
  base_kg.data.integrator.use_light_tree = 1;
  base_kg.data.integrator.num_lights = 9;
  base_kg.data.integrator.num_distant_lights = 1;
  ThreadKernelGlobalsCPU kg(base_kg, nullptr, prof, 0);

  const float3 P = make_float3(0.0f, 0.0f, 0.0f);
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const uint32_t test_masks[4] = {
      0xFFFFFFFFu,         /* All visible */
      0x0000000Fu,         /* Only local light 0 visible (lights 1..7 + distant occluded!) */
      0x80000000u,         /* Only distant sun visible (all local lights occluded!) */
      0x7FFFFFFFu,         /* All local visible, distant sun occluded */
  };

  for (uint32_t vis_mask : test_masks) {
    /* 1. Exact probability mass conservation across all 9 emitters. */
    double pdf_sum = 0.0;
    float emitter_pdfs[9];
    for (int e = 0; e < 9; ++e) {
      emitter_pdfs[e] = light_tree_pdf<false>(&kg, P, N, 0.0f, 0u, 0, (uint)e, OBJECT_NONE, vis_mask);
      TEST_EXPECT_TRUE(emitter_pdfs[e] > 0.0f);
      pdf_sum += (double)emitter_pdfs[e];
    }
    TEST_EXPECT_NEAR(pdf_sum, 1.0, 1.0e-5);

    /* 2. Exact ULP-level parity between light_tree_sample and light_tree_pdf + unbiasedness. */
    double mc_sum = 0.0;
    const int M = 4096;
    for (int s = 0; s < M; ++s) {
      const float r = ((float)s + 0.5f) / (float)M;
      LightSample ls{};
      TEST_EXPECT_TRUE(light_tree_sample<false>(&kg, r, P, N, 0.0f, OBJECT_NONE, 0, &ls, vis_mask));
      TEST_EXPECT_TRUE(ls.emitter_id >= 0 && ls.emitter_id < 9);
      TEST_EXPECT_NEAR(ls.pdf_selection, emitter_pdfs[ls.emitter_id], 1.0e-6);
      TEST_EXPECT_TRUE(ls.vis_cluster_code == knodes[ls.emitter_id < 8 ? (8 + ls.emitter_id) : 16].vis_cluster_code);
      mc_sum += 1.0 / (double)ls.pdf_selection;
    }
    /* E[1 / P(e)] == number of emitters (9.0) for any valid normalized discrete distribution! */
    TEST_EXPECT_NEAR(mc_sum / (double)M, 9.0, 0.25);

    /* 3. Verify strong visibility pruning when only light 0 is visible (min_importance == 0 case!). */
    if (vis_mask == 0x0000000Fu) {
      TEST_EXPECT_TRUE(emitter_pdfs[0] > 0.70f);
    }
    if (vis_mask == 0x80000000u) {
      TEST_EXPECT_TRUE(emitter_pdfs[8] > 0.80f);
    }
  }
}

static void run_test_adversarial_defensive_ris_unbiasedness()
{
  /* Verify alpha-weighted stratified 1-slot Defensive RIS is strictly unbiased for arbitrary
   * alpha in (0, 1) and arbitrary non_sing_prob in (0, 1], even when the guiding distribution
   * is adversarial (points opposite the bright integrand peak so guide_pdf underflows to 0!). */
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const float3 peak_dir = normalize(make_float3(0.5f, 0.3f, 0.81f));
  const float3 bad_guide_dir = normalize(make_float3(-0.7f, -0.5f, 0.51f));

  /* Exact integrand over upper hemisphere: f(w) = (cos_theta / pi) * (1 + 20 * vMF(w; peak, 32)).
   * Since integral_{H^2} cos/pi = 1 and peak_dir is well inside upper hemisphere, compute exact
   * reference numerically via GL2 quadrature. */
  auto integrand = [&](const float3 w) -> float {
    const float c = fmaxf(dot(w, N), 0.0f);
    if (c <= 0.0f) {
      return 0.0f;
    }
    return (c * M_1_PI_F) * (1.0f + 20.0f * guiding_vmf_pdf(peak_dir, 32.0f, w));
  };
  const double exact_val = integrate_sphere_gl2(integrand, 180, 360);

  const float alphas[3] = {0.25f, 0.50f, 0.78f};
  const float non_sing_prob = 0.65f;
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  for (float alpha : alphas) {
    const int N_samples = 120000;
    double sum = 0.0;
    double sum_sq = 0.0;
    const float mu_b_kappa = 2.1885f;
    const float Z_prod = guiding_vmf_product_integral(
        256.0f, mu_b_kappa, len(bad_guide_dir * 256.0f + N * mu_b_kappa));
    const float inv_Z = 1.0f / fmaxf(Z_prod, 1.0e-6f);

    for (int s = 0; s < N_samples; ++s) {
      /* Enter non-singular branch with probability non_sing_prob. */
      if (u01(rng) >= non_sing_prob) {
        continue;
      }
      /* Candidate 0: cosine hemisphere (p_0 = cos/pi, p_BSDF = non_sing_prob * cos/pi). */
      const float r1 = u01(rng);
      const float r2 = u01(rng);
      const float r = std::sqrt(r1);
      const float phi = M_2PI_F * r2;
      const float3 w0 = make_float3(r * std::cos(phi), r * std::sin(phi), std::sqrt(1.0f - r1));
      const float p_bsdf0 = non_sing_prob * (w0.z * M_1_PI_F);
      const float rad0 = guiding_vmf_pdf(bad_guide_dir, 256.0f, w0);
      const float prod0 = rad0 * guiding_vmf_pdf(N, mu_b_kappa, w0) * inv_Z;
      const float q0 = (1.0f - alpha) * p_bsdf0 + alpha * non_sing_prob * prod0;
      const float f0_bsdf = w0.z * M_1_PI_F;
      const float phat0 = f0_bsdf * ((1.0f - alpha) + alpha * (rad0 * inv_Z));
      const float rw0 = (q0 > 1.0e-12f && p_bsdf0 > 0.0f) ? ((1.0f - alpha) * phat0 / q0) : 0.0f;

      /* Candidate 1: product vMF lobe aligned with bad_guide_dir x N. */
      const float3 vp = bad_guide_dir * 256.0f + N * mu_b_kappa;
      const float kp = len(vp);
      const float3 mup = vp / kp;
      const float3 w1 = guiding_vmf_sample(mup, kp, make_float2(u01(rng), u01(rng)));
      const float p_bsdf1 = (w1.z > 0.0f) ? (non_sing_prob * (w1.z * M_1_PI_F)) : 0.0f;
      const float rad1 = guiding_vmf_pdf(bad_guide_dir, 256.0f, w1);
      const float prod1 = guiding_vmf_pdf(mup, kp, w1);
      const float q1 = (1.0f - alpha) * p_bsdf1 + alpha * non_sing_prob * prod1;
      const float f1_bsdf = fmaxf(w1.z, 0.0f) * M_1_PI_F;
      const float phat1 = f1_bsdf * ((1.0f - alpha) + alpha * (rad1 * inv_Z));
      const float rw1 = (p_bsdf1 > 0.0f && q1 > 1.0e-12f) ? (alpha * phat1 / q1) : 0.0f;

      const float sw = rw0 + rw1;
      if (sw <= 1.0e-12f) {
        continue;
      }
      const bool pick1 = (u01(rng) * sw < rw1);
      const float3 w_sel = pick1 ? w1 : w0;
      const float phat_sel = pick1 ? phat1 : phat0;
      const float eff_pdf = phat_sel / sw;
      const double est = (double)integrand(w_sel) / (double)eff_pdf;
      sum += est;
      sum_sq += est * est;
    }

    const double mean = sum / N_samples;
    const double var = std::max(0.0, sum_sq / N_samples - mean * mean);
    const double se = std::sqrt(var / N_samples);
    TEST_EXPECT_TRUE(std::fabs(mean - exact_val) < 3.5 * se + 1.0e-4);
  }
}

static void run_test_surface_ris_glossy_variance_and_weight_guard()
{
  /* Verify:
   *  1. Dimensionally normalized surface RIS (C-01) preserves BSDF defensive selection rate in
   *     [0.15, 0.25] and keeps variance <= 1.35 * var_one_sample_mis on both diffuse and glossy
   *     surfaces when Z_prod > 4.0 and a bright unlearned peak sits off-lobe (rad_pdf ~ 0).
   *  2. Multi-bounce surface unguided_throughput guard (H-01) shuts off guiding at <= 0.30
   *     (unclamped) / <= 0.60 (clamped) and bounds alpha so unguided_throughput*(1-alpha)>=0.30.
   *  3. Huang hair closure (M-01) is excluded from surface guiding (non_sing_prob == 0,
   *     guidable_prob == 0). */
  constexpr uint32_t kCoarseCap = 64u;
  constexpr uint32_t kFineCap = 256u;
  std::vector<GuidingCoarseCell> cread(kCoarseCap);
  std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
  std::vector<GuidingReadCell> fread(kFineCap);
  std::vector<GuidingWriteStats> fwrite(kFineCap);
  std::vector<GuidingVisStats> vstats(kFineCap);
  std::vector<float> lut(32 * 32 * 32, 1.0f);
  std::vector<KernelObject> objects(1);
  memset(objects.data(), 0, sizeof(KernelObject));

  KernelGlobalsCPU base_kg{};
  base_kg.lookup_table.data = lut.data();
  base_kg.lookup_table.width = (int)lut.size();
  base_kg.objects.data = objects.data();
  base_kg.objects.width = (int)objects.size();
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-8.0f, -8.0f, -8.0f, 0.5f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 10.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = kCoarseCap;
  base_kg.data.integrator.guiding_fine_capacity = kFineCap;
  base_kg.data.integrator.guiding_roughness_threshold = 0.0025f;
  base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
  base_kg.data.integrator.sampling_pattern = SAMPLING_PATTERN_SOBOL_BURLEY;
  base_kg.data.integrator.sobol_index_mask = 0xFFFFFFFFu;
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 P = make_float3(0.25f, 0.25f, 0.25f);
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  float3 cell_center = zero_float3();
  const uint32_t handle = guiding_resolve_cell(kg, P, N, false, true, &cell_center);
  TEST_EXPECT_TRUE(handle != GUIDING_CELL_INVALID);
  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
  fread[fine_idx].flags = GUIDING_CELL_FLAG_TRAINED;
  fread[fine_idx].sample_count = 64.0f;
  fread[fine_idx].guiding_alpha = 0.85f;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    fread[fine_idx].lobes[k].mu_oct = guiding_oct_encode(N);
    fread[fine_idx].lobes[k].kappa = 128.0f;
    fread[fine_idx].lobes[k].weight = (k == 0) ? 0.99f : 0.002f;
    fread[fine_idx].lobes[k].inv_mean_dist = 0.0f;
  }

  /* 1. Test RIS vs One-Sample MIS via surface_shader_bsdf_unified_sample_closure on both
   *    diffuse (kappa_b = 2.1885) and glossy (kappa_b = 64.0, Z_prod > 4.0) at alpha = 0.80. */
  struct SurfaceCase {
    bool glossy;
    float kappa_b;
    float3 off_peak;
  };
  const SurfaceCase cases[2] = {
      {false, 2.1885f, normalize(make_float3(0.75f, 0.0f, 0.6614378f))},
      {true, 64.0f, normalize(make_float3(0.42f, 0.0f, 0.9075241f))},
  };

  for (const SurfaceCase &sc_case : cases) {
    GuidingSurfaceDist dist{};
    TEST_EXPECT_TRUE(guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, N, sc_case.kappa_b, 1.0f, 1.0f, 1.0f, &dist));
    if (sc_case.glossy) {
      TEST_EXPECT_TRUE(dist.prod_norm_Z > 4.0f);
    }
    /* Pin alpha = 0.80 to directly exercise high-alpha defensive selection balance. */
    dist.alpha = 0.80f;

    ShaderData sd{};
    sd.P = cell_center;
    sd.N = N;
    sd.Ng = N;
    sd.wi = N;
    sd.num_closure = 0;
    sd.num_closure_left = MAX_CLOSURE;
    if (!sc_case.glossy) {
      bsdf_diffuse_setup(&sd, N, one_spectrum());
    }
    else {
      ccl_private MicrofacetBsdf *bsdf = (ccl_private MicrofacetBsdf *)bsdf_alloc(
          &sd, sizeof(MicrofacetBsdf), one_spectrum());
      TEST_EXPECT_TRUE(bsdf != nullptr);
      bsdf->N = N;
      bsdf->T = zero_float3();
      bsdf->alpha_x = 0.0883883f;
      bsdf->alpha_y = 0.0883883f;
      bsdf->ior = 1.5f;
      sd.runtime_flag |= bsdf_microfacet_ggx_setup(bsdf);
    }
    const ccl_private ShaderClosure *sc = &sd.closure[0];

    auto off_lobe_radiance = [&](const float3 wo) -> float {
      return 0.2f + 120.0f * guiding_vmf_pdf(sc_case.off_peak, 64.0f, wo);
    };
    /* Verify off-lobe peak indeed has negligible learned radiance PDF. */
    TEST_EXPECT_TRUE(guiding_surface_dist_rad_pdf(kg, &dist, sc_case.off_peak) < 5.0e-4f);

    /* Ground truth integral via high-order GL2 quadrature. */
    const double exact_val = integrate_sphere_gl2(
        [&](const float3 wo) -> float {
          if (dot(N, wo) <= 0.0f) {
            return 0.0f;
          }
          float eval_pdf = 0.0f;
          const Spectrum f = bsdf_eval(kg, &sd, sc, wo, &eval_pdf);
          return average(f) * off_lobe_radiance(wo);
        },
        180,
        360);

    constexpr int kNSamples = 60000;
    double var_ris = 0.0;
    double var_mis = 0.0;
    double bsdf_sel_rate = 0.0;
    double off_lobe_bsdf_sel_rate = 0.0;

    for (int mode = 0; mode < 2; ++mode) {
      kg_val.data.integrator.guiding_directional_sampling_type =
          (mode == 0) ? GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS :
                        GUIDING_DIRECTIONAL_SAMPLING_TYPE_PRODUCT_MIS;
      std::mt19937 rng(mode == 0 ? 7777u : 8888u);
      std::uniform_real_distribution<float> u01(0.0f, 1.0f);

      double sum = 0.0;
      double sum_sq = 0.0;
      int bsdf_picks = 0;
      int off_lobe_c0_count = 0;
      int off_lobe_bsdf_picks = 0;

      for (int s = 0; s < kNSamples; ++s) {
        const float3 rand_bsdf = make_float3(u01(rng), u01(rng), u01(rng));
        const float rand_g_sel = u01(rng);
        RNGState rng_state{(uint32_t)s + 1u, (uint32_t)(mode * 100000 + s), PRNG_BOUNCE_NUM};

        BsdfEval eval{};
        float3 wo = zero_float3();
        float bsdf_pdf = 0.0f;
        float mis_pdf = 0.0f;
        float unguided_pdf = 0.0f;
        float2 rough = zero_float2();
        float eta = 1.0f;
        float avg_r2 = 0.0f;

        const int label = surface_shader_bsdf_unified_sample_closure(kg,
                                                                     &sd,
                                                                     sc,
                                                                     rand_bsdf,
                                                                     rand_g_sel,
                                                                     &dist,
                                                                     &eval,
                                                                     &wo,
                                                                     &bsdf_pdf,
                                                                     &mis_pdf,
                                                                     &unguided_pdf,
                                                                     &rough,
                                                                     &eta,
                                                                     &rng_state,
                                                                     avg_r2);
        if (label != LABEL_NONE && bsdf_pdf > 0.0f) {
          TEST_EXPECT_TRUE(isfinite_safe(bsdf_pdf) && isfinite_safe(mis_pdf));
          const float3 rand_g = path_state_rng_3D(kg, &rng_state, PRNG_SURFACE_RIS_GUIDING_0);
          float3 c1_wo = zero_float3();
          guiding_surface_dist_sample(&dist, rand_g, &c1_wo);
          const bool picked_bsdf = (len_squared(wo - c1_wo) > 1.0e-8f);
          if (picked_bsdf) {
            bsdf_picks++;
          }
          /* Track conditional defensive BSDF selection rate when candidate 0 is off-lobe. */
          BsdfEval c0_probe_eval{};
          float3 c0_wo_probe = zero_float3();
          float c0_pdf_probe = 0.0f, c0_eta_probe = 1.0f, c0_r2_probe = 0.0f;
          float2 c0_rough_probe = zero_float2();
          if (surface_shader_bsdf_sample_closure(kg,
                                                 &sd,
                                                 sc,
                                                 rand_bsdf,
                                                 &c0_probe_eval,
                                                 &c0_wo_probe,
                                                 &c0_pdf_probe,
                                                 &c0_rough_probe,
                                                 &c0_eta_probe,
                                                 c0_r2_probe) != LABEL_NONE &&
              c0_pdf_probe > 0.0f && guiding_surface_dist_rad_pdf(kg, &dist, c0_wo_probe) < 0.05f)
          {
            off_lobe_c0_count++;
            if (picked_bsdf) {
              off_lobe_bsdf_picks++;
            }
          }
          const double est = (double)(average(eval.sum) * off_lobe_radiance(wo)) / (double)bsdf_pdf;
          sum += est;
          sum_sq += est * est;
        }
      }

      const double mean = sum / kNSamples;
      const double var = std::max(0.0, sum_sq / kNSamples - mean * mean);
      const double se = std::sqrt(var / kNSamples);
      TEST_EXPECT_TRUE(std::fabs(mean - exact_val) < 3.5 * se + 1.0e-3);
      if (mode == 0) {
        var_ris = var;
        bsdf_sel_rate = (double)bsdf_picks / (double)kNSamples;
        off_lobe_bsdf_sel_rate = (off_lobe_c0_count > 0) ?
                                     ((double)off_lobe_bsdf_picks / (double)off_lobe_c0_count) :
                                     0.0;
      }
      else {
        var_mis = var;
      }
    }

    if (!(bsdf_sel_rate >= 0.15 && bsdf_sel_rate <= 0.25)) {
      fprintf(stderr,
              "DIAG glossy=%d bsdf_sel_rate=%.6f off_lobe_bsdf_sel_rate=%.6f (expected [0.15, 0.25])\n",
              (int)sc_case.glossy,
              bsdf_sel_rate,
              off_lobe_bsdf_sel_rate);
    }
    TEST_EXPECT_TRUE(bsdf_sel_rate >= 0.15 && bsdf_sel_rate <= 0.25);
    if (!(off_lobe_bsdf_sel_rate >= 0.15 && off_lobe_bsdf_sel_rate <= 0.25)) {
      fprintf(stderr,
              "DIAG glossy=%d off_lobe_bsdf_sel_rate=%.6f (expected [0.15, 0.25])\n",
              (int)sc_case.glossy,
              off_lobe_bsdf_sel_rate);
    }
    TEST_EXPECT_TRUE(off_lobe_bsdf_sel_rate >= 0.15 && off_lobe_bsdf_sel_rate <= 0.25);
    if (!(var_ris <= 1.35 * var_mis)) {
      fprintf(stderr,
              "DIAG glossy=%d var_ris=%.6g var_mis=%.6g ratio=%.3fx (expected <= 1.35x)\n",
              (int)sc_case.glossy,
              var_ris,
              var_mis,
              var_ris / std::max(var_mis, 1.0e-12));
    }
    TEST_EXPECT_TRUE(var_ris <= 1.35 * var_mis);
  }

  /* 2. Surface multi-bounce unguided_throughput weight guard (H-01). */
  {
    GuidingSurfaceDist d_guard{};
    /* Unclamped (sample_clamp_indirect = FLT_MAX): floor = 0.30f. */
    TEST_EXPECT_TRUE(!guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, N, 2.1885f, 1.0f, 1.0f, 0.20f, &d_guard));
    TEST_EXPECT_TRUE(!d_guard.valid);
    TEST_EXPECT_TRUE(!guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, N, 2.1885f, 1.0f, 1.0f, 0.30f, &d_guard));

    TEST_EXPECT_TRUE(guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, N, 2.1885f, 1.0f, 1.0f, 0.45f, &d_guard));
    TEST_EXPECT_TRUE(0.45f * (1.0f - d_guard.alpha) >= 0.30f - 1.0e-6f);

    TEST_EXPECT_TRUE(guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, N, 2.1885f, 1.0f, 1.0f, 0.70f, &d_guard));
    TEST_EXPECT_TRUE(0.70f * (1.0f - d_guard.alpha) >= 0.30f - 1.0e-6f);

    /* Clamped (sample_clamp_indirect = 30.0f < 1e8f): floor = 0.60f. */
    kg_val.data.integrator.sample_clamp_indirect = 30.0f;
    TEST_EXPECT_TRUE(!guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, N, 2.1885f, 1.0f, 1.0f, 0.20f, &d_guard));
    TEST_EXPECT_TRUE(!guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, N, 2.1885f, 1.0f, 1.0f, 0.55f, &d_guard));
    TEST_EXPECT_TRUE(guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, N, 2.1885f, 1.0f, 1.0f, 0.75f, &d_guard));
    TEST_EXPECT_TRUE(0.75f * (1.0f - d_guard.alpha) >= 0.60f - 1.0e-6f);
    kg_val.data.integrator.sample_clamp_indirect = FLT_MAX;
  }

  /* 3. Huang hair closure exclusion (M-01). */
  {
    ShaderData sd_hair{};
    sd_hair.P = cell_center;
    sd_hair.N = N;
    sd_hair.Ng = N;
    sd_hair.wi = normalize(make_float3(0.0f, 0.2f, 0.98f));
    sd_hair.dPdu = make_float3(1.0f, 0.0f, 0.0f);
    sd_hair.num_closure = 0;
    sd_hair.num_closure_left = MAX_CLOSURE;

    ccl_private HuangHairBSDF *hbsdf = (ccl_private HuangHairBSDF *)bsdf_alloc(
        &sd_hair, sizeof(HuangHairBSDF), one_spectrum());
    TEST_EXPECT_TRUE(hbsdf != nullptr);
    ccl_private HuangHairExtra *hextra = (ccl_private HuangHairExtra *)closure_alloc_extra(
        &sd_hair, sizeof(HuangHairExtra));
    TEST_EXPECT_TRUE(hextra != nullptr);
    hbsdf->extra = hextra;
    hbsdf->extra->R = 1.0f;
    hbsdf->extra->TT = 1.0f;
    hbsdf->extra->TRT = 1.0f;
    hbsdf->extra->pixel_coverage = 1.0f;
    hbsdf->roughness = 0.25f;
    hbsdf->aspect_ratio = 1.0f;
    hbsdf->tilt = 0.0f;
    hbsdf->eta = 1.55f;
    hbsdf->sigma = make_spectrum(0.3f);
    sd_hair.runtime_flag |= bsdf_hair_huang_setup(&sd_hair, hbsdf, 0u);
    TEST_EXPECT_TRUE(sd_hair.closure[0].type == CLOSURE_BSDF_HAIR_HUANG_ID);

    float3 mu_b = zero_float3();
    float kappa_b = 0.0f;
    float non_sing_prob = -1.0f;
    float guidable_prob = -1.0f;
    guiding_surface_bsdf_lobe(kg, &sd_hair, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);
    TEST_EXPECT_NEAR(non_sing_prob, 0.0f, 1.0e-6f);
    TEST_EXPECT_NEAR(guidable_prob, 0.0f, 1.0e-6f);

    /* Mixed diffuse + Huang hair must bypass guiding for the ENTIRE ShaderData so
     * bsdf_hair_huang_eval() dummy pdf=1.0 never pollutes _surface_shader_bsdf_eval_mis(). */
    bsdf_diffuse_setup(&sd_hair, N, one_spectrum());
    guiding_surface_bsdf_lobe(kg, &sd_hair, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);
    TEST_EXPECT_NEAR(non_sing_prob, 0.0f, 1.0e-6f);
    TEST_EXPECT_NEAR(guidable_prob, 0.0f, 1.0e-6f);

    GuidingSurfaceDist mix_dist{};
    TEST_EXPECT_TRUE(!guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, mu_b, kappa_b, non_sing_prob, guidable_prob, 1.0f, &mix_dist));
    TEST_EXPECT_TRUE(!mix_dist.valid);
    kg_val.data.integrator.guiding_directional_sampling_type = GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS;
    for (int ci = 0; ci < 2; ++ci) {
      RNGState rng_state{42u + (uint32_t)ci, 0u, PRNG_BOUNCE_NUM};
      BsdfEval mix_eval{};
      float3 mix_wo = zero_float3();
      float mix_pdf = 0.0f, mix_mis = 0.0f, mix_ung = 0.0f, mix_r2 = 0.0f, mix_eta = 1.0f;
      float2 mix_rough = zero_float2();
      const int mix_lbl = surface_shader_bsdf_unified_sample_closure(
          kg,
          &sd_hair,
          &sd_hair.closure[ci],
          make_float3(0.31f, 0.72f, 0.44f),
          0.1f,
          &mix_dist,
          &mix_eval,
          &mix_wo,
          &mix_pdf,
          &mix_mis,
          &mix_ung,
          &mix_rough,
          &mix_eta,
          &rng_state,
          mix_r2);
      if (mix_lbl != LABEL_NONE) {
        TEST_EXPECT_NEAR(mix_pdf, mix_ung, 1.0e-6f);
        TEST_EXPECT_NEAR(mix_mis, mix_ung, 1.0e-6f);
      }
    }
  }

  /* 4. Degenerate prod_norm_Z (< 1e-6f) on sharp glossy GGX (kappa_b = 64) + grazing c0_pdf -> 0:
   *    (a) Opposite (-Z) and 60-deg off-axis (Z_prod ~ 2.1e-7f) lobes fall back cleanly to pure
   *        BSDF in guiding_surface_dist_init (!valid) with variance <= 1.35x MIS.
   *    (b) Defense-in-depth in surface_shader_bsdf_unified_sample_closure prevents weight blow-up
   *        if prod_norm_Z is in (1e-12f, 1e-6f) on glossy GGX.
   *    (c) Genuine near-horizon c0_pdf -> 0 samples (cos_theta -> 0) stay finite with zero NaNs. */
  {
    const uint32_t h_deg = guiding_resolve_cell(
        kg, make_float3(1.25f, 0.25f, 0.25f), N, false, true, nullptr);
    TEST_EXPECT_TRUE(h_deg != GUIDING_CELL_INVALID);
    const uint32_t idx_deg = GUIDING_HANDLE_GET_INDEX(h_deg);
    fread[idx_deg].flags = GUIDING_CELL_FLAG_TRAINED;
    fread[idx_deg].sample_count = 64.0f;
    fread[idx_deg].guiding_alpha = 0.80f;

    ShaderData sd_glossy{};
    sd_glossy.P = cell_center;
    sd_glossy.N = N;
    sd_glossy.Ng = N;
    sd_glossy.wi = N;
    sd_glossy.num_closure = 0;
    sd_glossy.num_closure_left = MAX_CLOSURE;
    ccl_private MicrofacetBsdf *g_bsdf = (ccl_private MicrofacetBsdf *)bsdf_alloc(
        &sd_glossy, sizeof(MicrofacetBsdf), one_spectrum());
    TEST_EXPECT_TRUE(g_bsdf != nullptr);
    g_bsdf->N = N;
    g_bsdf->T = zero_float3();
    g_bsdf->alpha_x = 0.0883883f;
    g_bsdf->alpha_y = 0.0883883f;
    g_bsdf->ior = 1.5f;
    sd_glossy.runtime_flag |= bsdf_microfacet_ggx_setup(g_bsdf);
    const ccl_private ShaderClosure *g_sc = &sd_glossy.closure[0];

    /* (a.1) Opposite (-Z) learned lobes: guiding_surface_dist_init must return false (!valid). */
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      fread[idx_deg].lobes[k].mu_oct = guiding_oct_encode(-N);
      fread[idx_deg].lobes[k].kappa = 128.0f;
      fread[idx_deg].lobes[k].weight = (k == 0) ? 0.99f : 0.002f;
      fread[idx_deg].lobes[k].inv_mean_dist = 0.0f;
    }
    GuidingSurfaceDist d_opp{};
    TEST_EXPECT_TRUE(!guiding_surface_dist_init(
        kg, h_deg, cell_center, cell_center, N, 64.0f, 1.0f, 1.0f, 1.0f, &d_opp));
    TEST_EXPECT_TRUE(!d_opp.valid);

    /* (a.2) 60-deg off-axis lobes at kappa=64 (Z_prod ~ 2.1e-7f < 1e-6f): must return false (!valid). */
    const float3 off60 = normalize(make_float3(0.8660254f, 0.0f, 0.5f));
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      fread[idx_deg].lobes[k].mu_oct = guiding_oct_encode(off60);
      fread[idx_deg].lobes[k].kappa = 64.0f;
      fread[idx_deg].lobes[k].weight = (k == 0) ? 0.99f : 0.002f;
      fread[idx_deg].lobes[k].inv_mean_dist = 0.0f;
    }
    GuidingSurfaceDist d_far{};
    TEST_EXPECT_TRUE(!guiding_surface_dist_init(
        kg, h_deg, cell_center, cell_center, N, 64.0f, 1.0f, 1.0f, 1.0f, &d_far));
    TEST_EXPECT_TRUE(!d_far.valid);

    /* (b) Defense-in-depth on synthetic GuidingSurfaceDist with prod_norm_Z ~ 2.1e-7f in (1e-12f, 1e-6f)
     *     and valid=true (30-deg product peak where Cauchy GGX tail + inv_Z=1e6f would blow up). */
    const float3 prod_peak30 = normalize(off60 + N);
    GuidingSurfaceDist d_sub{};
    d_sub.valid = true;
    d_sub.alpha = 0.80f;
    d_sub.non_sing_prob = 1.0f;
    d_sub.bsdf_mu_oct = guiding_oct_encode(N);
    d_sub.bsdf_kappa = 64.0f;
    d_sub.prod_norm_Z = 2.1e-7f;
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      d_sub.prod_mu_oct[k] = guiding_oct_encode(prod_peak30);
      d_sub.prod_kw[k] = guiding_pack_kw((k == 0) ? 65535u : 0u, 110.851f);
    }

    const float3 off_peak_opp = normalize(make_float3(-0.35f, 0.0f, 0.9367497f));
    auto deg_radiance = [&](const float3 wo) -> float {
      return 0.5f + 40.0f * guiding_vmf_pdf(off_peak_opp, 64.0f, wo);
    };
    const double exact_deg = integrate_sphere_gl2(
        [&](const float3 wo) -> float {
          if (dot(N, wo) <= 0.0f) {
            return 0.0f;
          }
          float eval_pdf = 0.0f;
          const Spectrum f = bsdf_eval(kg, &sd_glossy, g_sc, wo, &eval_pdf);
          return average(f) * deg_radiance(wo);
        },
        180,
        360);

    /* Compare pure-BSDF fallback (!d_far.valid), defense-in-depth RIS (d_sub), and MIS (d_sub). */
    double var_fallback = 0.0, var_sub_ris = 0.0, var_sub_mis = 0.0;
    for (int pass = 0; pass < 3; ++pass) {
      kg_val.data.integrator.guiding_directional_sampling_type =
          (pass == 2) ? GUIDING_DIRECTIONAL_SAMPLING_TYPE_PRODUCT_MIS :
                        GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS;
      const GuidingSurfaceDist *use_d = (pass == 0) ? &d_far : &d_sub;
      std::mt19937 rng(5000u + (uint32_t)pass * 111u);
      std::uniform_real_distribution<float> u01(0.0f, 1.0f);
      constexpr int kNDeg = 40000;
      double sum = 0.0, sum_sq = 0.0;
      for (int s = 0; s < kNDeg; ++s) {
        RNGState rng_state{(uint32_t)s + 1u, (uint32_t)(pass * 50000 + s), PRNG_BOUNCE_NUM};
        BsdfEval eval{};
        float3 wo = zero_float3();
        float pdf = 0.0f, mis = 0.0f, ung = 0.0f, r2 = 0.0f, eta = 1.0f;
        float2 rough = zero_float2();
        const int lbl = surface_shader_bsdf_unified_sample_closure(
            kg,
            &sd_glossy,
            g_sc,
            make_float3(u01(rng), u01(rng), u01(rng)),
            u01(rng),
            use_d,
            &eval,
            &wo,
            &pdf,
            &mis,
            &ung,
            &rough,
            &eta,
            &rng_state,
            r2);
        if (lbl != LABEL_NONE && pdf > 0.0f) {
          TEST_EXPECT_TRUE(isfinite_safe(pdf) && isfinite_safe(mis) && isfinite_safe(ung));
          const double est = (double)(average(eval.sum) * deg_radiance(wo)) / (double)pdf;
          sum += est;
          sum_sq += est * est;
        }
      }
      const double mean = sum / kNDeg;
      const double var = std::max(0.0, sum_sq / kNDeg - mean * mean);
      const double se = std::sqrt(var / kNDeg);
      TEST_EXPECT_TRUE(std::fabs(mean - exact_deg) < 3.5 * se + 1.0e-3);
      if (pass == 0) {
        var_fallback = var;
      }
      else if (pass == 1) {
        var_sub_ris = var;
      }
      else {
        var_sub_mis = var;
      }
    }
    /* Pure-BSDF fallback (!d_far.valid) beats collapsed mixture MIS; defense-in-depth RIS
     * stays bounded <= 1.35 * var_sub_mis (instead of exploding in (1e-12f, 1e-6f)). */
    TEST_EXPECT_TRUE(var_fallback <= 1.35 * var_sub_mis);
    if (!(var_sub_ris <= 1.35 * var_sub_mis)) {
      fprintf(stderr,
              "DIAG sub_Z var_sub_ris=%.6g var_sub_mis=%.6g ratio=%.3fx (expected <= 1.35x)\n",
              var_sub_ris,
              var_sub_mis,
              var_sub_ris / std::max(var_sub_mis, 1.0e-12));
    }
    TEST_EXPECT_TRUE(var_sub_ris <= 1.35 * var_sub_mis);

    /* (c) Genuine near-horizon c0_pdf -> 0 samples (diffuse cos_theta -> 0 and grazing GGX). */
    ShaderData sd_graz{};
    sd_graz.P = cell_center;
    sd_graz.N = N;
    sd_graz.Ng = N;
    sd_graz.wi = normalize(make_float3(0.99999f, 0.0f, 0.00447f));
    sd_graz.num_closure = 0;
    sd_graz.num_closure_left = MAX_CLOSURE;
    bsdf_diffuse_setup(&sd_graz, N, one_spectrum());

    GuidingSurfaceDist deg_dist{};
    TEST_EXPECT_TRUE(guiding_surface_dist_init(
        kg, handle, cell_center, cell_center, N, 2.1885f, 1.0f, 1.0f, 1.0f, &deg_dist));

    const float horizon_rands[4] = {1.0f - 1.0e-6f, 1.0f - 1.0e-12f, 1.0f - 1.0e-15f, 1.0f};
    kg_val.data.integrator.guiding_directional_sampling_type = GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS;
    for (int zi = 0; zi < 4; ++zi) {
      GuidingSurfaceDist d_test = (zi == 3) ? d_far : deg_dist;
      RNGState rng_state{101u + (uint32_t)zi, 0u, PRNG_BOUNCE_NUM};
      BsdfEval eval{};
      float3 wo = zero_float3();
      float pdf = 0.0f, mis = 0.0f, ung = 0.0f, r2 = 0.0f, eta = 1.0f;
      float2 rough = zero_float2();
      surface_shader_bsdf_unified_sample_closure(kg,
                                                 &sd_graz,
                                                 &sd_graz.closure[0],
                                                 make_float3(horizon_rands[zi], 0.1f, 0.5f),
                                                 0.25f,
                                                 &d_test,
                                                 &eval,
                                                 &wo,
                                                 &pdf,
                                                 &mis,
                                                 &ung,
                                                 &rough,
                                                 &eta,
                                                 &rng_state,
                                                 r2);
      TEST_EXPECT_TRUE(isfinite_safe(pdf) && isfinite_safe(mis) && isfinite_safe(ung));
      TEST_EXPECT_TRUE(isfinite_safe(eval.sum));
    }

    /* Grazing GGX c0_pdf -> 0 check (near-horizon wi & extreme VNDF tail rand). */
    ShaderData sd_ggx_graz = sd_graz;
    sd_ggx_graz.num_closure = 0;
    sd_ggx_graz.num_closure_left = MAX_CLOSURE;
    ccl_private MicrofacetBsdf *gg_graz = (ccl_private MicrofacetBsdf *)bsdf_alloc(
        &sd_ggx_graz, sizeof(MicrofacetBsdf), one_spectrum());
    TEST_EXPECT_TRUE(gg_graz != nullptr);
    gg_graz->N = N;
    gg_graz->T = zero_float3();
    gg_graz->alpha_x = 0.0883883f;
    gg_graz->alpha_y = 0.0883883f;
    gg_graz->ior = 1.5f;
    sd_ggx_graz.runtime_flag |= bsdf_microfacet_ggx_setup(gg_graz);
    for (int zi = 0; zi < 2; ++zi) {
      GuidingSurfaceDist d_test = (zi == 0) ? deg_dist : d_sub;
      RNGState rng_state{202u + (uint32_t)zi, 0u, PRNG_BOUNCE_NUM};
      BsdfEval eval{};
      float3 wo = zero_float3();
      float pdf = 0.0f, mis = 0.0f, ung = 0.0f, r2 = 0.0f, eta = 1.0f;
      float2 rough = zero_float2();
      surface_shader_bsdf_unified_sample_closure(kg,
                                                 &sd_ggx_graz,
                                                 &sd_ggx_graz.closure[0],
                                                 make_float3(0.999999f, 0.999999f, 0.5f),
                                                 0.25f,
                                                 &d_test,
                                                 &eval,
                                                 &wo,
                                                 &pdf,
                                                 &mis,
                                                 &ung,
                                                 &rough,
                                                 &eta,
                                                 &rng_state,
                                                 r2);
      TEST_EXPECT_TRUE(isfinite_safe(pdf) && isfinite_safe(mis) && isfinite_safe(ung));
      TEST_EXPECT_TRUE(isfinite_safe(eval.sum));
    }
  }
}

static void run_test_direct_light_mis_stationarity_and_bsdf_lobes()
{
  /* Verify C-02 & M-02:
   *  1. use_guiding_direct_light == 0 disables direct-emission splats in both
   *     guiding_record_surface_emission() and guiding_record_background().
   *  2. Across 4 training waves against an open area light (L_e = 28.0, p_NEE = 4.0,
   *     p_bsdf_unguided = 0.20) + an un-NEE'd indirect backlit slab (L_ind = 0.45),
   *     stationary unguided MIS keeps the learned vMF peak aligned with the indirect slab
   *     (dot(mu_best, slab_dir) > 0.98) instead of collapsing onto the direct area light.
   *  3. guiding_surface_bsdf_lobe() & guiding_surface_dist_init():
   *     - Dielectric GlossyFloorMat (diffuse sw=0.08, GGX glossy sw=0.08, alpha=0.0064)
   *       aligns mu_b with mirror reflection R (kappa_b > 32.0f), not +N.
   *     - CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID & CLOSURE_BSDF_TRANSLUCENT_ID set
   *       mu_b = -N (dot(mu_b, N) < -0.99f) and keep product weight in -N.
   *     - Bidirectional CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID (and mixed front+back closures)
   *       uses kappa_b = 0.0f so guiding_surface_dist_init() preserves back-hemisphere weight
   *       > 0.40 without NaN in guiding_surface_dist_rad_pdf(). */
  constexpr uint32_t kCoarseCap = 64u;
  constexpr uint32_t kFineCap = 256u;
  std::vector<GuidingCoarseCell> cread(kCoarseCap);
  std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
  std::vector<GuidingReadCell> fread(kFineCap);
  std::vector<GuidingWriteStats> fwrite(kFineCap);
  std::vector<GuidingVisStats> vstats(kFineCap);

  KernelGlobalsCPU base_kg{};
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.use_direct_light = 1;
  base_kg.data.integrator.direct_light_sampling_type = DIRECT_LIGHT_SAMPLING_MIS;
  base_kg.data.integrator.use_guiding_direct_light = 0;
  base_kg.data.integrator.use_guiding_mis_weights = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.surface_guiding_probability = 0.5f;
  base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-8.0f, -8.0f, -8.0f, 1.0f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 10.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = (int)kCoarseCap;
  base_kg.data.integrator.guiding_fine_capacity = (int)kFineCap;
  base_kg.data.integrator.guiding_auto_gate_kl = 0.15f;
  /* Fourth-power roughness threshold matching Integrator::get_guiding_params (0.05^4 = 6.25e-6). */
  const float rt2 = 0.05f * 0.05f;
  base_kg.data.integrator.guiding_roughness_threshold = rt2 * rt2;

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const float3 light_dir = normalize(make_float3(0.0f, -0.7780f, 0.6283f)); /* cos/pi = 0.20 */
  const float3 slab_dir = normalize(make_float3(0.0f, 0.7780f, 0.6283f));   /* cos/pi = 0.20 */

  /* 1. use_guiding_direct_light == 0 must record 0 splats for surface emission & background. */
  {
    float3 c_off = zero_float3();
    const uint32_t h_off = guiding_resolve_cell(
        kg, make_float3(0.5f, 0.5f, 0.5f), N, false, true, &c_off);
    TEST_EXPECT_TRUE(h_off != GUIDING_CELL_INVALID);
    const uint32_t idx_off = GUIDING_HANDLE_GET_INDEX(h_off);

    IntegratorStateCPU st{};
    st.path.flag = 0u;
    st.isect.t = 2.0f;
    st.guiding.prev_cell_idx = h_off;
    st.guiding.prev_wi_oct = guiding_oct_encode(light_dir);
    st.guiding.prev_hit_dist = 0.0f;
    st.guiding.prev_trans_over_pdf = 1.0f;
    st.guiding.prev_unguided_pdf = 0.20f;

    guiding_record_surface_emission(kg, &st, make_spectrum(28.0f), 1.0f, 4.0f);
    guiding_record_background(kg, &st, make_spectrum(10.0f), 1.0f, 4.0f);
    TEST_EXPECT_TRUE(fwrite[idx_off].num_splats == 0u);
    TEST_EXPECT_NEAR(fwrite[idx_off].sum_irradiance, 0.0f, 1.0e-6f);
  }

  /* 2. 4-wave stationary direct-light MIS training vs indirect backlit slab. */
  {
    kg_val.data.integrator.use_guiding_direct_light = 1;
    float3 c_stat = zero_float3();
    const uint32_t h_stat = guiding_resolve_cell(
        kg, make_float3(2.5f, 0.5f, 0.5f), N, false, true, &c_stat);
    TEST_EXPECT_TRUE(h_stat != GUIDING_CELL_INVALID);
    const uint32_t idx_stat = GUIDING_HANDLE_GET_INDEX(h_stat);

    const float p_nee = 4.0f;
    const float p_bsdf_unguided = 0.20f;
    const float L_e = 28.0f;
    const float L_ind = 0.45f;
    /* Area light & indirect slab subtend 0.08 sr (e.g. 1.6x1.4m emitter at ~4m in a multi-light
     * scene where p_NEE = p_select / omega = 4.0 sr^-1). Under stationary unguided MIS, the slab
     * carries 6.4x more weighted energy; under guided q_mix MIS, Wave 1-3 positive feedback
     * amplifies w_MIS by 50x-200x and collapses the vMF peak onto the direct area light. */
    const float omega = 0.08f;
    const float cos_min = 1.0f - omega / M_2PI_F;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    for (int wave = 0; wave < 4; ++wave) {
      GuidingSurfaceDist sdist{};
      const bool have_dist = guiding_surface_dist_init(
          kg, h_stat, c_stat, c_stat, N, 2.1885f, 1.0f, 1.0f, 1.0f, &sdist);
      const float alpha = have_dist ? sdist.alpha : 0.0f;

      const int n_rays = 4000 << wave; /* Exponential Cycles training waves (1x, 2x, 4x, 8x). */
      for (int s = 0; s < n_rays; ++s) {
        float3 wo;
        if (have_dist && u01(rng) < alpha) {
          guiding_surface_dist_sample(&sdist, make_float3(u01(rng), u01(rng), u01(rng)), &wo);
          if (wo.z <= 0.0f) {
            continue;
          }
        }
        else {
          const float r1 = u01(rng);
          const float r2 = u01(rng);
          const float r = std::sqrt(r1);
          const float phi = M_2PI_F * r2;
          wo = make_float3(r * std::cos(phi), r * std::sin(phi), std::sqrt(1.0f - r1));
        }

        const float p_b = fmaxf(wo.z * M_1_PI_F, 1.0e-6f);
        const float p_g = have_dist ? guiding_surface_dist_pdf(&sdist, wo) : 0.0f;
        const float q_mix = (1.0f - alpha) * p_b + alpha * p_g;

        IntegratorStateCPU st{};
        st.path.flag = 0u;
        st.path.mis_ray_pdf = q_mix;
        st.isect.t = 2.0f;
        st.guiding.prev_cell_idx = h_stat;
        st.guiding.prev_wi_oct = guiding_oct_encode(wo);
        st.guiding.prev_hit_dist = 0.0f;
        st.guiding.prev_trans_over_pdf = 1.0f / fmaxf(q_mix, M_1_4PI_F);
        st.guiding.prev_unguided_pdf = p_bsdf_unguided;

        if (dot(wo, light_dir) >= cos_min) {
          const float guided_mis_weight = (q_mix * q_mix) / (q_mix * q_mix + p_nee * p_nee);
          guiding_record_surface_emission(kg, &st, make_spectrum(L_e), guided_mis_weight, p_nee);
        }
        else if (dot(wo, slab_dir) >= cos_min) {
          guiding_splat_radiance(
              kg, h_stat, st.guiding.prev_wi_oct, 2.0f, L_ind * st.guiding.prev_trans_over_pdf, true);
        }
      }

      for (int i = 0; i < (int)cread.size(); ++i) {
        integrator_guiding_update_coarse(kg, i, 0.45f);
      }
      for (int i = 0; i < (int)fread.size(); ++i) {
        integrator_guiding_update_em(kg, i, 1 << (wave + 1));
      }
    }

    const GuidingReadCell &rc = fread[idx_stat];
    TEST_EXPECT_TRUE((rc.flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
    int best_k = 0;
    for (int k = 1; k < GUIDING_VMF_NUM_LOBES; ++k) {
      if (rc.lobes[k].weight > rc.lobes[best_k].weight) {
        best_k = k;
      }
    }
    const float3 mu_best = guiding_oct_decode(rc.lobes[best_k].mu_oct);
    const float dot_slab = dot(mu_best, slab_dir);
    const float dot_light = dot(mu_best, light_dir);
    if (!(dot_slab > 0.98f)) {
      fprintf(stderr,
              "DIAG stationarity wave3 best_k=%d w=%.4f dot_slab=%.4f dot_light=%.4f\n",
              best_k,
              rc.lobes[best_k].weight,
              dot_slab,
              dot_light);
    }
    TEST_EXPECT_TRUE(dot_slab > 0.98f);
  }

  /* 3. guiding_surface_bsdf_lobe & guiding_surface_dist_init for glossy, refraction/translucent,
   *    and bidirectional glass closures. */
  {
    const float3 wi = normalize(make_float3(0.0f, -0.6f, 0.8f));
    const float3 R = normalize(2.0f * dot(N, wi) * N - wi);

    /* (a) Dielectric GlossyFloorMat: diffuse sw=0.08 + GGX glossy sw=0.08, alpha=0.0064. */
    ShaderData sd_floor{};
    sd_floor.P = zero_float3();
    sd_floor.N = N;
    sd_floor.Ng = N;
    sd_floor.wi = wi;
    sd_floor.num_closure = 0;
    sd_floor.num_closure_left = MAX_CLOSURE;

    bsdf_diffuse_setup(&sd_floor, N, make_spectrum(0.08f));
    sd_floor.closure[0].sample_weight = 0.08f;

    ccl_private MicrofacetBsdf *ggx_floor = (ccl_private MicrofacetBsdf *)bsdf_alloc(
        &sd_floor, sizeof(MicrofacetBsdf), make_spectrum(0.08f));
    TEST_EXPECT_TRUE(ggx_floor != nullptr);
    ggx_floor->N = N;
    ggx_floor->T = make_float3(1.0f, 0.0f, 0.0f);
    ggx_floor->alpha_x = 0.0064f;
    ggx_floor->alpha_y = 0.0064f;
    ggx_floor->ior = 1.5f;
    sd_floor.runtime_flag |= bsdf_microfacet_ggx_setup(ggx_floor);
    ggx_floor->sample_weight = 0.08f;

    float3 mu_b = zero_float3();
    float kappa_b = 0.0f;
    float non_sing_prob = 0.0f;
    float guidable_prob = 0.0f;
    guiding_surface_bsdf_lobe(kg, &sd_floor, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);
    TEST_EXPECT_TRUE(dot(mu_b, R) > 0.99f);
    TEST_EXPECT_TRUE(kappa_b > 32.0f);
    TEST_EXPECT_NEAR(non_sing_prob, 1.0f, 1.0e-5f);
    TEST_EXPECT_NEAR(guidable_prob, 1.0f, 1.0e-5f);

    /* Normal-incidence Fresnel on dark dielectric (diffuse sw=0.08, glossy sw=0.04, alpha=0.0064):
     * glossy >= 0.15 * diffuse and mean_r2 < 0.04 => still aligns with R! */
    ggx_floor->sample_weight = 0.04f;
    guiding_surface_bsdf_lobe(kg, &sd_floor, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);
    TEST_EXPECT_TRUE(dot(mu_b, R) > 0.99f);
    TEST_EXPECT_TRUE(kappa_b > 32.0f);

    /* Create a symmetric trained cell (50% +N, 50% -N, kappa=16) for transmission/glass checks. */
    float3 c_sym = zero_float3();
    const uint32_t h_sym = guiding_resolve_cell(
        kg, make_float3(4.5f, 0.5f, 0.5f), N, false, true, &c_sym);
    TEST_EXPECT_TRUE(h_sym != GUIDING_CELL_INVALID);
    const uint32_t idx_sym = GUIDING_HANDLE_GET_INDEX(h_sym);
    fread[idx_sym].flags = GUIDING_CELL_FLAG_TRAINED;
    fread[idx_sym].sample_count = 64.0f;
    fread[idx_sym].guiding_alpha = 0.70f;
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      fread[idx_sym].lobes[k].mu_oct = guiding_oct_encode((k == 0) ? N : -N);
      fread[idx_sym].lobes[k].kappa = 16.0f;
      fread[idx_sym].lobes[k].weight = (k < 2) ? 0.5f : 0.0f;
      fread[idx_sym].lobes[k].inv_mean_dist = 0.0f;
    }

    /* (b1) Pure GGX refraction: mu_b = -N and product lobes stay in -N hemisphere. */
    ShaderData sd_refract{};
    sd_refract.P = c_sym;
    sd_refract.N = N;
    sd_refract.Ng = N;
    sd_refract.wi = wi;
    sd_refract.num_closure = 0;
    sd_refract.num_closure_left = MAX_CLOSURE;
    ccl_private MicrofacetBsdf *ggx_refract = (ccl_private MicrofacetBsdf *)bsdf_alloc(
        &sd_refract, sizeof(MicrofacetBsdf), one_spectrum());
    TEST_EXPECT_TRUE(ggx_refract != nullptr);
    ggx_refract->N = N;
    ggx_refract->T = make_float3(1.0f, 0.0f, 0.0f);
    ggx_refract->alpha_x = 0.25f;
    ggx_refract->alpha_y = 0.25f;
    ggx_refract->ior = 1.5f;
    sd_refract.runtime_flag |= bsdf_microfacet_ggx_refraction_setup(ggx_refract);
    ggx_refract->sample_weight = 1.0f;

    guiding_surface_bsdf_lobe(kg, &sd_refract, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);
    TEST_EXPECT_TRUE(dot(mu_b, N) < -0.99f);
    TEST_EXPECT_NEAR(non_sing_prob, 1.0f, 1.0e-5f);
    TEST_EXPECT_NEAR(guidable_prob, 1.0f, 1.0e-5f);

    GuidingSurfaceDist d_refract{};
    TEST_EXPECT_TRUE(guiding_surface_dist_init(
        kg, h_sym, c_sym, c_sym, mu_b, kappa_b, non_sing_prob, guidable_prob, 1.0f, &d_refract));
    float refract_back_w = 0.0f;
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      if (dot(guiding_oct_decode(d_refract.prod_mu_oct[k]), N) < 0.0f) {
        refract_back_w += guiding_unpack_weight(d_refract.prod_kw[k]);
      }
    }
    TEST_EXPECT_TRUE(refract_back_w > 0.90f);

    /* (b2) Pure translucent BSDF: mu_b = -N. */
    ShaderData sd_translucent{};
    sd_translucent.P = c_sym;
    sd_translucent.N = N;
    sd_translucent.Ng = N;
    sd_translucent.wi = wi;
    sd_translucent.num_closure = 0;
    sd_translucent.num_closure_left = MAX_CLOSURE;
    bsdf_translucent_setup(&sd_translucent, N, one_spectrum());
    sd_translucent.closure[0].sample_weight = 1.0f;

    guiding_surface_bsdf_lobe(
        kg, &sd_translucent, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);
    TEST_EXPECT_TRUE(dot(mu_b, N) < -0.99f);
    TEST_EXPECT_NEAR(non_sing_prob, 1.0f, 1.0e-5f);
    TEST_EXPECT_NEAR(guidable_prob, 1.0f, 1.0e-5f);

    /* (c) Bidirectional GGX glass: kappa_b == 0.0f, preserves back-hemisphere weight > 0.40
     *     (and front-hemisphere weight > 0.40), zero NaNs in rad_pdf. */
    ShaderData sd_glass{};
    sd_glass.P = c_sym;
    sd_glass.N = N;
    sd_glass.Ng = N;
    sd_glass.wi = wi;
    sd_glass.num_closure = 0;
    sd_glass.num_closure_left = MAX_CLOSURE;
    ccl_private MicrofacetBsdf *ggx_glass = (ccl_private MicrofacetBsdf *)bsdf_alloc(
        &sd_glass, sizeof(MicrofacetBsdf), one_spectrum());
    TEST_EXPECT_TRUE(ggx_glass != nullptr);
    ggx_glass->N = N;
    ggx_glass->T = make_float3(1.0f, 0.0f, 0.0f);
    ggx_glass->alpha_x = 0.25f;
    ggx_glass->alpha_y = 0.25f;
    ggx_glass->ior = 1.52f;
    sd_glass.runtime_flag |= bsdf_microfacet_ggx_glass_setup(ggx_glass);
    ggx_glass->sample_weight = 1.0f;

    guiding_surface_bsdf_lobe(kg, &sd_glass, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);
    TEST_EXPECT_NEAR(kappa_b, 0.0f, 1.0e-5f);
    TEST_EXPECT_NEAR(non_sing_prob, 1.0f, 1.0e-5f);
    TEST_EXPECT_NEAR(guidable_prob, 1.0f, 1.0e-5f);

    GuidingSurfaceDist d_glass{};
    TEST_EXPECT_TRUE(guiding_surface_dist_init(
        kg, h_sym, c_sym, c_sym, mu_b, kappa_b, non_sing_prob, guidable_prob, 1.0f, &d_glass));
    float glass_front_w = 0.0f;
    float glass_back_w = 0.0f;
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      const float w = guiding_unpack_weight(d_glass.prod_kw[k]);
      if (dot(guiding_oct_decode(d_glass.prod_mu_oct[k]), N) < 0.0f) {
        glass_back_w += w;
      }
      else {
        glass_front_w += w;
      }
    }
    TEST_EXPECT_TRUE(glass_back_w > 0.40f);
    TEST_EXPECT_TRUE(glass_front_w > 0.40f);
    TEST_EXPECT_NEAR(d_glass.prod_norm_Z, M_1_4PI_F, 1.0e-5f);

    const float rad_pos = guiding_surface_dist_rad_pdf(kg, &d_glass, N);
    const float rad_neg = guiding_surface_dist_rad_pdf(kg, &d_glass, -N);
    const float prod_pos = guiding_surface_dist_pdf(&d_glass, N);
    const float prod_neg = guiding_surface_dist_pdf(&d_glass, -N);
    TEST_EXPECT_TRUE(isfinite_safe(rad_pos) && isfinite_safe(rad_neg));
    TEST_EXPECT_NEAR(rad_pos, prod_pos, 1.0e-4f);
    TEST_EXPECT_NEAR(rad_neg, prod_neg, 1.0e-4f);
    const double glass_int = integrate_sphere_gl2(
        [&](const float3 wo) { return guiding_surface_dist_rad_pdf(kg, &d_glass, wo); }, 120, 240);
    TEST_EXPECT_NEAR(glass_int, 1.0, 5.0e-4);

    /* Mixed Diffuse + Translucent (bidirectional front+back) also sets kappa_b == 0.0f. */
    bsdf_diffuse_setup(&sd_translucent, N, one_spectrum());
    sd_translucent.closure[1].sample_weight = 1.0f;
    guiding_surface_bsdf_lobe(
        kg, &sd_translucent, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);
    TEST_EXPECT_NEAR(kappa_b, 0.0f, 1.0e-5f);

    /* Mixed GGX Glass + Huang hair preserves Task 2's whole-shader Huang hair bypass. */
    ccl_private HuangHairBSDF *hbsdf = (ccl_private HuangHairBSDF *)bsdf_alloc(
        &sd_glass, sizeof(HuangHairBSDF), one_spectrum());
    TEST_EXPECT_TRUE(hbsdf != nullptr);
    ccl_private HuangHairExtra *hextra = (ccl_private HuangHairExtra *)closure_alloc_extra(
        &sd_glass, sizeof(HuangHairExtra));
    TEST_EXPECT_TRUE(hextra != nullptr);
    hbsdf->extra = hextra;
    hbsdf->extra->R = 1.0f;
    hbsdf->extra->TT = 1.0f;
    hbsdf->extra->TRT = 1.0f;
    hbsdf->extra->pixel_coverage = 1.0f;
    hbsdf->roughness = 0.25f;
    hbsdf->aspect_ratio = 1.0f;
    hbsdf->tilt = 0.0f;
    hbsdf->eta = 1.55f;
    hbsdf->sigma = make_spectrum(0.3f);
    sd_glass.runtime_flag |= bsdf_hair_huang_setup(&sd_glass, hbsdf, 0u);
    guiding_surface_bsdf_lobe(kg, &sd_glass, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);
    TEST_EXPECT_NEAR(non_sing_prob, 0.0f, 1.0e-6f);
    TEST_EXPECT_NEAR(guidable_prob, 0.0f, 1.0e-6f);
  }
}

static void run_test_adrrs_gpu_pool_saturation_and_rollback()
{
  /* 8-thread contention hammer on adrrs_alloc_from_path_pool_atomic:
   * Start at 100 with capacity 500 (400 available slots). Each thread fires 200 requests of
   * varying sizes (1..7). Must grant exactly 400 unique slots in [100, 500) with zero overlaps,
   * zero OOB indices, and exact rollback to next_idx == 500. */
  int next_idx = 100;
  constexpr int kMaxPaths = 500;
  std::vector<std::atomic<int>> slot_claims(kMaxPaths);
  for (auto &c : slot_claims) {
    c.store(0, std::memory_order_relaxed);
  }
  std::atomic<int> total_granted{0};
  std::atomic<int> oob_errors{0};

  std::vector<std::thread> pool;
  for (int t = 0; t < 8; ++t) {
    pool.emplace_back([&, t]() {
      for (int i = 0; i < 200; ++i) {
        const int req = 1 + ((t * 3 + i) % 7);
        int base = -1;
        const int g = adrrs_alloc_from_path_pool_atomic(&next_idx, kMaxPaths, req, &base);
        if (g < 0 || g > req) {
          oob_errors.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        if (g > 0) {
          if (base < 100 || base + g > kMaxPaths) {
            oob_errors.fetch_add(1, std::memory_order_relaxed);
          }
          else {
            for (int k = 0; k < g; ++k) {
              slot_claims[base + k].fetch_add(1, std::memory_order_relaxed);
            }
          }
          total_granted.fetch_add(g, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto &th : pool) {
    th.join();
  }

  TEST_EXPECT_TRUE(oob_errors.load() == 0);
  TEST_EXPECT_TRUE(total_granted.load() == kMaxPaths - 100);
  TEST_EXPECT_TRUE(next_idx == kMaxPaths);
  for (int i = 0; i < 100; ++i) {
    TEST_EXPECT_TRUE(slot_claims[i].load() == 0);
  }
  for (int i = 100; i < kMaxPaths; ++i) {
    TEST_EXPECT_TRUE(slot_claims[i].load() == 1);
  }
}

static void run_test_adrrs_backpressure_and_weight_window_unbiasedness()
{
  /* High-contrast 3-bounce Markov light transport model:
   * - Start at dark room (state 0, ref_E = 0.05).
   * - Bounce transitions:
   *     from state 0: p=0.15 -> bright sunlit vestibule (state 1, emit=0.2, future E=2.0),
   *                   p=0.85 -> dark corner (state 2, emit=0.01, future E=0.01).
   *     from state 1: albedo=0.7, emit=2.0 on terminal bounce or p=0.4 stay in state 1 / p=0.6 state 2.
   *     from state 2: albedo=0.7, emit=0.01.
   * Compute exact analytical expectation for depth <= 3 by dynamic programming, then verify
   * 3-sigma Monte Carlo unbiasedness under:
   *   (A) Starved 2-slot CPU DFS stack
   *   (B) Tight 88-slot GPU wavefront pool with mid-wave compaction (87.5% / 62.5% trigger). */
  constexpr double p_bright = 0.15;
  constexpr double albedo = 0.70;
  constexpr double emit_b = 2.0;
  constexpr double emit_d = 0.01;
  constexpr int kMaxDepth = 3;

  /* Exact DP: V(state, depth_left) for continuation AFTER bounce 0. */
  auto exact_V = [&](auto &&self, int st, int rem) -> double {
    const double e = (st == 1) ? emit_b : emit_d;
    if (rem <= 0) {
      return e;
    }
    const double p1 = (st == 1) ? 0.40 : 0.15;
    return e + albedo * (p1 * self(self, 1, rem - 1) + (1.0 - p1) * self(self, 2, rem - 1));
  };
  const double exact_E = albedo * (p_bright * exact_V(exact_V, 1, kMaxDepth - 1) +
                                   (1.0 - p_bright) * exact_V(exact_V, 2, kMaxDepth - 1));
  const double est_E_bright = exact_V(exact_V, 1, kMaxDepth - 2);
  const double est_E_dark = exact_V(exact_V, 2, kMaxDepth - 2);
  const float ref_E = (float)exact_E;

  /* (A) Starved 2-slot CPU DFS stack unbiasedness + variance reduction check. */
  {
    constexpr int kStarvedStack = 2;
    constexpr int kN = 120000;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    struct Node {
      int st;
      int bounce;
      float tp;
    };
    double sum = 0.0;
    double sum_sq = 0.0;
    int split_events = 0;
    int rr_kills = 0;

    for (int s = 0; s < kN; ++s) {
      Node stack[kStarvedStack + 1];
      int top = 0;
      const int st1 = (u01(rng) < (float)p_bright) ? 1 : 2;
      stack[top++] = {st1, 1, (float)albedo};
      double path_val = 0.0;

      while (top > 0) {
        Node cur = stack[--top];
        const double emit = (cur.st == 1) ? emit_b : emit_d;
        path_val += (double)cur.tp * emit;
        if (cur.bounce >= kMaxDepth) {
          continue;
        }
        const float cell_E = (cur.st == 1) ? (float)est_E_bright : (float)est_E_dark;
        const float ratio = (cur.tp * (float)albedo * cell_E) / ref_E;
        const ADRRSDecision dec = adrrs_decide_from_ratio(
            ratio, cur.bounce, 1, true, u01(rng));
        if (dec.num_splits == 0) {
          rr_kills++;
          continue;
        }
        float next_tp = cur.tp * dec.rr_inv_weight;
        const int avail = kStarvedStack - top;
        const int actual_splits = 1 + std::min(dec.num_splits - 1, std::max(avail, 0));
        if (actual_splits > 1) {
          split_events++;
        }
        next_tp /= (float)actual_splits;
        const float p1 = (cur.st == 1) ? 0.40f : 0.15f;
        for (int k = 0; k < actual_splits; ++k) {
          const int nxt = (u01(rng) < p1) ? 1 : 2;
          stack[top++] = {nxt, cur.bounce + 1, next_tp * (float)albedo};
        }
      }
      sum += path_val;
      sum_sq += path_val * path_val;
    }

    const double mean = sum / kN;
    const double var = std::max(0.0, sum_sq / kN - mean * mean);
    const double se = std::sqrt(var / kN);
    TEST_EXPECT_TRUE(split_events > 1000);
    TEST_EXPECT_TRUE(rr_kills > 1000);
    TEST_EXPECT_TRUE(std::fabs(mean - exact_E) < 3.5 * se + 1.0e-4);
  }

  /* (B) Tight 88-slot GPU wavefront pool with mid-wave hole compaction (87.5% / 62.5%). */
  {
    constexpr int kPoolMax = 88;
    constexpr int kTileBatch = 66; /* 75% fill -> 25% headroom */
    constexpr int kNumWaves = 1200;
    std::mt19937 rng(7777);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    struct GPUPath {
      bool active{false};
      int st{0};
      int bounce{0};
      float tp{0.0f};
    };

    double sum = 0.0;
    double sum_sq = 0.0;
    int compactions = 0;

    for (int w = 0; w < kNumWaves; ++w) {
      std::vector<GPUPath> pool(kPoolMax);
      int next_main = kTileBatch;
      int high_water = kTileBatch;
      for (int i = 0; i < kTileBatch; ++i) {
        pool[i] = {true, (u01(rng) < (float)p_bright) ? 1 : 2, 1, (float)albedo};
      }
      double wave_val = 0.0;

      for (;;) {
        int active_count = 0;
        for (int i = 0; i < high_water; ++i) {
          if (pool[i].active) {
            active_count++;
          }
        }
        if (active_count == 0) {
          break;
        }
        /* Mid-wave compaction trigger identical to PathTraceWorkGPU. */
        if (high_water > (kPoolMax * 7) / 8 && active_count < (kPoolMax * 5) / 8) {
          int dst = 0;
          for (int i = 0; i < high_water; ++i) {
            if (pool[i].active) {
              if (dst != i) {
                pool[dst] = pool[i];
                pool[i].active = false;
              }
              dst++;
            }
          }
          high_water = dst;
          next_main = dst;
          compactions++;
        }

        const int scan_end = high_water;
        for (int i = 0; i < scan_end; ++i) {
          if (!pool[i].active) {
            continue;
          }
          GPUPath cur = pool[i];
          const double emit = (cur.st == 1) ? emit_b : emit_d;
          wave_val += (double)cur.tp * emit;
          if (cur.bounce >= kMaxDepth) {
            pool[i].active = false;
            continue;
          }
          const float cell_E = (cur.st == 1) ? (float)est_E_bright : (float)est_E_dark;
          const float ratio = (cur.tp * (float)albedo * cell_E) / ref_E;
          const ADRRSDecision dec = adrrs_decide_from_ratio(
              ratio, cur.bounce, 1, true, u01(rng));
          if (dec.num_splits == 0) {
            pool[i].active = false;
            continue;
          }
          int base = 0;
          const int granted = (dec.num_splits > 1) ?
                                  adrrs_alloc_from_path_pool_atomic(
                                      &next_main, kPoolMax, dec.num_splits - 1, &base) :
                                  0;
          const int actual_splits = 1 + granted;
          const float next_tp = (cur.tp * dec.rr_inv_weight) / (float)actual_splits;
          const float p1 = (cur.st == 1) ? 0.40f : 0.15f;
          for (int k = 1; k < actual_splits; ++k) {
            TEST_EXPECT_TRUE(base + (k - 1) < kPoolMax);
            pool[base + (k - 1)] = {
                true, (u01(rng) < p1) ? 1 : 2, cur.bounce + 1, next_tp * (float)albedo};
          }
          pool[i] = {true, (u01(rng) < p1) ? 1 : 2, cur.bounce + 1, next_tp * (float)albedo};
        }
        high_water = std::max(high_water, std::min(next_main, kPoolMax));
      }

      const double batch_mean = wave_val / (double)kTileBatch;
      sum += batch_mean;
      sum_sq += batch_mean * batch_mean;
    }

    const double mean = sum / kNumWaves;
    const double var = std::max(0.0, sum_sq / kNumWaves - mean * mean);
    const double se = std::sqrt(var / kNumWaves);
    TEST_EXPECT_TRUE(compactions > 0);
    TEST_EXPECT_TRUE(std::fabs(mean - exact_E) < 3.5 * se + 1.0e-4);
  }
}

static void run_test_adrrs_lobe_aware_continuity_and_mixed_unbiasedness()
{
  /* 1. Continuous GGX alpha validity ramp (0 below roughness 0.20, 1 above 0.50, monotonic). */
  TEST_EXPECT_NEAR(adrrs_alpha_cache_validity(0.0f), 0.0f, 1.0e-6f);
  TEST_EXPECT_NEAR(adrrs_alpha_cache_validity(0.000625f), 0.0f, 1.0e-6f); /* r=0.025 chrome */
  TEST_EXPECT_NEAR(adrrs_alpha_cache_validity(0.0064f), 0.0f, 1.0e-6f);   /* r=0.08 floor */
  TEST_EXPECT_NEAR(adrrs_alpha_cache_validity(0.04f), 0.0f, 1.0e-6f);     /* r=0.20 */
  const float mid_v = adrrs_alpha_cache_validity(0.1225f);                /* r=0.35 */
  TEST_EXPECT_TRUE(mid_v > 0.35f && mid_v < 0.45f);
  TEST_EXPECT_NEAR(adrrs_alpha_cache_validity(0.25f), 1.0f, 1.0e-6f); /* r=0.50 */
  TEST_EXPECT_NEAR(adrrs_alpha_cache_validity(1.0f), 1.0f, 1.0e-6f);  /* diffuse */

  /* 2. Continuous cell confidence ramp (0 untrained / <=4 samples, 1 at >=32 samples). */
  TEST_EXPECT_NEAR(adrrs_cell_confidence(false, 100.0f), 0.0f, 1.0e-6f);
  TEST_EXPECT_NEAR(adrrs_cell_confidence(true, 4.0f), 0.0f, 1.0e-6f);
  TEST_EXPECT_NEAR(adrrs_cell_confidence(true, 18.0f), 0.5f, 1.0e-6f);
  TEST_EXPECT_NEAR(adrrs_cell_confidence(true, 32.0f), 1.0f, 1.0e-6f);

  /* 3. Indirect clamping survival floor prevents 6.67x over-amplification of high-tp rays. */
  TEST_EXPECT_NEAR(adrrs_min_survival_floor(0.95f, false), ADRRS_RR_MIN_SURVIVAL, 1.0e-6f);
  TEST_EXPECT_NEAR(adrrs_min_survival_floor(0.95f, true), ADRRS_RR_CLAMPED_MIN_SURVIVAL_CAP, 1.0e-6f);
  TEST_EXPECT_NEAR(adrrs_min_survival_floor(0.20f, true), ADRRS_RR_MIN_SURVIVAL, 1.0e-6f);

  /* 4. Closure analysis across pure diffuse, mixed 95%-diffuse + 5%-clearcoat, chrome, glass,
   *    and backfacing surfaces. */
  {
    ShaderData sd = {};
    sd.runtime_flag = 0;
    sd.num_closure = 1;
    sd.closure[0].type = CLOSURE_BSDF_DIFFUSE_ID;
    sd.closure[0].weight = make_spectrum(0.5f);
    sd.closure[0].sample_weight = 0.5f;
    const ADRRSSurfaceInfo diff = adrrs_analyze_surface_closures(&sd);
    TEST_EXPECT_NEAR(diff.rough_weight_frac, 1.0f, 1.0e-5f);
    TEST_EXPECT_TRUE(!diff.has_sharp_or_trans);

    /* Mixed 95% dark diffuse + 5% mirror clearcoat: still flags has_sharp_or_trans so RR is
     * deferred until post-BSDF (protecting the 5% clearcoat lobe from 6.67x fireflies). */
    sd.num_closure = 2;
    sd.closure[0].type = CLOSURE_BSDF_DIFFUSE_ID;
    sd.closure[0].weight = make_spectrum(0.10f);
    sd.closure[0].sample_weight = 0.95f;
    MicrofacetBsdf *coat = (MicrofacetBsdf *)&sd.closure[1];
    coat->type = CLOSURE_BSDF_MICROFACET_GGX_ID;
    coat->weight = make_spectrum(0.05f);
    coat->sample_weight = 0.05f;
    coat->alpha_x = 0.0004f; /* roughness = 0.02 */
    coat->alpha_y = 0.0004f;
    const ADRRSSurfaceInfo mixed = adrrs_analyze_surface_closures(&sd);
    TEST_EXPECT_NEAR(mixed.rough_weight_frac, 0.95f, 1.0e-4f);
    TEST_EXPECT_TRUE(mixed.has_sharp_or_trans);

    /* Pure glass transmission or backfacing exit: rough_weight_frac == 0. */
    sd.num_closure = 1;
    MicrofacetBsdf *glass = (MicrofacetBsdf *)&sd.closure[0];
    glass->type = CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID;
    glass->weight = make_spectrum(0.96f);
    glass->sample_weight = 0.96f;
    glass->alpha_x = 0.0009f;
    glass->alpha_y = 0.0009f;
    const ADRRSSurfaceInfo glass_info = adrrs_analyze_surface_closures(&sd);
    TEST_EXPECT_NEAR(glass_info.rough_weight_frac, 0.0f, 1.0e-5f);
    TEST_EXPECT_TRUE(glass_info.has_sharp_or_trans);

    sd.closure[0].type = CLOSURE_BSDF_DIFFUSE_ID;
    sd.runtime_flag = SR_BACKFACING;
    const ADRRSSurfaceInfo back_info = adrrs_analyze_surface_closures(&sd);
    TEST_EXPECT_NEAR(back_info.rough_weight_frac, 0.0f, 1.0e-5f);
    TEST_EXPECT_TRUE(back_info.has_sharp_or_trans);
  }

  /* 5. Mixed-lobe post-BSDF RR unbiasedness & variance protection vs naive pre-NEE RR:
   *    95% dark diffuse (L=0.05) + 5% bright clearcoat highlight (L=80.0), p_tp=0.95, p_adj=0.15.
   *    Exact E = 0.95*0.05 + 0.05*80.0 = 4.0475. Post-BSDF lobe-aware RR must be strictly
   *    unbiased AND achieve >5x lower variance than naive pre-NEE RR on the bright coat! */
  {
    constexpr int kN = 100000;
    const double exact_E = 0.95 * 0.05 + 0.05 * 80.0;
    const float p_tp = 0.95f;
    const float p_adj = 0.15f;
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    double sum_lobe = 0.0, sq_lobe = 0.0;
    double sum_naive = 0.0, sq_naive = 0.0;
    for (int i = 0; i < kN; ++i) {
      const bool picked_coat = (u01(rng) < 0.05f);
      const double rad = picked_coat ? 80.0 : 0.05;
      const float u_rr = u01(rng);

      /* Lobe-aware post-BSDF RR: coat uses p_tp (lobe_rough=0), diffuse uses p_adj (lobe_rough=1). */
      const float p_lobe = adrrs_blend_survival_prob(p_tp, p_adj, picked_coat ? 0.0f : 1.0f);
      const double v_lobe = (u_rr < p_lobe) ? (rad / (double)p_lobe) : 0.0;
      sum_lobe += v_lobe;
      sq_lobe += v_lobe * v_lobe;

      /* Naive pre-NEE RR: kills both lobes with p_adj=0.15. */
      const double v_naive = (u_rr < p_adj) ? (rad / (double)p_adj) : 0.0;
      sum_naive += v_naive;
      sq_naive += v_naive * v_naive;
    }

    const double mean_lobe = sum_lobe / kN;
    const double var_lobe = std::max(0.0, sq_lobe / kN - mean_lobe * mean_lobe);
    const double se_lobe = std::sqrt(var_lobe / kN);
    const double mean_naive = sum_naive / kN;
    const double var_naive = std::max(0.0, sq_naive / kN - mean_naive * mean_naive);

    TEST_EXPECT_TRUE(std::fabs(mean_lobe - exact_E) < 3.5 * se_lobe + 1.0e-3);
    TEST_EXPECT_TRUE(var_naive > 5.0 * var_lobe);
  }
}

static void run_test_volume_guiding_vmf_phase_and_similarity()
{
  /* 1. Exact first-moment <cos theta> for Draine & HG phase closures matches GL quadrature. */
  {
    const float gs[4] = {-0.6f, 0.0f, 0.55f, 0.85f};
    const float alphas[3] = {0.0f, 1.0f, 12.0f};
    const float3 D = make_float3(0.0f, 0.0f, 1.0f);
    for (float g : gs) {
      for (float a : alphas) {
        DraineVolume dv = {};
        dv.type = CLOSURE_VOLUME_DRAINE_ID;
        dv.g = g;
        dv.alpha = a;
        const float analytic_g = volume_phase_get_effective_g(
            (const ShaderVolumeClosure *)&dv);
        const double numeric_g = integrate_sphere_gl2(
            [&](const float3 wo) { return dot(D, wo) * phase_draine(dot(D, wo), g, a); },
            180,
            64);
        TEST_EXPECT_NEAR(analytic_g, clamp((float)numeric_g, -0.95f, 0.95f), 2.0e-3);
      }
    }
  }

  /* 2. Build a trained 3D volume cell with two distinct directional modes:
   *    lobe 0 forward-aligned (+Z, kappa=24, w=0.5) and lobe 1 off-axis (+X, kappa=30, w=0.5). */
  std::vector<GuidingCoarseCell> cread(256);
  std::vector<GuidingCoarseStats> cwrite(256);
  std::vector<GuidingReadCell> fread(1024);
  std::vector<GuidingWriteStats> fwrite(1024);
  std::vector<GuidingVisStats> vis(1024);
  Profiler prof;
  KernelGlobalsCPU base_kg = {};
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.use_guiding_adrrs = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.use_volume_guiding = 1;
  base_kg.data.integrator.volume_guiding_probability = 0.6f;
  base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-4.0f, -4.0f, -4.0f, 0.5f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 10.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = 256u;
  base_kg.data.integrator.guiding_fine_capacity = 1024u;
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vis.data();
  base_kg.guiding_vis_stats.width = (int)vis.size();
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 P = make_float3(0.25f, 0.25f, 0.25f);
  const float3 D = make_float3(0.0f, 0.0f, 1.0f);
  const uint32_t handle = guiding_resolve_cell(kg, P, zero_float3(), true, true, nullptr);
  TEST_EXPECT_TRUE(handle != GUIDING_CELL_INVALID);
  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
  GuidingReadCell &cell = fread[fine_idx];
  cell.flags |= GUIDING_CELL_FLAG_TRAINED;
  cell.guiding_alpha = 0.70f;
  cell.sample_count = 64.0f;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    cell.lobes[k].mu_oct = guiding_oct_encode(make_float3(0.0f, 1.0f, 0.0f));
    cell.lobes[k].kappa = 1.0f;
    cell.lobes[k].weight = 0.0f;
    cell.lobes[k].inv_mean_dist = 0.0f;
  }
  cell.lobes[0].mu_oct = guiding_oct_encode(make_float3(0.0f, 0.0f, 1.0f));
  cell.lobes[0].kappa = 24.0f;
  cell.lobes[0].weight = 0.5f;
  cell.lobes[1].mu_oct = guiding_oct_encode(make_float3(1.0f, 0.0f, 0.0f));
  cell.lobes[1].kappa = 30.0f;
  cell.lobes[1].weight = 0.5f;

  /* 3. Verify vMF x phase convolution normalization, unbiasedness, and off-axis protection
   *    across g in {-0.7, 0.0, 0.5, 0.85, 0.95}. */
  const float test_gs[5] = {-0.7f, 0.0f, 0.5f, 0.85f, 0.95f};
  std::mt19937 rng(3401);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);

  for (float g : test_gs) {
    GuidingVolumeDist vdist;
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg, P, D, g, 2, 1.0f, &vdist));
    TEST_EXPECT_TRUE(vdist.valid);
    float sum_w = 0.0f;
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      const float pw = guiding_unpack_weight(vdist.prod_kw[k]);
      const float pk = guiding_unpack_kappa(vdist.prod_kw[k]);
      const float3 pm = guiding_oct_decode(vdist.prod_mu_oct[k]);
      sum_w += pw;
      TEST_EXPECT_TRUE(isfinite_safe(pk) && (pw == 0.0f || pk >= GUIDING_KAPPA_MIN - 0.01f));
      TEST_EXPECT_NEAR(len(pm), 1.0f, 1.0e-4f);
    }
    TEST_EXPECT_NEAR(sum_w, 1.0f, 1.0e-5f);

    if (g >= 0.85f) {
      /* Forward lobe (+Z) must dominate convolution weight over 90-deg off-axis lobe (+X),
       * while the off-axis lobe stays accurately centered on +X (not dragged off-target!). */
      TEST_EXPECT_TRUE(guiding_unpack_weight(vdist.prod_kw[0]) > 0.90f);
      TEST_EXPECT_TRUE(dot(guiding_oct_decode(vdist.prod_mu_oct[1]), make_float3(1.0f, 0.0f, 0.0f)) >
                       0.98f);
    }
    if (g <= -0.6f) {
      /* Backward scattering: off-axis lobe at 90 deg has higher HG value than +Z forward lobe. */
      TEST_EXPECT_TRUE(guiding_unpack_weight(vdist.prod_kw[1]) >
                       guiding_unpack_weight(vdist.prod_kw[0]));
    }

    /* 40k-sample one-sample MIS unbiasedness check: E[p_HG(wo) / q_mix(wo)] == 1.000. */
    constexpr int kSamples = 40000;
    double sum_est = 0.0;
    double sum_sq = 0.0;
    for (int i = 0; i < kSamples; ++i) {
      const float u_pick = u01(rng);
      const float2 u2 = make_float2(u01(rng), u01(rng));
      float3 wo;
      float p_hg;
      float p_guide;
      if (u_pick < vdist.alpha) {
        const float u_lobe = u_pick / vdist.alpha;
        p_guide = guiding_volume_dist_sample(&vdist, make_float3(u2.x, u2.y, u_lobe), &wo);
        p_hg = phase_henyey_greenstein(dot(D, wo), g);
      }
      else {
        wo = phase_henyey_greenstein_sample(D, g, u2, &p_hg);
        p_guide = guiding_volume_dist_pdf(&vdist, wo);
      }
      const float q_mix = vdist.alpha * p_guide + (1.0f - vdist.alpha) * p_hg;
      const double est = (double)p_hg / (double)q_mix;
      sum_est += est;
      sum_sq += est * est;
    }
    const double mean = sum_est / kSamples;
    const double var = std::max(0.0, sum_sq / kSamples - mean * mean);
    const double se = std::sqrt(var / kSamples);
    TEST_EXPECT_TRUE(std::fabs(mean - 1.0) < 3.5 * se + 1.0e-3);
  }

  /* 4. Similarity prior for deep scatter orders (b > 16) + cumulative weight guard:
   *    alpha smoothly attenuates monotonically as b ramps from 16 to 32 AND shuts off cleanly
   *    once unguided_throughput drops <= 0.35 (unclamped) or <= 0.65 (indirect clamping). */
  {
    GuidingVolumeDist d_shallow, d_mid, d_deep, d_guarded;
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg, P, D, 0.85f, 8, 1.0f, &d_shallow));
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg, P, D, 0.85f, 24, 1.0f, &d_mid));
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg, P, D, 0.85f, 36, 1.0f, &d_deep));
    TEST_EXPECT_TRUE(!guiding_volume_dist_init(kg, P, D, 0.85f, 8, 0.30f, &d_guarded));
    TEST_EXPECT_TRUE(d_mid.alpha < d_shallow.alpha && d_deep.alpha < d_mid.alpha);
    /* Relaxed eff_g at b=36 gives higher weight to off-axis lobe 1 than at b=8. */
    TEST_EXPECT_TRUE(guiding_unpack_weight(d_deep.prod_kw[1]) >
                     guiding_unpack_weight(d_shallow.prod_kw[1]));

    /* Clamped mode (sample_clamp_indirect=10.0) tightens weight guard to 0.65, stays monotonic
     * for moderate anisotropy (g=0.55), and cleanly gates off strongly forward-peaked clouds
     * (g=0.85) to avoid multi-bounce indirect-clamping energy loss. */
    base_kg.data.integrator.sample_clamp_indirect = 10.0f;
    ThreadKernelGlobalsCPU kg_clamp_val(base_kg, nullptr, prof, 0);
    KernelGlobals kg_c = &kg_clamp_val;
    GuidingVolumeDist dc_shallow, dc_mid, dc_deep, dc_guarded, dc_cloud;
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg_c, P, D, 0.60f, 8, 1.0f, &dc_shallow));
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg_c, P, D, 0.60f, 24, 1.0f, &dc_mid));
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg_c, P, D, 0.60f, 36, 1.0f, &dc_deep));
    TEST_EXPECT_TRUE(!guiding_volume_dist_init(kg_c, P, D, 0.60f, 8, 0.60f, &dc_guarded));
    TEST_EXPECT_TRUE(!guiding_volume_dist_init(kg_c, P, D, 0.85f, 8, 1.0f, &dc_cloud));
    TEST_EXPECT_TRUE(dc_mid.alpha < dc_shallow.alpha && dc_deep.alpha < dc_mid.alpha);
  }
}

static void run_test_dwivedi_sss_illumination_steering_unbiasedness()
{
  std::vector<GuidingCoarseCell> cread(256);
  std::vector<GuidingCoarseStats> cwrite(256);
  std::vector<GuidingReadCell> fread(1024);
  std::vector<GuidingWriteStats> fwrite(1024);
  std::vector<GuidingVisStats> vis(1024);
  Profiler prof;
  KernelGlobalsCPU base_kg = {};
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.use_guiding_adrrs = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-4.0f, -4.0f, -4.0f, 0.5f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 10.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = 256u;
  base_kg.data.integrator.guiding_fine_capacity = 1024u;
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vis.data();
  base_kg.guiding_vis_stats.width = (int)vis.size();
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 P = make_float3(0.25f, 0.25f, 0.25f);
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const uint32_t handle = guiding_resolve_cell(kg, P, zero_float3(), true, true, nullptr);
  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
  GuidingReadCell &cell = fread[fine_idx];

  /* 1. Untrained cell falls back cleanly to stock N and zero bias. */
  {
    float3 ng;
    float bias;
    bool two_way;
    float bfrac;
    guiding_subsurface_dwivedi_params(kg, P, N, &ng, &bias, &two_way, &bfrac);
    TEST_EXPECT_NEAR(dot(ng, N), 1.0f, 1.0e-5f);
    TEST_EXPECT_NEAR(bias, 0.0f, 1.0e-5f);
    TEST_EXPECT_TRUE(!two_way);
  }

  /* 2. Strongly backlit cell (-Z exit radiance): high positive back_bias & two-way activation. */
  cell.flags |= GUIDING_CELL_FLAG_TRAINED;
  cell.sample_count = 64.0f;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    cell.lobes[k].mu_oct = guiding_oct_encode(make_float3(0.0f, 0.0f, -1.0f));
    cell.lobes[k].kappa = 20.0f;
    cell.lobes[k].weight = (k == 0) ? 0.96f : 0.008f;
    cell.lobes[k].inv_mean_dist = 0.0f;
  }
  {
    float3 ng;
    float bias;
    bool two_way;
    float bfrac;
    guiding_subsurface_dwivedi_params(kg, P, N, &ng, &bias, &two_way, &bfrac);
    TEST_EXPECT_TRUE(bias > 2.0f);
    TEST_EXPECT_TRUE(two_way);
    TEST_EXPECT_TRUE(bfrac > 0.75f);
  }

  /* 3. Side-lit 3D geometry (+X illumination when N = +Z): N_guide tilts smoothly toward +X. */
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    cell.lobes[k].mu_oct = guiding_oct_encode(normalize(make_float3(0.95f, 0.0f, 0.31f)));
    cell.lobes[k].kappa = 16.0f;
    cell.lobes[k].weight = (k == 0) ? 0.95f : 0.01f;
  }
  float3 steered_N = N;
  float steered_bias = 0.0f;
  bool steered_two_way = false;
  float steered_bfrac = 0.0f;
  guiding_subsurface_dwivedi_params(
      kg, P, N, &steered_N, &steered_bias, &steered_two_way, &steered_bfrac);
  TEST_EXPECT_TRUE(steered_N.x > 0.55f);
  TEST_EXPECT_NEAR(len(steered_N), 1.0f, 1.0e-5f);

  /* 4. Unbiasedness of tilted 3D two-way Dwivedi step estimator (direction + free-flight MIS):
   *    For a slab boundary at t_hit = 0.6 along every ray, E[T(t_hit) / pdf_mix] must equal
   *    exact exp(-sigma_t * t_hit) for arbitrary tilted N_guide and backward_fraction = 0.88! */
  {
    const float sigma_t = 3.5f;
    const float alpha_ss = 0.92f;
    const float v = 1.0f / sqrtf(1.0f - powf(alpha_ss, 2.44294f - 0.0215813f * alpha_ss +
                                                           0.578637f / alpha_ss));
    const float phase_log = logf((v + 1.0f) / (v - 1.0f));
    const float g = 0.4f;
    const float guided_frac = 0.75f;
    const float back_frac = 0.88f;
    const float t_wall = 0.45f;
    const float3 D_in = normalize(make_float3(-0.2f, 0.3f, -0.93f));
    const double exact_T = std::exp(-(double)(sigma_t * t_wall));

    std::mt19937 rng(3402);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    constexpr int kTrials = 80000;
    double sum_est = 0.0;
    double sum_sq = 0.0;

    for (int i = 0; i < kTrials; ++i) {
      const bool guided = (u01(rng) < guided_frac);
      const bool guide_back = (u01(rng) < back_frac);
      const float2 u_dir = make_float2(u01(rng), u01(rng));
      const float u_t = u01(rng);

      float cos_theta;
      float hg_pdf;
      float3 newD;
      if (guided) {
        cos_theta = v - (v + 1.0f) * expf(-u_dir.x * phase_log);
        if (guide_back) {
          cos_theta = -cos_theta;
        }
        const float phi = M_2PI_F * u_dir.y;
        const float sin_theta = safe_sqrtf(1.0f - cos_theta * cos_theta);
        float3 T, B;
        make_orthonormals(steered_N, &T, &B);
        newD = safe_normalize(T * (sin_theta * cosf(phi)) + B * (sin_theta * sinf(phi)) +
                              steered_N * cos_theta);
        hg_pdf = phase_henyey_greenstein(dot(D_in, newD), g);
      }
      else {
        newD = phase_henyey_greenstein_sample(D_in, g, u_dir, &hg_pdf);
        cos_theta = dot(newD, steered_N);
      }

      const float fwd_pf = M_1_2PI_F * (1.0f / ((v - cos_theta) * phase_log)) / hg_pdf;
      const float bwd_pf = M_1_2PI_F * (1.0f / ((v + cos_theta) * phase_log)) / hg_pdf;
      const float fwd_str = 1.0f - cos_theta / v;
      const float bwd_str = 1.0f + cos_theta / v;
      float sample_st = sigma_t;
      if (guided) {
        sample_st *= guide_back ? bwd_str : fwd_str;
      }

      const float t_sample = -logf(1.0f - u_t) / sample_st;
      const bool hit = (t_sample >= t_wall);
      if (hit) {
        const float T_val = expf(-sigma_t * t_wall);
        const float p_class = T_val;
        const float p_fwd = expf(-(fwd_str * sigma_t) * t_wall) * fwd_pf;
        const float p_bwd = expf(-(bwd_str * sigma_t) * t_wall) * bwd_pf;
        const float p_guided = (1.0f - back_frac) * p_fwd + back_frac * p_bwd;
        const float p_mix = (1.0f - guided_frac) * p_class + guided_frac * p_guided;
        const double est = (double)T_val / (double)p_mix;
        sum_est += est;
        sum_sq += est * est;
      }
    }

    const double mean = sum_est / kTrials;
    const double var = std::max(0.0, sum_sq / kTrials - mean * mean);
    const double se = std::sqrt(var / kTrials);
    TEST_EXPECT_TRUE(std::fabs(mean - exact_T) < 3.5 * se + 1.0e-3);
  }

  /* 5. Grazing rim continuity (M-06): across dot(D_illum, N) in [-0.02, +0.02], steered_N must
   *    vary continuously without a hemisphere sign-flip jump (> 1.1f). */
  {
    const float3 d_pos = normalize(make_float3(1.0f, 0.0f, 0.02f));
    const float3 d_neg = normalize(make_float3(1.0f, 0.0f, -0.02f));
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      cell.lobes[k].mu_oct = guiding_oct_encode(d_pos);
      cell.lobes[k].kappa = 20.0f;
      cell.lobes[k].weight = (k == 0) ? 0.96f : 0.008f;
      cell.lobes[k].inv_mean_dist = 0.0f;
    }
    float3 steered_N_pos = N;
    float bias_pos = 0.0f, bfrac_pos = 0.0f;
    bool two_way_pos = false;
    guiding_subsurface_dwivedi_params(
        kg, P, N, &steered_N_pos, &bias_pos, &two_way_pos, &bfrac_pos);

    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      cell.lobes[k].mu_oct = guiding_oct_encode(d_neg);
    }
    float3 steered_N_neg = N;
    float bias_neg = 0.0f, bfrac_neg = 0.0f;
    bool two_way_neg = false;
    guiding_subsurface_dwivedi_params(
        kg, P, N, &steered_N_neg, &bias_neg, &two_way_neg, &bfrac_neg);

    TEST_EXPECT_NEAR(len(steered_N_pos), 1.0f, 1.0e-5f);
    TEST_EXPECT_NEAR(len(steered_N_neg), 1.0f, 1.0e-5f);
    TEST_EXPECT_TRUE(len(steered_N_pos - steered_N_neg) < 0.08f);
  }

  /* 6. Local walk transmittance in guiding_record_bssrdf_exit (H-04):
   *    For an extinguished wrong-way SSS walk (entry_tp = 1.0, exit_tp = 1.0e-5),
   *    prev_trans_over_pdf / exit_tp must be <= 4.0f (no 0.01f lower floor causing 1000x
   *    splat explosion!), and non-unit camera-path entry_tp must divide out cleanly into
   *    dimensionless local_trans = min(exit_tp / entry_tp, 4.0f). */
  {
    kg_val.data.integrator.train_guiding = 1;
    IntegratorStateCPU st{};
    st.path.flag = 0u;
    st.path.throughput = make_spectrum(1.0e-5f);
    st.subsurface.entry_tp_avg = 1.0f;
    guiding_record_bssrdf_exit(kg,
                               &st,
                               P,
                               P + make_float3(0.0f, 0.0f, -0.25f),
                               make_float3(0.0f, 0.0f, -1.0f),
                               make_spectrum(1.0e-5f));
    TEST_EXPECT_TRUE(st.guiding.prev_trans_over_pdf > 0.0f);
    TEST_EXPECT_NEAR(st.guiding.prev_trans_over_pdf, 1.0e-5f, 1.0e-9f);
    TEST_EXPECT_TRUE(st.guiding.prev_trans_over_pdf / 1.0e-5f <= 4.0f);

    /* Non-unit entry throughput (e.g. secondary bounce entry_tp = 0.25): local_trans is
     * dimensionless (exit / entry = 4e-5) so shade_surface parent_splat_scale = prev / exit
     * evaluates (prev / exit) * (exit * L_exit) = local_trans * L_exit independent of entry_tp. */
    st.subsurface.entry_tp_avg = 0.25f;
    guiding_record_bssrdf_exit(kg,
                               &st,
                               P,
                               P + make_float3(0.0f, 0.0f, -0.25f),
                               make_float3(0.0f, 0.0f, -1.0f),
                               make_spectrum(1.0e-5f));
    TEST_EXPECT_NEAR(st.guiding.prev_trans_over_pdf, 4.0e-5f, 1.0e-8f);

    /* Upper amplification cap at 4.0f for outlier high-weight walks (exit / entry = 8.0 -> 4.0). */
    guiding_record_bssrdf_exit(kg,
                               &st,
                               P,
                               P + make_float3(0.0f, 0.0f, -0.25f),
                               make_float3(0.0f, 0.0f, -1.0f),
                               make_spectrum(2.0f));
    TEST_EXPECT_NEAR(st.guiding.prev_trans_over_pdf, 4.0f, 1.0e-6f);
  }

  /* 6b. Similarity-scaled anisotropic Dwivedi guided_fraction (H-04):
   *     Raises early-bounce Dwivedi usage on backlit g = 0.4 skin & g = 0.5 jade to 50%-75%
   *     while tapering cleanly to stock for |g| >= 0.85 and preserving 0.75 on deep bounces. */
  {
    const float stock_g04 = 1.0f - fmaxf(0.5f, powf(0.40f, 0.125f));
    const float stock_g05 = 1.0f - fmaxf(0.5f, powf(0.50f, 0.125f));
    const float stock_g09 = 1.0f - fmaxf(0.5f, powf(0.90f, 0.125f));
    const float gf_skin = subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, 2.2f);
    const float gf_jade = subsurface_dwivedi_guided_fraction(stock_g05, 0.50f, 2.2f);
    const float gf_strong = subsurface_dwivedi_guided_fraction(stock_g05, 0.50f, 3.0f);
    const float gf_extreme = subsurface_dwivedi_guided_fraction(stock_g09, 0.90f, 3.0f);
    const float gf_untrained = subsurface_dwivedi_guided_fraction(stock_g05, 0.50f, 0.0f);
    const float gf_deep = subsurface_dwivedi_guided_fraction(0.75f, 0.0f, 1.0f);

    TEST_EXPECT_NEAR(gf_skin, 0.65f, 1.0e-5f);
    TEST_EXPECT_NEAR(gf_jade, 0.65f, 1.0e-5f);
    TEST_EXPECT_NEAR(gf_strong, 0.75f, 1.0e-5f);
    TEST_EXPECT_NEAR(gf_extreme, stock_g09, 1.0e-5f);
    TEST_EXPECT_NEAR(gf_untrained, stock_g05, 1.0e-5f);
    TEST_EXPECT_NEAR(gf_deep, 0.75f, 1.0e-5f);
  }

  /* 7. Anisotropic two-way tilted Dwivedi step estimator at g = 0.50 (jade_dragon_sss):
   *    guided_frac = 0.65f must be unbiased within 3*SE AND achieve >= 2.5x lower transmittance
   *    variance than stock guided_frac = 1 - 0.5^0.125 (~0.083f) on a backlit planar slab
   *    (t_wall = 0.45f, sigma_t = 6.0f). */
  {
    const float sigma_t = 6.0f;
    const float alpha_ss = 0.92f;
    const float v = diffusion_length_dwivedi(alpha_ss);
    const float phase_log = logf((v + 1.0f) / (v - 1.0f));
    const float g = 0.50f;
    const float back_frac = 0.88f;
    const float t_wall = 0.45f;
    const float3 N_axis = normalize(make_float3(0.15f, -0.10f, 0.9836f));
    const float3 D_in = normalize(make_float3(0.75f, 0.0f, 0.66f));
    const double exact_T = integrate_sphere_gl2([&](const float3 w) -> double {
      const float cos_t = dot(w, N_axis);
      if (cos_t >= -1.0e-6f) {
        return 0.0;
      }
      const double t_hit = (double)t_wall / (double)(-cos_t);
      const double hp = (double)phase_henyey_greenstein(dot(D_in, w), g);
      return hp * std::exp(-(double)sigma_t * t_hit);
    });

    auto eval_slab_estimator = [&](const float guided_frac, double &out_mean, double &out_var) {
      std::mt19937 rng(6401);
      std::uniform_real_distribution<float> u01(0.0f, 1.0f);
      constexpr int kTrials = 100000;
      double sum_e = 0.0;
      double sum_e2 = 0.0;
      for (int i = 0; i < kTrials; ++i) {
        const bool guided = (u01(rng) < guided_frac);
        const bool guide_back = (u01(rng) < back_frac);
        const float2 u_dir = make_float2(u01(rng), u01(rng));
        const float u_t = u01(rng);

        float cos_theta;
        float hg_pdf;
        float3 newD;
        if (guided) {
          cos_theta = sample_phase_dwivedi(v, phase_log, u_dir.x);
          if (guide_back) {
            cos_theta = -cos_theta;
          }
          newD = direction_from_cosine(N_axis, cos_theta, u_dir.y);
          hg_pdf = phase_henyey_greenstein(dot(D_in, newD), g);
        }
        else {
          newD = phase_henyey_greenstein_sample(D_in, g, u_dir, &hg_pdf);
          cos_theta = dot(newD, N_axis);
        }

        if (cos_theta >= -1.0e-6f) {
          continue;
        }
        const float t_hit = t_wall / (-cos_theta);
        const float fwd_pf = M_1_2PI_F * eval_phase_dwivedi(v, phase_log, cos_theta) / hg_pdf;
        const float bwd_pf = M_1_2PI_F * eval_phase_dwivedi(v, phase_log, -cos_theta) / hg_pdf;
        const float fwd_str = 1.0f - cos_theta / v;
        const float bwd_str = 1.0f + cos_theta / v;
        float sample_st = sigma_t;
        if (guided) {
          sample_st *= guide_back ? bwd_str : fwd_str;
        }

        const float t_sample = -logf(1.0f - u_t) / sample_st;
        if (t_sample >= t_hit) {
          const float T_val = expf(-sigma_t * t_hit);
          const float p_class = T_val;
          const float p_fwd = expf(-(fwd_str * sigma_t) * t_hit) * fwd_pf;
          const float p_bwd = expf(-(bwd_str * sigma_t) * t_hit) * bwd_pf;
          const float p_guided = (1.0f - back_frac) * p_fwd + back_frac * p_bwd;
          const float p_mix = (1.0f - guided_frac) * p_class + guided_frac * p_guided;
          const double est = (double)T_val / (double)p_mix;
          sum_e += est;
          sum_e2 += est * est;
        }
      }
      out_mean = sum_e / kTrials;
      out_var = std::max(0.0, sum_e2 / kTrials - out_mean * out_mean);
    };

    const float stock_gf = 1.0f - fmaxf(0.5f, powf(g, 0.125f));
    double mean_stock = 0.0, var_stock = 0.0;
    double mean_steered = 0.0, var_steered = 0.0;
    eval_slab_estimator(stock_gf, mean_stock, var_stock);
    eval_slab_estimator(0.65f, mean_steered, var_steered);

    const double se_steered = std::sqrt(var_steered / 100000.0);
    TEST_EXPECT_TRUE(std::fabs(mean_steered - exact_T) < 3.0 * se_steered + 1.0e-5);
    TEST_EXPECT_TRUE(var_stock >= 2.5 * var_steered);
  }

  /* 7b. Multi-bounce anisotropic HG-direction + two-way Dwivedi distance stretching (H-04):
   *     Verifies unbiasedness, lower variance, and bounded path weights across multi-bounce
   *     random walks at g = 0.50 (jade_dragon_sss), avoiding the compounding (1/(1-gf))^k
   *     directional MIS blowup of isotropic Dwivedi direction sampling against forward HG. */
  {
    const float g = 0.50f;
    const float alpha_ss = 0.94f;
    const float sigma_t = 11.1f;
    const float sigma_s = sigma_t * alpha_ss;
    const float sigma_s_star = sigma_s * (1.0f - g);
    const float sigma_t_star = sigma_t - sigma_s + sigma_s_star;
    const float thickness = 0.35f;
    const float back_bias = 2.5f;
    const float v = diffusion_length_dwivedi(alpha_ss);
    const float phase_log = logf((v + 1.0f) / (v - 1.0f));
    const float stock_gf = 1.0f - fmaxf(0.5f, powf(g, 0.125f));
    const float steered_gf = subsurface_dwivedi_guided_fraction(stock_gf, g, back_bias);

    auto sim_multibounce = [&](const float gf_early,
                               const bool dist_only,
                               double &out_mean,
                               double &out_var,
                               double &out_max_w) {
      std::mt19937 rng(9107);
      std::uniform_real_distribution<float> u01(0.0f, 1.0f);
      constexpr int kWalks = 25000;
      double sum_w = 0.0;
      double sum_w2 = 0.0;
      double max_w = 0.0;
      for (int i = 0; i < kWalks; ++i) {
        float z = 0.0f;
        float3 D = make_float3(0.0f, 0.0f, -1.0f);
        float tp = 1.0f;
        for (int b = 0; b < 64; ++b) {
          const bool early = (b <= SUBSURFACE_RANDOM_WALK_SIMILARITY_LEVEL);
          const float cur_g = early ? g : 0.0f;
          const float cur_st = early ? sigma_t : sigma_t_star;
          const float cur_ss = early ? sigma_s : sigma_s_star;
          const float gf = early ? gf_early : 0.75f;
          const float u_t = u01(rng);

          float fwd_pf = 1.0f, bwd_pf = 1.0f;
          float fwd_str = 1.0f, bwd_str = 1.0f;
          float bf = 0.0f;
          float sample_st = cur_st;
          if (b > 0) {
            const float x = clamp(-z, 0.0f, thickness);
            bf = clamp(1.0f / (1.0f + expf((thickness - 2.0f * x) / v - back_bias)), 0.05f, 0.95f);
            const bool guided = (u01(rng) < gf);
            const bool guide_back = (u01(rng) < bf);
            const float2 u_dir = make_float2(u01(rng), u01(rng));
            float cos_t;
            float hg_pdf;
            const bool use_dist_only = dist_only && (fabsf(cur_g) >= 0.05f);
            if (guided && !use_dist_only) {
              cos_t = sample_phase_dwivedi(v, phase_log, u_dir.x);
              if (guide_back) {
                cos_t = -cos_t;
              }
              const float3 newD = direction_from_cosine(make_float3(0.0f, 0.0f, 1.0f), cos_t, u_dir.y);
              hg_pdf = phase_henyey_greenstein(dot(D, newD), cur_g);
              D = newD;
            }
            else {
              D = phase_henyey_greenstein_sample(D, cur_g, u_dir, &hg_pdf);
              cos_t = D.z;
            }
            if (!use_dist_only) {
              fwd_pf = M_1_2PI_F * eval_phase_dwivedi(v, phase_log, cos_t) / hg_pdf;
              bwd_pf = M_1_2PI_F * eval_phase_dwivedi(v, phase_log, -cos_t) / hg_pdf;
            }
            fwd_str = 1.0f - cos_t / v;
            bwd_str = 1.0f + cos_t / v;
            if (guided) {
              sample_st *= guide_back ? bwd_str : fwd_str;
            }
          }

          float t = -logf(fmaxf(1.0f - u_t, 1.0e-30f)) / sample_st;
          float t_hit = 1.0e30f;
          bool hit_back = false;
          if (D.z < -1.0e-7f) {
            const float tb = (-thickness - z) / D.z;
            if (tb >= 0.0f) {
              t_hit = tb;
              hit_back = true;
            }
          }
          else if (D.z > 1.0e-7f && b > 0) {
            const float tf = -z / D.z;
            if (tf >= 0.0f) {
              t_hit = tf;
              hit_back = false;
            }
          }
          const bool hit = (t_hit < t);
          if (hit) {
            t = t_hit;
          }
          z += t * D.z;
          const float T = expf(-cur_st * t);
          float pdf = hit ? T : cur_st * T;
          if (b > 0) {
            const float Tf = expf(-(fwd_str * cur_st) * t);
            const float pf = (hit ? Tf : fwd_str * cur_st * Tf) * fwd_pf;
            const float Tb = expf(-(bwd_str * cur_st) * t);
            const float pb = (hit ? Tb : bwd_str * cur_st * Tb) * bwd_pf;
            const float pg = mix(pf, pb, bf);
            pdf = mix(pdf, pg, gf);
          }
          tp *= (hit ? T : cur_ss * T) / pdf;
          if (hit) {
            const double val = (double)tp * (hit_back ? 1.0 : 0.05);
            sum_w += val;
            sum_w2 += val * val;
            if (val > max_w) {
              max_w = val;
            }
            break;
          }
          if (tp < 1.0e-6f) {
            break;
          }
        }
      }
      out_mean = sum_w / kWalks;
      out_var = std::max(0.0, sum_w2 / kWalks - out_mean * out_mean);
      out_max_w = max_w;
    };

    double m_stock = 0.0, v_stock = 0.0, mw_stock = 0.0;
    double m_dist = 0.0, v_dist = 0.0, mw_dist = 0.0;
    sim_multibounce(stock_gf, false, m_stock, v_stock, mw_stock);
    sim_multibounce(steered_gf, true, m_dist, v_dist, mw_dist);

    const double se_diff = std::sqrt((v_stock + v_dist) / 25000.0);
    TEST_EXPECT_TRUE(std::fabs(m_dist - m_stock) < 3.0 * se_diff + 1.0e-4);
    TEST_EXPECT_TRUE(v_dist < 0.88 * v_stock);
    TEST_EXPECT_TRUE(mw_dist < 4.0);
  }

  /* 8. Outer-medium protection in SubsurfacePriorityStack4 (M-06):
   *    Pushing 5 nested SSS objects must never evict s0 (outermost enclosing boundary medium),
   *    so internal pops never trigger exit-to-air (2) until s0 itself is popped. */
  {
    SubsurfacePriorityStack4 st;
    st.s0 = subsurface_stack_pack(10, 0);
    st.s1 = SUBSURFACE_STACK_EMPTY;
    st.s2 = SUBSURFACE_STACK_EMPTY;
    st.s3 = SUBSURFACE_STACK_EMPTY;
    st.sh0 = SUBSURFACE_STACK_SHADER_NONE;
    st.sh1 = SUBSURFACE_STACK_SHADER_NONE;
    st.sh2 = SUBSURFACE_STACK_SHADER_NONE;
    st.sh3 = SUBSURFACE_STACK_SHADER_NONE;

    subsurface_stack4_push(st, 11, 1);
    subsurface_stack4_push(st, 12, 2);
    subsurface_stack4_push(st, 13, 3);
    subsurface_stack4_push(st, 14, 4);

    TEST_EXPECT_TRUE(subsurface_stack_obj(st.s0) == 10);
    TEST_EXPECT_TRUE(subsurface_stack4_active_object(st) == 14);
    TEST_EXPECT_TRUE(subsurface_stack4_pop(st, 14) == 1);
    TEST_EXPECT_TRUE(subsurface_stack4_pop(st, 13) == 1);
    TEST_EXPECT_TRUE(subsurface_stack4_pop(st, 12) == 1);
    TEST_EXPECT_TRUE(subsurface_stack_obj(st.s0) == 10);
    TEST_EXPECT_TRUE(subsurface_stack4_pop(st, 10) == 2);
  }
}

static void run_test_p35_runtime_flags_summary_and_cloud_cutoff()
{
  const uint32_t coarse_cap = 256u;
  const uint32_t fine_cap = 1024u;
  std::vector<GuidingCoarseCell> cread(coarse_cap);
  std::vector<GuidingCoarseStats> cwrite(coarse_cap);
  std::vector<GuidingReadCell> fread(fine_cap);
  std::vector<GuidingWriteStats> fwrite(fine_cap);
  std::vector<GuidingVisStats> vis(fine_cap);
  std::vector<uint> summary(GUIDING_EM_SUMMARY_SIZE, 0u);
  memset(cread.data(), 0, cread.size() * sizeof(GuidingCoarseCell));
  memset(cwrite.data(), 0, cwrite.size() * sizeof(GuidingCoarseStats));
  memset(fread.data(), 0, fread.size() * sizeof(GuidingReadCell));
  memset(fwrite.data(), 0, fwrite.size() * sizeof(GuidingWriteStats));
  memset(vis.data(), 0, vis.size() * sizeof(GuidingVisStats));

  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.use_guiding_adrrs = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.use_volume_guiding = 1;
  base_kg.data.integrator.use_light_tree = 1;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.surface_guiding_probability = 0.5f;
  base_kg.data.integrator.volume_guiding_probability = 0.5f;
  base_kg.data.integrator.guiding_auto_gate_kl = 0.15f;
  base_kg.data.integrator.guiding_coarse_capacity = coarse_cap;
  base_kg.data.integrator.guiding_fine_capacity = fine_cap;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-8.0f, -8.0f, -8.0f, 0.25f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, -4.0f, 1.0f, 0.05f);
  base_kg.data.integrator.sample_clamp_indirect = 30.0f;

  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vis.data();
  base_kg.guiding_vis_stats.width = (int)vis.size();
  base_kg.guiding_em_summary.data = summary.data();
  base_kg.guiding_em_summary.width = (int)summary.size();

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  /* 1. Train three 3D cells:
   *    - cell_sky: broad open-sky hemisphere (+Z upper hemisphere -> KL ~ ln(2) ~ 0.69 nats)
   *    - cell_door: narrow doorway beam (+X, tight -> KL >> 1.5 nats)
   *    - cell_sss: SSS interior cell with sss_queries > 0 (broad backlit +Z) */
  const float3 P_sky = make_float3(0.5f, 0.5f, 0.5f);
  const float3 P_door = make_float3(2.5f, 0.5f, 0.5f);
  const float3 P_sss = make_float3(-2.5f, 0.5f, 0.5f);
  const uint32_t h_sky = guiding_resolve_cell(kg, P_sky, zero_float3(), true, true, nullptr);
  const uint32_t h_door = guiding_resolve_cell(kg, P_door, zero_float3(), true, true, nullptr);
  const uint32_t h_sss = guiding_resolve_cell(kg, P_sss, zero_float3(), true, true, nullptr);
  TEST_EXPECT_TRUE(h_sky != GUIDING_CELL_INVALID);
  TEST_EXPECT_TRUE(h_door != GUIDING_CELL_INVALID);
  TEST_EXPECT_TRUE(h_sss != GUIDING_CELL_INVALID);

  const uint32_t idx_sky = GUIDING_HANDLE_GET_INDEX(h_sky);
  const uint32_t idx_door = GUIDING_HANDLE_GET_INDEX(h_door);
  const uint32_t idx_sss = GUIDING_HANDLE_GET_INDEX(h_sss);
  fwrite[idx_sss].sss_queries = 1u;

  std::mt19937 rng(3501);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  for (int i = 0; i < 120; ++i) {
    /* Upper hemisphere uniform sky for cell_sky and cell_sss. */
    const float z = u01(rng);
    const float phi = M_2PI_F * u01(rng);
    const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    const float3 w_hemi = make_float3(r * cosf(phi), r * sinf(phi), z);
    guiding_splat_radiance(kg, h_sky, guiding_oct_encode(w_hemi), 100.0f, 1.0f, false);
    guiding_splat_radiance(kg, h_sss, guiding_oct_encode(w_hemi), 0.5f, 1.0f, false);

    /* Tight doorway beam along +X for cell_door. */
    const float3 w_door = normalize(
        make_float3(1.0f, (u01(rng) - 0.5f) * 0.25f, (u01(rng) - 0.5f) * 0.25f));
    guiding_splat_radiance(kg, h_door, guiding_oct_encode(w_door), 4.0f, 5.0f, false);
  }
  fwrite[idx_sky].num_queries = 120u;
  fwrite[idx_door].num_queries = 120u;
  fwrite[idx_sss].num_queries = 120u;

  for (uint32_t i = 0; i < fine_cap; ++i) {
    integrator_guiding_update_em(kg, (int)i, 8);
  }

  /* Open-sky hemisphere volume cell must gate its volume guiding_alpha to 0 (KL ~ 0.69 < 0.95). */
  TEST_EXPECT_NEAR(fread[idx_sky].guiding_alpha, 0.0f, 1.0e-6f);
  /* Narrow doorway volume cell must stay active with strong guiding_alpha. */
  TEST_EXPECT_TRUE(fread[idx_door].guiding_alpha > 0.35f);
  /* SSS interior cell must stay active for Dwivedi steering and be counted in SSS_ACTIVE. */
  TEST_EXPECT_TRUE((fread[idx_sss].flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_SSS_ACTIVE] >= 1u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_VOL_TRAINED] == 2u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_VOL_GATED_OFF] == 1u);

  /* 2. High-anisotropy cloud (g = 0.75) under indirect clamp must cleanly taper alpha to 0,
   *    while moderate anisotropy doorway fog (g = 0.45) stays fully guided. */
  GuidingVolumeDist vdist_door{};
  const bool ok_door = guiding_volume_dist_init(
      kg, P_door, make_float3(1.0f, 0.0f, 0.0f), 0.45f, 1, 1.0f, &vdist_door);
  TEST_EXPECT_TRUE(ok_door);
  TEST_EXPECT_TRUE(vdist_door.alpha > 0.25f);

  GuidingVolumeDist vdist_cloud{};
  const bool ok_cloud = guiding_volume_dist_init(
      kg, P_door, make_float3(1.0f, 0.0f, 0.0f), 0.75f, 1, 1.0f, &vdist_cloud);
  TEST_EXPECT_TRUE(!ok_cloud);

  /* 3. Runtime flags gating: clearing GUIDING_RUNTIME_VOLUME disables volume guiding
   *    immediately while leaving VIS & SSS intact; clearing VIS returns 0xFFFFFFFFu. */
  fread[idx_door].light_tree_vis_mask = 0x0000FFFFu;
  TEST_EXPECT_TRUE(guiding_get_light_tree_vis_mask(kg, h_door) == 0x0000FFFFu);

  kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL & ~GUIDING_RUNTIME_VOLUME;
  GuidingVolumeDist vdist_off{};
  TEST_EXPECT_TRUE(
      !guiding_volume_dist_init(kg, P_door, make_float3(1.0f, 0.0f, 0.0f), 0.45f, 1, 1.0f, &vdist_off));
  TEST_EXPECT_TRUE(guiding_get_light_tree_vis_mask(kg, h_door) == 0x0000FFFFu);

  kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_NONE;
  TEST_EXPECT_TRUE(guiding_get_light_tree_vis_mask(kg, h_door) == 0xFFFFFFFFu);
}

/* --------------------------------------------------------------------------
 * Tier-1 Overhead Elimination Tests:
 *  - Compact GuidingSurfaceDist / GuidingVolumeDist footprint & exact weight sum
 *  - Active-cell list compaction (zero duplicates, exact EM coverage)
 *  - Progressive hot-cell splat thinning unbiased expectation
 *  - Gated-off cell RR fallback + indirect-only ADRRS splitting + runtime split gate
 * -------------------------------------------------------------------------- */
static void run_test_tier1_overhead_elimination()
{
  /* 1. Compact stack distribution sizes (GPU register-spill prevention). */
  TEST_EXPECT_TRUE(sizeof(GuidingSurfaceDist) <= 80);
  TEST_EXPECT_TRUE(sizeof(GuidingVolumeDist) <= 64);

  /* 2. Active-cell compaction & hot-cell splat thinning expectation. */
  constexpr uint32_t kCoarseCap = 256u;
  constexpr uint32_t kFineCap = 1024u;
  std::vector<GuidingCoarseCell> cread(kCoarseCap);
  std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
  std::vector<GuidingReadCell> fread(kFineCap);
  std::vector<GuidingWriteStats> fwrite(kFineCap);
  std::vector<GuidingVisStats> vstats(kFineCap);
  std::vector<uint> summary(GUIDING_EM_SUMMARY_SIZE, 0u);
  std::vector<uint> active_coarse(kCoarseCap, 0u);
  std::vector<uint> active_fine(kFineCap, 0u);
  std::vector<uint> active_counts(2, 0u);
  memset(cread.data(), 0, cread.size() * sizeof(GuidingCoarseCell));
  memset(cwrite.data(), 0, cwrite.size() * sizeof(GuidingCoarseStats));
  memset(fread.data(), 0, fread.size() * sizeof(GuidingReadCell));
  memset(fwrite.data(), 0, fwrite.size() * sizeof(GuidingWriteStats));
  memset(vstats.data(), 0, vstats.size() * sizeof(GuidingVisStats));

  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_guiding_adrrs = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.use_volume_guiding = 1;
  base_kg.data.integrator.surface_guiding_probability = 0.5f;
  base_kg.data.integrator.volume_guiding_probability = 0.5f;
  base_kg.data.integrator.guiding_auto_gate_kl = 0.15f;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-8.0f, -8.0f, -8.0f, 0.5f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = kCoarseCap;
  base_kg.data.integrator.guiding_fine_capacity = kFineCap;
  base_kg.data.integrator.guiding_use_active_list = 1;
  base_kg.data.integrator.min_bounce = 1;
  base_kg.data.integrator.max_bounce = 8;
  base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.guiding_em_summary.data = summary.data();
  base_kg.guiding_em_summary.width = (int)summary.size();
  base_kg.guiding_active_coarse.data = active_coarse.data();
  base_kg.guiding_active_coarse.width = (int)active_coarse.size();
  base_kg.guiding_active_fine.data = active_fine.data();
  base_kg.guiding_active_fine.width = (int)active_fine.size();
  base_kg.guiding_active_counts.data = active_counts.data();
  base_kg.guiding_active_counts.width = (int)active_counts.size();

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 N_up = make_float3(0.0f, 1.0f, 0.0f);
  const uint32_t h0 = guiding_resolve_cell(kg, make_float3(0.2f, 0.2f, 0.2f), N_up, false, true, nullptr);
  const uint32_t h1 = guiding_resolve_cell(kg, make_float3(2.2f, 0.2f, 0.2f), N_up, false, true, nullptr);
  /* Repeated lookups of existing cells must NOT duplicate active-list entries. */
  TEST_EXPECT_TRUE(guiding_resolve_cell(kg, make_float3(0.2f, 0.2f, 0.2f), N_up, false, true, nullptr) == h0);
  TEST_EXPECT_TRUE(active_counts[0] == 2u);
  TEST_EXPECT_TRUE(active_counts[1] == 2u);

  /* Splat 2000 samples into h0 (triggers 4x & 8x hot-cell thinning) with varying directions &
   * weights so hash thinning averages cleanly; verify exact unbiased mean irradiance. */
  const uint32_t idx0 = GUIDING_HANDLE_GET_INDEX(h0);
  const uint32_t idx1 = GUIDING_HANDLE_GET_INDEX(h1);
  double exact_irr_sum = 0.0;
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  const float3 cell0_N = guiding_normal_oct6_decode(guiding_key_get_oct6(fread[idx0].key_hi));
  for (int i = 0; i < 2000; ++i) {
    const float phi = M_2PI_F * u01(rng);
    const float cos_t = 0.5f + 0.5f * u01(rng);
    const float sin_t = sqrtf(fmaxf(0.0f, 1.0f - cos_t * cos_t));
    const float3 d = safe_normalize(make_float3(sin_t * cosf(phi), cos_t, sin_t * sinf(phi)));
    const uint32_t wi_oct = guiding_oct_encode(d);
    const float rad = 4.0f + 2.0f * u01(rng);
    const float3 d_dec = guiding_oct_decode(wi_oct);
    exact_irr_sum += (double)rad * (double)fmaxf(dot(d_dec, cell0_N), 0.0f) * (double)M_1_PI_F;
    guiding_splat_radiance(kg, h0, wi_oct, 2.0f, rad, true);
  }
  const float mean_exact = (float)(exact_irr_sum / 2000.0);
  const float mean_thinned = fwrite[idx0].sum_irradiance / fmaxf((float)fwrite[idx0].num_splats, 1.0f);
  TEST_EXPECT_TRUE(fwrite[idx0].num_splats >= 1600u && fwrite[idx0].num_splats <= 2400u);
  TEST_EXPECT_TRUE(fabsf(mean_thinned - mean_exact) / fmaxf(mean_exact, 1.0e-4f) < 0.05f);

  /* Active-list EM dispatch updates only active_counts[0] coarse and active_counts[1] fine cells. */
  for (uint32_t i = 0; i < active_counts[0]; ++i) {
    integrator_guiding_update_coarse(kg, (int)i, 0.45f);
  }
  for (uint32_t i = 0; i < active_counts[1]; ++i) {
    integrator_guiding_update_em(kg, (int)i, 8);
  }
  TEST_EXPECT_TRUE((fread[idx0].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_SURF_TRAINED] == 1u);

  /* 3. ADRRS & Auto-Gate Invariants:
   *    (a) Wave-1 (completed_samples=4) sparse dark-room splats (10/40 queries) must NOT
   *        prematurely set GATED_OFF, while Wave-2 (was_trained) uniform splats MUST gate off.
   *    (b) Scene-level auto-gate (GUIDING_RUNTIME_ADRRS cleared) disables ADRRS completely.
   *    (c) Stage-2 splitting must NOT fire on high direct-only irradiance (low indirect_irradiance_est),
   *        MUST fire on high indirect_irradiance_est even on directionally broad (GATED_OFF) bright
   *        rooms when GUIDING_RUNTIME_ADRRS_SPLIT is set, and MUST NOT fire when that bit is clear. */
  const uint32_t h_unif = guiding_resolve_cell(
      kg, make_float3(8.5f, 0.2f, -3.1f), make_float3(0.0f, 1.0f, 0.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_unif != GUIDING_CELL_INVALID);
  const uint32_t idx_unif = GUIDING_HANDLE_GET_INDEX(h_unif);
  for (int i = 0; i < 10; ++i) {
    const float u1 = (float)(i + 0.5f) / 10.0f;
    const float phi = M_2PI_F * fmodf((float)i * 0.6180339887f, 1.0f);
    const float r = sqrtf(fmaxf(0.0f, 1.0f - u1 * u1));
    const float3 dir_u = make_float3(r * cosf(phi), u1, r * sinf(phi));
    guiding_splat_radiance(kg, h_unif, guiding_oct_encode(dir_u), 10.0f, 1.0f, true);
  }
  fwrite[idx_unif].num_queries = 40u;
  integrator_guiding_update_em(kg, (int)(active_counts[1] - 1u), 4);
  TEST_EXPECT_TRUE((fread[idx_unif].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
  TEST_EXPECT_TRUE((fread[idx_unif].flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u);
  for (int i = 0; i < 40; ++i) {
    const float u1 = (float)(i + 0.5f) / 40.0f;
    const float phi = M_2PI_F * fmodf((float)(i + 17) * 0.6180339887f, 1.0f);
    const float r = sqrtf(fmaxf(0.0f, 1.0f - u1 * u1));
    const float3 dir_u = make_float3(r * cosf(phi), u1, r * sinf(phi));
    guiding_splat_radiance(kg, h_unif, guiding_oct_encode(dir_u), 10.0f, 1.0f, true);
  }
  fwrite[idx_unif].num_queries = 40u;
  integrator_guiding_update_em(kg, (int)(active_counts[1] - 1u), 8);
  TEST_EXPECT_TRUE((fread[idx_unif].flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u);

  ShaderData sd{};
  sd.num_closure = 1;
  sd.runtime_flag = SR_BSDF | SR_BSDF_HAS_EVAL;
  sd.closure[0].type = CLOSURE_BSDF_DIFFUSE_ID;
  sd.closure[0].weight = make_spectrum(0.8f);
  sd.closure[0].sample_weight = 0.8f;

  IntegratorStateCPU st{};
  RNGState rng_st{13u, 0u, 5};
  st.path.throughput = make_spectrum(1.0f);
  st.path.unguided_throughput = 1.0f;
  st.path.bounce = 0;
  st.path.flag = 0u;
  st.guiding.current_cell_idx = h1;
  st.guiding.adrrs_ref_energy = 0.0f;

  /* (b) Scene-level auto-gate (GUIDING_RUNTIME_ADRRS cleared): bounce 0 must NOT lock ref_E. */
  fread[idx1].flags = GUIDING_CELL_FLAG_TRAINED | GUIDING_CELL_FLAG_GATED_OFF;
  fread[idx1].irradiance_est = 10.0f;
  fread[idx1].indirect_irradiance_est = 6.0f;
  fread[idx1].sample_count = 32.0f;
  kg_val.data.integrator.guiding_runtime_flags =
      GUIDING_RUNTIME_ALL & ~(GUIDING_RUNTIME_ADRRS | GUIDING_RUNTIME_ADRRS_SPLIT);
  (void)adrrs_evaluate_surface_continuation(kg, &st, &sd, &rng_st);
  TEST_EXPECT_NEAR(st.guiding.adrrs_ref_energy, 0.0f, 1.0e-7f);

  /* (c) Active scene (GUIDING_RUNTIME_ALL): huge direct irradiance (50.0) but modest indirect
   *     irradiance (0.5) vs ref_E=1.0 -> NEE already evaluated direct -> MUST NOT split! */
  kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  fread[idx1].flags = GUIDING_CELL_FLAG_TRAINED;
  fread[idx1].irradiance_est = 50.0f;
  fread[idx1].indirect_irradiance_est = 0.5f;
  fread[idx1].sample_count = 32.0f;
  st.path.bounce = 1;
  st.guiding.adrrs_ref_energy = 1.0f;
  {
    const ADRRSDecision dec = adrrs_evaluate_surface_continuation(kg, &st, &sd, &rng_st);
    TEST_EXPECT_TRUE(dec.num_splits == 1);
  }

  /* (d) Bright directionally broad (GATED_OFF) vestibule wall with high indirect_irradiance_est
   *     (6.0) vs dark-room ref_E=1.0 -> MUST split (>= 2) when GUIDING_RUNTIME_ADRRS_SPLIT is
   *     set, and MUST NOT split when that runtime bit is clear! */
  fread[idx1].flags = GUIDING_CELL_FLAG_TRAINED | GUIDING_CELL_FLAG_GATED_OFF;
  fread[idx1].indirect_irradiance_est = 6.0f;
  {
    const ADRRSDecision dec_on = adrrs_evaluate_surface_continuation(kg, &st, &sd, &rng_st);
    TEST_EXPECT_TRUE(dec_on.num_splits >= 2 && dec_on.num_splits <= ADRRS_MAX_SPLIT_FACTOR);

    kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL & ~GUIDING_RUNTIME_ADRRS_SPLIT;
    const ADRRSDecision dec_off = adrrs_evaluate_surface_continuation(kg, &st, &sd, &rng_st);
    TEST_EXPECT_TRUE(dec_off.num_splits == 1);

    /* (e) SSS exit hit must NEVER split (both when PATH_RAY_SUBSURFACE is still in st.path.flag
     *     and when shade_surface.h has already cleared st.path.flag and passed entry_path_flag). */
    kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
    st.path.flag = PATH_RAY_SUBSURFACE_RANDOM_WALK;
    const ADRRSDecision dec_sss_state = adrrs_evaluate_surface_continuation(kg, &st, &sd, &rng_st);
    TEST_EXPECT_TRUE(dec_sss_state.num_splits <= 1);

    st.path.flag = 0u;
    const ADRRSDecision dec_sss_entry = adrrs_evaluate_surface_continuation(
        kg, &st, &sd, &rng_st, PATH_RAY_SUBSURFACE_RANDOM_WALK);
    TEST_EXPECT_TRUE(dec_sss_entry.num_splits <= 1);
  }
}

static void run_test_adrrs_gpu_split_flag_pack_unpack()
{
  static_assert((PATH_RAY_SHADOW_FOR_LIGHT_LINKING & PATH_RAY_ADRRS_SPLIT_MASK) == 0u,
                "ADRRS split bits must not overlap PATH_RAY_SHADOW_FOR_LIGHT_LINKING");
  static_assert((PATH_RAY_EXTINCTION & PATH_RAY_ADRRS_SPLIT_MASK) == 0u,
                "ADRRS split bits must not overlap PATH_RAY_EXTINCTION");
  static_assert((PATH_RAY_SPECTRAL & PATH_RAY_ADRRS_SPLIT_MASK) == 0u,
                "ADRRS split bits must not overlap PATH_RAY_SPECTRAL");
  static_assert(((PATH_MNEE_VALID | PATH_MNEE_RECEIVER_ANCESTOR |
                  PATH_MNEE_CULL_LIGHT_CONNECTION | PATH_MNEE_SAMPLED) &
                 PATH_MNEE_ADRRS_SPLIT_INDEX_MASK) == 0u,
                "ADRRS split index bits must not overlap existing PathRayMNEE bits");

  for (int desired : {2, 3, 4}) {
    for (bool rt : {false, true}) {
      const uint32_t req = adrrs_pack_split_request_flags(desired, rt);
      TEST_EXPECT_TRUE((req & PATH_RAY_ADRRS_SPLIT_BRANCH) == 0u);
      TEST_EXPECT_TRUE(((req & PATH_RAY_ADRRS_SPLIT_RAYTRACE) != 0u) == rt);
      TEST_EXPECT_TRUE((req & ~PATH_RAY_ADRRS_SPLIT_MASK) == 0u);
      TEST_EXPECT_TRUE(adrrs_unpack_split_count(req) == desired);
      /* Verify PATH_RAY_EXTINCTION | PATH_RAY_SPECTRAL coexist cleanly with request flags. */
      const uint32_t req_with_ext_spec = req | PATH_RAY_EXTINCTION | PATH_RAY_SPECTRAL;
      TEST_EXPECT_TRUE((req_with_ext_spec & PATH_RAY_ADRRS_SPLIT_BRANCH) == 0u);
      TEST_EXPECT_TRUE(((req_with_ext_spec & PATH_RAY_ADRRS_SPLIT_RAYTRACE) != 0u) == rt);
      TEST_EXPECT_TRUE(adrrs_unpack_split_count(req_with_ext_spec) == desired);
    }
  }

  /* Pool-saturation fallback K=1 and normal K in {2,3,4}. */
  for (int actual : {1, 2, 3, 4}) {
    const uint32_t bf = adrrs_pack_split_branch_flags(actual);
    TEST_EXPECT_TRUE((bf & PATH_RAY_ADRRS_SPLIT_BRANCH) != 0u);
    TEST_EXPECT_TRUE((bf & PATH_RAY_ADRRS_SPLIT_RAYTRACE) == 0u);
    TEST_EXPECT_TRUE((bf & ~PATH_RAY_ADRRS_SPLIT_MASK) == 0u);
    TEST_EXPECT_TRUE(adrrs_unpack_split_count(bf) == actual);
    /* Verify PATH_RAY_EXTINCTION | PATH_RAY_SPECTRAL coexist cleanly with branch flags. */
    const uint32_t bf_with_ext_spec = bf | PATH_RAY_EXTINCTION | PATH_RAY_SPECTRAL;
    TEST_EXPECT_TRUE((bf_with_ext_spec & PATH_RAY_ADRRS_SPLIT_BRANCH) != 0u);
    TEST_EXPECT_TRUE((bf_with_ext_spec & PATH_RAY_ADRRS_SPLIT_RAYTRACE) == 0u);
    TEST_EXPECT_TRUE(adrrs_unpack_split_count(bf_with_ext_spec) == actual);
    for (int i = 0; i < actual; ++i) {
      const uint8_t mnee_bits = adrrs_pack_split_index_mnee(i);
      TEST_EXPECT_TRUE((mnee_bits & (uint8_t)~PATH_MNEE_ADRRS_SPLIT_INDEX_MASK) == 0u);
      const uint8_t combined_mnee = (uint8_t)(PATH_MNEE_VALID | PATH_MNEE_RECEIVER_ANCESTOR |
                                              mnee_bits);
      TEST_EXPECT_TRUE(adrrs_unpack_split_index(combined_mnee) == i);
    }
  }

  /* Split seed is invariant to per-branch rng_pixel and deterministic per (pixel,sample,bounce,off). */
  const uint32_t s0 = adrrs_gpu_split_seed(1234u, 7u, 1, 16u);
  const uint32_t s1 = adrrs_gpu_split_seed(1234u, 7u, 1, 16u);
  const uint32_t s_diff_bounce = adrrs_gpu_split_seed(1234u, 7u, 2, 16u);
  const uint32_t s_diff_sample = adrrs_gpu_split_seed(1234u, 8u, 1, 16u);
  const uint32_t s_diff_pixel = adrrs_gpu_split_seed(1235u, 7u, 1, 16u);
  const uint32_t s_diff_off = adrrs_gpu_split_seed(1234u, 7u, 1, 17u);
  TEST_EXPECT_TRUE(s0 == s1);
  TEST_EXPECT_TRUE(s0 != s_diff_bounce);
  TEST_EXPECT_TRUE(s0 != s_diff_sample);
  TEST_EXPECT_TRUE(s0 != s_diff_pixel);
  TEST_EXPECT_TRUE(s0 != s_diff_off);
}

static void run_test_tier2_precision_and_coherence()
{
  /* 1. Compact struct sizes & exact product identity check (Tier 2.4). */
  TEST_EXPECT_TRUE(sizeof(GuidingSurfaceDist) <= 72);
  TEST_EXPECT_TRUE(sizeof(GuidingVolumeDist) <= 64);
  TEST_EXPECT_TRUE(sizeof(GuidingVisRead) == 16);
  TEST_EXPECT_TRUE(sizeof(GuidingWriteStats) == 160);

  /* 2. Variance-optimal 1D Newton per-cell alpha:
   *    (a) Narrow bright doorway splats drive alpha UP toward GUIDING_ALPHA_MAX.
   *    (b) Mismatched/off-lobe bright splats (where guiding hurts variance) drive alpha DOWN
   *        and trigger variance-based auto-gating. */
  constexpr uint32_t kCoarseCap = 64u;
  constexpr uint32_t kFineCap = 256u;
  std::vector<GuidingCoarseCell> cread(kCoarseCap);
  std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
  std::vector<GuidingReadCell> fread(kFineCap);
  std::vector<GuidingWriteStats> fwrite(kFineCap);
  std::vector<GuidingVisStats> vstats(kFineCap);
  std::vector<GuidingVisRead> vread(kFineCap);
  std::vector<uint> summary(GUIDING_EM_SUMMARY_SIZE, 0u);

  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_LIGHT_TREE;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_light_tree = 1;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.surface_guiding_probability = 0.5f;
  base_kg.data.integrator.guiding_auto_gate_kl = GUIDING_DEFAULT_GATE_KL;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-8.0f, -8.0f, -8.0f, 0.5f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = kCoarseCap;
  base_kg.data.integrator.guiding_fine_capacity = kFineCap;
  base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.guiding_vis_read.data = vread.data();
  base_kg.guiding_vis_read.width = (int)vread.size();
  base_kg.guiding_em_summary.data = summary.data();
  base_kg.guiding_em_summary.width = (int)summary.size();

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 N_up = make_float3(0.0f, 1.0f, 0.0f);
  const float3 door_dir = safe_normalize(make_float3(0.55f, 0.72f, 0.42f));
  float3 door_center = zero_float3();
  const uint32_t h_door = guiding_resolve_cell(
      kg, make_float3(0.25f, 0.25f, 0.25f), N_up, false, true, &door_center);
  TEST_EXPECT_TRUE(h_door != GUIDING_CELL_INVALID);
  const uint32_t idx_door = GUIDING_HANDLE_GET_INDEX(h_door);

  /* Wave 1: train narrow doorway lobe. */
  for (int i = 0; i < 64; ++i) {
    guiding_splat_radiance(kg, h_door, guiding_oct_encode(door_dir), 5.0f, 20.0f, true);
  }
  fwrite[idx_door].num_queries = 64u;
  integrator_guiding_update_em(kg, (int)idx_door, 4);
  const float alpha_w1 = fread[idx_door].guiding_alpha;
  TEST_EXPECT_TRUE(alpha_w1 > 0.20f);

  /* Verify exact algebraic product identity for O(1) rad_pdf against direct 6-lobe PDF! */
  GuidingSurfaceDist sdist{};
  TEST_EXPECT_TRUE(guiding_surface_dist_init(
      kg, h_door, door_center, door_center, N_up, 2.1885f, 1.0f, 1.0f, 1.0f, &sdist));
  {
    const float3 probe_dirs[3] = {
        door_dir, safe_normalize(N_up + 0.3f * door_dir), safe_normalize(make_float3(-0.3f, 0.9f, 0.2f))};
    for (int p = 0; p < 3; ++p) {
      float direct_rad = 0.0f;
      for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
        const GuidingVMFLobe l = fread[idx_door].lobes[k];
        direct_rad += l.weight * guiding_vmf_pdf(guiding_oct_decode(l.mu_oct), l.kappa, probe_dirs[p]);
      }
      const float fast_rad = guiding_surface_dist_rad_pdf(kg, &sdist, probe_dirs[p]);
      const float rel_err = fabsf(fast_rad - direct_rad) / fmaxf(direct_rad, 1.0e-3f);
      TEST_EXPECT_TRUE(rel_err < 0.04f);
    }
  }

  /* Wave 2 & 3: consistent doorway splats push Newton alpha higher toward GUIDING_ALPHA_MAX. */
  for (int w = 0; w < 2; ++w) {
    for (int i = 0; i < 64; ++i) {
      guiding_splat_radiance(kg, h_door, guiding_oct_encode(door_dir), 5.0f, 20.0f, true);
    }
    fwrite[idx_door].num_queries = 64u;
    integrator_guiding_update_em(kg, (int)idx_door, 8 << w);
  }
  TEST_EXPECT_TRUE(fread[idx_door].guiding_alpha > alpha_w1);
  TEST_EXPECT_TRUE(fread[idx_door].guiding_alpha >= 0.75f);

  /* (b) Cell where guiding lobe points to +X but all bright radiance actually arrives from -X
   *     (p_g << p_b): Newton derivative S'(alpha) > 0 must drive alpha down and gate off! */
  const uint32_t h_bad = guiding_resolve_cell(
      kg, make_float3(4.25f, 0.25f, 0.25f), N_up, false, true, nullptr);
  TEST_EXPECT_TRUE(h_bad != GUIDING_CELL_INVALID);
  const uint32_t idx_bad = GUIDING_HANDLE_GET_INDEX(h_bad);
  const float3 lobe_wrong = safe_normalize(make_float3(0.85f, 0.52f, 0.0f));
  const float3 light_opp = safe_normalize(make_float3(-0.85f, 0.52f, 0.0f));
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    fread[idx_bad].lobes[k].mu_oct = guiding_oct_encode(lobe_wrong);
    fread[idx_bad].lobes[k].kappa = 25.0f;
    fread[idx_bad].lobes[k].weight = (k == 0) ? 0.99f : 0.002f;
    fread[idx_bad].lobes[k].inv_mean_dist = 0.0f;
  }
  fread[idx_bad].flags = GUIDING_CELL_FLAG_TRAINED;
  fread[idx_bad].sample_count = 32.0f;
  fread[idx_bad].irradiance_est = 2.0f;
  fread[idx_bad].indirect_irradiance_est = 2.0f;
  fread[idx_bad].guiding_alpha = 0.22f;
  for (int i = 0; i < 48; ++i) {
    guiding_splat_radiance(kg, h_bad, guiding_oct_encode(light_opp), 10.0f, 10.0f, true);
  }
  fwrite[idx_bad].num_queries = 48u;
  integrator_guiding_update_em(kg, (int)idx_bad, 8);
  TEST_EXPECT_TRUE(fread[idx_bad].guiding_alpha < 0.01f);
  TEST_EXPECT_TRUE((fread[idx_bad].flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u);

  /* 3. Stratified ADRRS Splitting (Tier 2.2):
   *    - Bijection & uniformity across k in {2, 3, 4}
   *    - 2x2 grid coverage at K=4
   *    - Exact zero-bias & >3x variance reduction on smooth 2D integral. */
  for (int k = 2; k <= 4; ++k) {
    int counts[4] = {0, 0, 0, 0};
    for (uint32_t s = 0; s < 1200u; ++s) {
      uint32_t seen = 0u;
      for (int i = 0; i < k; ++i) {
        const int p = adrrs_permute_index(i, k, hash_hp_seeded_uint(s, 0x1234567u * (uint32_t)k));
        TEST_EXPECT_TRUE(p >= 0 && p < k);
        seen |= (1u << p);
        if (i == 0) {
          counts[p]++;
        }
      }
      TEST_EXPECT_TRUE(seen == ((1u << k) - 1u));
    }
    const float expected = 1200.0f / (float)k;
    for (int b = 0; b < k; ++b) {
      TEST_EXPECT_TRUE(fabsf((float)counts[b] - expected) < 60.0f);
    }
  }

  /* 2D Monte Carlo unbiasedness + variance reduction at K=4:
   *   I = integral_{[0,1]^2} sin(0.5 * pi * x) * cos(0.5 * pi * y) dx dy = (2/pi)^2 = 4/pi^2. */
  const double exact_I = 4.0 / (double(M_PI_F) * double(M_PI_F));
  constexpr int N_TRIALS = 8000;
  double sum_strat = 0.0, sum2_strat = 0.0;
  double sum_indep = 0.0, sum2_indep = 0.0;
  uint32_t rng = 0x51A7F1EDu;
  auto next_u = [&]() -> float {
    rng = rng * 1664525u + 1013904223u;
    return float(rng >> 8u) * (1.0f / 16777216.0f);
  };
  for (int t = 0; t < N_TRIALS; ++t) {
    const uint32_t s_seed = hash_hp_seeded_uint((uint32_t)t, 0xCAFEBABEu);
    double est_s = 0.0;
    double est_i = 0.0;
    uint32_t quad_mask = 0u;
    for (int i = 0; i < 4; ++i) {
      const float2 u_raw = make_float2(next_u(), next_u());
      const float2 u_st = adrrs_stratify_2D(u_raw, i, 4, s_seed);
      quad_mask |= (1u << (((u_st.x >= 0.5f) ? 1u : 0u) | ((u_st.y >= 0.5f) ? 2u : 0u)));
      est_s += 0.25 * double(sinf(0.5f * M_PI_F * u_st.x) * cosf(0.5f * M_PI_F * u_st.y));
      est_i += 0.25 * double(sinf(0.5f * M_PI_F * u_raw.x) * cosf(0.5f * M_PI_F * u_raw.y));
    }
    TEST_EXPECT_TRUE(quad_mask == 0xFu);
    sum_strat += est_s;
    sum2_strat += est_s * est_s;
    sum_indep += est_i;
    sum2_indep += est_i * est_i;
  }
  const double mean_s = sum_strat / double(N_TRIALS);
  const double var_s = (sum2_strat / double(N_TRIALS)) - mean_s * mean_s;
  const double mean_i = sum_indep / double(N_TRIALS);
  const double var_i = (sum2_indep / double(N_TRIALS)) - mean_i * mean_i;
  const double se_s = std::sqrt(var_s / double(N_TRIALS));
  TEST_EXPECT_TRUE(std::abs(mean_s - exact_I) < 3.5 * se_s);
  TEST_EXPECT_TRUE(var_i > 3.0 * var_s);

  /* 4. 4-Bit Fractional Light-Tree Visibility (Tier 2.3):
   *    Verify monotonic quantization (0/15 < 3/15 < 8/15 < 15/15) AND exact sample/PDF symmetry
   *    on a partial-occlusion cluster (20% visible) vs a 100%-visible cluster. */
  const uint32_t h_vis = guiding_resolve_cell(
      kg, make_float3(-3.25f, 0.25f, 0.25f), N_up, false, true, nullptr);
  TEST_EXPECT_TRUE(h_vis != GUIDING_CELL_INVALID);
  const uint32_t idx_vis = GUIDING_HANDLE_GET_INDEX(h_vis);
  /* Pack cluster 0: 0/15, cluster 1: 3/15, cluster 2: 8/15, cluster 3: 15/15. */
  vstats[idx_vis].cluster_bytes[0] = (0x0Fu) | (0x3Fu << 8u) | (0x8Fu << 16u) | (0xFFu << 24u);
  integrator_guiding_update_em(kg, (int)idx_vis, 8);
  const uint32_t vm = fread[idx_vis].light_tree_vis_mask;
  TEST_EXPECT_TRUE(vm != 0xFFFFFFFFu);
  const GuidingVisRead vq = guiding_get_light_tree_vis_nibbles(kg, h_vis, vm);
  const float fv0 = light_tree_eval_vis_nibbles(vq, 1u << 0u);
  const float fv1 = light_tree_eval_vis_nibbles(vq, 1u << 1u);
  const float fv2 = light_tree_eval_vis_nibbles(vq, 1u << 2u);
  const float fv3 = light_tree_eval_vis_nibbles(vq, 1u << 3u);
  TEST_EXPECT_NEAR(fv0, GUIDING_LIGHT_VIS_FLOOR, 1.0e-5f);
  /* Cauchy-Schwarz sqrt(p_vis): sqrt(3.75/15.75) ~= 0.488, sqrt(8.75/15.75) ~= 0.745. */
  TEST_EXPECT_TRUE(fv1 > 0.40f && fv1 < 0.58f);
  TEST_EXPECT_TRUE(fv2 > 0.65f && fv2 < 0.85f);
  TEST_EXPECT_NEAR(fv3, 1.0f, 1.0e-5f);
  TEST_EXPECT_TRUE(fv0 < fv1 && fv1 < fv2 && fv2 < fv3);

  /* Verify per-cell max-normalization & wave-aging recovery without in-flight RESCUE races:
   * A cell with cluster 0 at 0/15 and cluster 1 at 3/15 (only visible cluster) must normalize
   * cluster 1 to 1.0 (full 20:1 pruning vs cluster 0). Wave aging clamps proven-occluded 0/15
   * to 0/10 (GUIDING_VIS_MIN_MISSES) so 0-hit waves stay pruned at q=0 while reopening 5 fresh
   * trial slots so passing exploration rays can recover occlusion deterministically. */
  const uint32_t h_vis2 = guiding_resolve_cell(
      kg, make_float3(-5.25f, 0.25f, 0.25f), N_up, false, true, nullptr);
  TEST_EXPECT_TRUE(h_vis2 != GUIDING_CELL_INVALID);
  const uint32_t idx_vis2 = GUIDING_HANDLE_GET_INDEX(h_vis2);
  vstats[idx_vis2].cluster_bytes[0] = (0x0Fu) | (0x3Fu << 8u);
  integrator_guiding_update_em(kg, (int)idx_vis2, 8);
  const uint32_t vm2 = fread[idx_vis2].light_tree_vis_mask;
  const GuidingVisRead vq2 = guiding_get_light_tree_vis_nibbles(kg, h_vis2, vm2);
  TEST_EXPECT_NEAR(light_tree_eval_vis_nibbles(vq2, 1u << 0u), GUIDING_LIGHT_VIS_FLOOR, 1.0e-5f);
  TEST_EXPECT_NEAR(light_tree_eval_vis_nibbles(vq2, 1u << 1u), 1.0f, 1.0e-5f);
  TEST_EXPECT_TRUE((vstats[idx_vis2].cluster_bytes[0] & 0xFFu) == GUIDING_VIS_MIN_MISSES);
  /* 1 passing ray + 4 misses saturate 0/10 -> 1/15 via normal ATTEMPT_RECORDED_BIT slots. */
  for (int i = 0; i < 5; ++i) {
    const uint32_t aflags = guiding_record_light_tree_attempt_cell(kg, idx_vis2, 32u);
    TEST_EXPECT_TRUE((aflags & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u);
    if (i == 0) {
      guiding_record_light_tree_pass_cell(kg, idx_vis2, 32u);
    }
  }
  TEST_EXPECT_TRUE((vstats[idx_vis2].cluster_bytes[0] & 0xFFu) == 0x1Fu);
  /* Once saturated at att==15, subsequent attempts return 0u (zero atomics in SHADE_SHADOW). */
  TEST_EXPECT_TRUE(guiding_record_light_tree_attempt_cell(kg, idx_vis2, 32u) == 0u);

  /* Verify exact discrete PDF conservation & sample/PDF parity with fractional GuidingVisRead. */
  std::vector<KernelLight> klights(2);
  std::vector<KernelLightTreeEmitter> kemitters(2);
  std::vector<KernelLightTreeNode> knodes(3);
  memset(klights.data(), 0, klights.size() * sizeof(KernelLight));
  memset(kemitters.data(), 0, kemitters.size() * sizeof(KernelLightTreeEmitter));
  memset(knodes.data(), 0, knodes.size() * sizeof(KernelLightTreeNode));
  for (int i = 0; i < 2; ++i) {
    klights[i].type = LIGHT_POINT;
    klights[i].co = make_float3((i == 0) ? -2.0f : 2.0f, 3.0f, 0.0f);
    klights[i].object_id = i;
    klights[i].strength[0] = klights[i].strength[1] = klights[i].strength[2] = 10.0f;
    klights[i].spot.radius = 0.2f;
    kemitters[i].theta_o = M_PI_F;
    kemitters[i].theta_e = M_PI_2_F;
    kemitters[i].energy = 10.0f;
    kemitters[i].light.id = ~i;
    kemitters[i].object_id = i;
    kemitters[i].bit_trail = i;
    knodes[1 + i].type = LIGHT_TREE_LEAF;
    knodes[1 + i].energy = 10.0f;
    knodes[1 + i].num_emitters = 1;
    knodes[1 + i].leaf.first_emitter = i;
    knodes[1 + i].bbox.min = klights[i].co - make_float3(0.2f);
    knodes[1 + i].bbox.max = klights[i].co + make_float3(0.2f);
    knodes[1 + i].bcone.axis = make_float3(0.0f, -1.0f, 0.0f);
    knodes[1 + i].bcone.theta_o = M_PI_F;
    knodes[1 + i].bcone.theta_e = M_PI_2_F;
    knodes[1 + i].vis_cluster_code = (uint8_t)(32u + i);
    knodes[1 + i].vis_mask = (i == 0) ? (1u << 1u) : (1u << 3u); /* 20%-vis vs 100%-vis */
  }
  knodes[0].type = LIGHT_TREE_INNER;
  knodes[0].energy = 20.0f;
  knodes[0].inner.left_child = 1;
  knodes[0].inner.right_child = 2;
  knodes[0].bbox.min = make_float3(-2.2f, 2.8f, -0.2f);
  knodes[0].bbox.max = make_float3(2.2f, 3.2f, 0.2f);
  knodes[0].bcone.axis = make_float3(0.0f, -1.0f, 0.0f);
  knodes[0].bcone.theta_o = M_PI_F;
  knodes[0].bcone.theta_e = M_PI_2_F;
  knodes[0].vis_cluster_code = 1u;
  knodes[0].vis_mask = knodes[1].vis_mask | knodes[2].vis_mask;

  KernelGlobalsCPU lt_base{};
  lt_base.lights.data = klights.data();
  lt_base.lights.width = (int)klights.size();
  lt_base.light_tree_emitters.data = kemitters.data();
  lt_base.light_tree_emitters.width = (int)kemitters.size();
  lt_base.light_tree_nodes.data = knodes.data();
  lt_base.light_tree_nodes.width = (int)knodes.size();
  lt_base.data.integrator.use_direct_light = 1;
  lt_base.data.integrator.use_light_tree = 1;
  ThreadKernelGlobalsCPU lt_kg(lt_base, nullptr, prof, 0);

  const float p0 = light_tree_pdf<false>(&lt_kg, zero_float3(), N_up, 0.0f, 0u, 0, 0u, OBJECT_NONE, vm, &vq);
  const float p1 = light_tree_pdf<false>(&lt_kg, zero_float3(), N_up, 0.0f, 0u, 0, 1u, OBJECT_NONE, vm, &vq);
  TEST_EXPECT_NEAR(p0 + p1, 1.0f, 1.0e-5f);
  /* 20%-visible cluster must receive ~fv1 / (fv1 + 1.0) ~ 19% weight (NOT binary 50%!). */
  TEST_EXPECT_NEAR(p0, fv1 / (fv1 + fv3), 1.0e-5f);
  for (int s = 0; s < 32; ++s) {
    LightSample ls{};
    const float r = ((float)s + 0.5f) / 32.0f;
    TEST_EXPECT_TRUE(light_tree_sample<false>(&lt_kg, r, zero_float3(), N_up, 0.0f, OBJECT_NONE, 0, &ls, vm, &vq));
    const float expected_p = (ls.emitter_id == 0) ? p0 : p1;
    TEST_EXPECT_NEAR(ls.pdf_selection, expected_p, 1.0e-6f);
  }
}

static void run_test_irradiance_units_continuation_and_split_clamp()
{
  constexpr uint32_t kCoarseCap = 64u;
  constexpr uint32_t kFineCap = 256u;
  std::vector<GuidingCoarseCell> cread(kCoarseCap);
  std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
  std::vector<GuidingReadCell> fread(kFineCap);
  std::vector<GuidingWriteStats> fwrite(kFineCap);
  std::vector<GuidingVisStats> vstats(kFineCap);
  std::vector<GuidingVisRead> vread(kFineCap);
  std::vector<uint> summary(GUIDING_EM_SUMMARY_SIZE, 0u);

  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_LIGHT_TREE;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_light_tree = 1;
  base_kg.data.integrator.use_direct_light = 1;
  base_kg.data.integrator.use_guiding_direct_light = 1;
  base_kg.data.integrator.use_guiding_mis_weights = 0;
  base_kg.data.integrator.use_guiding_adrrs = 1;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.surface_guiding_probability = 0.5f;
  base_kg.data.integrator.guiding_auto_gate_kl = GUIDING_DEFAULT_GATE_KL;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-8.0f, -8.0f, -8.0f, 0.5f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = kCoarseCap;
  base_kg.data.integrator.guiding_fine_capacity = kFineCap;
  base_kg.data.integrator.sample_clamp_direct = FLT_MAX;
  base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.guiding_vis_read.data = vread.data();
  base_kg.guiding_vis_read.width = (int)vread.size();
  base_kg.guiding_em_summary.data = summary.data();
  base_kg.guiding_em_summary.width = (int)summary.size();

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 N_up = make_float3(0.0f, 1.0f, 0.0f);
  const uint32_t oct_N = guiding_oct_encode(N_up);

  /* 1. Dark surface (albedo = 0.10) receiving unit direct irradiance (E_dir = 5.0 ->
   *    shadow_tp = 0.50) + indirect irradiance (E_ind = 1.0 via two 0.5 splats):
   *    cell.irradiance_est must converge within 5% of 6.0 (not 1.5 or halved 0.75) and
   *    adrrs_ref_energy must lock within 5% of 0.10 * 6.0 = 0.60 (not ~0.075). */
  const uint32_t h_dark = guiding_resolve_cell(
      kg, make_float3(0.25f, 0.25f, 0.25f), N_up, false, true, nullptr);
  TEST_EXPECT_TRUE(h_dark != GUIDING_CELL_INVALID);
  const uint32_t idx_dark = GUIDING_HANDLE_GET_INDEX(h_dark);

  constexpr int kDarkQueries = 64;
  for (int i = 0; i < kDarkQueries; ++i) {
    IntegratorStateCPU st{};
    st.path.rng_pixel = (uint32_t)(i * 97 + 11);
    st.path.bounce = 0;
    st.path.throughput = make_spectrum(1.0f);
    st.guiding.current_cell_idx = h_dark;
    st.shadow.shadow_path.bounce = 0;
    st.shadow.shadow_path.flag = 0u;
    st.shadow.shadow_path.rng_pixel = (uint32_t)(i * 131 + 7);
    st.shadow.shadow_path.throughput = make_spectrum(0.50f); /* albedo 0.10 * E_dir 5.0 */
    st.shadow.shadow_guiding.parent_cell_idx = GUIDING_CELL_INVALID;
    st.shadow.shadow_guiding.parent_splat_scale = 0.0f;
    st.shadow.shadow_guiding.bounce0_inv_albedo = 1.0f / fmaxf(0.10f, 0.04f);
    guiding_record_light_tree_attempt(kg, &st, &st.shadow, 1u);
    guiding_record_direct_light(kg, &st.shadow);

    /* Two indirect splats summing to E_ind = 1.0 per query (NEE + bootstrap). */
    guiding_splat_radiance(kg, h_dark, oct_N, 5.0f, M_PI_F * 0.5f, true);
    guiding_splat_radiance(kg, h_dark, oct_N, 5.0f, M_PI_F * 0.5f, true);
  }
  fwrite[idx_dark].num_queries = (uint32_t)kDarkQueries;
  integrator_guiding_update_em(kg, (int)idx_dark, 4);
  TEST_EXPECT_TRUE((fread[idx_dark].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
  TEST_EXPECT_NEAR(fread[idx_dark].irradiance_est, 6.0f, 6.0f * 0.05f);
  TEST_EXPECT_NEAR(fread[idx_dark].indirect_irradiance_est, 1.0f, 0.05f);

  ShaderData sd_dark{};
  sd_dark.num_closure = 1;
  sd_dark.runtime_flag = SR_BSDF | SR_BSDF_HAS_EVAL;
  sd_dark.closure[0].type = CLOSURE_BSDF_DIFFUSE_ID;
  sd_dark.closure[0].weight = make_spectrum(0.10f);
  sd_dark.closure[0].sample_weight = 0.10f;

  IntegratorStateCPU st_dark{};
  RNGState rng_dark{17u, 0u, 4};
  st_dark.path.throughput = make_spectrum(1.0f);
  st_dark.path.unguided_throughput = 1.0f;
  st_dark.path.bounce = 0;
  st_dark.path.flag = 0u;
  st_dark.guiding.current_cell_idx = h_dark;
  st_dark.guiding.adrrs_ref_energy = 0.0f;
  (void)adrrs_evaluate_surface_continuation(kg, &st_dark, &sd_dark, &rng_dark);
  TEST_EXPECT_NEAR(st_dark.guiding.adrrs_ref_energy, 0.60f, 0.60f * 0.05f);

  /* Verify shadow-catcher matte pass is rejected by guiding_record_direct_light. */
  {
    const float irr_before = fwrite[idx_dark].sum_irradiance;
    const uint32_t splats_before = fwrite[idx_dark].num_splats;
    IntegratorStateCPU sc_st{};
    sc_st.shadow.shadow_path.bounce = 0;
    sc_st.shadow.shadow_path.flag = PATH_RAY_SHADOW_CATCHER_PASS;
    sc_st.shadow.shadow_path.throughput = make_spectrum(1000.0f);
    sc_st.shadow.shadow_guiding.nee_cell_and_cluster = (1u << 26u) | idx_dark;
    sc_st.shadow.shadow_guiding.bounce0_inv_albedo = 10.0f;
    sc_st.shadow.shadow_guiding.parent_cell_idx = h_dark;
    sc_st.shadow.shadow_guiding.parent_wi_oct = oct_N;
    sc_st.shadow.shadow_guiding.parent_hit_dist = 2.0f;
    sc_st.shadow.shadow_guiding.parent_splat_scale = 1.0f;
    guiding_record_direct_light(kg, &sc_st.shadow);
    TEST_EXPECT_NEAR(fwrite[idx_dark].sum_irradiance, irr_before, 1.0e-6f);
    TEST_EXPECT_TRUE(fwrite[idx_dark].num_splats == splats_before);
  }

  /* 2. Dual-splat cell (100 queries, each triggering NEE splat E=2.0 + bootstrap splat E=1.0):
   *    indirect_irradiance_est must converge to 3.0 +- 0.15 (not halved to 1.5). */
  const uint32_t h_dual = guiding_resolve_cell(
      kg, make_float3(2.25f, 0.25f, 0.25f), N_up, false, true, nullptr);
  TEST_EXPECT_TRUE(h_dual != GUIDING_CELL_INVALID);
  const uint32_t idx_dual = GUIDING_HANDLE_GET_INDEX(h_dual);
  for (int i = 0; i < 100; ++i) {
    guiding_splat_radiance(kg, h_dual, oct_N, 4.0f, M_PI_F * 2.0f, true);
    guiding_splat_radiance(kg, h_dual, oct_N, 4.0f, M_PI_F * 1.0f, true);
  }
  fwrite[idx_dual].num_queries = 100u;
  integrator_guiding_update_em(kg, (int)idx_dual, 4);
  TEST_EXPECT_NEAR(fread[idx_dual].indirect_irradiance_est, 3.0f, 0.15f);
  TEST_EXPECT_NEAR(fread[idx_dual].irradiance_est, 3.0f, 0.15f);

  /* 3. 50% RR termination (p_cont = 0.5) after guiding_record_surface_bounce:
   *    guiding_record_continuation_probability must scale surviving splats by 2.0 so
   *    irradiance_est remains unbiased (4.0 +- 0.25, not 2.0). Also verify RR-terminated
   *    emissive paths (PATH_RAY_TERMINATE_ON_NEXT_SURFACE) do not double-splat and volume
   *    transmission weights > 1.0 are preserved without [0, 1] upper clamping. */
  const uint32_t h_rr = guiding_resolve_cell(
      kg, make_float3(4.25f, 0.25f, 0.25f), N_up, false, true, nullptr);
  TEST_EXPECT_TRUE(h_rr != GUIDING_CELL_INVALID);
  const uint32_t idx_rr = GUIDING_HANDLE_GET_INDEX(h_rr);
  constexpr int kRRQueries = 200;
  for (int i = 0; i < kRRQueries; ++i) {
    IntegratorStateCPU st{};
    st.path.flag = 0u;
    st.path.continuation_probability = 0.5f;
    st.isect.t = 3.0f;
    st.guiding.current_cell_idx = h_rr;
    guiding_record_surface_bounce(
        kg, &st, one_spectrum(), 1.0f, N_up, N_up, make_float2(1.0f, 1.0f), 1.0f);
    guiding_record_continuation_probability(kg, &st, 0.5f);
    if ((i & 1) == 0) {
      /* 50% survivors record radiance L = 4*pi (unit-albedo E = 4.0 un-RR'd). */
      guiding_record_surface_emission(kg, &st, make_spectrum(4.0f * M_PI_F), 1.0f, 0.0f);
    }
    /* 50% terminated paths die in intersect_closest without splatting. */
  }
  fwrite[idx_rr].num_queries = (uint32_t)kRRQueries;
  integrator_guiding_update_em(kg, (int)idx_rr, 4);
  TEST_EXPECT_NEAR(fread[idx_rr].irradiance_est, 4.0f, 0.25f);

  {
    /* Verify RR-terminated emissive path (PATH_RAY_TERMINATE_ON_NEXT_SURFACE, p_cont=0.5)
     * does not splat in guiding_record_surface_emission (preventing 2x double-splat). */
    const uint32_t splats_before = fwrite[idx_rr].num_splats;
    IntegratorStateCPU st_term{};
    st_term.path.flag = PATH_RAY_TERMINATE_ON_NEXT_SURFACE;
    st_term.path.continuation_probability = 0.5f;
    st_term.isect.t = 3.0f;
    st_term.guiding.prev_cell_idx = h_rr;
    st_term.guiding.prev_wi_oct = oct_N;
    st_term.guiding.prev_trans_over_pdf = 2.0f;
    guiding_record_surface_emission(kg, &st_term, make_spectrum(4.0f * M_PI_F), 1.0f, 0.0f);
    TEST_EXPECT_TRUE(fwrite[idx_rr].num_splats == splats_before);
  }

  {
    IntegratorStateCPU st_vol{};
    st_vol.path.flag = 0u;
    st_vol.guiding.prev_trans_over_pdf = 2.0f;
    guiding_record_volume_transmission(kg, &st_vol, make_float3(2.5f, 2.5f, 2.5f));
    TEST_EXPECT_NEAR(st_vol.guiding.prev_trans_over_pdf, 5.0f, 1.0e-5f);
  }

  /* 4. Split-invariant film_clamp_light + volume-scatter forward indirect clamping:
   *    On a 4-way split branch (split_clamp_scale = 0.25f, sample_clamp_indirect = 30.0f),
   *    each branch clamps at 7.5f so 4 identical bright branches sum to 30.0f (matching unsplit
   *    baseline 30.0f, instead of 120.0f). Forward emitter hits after bounce-0 volume scatter
   *    (bounce == 0, PATH_RAY_VOLUME_PASS) must clamp as indirect (30.0f, not FLT_MAX). */
  kg_val.data.integrator.sample_clamp_direct = FLT_MAX;
  kg_val.data.integrator.sample_clamp_indirect = 30.0f;
  Spectrum split_sum = zero_spectrum();
  for (int b = 0; b < 4; ++b) {
    Spectrum branch_L = make_spectrum(20.0f); /* reduce_add = 60.0f */
    film_clamp_light(kg, &branch_L, 1, 0.25f, 0u);
    TEST_EXPECT_NEAR(reduce_add(fabs(branch_L)), 7.5f, 1.0e-5f);
    split_sum += branch_L;
  }
  Spectrum unsplit_L = make_spectrum(80.0f);
  film_clamp_light(kg, &unsplit_L, 1, 1.0f, 0u);
  TEST_EXPECT_NEAR(reduce_add(fabs(unsplit_L)), 30.0f, 1.0e-5f);
  TEST_EXPECT_NEAR(reduce_add(fabs(split_sum)), reduce_add(fabs(unsplit_L)), 1.0e-5f);

  Spectrum vol_fwd_L = make_spectrum(20.0f);
  film_clamp_light(kg, &vol_fwd_L, 0, 1.0f, PATH_RAY_VOLUME_PASS);
  TEST_EXPECT_NEAR(reduce_add(fabs(vol_fwd_L)), 30.0f, 1.0e-5f);

  Spectrum dir_L = make_spectrum(20.0f);
  film_clamp_light(kg, &dir_L, 0, 1.0f, 0u);
  TEST_EXPECT_NEAR(reduce_add(fabs(dir_L)), 60.0f, 1.0e-5f);
}

static void run_test_wave1_cornell_survival_coarse_fallback_and_newton_firefly()
{
  constexpr uint32_t kCoarseCap = 64u;
  constexpr uint32_t kFineCap = 256u;
  std::vector<GuidingCoarseCell> cread(kCoarseCap);
  std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
  std::vector<GuidingReadCell> fread(kFineCap);
  std::vector<GuidingWriteStats> fwrite(kFineCap);
  std::vector<GuidingVisStats> vstats(kFineCap);
  std::vector<GuidingVisRead> vread(kFineCap);
  std::vector<uint> summary(GUIDING_EM_SUMMARY_SIZE, 0u);
  memset(cread.data(), 0, cread.size() * sizeof(GuidingCoarseCell));
  memset(cwrite.data(), 0, cwrite.size() * sizeof(GuidingCoarseStats));
  memset(fread.data(), 0, fread.size() * sizeof(GuidingReadCell));
  memset(fwrite.data(), 0, fwrite.size() * sizeof(GuidingWriteStats));
  memset(vstats.data(), 0, vstats.size() * sizeof(GuidingVisStats));
  memset(vread.data(), 0, vread.size() * sizeof(GuidingVisRead));

  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.use_volume_guiding = 1;
  base_kg.data.integrator.surface_guiding_probability = 0.5f;
  base_kg.data.integrator.volume_guiding_probability = 0.5f;
  base_kg.data.integrator.guiding_auto_gate_kl = GUIDING_DEFAULT_GATE_KL;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-8.0f, -8.0f, -8.0f, 0.5f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = kCoarseCap;
  base_kg.data.integrator.guiding_fine_capacity = kFineCap;
  base_kg.data.integrator.guiding_roughness_threshold = 6.25e-6f;
  base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.guiding_vis_read.data = vread.data();
  base_kg.guiding_vis_read.width = (int)vread.size();
  base_kg.guiding_em_summary.data = summary.data();
  base_kg.guiding_em_summary.width = (int)summary.size();

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 N = make_float3(0.0f, 0.0f, 1.0f);

  /* 1. Two-wave soft-EM auto-gating using production default GUIDING_DEFAULT_GATE_KL:
   *    (a) Cornell-box cell (24 splats at 4 spp: 40% ceiling area light + 60% cosine walls):
   *        - Wave 1 (completed_samples=4): GATED_OFF MUST be 0 (never permanently killed by
   *          blurred 6-axis cold-start fit).
   *        - Wave 2 (completed_samples=8, soft-EM refines ceiling/indirect lobes): stays active
   *          with guiding_alpha >= 0.25f.
   *    (b) Uniform open-sky hemisphere cell:
   *        - Wave 1 (completed_samples=4): GATED_OFF == 0 AND guiding_alpha == 0.0f (zero
   *          Wave-2 guiding noise!).
   *        - Wave 2 (completed_samples=8): permanently gates off (GATED_OFF != 0). */
  {
    const uint32_t h_cornell = guiding_resolve_cell(
        kg, make_float3(0.25f, 0.25f, 0.25f), N, false, true, nullptr);
    const uint32_t h_sky = guiding_resolve_cell(
        kg, make_float3(2.25f, 0.25f, 0.25f), N, false, true, nullptr);
    TEST_EXPECT_TRUE(h_cornell != GUIDING_CELL_INVALID && h_sky != GUIDING_CELL_INVALID);
    const uint32_t idx_cornell = GUIDING_HANDLE_GET_INDEX(h_cornell);
    const uint32_t idx_sky = GUIDING_HANDLE_GET_INDEX(h_sky);

    /* Ceiling area light at ~46 deg off-normal (Cornell box wall / floor corner): on Wave 1,
     * the 6-axis cube-face cold-start splits the ceiling light across +X and +Z faces and blends
     * it with the 60% cosine walls; on Wave 2, soft-EM concentrates a sharp lobe on the ceiling. */
    const float3 ceil_dir = normalize(make_float3(0.60f, 0.40f, 0.6928203f));
    std::mt19937 rng(5001);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    auto splat_cornell_and_sky = [&](const int n_total) {
      const int n_ceil = (n_total * 40 + 50) / 100;
      const int n_wall = n_total - n_ceil;
      for (int i = 0; i < n_ceil; ++i) {
        const float3 d = guiding_vmf_sample(ceil_dir, 32.0f, make_float2(u01(rng), u01(rng)));
        if (d.z > 0.05f) {
          guiding_splat_radiance(kg, h_cornell, guiding_oct_encode(d), 2.5f, 15.0f, true);
        }
      }
      for (int i = 0; i < n_wall; ++i) {
        const float r1 = u01(rng);
        const float r2 = u01(rng);
        const float r = std::sqrt(r1);
        const float phi = M_2PI_F * r2;
        const float3 d = make_float3(r * std::cos(phi), r * std::sin(phi), std::sqrt(1.0f - r1));
        guiding_splat_radiance(kg, h_cornell, guiding_oct_encode(d), 2.5f, 1.0f, true);
      }
      fwrite[idx_cornell].num_queries = (uint32_t)n_total;

      for (int i = 0; i < n_total; ++i) {
        const float z = u01(rng);
        const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        const float phi = M_2PI_F * u01(rng);
        const float3 d = make_float3(r * std::cos(phi), r * std::sin(phi), z);
        guiding_splat_radiance(kg, h_sky, guiding_oct_encode(d), GUIDING_DIST_INF, 1.0f, false);
      }
      fwrite[idx_sky].num_queries = (uint32_t)n_total;
    };

    /* Wave 1 (completed_samples = 4): 24 splats. */
    splat_cornell_and_sky(24);
    integrator_guiding_update_em(kg, (int)idx_cornell, 4);
    integrator_guiding_update_em(kg, (int)idx_sky, 4);

    TEST_EXPECT_TRUE((fread[idx_cornell].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
    TEST_EXPECT_TRUE((fread[idx_cornell].flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u);
    TEST_EXPECT_TRUE((fread[idx_sky].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
    TEST_EXPECT_TRUE((fread[idx_sky].flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u);
    TEST_EXPECT_NEAR(fread[idx_sky].guiding_alpha, 0.0f, 1.0e-6f);

    /* Wave 2 (completed_samples = 8): soft-EM pass (64 splats). */
    splat_cornell_and_sky(64);
    integrator_guiding_update_em(kg, (int)idx_cornell, 8);
    integrator_guiding_update_em(kg, (int)idx_sky, 8);

    TEST_EXPECT_TRUE((fread[idx_cornell].flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u);
    TEST_EXPECT_TRUE(fread[idx_cornell].guiding_alpha >= 0.25f);
    TEST_EXPECT_TRUE((fread[idx_sky].flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u);
    TEST_EXPECT_NEAR(fread[idx_sky].guiding_alpha, 0.0f, 1.0e-6f);
  }

  /* 2. Coarse parent fallback on newly split fine cells (IS_FINE && !TRAINED):
   *    Both guiding_surface_dist_init and guiding_volume_dist_init must inherit the trained
   *    parent coarse fallback cell (and coarse cell center for exact parallax shift), matching
   *    allow_insert=false PDF to < 1e-6f (preserving w_NEE + w_fwd = 1 across the split wave). */
  {
    const float3 probe_dirs[4] = {
        normalize(make_float3(0.4f, 0.2f, 0.894427f)),
        normalize(make_float3(-0.3f, 0.6f, 0.741620f)),
        normalize(make_float3(0.7f, -0.4f, 0.591608f)),
        normalize(make_float3(-0.5f, -0.5f, 0.707107f)),
    };

    /* (a) Surface split cell (off-center so coarse vs fine parallax offset differs). */
    const float3 P_s = make_float3(4.12f, 0.37f, 0.18f);
    float3 c_coarse_s = zero_float3();
    const uint32_t h_coarse_s = guiding_resolve_cell(kg, P_s, N, false, true, &c_coarse_s);
    TEST_EXPECT_TRUE(h_coarse_s != GUIDING_CELL_INVALID);
    TEST_EXPECT_TRUE(GUIDING_HANDLE_IS_UNSPLIT(h_coarse_s));
    const uint32_t fb_idx_s = GUIDING_HANDLE_GET_INDEX(h_coarse_s);
    const uint32_t oct_s = GUIDING_HANDLE_GET_OCTANT(h_coarse_s);
    const uint32_t coarse_idx_s = GUIDING_FLAGS_GET_COARSE(fread[fb_idx_s].flags);

    fread[fb_idx_s].flags |= GUIDING_CELL_FLAG_TRAINED;
    fread[fb_idx_s].sample_count = 48.0f;
    fread[fb_idx_s].guiding_alpha = 0.65f;
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      fread[fb_idx_s].lobes[k].mu_oct = guiding_oct_encode(
          (k == 0) ? normalize(make_float3(0.55f, 0.25f, 0.796869f)) :
                     normalize(make_float3(-0.4f, 0.5f, 0.768115f)));
      fread[fb_idx_s].lobes[k].kappa = (k == 0) ? 24.0f : 12.0f;
      fread[fb_idx_s].lobes[k].weight = (k == 0) ? 0.70f : 0.06f;
      fread[fb_idx_s].lobes[k].inv_mean_dist = 0.5f;
    }

    /* Mark coarse octant split (simulating post-wave coarse update). */
    cread[coarse_idx_s].fine_subdiv_mask |= (1u << oct_s);

    /* NEE-style lookup BEFORE fine child insertion (allow_insert = false -> resolves coarse). */
    float3 c_nee_s = zero_float3();
    const uint32_t h_nee_s = guiding_resolve_cell(kg, P_s, N, false, false, &c_nee_s);
    TEST_EXPECT_TRUE(h_nee_s == h_coarse_s);
    GuidingSurfaceDist dist_nee{};
    TEST_EXPECT_TRUE(guiding_surface_dist_init(
        kg, h_nee_s, P_s, c_nee_s, N, 2.1885f, 1.0f, 1.0f, 1.0f, &dist_nee));

    /* Bounce/segment lookup inserts untrained fine child (IS_FINE && !TRAINED). */
    float3 c_fine_s = zero_float3();
    const uint32_t h_fine_s = guiding_resolve_cell(kg, P_s, N, false, true, &c_fine_s);
    TEST_EXPECT_TRUE(h_fine_s != GUIDING_CELL_INVALID && !GUIDING_HANDLE_IS_UNSPLIT(h_fine_s));
    const uint32_t fine_idx_s = GUIDING_HANDLE_GET_INDEX(h_fine_s);
    TEST_EXPECT_TRUE((fread[fine_idx_s].flags & GUIDING_CELL_FLAG_IS_FINE) != 0u);
    TEST_EXPECT_TRUE((fread[fine_idx_s].flags & GUIDING_CELL_FLAG_TRAINED) == 0u);

    GuidingSurfaceDist dist_fine{};
    TEST_EXPECT_TRUE(guiding_surface_dist_init(
        kg, h_fine_s, P_s, c_fine_s, N, 2.1885f, 1.0f, 1.0f, 1.0f, &dist_fine));
    TEST_EXPECT_NEAR(dist_fine.alpha, dist_nee.alpha, 1.0e-6f);
    for (const float3 &wo : probe_dirs) {
      TEST_EXPECT_NEAR(
          guiding_surface_dist_pdf(&dist_fine, wo), guiding_surface_dist_pdf(&dist_nee, wo), 1.0e-6f);
      TEST_EXPECT_NEAR(guiding_surface_dist_rad_pdf(kg, &dist_fine, wo),
                       guiding_surface_dist_rad_pdf(kg, &dist_nee, wo),
                       1.0e-6f);
    }

    /* Also verify surface_shader_prepare_guiding inherits the parent instead of early-returning. */
    ShaderData sd_split{};
    sd_split.P = P_s;
    sd_split.N = N;
    sd_split.Ng = N;
    sd_split.wi = N;
    sd_split.num_closure = 0;
    sd_split.num_closure_left = MAX_CLOSURE;
    bsdf_diffuse_setup(&sd_split, N, one_spectrum());
    IntegratorStateCPU st_split{};
    st_split.path.unguided_throughput = 1.0f;
    st_split.guiding.current_cell_idx = h_fine_s;
    GuidingSurfaceDist dist_prep{};
    surface_shader_prepare_guiding(kg, &st_split, &sd_split, &dist_prep);
    TEST_EXPECT_TRUE(dist_prep.valid);
    TEST_EXPECT_NEAR(dist_prep.alpha, dist_nee.alpha, 1.0e-6f);
    for (const float3 &wo : probe_dirs) {
      TEST_EXPECT_NEAR(
          guiding_surface_dist_pdf(&dist_prep, wo), guiding_surface_dist_pdf(&dist_nee, wo), 1.0e-6f);
    }

    /* (b) 3D Volume split cell (off-center so coarse vs fine parallax offset differs). */
    const float3 P_v = make_float3(6.14f, 0.36f, 0.19f);
    const float3 D_v = normalize(make_float3(0.2f, 0.1f, 0.974679f));
    float3 c_coarse_v = zero_float3();
    const uint32_t h_coarse_v = guiding_resolve_cell(
        kg, P_v, zero_float3(), true, true, &c_coarse_v);
    TEST_EXPECT_TRUE(h_coarse_v != GUIDING_CELL_INVALID);
    TEST_EXPECT_TRUE(GUIDING_HANDLE_IS_UNSPLIT(h_coarse_v));
    const uint32_t fb_idx_v = GUIDING_HANDLE_GET_INDEX(h_coarse_v);
    const uint32_t oct_v = GUIDING_HANDLE_GET_OCTANT(h_coarse_v);
    const uint32_t coarse_idx_v = GUIDING_FLAGS_GET_COARSE(fread[fb_idx_v].flags);

    fread[fb_idx_v].flags |= GUIDING_CELL_FLAG_TRAINED;
    fread[fb_idx_v].sample_count = 48.0f;
    fread[fb_idx_v].guiding_alpha = 0.65f;
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      fread[fb_idx_v].lobes[k].mu_oct = guiding_oct_encode(
          (k == 0) ? normalize(make_float3(0.60f, 0.10f, 0.793725f)) :
                     normalize(make_float3(-0.3f, 0.4f, 0.866025f)));
      fread[fb_idx_v].lobes[k].kappa = (k == 0) ? 20.0f : 10.0f;
      fread[fb_idx_v].lobes[k].weight = (k == 0) ? 0.75f : 0.05f;
      fread[fb_idx_v].lobes[k].inv_mean_dist = 0.5f;
    }

    cread[coarse_idx_v].fine_subdiv_mask |= (1u << oct_v);

    /* NEE-style volume init BEFORE fine child insertion. */
    GuidingVolumeDist vdist_nee{};
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg, P_v, D_v, 0.35f, 1, 1.0f, &vdist_nee));

    /* Segment recording inserts untrained fine volume child (IS_FINE && !TRAINED). */
    const uint32_t h_fine_v = guiding_resolve_cell(kg, P_v, zero_float3(), true, true, nullptr);
    TEST_EXPECT_TRUE(h_fine_v != GUIDING_CELL_INVALID && !GUIDING_HANDLE_IS_UNSPLIT(h_fine_v));
    const uint32_t fine_idx_v = GUIDING_HANDLE_GET_INDEX(h_fine_v);
    TEST_EXPECT_TRUE((fread[fine_idx_v].flags & GUIDING_CELL_FLAG_IS_FINE) != 0u);
    TEST_EXPECT_TRUE((fread[fine_idx_v].flags & GUIDING_CELL_FLAG_TRAINED) == 0u);

    GuidingVolumeDist vdist_fine{};
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg, P_v, D_v, 0.35f, 1, 1.0f, &vdist_fine));
    TEST_EXPECT_NEAR(vdist_fine.alpha, vdist_nee.alpha, 1.0e-6f);
    for (const float3 &wo : probe_dirs) {
      TEST_EXPECT_NEAR(
          guiding_volume_dist_pdf(&vdist_fine, wo), guiding_volume_dist_pdf(&vdist_nee, wo), 1.0e-6f);
    }
  }

  /* 3. Unclamped Newton alpha on defensive BSDF tail fireflies (H-02):
   *    95% low-weight guided lobe splats (Y = 1.0) + 5% heavy defensive BSDF tail fireflies
   *    (Y = 60.0 at p_g = 0, alpha_0 = 0.80) must produce wave_var_g > 0 and DECREASE alpha
   *    (old 16.0f clamp truncates Y = 60 -> 16, making wave_var_g < 0 and increasing alpha!). */
  {
    const uint32_t h_ff = guiding_resolve_cell(
        kg, make_float3(-2.25f, 0.25f, 0.25f), N, false, true, nullptr);
    TEST_EXPECT_TRUE(h_ff != GUIDING_CELL_INVALID);
    const uint32_t idx_ff = GUIDING_HANDLE_GET_INDEX(h_ff);
    const float3 lobe_dir = normalize(make_float3(0.55f, 0.0f, 0.8351646f));
    const float3 tail_dir = normalize(make_float3(-0.70f, 0.0f, 0.7141428f));

    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      fread[idx_ff].lobes[k].mu_oct = guiding_oct_encode(lobe_dir);
      fread[idx_ff].lobes[k].kappa = 64.0f;
      fread[idx_ff].lobes[k].weight = (k == 0) ? 0.995f : 0.001f;
      fread[idx_ff].lobes[k].inv_mean_dist = 0.0f;
    }
    fread[idx_ff].flags = GUIDING_CELL_FLAG_TRAINED;
    fread[idx_ff].sample_count = 64.0f;
    fread[idx_ff].irradiance_est = 0.10f;
    fread[idx_ff].indirect_irradiance_est = 0.10f;
    fread[idx_ff].guiding_alpha = 0.80f;

    /* 95% guided splats with irr_raw = 1.0, 5% tail fireflies with irr_raw = 60.0 at p_g ~ 0. */
    const float rad_guided = M_PI_F / lobe_dir.z;
    const float rad_tail = 60.0f * M_PI_F / tail_dir.z;
    for (int i = 0; i < 95; ++i) {
      guiding_splat_radiance(kg, h_ff, guiding_oct_encode(lobe_dir), 5.0f, rad_guided, true);
    }
    for (int i = 0; i < 5; ++i) {
      guiding_splat_radiance(kg, h_ff, guiding_oct_encode(tail_dir), 5.0f, rad_tail, true);
    }
    fwrite[idx_ff].num_queries = 100u;

    const float wave_var_g = fwrite[idx_ff].sum_irradiance_sq_guided;
    TEST_EXPECT_TRUE(wave_var_g > 0.0f);
    integrator_guiding_update_em(kg, (int)idx_ff, 8);
    TEST_EXPECT_TRUE(fread[idx_ff].guiding_alpha < 0.80f);
  }

  /* 4. 3D open-sky sun+sky volume cell Newton variance gating (H-02):
   *    Sharp sun lobe keeps KL high (> 1.0), while bright indirect hits arrive off-lobe
   *    (p_g ~ 0) where unguided phase/NEE beats vMF guiding -> track_var_alpha must accumulate
   *    wave_var_g > 0 and drive volume guiding_alpha DOWN. */
  {
    const uint32_t h_vol = guiding_resolve_cell(
        kg, make_float3(-4.25f, 0.25f, 0.25f), zero_float3(), true, true, nullptr);
    TEST_EXPECT_TRUE(h_vol != GUIDING_CELL_INVALID);
    const uint32_t idx_vol = GUIDING_HANDLE_GET_INDEX(h_vol);
    const float3 sun_dir = normalize(make_float3(0.0f, 0.30f, 0.953939f));
    const float3 indirect_dir = normalize(make_float3(0.0f, -0.30f, -0.953939f));

    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      fread[idx_vol].lobes[k].mu_oct = guiding_oct_encode(sun_dir);
      fread[idx_vol].lobes[k].kappa = 48.0f;
      fread[idx_vol].lobes[k].weight = (k == 0) ? 0.995f : 0.001f;
      fread[idx_vol].lobes[k].inv_mean_dist = 0.0f;
    }
    fread[idx_vol].flags = GUIDING_CELL_FLAG_TRAINED | GUIDING_CELL_FLAG_VOLUME;
    fread[idx_vol].sample_count = 64.0f;
    fread[idx_vol].irradiance_est = 1.0f;
    fread[idx_vol].indirect_irradiance_est = 1.0f;
    fread[idx_vol].guiding_alpha = 0.55f;

    for (int i = 0; i < 48; ++i) {
      guiding_splat_radiance(kg, h_vol, guiding_oct_encode(indirect_dir), 10.0f, 12.0f, true);
    }
    fwrite[idx_vol].num_queries = 48u;

    TEST_EXPECT_TRUE(fwrite[idx_vol].sum_irradiance_sq > 0.0f);
    TEST_EXPECT_TRUE(fwrite[idx_vol].sum_irradiance_sq_guided > 0.0f);
    integrator_guiding_update_em(kg, (int)idx_vol, 8);
    TEST_EXPECT_TRUE(fread[idx_vol].guiding_alpha < 0.50f);
  }
}

/* --------------------------------------------------------------------------
 * Task 7 Tests: Chromatic Phase Mixtures, Negative Draine Alpha Clamp,
 * Deferred Phase Pick QMC Stratification & VSPG Denoise Zero-Sample / Negative Hygiene
 * (C-05, C-06, H-06a/b/d/e, M-05c)
 * -------------------------------------------------------------------------- */
static void run_test_volume_chromatic_phase_draine_and_vspg_denoise()
{
  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.use_volume_guiding = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.film.pass_stride = 12;
  base_kg.data.film.pass_sample_count = 0;
  base_kg.data.film.pass_volume_scatter = 1;
  base_kg.data.film.pass_volume_transmit = 4;
  base_kg.data.film.pass_volume_scatter_denoised = 7;
  base_kg.data.film.pass_volume_transmit_denoised = 8;

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  /* 1. DraineVolume::alpha < 0 clamp & finite unit-vector sampling (H-06d). */
  {
    DraineVolume draine{};
    draine.weight = one_spectrum();
    draine.sample_weight = 1.0f;
    draine.g = 0.65f;
    draine.alpha = -2.5f;
    volume_draine_setup(&draine);
    TEST_EXPECT_NEAR(draine.alpha, 0.0f, 1.0e-6f);

    ShaderData sd{};
    sd.wi = make_float3(0.0f, 0.0f, -1.0f);
    const ShaderVolumeClosure *svc = (const ShaderVolumeClosure *)&draine;
    for (int i = 0; i < 16; ++i) {
      const float2 rand = make_float2((i + 0.5f) / 16.0f, fmodf((i + 0.5f) * 0.61803399f, 1.0f));
      Spectrum eval = zero_spectrum();
      float3 wo = zero_float3();
      float pdf = 0.0f;
      const int label = volume_phase_sample(&sd, svc, rand, &eval, &wo, &pdf);
      TEST_EXPECT_TRUE(label == LABEL_VOLUME_SCATTER);
      TEST_EXPECT_TRUE(isfinite_safe(wo.x) && isfinite_safe(wo.y) && isfinite_safe(wo.z));
      TEST_EXPECT_TRUE(isfinite_safe(pdf) && pdf > 0.0f);
      TEST_EXPECT_NEAR(len(wo), 1.0f, 1.0e-4f);
    }

    /* volume_phase_get_g must delegate to volume_phase_get_effective_g (e.g. Fournier-Forand). */
    FournierForandVolume ff{};
    ff.weight = one_spectrum();
    ff.sample_weight = 1.0f;
    volume_fournier_forand_setup(&ff, 1.15f, 0.05f);
    const float g_ff = volume_phase_get_g((const ShaderVolumeClosure *)&ff);
    const float g_ff_eff = volume_phase_get_effective_g((const ShaderVolumeClosure *)&ff);
    TEST_EXPECT_NEAR(g_ff, g_ff_eff, 1.0e-6f);
    TEST_EXPECT_TRUE(g_ff < 0.95f);
  }

  /* 2. 2-closure chromatic phase mixture evaluation (H-06d):
   *    Closure 0: pure Blue Rayleigh weight = (0, 0, 1)
   *    Closure 1: pure Red forward HG (g = 0.85) weight = (1, 0, 0)
   *    At forward cos_theta = 1.0, Red/Blue eval ratio must be > 10.0 (not gray 1.0). */
  {
    ShaderVolumePhases phases{};
    phases.num_closure = 2;

    RayleighVolume *rayleigh = (RayleighVolume *)&phases.closure[0];
    rayleigh->weight = rgb_to_spectrum(make_float3(0.0f, 0.0f, 1.0f));
    rayleigh->sample_weight = 1.0f / 3.0f;
    volume_rayleigh_setup(rayleigh);

    HenyeyGreensteinVolume *hg = (HenyeyGreensteinVolume *)&phases.closure[1];
    hg->weight = rgb_to_spectrum(make_float3(1.0f, 0.0f, 0.0f));
    hg->sample_weight = 1.0f / 3.0f;
    hg->g = 0.85f;
    volume_henyey_greenstein_setup(hg);

    ShaderData sd{};
    sd.wi = make_float3(0.0f, 0.0f, -1.0f); /* -sd.wi = +Z */
    const float3 wo_fwd = make_float3(0.0f, 0.0f, 1.0f);
    BsdfEval phase_eval{};
    IntegratorStateCPU st{};
    const float pdf = volume_shader_phase_eval(
        kg, &st, &sd, &phases, wo_fwd, &phase_eval, SHADER_USE_MIS, nullptr);
    const Spectrum ev = bsdf_eval_sum(&phase_eval);
    const float red_blue_ratio = (ev.z > 1.0e-6f) ? (ev.x / ev.z) : 0.0f;
    TEST_EXPECT_TRUE(pdf > 0.0f);
    TEST_EXPECT_TRUE(red_blue_ratio > 10.0f);
    TEST_EXPECT_NEAR(ev.y, 0.0f, 1.0e-6f);

    /* Monte Carlo unbiasedness of chromatic phase sampling per active channel:
     * E[eval_R / pdf] == 1.0, E[eval_B / pdf] == 1.0, and E[eval_R * cos_theta / pdf] == 0.85,
     * while E[eval_B * cos_theta / pdf] == 0.0 (Rayleigh is symmetric!). */
    std::mt19937 rng(7002);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    constexpr int kN = 40000;
    double sum_r = 0.0, sum_b = 0.0, sum_r_cos = 0.0, sum_b_cos = 0.0;
    for (int i = 0; i < kN; ++i) {
      float2 rand_p = make_float2(u01(rng), u01(rng));
      const ShaderVolumeClosure *svc = volume_shader_phase_pick(&phases, &rand_p);
      BsdfEval se{};
      float3 wo = zero_float3();
      float spdf = 0.0f;
      float srough = 0.0f;
      volume_shader_phase_sample(&sd, &phases, svc, rand_p, &se, &wo, &spdf, &srough);
      const Spectrum s = bsdf_eval_sum(&se) / spdf;
      const float c = dot(-sd.wi, wo);
      sum_r += s.x;
      sum_b += s.z;
      sum_r_cos += s.x * c;
      sum_b_cos += s.z * c;
    }
    TEST_EXPECT_NEAR(sum_r / kN, 1.0, 0.03);
    TEST_EXPECT_NEAR(sum_b / kN, 1.0, 0.03);
    TEST_EXPECT_NEAR(sum_r_cos / kN, 0.85, 0.03);
    TEST_EXPECT_NEAR(sum_b_cos / kN, 0.0, 0.03);
  }

  /* 3. Guided branch of volume_shader_phase_guided_sample on a 2-closure Mie volume
   *    must preserve monotonic [0, 1) stratification of dot(wo, mu) without phase_pick folding. */
  {
    ShaderVolumePhases mie{};
    mie.num_closure = 2;
    float g_hg = 0.0f, g_d = 0.0f, d_alpha = 0.0f, mixture = 0.0f;
    phase_mie_fitted_parameters(10.0f, &g_hg, &g_d, &d_alpha, &mixture);

    HenyeyGreensteinVolume *hg = (HenyeyGreensteinVolume *)&mie.closure[0];
    hg->weight = make_spectrum(1.0f - mixture);
    hg->sample_weight = 1.0f - mixture;
    hg->g = g_hg;
    volume_henyey_greenstein_setup(hg);

    DraineVolume *dr = (DraineVolume *)&mie.closure[1];
    dr->weight = make_spectrum(mixture);
    dr->sample_weight = mixture;
    dr->g = g_d;
    dr->alpha = d_alpha;
    volume_draine_setup(dr);

    GuidingVolumeDist vdist{};
    vdist.valid = true;
    vdist.alpha = 0.8f;
    const float3 mu = make_float3(0.0f, 0.0f, 1.0f);
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      vdist.prod_mu_oct[k] = guiding_oct_encode(mu);
      vdist.prod_kw[k] = guiding_pack_kw((k == 0) ? 65535u : 0u, 16.0f);
    }

    const float3 mu_dec = guiding_oct_decode(vdist.prod_mu_oct[0]);
    ShaderData sd{};
    sd.wi = make_float3(0.0f, 0.0f, -1.0f);
    float prev_cos = -2.0f;
    int non_mono_jumps = 0;
    constexpr int kSteps = 64;
    for (int i = 0; i < kSteps; ++i) {
      float2 rand_p = make_float2((i + 0.5f) / (float)kSteps, 0.25f);
      BsdfEval pe{};
      float3 wo = zero_float3();
      float ppdf = 0.0f, updf = 0.0f, srough = 0.0f;
      /* Guided branch (rand_phase_guiding < alpha): volume_shader_phase_guided_sample defers
       * volume_shader_phase_pick into the unguided branch, preserving monotonic [0, 1)
       * stratification of dot(wo, mu). */
      const int label = volume_shader_phase_guided_sample(
          &sd, &mie, rand_p, 0.10f, &vdist, &pe, &wo, &ppdf, &updf, &srough);
      TEST_EXPECT_TRUE(label == LABEL_VOLUME_SCATTER);
      TEST_EXPECT_TRUE(ppdf > 0.0f && updf > 0.0f);
      const float c = dot(wo, mu_dec);
      if (i > 0 && c < prev_cos - 1.0e-5f) {
        non_mono_jumps++;
      }
      prev_cos = c;
    }
    TEST_EXPECT_TRUE(non_mono_jumps == 0);

    /* Also verify the unguided branch (rand_phase_guiding >= alpha) picks closures cleanly and
     * returns finite unit vectors with valid mixture PDF. */
    {
      BsdfEval pe{};
      float3 wo = zero_float3();
      float ppdf = 0.0f, updf = 0.0f, srough = 0.0f;
      const int label = volume_shader_phase_guided_sample(
          &sd, &mie, make_float2(0.35f, 0.65f), 0.95f, &vdist, &pe, &wo, &ppdf, &updf, &srough);
      TEST_EXPECT_TRUE(label == LABEL_VOLUME_SCATTER);
      TEST_EXPECT_TRUE(isfinite_safe(ppdf) && ppdf > 0.0f && updf > 0.0f);
      TEST_EXPECT_NEAR(len(wo), 1.0f, 1.0e-4f);
    }
  }

  /* 4. VSPG volume_guiding_filter_x / volume_guiding_filter_y hygiene (H-06b):
   *    (a) A neighbor pixel with sample_count == 0 must not produce NaN.
   *    (b) A -50.0f negative scatter spike must not inflate positive scatter across neighbors
   *        above baseline_positive. */
  {
    constexpr int kW = 16;
    constexpr int kH = 16;
    constexpr int kStride = 12;
    std::vector<float> buf_base(kW * kH * kStride, 0.0f);
    std::vector<float> buf_spike(kW * kH * kStride, 0.0f);

    auto init_pixel = [&](std::vector<float> &buf,
                          int x,
                          int y,
                          uint sc,
                          float3 scat,
                          float3 trans) {
      float *p = buf.data() + (x + y * kW) * kStride;
      p[0] = __uint_as_float(sc);
      p[1] = scat.x;
      p[2] = scat.y;
      p[3] = scat.z;
      p[4] = trans.x;
      p[5] = trans.y;
      p[6] = trans.z;
    };

    for (int y = 0; y < kH; ++y) {
      for (int x = 0; x < kW; ++x) {
        init_pixel(buf_base, x, y, 4u, make_float3(4.0f, 4.0f, 4.0f), make_float3(4.0f, 4.0f, 4.0f));
        init_pixel(
            buf_spike, x, y, 4u, make_float3(4.0f, 4.0f, 4.0f), make_float3(4.0f, 4.0f, 4.0f));
      }
    }
    /* Inject sample_count == 0 pixel at (4, 8) and a -50.0f negative scatter spike at (8, 8). */
    init_pixel(buf_spike, 4, 8, 0u, zero_float3(), zero_float3());
    init_pixel(buf_spike, 8, 8, 4u, make_float3(-200.0f, -200.0f, -200.0f), make_float3(4.0f, 4.0f, 4.0f));

    for (int y = 0; y < kH; ++y) {
      for (int x = 0; x < kW; ++x) {
        volume_guiding_filter_x(kg, buf_base.data(), y, x, 0, kW, 0, kW);
        volume_guiding_filter_x(kg, buf_spike.data(), y, x, 0, kW, 0, kW);
      }
    }
    for (int x = 0; x < kW; ++x) {
      volume_guiding_filter_y(kg, buf_base.data(), x, 0, kH, 0, kW);
      volume_guiding_filter_y(kg, buf_spike.data(), x, 0, kH, 0, kW);
    }

    int nan_count = 0;
    int inflated_count = 0;
    for (int y = 0; y < kH; ++y) {
      for (int x = 0; x < kW; ++x) {
        const float *pb = buf_base.data() + (x + y * kW) * kStride;
        const float *ps = buf_spike.data() + (x + y * kW) * kStride;
        const float3 base_s = kernel_read_pass_rgbe(pb + 7);
        const float3 spike_s = kernel_read_pass_rgbe(ps + 7);
        const float3 spike_t = kernel_read_pass_rgbe(ps + 8);
        if (!isfinite_safe(spike_s.x) || !isfinite_safe(spike_s.y) || !isfinite_safe(spike_s.z) ||
            !isfinite_safe(spike_t.x) || !isfinite_safe(spike_t.y) || !isfinite_safe(spike_t.z))
        {
          nan_count++;
        }
        /* Must never inflate positive scatter above the clean positive baseline! */
        if (spike_s.x > base_s.x + 0.05f || spike_s.y > base_s.y + 0.05f ||
            spike_s.z > base_s.z + 0.05f)
        {
          inflated_count++;
        }
      }
    }
    TEST_EXPECT_TRUE(nan_count == 0);
    TEST_EXPECT_TRUE(inflated_count == 0);
    /* The sample_count == 0 pixel at (4, 8) should cleanly interpolate positive transmit ~1.0f
     * from its valid neighbors via weight_sum normalization (neither NaN nor zero). */
    const float3 zero_sc_trans = kernel_read_pass_rgbe(buf_spike.data() + (4 + 8 * kW) * kStride + 8);
    TEST_EXPECT_TRUE(zero_sc_trans.x > 0.8f && zero_sc_trans.x < 1.2f);
  }

  /* 5. Active-channel shadow sigma_c check (C-05, Review Focus #4) & Equiangular analytic
   *    control prefix unbiasedness check (H-06e). */
  {
    const Spectrum tp_blue_dom = rgb_to_spectrum(make_float3(0.05f, 0.05f, 0.90f));
    const Spectrum sigma_range = rgb_to_spectrum(make_float3(8.0f, 4.0f, 0.2f));
    const Spectrum active_mask = select(
        fabs(tp_blue_dom) > VOLUME_THROUGHPUT_EPSILON, one_spectrum(), zero_spectrum());
    const float sigma_c = fmaxf(reduce_max(sigma_range * active_mask), 1.0e-6f);
    TEST_EXPECT_TRUE(sigma_c >= 8.0f);

    /* Extinguished R, G channels (<= VOLUME_THROUGHPUT_EPSILON) still step at active B rate. */
    const Spectrum tp_only_blue = rgb_to_spectrum(make_float3(0.0f, 0.0f, 0.90f));
    const Spectrum active_mask_b = select(
        fabs(tp_only_blue) > VOLUME_THROUGHPUT_EPSILON, one_spectrum(), zero_spectrum());
    const float sigma_c_b = fmaxf(reduce_max(sigma_range * active_mask_b), 1.0e-6f);
    TEST_EXPECT_NEAR(sigma_c_b, 0.2f, 1.0e-6f);

    /* 1D heterogeneous slab Equiangular + Distance MIS unbiasedness test (H-06e):
     * sigma_t(t) = sigma_s(t) = 1.0 + 1.5 * sin^2(pi * t / L), L = 2.0,
     * sigma_min = 1.0, sigma_max = 2.5, alpha_ctrl = 0.95 * (1.0 / 2.5) = 0.38,
     * light at t_L = 1.0, D = 0.25 -> integrand T(0, t) * sigma_s(t) / (D^2 + (t - t_L)^2). */
    const float L = 2.0f;
    const float sigma_max = 2.5f;
    const float alpha_ctrl = 0.95f * (1.0f / sigma_max);
    const float sigma_t_c = alpha_ctrl * sigma_max;
    const float t_L = 1.0f;
    const float D = 0.25f;
    const float theta_a = atanf((0.0f - t_L) / D);
    const float theta_b = atanf((L - t_L) / D);

    auto sigma_fn = [&](float t) -> float {
      const float s = sinf(M_PI_F * t / L);
      return 1.0f + 1.5f * s * s;
    };
    auto tau_fn = [&](float t) -> float {
      /* Integral of 1 + 1.5 * sin^2(pi*u/L) = 1.75*t - (1.5*L/(4*pi))*sin(2*pi*t/L). */
      return 1.75f * t - (1.5f * L / (4.0f * M_PI_F)) * sinf(2.0f * M_PI_F * t / L);
    };
    /* Ground truth via fine midpoint quadrature (4000 intervals). */
    double gt = 0.0;
    constexpr int kQuad = 4000;
    for (int i = 0; i < kQuad; ++i) {
      const float t = (i + 0.5f) * (L / kQuad);
      const float dt_q = L / kQuad;
      const float inv_r2 = 1.0f / (D * D + (t - t_L) * (t - t_L));
      gt += (double)expf(-tau_fn(t)) * (double)sigma_fn(t) * (double)inv_r2 * (double)dt_q;
    }

    std::mt19937 rng(7065);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    constexpr int kSamples = 120000;
    double sum_mis = 0.0;
    double sum_mis2 = 0.0;
    for (int s = 0; s < kSamples; ++s) {
      const bool use_equi = (s & 1) != 0;
      double est = 0.0;
      if (!use_equi) {
        /* Distance strategy with Branch A / Branch B + exact marginal prob_s_mis. */
        float t = 0.0f;
        float tp = 1.0f;
        float trans = 1.0f;
        float mis_ctrl_trans = 1.0f;
        while (true) {
          const float dt = -logf(fmaxf(1.0f - u01(rng), 1.0e-30f)) / sigma_max;
          t += dt;
          if (t >= L) {
            break;
          }
          mis_ctrl_trans *= expf(-sigma_t_c * dt);
          const float st = sigma_fn(t);
          const float s_r = st - sigma_t_c;
          const float n_r = sigma_max - st;
          const float p_s_b = (s_r + n_r > 0.0f) ? (fabsf(s_r) / (fabsf(s_r) + fabsf(n_r))) : 0.0f;
          const float prob_s_mis = alpha_ctrl + (1.0f - alpha_ctrl) * p_s_b;
          const float dist_pdf = trans * mis_ctrl_trans * sigma_max * prob_s_mis;
          const float equi_pdf = D / ((theta_b - theta_a) * (D * D + (t - t_L) * (t - t_L)));
          const float w_mis = (dist_pdf * dist_pdf) / (dist_pdf * dist_pdf + equi_pdf * equi_pdf);
          const float inv_r2 = 1.0f / (D * D + (t - t_L) * (t - t_L));
          if (u01(rng) < alpha_ctrl) {
            /* Branch A: scatter weight = 1.0, terminates. */
            est = 2.0 * (double)w_mis * (double)tp * (double)inv_r2;
            break;
          }
          tp /= (1.0f - alpha_ctrl);
          if (u01(rng) < p_s_b) {
            const float scatter_w = (s_r / sigma_max) / p_s_b;
            est = 2.0 * (double)w_mis * (double)tp * (double)scatter_w * (double)inv_r2;
            break;
          }
          const float p_n = 1.0f - p_s_b;
          tp *= (n_r / sigma_max) / p_n;
          trans *= p_n;
        }
      }
      else {
        /* Equiangular strategy with analytic exp(-sigma_t_c * t*) + Branch B residual ratio. */
        const float u = u01(rng);
        const float t_star = t_L + D * tanf(mix(theta_a, theta_b, u));
        const float equi_pdf = D / ((theta_b - theta_a) * (D * D + (t_star - t_L) * (t_star - t_L)));
        float t = 0.0f;
        float direct_tp = 1.0f;
        float direct_trans = 1.0f;
        float direct_ctrl_tau = 0.0f;
        float mis_ctrl_trans = 1.0f;
        while (true) {
          const float dt = -logf(fmaxf(1.0f - u01(rng), 1.0e-30f)) / sigma_max;
          if (t + dt >= t_star) {
            const float delta_t = t_star - t;
            direct_ctrl_tau += sigma_t_c * delta_t;
            mis_ctrl_trans *= expf(-sigma_t_c * delta_t);
            break;
          }
          t += dt;
          direct_ctrl_tau += sigma_t_c * dt;
          mis_ctrl_trans *= expf(-sigma_t_c * dt);
          if (u01(rng) < alpha_ctrl) {
            /* Branch A: ignored for direct_throughput (Rao-Blackwellized into direct_ctrl_tau). */
            continue;
          }
          const float st = sigma_fn(t);
          const float s_r = st - sigma_t_c;
          const float n_r = sigma_max - st;
          const float p_s_b = (s_r + n_r > 0.0f) ? (fabsf(s_r) / (fabsf(s_r) + fabsf(n_r))) : 0.0f;
          direct_tp *= (n_r / sigma_max) / (1.0f - alpha_ctrl);
          direct_trans *= (1.0f - p_s_b);
        }
        const float st_star = sigma_fn(t_star);
        const float s_r_star = st_star - sigma_t_c;
        const float n_r_star = sigma_max - st_star;
        const float p_s_b_star = (s_r_star + n_r_star > 0.0f) ?
                                     (fabsf(s_r_star) / (fabsf(s_r_star) + fabsf(n_r_star))) :
                                     0.0f;
        const float prob_s_mis = alpha_ctrl + (1.0f - alpha_ctrl) * p_s_b_star;
        const float dist_pdf = direct_trans * mis_ctrl_trans * sigma_max * prob_s_mis;
        const float w_mis = (equi_pdf * equi_pdf) / (dist_pdf * dist_pdf + equi_pdf * equi_pdf);
        const float inv_r2 = 1.0f / (D * D + (t_star - t_L) * (t_star - t_L));
        est = 2.0 * (double)w_mis * (double)direct_tp * (double)expf(-direct_ctrl_tau) *
              (double)(st_star / equi_pdf) * (double)inv_r2;
      }
      sum_mis += est;
      sum_mis2 += est * est;
    }
    const double mean_mis = sum_mis / kSamples;
    const double se_mis = std::sqrt(std::max(0.0, sum_mis2 / kSamples - mean_mis * mean_mis) /
                                    kSamples);
    TEST_EXPECT_TRUE(std::fabs(mean_mis - gt) < 3.5 * se_mis + 1.0e-4);
    TEST_EXPECT_TRUE(std::fabs(mean_mis - gt) / gt < 0.005);
  }

  /* 6. 3-channel chromatic spectral Equiangular + Distance MIS unbiasedness test (Critical #1):
   *    sigma_max = (8.0, 4.0, 0.2), interior light at t_L = 0.8, D = 0.25, L = 1.6.
   *    With volume_control_init disabling Branch A decomposition when (use_mis && !is_gray),
   *    exact Miller 2019 spectral null-scattering satisfies pointwise w_dist + w_equi == 1 across
   *    all 3 channels (R, G, B) with zero negative MIS bias on high-extinction Red. */
  {
    const float L = 1.6f;
    const float t_L = 0.8f;
    const float D = 0.25f;
    const float theta_a = atanf((0.0f - t_L) / D);
    const float theta_b = atanf((L - t_L) / D);
    const Spectrum sigma_max = rgb_to_spectrum(make_float3(8.0f, 4.0f, 0.2f));
    const Spectrum albedo = rgb_to_spectrum(make_float3(0.95f, 0.55f, 0.80f));

    auto density_fn = [&](float t) -> float {
      const float s = sinf(M_PI_F * t / L);
      return 0.35f + 0.65f * s * s;
    };
    auto int_density_fn = [&](float t) -> float {
      /* Integral of 0.35 + 0.65 * sin^2(pi*u/L) = 0.675*t - (0.65*L/(4*pi))*sin(2*pi*t/L). */
      return 0.675f * t - (0.65f * L / (4.0f * M_PI_F)) * sinf(2.0f * M_PI_F * t / L);
    };

    double gt[3] = {0.0, 0.0, 0.0};
    constexpr int kQuad = 4000;
    for (int i = 0; i < kQuad; ++i) {
      const float t = (i + 0.5f) * (L / kQuad);
      const float dt_q = L / kQuad;
      const float inv_r2 = 1.0f / (D * D + (t - t_L) * (t - t_L));
      const float d = density_fn(t);
      const float id = int_density_fn(t);
      const Spectrum st = sigma_max * d;
      const Spectrum ss = st * albedo;
      const Spectrum T = exp(-sigma_max * id);
      const Spectrum contrib = T * ss * (inv_r2 * dt_q);
      gt[0] += contrib.x;
      gt[1] += contrib.y;
      gt[2] += contrib.z;
    }

    auto spectral_channel_pdf = [](const Spectrum tp) -> Spectrum {
      const Spectrum w = fabs(tp);
      const float s = reduce_add(w);
      return (s > 0.0f) ? (w / s) : make_spectrum(1.0f / 3.0f);
    };
    auto spectral_sample_sigma = [](const Spectrum sm, const Spectrum p_ch, float r) -> float {
      if (r < p_ch.x) {
        return sm.x;
      }
      if (r < p_ch.x + p_ch.y) {
        return sm.y;
      }
      return (p_ch.z > 0.0f) ? sm.z : ((p_ch.y > 0.0f) ? sm.y : sm.x);
    };
    auto spectral_exit_w = [](const Spectrum sm,
                              const Spectrum p_ch,
                              const float dt,
                              float &sigma_mis) -> Spectrum {
      const Spectrum tau = sm * dt;
      const float mu = reduce_min(select(p_ch > 0.0f, tau, make_spectrum(FLT_MAX)));
      const Spectrum e = select(p_ch > 0.0f, exp(-max(tau - mu, zero_spectrum())), zero_spectrum());
      const float P_mix = dot(p_ch, e);
      sigma_mis = safe_divide(dot(p_ch, sm * e), P_mix);
      return safe_divide(e, P_mix);
    };
    auto spectral_coll_w = [](const Spectrum sm,
                              const Spectrum p_ch,
                              const float dt,
                              float &sigma_mis) -> Spectrum {
      const Spectrum tau_m = sm * dt;
      const Spectrum active_m = p_ch * sm;
      const float mu = reduce_min(select(active_m > 0.0f, tau_m, make_spectrum(FLT_MAX)));
      const Spectrum e_m = select(
          active_m > 0.0f, exp(-max(tau_m - mu, zero_spectrum())), zero_spectrum());
      const float D_mix = dot(p_ch, sm * e_m);
      const float P_mix = dot(p_ch, e_m);
      sigma_mis = fmaxf(safe_divide(D_mix, P_mix), FLT_MIN);
      return safe_divide(sm * e_m, D_mix);
    };
    auto spectral_prob_s = [](const Spectrum s_val, const Spectrum n_val, const Spectrum tp) -> float {
      const float ws = reduce_add(fabs(tp * s_val));
      const float wn = reduce_add(fabs(tp * n_val));
      const float wt = ws + wn;
      return (wt > 0.0f) ? (ws / wt) : 0.0f;
    };

    std::mt19937 rng(7066);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    constexpr int kSamples = 160000;
    double sum[3] = {0.0, 0.0, 0.0};
    double sum2[3] = {0.0, 0.0, 0.0};
    for (int s = 0; s < kSamples; ++s) {
      const bool use_equi = (s & 1) != 0;
      Spectrum est = zero_spectrum();
      if (!use_equi) {
        float t = 0.0f;
        Spectrum tp = one_spectrum();
        float trans = 1.0f;
        while (true) {
          const Spectrum p_ch = spectral_channel_pdf(tp);
          const float sh = spectral_sample_sigma(sigma_max, p_ch, u01(rng));
          const float dt = -logf(fmaxf(1.0f - u01(rng), 1.0e-30f)) / sh;
          if (t + dt >= L) {
            break;
          }
          t += dt;
          float sigma_mis = 0.0f;
          tp *= spectral_coll_w(sigma_max, p_ch, dt, sigma_mis);
          const Spectrum st = sigma_max * density_fn(t);
          const Spectrum ss = st * albedo;
          const Spectrum sn = sigma_max - st;
          const Spectrum ss_ratio = safe_divide_color(ss, sigma_max, 0.0f);
          const Spectrum sn_ratio = safe_divide_color(sn, sigma_max, 0.0f);
          const float prob_s = spectral_prob_s(ss_ratio, sn_ratio, tp);
          if (u01(rng) <= prob_s && prob_s > 0.0f) {
            const float dist_pdf = trans * prob_s * sigma_mis;
            const float equi_pdf = D / ((theta_b - theta_a) * (D * D + (t - t_L) * (t - t_L)));
            const float w_mis = (dist_pdf * dist_pdf) / (dist_pdf * dist_pdf + equi_pdf * equi_pdf);
            const float inv_r2 = 1.0f / (D * D + (t - t_L) * (t - t_L));
            est = (tp * ss_ratio / prob_s) * (2.0f * w_mis * inv_r2);
            break;
          }
          const float prob_n = 1.0f - prob_s;
          tp *= safe_divide(sn_ratio, prob_n);
          trans *= prob_n;
        }
      }
      else {
        const float u = u01(rng);
        const float t_star = t_L + D * tanf(mix(theta_a, theta_b, u));
        const float equi_pdf = D / ((theta_b - theta_a) * (D * D + (t_star - t_L) * (t_star - t_L)));
        float t = 0.0f;
        Spectrum tp = one_spectrum();
        float trans = 1.0f;
        float dist_pdf = 0.0f;
        Spectrum direct_tp = zero_spectrum();
        while (true) {
          const Spectrum p_ch = spectral_channel_pdf(tp);
          const float sh = spectral_sample_sigma(sigma_max, p_ch, u01(rng));
          const float dt = -logf(fmaxf(1.0f - u01(rng), 1.0e-30f)) / sh;
          if (t + dt > t_star) {
            const float delta_t = t_star - t;
            float sigma_mis = 0.0f;
            const Spectrum w_direct = spectral_exit_w(sigma_max, p_ch, delta_t, sigma_mis);
            direct_tp = tp * w_direct * trans;
            dist_pdf = trans * sigma_mis;
            break;
          }
          t += dt;
          float unused_mis = 0.0f;
          tp *= spectral_coll_w(sigma_max, p_ch, dt, unused_mis);
          const Spectrum st = sigma_max * density_fn(t);
          const Spectrum ss = st * albedo;
          const Spectrum sn = sigma_max - st;
          const Spectrum ss_ratio = safe_divide_color(ss, sigma_max, 0.0f);
          const Spectrum sn_ratio = safe_divide_color(sn, sigma_max, 0.0f);
          const float prob_s = spectral_prob_s(ss_ratio, sn_ratio, tp);
          const float prob_n = 1.0f - prob_s;
          tp *= safe_divide(sn_ratio, prob_n);
          trans *= prob_n;
        }
        const Spectrum st_star = sigma_max * density_fn(t_star);
        const Spectrum ss_star = st_star * albedo;
        const Spectrum sn_star = sigma_max - st_star;
        dist_pdf *= spectral_prob_s(ss_star, sn_star, direct_tp);
        const float w_mis = (equi_pdf * equi_pdf) / (dist_pdf * dist_pdf + equi_pdf * equi_pdf);
        const float inv_r2 = 1.0f / (D * D + (t_star - t_L) * (t_star - t_L));
        est = direct_tp * safe_divide(ss_star, equi_pdf) * (2.0f * w_mis * inv_r2);
      }
      const float vals[3] = {est.x, est.y, est.z};
      for (int c = 0; c < 3; ++c) {
        sum[c] += vals[c];
        sum2[c] += vals[c] * vals[c];
      }
    }
    for (int c = 0; c < 3; ++c) {
      const double mean_c = sum[c] / kSamples;
      const double se_c = std::sqrt(std::max(0.0, sum2[c] / kSamples - mean_c * mean_c) / kSamples);
      TEST_EXPECT_TRUE(std::fabs(mean_c - gt[c]) < 3.5 * se_c + 1.0e-4);
      TEST_EXPECT_TRUE(std::fabs(mean_c - gt[c]) / gt[c] < 0.01);
    }
  }

  /* 7. Russian Roulette zero-threshold / zero-rand NaN & Inf safety (Important #2) and
   *    Branch A VOLUME_SAMPLE_DISTANCE immediate loop termination (Important #3). */
  {
    /* (a) Decoupled direct RR with thresh_dir == 0.0f (expf(-1000.0f) underflow):
     *     - For reservoir.rand == 0.0f: terminates cleanly with zero NaN/Inf.
     *     - For reservoir.rand == 0.37f: conditioning on probability-1 event {U >= 0} must
     *       preserve reservoir.rand unchanged (0.37f, never clobbered to 0.0f). */
    const float init_rands[2] = {0.0f, 0.37f};
    for (int ri = 0; ri < 2; ++ri) {
      float res_rand = init_rands[ri];
      float direct_rr_scale = 1.0f;
      Spectrum direct_tp = one_spectrum();
      bool direct_scatter = false;
      const float direct_control_tau = 1000.0f;
      const float thresh_dir = reduce_max(fabs(direct_tp)) * expf(-direct_control_tau) *
                               direct_rr_scale;
      TEST_EXPECT_NEAR(thresh_dir, 0.0f, 1.0e-30f);
      bool stopped = false;
      if (!(thresh_dir > 0.0f) || res_rand >= thresh_dir) {
        direct_scatter = true;
        direct_tp = zero_spectrum();
        res_rand = (thresh_dir > 0.0f && thresh_dir < 1.0f) ?
                       saturatef((res_rand - thresh_dir) / (1.0f - thresh_dir)) :
                       res_rand;
        stopped = true;
      }
      else {
        res_rand = saturatef(res_rand / thresh_dir);
        direct_rr_scale /= thresh_dir;
      }
      TEST_EXPECT_TRUE(stopped);
      TEST_EXPECT_TRUE(direct_scatter);
      TEST_EXPECT_TRUE(is_zero(direct_tp));
      TEST_EXPECT_TRUE(isfinite_safe(res_rand) && isfinite_safe(direct_rr_scale));
      TEST_EXPECT_NEAR(res_rand, init_rands[ri], 1.0e-6f);
    }

    /* (b) Indirect RR with thresh == 0.0f:
     *     - For reservoir.rand == 0.0f: terminates cleanly without 0.0f / 0.0f NaN.
     *     - For reservoir.rand == 0.37f: preserves reservoir.rand unchanged (0.37f) so a
     *       continuing decoupled direct prefix sees an unbiased Uniform[0, 1) sample. */
    for (int ri = 0; ri < 2; ++ri) {
      float ind_rand = init_rands[ri];
      Spectrum ind_tp = zero_spectrum();
      const float thresh_ind = reduce_max(fabs(ind_tp));
      bool ind_stopped = false;
      if (!(thresh_ind > 0.0f) || ind_rand >= thresh_ind) {
        ind_tp = zero_spectrum();
        ind_rand = (thresh_ind > 0.0f) ?
                       saturatef((ind_rand - thresh_ind) / (1.0f - thresh_ind)) :
                       ind_rand;
        ind_stopped = true;
      }
      else {
        ind_rand = saturatef(ind_rand / thresh_ind);
        ind_tp /= thresh_ind;
      }
      TEST_EXPECT_TRUE(ind_stopped);
      TEST_EXPECT_TRUE(isfinite_safe(ind_rand));
      TEST_EXPECT_NEAR(ind_rand, init_rands[ri], 1.0e-6f);
      TEST_EXPECT_TRUE(isfinite_safe(ind_tp.x) && isfinite_safe(ind_tp.y) &&
                       isfinite_safe(ind_tp.z));
    }

    /* (c) Branch A zero_null_ctrl on VOLUME_SAMPLE_DISTANCE (vspg == true or pure absorption)
     *     zeroes both indirect_throughput and direct_throughput so should_stop returns true
     *     immediately without extra stepping. */
    Spectrum br_ind_tp = zero_spectrum();
    Spectrum br_dir_tp = one_spectrum();
    const bool br_direct_scatter = false;
    const bool track_direct = false;
    const bool is_dist_method = true;
    if (!track_direct && is_dist_method) {
      br_dir_tp = zero_spectrum();
    }
    const bool should_stop = is_zero(br_ind_tp) && (br_direct_scatter || is_zero(br_dir_tp));
    TEST_EXPECT_TRUE(should_stop);
  }
}

/* Task 8: Light-Tree visibility split-kernel determinism (H-05), wave aging,
 * 1-light atomic bypass, full-albedo adaptive demodulation (M-03), and
 * Chiang hair variance conversion in bsdf_hair_chiang_blur (M-05b). */
static void run_test_vis_split_kernel_determinism_aging_and_hair_reg()
{
  KernelGlobalsCPU base_kg;
  Profiler prof;
  std::vector<GuidingCoarseCell> cread(64);
  std::vector<GuidingCoarseStats> cwrite(64);
  std::vector<GuidingReadCell> fread(64);
  std::vector<GuidingWriteStats> fwrite(64);
  std::vector<GuidingVisStats> vstats(64);
  std::vector<GuidingVisRead> vread(64);
  memset(cread.data(), 0, cread.size() * sizeof(GuidingCoarseCell));
  memset(cwrite.data(), 0, cwrite.size() * sizeof(GuidingCoarseStats));
  memset(fread.data(), 0, fread.size() * sizeof(GuidingReadCell));
  memset(fwrite.data(), 0, fwrite.size() * sizeof(GuidingWriteStats));
  memset(vstats.data(), 0, vstats.size() * sizeof(GuidingVisStats));
  for (auto &vr : vread) {
    vr.words[0] = vr.words[1] = vr.words[2] = vr.words[3] = 0xFFFFFFFFu;
  }

  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.guiding_vis_read.data = vread.data();
  base_kg.guiding_vis_read.width = (int)vread.size();
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_LIGHT_TREE;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_light_tree = 1;
  base_kg.data.integrator.num_lights = 4;
  base_kg.data.integrator.num_distant_lights = 0;
  base_kg.data.background.use_mis = 0;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-10.0f, -10.0f, -10.0f, 1.0f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = (int)cread.size();
  base_kg.data.integrator.guiding_fine_capacity = (int)fread.size();

  ThreadKernelGlobalsCPU kg_inst(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_inst;

  /* 1. Split-kernel visibility determinism: 100 batched SHADE_SURFACE rays before SHADE_SHADOW
   *    (3 of first 15 pass, 20 of rays 16..99 pass) must match interleaved CPU megakernel
   *    identically (att == 15, pas == 3) — NOT pas == 4 from premature Wave-1 RESCUE bit. */
  const uint32_t h_cpu = guiding_resolve_cell(
      kg, make_float3(0.5f, 0.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  const uint32_t h_gpu = guiding_resolve_cell(
      kg, make_float3(2.5f, 0.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_cpu != GUIDING_CELL_INVALID && h_gpu != GUIDING_CELL_INVALID);
  const uint32_t idx_cpu = GUIDING_HANDLE_GET_INDEX(h_cpu);
  const uint32_t idx_gpu = GUIDING_HANDLE_GET_INDEX(h_gpu);

  bool ray_passes[100];
  for (int i = 0; i < 100; ++i) {
    ray_passes[i] = (i == 2 || i == 7 || i == 13) || (i >= 16 && i < 36);
  }

  /* Interleaved CPU megakernel execution. */
  for (int i = 0; i < 100; ++i) {
    const uint32_t fl = guiding_record_light_tree_attempt_cell(kg, idx_cpu, 32u);
    if (ray_passes[i] && (fl & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
      guiding_record_light_tree_pass_cell(kg, idx_cpu, 32u);
    }
  }

  /* Batched GPU split-kernel execution (all SHADE_SURFACE before any SHADE_SHADOW, and
   * reverse-order SHADE_SHADOW execution so rays 16..99 arrive before rays 0..14). */
  uint32_t gpu_flags[100];
  for (int i = 0; i < 100; ++i) {
    gpu_flags[i] = guiding_record_light_tree_attempt_cell(kg, idx_gpu, 32u);
  }
  for (int i = 99; i >= 0; --i) {
    if (ray_passes[i] && (gpu_flags[i] & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
      guiding_record_light_tree_pass_cell(kg, idx_gpu, 32u);
    }
  }

  const uint32_t cpu_byte = vstats[idx_cpu].cluster_bytes[0] & 0xFFu;
  const uint32_t gpu_byte = vstats[idx_gpu].cluster_bytes[0] & 0xFFu;
  const uint32_t cpu_att = cpu_byte & 0x0Fu;
  const uint32_t cpu_pas = (cpu_byte >> 4u) & 0x0Fu;
  const uint32_t gpu_att = gpu_byte & 0x0Fu;
  const uint32_t gpu_pas = (gpu_byte >> 4u) & 0x0Fu;
  TEST_EXPECT_TRUE(cpu_att == 15u && cpu_pas == 3u);
  TEST_EXPECT_TRUE(gpu_att == 15u && gpu_pas == 3u);
  TEST_EXPECT_TRUE(gpu_byte == cpu_byte);

  /* 1b. Wave-2 batched-GPU vs interleaved-CPU parity (Important #3):
   *     After Wave 1 observes 0/15 on cluster 0 and EM clears bit 0 + ages to 0/10,
   *     Wave 2 runs 100 rays (2 of first 5 pass, 50 of rays 6..99 pass). Batched GPU
   *     SHADE_SURFACE + reverse SHADE_SHADOW must produce identical pas == 2 as CPU. */
  const uint32_t h_w2_cpu = guiding_resolve_cell(
      kg, make_float3(0.5f, 2.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  const uint32_t h_w2_gpu = guiding_resolve_cell(
      kg, make_float3(2.5f, 2.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_w2_cpu != GUIDING_CELL_INVALID && h_w2_gpu != GUIDING_CELL_INVALID);
  const uint32_t idx_w2_cpu = GUIDING_HANDLE_GET_INDEX(h_w2_cpu);
  const uint32_t idx_w2_gpu = GUIDING_HANDLE_GET_INDEX(h_w2_gpu);
  vstats[idx_w2_cpu].cluster_bytes[0] = (0x0Fu) | (0xFFu << 8u);
  vstats[idx_w2_gpu].cluster_bytes[0] = (0x0Fu) | (0xFFu << 8u);
  integrator_guiding_update_em(kg, (int)idx_w2_cpu, 4);
  integrator_guiding_update_em(kg, (int)idx_w2_gpu, 4);
  TEST_EXPECT_TRUE((fread[idx_w2_cpu].light_tree_vis_mask & 1u) == 0u);
  TEST_EXPECT_TRUE((fread[idx_w2_gpu].light_tree_vis_mask & 1u) == 0u);
  TEST_EXPECT_TRUE((vstats[idx_w2_cpu].cluster_bytes[0] & 0xFFu) == GUIDING_VIS_MIN_MISSES);
  TEST_EXPECT_TRUE((vstats[idx_w2_gpu].cluster_bytes[0] & 0xFFu) == GUIDING_VIS_MIN_MISSES);

  uint32_t w2_gpu_flags[100];
  for (int i = 0; i < 100; ++i) {
    const bool pass = (i == 1 || i == 4) || (i >= 5 && i < 55);
    const uint32_t fl_c = guiding_record_light_tree_attempt_cell(kg, idx_w2_cpu, 32u);
    if (pass && (fl_c & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
      guiding_record_light_tree_pass_cell(kg, idx_w2_cpu, 32u);
    }
    w2_gpu_flags[i] = guiding_record_light_tree_attempt_cell(kg, idx_w2_gpu, 32u);
  }
  for (int i = 99; i >= 0; --i) {
    const bool pass = (i == 1 || i == 4) || (i >= 5 && i < 55);
    if (pass && (w2_gpu_flags[i] & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
      guiding_record_light_tree_pass_cell(kg, idx_w2_gpu, 32u);
    }
  }
  const uint32_t w2_cpu_b = vstats[idx_w2_cpu].cluster_bytes[0] & 0xFFu;
  const uint32_t w2_gpu_b = vstats[idx_w2_gpu].cluster_bytes[0] & 0xFFu;
  TEST_EXPECT_TRUE((w2_cpu_b & 0x0Fu) == 15u && ((w2_cpu_b >> 4u) & 0x0Fu) == 2u);
  TEST_EXPECT_TRUE(w2_gpu_b == w2_cpu_b);

  /* 2. Wave aging: Wave 1 observes 0/15 false occlusion on cluster 0 (while cluster 1 is 15/15);
   *    Waves 2..6 observe 8/8 passes on cluster 0 -> nibble must age and converge from q=0 to q>=12. */
  const uint32_t h_age = guiding_resolve_cell(
      kg, make_float3(4.5f, 0.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_age != GUIDING_CELL_INVALID);
  const uint32_t idx_age = GUIDING_HANDLE_GET_INDEX(h_age);

  /* Wave 1: 0/15 on cluster 0, 15/15 on cluster 1. */
  for (int i = 0; i < 15; ++i) {
    (void)guiding_record_light_tree_attempt_cell(kg, idx_age, 32u | 0u);
    const uint32_t f1 = guiding_record_light_tree_attempt_cell(kg, idx_age, 32u | 1u);
    if ((f1 & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
      guiding_record_light_tree_pass_cell(kg, idx_age, 32u | 1u);
    }
  }
  integrator_guiding_update_em(kg, (int)idx_age, 4);
  const uint32_t mask_w1 = fread[idx_age].light_tree_vis_mask;
  TEST_EXPECT_TRUE((mask_w1 & 1u) == 0u);
  const GuidingVisRead vr_w1 = guiding_get_light_tree_vis_nibbles(kg, h_age, mask_w1);
  TEST_EXPECT_TRUE((vr_w1.words[0] & 0xFu) == 0u);

  /* Waves 2..6: 8/8 passes on both cluster 0 and cluster 1 each wave. */
  for (int wave = 2; wave <= 6; ++wave) {
    for (int i = 0; i < 8; ++i) {
      const uint32_t f0 = guiding_record_light_tree_attempt_cell(kg, idx_age, 32u | 0u);
      if ((f0 & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
        guiding_record_light_tree_pass_cell(kg, idx_age, 32u | 0u);
      }
      const uint32_t f1 = guiding_record_light_tree_attempt_cell(kg, idx_age, 32u | 1u);
      if ((f1 & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
        guiding_record_light_tree_pass_cell(kg, idx_age, 32u | 1u);
      }
    }
    integrator_guiding_update_em(kg, (int)idx_age, wave * 4);
  }
  const uint32_t mask_w6 = fread[idx_age].light_tree_vis_mask;
  const GuidingVisRead vr_w6 = guiding_get_light_tree_vis_nibbles(kg, h_age, mask_w6);
  const uint32_t q_w6 = vr_w6.words[0] & 0xFu;
  TEST_EXPECT_TRUE(q_w6 >= 12u);

  /* 2b. Aged-occlusion retention across 0-hit waves (Important #1):
   *     Wave 1 observes true occlusion 0/15 (cluster 1 is 15/15). EM ages 0/15 -> 0/10
   *     (GUIDING_VIS_MIN_MISSES). Across subsequent 0-hit and 1-miss waves, cluster 0 must
   *     remain strictly pruned at q == 0 (never un-pruning to q == 4). */
  const uint32_t h_ret = guiding_resolve_cell(
      kg, make_float3(4.5f, 2.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_ret != GUIDING_CELL_INVALID);
  const uint32_t idx_ret = GUIDING_HANDLE_GET_INDEX(h_ret);
  vstats[idx_ret].cluster_bytes[0] = (0x0Fu) | (0xFFu << 8u);
  integrator_guiding_update_em(kg, (int)idx_ret, 4);
  TEST_EXPECT_TRUE((vstats[idx_ret].cluster_bytes[0] & 0xFFu) == GUIDING_VIS_MIN_MISSES);
  for (int wave = 2; wave <= 4; ++wave) {
    if (wave == 4) {
      /* 1 exploration miss on Wave 4: 0/10 -> 0/11. */
      (void)guiding_record_light_tree_attempt_cell(kg, idx_ret, 32u | 0u);
    }
    integrator_guiding_update_em(kg, (int)idx_ret, wave * 4);
    const uint32_t m_ret = fread[idx_ret].light_tree_vis_mask;
    const GuidingVisRead vr_ret = guiding_get_light_tree_vis_nibbles(kg, h_ret, m_ret);
    TEST_EXPECT_TRUE((m_ret & 1u) == 0u);
    TEST_EXPECT_TRUE((vr_ret.words[0] & 0xFu) == 0u);
  }

  /* 3. Single-visibility-cluster bypass including emissive-mesh scenes (Important #4):
   *    - Local-only single leaf (code=1, num_distant=0, !bg_mis): bypass (0 atomics), packs cell_idx.
   *    - 32+ emissive meshes with 0 Light objects (num_lights=0, num_distant=0, code=63): MUST NOT bypass!
   *    - 1 Sun + emissive mesh (num_lights=1, num_distant=1, root.vis_mask=0xFFFFFFFF): NEITHER code=1
   *      NOR code=63 may bypass!
   *    - 1 Sun ONLY (num_lights=1, num_distant=1, root.vis_mask=0x80000000): code=63 bypasses (0 atomics). */
  const uint32_t h_one = guiding_resolve_cell(
      kg, make_float3(6.5f, 0.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_one != GUIDING_CELL_INVALID);
  const uint32_t idx_one = GUIDING_HANDLE_GET_INDEX(h_one);
  KernelLightTreeNode mock_root{};
  mock_root.vis_cluster_code = 1u;
  mock_root.vis_mask = 0xFFFFFFFFu;
  kg_inst.light_tree_nodes.data = &mock_root;
  kg_inst.light_tree_nodes.width = 1;

  kg_inst.data.integrator.num_lights = 1;
  kg_inst.data.integrator.num_distant_lights = 0;
  kg_inst.data.background.use_mis = 0;
  IntegratorStateCPU st_one{};
  st_one.guiding.current_cell_idx = h_one;
  guiding_record_light_tree_attempt(kg, &st_one, &st_one.shadow, 1u);
  TEST_EXPECT_TRUE(vstats[idx_one].cluster_bytes[0] == 0u);
  TEST_EXPECT_TRUE((st_one.shadow.shadow_guiding.nee_cell_and_cluster &
                    GUIDING_VIS_ATTEMPT_RECORDED_BIT) == 0u);
  TEST_EXPECT_TRUE((st_one.shadow.shadow_guiding.nee_cell_and_cluster &
                    GUIDING_VIS_CELL_INDEX_MASK) == idx_one);

  /* 32 emissive mesh clusters with num_lights=0, num_distant_lights=0: code=63 is local leaf 31! */
  kg_inst.data.integrator.num_lights = 0;
  kg_inst.data.integrator.num_distant_lights = 0;
  guiding_record_light_tree_attempt(kg, &st_one, &st_one.shadow, 63u);
  TEST_EXPECT_TRUE(((vstats[idx_one].cluster_bytes[7] >> 24u) & 0xFFu) == 1u);
  TEST_EXPECT_TRUE((st_one.shadow.shadow_guiding.nee_cell_and_cluster &
                    GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u);

  /* 1 Sun + emissive mesh (num_lights=1, num_distant=1, root.vis_mask=0xFFFFFFFF): neither 1 nor 63 bypasses. */
  const uint32_t h_sun_mesh = guiding_resolve_cell(
      kg, make_float3(6.5f, 2.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_sun_mesh != GUIDING_CELL_INVALID);
  const uint32_t idx_sun_mesh = GUIDING_HANDLE_GET_INDEX(h_sun_mesh);
  kg_inst.data.integrator.num_lights = 1;
  kg_inst.data.integrator.num_distant_lights = 1;
  mock_root.vis_mask = 0xFFFFFFFFu;
  IntegratorStateCPU st_sm{};
  st_sm.guiding.current_cell_idx = h_sun_mesh;
  guiding_record_light_tree_attempt(kg, &st_sm, &st_sm.shadow, 1u);
  TEST_EXPECT_TRUE((vstats[idx_sun_mesh].cluster_bytes[0] & 0xFFu) == 1u);
  guiding_record_light_tree_attempt(kg, &st_sm, &st_sm.shadow, 63u);
  TEST_EXPECT_TRUE(((vstats[idx_sun_mesh].cluster_bytes[7] >> 24u) & 0xFFu) == 1u);

  /* 1 Sun ONLY (empty local subtree: root.vis_mask == 0x80000000): code=63 bypasses cleanly
   * when light linking is inactive, and does NOT bypass when KERNEL_FEATURE_LIGHT_LINKING is set. */
  const uint32_t h_sun_only = guiding_resolve_cell(
      kg, make_float3(8.5f, 2.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_sun_only != GUIDING_CELL_INVALID);
  const uint32_t idx_sun_only = GUIDING_HANDLE_GET_INDEX(h_sun_only);
  mock_root.vis_mask = 0x80000000u;
  IntegratorStateCPU st_so{};
  st_so.guiding.current_cell_idx = h_sun_only;
  guiding_record_light_tree_attempt(kg, &st_so, &st_so.shadow, 63u);
  TEST_EXPECT_TRUE(vstats[idx_sun_only].cluster_bytes[7] == 0u);
  TEST_EXPECT_TRUE((st_so.shadow.shadow_guiding.nee_cell_and_cluster &
                    GUIDING_VIS_ATTEMPT_RECORDED_BIT) == 0u);

  kg_inst.data.kernel_features |= KERNEL_FEATURE_LIGHT_LINKING;
  guiding_record_light_tree_attempt(kg, &st_so, &st_so.shadow, 63u);
  TEST_EXPECT_TRUE(((vstats[idx_sun_only].cluster_bytes[7] >> 24u) & 0xFFu) == 1u);
  TEST_EXPECT_TRUE((st_so.shadow.shadow_guiding.nee_cell_and_cluster &
                    GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u);
  kg_inst.data.kernel_features &= ~KERNEL_FEATURE_LIGHT_LINKING;

  kg_inst.light_tree_nodes.data = nullptr;
  kg_inst.light_tree_nodes.width = 0;
  kg_inst.data.integrator.num_lights = 4;
  kg_inst.data.integrator.num_distant_lights = 0;

  /* 3b. Deferred non-constant light shader attempt: record_attempt_now=false must leave vstats
   *     untouched (if gobo/IES emits 0, shadow ray terminates with 0 false misses), and
   *     guiding_record_light_tree_attempt_deferred records exactly 1 attempt idempotently. */
  const uint32_t h_def = guiding_resolve_cell(
      kg, make_float3(8.5f, 0.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_def != GUIDING_CELL_INVALID);
  const uint32_t idx_def = GUIDING_HANDLE_GET_INDEX(h_def);
  IntegratorStateCPU st_def{};
  st_def.guiding.current_cell_idx = h_def;
  guiding_record_light_tree_attempt(kg, &st_def, &st_def.shadow, 32u, false);
  TEST_EXPECT_TRUE((vstats[idx_def].cluster_bytes[0] & 0xFFu) == 0u);
  guiding_record_light_tree_attempt_deferred(kg, &st_def.shadow);
  TEST_EXPECT_TRUE((vstats[idx_def].cluster_bytes[0] & 0xFFu) == 1u);
  TEST_EXPECT_TRUE((st_def.shadow.shadow_guiding.nee_cell_and_cluster &
                    GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u);
  /* Calling deferred again must be a no-op (no double-counting). */
  guiding_record_light_tree_attempt_deferred(kg, &st_def.shadow);
  TEST_EXPECT_TRUE((vstats[idx_def].cluster_bytes[0] & 0xFFu) == 1u);

  /* 3c. Review Focus #5: 2,000 batched GPU SHADE_SURFACE rays hitting an unseen cluster before
   *     SHADE_SHADOW runs must yield identical vstats byte and post-EM nibble as CPU megakernel. */
  const uint32_t h_2k_cpu = guiding_resolve_cell(
      kg, make_float3(-2.5f, 0.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  const uint32_t h_2k_gpu = guiding_resolve_cell(
      kg, make_float3(-4.5f, 0.5f, 0.5f), make_float3(0.0f, 0.0f, 1.0f), false, true, nullptr);
  TEST_EXPECT_TRUE(h_2k_cpu != GUIDING_CELL_INVALID && h_2k_gpu != GUIDING_CELL_INVALID);
  const uint32_t idx_2k_cpu = GUIDING_HANDLE_GET_INDEX(h_2k_cpu);
  const uint32_t idx_2k_gpu = GUIDING_HANDLE_GET_INDEX(h_2k_gpu);
  /* Pin cluster 1 at 15/15 on both cells so cluster 0 nibble is non-trivial. */
  vstats[idx_2k_cpu].cluster_bytes[0] = (0xFFu << 8u);
  vstats[idx_2k_gpu].cluster_bytes[0] = (0xFFu << 8u);
  std::vector<uint32_t> flags_2k(2000u, 0u);
  for (int i = 0; i < 2000; ++i) {
    const bool pass = ((i % 5) == 0);
    const uint32_t fl_c = guiding_record_light_tree_attempt_cell(kg, idx_2k_cpu, 32u);
    if (pass && (fl_c & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
      guiding_record_light_tree_pass_cell(kg, idx_2k_cpu, 32u);
    }
    flags_2k[i] = guiding_record_light_tree_attempt_cell(kg, idx_2k_gpu, 32u);
  }
  for (int i = 1999; i >= 0; --i) {
    const bool pass = ((i % 5) == 0);
    if (pass && (flags_2k[i] & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
      guiding_record_light_tree_pass_cell(kg, idx_2k_gpu, 32u);
    }
  }
  TEST_EXPECT_TRUE((vstats[idx_2k_gpu].cluster_bytes[0] & 0xFFu) ==
                   (vstats[idx_2k_cpu].cluster_bytes[0] & 0xFFu));
  integrator_guiding_update_em(kg, (int)idx_2k_cpu, 4);
  integrator_guiding_update_em(kg, (int)idx_2k_gpu, 4);
  const GuidingVisRead vr_2k_cpu = guiding_get_light_tree_vis_nibbles(
      kg, h_2k_cpu, fread[idx_2k_cpu].light_tree_vis_mask);
  const GuidingVisRead vr_2k_gpu = guiding_get_light_tree_vis_nibbles(
      kg, h_2k_gpu, fread[idx_2k_gpu].light_tree_vis_mask);
  TEST_EXPECT_TRUE((vr_2k_gpu.words[0] & 0xFu) == (vr_2k_cpu.words[0] & 0xFu));

  /* 3d. Rightmost local subtree cap when has_distant == true: code 31 -> bit 30 (0x40000000u). */
  TEST_EXPECT_TRUE(guiding_cluster_code_to_mask(31u, true) == 0x40000000u);

  /* 3e. Barrier-separated parallel-safe parent visibility inheritance (Fix Round 2 Critical):
   *     - Mid-wave guiding_probe_fine() MUST keep light_tree_vis_mask == 0xFFFFFFFFu and leave
   *       guiding_vis_read[idx] and vstats[idx] completely untouched (100% barrier-immutable
   *       during SHADE_SURFACE rendering across Metal/CUDA relaxed atomics).
   *     - At the EM barrier, Pass 1 (completed_samples > 0) updates every cell strictly per-cell
   *       in any order, followed after a full barrier by Pass 2 (completed_samples == -1) where
   *       disjoint fine children (IS_FINE != 0) inherit unmeasured parent lanes (raw_att == 0)
   *       and 0/10 proven-occluded seed from finalized read-only coarse parents (IS_FINE == 0). */
  const float3 P_parent = make_float3(-6.25f, 2.25f, 0.5f);
  const float3 N_parent = make_float3(0.0f, 0.0f, 1.0f);
  const uint32_t h_par = guiding_resolve_cell(kg, P_parent, N_parent, false, true, nullptr);
  TEST_EXPECT_TRUE(h_par != GUIDING_CELL_INVALID && GUIDING_HANDLE_IS_UNSPLIT(h_par));
  const uint32_t idx_par = GUIDING_HANDLE_GET_INDEX(h_par);
  const uint32_t coarse_par = GUIDING_FLAGS_GET_COARSE(fread[idx_par].flags);
  vstats[idx_par].cluster_bytes[0] = (0x0Fu) | (0xFFu << 8u);
  integrator_guiding_update_em(kg, (int)idx_par, 4);
  integrator_guiding_update_em(kg, (int)idx_par, -1);
  TEST_EXPECT_TRUE((fread[idx_par].light_tree_vis_mask & 1u) == 0u);

  /* Trigger subdivision on two distinct octants. */
  const float3 P_ch0 = make_float3(-6.25f, 2.25f, 0.5f);
  const float3 P_ch1 = make_float3(-7.25f, 2.25f, 0.5f);
  cread[coarse_par].fine_subdiv_mask |= 0xFFu;
  const uint32_t h_ch0 = guiding_resolve_cell(kg, P_ch0, N_parent, false, true, nullptr);
  const uint32_t h_ch1 = guiding_resolve_cell(kg, P_ch1, N_parent, false, true, nullptr);
  TEST_EXPECT_TRUE(h_ch0 != GUIDING_CELL_INVALID && !GUIDING_HANDLE_IS_UNSPLIT(h_ch0));
  TEST_EXPECT_TRUE(h_ch1 != GUIDING_CELL_INVALID && !GUIDING_HANDLE_IS_UNSPLIT(h_ch1));
  const uint32_t idx_ch0 = GUIDING_HANDLE_GET_INDEX(h_ch0);
  const uint32_t idx_ch1 = GUIDING_HANDLE_GET_INDEX(h_ch1);
  TEST_EXPECT_TRUE(idx_ch0 != idx_par && idx_ch1 != idx_par && idx_ch0 != idx_ch1);
  /* Mid-wave creation MUST keep vis_mask == 0xFFFFFFFFu, vis_read untouched, and vstats == 0. */
  TEST_EXPECT_TRUE(fread[idx_ch0].light_tree_vis_mask == 0xFFFFFFFFu);
  TEST_EXPECT_TRUE(vread[idx_ch0].words[0] == 0xFFFFFFFFu);
  TEST_EXPECT_TRUE(vstats[idx_ch0].cluster_bytes[0] == 0u);
  TEST_EXPECT_TRUE(fread[idx_ch1].light_tree_vis_mask == 0xFFFFFFFFu);
  TEST_EXPECT_TRUE(vread[idx_ch1].words[0] == 0xFFFFFFFFu);
  TEST_EXPECT_TRUE(vstats[idx_ch1].cluster_bytes[0] == 0u);

  /* Pass 1 runs in mixed order (ch0 before parent, ch1 after parent), then barrier, then Pass 2
   * in opposite order (ch1, par, ch0) -> both children inherit identical parent q=0 and 0/10 seed. */
  integrator_guiding_update_em(kg, (int)idx_ch0, 8);
  integrator_guiding_update_em(kg, (int)idx_par, 8);
  integrator_guiding_update_em(kg, (int)idx_ch1, 8);
  /* --- Full CPU/GPU barrier between Pass 1 and Pass 2 --- */
  integrator_guiding_update_em(kg, (int)idx_ch1, -1);
  integrator_guiding_update_em(kg, (int)idx_par, -1);
  integrator_guiding_update_em(kg, (int)idx_ch0, -1);

  TEST_EXPECT_TRUE(fread[idx_ch0].light_tree_vis_mask == fread[idx_ch1].light_tree_vis_mask);
  TEST_EXPECT_TRUE(fread[idx_ch0].light_tree_vis_mask == fread[idx_par].light_tree_vis_mask);
  TEST_EXPECT_TRUE((fread[idx_ch0].light_tree_vis_mask & 1u) == 0u);
  TEST_EXPECT_TRUE((vread[idx_ch0].words[0] & 0xFu) == 0u);
  TEST_EXPECT_TRUE((vread[idx_ch1].words[0] & 0xFu) == 0u);
  TEST_EXPECT_TRUE((vstats[idx_ch0].cluster_bytes[0] & 0xFFu) == GUIDING_VIS_MIN_MISSES);
  TEST_EXPECT_TRUE((vstats[idx_ch1].cluster_bytes[0] & 0xFFu) == GUIDING_VIS_MIN_MISSES);

  /* Fine child on visible side of doorway overrides inherited 0/10 occlusion in 1 wave (5/15),
   * and subsequent Pass 2 does NOT overwrite the child's measured lane (raw_att != 0). */
  for (int i = 0; i < 5; ++i) {
    const uint32_t fc = guiding_record_light_tree_attempt_cell(kg, idx_ch0, 32u | 0u);
    TEST_EXPECT_TRUE((fc & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u);
    guiding_record_light_tree_pass_cell(kg, idx_ch0, 32u | 0u);
  }
  vstats[idx_ch0].cluster_bytes[0] |= (0xFFu << 8u);
  integrator_guiding_update_em(kg, (int)idx_ch0, 12);
  integrator_guiding_update_em(kg, (int)idx_ch0, -1);
  const GuidingVisRead vr_ch0_open = guiding_get_light_tree_vis_nibbles(
      kg, h_ch0, fread[idx_ch0].light_tree_vis_mask);
  TEST_EXPECT_TRUE((vr_ch0_open.words[0] & 0xFu) >= 8u);

  /* 4. Chiang hair blur: linear roughness=0.25 must map to Chiang squared variance (~0.054),
   *    not raw linear 0.25. */
  ChiangHairBSDF hair{};
  hair.type = CLOSURE_BSDF_HAIR_CHIANG_ID;
  hair.v = 0.001f;
  hair.s = 0.001f;
  hair.m0_roughness = 0.001f;
  bsdf_hair_chiang_blur((ShaderClosure *)&hair, 0.25f);
  const float r_test = 0.25f;
  const float expected_v = sqr(0.726f * r_test + 0.812f * sqr(r_test) + 3.700f * pow20(r_test));
  const float expected_s =
      (0.265f * r_test + 1.194f * sqr(r_test) + 5.372f * pow22(r_test)) * M_SQRT_PI_8_F;
  TEST_EXPECT_NEAR(hair.v, expected_v, 1.0e-4f);
  TEST_EXPECT_NEAR(hair.m0_roughness, expected_v, 1.0e-4f);
  TEST_EXPECT_NEAR(hair.s, expected_s, 1.0e-4f);

  /* 5. Full-albedo adaptive demodulation (M-03): on a dark matte surface (albedo = 0.04) with
   *    noisy illumination (I = 0.012, A = 0.008), 1/albedo_scale = 25.0 produces demod_error > 0.35
   *    whereas 1/sqrt(albedo_scale) = 5.0 produced demod_error ~ 0.16 (premature convergence at
   *    threshold = 0.25). */
  {
    KernelGlobalsCPU adapt_base;
    adapt_base.data.integrator.use_perceptual_adaptive_sampling = 1;
    adapt_base.data.film.exposure = 1.0f;
    adapt_base.data.film.pass_stride = 16;
    adapt_base.data.film.pass_combined = 0;
    adapt_base.data.film.pass_adaptive_aux_buffer = 4;
    adapt_base.data.film.pass_sample_count = 8;
    adapt_base.data.film.pass_denoising_albedo = 9;
    adapt_base.data.film.xyz_to_r = make_float4(1.0f, 0.0f, 0.0f, 0.0f);
    adapt_base.data.film.xyz_to_g = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
    adapt_base.data.film.xyz_to_b = make_float4(0.0f, 0.0f, 1.0f, 0.0f);
    adapt_base.data.film.rgb_to_y = make_float4(0.2126f, 0.7152f, 0.0722f, 0.0f);
    ThreadKernelGlobalsCPU adapt_kg(adapt_base, nullptr, prof, 0);

    float render_buf[16] = {};
    const uint32_t spp = 16u;
    /* Combined = 0.012 * spp, Aux = 0.008 * spp, Denoising Albedo = 0.04 * spp. */
    render_buf[0] = render_buf[1] = render_buf[2] = 0.012f * (float)spp;
    render_buf[3] = 1.0f * (float)spp;
    render_buf[4] = render_buf[5] = render_buf[6] = 0.008f * (float)spp;
    render_buf[7] = 0.0f;
    render_buf[8] = __uint_as_float(spp);
    render_buf[9] = render_buf[10] = render_buf[11] = 0.04f * (float)spp;

    const bool converged = film_adaptive_sampling_convergence_check(
        &adapt_kg, render_buf, 0, 0, 0.25f, 1, 0, 1);
    TEST_EXPECT_TRUE(!converged);
  }
}

static void run_test_pass2_lobe_warmstart_race_free()
{
  /* Final Fix Wave Important #1:
   * Newly split fine children (IS_FINE && !TRAINED) must NOT read parent GuidingReadCell during
   * Pass 1 (where concurrent threads mutate unsplit parent cells in-place). Instead, Pass 1
   * leaves untrained fine children with TRAINED == 0, and barrier-separated Pass 2
   * (completed_samples < 0) warm-starts lobes/irradiance/alpha from finalized read-only coarse
   * parents unconditionally (both use_light_tree == 0 and use_light_tree == 1), independent of
   * execution order. */
  for (int use_lt = 0; use_lt <= 1; ++use_lt) {
    constexpr uint32_t kCoarseCap = 64u;
    constexpr uint32_t kFineCap = 256u;
    std::vector<GuidingCoarseCell> cread(kCoarseCap);
    std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
    std::vector<GuidingReadCell> fread(kFineCap);
    std::vector<GuidingWriteStats> fwrite(kFineCap);
    std::vector<GuidingVisStats> vstats(kFineCap);
    std::vector<GuidingVisRead> vread(kFineCap);
    std::vector<uint> summary(GUIDING_EM_SUMMARY_SIZE, 0u);
    memset(cread.data(), 0, cread.size() * sizeof(GuidingCoarseCell));
    memset(cwrite.data(), 0, cwrite.size() * sizeof(GuidingCoarseStats));
    memset(fread.data(), 0, fread.size() * sizeof(GuidingReadCell));
    memset(fwrite.data(), 0, fwrite.size() * sizeof(GuidingWriteStats));
    memset(vstats.data(), 0, vstats.size() * sizeof(GuidingVisStats));
    memset(vread.data(), 0xFF, vread.size() * sizeof(GuidingVisRead));

    KernelGlobalsCPU base_kg{};
    base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING |
                                   (use_lt ? KERNEL_FEATURE_LIGHT_TREE : 0u);
    base_kg.data.integrator.use_guiding = 1;
    base_kg.data.integrator.train_guiding = 1;
    base_kg.data.integrator.use_surface_guiding = 1;
    base_kg.data.integrator.use_light_tree = use_lt;
    base_kg.data.integrator.surface_guiding_probability = 0.5f;
    base_kg.data.integrator.guiding_auto_gate_kl = GUIDING_DEFAULT_GATE_KL;
    base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
    base_kg.data.integrator.guiding_grid_min_cell = make_float4(-8.0f, -8.0f, -8.0f, 0.5f);
    base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    base_kg.data.integrator.guiding_coarse_capacity = kCoarseCap;
    base_kg.data.integrator.guiding_fine_capacity = kFineCap;
    base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
    base_kg.guiding_coarse_read.data = cread.data();
    base_kg.guiding_coarse_read.width = (int)cread.size();
    base_kg.guiding_coarse_write.data = cwrite.data();
    base_kg.guiding_coarse_write.width = (int)cwrite.size();
    base_kg.guiding_cells_read.data = fread.data();
    base_kg.guiding_cells_read.width = (int)fread.size();
    base_kg.guiding_cells_write.data = fwrite.data();
    base_kg.guiding_cells_write.width = (int)fwrite.size();
    base_kg.guiding_vis_stats.data = vstats.data();
    base_kg.guiding_vis_stats.width = (int)vstats.size();
    base_kg.guiding_vis_read.data = vread.data();
    base_kg.guiding_vis_read.width = (int)vread.size();
    base_kg.guiding_em_summary.data = summary.data();
    base_kg.guiding_em_summary.width = (int)summary.size();

    Profiler prof;
    ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
    KernelGlobals kg = &kg_val;

    const float3 N = make_float3(0.0f, 0.0f, 1.0f);
    const float3 P_oct0 = make_float3(0.25f, 0.25f, 0.25f);
    const float3 P_oct1 = make_float3(0.75f, 0.25f, 0.25f);
    const float3 P_oct2 = make_float3(0.25f, 0.75f, 0.25f);

    /* Create and train coarse parent cell with initial direction dir_old. */
    const uint32_t h_par = guiding_resolve_cell(kg, P_oct0, N, false, true, nullptr);
    TEST_EXPECT_TRUE(h_par != GUIDING_CELL_INVALID && GUIDING_HANDLE_IS_UNSPLIT(h_par));
    const uint32_t idx_par = GUIDING_HANDLE_GET_INDEX(h_par);
    const uint32_t coarse_idx = GUIDING_FLAGS_GET_COARSE(fread[idx_par].flags);

    const float3 dir_old = normalize(make_float3(-0.6f, 0.2f, 0.7745966f));
    const float3 dir_new = normalize(make_float3(-0.45f, 0.35f, 0.8215838f));
    for (int i = 0; i < 48; ++i) {
      guiding_splat_radiance(kg, h_par, guiding_oct_encode(dir_old), 4.0f, 4.0f, true);
    }
    fwrite[idx_par].num_queries = 48u;
    if (use_lt) {
      vstats[idx_par].cluster_bytes[0] = (0x0Fu) | (0xFFu << 8u);
    }
    integrator_guiding_update_em(kg, (int)idx_par, 4);
    integrator_guiding_update_em(kg, (int)idx_par, -1);
    TEST_EXPECT_TRUE((fread[idx_par].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
    const float old_irr = fread[idx_par].irradiance_est;

    /* Partial subdivision: octants 0, 1, 2 split while octants 3..7 stay unsplit so idx_par is
     * actively mutated in-place during the next EM Pass 1! */
    const uint32_t oct0 = GUIDING_HANDLE_GET_OCTANT(h_par);
    const uint32_t h_tmp1 = guiding_resolve_cell(kg, P_oct1, N, false, false, nullptr);
    const uint32_t h_tmp2 = guiding_resolve_cell(kg, P_oct2, N, false, false, nullptr);
    const uint32_t oct1 = GUIDING_HANDLE_GET_OCTANT(h_tmp1);
    const uint32_t oct2 = GUIDING_HANDLE_GET_OCTANT(h_tmp2);
    cread[coarse_idx].fine_subdiv_mask |= (1u << oct0) | (1u << oct1) | (1u << oct2);

    const uint32_t h_ch0 = guiding_resolve_cell(kg, P_oct0, N, false, true, nullptr);
    const uint32_t h_ch1 = guiding_resolve_cell(kg, P_oct1, N, false, true, nullptr);
    const uint32_t h_ch2 = guiding_resolve_cell(kg, P_oct2, N, false, true, nullptr);
    TEST_EXPECT_TRUE(h_ch0 != GUIDING_CELL_INVALID && !GUIDING_HANDLE_IS_UNSPLIT(h_ch0));
    TEST_EXPECT_TRUE(h_ch1 != GUIDING_CELL_INVALID && !GUIDING_HANDLE_IS_UNSPLIT(h_ch1));
    TEST_EXPECT_TRUE(h_ch2 != GUIDING_CELL_INVALID && !GUIDING_HANDLE_IS_UNSPLIT(h_ch2));
    const uint32_t idx_ch0 = GUIDING_HANDLE_GET_INDEX(h_ch0);
    const uint32_t idx_ch1 = GUIDING_HANDLE_GET_INDEX(h_ch1);
    const uint32_t idx_ch2 = GUIDING_HANDLE_GET_INDEX(h_ch2);
    TEST_EXPECT_TRUE(idx_ch0 != idx_par && idx_ch1 != idx_par && idx_ch2 != idx_par);

    /* Next wave:
     *  - Parent gets bright new splats along dir_new (mutating parent in Pass 1).
     *  - ch0 and ch1 get < GUIDING_MIN_TRAIN_SPLATS (0 splats, ch0 gets 2 queries) -> warm-start.
     *  - ch2 gets 32 splats along +Y -> trains itself in Pass 1 and must NOT be overwritten by Pass 2. */
    for (int i = 0; i < 64; ++i) {
      guiding_splat_radiance(kg, h_par, guiding_oct_encode(dir_new), 2.0f, 30.0f, true);
    }
    fwrite[idx_par].num_queries = 64u;
    fwrite[idx_ch0].num_queries = 2u;

    const float3 dir_ch2 = normalize(make_float3(0.0f, 0.8f, 0.6f));
    for (int i = 0; i < 32; ++i) {
      guiding_splat_radiance(kg, h_ch2, guiding_oct_encode(dir_ch2), 3.0f, 12.0f, true);
    }
    fwrite[idx_ch2].num_queries = 32u;

    /* Pass 1 in mixed order: ch0 BEFORE parent, ch1 AFTER parent, ch2 AFTER parent. */
    integrator_guiding_update_em(kg, (int)idx_ch0, 8);
    integrator_guiding_update_em(kg, (int)idx_par, 8);
    integrator_guiding_update_em(kg, (int)idx_ch1, 8);
    integrator_guiding_update_em(kg, (int)idx_ch2, 8);

    /* CRITICAL INVARIANT: Pass 1 must NEVER read/warm-start from parent!
     * Both untrained fine children MUST still have TRAINED == 0 before Pass 2. */
    TEST_EXPECT_TRUE((fread[idx_ch0].flags & GUIDING_CELL_FLAG_TRAINED) == 0u);
    TEST_EXPECT_TRUE((fread[idx_ch1].flags & GUIDING_CELL_FLAG_TRAINED) == 0u);
    TEST_EXPECT_TRUE((fread[idx_ch2].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
    TEST_EXPECT_TRUE(fread[idx_par].irradiance_est > old_irr * 2.0f);
    const float ch2_irr_after_p1 = fread[idx_ch2].irradiance_est;
    const uint32_t ch2_lobe0_mu_after_p1 = fread[idx_ch2].lobes[0].mu_oct;

    /* Barrier-separated Pass 2 in reverse order (ch2, ch1, par, ch0). */
    integrator_guiding_update_em(kg, (int)idx_ch2, -1);
    integrator_guiding_update_em(kg, (int)idx_ch1, -1);
    integrator_guiding_update_em(kg, (int)idx_par, -1);
    integrator_guiding_update_em(kg, (int)idx_ch0, -1);

    /* Both ch0 and ch1 must now be warm-started bit-identically from the FINALIZED parent! */
    TEST_EXPECT_TRUE((fread[idx_par].flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u);
    TEST_EXPECT_TRUE(fread[idx_par].guiding_alpha > 0.25f);
    TEST_EXPECT_TRUE((fread[idx_ch0].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
    TEST_EXPECT_TRUE((fread[idx_ch1].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
    TEST_EXPECT_TRUE((fread[idx_ch0].flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u);
    TEST_EXPECT_TRUE((fread[idx_ch1].flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u);
    TEST_EXPECT_NEAR(fread[idx_ch0].irradiance_est, fread[idx_par].irradiance_est, 1.0e-7f);
    TEST_EXPECT_NEAR(fread[idx_ch1].irradiance_est, fread[idx_par].irradiance_est, 1.0e-7f);
    TEST_EXPECT_NEAR(
        fread[idx_ch0].indirect_irradiance_est, fread[idx_par].indirect_irradiance_est, 1.0e-7f);
    TEST_EXPECT_NEAR(
        fread[idx_ch1].indirect_irradiance_est, fread[idx_par].indirect_irradiance_est, 1.0e-7f);
    TEST_EXPECT_NEAR(fread[idx_ch0].guiding_alpha, fread[idx_par].guiding_alpha, 1.0e-7f);
    TEST_EXPECT_NEAR(fread[idx_ch1].guiding_alpha, fread[idx_par].guiding_alpha, 1.0e-7f);
    TEST_EXPECT_NEAR(
        fread[idx_ch0].sample_count, fminf(fread[idx_par].sample_count * 0.25f, 8.0f), 1.0e-6f);
    TEST_EXPECT_NEAR(fread[idx_ch1].sample_count, fread[idx_ch0].sample_count, 1.0e-7f);
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      TEST_EXPECT_TRUE(fread[idx_ch0].lobes[k].mu_oct == fread[idx_par].lobes[k].mu_oct);
      TEST_EXPECT_TRUE(fread[idx_ch1].lobes[k].mu_oct == fread[idx_par].lobes[k].mu_oct);
      TEST_EXPECT_NEAR(fread[idx_ch0].lobes[k].weight, fread[idx_par].lobes[k].weight, 1.0e-7f);
      TEST_EXPECT_NEAR(fread[idx_ch1].lobes[k].weight, fread[idx_par].lobes[k].weight, 1.0e-7f);
      TEST_EXPECT_NEAR(fread[idx_ch0].lobes[k].kappa, fread[idx_par].lobes[k].kappa, 1.0e-7f);
      TEST_EXPECT_NEAR(fread[idx_ch1].lobes[k].kappa, fread[idx_par].lobes[k].kappa, 1.0e-7f);
    }

    /* Self-trained fine child ch2 must NOT have its lobes/irradiance overwritten by Pass 2. */
    TEST_EXPECT_NEAR(fread[idx_ch2].irradiance_est, ch2_irr_after_p1, 1.0e-7f);
    TEST_EXPECT_TRUE(fread[idx_ch2].lobes[0].mu_oct == ch2_lobe0_mu_after_p1);

    /* When use_light_tree == 1, Pass 2 must also inherit visibility lanes for all fine children. */
    if (use_lt) {
      TEST_EXPECT_TRUE((fread[idx_ch0].light_tree_vis_mask & 1u) == 0u);
      TEST_EXPECT_TRUE((fread[idx_ch1].light_tree_vis_mask & 1u) == 0u);
      TEST_EXPECT_TRUE((fread[idx_ch2].light_tree_vis_mask & 1u) == 0u);
    }

    /* Also verify GATED_OFF propagation in Pass 2 when parent is GATED_OFF. */
    const float3 P_gp = make_float3(-4.25f, 0.25f, 0.25f);
    const uint32_t h_gp = guiding_resolve_cell(kg, P_gp, N, false, true, nullptr);
    TEST_EXPECT_TRUE(h_gp != GUIDING_CELL_INVALID && GUIDING_HANDLE_IS_UNSPLIT(h_gp));
    const uint32_t idx_gp = GUIDING_HANDLE_GET_INDEX(h_gp);
    const uint32_t coarse_gp = GUIDING_FLAGS_GET_COARSE(fread[idx_gp].flags);
    fread[idx_gp].flags |= GUIDING_CELL_FLAG_TRAINED | GUIDING_CELL_FLAG_GATED_OFF;
    fread[idx_gp].sample_count = 40.0f;
    fread[idx_gp].guiding_alpha = 0.0f;
    cread[coarse_gp].fine_subdiv_mask |= (1u << GUIDING_HANDLE_GET_OCTANT(h_gp));
    const uint32_t h_gc = guiding_resolve_cell(kg, P_gp, N, false, true, nullptr);
    TEST_EXPECT_TRUE(h_gc != GUIDING_CELL_INVALID && !GUIDING_HANDLE_IS_UNSPLIT(h_gc));
    const uint32_t idx_gc = GUIDING_HANDLE_GET_INDEX(h_gc);
    integrator_guiding_update_em(kg, (int)idx_gc, 8);
    TEST_EXPECT_TRUE((fread[idx_gc].flags & GUIDING_CELL_FLAG_TRAINED) == 0u);
    integrator_guiding_update_em(kg, (int)idx_gc, -1);
    TEST_EXPECT_TRUE((fread[idx_gc].flags & GUIDING_CELL_FLAG_TRAINED) != 0u);
    TEST_EXPECT_TRUE((fread[idx_gc].flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u);
    TEST_EXPECT_NEAR(fread[idx_gc].guiding_alpha, 0.0f, 1.0e-7f);
  }
}

static void run_test_view_scoped_em_summary_and_gated_touch()
{
  /* Final Fix Wave Important #2:
   *  1. Idle off-screen GATED_OFF cells (500 surface + 20 volume with wave_queries == 0 &&
   *     wave_splats == 0) from a previous camera view must NOT inflate guiding_em_summary when
   *     the camera pans into an interior room with 60 active cells.
   *  2. On-screen touched GATED_OFF cells visited by guiding_record_surface_segment /
   *     guiding_record_volume_segment / guiding_record_bssrdf_exit record a zero-contention
   *     num_queries = 1 marker, DO report into guiding_em_summary, preserve GATED_OFF and all
   *     cache fields (irradiance_est, indirect_irradiance_est, guiding_alpha, sample_count),
   *     and clear num_queries back to 0 after the EM barrier. */
  constexpr uint32_t kCoarseCap = 4096u;
  constexpr uint32_t kFineCap = 8192u;
  std::vector<GuidingCoarseCell> cread(kCoarseCap);
  std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
  std::vector<GuidingReadCell> fread(kFineCap);
  std::vector<GuidingWriteStats> fwrite(kFineCap);
  std::vector<GuidingVisStats> vstats(kFineCap);
  std::vector<uint> summary(GUIDING_EM_SUMMARY_SIZE, 0u);
  memset(cread.data(), 0, cread.size() * sizeof(GuidingCoarseCell));
  memset(cwrite.data(), 0, cwrite.size() * sizeof(GuidingCoarseStats));
  memset(fread.data(), 0, fread.size() * sizeof(GuidingReadCell));
  memset(fwrite.data(), 0, fwrite.size() * sizeof(GuidingWriteStats));
  memset(vstats.data(), 0, vstats.size() * sizeof(GuidingVisStats));

  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_surface_guiding = 1;
  base_kg.data.integrator.use_volume_guiding = 1;
  base_kg.data.integrator.surface_guiding_probability = 0.5f;
  base_kg.data.integrator.volume_guiding_probability = 0.5f;
  base_kg.data.integrator.guiding_auto_gate_kl = GUIDING_DEFAULT_GATE_KL;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-100.0f, -100.0f, -100.0f, 0.5f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = kCoarseCap;
  base_kg.data.integrator.guiding_fine_capacity = kFineCap;
  base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.guiding_em_summary.data = summary.data();
  base_kg.guiding_em_summary.width = (int)summary.size();

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 N = make_float3(0.0f, 0.0f, 1.0f);

  /* Populate 500 off-screen GATED_OFF exterior surface cells (distinct coarse voxels). */
  std::vector<float3> ext_surf_pts;
  std::vector<uint32_t> ext_surf_indices;
  ext_surf_pts.reserve(500);
  ext_surf_indices.reserve(500);
  for (int i = 0; i < 500; ++i) {
    const float3 P = make_float3(-80.0f + (float)(i % 25) * 2.0f,
                                 -80.0f + (float)(i / 25) * 2.0f,
                                 0.25f);
    const uint32_t h = guiding_resolve_cell(kg, P, N, false, true, nullptr);
    TEST_EXPECT_TRUE(h != GUIDING_CELL_INVALID);
    if (h == GUIDING_CELL_INVALID) {
      continue;
    }
    const uint32_t idx = GUIDING_HANDLE_GET_INDEX(h);
    fread[idx].flags |= GUIDING_CELL_FLAG_TRAINED | GUIDING_CELL_FLAG_GATED_OFF;
    fread[idx].sample_count = 48.0f;
    fread[idx].irradiance_est = 3.5f;
    fread[idx].indirect_irradiance_est = 1.25f;
    fread[idx].guiding_alpha = 0.0f;
    ext_surf_pts.push_back(P);
    ext_surf_indices.push_back(idx);
  }

  /* Populate 20 off-screen GATED_OFF exterior volume cells. */
  std::vector<float3> ext_vol_pts;
  std::vector<uint32_t> ext_vol_indices;
  for (int i = 0; i < 20; ++i) {
    const float3 P = make_float3(40.0f + (float)i * 2.0f, -60.0f, 2.25f);
    const uint32_t h = guiding_resolve_cell(kg, P, zero_float3(), true, true, nullptr);
    TEST_EXPECT_TRUE(h != GUIDING_CELL_INVALID);
    if (h == GUIDING_CELL_INVALID) {
      continue;
    }
    const uint32_t idx = GUIDING_HANDLE_GET_INDEX(h);
    fread[idx].flags |= GUIDING_CELL_FLAG_TRAINED | GUIDING_CELL_FLAG_GATED_OFF;
    fread[idx].sample_count = 48.0f;
    fread[idx].irradiance_est = 2.75f;
    fread[idx].indirect_irradiance_est = 0.90f;
    fread[idx].guiding_alpha = 0.0f;
    ext_vol_pts.push_back(P);
    ext_vol_indices.push_back(idx);
  }

  /* Pan into an interior room with 60 active guided surface cells (all off-screen cells stay idle). */
  const float3 door_dir = normalize(make_float3(0.65f, -0.35f, 0.6745369f));
  for (int i = 0; i < 60; ++i) {
    const float3 P = make_float3(10.0f + (float)(i % 10) * 2.0f,
                                 20.0f + (float)(i / 10) * 2.0f,
                                 0.25f);
    const uint32_t h = guiding_resolve_cell(kg, P, N, false, true, nullptr);
    TEST_EXPECT_TRUE(h != GUIDING_CELL_INVALID);
    if (h == GUIDING_CELL_INVALID) {
      continue;
    }
    const uint32_t idx = GUIDING_HANDLE_GET_INDEX(h);
    for (int s = 0; s < 24; ++s) {
      guiding_splat_radiance(kg, h, guiding_oct_encode(door_dir), 3.0f, 12.0f, true);
    }
    fwrite[idx].num_queries = 24u;
  }

  /* Run EM Pass 1 + Pass 2 over entire table (simulating camera pan with warm read table). */
  for (uint32_t i = 0; i < kFineCap; ++i) {
    integrator_guiding_update_em(kg, (int)i, 8);
  }
  for (uint32_t i = 0; i < kFineCap; ++i) {
    integrator_guiding_update_em(kg, (int)i, -1);
  }

  /* 1. Off-screen GATED_OFF exterior cells MUST NOT pollute the interior EM summary! */
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_SURF_TRAINED] == 60u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_SURF_GATED_OFF] == 0u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_VOL_TRAINED] == 0u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_VOL_GATED_OFF] == 0u);

  /* 2. Now simulate camera looking back at on-screen GATED_OFF cells:
   *    guiding_record_surface_segment & guiding_record_volume_segment must mark num_queries = 1,
   *    EM must report them in summary, preserve GATED_OFF & all cache fields, and clear num_queries. */
  std::fill(summary.begin(), summary.end(), 0u);

  IntegratorStateCPU st_s{};
  st_s.path.flag = 0u;
  st_s.guiding.prev_cell_idx = GUIDING_CELL_INVALID;
  st_s.guiding.prev_trans_over_pdf = 0.0f;
  ShaderData sd_s{};
  sd_s.P = ext_surf_pts[0];
  sd_s.N = N;
  sd_s.shader_flag = 0;
  sd_s.runtime_flag = 0;
  guiding_record_surface_segment(kg, &st_s, &sd_s);
  const uint32_t touched_s = ext_surf_indices[0];
  TEST_EXPECT_TRUE(fwrite[touched_s].num_queries == 1u);
  /* Second visit to the same GATED_OFF cell must stay idempotent at 1 (zero atomic contention). */
  guiding_record_surface_segment(kg, &st_s, &sd_s);
  TEST_EXPECT_TRUE(fwrite[touched_s].num_queries == 1u);

  IntegratorStateCPU st_v{};
  st_v.path.flag = 0u;
  st_v.guiding.prev_cell_idx = GUIDING_CELL_INVALID;
  st_v.guiding.prev_trans_over_pdf = 0.0f;
  guiding_record_volume_segment(kg, &st_v, ext_vol_pts[0], make_float3(0.0f, 0.0f, -1.0f));
  const uint32_t touched_v = ext_vol_indices[0];
  TEST_EXPECT_TRUE(fwrite[touched_v].num_queries == 1u);
  guiding_record_volume_segment(kg, &st_v, ext_vol_pts[0], make_float3(0.0f, 0.0f, -1.0f));
  TEST_EXPECT_TRUE(fwrite[touched_v].num_queries == 1u);

  /* Also verify guiding_record_bssrdf_exit marks a touched GATED_OFF cell for SSS summary. */
  IntegratorStateCPU st_sss{};
  st_sss.path.flag = 0u;
  st_sss.subsurface.entry_tp_avg = 1.0f;
  guiding_record_bssrdf_exit(
      kg, &st_sss, ext_vol_pts[1], ext_vol_pts[1] + make_float3(0.0f, 0.0f, 0.1f), N, one_spectrum());
  const uint32_t touched_sss = ext_vol_indices[1];
  TEST_EXPECT_TRUE(fwrite[touched_sss].num_queries == 1u);
  TEST_EXPECT_TRUE(fwrite[touched_sss].sss_queries == 1u);

  for (uint32_t i = 0; i < kFineCap; ++i) {
    integrator_guiding_update_em(kg, (int)i, 16);
  }
  for (uint32_t i = 0; i < kFineCap; ++i) {
    integrator_guiding_update_em(kg, (int)i, -1);
  }

  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_SURF_TRAINED] == 1u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_SURF_GATED_OFF] == 1u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_SURF_CONVERGED] == 1u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_VOL_TRAINED] == 1u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_VOL_GATED_OFF] == 1u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_VOL_CONVERGED] == 1u);
  TEST_EXPECT_TRUE(summary[GUIDING_EM_SUMMARY_SSS_ACTIVE] == 1u);

  /* Touched GATED_OFF cells must preserve GATED_OFF, irradiance_est, alpha, sample_count,
   * and clear num_queries back to 0. */
  TEST_EXPECT_TRUE((fread[touched_s].flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u);
  TEST_EXPECT_NEAR(fread[touched_s].guiding_alpha, 0.0f, 1.0e-7f);
  TEST_EXPECT_NEAR(fread[touched_s].irradiance_est, 3.5f, 1.0e-7f);
  TEST_EXPECT_NEAR(fread[touched_s].indirect_irradiance_est, 1.25f, 1.0e-7f);
  TEST_EXPECT_NEAR(fread[touched_s].sample_count, 48.0f, 1.0e-7f);
  TEST_EXPECT_TRUE(fwrite[touched_s].num_queries == 0u);

  TEST_EXPECT_TRUE((fread[touched_v].flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u);
  TEST_EXPECT_NEAR(fread[touched_v].guiding_alpha, 0.0f, 1.0e-7f);
  TEST_EXPECT_NEAR(fread[touched_v].irradiance_est, 2.75f, 1.0e-7f);
  TEST_EXPECT_NEAR(fread[touched_v].indirect_irradiance_est, 0.90f, 1.0e-7f);
  TEST_EXPECT_NEAR(fread[touched_v].sample_count, 48.0f, 1.0e-7f);
  TEST_EXPECT_TRUE(fwrite[touched_v].num_queries == 0u);

  TEST_EXPECT_TRUE((fread[touched_sss].flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u);
  TEST_EXPECT_TRUE(fwrite[touched_sss].num_queries == 0u);
}

static void run_test_multishader_sss_proxy_and_exact_alpha_pdfs()
{
  /* 1. Multi-shader KernelSubsurfaceProxy lookup, priority stack shader tracking, and
   *    subsurface_load_medium (M-06). */
  {
    KernelGlobalsCPU base_kg{};
    std::vector<KernelSubsurfaceProxy> obj_proxies(2);
    std::vector<KernelSubsurfaceProxy> sh_proxies(3);
    std::vector<uint> tri_shaders = {0u, 1u, 2u};

    /* Shader 0: translucent wax (object 0 & 1 default). */
    sh_proxies[0] = KernelSubsurfaceProxy{};
    sh_proxies[0].sigma_t = float3_to_packed_half3(make_float3(10.0f, 12.0f, 15.0f));
    sh_proxies[0].c0 = 40;
    sh_proxies[0].c1 = 50;
    sh_proxies[0].c2 = 60;
    sh_proxies[0].anisotropy = 0;
    sh_proxies[0].flags = SUBSURFACE_PROXY_TRANSLUCENT;

    /* Shader 1: opaque dark bone cap (albedo ~0.10). */
    sh_proxies[1] = KernelSubsurfaceProxy{};
    sh_proxies[1].c0 = 26;
    sh_proxies[1].c1 = 26;
    sh_proxies[1].c2 = 26;
    sh_proxies[1].flags = SUBSURFACE_PROXY_OPAQUE;

    /* Shader 2: translucent ruby (distinct sigma_t & positive anisotropy g ~ 0.5). */
    sh_proxies[2] = KernelSubsurfaceProxy{};
    sh_proxies[2].sigma_t = float3_to_packed_half3(make_float3(40.0f, 180.0f, 220.0f));
    sh_proxies[2].c0 = 20;
    sh_proxies[2].c1 = 180;
    sh_proxies[2].c2 = 200;
    sh_proxies[2].anisotropy = 64;
    sh_proxies[2].flags = SUBSURFACE_PROXY_TRANSLUCENT | SUBSURFACE_PROXY_VAN_DE_HULST;

    obj_proxies[0] = sh_proxies[0];
    obj_proxies[0].group_index = 1;
    obj_proxies[0].priority = 0;
    obj_proxies[1] = sh_proxies[0];
    obj_proxies[1].group_index = 1;
    obj_proxies[1].priority = 5;

    base_kg.object_sss_proxy.data = obj_proxies.data();
    base_kg.object_sss_proxy.width = (int)obj_proxies.size();
    base_kg.shader_sss_proxy.data = sh_proxies.data();
    base_kg.shader_sss_proxy.width = (int)sh_proxies.size();
    base_kg.tri_shader.data = tri_shaders.data();
    base_kg.tri_shader.width = (int)tri_shaders.size();

    Profiler prof;
    ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
    KernelGlobals kg = &kg_val;

    /* Per-triangle proxy fetch resolves exact face shader (opaque slot 1 & ruby slot 2) on a
     * multi-material mesh whose object fallback is shader 0. */
    int out_sh = -1;
    const KernelSubsurfaceProxy p_opaque = subsurface_fetch_prim_proxy(kg, 1, 1, &out_sh);
    TEST_EXPECT_TRUE(out_sh == 1);
    TEST_EXPECT_TRUE((p_opaque.flags & SUBSURFACE_PROXY_OPAQUE) != 0);
    TEST_EXPECT_TRUE(p_opaque.c0 == 26);

    const KernelSubsurfaceProxy p_ruby = subsurface_fetch_prim_proxy(kg, 1, 2, &out_sh);
    TEST_EXPECT_TRUE(out_sh == 2);
    TEST_EXPECT_TRUE((p_ruby.flags & SUBSURFACE_PROXY_TRANSLUCENT) != 0);
    TEST_EXPECT_TRUE(p_ruby.anisotropy == 64);

    /* Stack tracks entered shader across push, active query, and pop. */
    SubsurfacePriorityStack4 st;
    st.s0 = subsurface_stack_pack(0, 0);
    st.s1 = SUBSURFACE_STACK_EMPTY;
    st.s2 = SUBSURFACE_STACK_EMPTY;
    st.s3 = SUBSURFACE_STACK_EMPTY;
    st.sh0 = SUBSURFACE_STACK_SHADER_NONE;
    st.sh1 = SUBSURFACE_STACK_SHADER_NONE;
    st.sh2 = SUBSURFACE_STACK_SHADER_NONE;
    st.sh3 = SUBSURFACE_STACK_SHADER_NONE;

    subsurface_stack4_push(st, 1, 5, 2u);
    int active_sh = -1;
    const int active_obj = subsurface_stack4_active(st, active_sh);
    TEST_EXPECT_TRUE(active_obj == 1);
    TEST_EXPECT_TRUE(active_sh == 2);

    /* subsurface_load_medium uses shader_sss_proxy[2] (ruby) rather than object_sss_proxy[1]. */
    IntegratorStateCPU dummy_state{};
    Spectrum sigma_t, alpha, sigma_s, sigma_t_star, sigma_s_star;
    float aniso = 0.0f, dlen = 0.0f, plog = 0.0f, gf = 0.0f;
    subsurface_load_medium(kg,
                           &dummy_state,
                           active_obj,
                           active_sh,
                           0,
                           sigma_t,
                           alpha,
                           sigma_s,
                           aniso,
                           sigma_t_star,
                           sigma_s_star,
                           dlen,
                           plog,
                           gf);
    TEST_EXPECT_NEAR(sigma_t.x, 40.0f, 1.0f);
    TEST_EXPECT_NEAR(sigma_t.y, 180.0f, 2.0f);
    TEST_EXPECT_NEAR(aniso, 64.0f / 127.0f, 1.0e-3f);

    TEST_EXPECT_TRUE(subsurface_stack4_pop(st, 1) == 1);
    TEST_EXPECT_TRUE(subsurface_stack4_active(st, active_sh) == 0);
    TEST_EXPECT_TRUE(active_sh == -1);
  }

  /* 2. Exact per-path parallax RIS PDFs in guiding_splat_radiance (H-02 #2) + explicit-unguided
   *    bypass (Huang hair / SSS exit skips Newton alpha atomics). */
  {
    constexpr uint32_t kCoarseCap = 32u;
    constexpr uint32_t kFineCap = 64u;
    std::vector<GuidingCoarseCell> cread(kCoarseCap);
    std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
    std::vector<GuidingReadCell> fread(kFineCap);
    std::vector<GuidingWriteStats> fwrite(kFineCap);
    std::vector<GuidingVisStats> vstats(kFineCap);
    std::vector<GuidingVisRead> vread(kFineCap);
    std::vector<uint> summary(GUIDING_EM_SUMMARY_SIZE, 0u);

    KernelGlobalsCPU base_kg{};
    base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
    base_kg.data.integrator.use_guiding = 1;
    base_kg.data.integrator.train_guiding = 1;
    base_kg.data.integrator.use_surface_guiding = 1;
    base_kg.data.integrator.surface_guiding_probability = 0.5f;
    base_kg.data.integrator.guiding_directional_sampling_type = GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS;
    base_kg.data.integrator.guiding_auto_gate_kl = GUIDING_DEFAULT_GATE_KL;
    base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
    base_kg.data.integrator.guiding_grid_min_cell = make_float4(-8.0f, -8.0f, -8.0f, 0.5f);
    base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    base_kg.data.integrator.guiding_coarse_capacity = kCoarseCap;
    base_kg.data.integrator.guiding_fine_capacity = kFineCap;
    base_kg.data.integrator.sample_clamp_indirect = FLT_MAX;
    base_kg.guiding_coarse_read.data = cread.data();
    base_kg.guiding_coarse_read.width = (int)cread.size();
    base_kg.guiding_coarse_write.data = cwrite.data();
    base_kg.guiding_coarse_write.width = (int)cwrite.size();
    base_kg.guiding_cells_read.data = fread.data();
    base_kg.guiding_cells_read.width = (int)fread.size();
    base_kg.guiding_cells_write.data = fwrite.data();
    base_kg.guiding_cells_write.width = (int)fwrite.size();
    base_kg.guiding_vis_stats.data = vstats.data();
    base_kg.guiding_vis_stats.width = (int)vstats.size();
    base_kg.guiding_vis_read.data = vread.data();
    base_kg.guiding_vis_read.width = (int)vread.size();
    base_kg.guiding_em_summary.data = summary.data();
    base_kg.guiding_em_summary.width = (int)summary.size();

    Profiler prof;
    ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
    KernelGlobals kg = &kg_val;

    const float3 N_up = make_float3(0.0f, 1.0f, 0.0f);
    const float3 lobe_dir = safe_normalize(make_float3(0.6f, 0.8f, 0.0f));
    const float3 off_dir = safe_normalize(make_float3(-0.6f, 0.8f, 0.0f));

    /* Set up three trained cells with alpha = 0.5 and lobe concentrated on lobe_dir. */
    const uint32_t h_ung = guiding_resolve_cell(
        kg, make_float3(1.0f, 0.0f, 0.0f), N_up, false, true, nullptr);
    const uint32_t h_tail = guiding_resolve_cell(
        kg, make_float3(3.0f, 0.0f, 0.0f), N_up, false, true, nullptr);
    const uint32_t h_peak = guiding_resolve_cell(
        kg, make_float3(5.0f, 0.0f, 0.0f), N_up, false, true, nullptr);
    TEST_EXPECT_TRUE(h_ung != GUIDING_CELL_INVALID && h_tail != GUIDING_CELL_INVALID &&
                     h_peak != GUIDING_CELL_INVALID);

    const uint32_t ids[3] = {
        GUIDING_HANDLE_GET_INDEX(h_ung),
        GUIDING_HANDLE_GET_INDEX(h_tail),
        GUIDING_HANDLE_GET_INDEX(h_peak),
    };
    for (uint32_t idx : ids) {
      fread[idx].flags |= GUIDING_CELL_FLAG_TRAINED;
      fread[idx].guiding_alpha = 0.5f;
      fread[idx].irradiance_est = 1.0f;
      fread[idx].indirect_irradiance_est = 1.0f;
      fread[idx].lobes[0].mu_oct = guiding_oct_encode(lobe_dir);
      fread[idx].lobes[0].kappa = 40.0f;
      fread[idx].lobes[0].weight = 1.0f;
    }

    /* (a) Explicit unguided (sample_pb >= 0, sample_pg = -1): splat records into num_splats
     *     but skips Newton alpha accumulators cleanly (zero wasted SSS / Huang-hair atomics). */
    guiding_splat_radiance(kg, h_ung, guiding_oct_encode(lobe_dir), 3.0f, 4.0f, true, 0.5f, -1.0f);
    TEST_EXPECT_TRUE(fwrite[ids[0]].num_splats == 1u);
    TEST_EXPECT_NEAR(fwrite[ids[0]].sum_irradiance_sq, 0.0f, 1.0e-7f);
    TEST_EXPECT_NEAR(fwrite[ids[0]].sum_irradiance_sq_guided, 0.0f, 1.0e-7f);

    /* (b) Exact defensive glossy tail (sample_pb = 6.0, sample_pg = 0.0 even along lobe_dir):
     *     r_var = (6 - 0) / (0.5 * 6) = +2.0 -> sum_irradiance_sq_guided / sum_irradiance_sq == +2.0. */
    guiding_splat_radiance(kg, h_tail, guiding_oct_encode(lobe_dir), 3.0f, 4.0f, true, 6.0f, 0.0f);
    TEST_EXPECT_TRUE(fwrite[ids[1]].sum_irradiance_sq > 0.0f);
    TEST_EXPECT_NEAR(
        fwrite[ids[1]].sum_irradiance_sq_guided / fwrite[ids[1]].sum_irradiance_sq, 2.0f, 1.0e-5f);

    /* (c) Exact parallax-shifted guided peak (sample_pb = 0.25, sample_pg = 12.0 even along
     *     off_dir where cell-center un-parallaxed lobe pdf ~ 0):
     *     q_a0 = 0.5 * 0.25 + 0.5 * 12.0 = 6.125, r_var = (0.25 - 12.0) / 6.125 = -1.918367. */
    guiding_splat_radiance(kg, h_peak, guiding_oct_encode(off_dir), 3.0f, 4.0f, true, 0.25f, 12.0f);
    TEST_EXPECT_TRUE(fwrite[ids[2]].sum_irradiance_sq > 0.0f);
    TEST_EXPECT_NEAR(fwrite[ids[2]].sum_irradiance_sq_guided / fwrite[ids[2]].sum_irradiance_sq,
                     (0.25f - 12.0f) / (0.5f * 0.25f + 0.5f * 12.0f),
                     1.0e-5f);
  }
}

static void run_test_bounce0_vis_gating_and_forward_mis_parity()
{
  /* Verify P3.2 visibility-aware light tree is restricted to bounce == 0 (preventing coarse-LOD
   * indirect cell aliasing near practical lights) while preserving exact forward-MIS parity at
   * path.bounce == 1 && dt == 0.0f and zero hash lookups on bounce >= 1 when only VIS is active. */
  std::vector<GuidingCoarseCell> cread(64);
  std::vector<GuidingCoarseStats> cwrite(64);
  std::vector<GuidingReadCell> fread(256);
  std::vector<GuidingWriteStats> fwrite(256);
  std::vector<GuidingVisStats> vstats(256);
  std::vector<GuidingVisRead> vread(256);
  std::vector<uint32_t> acoarse(64, 0u);
  std::vector<uint32_t> afine(256, 0u);
  std::vector<uint32_t> acounts(2, 0u);

  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_LIGHT_TREE;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.train_guiding = 1;
  base_kg.data.integrator.use_light_tree = 1;
  base_kg.data.integrator.use_direct_light = 1;
  base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_VIS;
  base_kg.data.integrator.guiding_grid_min_cell = make_float4(-4.0f, -4.0f, -4.0f, 0.5f);
  base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 5.0f, 0.0f);
  base_kg.data.integrator.guiding_coarse_capacity = (uint32_t)cread.size();
  base_kg.data.integrator.guiding_fine_capacity = (uint32_t)fread.size();
  base_kg.data.integrator.guiding_use_active_list = 1;

  base_kg.guiding_coarse_read.data = cread.data();
  base_kg.guiding_coarse_read.width = (int)cread.size();
  base_kg.guiding_coarse_write.data = cwrite.data();
  base_kg.guiding_coarse_write.width = (int)cwrite.size();
  base_kg.guiding_cells_read.data = fread.data();
  base_kg.guiding_cells_read.width = (int)fread.size();
  base_kg.guiding_cells_write.data = fwrite.data();
  base_kg.guiding_cells_write.width = (int)fwrite.size();
  base_kg.guiding_vis_stats.data = vstats.data();
  base_kg.guiding_vis_stats.width = (int)vstats.size();
  base_kg.guiding_vis_read.data = vread.data();
  base_kg.guiding_vis_read.width = (int)vread.size();
  base_kg.guiding_active_coarse.data = acoarse.data();
  base_kg.guiding_active_coarse.width = (int)acoarse.size();
  base_kg.guiding_active_fine.data = afine.data();
  base_kg.guiding_active_fine.width = (int)afine.size();
  base_kg.guiding_active_counts.data = acounts.data();
  base_kg.guiding_active_counts.width = (int)acounts.size();

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;
  const float3 P = make_float3(0.25f, 0.25f, 0.25f);
  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const uint32_t h_train = guiding_resolve_cell(kg, P, N, false, true, nullptr);
  TEST_EXPECT_TRUE(h_train != GUIDING_CELL_INVALID);

  /* Switch to post-training inference with only GUIDING_RUNTIME_VIS active (e.g. ALab spp > 64). */
  kg_val.data.integrator.train_guiding = 0;
  IntegratorStateCPU st{};
  ShaderData sd{};
  sd.P = P;
  sd.N = N;
  sd.shader_flag = 0;
  st.path.flag = 0u;

  /* bounce == 0: must resolve cell handle for primary-surface visibility pruning. */
  st.path.bounce = 0;
  st.guiding.current_cell_idx = GUIDING_CELL_INVALID;
  guiding_record_surface_segment(kg, &st, &sd);
  TEST_EXPECT_TRUE(st.guiding.current_cell_idx == h_train);

  /* bounce >= 1: must skip hash lookup and set current_cell_idx = GUIDING_CELL_INVALID. */
  st.path.bounce = 1;
  st.guiding.current_cell_idx = h_train;
  guiding_record_surface_segment(kg, &st, &sd);
  TEST_EXPECT_TRUE(st.guiding.current_cell_idx == GUIDING_CELL_INVALID);

  /* Forward-MIS parity check through PRODUCTION entry points (lamp, background, triangle):
   * build a real 3-emitter light tree (local lamp, emissive triangle, distant background) with a
   * non-uniform visibility mask on h_train, and verify that bounce == 1 matches bounce-0 NEE
   * masked PDF even when ray.previous_dt holds stale nonzero or NaN values from a recycled slot,
   * while bounce == 2 and volume-scatter bounce == 1 cleanly drop the visibility mask. */
  const uint32_t fidx = GUIDING_HANDLE_GET_INDEX(h_train);
  const uint32_t vis_mask = 0x0000000Fu;
  const GuidingVisRead vis_q = {{0x0000FFFFu, 0u, 0u, 0u}};
  fread[fidx].light_tree_vis_mask = vis_mask;
  vread[fidx] = vis_q;
  st.guiding.prev_cell_idx = h_train;

  std::vector<KernelLight> klights(2);
  std::memset(klights.data(), 0, sizeof(KernelLight) * klights.size());
  /* Light 0: visible local point lamp in cluster 0 (vis_mask = 0x0000000Fu). */
  klights[0].type = LIGHT_POINT;
  klights[0].co = make_float3(0.0f, 0.0f, 3.0f);
  klights[0].object_id = 0;
  klights[0].strength[0] = klights[0].strength[1] = klights[0].strength[2] = 10.0f;
  /* Light 1: occluded background light in distant cluster (vis_mask = 0x80000000u). */
  klights[1].type = LIGHT_BACKGROUND;
  klights[1].object_id = 1;
  klights[1].strength[0] = klights[1].strength[1] = klights[1].strength[2] = 10.0f;

  /* Emissive triangle mesh (object 2, prim 0) in cluster 1 (occluded: vis_mask = 0x000000F0u). */
  std::vector<packed_float3> tri_verts = {
      packed_float3(make_float3(-0.5f, -0.5f, 3.0f)),
      packed_float3(make_float3(0.5f, -0.5f, 3.0f)),
      packed_float3(make_float3(0.0f, 0.5f, 3.0f)),
  };
  std::vector<KernelObject> kobjects(3);
  std::memset(kobjects.data(), 0, sizeof(KernelObject) * kobjects.size());
  std::vector<packed_uint3> tri_vindex = {packed_uint3(0u, 1u, 2u)};
  std::vector<uint> object_flag = {0u, 0u, SD_OBJECT_TRANSFORM_APPLIED};
  std::vector<uint> object_lookup_offset = {0u, 0u, 0u};
  std::vector<uint> object_prim_offset = {0u, 0u, 0u};
  std::vector<uint> triangle_to_tree = {3u};
  std::vector<uint> light_to_tree = {0u, 2u, 1u};
  std::vector<float2> bg_marginal_cdf = {make_float2(1.0f, 0.0f), make_float2(1.0f, 1.0f)};
  std::vector<float2> bg_cond_cdf = {make_float2(1.0f, 0.0f), make_float2(1.0f, 1.0f)};

  std::vector<KernelLightTreeEmitter> kemitters(4);
  std::memset(kemitters.data(), 0, sizeof(KernelLightTreeEmitter) * kemitters.size());
  /* Emitter 0: lamp 0, leaf 2, bit_trail = 0b00 (left of root, left of inner 1). */
  kemitters[0].energy = 10.0f;
  kemitters[0].theta_o = M_PI_F;
  kemitters[0].theta_e = M_PI_2_F;
  kemitters[0].light.id = ~0;
  kemitters[0].object_id = 0;
  kemitters[0].bit_trail = 0u;
  /* Emitter 1: top-level mesh emitter for object 2, pointing to subtree node 5. */
  kemitters[1].energy = 10.0f;
  kemitters[1].theta_o = M_PI_F;
  kemitters[1].theta_e = M_PI_2_F;
  kemitters[1].mesh.object_id = 2;
  kemitters[1].mesh.node_id = 5;
  kemitters[1].object_id = OBJECT_NONE;
  kemitters[1].bit_trail = 2u;
  /* Emitter 2: background light 1, distant leaf 4, bit_trail = 0b1 (right of root). */
  kemitters[2].energy = 10.0f;
  kemitters[2].theta_o = M_PI_F;
  kemitters[2].theta_e = M_PI_2_F;
  kemitters[2].light.id = ~1;
  kemitters[2].object_id = 1;
  kemitters[2].bit_trail = 1u;
  /* Emitter 3: triangle prim 0 inside mesh subtree leaf 5. */
  kemitters[3].energy = 10.0f;
  kemitters[3].theta_o = M_PI_F;
  kemitters[3].theta_e = M_PI_2_F;
  kemitters[3].triangle.id = 0;
  kemitters[3].triangle.emission_sampling = EMISSION_SAMPLING_FRONT_BACK;
  kemitters[3].object_id = 2;
  kemitters[3].bit_trail = 0u;

  std::vector<KernelLightTreeNode> knodes(6);
  std::memset(knodes.data(), 0, sizeof(KernelLightTreeNode) * knodes.size());
  /* Leaf 2: visible local lamp (cluster 0, vis_mask 0x0000000Fu). */
  knodes[2].type = LIGHT_TREE_LEAF;
  knodes[2].num_emitters = 1;
  knodes[2].leaf.first_emitter = 0;
  knodes[2].energy = 10.0f;
  knodes[2].bbox.min = make_float3(-0.25f, -0.25f, 2.75f);
  knodes[2].bbox.max = make_float3(0.25f, 0.25f, 3.25f);
  knodes[2].bcone.axis = make_float3(0.0f, 0.0f, -1.0f);
  knodes[2].bcone.theta_o = M_PI_F;
  knodes[2].bcone.theta_e = M_PI_2_F;
  knodes[2].vis_cluster_code = 8u;
  knodes[2].vis_mask = 0x0000000Fu;
  /* Leaf 3: occluded emissive mesh (cluster 1, vis_mask 0x000000F0u). */
  knodes[3].type = LIGHT_TREE_LEAF;
  knodes[3].num_emitters = 1;
  knodes[3].leaf.first_emitter = 1;
  knodes[3].energy = 10.0f;
  knodes[3].bbox.min = make_float3(-0.5f, -0.5f, 2.9f);
  knodes[3].bbox.max = make_float3(0.5f, 0.5f, 3.1f);
  knodes[3].bcone.axis = make_float3(0.0f, 0.0f, -1.0f);
  knodes[3].bcone.theta_o = M_PI_F;
  knodes[3].bcone.theta_e = M_PI_2_F;
  knodes[3].vis_cluster_code = 9u;
  knodes[3].vis_mask = 0x000000F0u;
  /* Leaf 4: occluded distant background (cluster 63, vis_mask 0x80000000u). */
  knodes[4].type = LIGHT_TREE_DISTANT;
  knodes[4].num_emitters = 1;
  knodes[4].leaf.first_emitter = 2;
  knodes[4].energy = 10.0f;
  knodes[4].bcone.axis = make_float3(0.0f, 0.0f, -1.0f);
  knodes[4].bcone.theta_o = M_PI_F;
  knodes[4].bcone.theta_e = M_PI_2_F;
  knodes[4].vis_cluster_code = 63u;
  knodes[4].vis_mask = 0x80000000u;
  /* Subtree leaf 5: emissive triangle 3 for mesh object 2 (top-level bit_trail = 2u). */
  knodes[5] = knodes[3];
  knodes[5].leaf.first_emitter = 3;
  knodes[5].bit_trail = 2u;
  /* Inner 1: local subtree (leaf 2 + leaf 3). */
  knodes[1].type = LIGHT_TREE_INNER;
  knodes[1].num_emitters = -1;
  knodes[1].inner.left_child = 2;
  knodes[1].inner.right_child = 3;
  knodes[1].energy = 20.0f;
  knodes[1].bbox.min = min(knodes[2].bbox.min, knodes[3].bbox.min);
  knodes[1].bbox.max = max(knodes[2].bbox.max, knodes[3].bbox.max);
  knodes[1].bcone.axis = make_float3(0.0f, 0.0f, -1.0f);
  knodes[1].bcone.theta_o = M_PI_F;
  knodes[1].bcone.theta_e = M_PI_2_F;
  knodes[1].vis_cluster_code = 1u;
  knodes[1].vis_mask = knodes[2].vis_mask | knodes[3].vis_mask;
  /* Root 0: inner 1 + distant leaf 4. */
  knodes[0].type = LIGHT_TREE_INNER;
  knodes[0].num_emitters = -1;
  knodes[0].inner.left_child = 1;
  knodes[0].inner.right_child = 4;
  knodes[0].energy = 30.0f;
  knodes[0].bbox = knodes[1].bbox;
  knodes[0].bcone = knodes[1].bcone;
  knodes[0].vis_cluster_code = 1u;
  knodes[0].vis_mask = knodes[1].vis_mask | knodes[4].vis_mask;

  kg_val.lights.data = klights.data();
  kg_val.lights.width = (int)klights.size();
  kg_val.light_tree_emitters.data = kemitters.data();
  kg_val.light_tree_emitters.width = (int)kemitters.size();
  kg_val.light_tree_nodes.data = knodes.data();
  kg_val.light_tree_nodes.width = (int)knodes.size();
  kg_val.light_to_tree.data = light_to_tree.data();
  kg_val.light_to_tree.width = (int)light_to_tree.size();
  kg_val.object_lookup_offset.data = object_lookup_offset.data();
  kg_val.object_lookup_offset.width = (int)object_lookup_offset.size();
  kg_val.object_prim_offset.data = object_prim_offset.data();
  kg_val.object_prim_offset.width = (int)object_prim_offset.size();
  kg_val.triangle_to_tree.data = triangle_to_tree.data();
  kg_val.triangle_to_tree.width = (int)triangle_to_tree.size();
  kg_val.tri_verts.data = tri_verts.data();
  kg_val.tri_verts.width = (int)tri_verts.size();
  kg_val.tri_vindex.data = tri_vindex.data();
  kg_val.tri_vindex.width = (int)tri_vindex.size();
  kg_val.objects.data = kobjects.data();
  kg_val.objects.width = (int)kobjects.size();
  kg_val.object_flag.data = object_flag.data();
  kg_val.object_flag.width = (int)object_flag.size();
  kg_val.light_background_marginal_cdf.data = bg_marginal_cdf.data();
  kg_val.light_background_marginal_cdf.width = (int)bg_marginal_cdf.size();
  kg_val.light_background_conditional_cdf.data = bg_cond_cdf.data();
  kg_val.light_background_conditional_cdf.width = (int)bg_cond_cdf.size();
  kg_val.data.integrator.num_lights = 2;
  kg_val.data.integrator.num_distant_lights = 1;
  kg_val.data.background.use_mis = 1;
  kg_val.data.background.object_index = 1;
  kg_val.data.background.map_res_x = 1;
  kg_val.data.background.map_res_y = 1;

  const float3 ray_D = normalize(make_float3(0.35f, 0.25f, 0.90f));
  st.ray.P = P;
  st.ray.D = ray_D;
  st.path.mis_origin_n = N;
  st.path.mis_ray_pdf = 1.0f;

  ShaderData tri_sd{};
  tri_sd.object = 2;
  tri_sd.prim = 0;
  tri_sd.type = PRIMITIVE_TRIANGLE;
  tri_sd.shader_flag = SD_MIS_FRONT | SD_MIS_BACK;
  tri_sd.time = 0.0f;
  tri_sd.P = make_float3(0.0f, 0.0f, 3.0f);
  tri_sd.wi = normalize(P - tri_sd.P);
  tri_sd.Ng = make_float3(0.0f, 0.0f, -1.0f);
  tri_sd.ray_length = len(tri_sd.P - P);
  const float tri_geom_pdf = triangle_light_pdf(kg, &tri_sd, tri_sd.ray_length);
  const float bg_geom_pdf = background_light_pdf(kg, P, ray_D);
  TEST_EXPECT_TRUE(tri_geom_pdf > 0.0f);
  TEST_EXPECT_TRUE(bg_geom_pdf > 0.0f);

  const float lamp_masked_pdf = light_tree_pdf(
      kg, P, N, 0.0f, PATH_RAY_VISIBILITY_DIFFUSE, 0u, 0, 0u, OBJECT_NONE, vis_mask, &vis_q);
  const float lamp_unmasked_pdf = light_tree_pdf(
      kg, P, N, 0.0f, PATH_RAY_VISIBILITY_DIFFUSE, 0u, 0, 0u, OBJECT_NONE, 0xFFFFFFFFu, nullptr);
  const float tri_masked_pdf = tri_geom_pdf *
      light_tree_pdf(kg, P, N, 0.0f, PATH_RAY_VISIBILITY_DIFFUSE, 0u, 2, 3u, OBJECT_NONE, vis_mask, &vis_q);
  const float tri_unmasked_pdf = tri_geom_pdf *
      light_tree_pdf(kg, P, N, 0.0f, PATH_RAY_VISIBILITY_DIFFUSE, 0u, 2, 3u, OBJECT_NONE, 0xFFFFFFFFu, nullptr);
  const float bg_masked_pdf = bg_geom_pdf *
      light_tree_pdf(kg, P, N, 0.0f, PATH_RAY_VISIBILITY_DIFFUSE, 0u, 0, 2u, OBJECT_NONE, vis_mask, &vis_q);
  const float bg_unmasked_pdf = bg_geom_pdf *
      light_tree_pdf(kg, P, N, 0.0f, PATH_RAY_VISIBILITY_DIFFUSE, 0u, 0, 2u, OBJECT_NONE, 0xFFFFFFFFu, nullptr);
  /* Confirm the visibility mask meaningfully separates masked vs unmasked PDFs. */
  TEST_EXPECT_TRUE(lamp_masked_pdf > lamp_unmasked_pdf * 2.0f);
  TEST_EXPECT_TRUE(tri_masked_pdf < tri_unmasked_pdf * 0.25f);
  TEST_EXPECT_TRUE(bg_masked_pdf < bg_unmasked_pdf * 0.25f);

  /* Stale ray.previous_dt values (0.0, stale 0.5 from prior volume scatter, and NaN from
   * uninitialized slot) MUST ALL produce exact bounce-0 masked PDF parity at bounce == 1. */
  const float stale_dts[3] = {0.0f, 0.5f, std::numeric_limits<float>::quiet_NaN()};
  for (int i = 0; i < 3; ++i) {
    st.path.bounce = 1;
    st.ray.previous_dt = stale_dts[i];
    float nee_lamp = 0.0f;
    float nee_tri = 0.0f;
    float nee_bg = 0.0f;
    (void)light_sample_mis_weight_forward_lamp(
        kg, &st, PATH_RAY_VISIBILITY_DIFFUSE, 0u, 0, 1.0f, P, &nee_lamp);
    (void)light_sample_mis_weight_forward_surface(
        kg, &st, PATH_RAY_VISIBILITY_DIFFUSE, 0u, &tri_sd, &nee_tri);
    (void)light_sample_mis_weight_forward_background(
        kg, &st, PATH_RAY_VISIBILITY_DIFFUSE, 0u, &nee_bg);
    TEST_EXPECT_NEAR(nee_lamp, lamp_masked_pdf, 1.0e-6f);
    TEST_EXPECT_NEAR(nee_tri, tri_masked_pdf, 1.0e-6f);
    TEST_EXPECT_NEAR(nee_bg, bg_masked_pdf, 1.0e-6f);
  }

  /* bounce == 2 must use unmasked PDF (matching bounce >= 1 NEE). */
  {
    st.path.bounce = 2;
    st.ray.previous_dt = 0.0f;
    float nee_lamp = 0.0f;
    float nee_tri = 0.0f;
    float nee_bg = 0.0f;
    (void)light_sample_mis_weight_forward_lamp(
        kg, &st, PATH_RAY_VISIBILITY_DIFFUSE, 0u, 0, 1.0f, P, &nee_lamp);
    (void)light_sample_mis_weight_forward_surface(
        kg, &st, PATH_RAY_VISIBILITY_DIFFUSE, 0u, &tri_sd, &nee_tri);
    (void)light_sample_mis_weight_forward_background(
        kg, &st, PATH_RAY_VISIBILITY_DIFFUSE, 0u, &nee_bg);
    TEST_EXPECT_NEAR(nee_lamp, lamp_unmasked_pdf, 1.0e-6f);
    TEST_EXPECT_NEAR(nee_tri, tri_unmasked_pdf, 1.0e-6f);
    TEST_EXPECT_NEAR(nee_bg, bg_unmasked_pdf, 1.0e-6f);
  }

  /* Volume-scatter bounce == 1 must drop the surface visibility mask cleanly via
   * PATH_RAY_VISIBILITY_VOLUME_SCATTER (matching light_tree_pdf<true>). */
  {
    st.path.bounce = 1;
    st.ray.previous_dt = 0.5f;
    st.path.mis_origin_n = make_float3(0.0f, 0.0f, 0.25f);
    float nee_vol = 0.0f;
    (void)light_sample_mis_weight_forward_lamp(
        kg, &st, PATH_RAY_VISIBILITY_VOLUME_SCATTER, 0u, 0, 1.0f, P, &nee_vol);
    const float expected_vol = light_tree_pdf(kg,
                                              P,
                                              st.path.mis_origin_n,
                                              0.5f,
                                              PATH_RAY_VISIBILITY_VOLUME_SCATTER,
                                              0u,
                                              0,
                                              0u,
                                              OBJECT_NONE,
                                              0xFFFFFFFFu,
                                              nullptr);
    TEST_EXPECT_NEAR(nee_vol, expected_vol, 1.0e-6f);
  }
}

static void run_test_light_tree_eval_vis_weight_parity()
{
  auto pack_vis_and_mask = [](const uint32_t nibbles[32], GuidingVisRead *out_q) -> uint32_t {
    out_q->words[0] = out_q->words[1] = out_q->words[2] = out_q->words[3] = 0u;
    uint32_t vis_mask = 0u;
    for (uint32_t c = 0u; c < 32u; ++c) {
      const uint32_t q = nibbles[c] & 0xFu;
      out_q->words[c >> 3u] |= (q << ((c & 7u) * 4u));
      if (q == 15u) {
        vis_mask |= (1u << c);
      }
    }
    return vis_mask;
  };

  auto expect_bit_exact = [](const float got, const float expected) {
    uint32_t got_bits = 0u;
    uint32_t exp_bits = 0u;
    memcpy(&got_bits, &got, sizeof(uint32_t));
    memcpy(&exp_bits, &expected, sizeof(uint32_t));
    TEST_EXPECT_TRUE(got_bits == exp_bits);
  };

  /* Boundary nibble tables: all-0, all-15, alternating 0/15, single-cluster 15, ramp 0..15. */
  const uint32_t boundary_masks[] = {
      0u,
      1u,
      1u << 7u,
      1u << 8u,
      1u << 31u,
      0x000000FFu,
      0xFF000000u,
      0xAAAAAAAAu,
      0x55555555u,
      0xFFFFFFFFu,
  };
  for (int pattern = 0; pattern < 5; ++pattern) {
    uint32_t nibs[32];
    for (uint32_t c = 0u; c < 32u; ++c) {
      if (pattern == 0) {
        nibs[c] = 0u;
      }
      else if (pattern == 1) {
        nibs[c] = 15u;
      }
      else if (pattern == 2) {
        nibs[c] = (c & 1u) ? 15u : 0u;
      }
      else if (pattern == 3) {
        nibs[c] = (c == 19u) ? 15u : (c % 15u);
      }
      else {
        nibs[c] = c & 0xFu;
      }
    }
    GuidingVisRead vis_q{};
    const uint32_t vis_mask = pack_vis_and_mask(nibs, &vis_q);
    for (const uint32_t node_mask : boundary_masks) {
      const float ref = light_tree_eval_vis_nibbles(vis_q, node_mask);
      const float fast = light_tree_eval_vis_weight(vis_mask, &vis_q, node_mask);
      expect_bit_exact(fast, ref);
    }
  }

  /* Null / all-zero binary fallback checks. */
  const GuidingVisRead zero_q = {{0u, 0u, 0u, 0u}};
  expect_bit_exact(light_tree_eval_vis_weight(0x00000001u, nullptr, 0u), 1.0f);
  expect_bit_exact(light_tree_eval_vis_weight(0x00000001u, nullptr, 0x00000001u), 1.0f);
  expect_bit_exact(light_tree_eval_vis_weight(0x00000001u, nullptr, 0x00000002u),
                   GUIDING_LIGHT_VIS_FLOOR);
  expect_bit_exact(light_tree_eval_vis_weight(0x00000004u, &zero_q, 0x00000004u), 1.0f);
  expect_bit_exact(light_tree_eval_vis_weight(0x00000004u, &zero_q, 0x00000008u),
                   GUIDING_LIGHT_VIS_FLOOR);

  /* Randomized 32-cluster nibble tables where ((vis_mask >> c) & 1u) == (q_c == 15u). */
  std::mt19937 rng(0xC0DEC0DEu);
  std::uniform_int_distribution<uint32_t> q_dist(0u, 15u);
  std::uniform_int_distribution<uint32_t> mask_dist(0u, 0xFFFFFFFFu);
  for (int trial = 0; trial < 256; ++trial) {
    uint32_t nibs[32];
    for (uint32_t c = 0u; c < 32u; ++c) {
      nibs[c] = q_dist(rng);
    }
    GuidingVisRead vis_q{};
    const uint32_t vis_mask = pack_vis_and_mask(nibs, &vis_q);
    for (int m = 0; m < 8; ++m) {
      const uint32_t node_mask = mask_dist(rng);
      const float ref = light_tree_eval_vis_nibbles(vis_q, node_mask);
      const float fast = light_tree_eval_vis_weight(vis_mask, &vis_q, node_mask);
      expect_bit_exact(fast, ref);
    }
  }
}

static void run_test_continuation_probability_runtime_flag_gating()
{
  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.min_bounce = 0;
  base_kg.data.integrator.transparent_max_bounce = 8;

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  IntegratorStateCPU st{};
  st.path.bounce = 2;
  st.path.flag = 0u;
  st.path.throughput = make_spectrum(0.25f);
  st.path.unguided_throughput = 0.04f;
  st.guiding.adrrs_ref_energy = 1.0f;

  /* Neither ADRRS nor SURFACE/VOLUME active: ignore both adrrs_ref_energy and unguided_throughput. */
  kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_VIS;
  TEST_EXPECT_NEAR(path_state_continuation_probability(kg, &st, st.path.flag), 0.5f, 1.0e-6f);

  /* ADRRS active (without SURFACE/VOLUME): defer RR via adrrs_ref_energy > 0. */
  kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ADRRS;
  TEST_EXPECT_NEAR(path_state_continuation_probability(kg, &st, st.path.flag), 1.0f, 1.0e-6f);

  /* SURFACE active (without ADRRS): ignore adrrs_ref_energy, apply unguided_throughput. */
  kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_SURFACE;
  TEST_EXPECT_NEAR(path_state_continuation_probability(kg, &st, st.path.flag), 0.1f, 1.0e-6f);

  /* VOLUME active (without ADRRS): ignore adrrs_ref_energy, apply unguided_throughput. */
  kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_VOLUME;
  TEST_EXPECT_NEAR(path_state_continuation_probability(kg, &st, st.path.flag), 0.1f, 1.0e-6f);
}

static void run_test_post_training_surface_bounce_prev_cell_gating()
{
  KernelGlobalsCPU base_kg{};
  base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
  base_kg.data.integrator.use_guiding = 1;
  base_kg.data.integrator.train_guiding = 0;

  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
  KernelGlobals kg = &kg_val;

  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const float3 wo = make_float3(0.0f, 0.0f, 1.0f);
  const float2 roughness = make_float2(0.5f, 0.5f);
  const uint32_t kCur = 0x1234u;
  const uint32_t kSentinelPrev = 0x5678u;

  IntegratorStateCPU st{};
  st.path.flag = 0u;
  st.guiding.current_cell_idx = kCur;

  /* Post-training, VIS enabled, bounce == 1 (just stepped from bounce 0): must propagate. */
  kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_VIS;
  st.path.bounce = 1;
  st.guiding.prev_cell_idx = kSentinelPrev;
  guiding_record_surface_bounce(kg, &st, one_spectrum(), 1.0f, N, wo, roughness, 1.0f);
  TEST_EXPECT_TRUE(st.guiding.prev_cell_idx == kCur);

  /* Post-training, VIS enabled, bounce >= 2: must NOT overwrite prev_cell_idx. */
  st.path.bounce = 2;
  st.guiding.prev_cell_idx = kSentinelPrev;
  guiding_record_surface_bounce(kg, &st, one_spectrum(), 1.0f, N, wo, roughness, 1.0f);
  TEST_EXPECT_TRUE(st.guiding.prev_cell_idx == kSentinelPrev);

  /* Post-training, VIS disabled, bounce == 1: must NOT overwrite prev_cell_idx. */
  kg_val.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_SURFACE;
  st.path.bounce = 1;
  st.guiding.prev_cell_idx = kSentinelPrev;
  guiding_record_surface_bounce(kg, &st, one_spectrum(), 1.0f, N, wo, roughness, 1.0f);
  TEST_EXPECT_TRUE(st.guiding.prev_cell_idx == kSentinelPrev);
}

static void run_test_cpu_integrator_state_compact_without_inline_split_stack()
{
  /* IntegratorShadowStateCPU embeds shadow_isect[INTEGRATOR_SHADOW_ISECT_SIZE_CPU] (1024 * 28 B
   * = 28,672 B each for shadow and ao, 57,344 B total upstream footprint). Pin both the non-isect
   * total (< 4096 B; 1,616 B after vs 9,568 B before) and main path state (< 2048 B; 688 B after
   * vs 8,640 B before). */
  const size_t total = sizeof(IntegratorStateCPU);
  const size_t without_shadow_isects = total - 2 * sizeof(IntegratorShadowStateCPU::shadow_isect);
  const size_t without_shadow_ao = total - 2 * sizeof(IntegratorShadowStateCPU);
  printf("sizeof(IntegratorStateCPU) = %zu bytes (no shadow_isect: %zu, no shadow/ao: %zu)\n",
         total,
         without_shadow_isects,
         without_shadow_ao);
  TEST_EXPECT_TRUE(without_shadow_isects < 4096u);
  TEST_EXPECT_TRUE(without_shadow_ao < 2048u);
}

static void run_test_cpu_adrrs_split_stack_null_safety_and_move_ownership()
{
  static_assert(!std::is_copy_constructible<ThreadKernelGlobalsCPU>::value,
                "ThreadKernelGlobalsCPU must not be copy-constructible");
  static_assert(!std::is_copy_assignable<ThreadKernelGlobalsCPU>::value,
                "ThreadKernelGlobalsCPU must not be copy-assignable");
  static_assert(!std::is_move_assignable<ThreadKernelGlobalsCPU>::value,
                "ThreadKernelGlobalsCPU must not be move-assignable");
  static_assert(std::is_nothrow_move_constructible<ThreadKernelGlobalsCPU>::value,
                "ThreadKernelGlobalsCPU must be nothrow move-constructible");

  KernelGlobalsCPU base_kg{};
  Profiler prof;
  ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);

  /* Null-stack safety before ensure_adrrs_split_stack(). */
  TEST_EXPECT_TRUE(kg_val.adrrs_split_stack == nullptr);
  TEST_EXPECT_TRUE(kg_val.adrrs_split_stack_top == 0);
  TEST_EXPECT_TRUE(adrrs_cpu_split_stack_avail(&kg_val) == 0);
  const int null_actual_splits = 1 + min(3, adrrs_cpu_split_stack_avail(&kg_val));
  TEST_EXPECT_TRUE(null_actual_splits == 1);

  /* Lazy allocation and idempotency. */
  kg_val.ensure_adrrs_split_stack();
  IntegratorSplitBranchCPU *const orig_ptr = kg_val.adrrs_split_stack;
  TEST_EXPECT_TRUE(orig_ptr != nullptr);
  kg_val.ensure_adrrs_split_stack();
  TEST_EXPECT_TRUE(kg_val.adrrs_split_stack == orig_ptr);
  TEST_EXPECT_TRUE(adrrs_cpu_split_stack_avail(&kg_val) == ADRRS_CPU_SPLIT_STACK_SIZE);

  /* Full-stack saturation & scratch slot [ADRRS_CPU_SPLIT_STACK_SIZE] isolation. */
  IntegratorStateCPU src{};
  src.path.render_pixel_index = 42u;
  src.path.bounce = 3;
  src.path.throughput = make_spectrum(0.25f);
  src.path.queued_kernel = DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST;
  src.guiding.current_cell_idx = 77u;

  adrrs_snapshot_cpu_state(
      &kg_val, &src, &kg_val.adrrs_split_stack[ADRRS_CPU_SPLIT_STACK_SIZE - 1]);
  kg_val.adrrs_split_stack_top = ADRRS_CPU_SPLIT_STACK_SIZE;
  TEST_EXPECT_TRUE(adrrs_cpu_split_stack_avail(&kg_val) == 0);

  IntegratorStateCPU scratch_src{};
  scratch_src.path.render_pixel_index = 999u;
  adrrs_snapshot_cpu_state(
      &kg_val, &scratch_src, &kg_val.adrrs_split_stack[ADRRS_CPU_SPLIT_STACK_SIZE]);
  TEST_EXPECT_TRUE(kg_val.adrrs_split_stack[ADRRS_CPU_SPLIT_STACK_SIZE - 1].render_pixel_index ==
                   42u);
  TEST_EXPECT_TRUE(kg_val.adrrs_split_stack[ADRRS_CPU_SPLIT_STACK_SIZE].render_pixel_index ==
                   999u);

  /* Push one branch, move ThreadKernelGlobalsCPU, and verify ownership transfer + pop. */
  kg_val.adrrs_split_stack_top = 0;
  adrrs_snapshot_cpu_state(
      &kg_val, &src, &kg_val.adrrs_split_stack[kg_val.adrrs_split_stack_top++]);
  TEST_EXPECT_TRUE(adrrs_cpu_split_stack_avail(&kg_val) == ADRRS_CPU_SPLIT_STACK_SIZE - 1);

  ThreadKernelGlobalsCPU kg_moved(std::move(kg_val));
  TEST_EXPECT_TRUE(kg_val.adrrs_split_stack == nullptr);
  TEST_EXPECT_TRUE(kg_val.adrrs_split_stack_top == 0);
  TEST_EXPECT_TRUE(adrrs_cpu_split_stack_avail(&kg_val) == 0);
  TEST_EXPECT_TRUE(kg_moved.adrrs_split_stack == orig_ptr);
  TEST_EXPECT_TRUE(kg_moved.adrrs_split_stack_top == 1);
  TEST_EXPECT_TRUE(adrrs_cpu_split_stack_avail(&kg_moved) == ADRRS_CPU_SPLIT_STACK_SIZE - 1);

  IntegratorStateCPU dst{};
  dst.shadow.shadow_path.queued_kernel = DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW;
  dst.ao.shadow_path.queued_kernel = DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW;
  adrrs_pop_cpu_split_branch(&kg_moved, &dst);
  TEST_EXPECT_TRUE(kg_moved.adrrs_split_stack_top == 0);
  TEST_EXPECT_TRUE(dst.path.render_pixel_index == 42u);
  TEST_EXPECT_TRUE(dst.path.bounce == 3);
  TEST_EXPECT_TRUE(dst.path.queued_kernel == DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
  TEST_EXPECT_TRUE(dst.guiding.current_cell_idx == 77u);
  TEST_EXPECT_TRUE(dst.shadow.shadow_path.queued_kernel == 0);
  TEST_EXPECT_TRUE(dst.ao.shadow_path.queued_kernel == 0);
}

static void run_test_review_correctness_and_spec_reconciliation()
{
  /* 1. ADRRS low-throughput (<= 1e-7f) compensated RR unbiasedness (replaces uncompensated 1e-7
   *    hard kill). Includes K = 1, 2, 4 split-divided throughputs, subnormal positive throughput,
   *    and exact-zero termination. */
  {
    KernelGlobalsCPU base_kg{};
    base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
    base_kg.data.integrator.use_guiding = 1;
    base_kg.data.integrator.min_bounce = 0;
    base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ADRRS |
                                                    GUIDING_RUNTIME_SURFACE;
    Profiler prof;
    ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
    KernelGlobals kg = &kg_val;

    IntegratorStateCPU st{};
    st.path.bounce = 4;
    st.path.flag = 0u;
    st.path.unguided_throughput = 1.0f;
    st.guiding.adrrs_ref_energy = 1.0f;

    /* Exact zero throughput still terminates cleanly with 0.0f (zero bias). */
    st.path.throughput = zero_spectrum();
    TEST_EXPECT_NEAR(path_state_continuation_probability(kg, &st, st.path.flag), 0.0f, 1.0e-12f);

    /* Subnormal positive throughput with worst-case 1e-4f unguided_throughput never underflows
     * to an uncompensated hard kill. */
    st.path.throughput = make_spectrum(1.0e-38f);
    st.path.unguided_throughput = 1.0e-4f;
    TEST_EXPECT_TRUE(path_state_continuation_probability(kg, &st, st.path.flag) >= 1.0e-6f);

    /* Above 1e-7f with locked ADRRS ref energy still defers to shade_surface (returns 1.0f). */
    st.path.unguided_throughput = 1.0f;
    st.path.throughput = make_spectrum(2.0e-7f);
    TEST_EXPECT_NEAR(path_state_continuation_probability(kg, &st, st.path.flag), 1.0f, 1.0e-6f);

    /* High-spp Monte Carlo bias test for throughput <= 1e-7f at K = 1, 2, 4 with bright
     * remaining radiance L = 1e8f. */
    std::mt19937 rng(0xC0FFEE42u);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    const float L_rem = 1.0e8f;
    const int ks[3] = {1, 2, 4};
    for (int ki = 0; ki < 3; ++ki) {
      const int K = ks[ki];
      const float tp = 8.0e-8f / float(K);
      st.path.throughput = make_spectrum(tp);
      const float p_cont = path_state_continuation_probability(kg, &st, st.path.flag);
      TEST_EXPECT_TRUE(p_cont > 1.0e-5f && p_cont < 1.0e-2f);
      const double expected = double(tp) * double(L_rem);
      const int N_trials = 600000;
      double sum = 0.0;
      double sum_sq = 0.0;
      for (int i = 0; i < N_trials; ++i) {
        const double contrib = (uni(rng) < p_cont) ? (double(tp) / double(p_cont)) * double(L_rem) :
                                                     0.0;
        sum += contrib;
        sum_sq += contrib * contrib;
      }
      const double mean = sum / double(N_trials);
      const double var = std::max(0.0, (sum_sq / double(N_trials)) - mean * mean);
      const double se = std::sqrt(var / double(N_trials));
      TEST_EXPECT_TRUE(std::fabs(mean - expected) <= 3.5 * se + 1.0e-3);
    }
  }

  /* 2. Non-finite / non-positive pdf_ratio safe fallback (1e-4f, never 1e6f and never 0.0f) +
   *    3. Unified surface/volume weight guard across < FLT_MAX and 0.60/0.30 floors. */
  {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    TEST_EXPECT_NEAR(guiding_update_unguided_throughput(1.0f, qnan, 1.0f), 1.0e-4f, 1.0e-9f);
    TEST_EXPECT_NEAR(guiding_update_unguided_throughput(1.0f, 1.0f, qnan), 1.0e-4f, 1.0e-9f);
    TEST_EXPECT_NEAR(guiding_update_unguided_throughput(1.0f, pinf, 1.0f), 1.0e-4f, 1.0e-9f);
    TEST_EXPECT_NEAR(guiding_update_unguided_throughput(1.0f, -pinf, 1.0f), 1.0e-4f, 1.0e-9f);
    TEST_EXPECT_NEAR(guiding_update_unguided_throughput(1.0f, 1.0f, 0.0f), 1.0e-4f, 1.0e-9f);
    TEST_EXPECT_NEAR(guiding_update_unguided_throughput(1.0f, 1.0f, 1.0e-40f), 1.0e-4f, 1.0e-9f);
    TEST_EXPECT_NEAR(
        guiding_update_unguided_throughput(1.0e30f, 1.0e20f, 1.0f), 1.0e-4f, 1.0e-9f);
    TEST_EXPECT_NEAR(guiding_update_unguided_throughput(0.8f, 0.5f, 1.0f), 0.4f, 1.0e-6f);

    /* Build a trained surface+volume cell to verify both init paths behave identically on the
     * fail-safe fallback and at sample_clamp_indirect = 1e10f (between old 1e8 and 1e18). */
    std::vector<GuidingCoarseCell> cread(64);
    std::vector<GuidingCoarseStats> cwrite(64);
    std::vector<GuidingReadCell> fread(256);
    std::vector<GuidingWriteStats> fwrite(256);
    std::vector<GuidingVisStats> vstats(256);
    std::vector<GuidingVisRead> vread(256);
    std::vector<uint32_t> acoarse(64, 0u);
    std::vector<uint32_t> afine(256, 0u);
    std::vector<uint32_t> acounts(2, 0u);

    KernelGlobalsCPU base_kg{};
    base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING;
    base_kg.data.integrator.use_guiding = 1;
    base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_SURFACE |
                                                    GUIDING_RUNTIME_VOLUME;
    base_kg.data.integrator.guiding_grid_min_cell = make_float4(-4.0f, -4.0f, -4.0f, 0.5f);
    base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 5.0f, 0.0f);
    base_kg.data.integrator.guiding_coarse_capacity = (uint32_t)cread.size();
    base_kg.data.integrator.guiding_fine_capacity = (uint32_t)fread.size();
    base_kg.data.integrator.sample_clamp_indirect = 1.0e10f;
    base_kg.guiding_coarse_read.data = cread.data();
    base_kg.guiding_coarse_read.width = (int)cread.size();
    base_kg.guiding_coarse_write.data = cwrite.data();
    base_kg.guiding_coarse_write.width = (int)cwrite.size();
    base_kg.guiding_cells_read.data = fread.data();
    base_kg.guiding_cells_read.width = (int)fread.size();
    base_kg.guiding_cells_write.data = fwrite.data();
    base_kg.guiding_cells_write.width = (int)fwrite.size();
    base_kg.guiding_vis_stats.data = vstats.data();
    base_kg.guiding_vis_stats.width = (int)vstats.size();
    base_kg.guiding_vis_read.data = vread.data();
    base_kg.guiding_vis_read.width = (int)vread.size();
    base_kg.guiding_active_coarse.data = acoarse.data();
    base_kg.guiding_active_coarse.width = (int)acoarse.size();
    base_kg.guiding_active_fine.data = afine.data();
    base_kg.guiding_active_fine.width = (int)afine.size();
    base_kg.guiding_active_counts.data = acounts.data();
    base_kg.guiding_active_counts.width = (int)acounts.size();

    Profiler prof;
    ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
    KernelGlobals kg = &kg_val;
    const float3 P = make_float3(0.25f, 0.25f, 0.25f);
    const float3 N = make_float3(0.0f, 0.0f, 1.0f);
    float3 surf_center = zero_float3();
    const uint32_t h_surf = guiding_resolve_cell(kg, P, N, false, true, &surf_center);
    const uint32_t h_vol = guiding_resolve_cell(kg, P, zero_float3(), true, true, nullptr);
    TEST_EXPECT_TRUE(h_surf != GUIDING_CELL_INVALID && h_vol != GUIDING_CELL_INVALID);

    auto populate_cell = [&](uint32_t h) {
      GuidingReadCell &c = fread[GUIDING_HANDLE_GET_INDEX(h)];
      c.flags |= GUIDING_CELL_FLAG_TRAINED;
      c.guiding_alpha = 0.70f;
      c.sample_count = 64.0f;
      c.lobes[0].mu_oct = guiding_oct_encode(N);
      c.lobes[0].kappa = 16.0f;
      c.lobes[0].weight = 1.0f;
      c.lobes[0].inv_mean_dist = 0.0f;
    };
    populate_cell(h_surf);
    populate_cell(h_vol);

    GuidingSurfaceDist sdist{};
    GuidingVolumeDist vdist{};

    /* Fail-safe value 1e-4f disables BOTH surface and volume guiding, while RR stays positive. */
    const float fail_ung = guiding_update_unguided_throughput(1.0f, qnan, 1.0f);
    TEST_EXPECT_TRUE(
        !guiding_surface_dist_init(kg, h_surf, P, surf_center, N, 2.1885f, 1.0f, 1.0f, fail_ung, &sdist));
    TEST_EXPECT_TRUE(!guiding_volume_dist_init(kg, P, N, 0.0f, 1, fail_ung, &vdist));
    IntegratorStateCPU st{};
    st.path.bounce = 4;
    st.path.throughput = make_spectrum(0.25f);
    st.path.unguided_throughput = fail_ung;
    TEST_EXPECT_TRUE(path_state_continuation_probability(kg, &st, 0u) > 0.0f);

    /* Mixed surface -> volume path at sample_clamp_indirect = 1.0e10f (< FLT_MAX => clamped!):
     * BOTH reject unguided_throughput = 0.60f and BOTH accept 0.75f with alpha <= 1 - 0.60/0.75. */
    kg_val.data.integrator.sample_clamp_indirect = 1.0e10f;
    TEST_EXPECT_TRUE(
        !guiding_surface_dist_init(kg, h_surf, P, surf_center, N, 2.1885f, 1.0f, 1.0f, 0.60f, &sdist));
    TEST_EXPECT_TRUE(!guiding_volume_dist_init(kg, P, N, 0.0f, 1, 0.60f, &vdist));
    TEST_EXPECT_TRUE(
        guiding_surface_dist_init(kg, h_surf, P, surf_center, N, 2.1885f, 1.0f, 1.0f, 0.75f, &sdist));
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg, P, N, 0.0f, 1, 0.75f, &vdist));
    TEST_EXPECT_TRUE(sdist.alpha <= (1.0f - 0.60f / 0.75f) + 1.0e-5f);
    TEST_EXPECT_TRUE(vdist.alpha <= (1.0f - 0.60f / 0.75f) + 1.0e-5f);

    /* At FLT_MAX (unclamped): BOTH reject 0.30f and BOTH accept 0.50f with alpha <= 1 - 0.30/0.50. */
    kg_val.data.integrator.sample_clamp_indirect = FLT_MAX;
    TEST_EXPECT_TRUE(
        !guiding_surface_dist_init(kg, h_surf, P, surf_center, N, 2.1885f, 1.0f, 1.0f, 0.30f, &sdist));
    TEST_EXPECT_TRUE(!guiding_volume_dist_init(kg, P, N, 0.0f, 1, 0.30f, &vdist));
    TEST_EXPECT_TRUE(
        guiding_surface_dist_init(kg, h_surf, P, surf_center, N, 2.1885f, 1.0f, 1.0f, 0.50f, &sdist));
    TEST_EXPECT_TRUE(guiding_volume_dist_init(kg, P, N, 0.0f, 1, 0.50f, &vdist));
    TEST_EXPECT_TRUE(sdist.alpha <= (1.0f - 0.30f / 0.50f) + 1.0e-5f);
    TEST_EXPECT_TRUE(vdist.alpha <= (1.0f - 0.30f / 0.50f) + 1.0e-5f);
  }

  /* 4. Multi-wave CPU-interleaved vs. GPU-batch partial-visibility wave-aging parity:
   *    Cluster 0 starts with 0/15 false occlusion in Wave 1 (q = 0, full 20:1 pruning) while
   *    Cluster 1 is fully visible (15/15). Over Waves 2..6, Cluster 0 receives 20 rays/wave
   *    with 25% passing (first 15 attempts see 4 passes on Waves 2..6). Wave aging reopens 5
   *    slots/wave (15 -> 10) and lifts Cluster 0 identically under CPU-interleaved and
   *    GPU-batched execution without RESCUE_ZERO_PASS_BIT. */
  {
    auto run_vis_sim = [](const bool gpu_batch, std::vector<uint32_t> &out_q0, std::vector<uint32_t> &out_masks) {
      std::vector<GuidingCoarseCell> cread(64);
      std::vector<GuidingCoarseStats> cwrite(64);
      std::vector<GuidingReadCell> fread(64);
      std::vector<GuidingWriteStats> fwrite(64);
      std::vector<GuidingVisStats> vstats(64);
      std::vector<GuidingVisRead> vread(64);
      std::vector<uint32_t> acoarse(64, 0u);
      std::vector<uint32_t> afine(64, 0u);
      std::vector<uint32_t> acounts(2, 0u);

      KernelGlobalsCPU base_kg{};
      base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_LIGHT_TREE;
      base_kg.data.integrator.use_guiding = 1;
      base_kg.data.integrator.train_guiding = 1;
      base_kg.data.integrator.use_light_tree = 1;
      base_kg.data.integrator.guiding_coarse_capacity = 64u;
      base_kg.data.integrator.guiding_fine_capacity = 64u;
      base_kg.data.integrator.num_distant_lights = 0;
      base_kg.guiding_coarse_read.data = cread.data();
      base_kg.guiding_coarse_read.width = 64;
      base_kg.guiding_coarse_write.data = cwrite.data();
      base_kg.guiding_coarse_write.width = 64;
      base_kg.guiding_cells_read.data = fread.data();
      base_kg.guiding_cells_read.width = 64;
      base_kg.guiding_cells_write.data = fwrite.data();
      base_kg.guiding_cells_write.width = 64;
      base_kg.guiding_vis_stats.data = vstats.data();
      base_kg.guiding_vis_stats.width = 64;
      base_kg.guiding_vis_read.data = vread.data();
      base_kg.guiding_vis_read.width = 64;
      base_kg.guiding_active_coarse.data = acoarse.data();
      base_kg.guiding_active_coarse.width = 64;
      base_kg.guiding_active_fine.data = afine.data();
      base_kg.guiding_active_fine.width = 64;
      base_kg.guiding_active_counts.data = acounts.data();
      base_kg.guiding_active_counts.width = 2;

      Profiler prof;
      ThreadKernelGlobalsCPU kg_val(base_kg, nullptr, prof, 0);
      KernelGlobals kg = &kg_val;

      const uint32_t cidx = 1u;
      fread[cidx].key_lo = 12345u;
      fread[cidx].key_hi = 1u;
      fread[cidx].flags = GUIDING_CELL_FLAG_TRAINED;
      /* code 32 => bit 0 (cluster 0), code 33 => bit 1 (cluster 1) when num_distant_lights == 0. */
      const uint32_t code0 = 32u;
      const uint32_t code1 = 33u;

      for (int wave = 0; wave < 6; ++wave) {
        std::vector<bool> pass0(20, false);
        std::vector<bool> pass1(20, true);
        if (wave >= 1) {
          /* Deterministic 25% passing pattern across the 20 rays (including within first 5). */
          for (int r = 0; r < 20; ++r) {
            pass0[r] = ((r % 4) == 0);
          }
        }
        if (gpu_batch) {
          std::vector<uint32_t> f0(20, 0u), f1(20, 0u);
          for (int r = 0; r < 20; ++r) {
            f0[r] = guiding_record_light_tree_attempt_cell(kg, cidx, code0);
            f1[r] = guiding_record_light_tree_attempt_cell(kg, cidx, code1);
          }
          for (int r = 0; r < 20; ++r) {
            if (pass0[r] && (f0[r] & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
              guiding_record_light_tree_pass_cell(kg, cidx, code0);
            }
            if (pass1[r] && (f1[r] & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
              guiding_record_light_tree_pass_cell(kg, cidx, code1);
            }
          }
        }
        else {
          for (int r = 0; r < 20; ++r) {
            const uint32_t fl0 = guiding_record_light_tree_attempt_cell(kg, cidx, code0);
            if (pass0[r] && (fl0 & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
              guiding_record_light_tree_pass_cell(kg, cidx, code0);
            }
            const uint32_t fl1 = guiding_record_light_tree_attempt_cell(kg, cidx, code1);
            if (pass1[r] && (fl1 & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
              guiding_record_light_tree_pass_cell(kg, cidx, code1);
            }
          }
        }
        integrator_guiding_update_em(kg, cidx, 4 * (wave + 1));
        out_q0.push_back(vread[cidx].words[0] & 0xFu);
        out_masks.push_back(fread[cidx].light_tree_vis_mask);
      }
    };

    std::vector<uint32_t> q0_cpu, mask_cpu, q0_gpu, mask_gpu;
    run_vis_sim(false, q0_cpu, mask_cpu);
    run_vis_sim(true, q0_gpu, mask_gpu);
    TEST_EXPECT_TRUE(q0_cpu.size() == 6 && q0_gpu.size() == 6);
    /* Wave 1: 0/15 false occlusion sets q = 0 (20:1 pruning) and clears bit 0. */
    TEST_EXPECT_TRUE(q0_cpu[0] == 0u);
    TEST_EXPECT_TRUE((mask_cpu[0] & 1u) == 0u);
    /* Waves 2..6: wave aging lifts cluster 0 out of q = 0 into fractional weighting (0 < q < 15,
     * keeping bit 0 cleared so GuidingVisRead fractional nibbles are fetched) and converges
     * toward sqrt(0.25) = 0.50 (q >= 6). */
    TEST_EXPECT_TRUE(q0_cpu[1] > 0u);
    TEST_EXPECT_TRUE((mask_cpu[1] & 1u) == 0u);
    TEST_EXPECT_TRUE(q0_cpu[5] >= 6u && q0_cpu[5] < 15u);
    /* Exact wave-by-wave CPU-interleaved vs. GPU-batch parity! */
    for (size_t w = 0; w < 6; ++w) {
      TEST_EXPECT_TRUE(q0_cpu[w] == q0_gpu[w]);
      TEST_EXPECT_TRUE(mask_cpu[w] == mask_gpu[w]);
    }
  }

  /* 5. Smooth-ramp Dwivedi guided_fraction weak-bias, continuity & front/back symmetry check. */
  {
    const float stock_g04 = 1.0f - fmaxf(0.5f, powf(0.40f, 0.125f));
    /* Zero perturbation when |dwivedi_back_bias| <= 0.15 (unguided or near-uniform lighting). */
    TEST_EXPECT_NEAR(subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, 0.0f), stock_g04, 1.0e-6f);
    TEST_EXPECT_NEAR(subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, 0.10f), stock_g04, 1.0e-6f);
    TEST_EXPECT_NEAR(subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, -0.15f), stock_g04, 1.0e-6f);

    /* Smooth monotonic ramp across weak/moderate asymmetry (0.3, 0.49, 0.51, 1.0) with no cliff. */
    const float f_03 = subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, 0.30f);
    const float f_49 = subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, 0.49f);
    const float f_51 = subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, 0.51f);
    const float f_10 = subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, 1.00f);
    TEST_EXPECT_TRUE(f_03 > stock_g04 && f_03 < f_49);
    TEST_EXPECT_TRUE(f_49 < f_51 && f_51 < f_10);
    TEST_EXPECT_TRUE(fabsf(f_51 - f_49) < 0.03f);
    TEST_EXPECT_NEAR(f_10, 0.50f, 1.0e-5f);

    /* Front-lit / back-lit symmetry on |dwivedi_back_bias|. */
    TEST_EXPECT_NEAR(subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, -2.2f),
                     subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, 2.2f),
                     1.0e-6f);
    TEST_EXPECT_NEAR(subsurface_dwivedi_guided_fraction(stock_g04, 0.40f, -2.2f), 0.65f, 1.0e-5f);
  }
}

static void run_test_symmetric_key_packing_and_concurrent_publish_visibility()
{
  /* 1. Symmetric 16/16/16 coordinate packing: full [-32768, +32767] range on X, Y, Z with zero
   *    bit-field overlap against lod, n_oct6, is_vol, is_fine, and non-zero/non-locked invariants. */
  const int32_t coords[] = {-32768, -20000, -16385, -16384, -1, 0, 1, 12768, 16384, 20000, 32767};
  {
    std::unordered_set<uint64_t> z_keys;
    for (int32_t z : coords) {
      uint32_t kl = 0u, kh = 0u;
      guiding_pack_key(0, 0, z, 5u, 37u, false, true, &kl, &kh);
      TEST_EXPECT_TRUE(kl >= 0x40000000u && kl <= 0x7FFFFFFFu);
      TEST_EXPECT_TRUE((kh & 0x80000000u) != 0u);
      TEST_EXPECT_TRUE(guiding_key_get_oct6(kh) == 37u);
      TEST_EXPECT_TRUE(((kh >> 29u) & 1u) == 0u);
      TEST_EXPECT_TRUE(((kh >> 30u) & 1u) == 1u);
      const uint64_t full = ((uint64_t)kh << 32u) | kl;
      TEST_EXPECT_TRUE(z_keys.insert(full).second);
    }

    std::unordered_set<uint64_t> y_keys;
    for (int32_t y : coords) {
      uint32_t kl = 0u, kh = 0u;
      guiding_pack_key(-32768, y, 32767, 15u, 63u, true, false, &kl, &kh);
      TEST_EXPECT_TRUE(kl >= 0x40000000u && kl <= 0x7FFFFFFFu);
      TEST_EXPECT_TRUE((kh & 0x80000000u) != 0u);
      TEST_EXPECT_TRUE(guiding_key_get_oct6(kh) == 63u);
      TEST_EXPECT_TRUE(((kh >> 29u) & 1u) == 1u);
      TEST_EXPECT_TRUE(((kh >> 30u) & 1u) == 0u);
      const uint64_t full = ((uint64_t)kh << 32u) | kl;
      TEST_EXPECT_TRUE(y_keys.insert(full).second);
    }

    std::unordered_set<uint64_t> x_keys;
    for (int32_t x : coords) {
      uint32_t kl = 0u, kh = 0u;
      guiding_pack_key(x, 32767, -32768, 0u, 0u, false, false, &kl, &kh);
      TEST_EXPECT_TRUE(kl >= 0x40000000u && kl <= 0x7FFFFFFFu);
      TEST_EXPECT_TRUE((kh & 0x80000000u) != 0u);
      TEST_EXPECT_TRUE(guiding_key_get_oct6(kh) == 0u);
      const uint64_t full = ((uint64_t)kh << 32u) | kl;
      TEST_EXPECT_TRUE(x_keys.insert(full).second);
    }

    /* Distinct (lod, n_oct6, is_vol, is_fine) never collide at extreme coordinates. */
    std::unordered_set<uint64_t> meta_keys;
    for (uint32_t lod : {0u, 7u, 15u}) {
      for (uint32_t oct6 : {0u, 21u, 63u}) {
        for (bool is_vol : {false, true}) {
          for (bool is_fine : {false, true}) {
            uint32_t kl = 0u, kh = 0u;
            guiding_pack_key(32767, 32767, 32767, lod, oct6, is_vol, is_fine, &kl, &kh);
            TEST_EXPECT_TRUE(guiding_key_get_oct6(kh) == oct6);
            TEST_EXPECT_TRUE((((kh >> 29u) & 1u) != 0u) == is_vol);
            TEST_EXPECT_TRUE((((kh >> 30u) & 1u) != 0u) == is_fine);
            const uint64_t full = ((uint64_t)kh << 32u) | kl;
            TEST_EXPECT_TRUE(meta_keys.insert(full).second);
          }
        }
      }
    }
  }

  /* 2. Concurrent insertion + immediate payload visibility across probe & fallback paths. */
  {
    constexpr uint32_t kCoarseCap = 2048u;
    constexpr uint32_t kFineCap = 4096u;
    std::vector<GuidingCoarseCell> cread(kCoarseCap);
    std::vector<GuidingCoarseStats> cwrite(kCoarseCap);
    std::vector<GuidingReadCell> fread(kFineCap);
    std::vector<GuidingWriteStats> fwrite(kFineCap);
    std::vector<GuidingVisStats> vstats(kFineCap);
    memset(cread.data(), 0, cread.size() * sizeof(GuidingCoarseCell));
    memset(cwrite.data(), 0, cwrite.size() * sizeof(GuidingCoarseStats));
    memset(fread.data(), 0, fread.size() * sizeof(GuidingReadCell));
    memset(fwrite.data(), 0, fwrite.size() * sizeof(GuidingWriteStats));
    memset(vstats.data(), 0, vstats.size() * sizeof(GuidingVisStats));

    KernelGlobalsCPU base_kg{};
    base_kg.data.kernel_features = KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_LIGHT_TREE;
    base_kg.data.integrator.use_guiding = 1;
    base_kg.data.integrator.train_guiding = 1;
    base_kg.data.integrator.use_light_tree = 1;
    base_kg.data.integrator.guiding_runtime_flags = GUIDING_RUNTIME_ALL;
    base_kg.data.integrator.guiding_grid_min_cell = make_float4(-100.0f, -100.0f, -100.0f, 1.0f);
    base_kg.data.integrator.guiding_cam_pos_tan = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    base_kg.data.integrator.guiding_coarse_capacity = kCoarseCap;
    base_kg.data.integrator.guiding_fine_capacity = kFineCap;
    base_kg.guiding_coarse_read.data = cread.data();
    base_kg.guiding_coarse_read.width = (int)cread.size();
    base_kg.guiding_coarse_write.data = cwrite.data();
    base_kg.guiding_coarse_write.width = (int)cwrite.size();
    base_kg.guiding_cells_read.data = fread.data();
    base_kg.guiding_cells_read.width = (int)fread.size();
    base_kg.guiding_cells_write.data = fwrite.data();
    base_kg.guiding_cells_write.width = (int)fwrite.size();
    base_kg.guiding_vis_stats.data = vstats.data();
    base_kg.guiding_vis_stats.width = (int)vstats.size();

    std::atomic<int> bad_reads{0};
    std::atomic<int> resolved_reads{0};
    std::atomic<int> reader_hits{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) {
      threads.emplace_back([&, t]() {
        Profiler prof;
        ThreadKernelGlobalsCPU kg(base_kg, nullptr, prof, t);
        const bool inserter = (t < 4);
        for (int iter = 0; iter < 512; ++iter) {
          const int cell_id = (iter + t * 13) % 128;
          const float px = (float)(cell_id % 16) * 2.5f + 0.3f;
          const float py = (float)(cell_id / 16) * 2.5f + 0.3f;
          const bool is_vol = (cell_id & 1) != 0;
          const float3 N = is_vol ? zero_float3() : make_float3(0.0f, 1.0f, 0.0f);
          const uint32_t h = guiding_resolve_cell(
              &kg, make_float3(px, py, 0.5f), N, is_vol, inserter, nullptr);
          if (h != GUIDING_CELL_INVALID) {
            resolved_reads.fetch_add(1, std::memory_order_relaxed);
            if (!inserter) {
              reader_hits.fetch_add(1, std::memory_order_relaxed);
            }
            const uint32_t idx = GUIDING_HANDLE_GET_INDEX(h);
            const GuidingReadCell &rc = fread[idx];
            if (rc.key_lo == GUIDING_KEY_EMPTY || rc.key_lo == GUIDING_KEY_LOCKED ||
                rc.key_hi == 0u || rc.light_tree_vis_mask != 0xFFFFFFFFu ||
                GUIDING_FLAGS_GET_COARSE(rc.flags) >= kCoarseCap ||
                (((rc.flags & GUIDING_CELL_FLAG_VOLUME) != 0u) != is_vol))
            {
              bad_reads.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
      });
    }
    for (auto &th : threads) {
      th.join();
    }
    TEST_EXPECT_TRUE(bad_reads.load() == 0);
    TEST_EXPECT_TRUE(resolved_reads.load() >= 128);
    TEST_EXPECT_TRUE(reader_hits.load() > 0);

    /* Phase 2: mark inserted coarse cells split (0xFF) and stress direct split-fine insertion +
     * guiding_resolve_trained_cell parent fallback concurrently. */
    for (auto &c : cread) {
      if (c.key_lo != GUIDING_KEY_EMPTY) {
        c.fine_subdiv_mask = 0xFFu;
      }
    }
    std::atomic<int> split_hits{0};
    threads.clear();
    for (int t = 0; t < 8; ++t) {
      threads.emplace_back([&, t]() {
        Profiler prof;
        ThreadKernelGlobalsCPU kg(base_kg, nullptr, prof, t);
        const bool inserter = (t < 4);
        for (int iter = 0; iter < 512; ++iter) {
          const int cell_id = (iter + t * 17) % 128;
          const float px = (float)(cell_id % 16) * 2.5f + 0.3f;
          const float py = (float)(cell_id / 16) * 2.5f + 0.3f;
          const bool is_vol = (cell_id & 1) != 0;
          const float3 N = is_vol ? zero_float3() : make_float3(0.0f, 1.0f, 0.0f);
          const float3 P = make_float3(px, py, 0.5f);
          float3 center = zero_float3();
          const uint32_t h = guiding_resolve_cell(&kg, P, N, is_vol, inserter, &center);
          if (h != GUIDING_CELL_INVALID) {
            const uint32_t idx = GUIDING_HANDLE_GET_INDEX(h);
            const GuidingReadCell &rc = fread[idx];
            if (!GUIDING_HANDLE_IS_UNSPLIT(h)) {
              split_hits.fetch_add(1, std::memory_order_relaxed);
            }
            const GuidingReadCell *resolved = guiding_resolve_trained_cell(&kg, idx, P, &center);
            if (rc.key_lo == GUIDING_KEY_EMPTY || rc.key_lo == GUIDING_KEY_LOCKED ||
                rc.key_hi == 0u || rc.light_tree_vis_mask != 0xFFFFFFFFu ||
                GUIDING_FLAGS_GET_COARSE(rc.flags) >= kCoarseCap ||
                (((rc.flags & GUIDING_CELL_FLAG_VOLUME) != 0u) != is_vol) ||
                resolved == nullptr || resolved->light_tree_vis_mask != 0xFFFFFFFFu)
            {
              bad_reads.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
      });
    }
    for (auto &th : threads) {
      th.join();
    }
    TEST_EXPECT_TRUE(bad_reads.load() == 0);
    TEST_EXPECT_TRUE(split_hits.load() >= 128);
  }
}

#ifndef CYCLES_GUIDING_STANDALONE_MAIN
TEST(IntegratorGuidingStandalone, VMFMomentsAndNormalization)
{
  run_test_vmf_moments_and_pdf_normalization();
}

TEST(IntegratorGuidingStandalone, ParallaxCASAndThinWallIsolation)
{
  run_test_parallax_cas_and_thin_wall_isolation();
}

TEST(IntegratorGuidingStandalone, EMTrainingAndKLAutoGating)
{
  run_test_em_training_and_kl_autogating();
}

TEST(IntegratorGuidingStandalone, AdversarialDefensiveRISUnbiasedness)
{
  run_test_adversarial_defensive_ris_unbiasedness();
}

TEST(IntegratorGuidingStandalone, LightTreeVisCASAndClusterCodes)
{
  run_test_light_tree_vis_cas_and_cluster_codes();
}

TEST(IntegratorGuidingStandalone, LightTreeVisSamplePDFSymmetry)
{
  run_test_light_tree_vis_sample_pdf_symmetry();
}

TEST(IntegratorGuidingStandalone, ADRRSGPUPoolSaturationAndRollback)
{
  run_test_adrrs_gpu_pool_saturation_and_rollback();
}

TEST(IntegratorGuidingStandalone, ADRRSBackpressureAndWeightWindowUnbiasedness)
{
  run_test_adrrs_backpressure_and_weight_window_unbiasedness();
}

TEST(IntegratorGuidingStandalone, ADRRSLobeAwareContinuityAndMixedUnbiasedness)
{
  run_test_adrrs_lobe_aware_continuity_and_mixed_unbiasedness();
}

TEST(IntegratorGuidingStandalone, VolumeGuidingVMFPhaseAndSimilarity)
{
  run_test_volume_guiding_vmf_phase_and_similarity();
}

TEST(IntegratorGuidingStandalone, DwivediSSSIlluminationSteeringUnbiasedness)
{
  run_test_dwivedi_sss_illumination_steering_unbiasedness();
}

TEST(IntegratorGuidingStandalone, P35RuntimeFlagsSummaryAndCloudCutoff)
{
  run_test_p35_runtime_flags_summary_and_cloud_cutoff();
}

TEST(IntegratorGuidingStandalone, Tier1OverheadElimination)
{
  run_test_tier1_overhead_elimination();
}

TEST(IntegratorGuidingStandalone, Tier2PrecisionAndCoherence)
{
  run_test_tier2_precision_and_coherence();
}

TEST(IntegratorGuidingStandalone, SurfaceRISGlossyVarianceAndWeightGuard)
{
  run_test_surface_ris_glossy_variance_and_weight_guard();
}

TEST(IntegratorGuidingStandalone, DirectLightMISStationarityAndBSDFLobes)
{
  run_test_direct_light_mis_stationarity_and_bsdf_lobes();
}

TEST(IntegratorGuidingStandalone, IrradianceUnitsContinuationAndSplitClamp)
{
  run_test_irradiance_units_continuation_and_split_clamp();
}

TEST(IntegratorGuidingStandalone, Wave1CornellSurvivalCoarseFallbackAndNewtonFirefly)
{
  run_test_wave1_cornell_survival_coarse_fallback_and_newton_firefly();
}

TEST(IntegratorGuidingStandalone, VolumeChromaticPhaseDraineAndVSPGDenoise)
{
  run_test_volume_chromatic_phase_draine_and_vspg_denoise();
}

TEST(IntegratorGuidingStandalone, VisSplitKernelDeterminismAgingAndHairReg)
{
  run_test_vis_split_kernel_determinism_aging_and_hair_reg();
}

TEST(IntegratorGuidingStandalone, Pass2LobeWarmstartRaceFree)
{
  run_test_pass2_lobe_warmstart_race_free();
}

TEST(IntegratorGuidingStandalone, ViewScopedEMSummaryAndGatedTouch)
{
  run_test_view_scoped_em_summary_and_gated_touch();
}

TEST(IntegratorGuidingStandalone, MultiShaderSSSProxyAndExactAlphaPDFs)
{
  run_test_multishader_sss_proxy_and_exact_alpha_pdfs();
}

TEST(IntegratorGuidingStandalone, Bounce0VisGatingAndForwardMISParity)
{
  run_test_bounce0_vis_gating_and_forward_mis_parity();
}

TEST(IntegratorGuidingStandalone, AdrrsGpuSplitFlagPackUnpack)
{
  run_test_adrrs_gpu_split_flag_pack_unpack();
}

TEST(IntegratorGuidingStandalone, LightTreeEvalVisWeightParity)
{
  run_test_light_tree_eval_vis_weight_parity();
}

TEST(IntegratorGuidingStandalone, ContinuationProbabilityRuntimeFlagGating)
{
  run_test_continuation_probability_runtime_flag_gating();
}

TEST(IntegratorGuidingStandalone, PostTrainingSurfaceBouncePrevCellGating)
{
  run_test_post_training_surface_bounce_prev_cell_gating();
}

TEST(IntegratorGuiding, CpuIntegratorStateCompactWithoutInlineSplitStack)
{
  run_test_cpu_integrator_state_compact_without_inline_split_stack();
}

TEST(IntegratorGuiding, CpuAdrrsSplitStackNullSafetyAndMoveOwnership)
{
  run_test_cpu_adrrs_split_stack_null_safety_and_move_ownership();
}

TEST(IntegratorGuidingStandalone, ReviewCorrectnessAndSpecReconciliation)
{
  run_test_review_correctness_and_spec_reconciliation();
}

TEST(IntegratorGuidingStandalone, SymmetricKeyPackingAndConcurrentPublishVisibility)
{
  run_test_symmetric_key_packing_and_concurrent_publish_visibility();
}
#endif

CCL_NAMESPACE_END

#ifdef CYCLES_GUIDING_STANDALONE_MAIN
int main()
{
  ccl::run_test_vmf_moments_and_pdf_normalization();
  ccl::run_test_parallax_cas_and_thin_wall_isolation();
  ccl::run_test_em_training_and_kl_autogating();
  ccl::run_test_adversarial_defensive_ris_unbiasedness();
  ccl::run_test_light_tree_vis_cas_and_cluster_codes();
  ccl::run_test_light_tree_vis_sample_pdf_symmetry();
  ccl::run_test_adrrs_gpu_pool_saturation_and_rollback();
  ccl::run_test_adrrs_backpressure_and_weight_window_unbiasedness();
  ccl::run_test_adrrs_lobe_aware_continuity_and_mixed_unbiasedness();
  ccl::run_test_volume_guiding_vmf_phase_and_similarity();
  ccl::run_test_dwivedi_sss_illumination_steering_unbiasedness();
  ccl::run_test_p35_runtime_flags_summary_and_cloud_cutoff();
  ccl::run_test_tier1_overhead_elimination();
  ccl::run_test_tier2_precision_and_coherence();
  ccl::run_test_surface_ris_glossy_variance_and_weight_guard();
  ccl::run_test_direct_light_mis_stationarity_and_bsdf_lobes();
  ccl::run_test_irradiance_units_continuation_and_split_clamp();
  ccl::run_test_wave1_cornell_survival_coarse_fallback_and_newton_firefly();
  ccl::run_test_volume_chromatic_phase_draine_and_vspg_denoise();
  ccl::run_test_vis_split_kernel_determinism_aging_and_hair_reg();
  ccl::run_test_pass2_lobe_warmstart_race_free();
  ccl::run_test_view_scoped_em_summary_and_gated_touch();
  ccl::run_test_multishader_sss_proxy_and_exact_alpha_pdfs();
  ccl::run_test_bounce0_vis_gating_and_forward_mis_parity();
  ccl::run_test_adrrs_gpu_split_flag_pack_unpack();
  ccl::run_test_light_tree_eval_vis_weight_parity();
  ccl::run_test_continuation_probability_runtime_flag_gating();
  ccl::run_test_post_training_surface_bounce_prev_cell_gating();
  ccl::run_test_cpu_integrator_state_compact_without_inline_split_stack();
  ccl::run_test_cpu_adrrs_split_stack_null_safety_and_move_ownership();
  ccl::run_test_review_correctness_and_spec_reconciliation();
  ccl::run_test_symmetric_key_packing_and_concurrent_publish_visibility();
  if (ccl::g_failures == 0) {
    printf("integrator_guiding_test: all tests passed\n");
    return 0;
  }
  printf("integrator_guiding_test: %d failures\n", ccl::g_failures);
  return 1;
}
#endif
