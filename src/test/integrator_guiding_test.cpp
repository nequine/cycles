/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Standalone verification suite for Cross-Platform 2-Tier Spatial-Hash vMF Path Guiding (P3.1). */

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <unordered_set>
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
#include "kernel/integrator/guiding.h"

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
  base_kg.data.integrator.use_guiding = 1;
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
      &kg, h_pos, query_P, c_pos, make_float3(0.0f, 0.0f, 1.0f), 2.1885f, 1.0f, 1.0f, &dist));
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
  base_kg.data.integrator.use_guiding = 1;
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
      const float p_g0 = guiding_vmf_pdf(bad_guide_dir, 256.0f, w0) * non_sing_prob;
      const float q0 = (1.0f - alpha) * p_bsdf0 + alpha * p_g0;
      const float f0_bsdf = w0.z * M_1_PI_F;
      const float phat0 = f0_bsdf * ((1.0f - alpha) * M_1_2PI_F +
                                     alpha * guiding_vmf_pdf(bad_guide_dir, 256.0f, w0));
      const float rw0 = (q0 > 1.0e-12f && p_bsdf0 > 0.0f) ? ((1.0f - alpha) * phat0 / q0) : 0.0f;

      /* Candidate 1: adversarial high-kappa guiding lobe (points away from peak!). */
      const float3 w1 = guiding_vmf_sample(bad_guide_dir, 256.0f, make_float2(u01(rng), u01(rng)));
      const float p_bsdf1 = (w1.z > 0.0f) ? (non_sing_prob * (w1.z * M_1_PI_F)) : 0.0f;
      const float p_g1 = guiding_vmf_pdf(bad_guide_dir, 256.0f, w1) * non_sing_prob;
      const float q1 = (1.0f - alpha) * p_bsdf1 + alpha * p_g1;
      const float f1_bsdf = fmaxf(w1.z, 0.0f) * M_1_PI_F;
      const float phat1 = f1_bsdf * ((1.0f - alpha) * M_1_2PI_F +
                                     alpha * guiding_vmf_pdf(bad_guide_dir, 256.0f, w1));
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
#endif

CCL_NAMESPACE_END

#ifdef CYCLES_GUIDING_STANDALONE_MAIN
int main()
{
  ccl::run_test_vmf_moments_and_pdf_normalization();
  ccl::run_test_parallax_cas_and_thin_wall_isolation();
  ccl::run_test_em_training_and_kl_autogating();
  ccl::run_test_adversarial_defensive_ris_unbiasedness();
  if (ccl::g_failures == 0) {
    printf("integrator_guiding_test: all tests passed\n");
    return 0;
  }
  printf("integrator_guiding_test: %d failures\n", ccl::g_failures);
  return 1;
}
#endif
