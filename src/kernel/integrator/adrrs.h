/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* P3.3: Dual-Backend Adjoint-Driven Russian Roulette & Path Splitting (ADRRS)
 * (Vorba & Krivanek 2016)
 *
 * Evaluates a race-free weight window [W_low, W_high] around each camera path's
 * barrier-frozen reference indirect energy (adrrs_ref_energy, locked from
 * GuidingReadCell::irradiance_est at the first non-delta trained surface hit):
 *   - ratio = C_est / ref_E < W_low  : Adjoint Russian Roulette (min survival 0.15)
 *   - ratio in [W_low, W_high]       : Normal 1-path continuation
 *   - ratio > W_high                 : Bounded Path Splitting (up to 4x at bounce 1,
 *                                      2x at bounce 2)
 *
 * Backpressure Unbiasedness:
 *   - CPU embeds a 16-entry L1-resident DFS stack in IntegratorStateCPU drained by
 *     megakernel.h.
 *   - GPU allocates extra main-path slots from next_main_path_index[0] via a loop-free
 *     read-before-write + fetch_add + exact fetch_sub rollback bounded by max_num_paths.
 *   - Any granted split count K in [1, desired] divides throughput by K across all K
 *     independent branches -> 100% strictly unbiased even under complete pool saturation.
 */

#pragma once

#include "kernel/integrator/guiding.h"
#include "kernel/integrator/path_state.h"
#include "kernel/integrator/state_flow.h"
#include "kernel/integrator/state_util.h"

CCL_NAMESPACE_BEGIN

#define ADRRS_WW_CENTER 1.0f
#define ADRRS_WW_LOW 0.25f
#define ADRRS_WW_HIGH 1.80f
#define ADRRS_RR_MIN_SURVIVAL 0.15f
#define ADRRS_RR_CLAMPED_MIN_SURVIVAL_CAP 0.35f
#define ADRRS_MIN_REF_ENERGY 1.0e-3f
#define ADRRS_MIN_REF_SAMPLES 8.0f
#define ADRRS_MIN_SPLIT_SAMPLES 16.0f
#define ADRRS_CONF_SAMPLES_MIN 4.0f
#define ADRRS_CONF_SAMPLES_FULL 32.0f
#define ADRRS_ALPHA_SHARP 0.04f /* GGX alpha (roughness ~ 0.20): below this, cache validity = 0 */
#define ADRRS_ALPHA_ROUGH 0.25f /* GGX alpha (roughness ~ 0.50): above this, cache validity = 1 */
#define ADRRS_MAX_SPLIT_FACTOR 4

struct ADRRSDecision {
  int num_splits;      /* 0 = RR terminated; 1 = normal; 2..4 = split */
  float rr_inv_weight; /* 1 / p_surv on pre-NEE RR survival, else 1.0f */
  bool defer_rr_post_bsdf;
  float post_bsdf_p_tp;
  float post_bsdf_p_adj;
  float post_bsdf_cell_conf;
};

struct ADRRSSurfaceInfo {
  float albedo;
  float rough_weight_frac;
  bool has_sharp_or_trans;
};

/* Independent 32-bit RNG decorrelation for split branch k >= 1.
 * Modifies rng_pixel only (keeping path.sample identical so adaptive sampling
 * Class A/B parity is strictly preserved across all split branches). */
ccl_device_forceinline uint32_t adrrs_branch_rng_pixel(const uint32_t parent_rng_pixel,
                                                       const int branch_idx,
                                                       const int bounce,
                                                       const uint32_t rng_offset)
{
  const uint32_t seed = ((uint32_t)branch_idx * 0x9E3779B9u) ^ ((uint32_t)bounce * 0x85EBCA6Bu) ^
                        (rng_offset * 0xC2B2AE35u) ^ 0xA511E9B3u;
  return hash_hp_seeded_uint(parent_rng_pixel, seed);
}

/* Pack/unpack helpers for decoupled GPU ADRRS splitting.
 * PathRayFlag bits 28..31 carry BRANCH, RAYTRACE, and COUNT (0->2, 1->3, 2->4, 3->1) without
 * colliding with existing PathRayFlag bits 0..27 (including PATH_RAY_EXTINCTION and
 * PATH_RAY_SPECTRAL). PathRayMNEE bits 4..5 carry split_i (0..3) during SHADE_SURFACE* re-entry. */
ccl_device_forceinline uint32_t adrrs_encode_split_count(const int count)
{
  return (count <= 1) ? 3u : (uint32_t)(clamp(count, 2, 4) - 2);
}

ccl_device_forceinline uint32_t adrrs_pack_split_request_flags(const int desired_splits,
                                                               const bool is_raytrace)
{
  return (adrrs_encode_split_count(desired_splits) << PATH_RAY_ADRRS_SPLIT_COUNT_SHIFT) |
         (is_raytrace ? PATH_RAY_ADRRS_SPLIT_RAYTRACE : 0u);
}

ccl_device_forceinline uint32_t adrrs_pack_split_branch_flags(const int actual_splits)
{
  return PATH_RAY_ADRRS_SPLIT_BRANCH |
         (adrrs_encode_split_count(actual_splits) << PATH_RAY_ADRRS_SPLIT_COUNT_SHIFT);
}

ccl_device_forceinline int adrrs_unpack_split_count(const uint32_t path_flag)
{
  const uint32_t code = (path_flag & PATH_RAY_ADRRS_SPLIT_COUNT_MASK) >>
                        PATH_RAY_ADRRS_SPLIT_COUNT_SHIFT;
  return (code == 3u) ? 1 : (int)(code + 2u);
}

ccl_device_forceinline uint8_t adrrs_pack_split_index_mnee(const int split_i)
{
  return (uint8_t)(((uint32_t)(split_i & 3)) << PATH_MNEE_ADRRS_SPLIT_INDEX_SHIFT);
}

ccl_device_forceinline int adrrs_unpack_split_index(const uint8_t path_mnee)
{
  return (int)((path_mnee & PATH_MNEE_ADRRS_SPLIT_INDEX_MASK) >>
               PATH_MNEE_ADRRS_SPLIT_INDEX_SHIFT);
}

/* Deterministic split seed invariant to per-branch rng_pixel mutation so all split branches
 * (parent split_i == 0 and children split_i >= 1) agree on the same stratification permutation
 * without storing split_seed in IntegratorState. */
ccl_device_forceinline uint32_t adrrs_gpu_split_seed(const uint32_t render_pixel_index,
                                                     const uint32_t sample,
                                                     const int bounce,
                                                     const uint32_t rng_offset)
{
  return hash_hp_seeded_uint(render_pixel_index,
                             (sample * 0x27D4EB2Fu) ^ ((uint32_t)bounce * 0x9E3779B9u) ^
                                 (rng_offset * 0x85EBCA6Bu) ^ 0xD1B54A35u);
}

/* Tier 2.2: Exact uniform random permutation of {0..k-1} for k in {1..4}.
 * Preserves exact Uniform[0, 1) marginal distribution for every individual split branch (including
 * branch 0 which feeds guiding training splats) while stratifying all K split branches cleanly. */
ccl_device_forceinline int adrrs_permute_index(const int idx, const int k, const uint32_t seed)
{
  if (k <= 1) {
    return 0;
  }
  if (k == 2) {
    return idx ^ (int)(seed & 1u);
  }
  if (k == 3) {
    const uint32_t p = seed % 6u;
    if (p == 0u) {
      return idx;
    }
    if (p == 1u) {
      return (idx == 0) ? 0 : (3 - idx);
    }
    if (p == 2u) {
      return (idx == 2) ? 2 : (1 - idx);
    }
    if (p == 3u) {
      return (idx == 0) ? 1 : ((idx == 1) ? 2 : 0);
    }
    if (p == 4u) {
      return (idx == 0) ? 2 : (idx - 1);
    }
    return 2 - idx;
  }
  /* k == 4: exact 3-step Fisher-Yates across all 24 permutations. */
  int p[4] = {0, 1, 2, 3};
  uint32_t s = seed;
  {
    const int j = (int)(s & 3u);
    const int tmp = p[0];
    p[0] = p[j];
    p[j] = tmp;
    s = hash_hp_seeded_uint(s, 0x9E3779B9u);
  }
  {
    const int j = 1 + (int)(s % 3u);
    const int tmp = p[1];
    p[1] = p[j];
    p[j] = tmp;
    s = hash_hp_seeded_uint(s, 0x85EBCA6Bu);
  }
  {
    const int j = 2 + (int)(s & 1u);
    const int tmp = p[2];
    p[2] = p[j];
    p[j] = tmp;
  }
  return p[idx & 3];
}

ccl_device_forceinline float adrrs_stratify_1D(const float u,
                                               const int split_i,
                                               const int num_splits,
                                               const uint32_t seed)
{
  if (num_splits <= 1) {
    return u;
  }
  const int stratum = adrrs_permute_index(split_i, num_splits, seed);
  return fminf(((float)stratum + u) / (float)num_splits, 0.99999994f);
}

ccl_device_forceinline float2 adrrs_stratify_2D(const float2 u,
                                                const int split_i,
                                                const int num_splits,
                                                const uint32_t seed)
{
  if (num_splits <= 1) {
    return u;
  }
  if (num_splits == 4) {
    /* Exact 2x2 2D grid stratification across all 4 split branches. */
    const int cell = adrrs_permute_index(split_i, 4, seed);
    return make_float2(fminf(((float)(cell & 1) + u.x) * 0.5f, 0.99999994f),
                       fminf(((float)(cell >> 1) + u.y) * 0.5f, 0.99999994f));
  }
  /* Latin-Hypercube 2D stratification for K in {2, 3}. */
  return make_float2(
      adrrs_stratify_1D(u.x, split_i, num_splits, seed),
      adrrs_stratify_1D(u.y, split_i, num_splits, hash_hp_seeded_uint(seed, 0xC2B2AE35u)));
}

ccl_device_forceinline float3 adrrs_stratify_3D(const float3 u,
                                                const int split_i,
                                                const int num_splits,
                                                const uint32_t seed)
{
  if (num_splits <= 1) {
    return u;
  }
  const float2 xy = adrrs_stratify_2D(make_float2(u.x, u.y), split_i, num_splits, seed);
  const float z = adrrs_stratify_1D(
      u.z, split_i, num_splits, hash_hp_seeded_uint(seed, 0x27D4EB2Fu));
  return make_float3(xy.x, xy.y, z);
}

/* Loop-free, contention-safe bounded atomic main-path pool allocator with exact rollback.
 * Returns number of granted slots in [0, requested] and writes their contiguous base index
 * into *out_base. Provably zero slot overlaps, zero out-of-bounds indices, and exact
 * final counter <= max_paths under arbitrary multi-thread / SIMT contention. */
ccl_device_inline int adrrs_alloc_from_path_pool_atomic(ccl_global int *next_ptr,
                                                        const int max_paths,
                                                        const int requested,
                                                        ccl_private int *out_base)
{
  *out_base = 0;
  if (requested <= 0 || max_paths <= 0) {
    return 0;
  }
  ccl_global uint32_t *u_next = (ccl_global uint32_t *)next_ptr;
  /* Read-before-write fast exit when pool is already full (0 atomic traffic). */
  if (atomic_load_uint32(u_next) >= (uint32_t)max_paths) {
    return 0;
  }

  const uint32_t prev = atomic_fetch_and_add_uint32(u_next, (uint32_t)requested);
  if (prev >= (uint32_t)max_paths) {
#ifdef __KERNEL_GPU__
    atomic_fetch_and_sub_uint32(u_next, (uint32_t)requested);
#else
    atomic_sub_and_fetch_uint32(u_next, (uint32_t)requested);
#endif
    return 0;
  }

  const int avail = max_paths - (int)prev;
  if (avail < requested) {
#ifdef __KERNEL_GPU__
    atomic_fetch_and_sub_uint32(u_next, (uint32_t)(requested - avail));
#else
    atomic_sub_and_fetch_uint32(u_next, (uint32_t)(requested - avail));
#endif
    *out_base = (int)prev;
    return avail;
  }

  *out_base = (int)prev;
  return requested;
}

/* Continuous cache validity in [0, 1] for a microfacet GGX alpha = sqrt(alpha_x * alpha_y).
 * Below ADRRS_ALPHA_SHARP (roughness ~ 0.20), the narrow specular lobe probes a tiny solid angle
 * whose radiance can exceed the hemispherical irradiance cache by orders of magnitude -> 0.
 * Above ADRRS_ALPHA_ROUGH (roughness ~ 0.50), the broad lobe integrates the hemisphere -> 1. */
ccl_device_forceinline float adrrs_alpha_cache_validity(const float alpha)
{
  return saturatef((alpha - ADRRS_ALPHA_SHARP) / (ADRRS_ALPHA_ROUGH - ADRRS_ALPHA_SHARP));
}

/* Continuous confidence ramp in [0, 1] as a cell accumulates samples (avoids hard jump at
 * GUIDING_CELL_FLAG_TRAINED when sample count is still noisy). */
ccl_device_forceinline float adrrs_cell_confidence(const bool cell_trained,
                                                   const float cell_samples)
{
  if (!cell_trained) {
    return 0.0f;
  }
  return saturatef((cell_samples - ADRRS_CONF_SAMPLES_MIN) /
                   (ADRRS_CONF_SAMPLES_FULL - ADRRS_CONF_SAMPLES_MIN));
}

/* Minimum survival floor that respects indirect sample clamping: when indirect clamping is active,
 * overly aggressive RR (e.g. p_surv = 0.15 -> 6.67x boost) pushes surviving high-throughput rays
 * into the clamp ceiling and causes energy loss. Bounding min_surv smoothly by p_tp prevents
 * high-throughput rays from over-amplifying into the clamp while dark low-throughput paths still
 * terminate down to ADRRS_RR_MIN_SURVIVAL. */
ccl_device_forceinline float adrrs_min_survival_floor(const float p_tp, const bool has_indirect_clamp)
{
  if (!has_indirect_clamp) {
    return ADRRS_RR_MIN_SURVIVAL;
  }
  return fmaxf(ADRRS_RR_MIN_SURVIVAL, fminf(p_tp * 0.5f, ADRRS_RR_CLAMPED_MIN_SURVIVAL_CAP));
}

/* Blend standard throughput RR (p_tp) and adjoint irradiance RR (p_adj) by continuous effective
 * confidence eff_conf = cell_conf * lobe_rough in [0, 1]. */
ccl_device_forceinline float adrrs_blend_survival_prob(const float p_tp,
                                                       const float p_adj,
                                                       const float eff_conf)
{
  return clamp(mix(p_tp, p_adj, saturatef(eff_conf)), 0.0f, 1.0f);
}

/* Analyze surface closures for albedo, continuous rough-cache weight fraction, and presence of
 * any sharp specular / clearcoat / transmissive / BSSRDF / backfacing lobe. */
ccl_device_forceinline ADRRSSurfaceInfo adrrs_analyze_surface_closures(
    const ccl_private ShaderData *sd)
{
  ADRRSSurfaceInfo info = {0.0f, 0.0f, false};
  float albedo_sum = 0.0f;
  float total_sw = 0.0f;
  float rough_sw = 0.0f;
  const bool backfacing = (sd->runtime_flag & SR_BACKFACING) != 0;

  for (int i = 0; i < sd->num_closure; ++i) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF_OR_BSSRDF(sc->type) || CLOSURE_IS_BSDF_TRANSPARENT(sc->type) ||
        CLOSURE_IS_RAY_PORTAL(sc->type))
    {
      continue;
    }
    const float sw = sc->sample_weight;
    if (CLOSURE_IS_BSSRDF(sc->type)) {
      total_sw += sw;
      if (sw > 1.0e-6f) {
        info.has_sharp_or_trans = true;
      }
      continue;
    }

    albedo_sum += fabsf(average(sc->weight));
    total_sw += sw;

    const bool is_trans = backfacing || CLOSURE_IS_BSDF_TRANSMISSION(sc->type) ||
                          CLOSURE_IS_GLASS(sc->type);
    float validity = 0.0f;
    if (!is_trans) {
      if (CLOSURE_IS_BSDF_DIFFUSE(sc->type)) {
        validity = 1.0f;
      }
      else {
        const float r2 = bsdf_get_specular_roughness_squared(sc);
        const float alpha = sqrtf(fmaxf(r2, 0.0f));
        validity = adrrs_alpha_cache_validity(alpha);
      }
    }
    rough_sw += sw * validity;
    if (validity < 0.99f && sw > 1.0e-6f) {
      info.has_sharp_or_trans = true;
    }
  }

  info.albedo = clamp(albedo_sum, 0.0f, 1.0f);
  info.rough_weight_frac = (total_sw > 1.0e-8f) ? saturatef(rough_sw / total_sw) : 0.0f;
  if (backfacing) {
    info.has_sharp_or_trans = true;
  }
  return info;
}

/* Estimate scalar BSDF reflectance albedo in [0, 1] for non-transparent closures. */
ccl_device_forceinline float adrrs_surface_albedo_estimate(const ccl_private ShaderData *sd)
{
  return adrrs_analyze_surface_closures(sd).albedo;
}

/* Pure weight-window evaluator (also callable directly from standalone unit tests). */
ccl_device_forceinline ADRRSDecision adrrs_decide_from_ratio(const float ratio,
                                                             const int bounce,
                                                             const int min_bounce,
                                                             const bool allow_split,
                                                             const float rand_u)
{
  ADRRSDecision out = {1, 1.0f, false, 1.0f, 1.0f, 0.0f};
  if (bounce <= 0) {
    return out;
  }

  if (ratio < ADRRS_WW_LOW) {
    /* Match Cycles' path_state_continuation_probability() convention (bounce > min_bounce,
     * where default min_bounce == 1) and perceptual sqrt() survival curve so bounce >= 2
     * mid-tone indirect paths do not suffer 4x-10x Oklab variance spikes while dark dead-end
     * paths still terminate aggressively pre-NEE. */
    if (bounce > min_bounce) {
      const float p_surv = clamp(
          sqrtf(fmaxf(ratio / ADRRS_WW_CENTER, 0.0f)), ADRRS_RR_MIN_SURVIVAL, 1.0f);
      if (rand_u >= p_surv) {
        out.num_splits = 0;
        out.rr_inv_weight = 0.0f;
      }
      else {
        out.num_splits = 1;
        out.rr_inv_weight = 1.0f / p_surv;
      }
    }
    return out;
  }

  if (allow_split && ratio > ADRRS_WW_HIGH) {
    const int depth_cap = (bounce == 1) ? ADRRS_MAX_SPLIT_FACTOR : 2;
    const int desired = (int)floorf(ratio / ADRRS_WW_CENTER + 0.5f);
    out.num_splits = clamp(desired, 2, depth_cap);
    out.rr_inv_weight = 1.0f;
  }

  return out;
}

#if defined(__KERNEL_GUIDING__)
ccl_device_noinline ADRRSDecision adrrs_evaluate_surface_continuation_impl(
    KernelGlobals kg,
    IntegratorState state,
    const ccl_private ShaderData *sd,
    const ccl_private RNGState *rng_state,
    const uint32_t entry_path_flag)
{
  ADRRSDecision out = {1, 1.0f, false, 1.0f, 1.0f, 0.0f};

  /* Retain entry PATH_RAY_SUBSURFACE because shade_surface.h clears it from state->path.flag
   * when calling subsurface_shader_data_setup() before Stage-1 ADRRS evaluation. */
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag) |
                             (entry_path_flag & PATH_RAY_SUBSURFACE);
  if (path_flag & PATH_RAY_SHADOW_CATCHER_PASS) {
    return out;
  }

#  ifdef __VOLUME__
  /* Mirror path_state_continuation_probability(): when inside a volume or world atmosphere,
   * intersect_closest already ran standard throughput RR — never double-RR. */
  const bool in_volume = (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) ?
                             (INTEGRATOR_STATE_ARRAY(state, volume_stack, 0, shader) !=
                              SHADER_NONE) :
                             false;
  if (in_volume) {
    return out;
  }
#  endif

  const int bounce = INTEGRATOR_STATE(state, path, bounce);
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
  const float avg_tp = average(fabs(throughput));
  const bool has_non_delta_bsdf = (sd->runtime_flag & SR_BSDF_HAS_EVAL) != 0;
  const ADRRSSurfaceInfo surf = has_non_delta_bsdf ? adrrs_analyze_surface_closures(sd) :
                                                     ADRRSSurfaceInfo{0.0f, 0.0f, true};

  float ref_E = INTEGRATOR_STATE(state, guiding, adrrs_ref_energy);
  const uint32_t handle = INTEGRATOR_STATE(state, guiding, current_cell_idx);

  bool cell_trained = false;
  float cell_irr = 0.0f;
  float cell_irr_ind = 0.0f;
  float cell_samples = 0.0f;
  if (handle != GUIDING_CELL_INVALID) {
    const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
    if (fine_idx < kernel_data.integrator.guiding_fine_capacity) {
      const ccl_global GuidingReadCell *cell = &kernel_data_array(guiding_cells_read)[fine_idx];
      if ((cell->flags & GUIDING_CELL_FLAG_TRAINED) != 0u) {
        cell_trained = true;
        cell_irr = fmaxf(cell->irradiance_est, 0.0f);
        cell_irr_ind = fmaxf(cell->indirect_irradiance_est, 0.0f);
        cell_samples = cell->sample_count;
      }
    }
  }

  /* Defer locking reference energy past sharp specular/glass primary hits until the first
   * confident rough/diffuse hit along the path. Globally flat scenes disable GUIDING_RUNTIME_ADRRS
   * at the scene level once >85% of surface cells auto-gate off. */
  if (ref_E <= 0.0f) {
    if (cell_trained && cell_samples >= ADRRS_MIN_REF_SAMPLES && has_non_delta_bsdf &&
        surf.albedo > 1.0e-4f && surf.rough_weight_frac >= 0.5f)
    {
      const float C_est = avg_tp * fmaxf(surf.albedo, 0.04f) * cell_irr;
      INTEGRATOR_STATE_WRITE(state, guiding, adrrs_ref_energy) = fmaxf(C_est,
                                                                       ADRRS_MIN_REF_ENERGY);
    }
    return out;
  }

  /* Never split or RR primary camera bounce. */
  if (bounce <= 0) {
    return out;
  }

  /* Mirror path_state_continuation_probability(): intersect_closest does not defer RR on
   * PATH_RAY_TRANSPARENT vertices, so skip ADRRS RR/splitting here to never double-RR. */
  if (path_flag & PATH_RAY_TRANSPARENT) {
    return out;
  }

  const float unguided_scale = fmaxf(INTEGRATOR_STATE(state, path, unguided_throughput), 1.0e-4f);
  const float max_tp = reduce_max(fabs(throughput));
  const float p_tp = (max_tp > 0.0f) ?
                         fmaxf(min(sqrtf(max_tp) * sqrtf(unguided_scale), 1.0f), 1.0e-6f) :
                         0.0f;
  const float cell_conf = adrrs_cell_confidence(cell_trained, cell_samples);
  const bool do_rr_bounce = (bounce > kernel_data.integrator.min_bounce);

  /* Untrained cell or pure delta surface while ADRRS deferred intersect_closest RR:
   * fall back cleanly to standard Cycles throughput RR. */
  if (!cell_trained || !has_non_delta_bsdf) {
    if (do_rr_bounce && p_tp < 1.0f) {
      const float u_rr = path_state_rng_1D(kg, rng_state, PRNG_SURFACE_ADRRS);
      if (p_tp <= 0.0f || u_rr >= p_tp) {
        out.num_splits = 0;
        out.rr_inv_weight = 0.0f;
      }
      else {
        out.num_splits = 1;
        out.rr_inv_weight = 1.0f / p_tp;
      }
    }
    return out;
  }

  const float eff_albedo = fmaxf(surf.albedo, 0.04f);
  /* Pre-NEE RR terminates both direct and indirect at this vertex -> use total irradiance. */
  const float C_est = avg_tp * eff_albedo * cell_irr;
  const float ratio = C_est / ref_E;
  /* Stage 2 post-NEE splitting only splits the indirect continuation (NEE already evaluated
   * direct light once at Stage 1) -> evaluate split gain against indirect irradiance only. */
  const float C_ind = avg_tp * eff_albedo * cell_irr_ind;
  const float split_ratio = C_ind / ref_E;

  const bool has_indirect_clamp = (kernel_data.integrator.sample_clamp_indirect < FLT_MAX);
  const float min_surv = adrrs_min_survival_floor(p_tp, has_indirect_clamp);
  const float p_adj = (ratio < ADRRS_WW_LOW) ?
                          clamp(sqrtf(fmaxf(ratio / ADRRS_WW_CENTER, 0.0f)), min_surv, 1.0f) :
                          1.0f;

  /* Only split on predominantly rough cells when runtime splitting is enabled and the post-NEE
   * indirect continuation genuinely exceeds WW_HIGH. */
  const bool allow_split =
      ((kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_ADRRS_SPLIT) != 0) &&
      !kernel_data.integrator.has_shadow_catcher &&
      !(sd->runtime_flag & (SR_BSSRDF | SR_RAY_PORTAL | SR_TRANSPARENT)) &&
      !(path_flag & (PATH_RAY_SUBSURFACE | PATH_RAY_TERMINATE_AFTER_TRANSPARENT |
                     PATH_RAY_TERMINATE_ON_NEXT_SURFACE)) &&
      (surf.rough_weight_frac >= 0.5f) && (bounce <= 2) &&
      (bounce + 1 < kernel_data.integrator.max_bounce) &&
      (cell_samples >= ADRRS_MIN_SPLIT_SAMPLES);

  const float split_thresh = (bounce == 1) ? ADRRS_WW_HIGH : (ADRRS_WW_HIGH * 1.5f);
  if (allow_split && split_ratio > split_thresh) {
    const int depth_cap = (bounce == 1) ? ADRRS_MAX_SPLIT_FACTOR : 2;
    const int desired = (int)floorf(split_ratio / ADRRS_WW_CENTER + 0.5f);
    out.num_splits = clamp(desired, 2, depth_cap);
    out.rr_inv_weight = 1.0f;
    return out;
  }

  if (!do_rr_bounce) {
    return out;
  }

  /* Mixed-lobe or sharp/transmissive vertex: defer RR until after BSDF sampling so we know
   * which exact lobe was chosen (clearcoat/specular/transmission stays on standard throughput RR,
   * while diffuse/rough branches get full continuous Adjoint RR). */
  if (surf.has_sharp_or_trans) {
    out.defer_rr_post_bsdf = true;
    out.post_bsdf_p_tp = p_tp;
    out.post_bsdf_p_adj = p_adj;
    out.post_bsdf_cell_conf = cell_conf;
    return out;
  }

  /* Purely rough/diffuse cache-safe vertex: evaluate continuous pre-NEE RR before guiding/NEE. */
  const float p_surv = adrrs_blend_survival_prob(p_tp, p_adj, cell_conf);
  if (p_surv < 1.0f) {
    const float u_rr = path_state_rng_1D(kg, rng_state, PRNG_SURFACE_ADRRS);
    if (p_surv <= 0.0f || u_rr >= p_surv) {
      out.num_splits = 0;
      out.rr_inv_weight = 0.0f;
    }
    else {
      out.num_splits = 1;
      out.rr_inv_weight = 1.0f / p_surv;
    }
  }

  return out;
}
#endif

/* Stage 1 (Pre-NEE): Lock adrrs_ref_energy on the first confident rough/diffuse hit along the
 * path, evaluate pre-NEE Adjoint RR on purely rough/cache-safe vertices, defer lobe-aware RR to
 * post-BSDF whenever sharp/clearcoat/transmissive lobes are present, and compute desired split
 * count for Stage 2. Fast-path inline check keeps the cold body out of integrate_surface()'s
 * GPU register frame whenever ADRRS is inactive or auto-gated off. */
ccl_device_forceinline ADRRSDecision adrrs_evaluate_surface_continuation(
    KernelGlobals kg,
    IntegratorState state,
    const ccl_private ShaderData *sd,
    const ccl_private RNGState *rng_state,
    const uint32_t entry_path_flag = 0u)
{
  ADRRSDecision out = {1, 1.0f, false, 1.0f, 1.0f, 0.0f};
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.use_guiding || !kernel_data.integrator.use_guiding_adrrs ||
      (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_ADRRS) == 0)
  {
    return out;
  }
  return adrrs_evaluate_surface_continuation_impl(kg, state, sd, rng_state, entry_path_flag);
#else
  (void)kg;
  (void)state;
  (void)sd;
  (void)rng_state;
  (void)entry_path_flag;
  return out;
#endif
}

/* Stage 2b (Post-BSDF RR for mixed/sharp/transmissive vertices): given the exact sampled lobe
 * label and microfacet alpha, compute continuous survival probability and Russian-roulette the
 * indirect continuation branch (leaving NEE untouched and strictly unbiased). */
ccl_device_inline int adrrs_apply_post_bsdf_rr(KernelGlobals kg,
                                               IntegratorState state,
                                               const ccl_private ShaderData *sd,
                                               const ccl_private RNGState *rng_state,
                                               const ccl_private ADRRSDecision *adrrs,
                                               const int branch_label,
                                               const float sampled_alpha)
{
#if defined(__KERNEL_GUIDING__)
  if (!adrrs->defer_rr_post_bsdf || branch_label == LABEL_NONE ||
      (branch_label & (LABEL_TRANSPARENT | LABEL_SUBSURFACE_SCATTER)))
  {
    return branch_label;
  }

  float lobe_rough = 0.0f;
  if (!(branch_label & (LABEL_TRANSMIT | LABEL_SINGULAR)) &&
      !(sd->runtime_flag & SR_BACKFACING))
  {
    if (branch_label & LABEL_DIFFUSE) {
      lobe_rough = 1.0f;
    }
    else {
      lobe_rough = adrrs_alpha_cache_validity(sampled_alpha);
    }
  }

  const float p_surv = adrrs_blend_survival_prob(
      adrrs->post_bsdf_p_tp, adrrs->post_bsdf_p_adj, adrrs->post_bsdf_cell_conf * lobe_rough);
  if (p_surv < 1.0f) {
    const float u_rr = path_state_rng_1D(kg, rng_state, PRNG_SURFACE_ADRRS);
    if (p_surv <= 0.0f || u_rr >= p_surv) {
      return LABEL_NONE;
    }
    const float inv_p = 1.0f / p_surv;
    INTEGRATOR_STATE_WRITE(state, path, throughput) *= inv_p;
    if (kernel_data.integrator.train_guiding) {
      INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) *= inv_p;
    }
  }
#else
  (void)kg;
  (void)state;
  (void)sd;
  (void)rng_state;
  (void)adrrs;
  (void)sampled_alpha;
#endif
  return branch_label;
}

#if defined(__KERNEL_GPU__) && defined(__KERNEL_GUIDING__)

ccl_device void integrator_adrrs_split(KernelGlobals kg, IntegratorState state)
{
  const uint32_t flag = INTEGRATOR_STATE(state, path, flag);
  const int desired_splits = adrrs_unpack_split_count(flag);
  const DeviceKernel return_kernel = (flag & PATH_RAY_ADRRS_SPLIT_RAYTRACE) ?
                                         DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE :
                                         DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE;
  const uint32_t max_sort_keys = max(kernel_data.max_sort_keys, 1u);
  const uint32_t raw_eff_key = INTEGRATOR_STATE(state, path, shader_sort_key) % max_sort_keys;

  int gpu_split_base = 0;
  const int granted = adrrs_alloc_from_path_pool_atomic(
      &kernel_integrator_state.next_main_path_index[0],
      kernel_integrator_state.max_num_paths,
      max(desired_splits - 1, 0),
      &gpu_split_base);
  const int actual_splits = 1 + granted;

  if (actual_splits > 1) {
    const float inv_splits = 1.0f / (float)actual_splits;
    INTEGRATOR_STATE_WRITE(state, path, throughput) *= inv_splits;
    INTEGRATOR_STATE_WRITE(state, path, split_clamp_scale) *= inv_splits;
#  ifdef __DENOISING_FEATURES__
    if (flag & PATH_RAY_DENOISING_FEATURES) {
      const Spectrum dft = INTEGRATOR_STATE(state, path, denoising_feature_throughput);
      INTEGRATOR_STATE_WRITE(state, path, denoising_feature_throughput) = dft * inv_splits;
    }
#  endif
  }

  const uint32_t base_flag = flag & ~PATH_RAY_ADRRS_SPLIT_MASK;
#  ifdef __MNEE__
  const uint8_t base_mnee = INTEGRATOR_STATE(state, path, mnee) &
                            (uint8_t)~PATH_MNEE_ADRRS_SPLIT_INDEX_MASK;
#  else
  const uint8_t base_mnee = 0u;
#  endif
  const uint32_t parent_rng_pixel = INTEGRATOR_STATE(state, path, rng_pixel);
  const int parent_bounce = INTEGRATOR_STATE(state, path, bounce);
  const uint32_t parent_rng_offset = INTEGRATOR_STATE(state, path, rng_offset);
  const uint32_t branch_flag = base_flag | adrrs_pack_split_branch_flags(actual_splits);

  for (int split_i = 1; split_i < actual_splits; ++split_i) {
    const IntegratorState child = gpu_split_base + (split_i - 1);
    integrator_state_copy_only(kg, child, state);
    INTEGRATOR_STATE_WRITE(child, path, rng_pixel) = adrrs_branch_rng_pixel(
        parent_rng_pixel, split_i, parent_bounce, parent_rng_offset);
    INTEGRATOR_STATE_WRITE(child, path, flag) = branch_flag;
    uint8_t child_mnee = base_mnee | adrrs_pack_split_index_mnee(split_i);
#  ifdef __MNEE__
    child_mnee &= (uint8_t)~PATH_MNEE_SAMPLED;
#  endif
    INTEGRATOR_STATE_WRITE(child, path, mnee) = child_mnee;
    integrator_path_init_sorted_raw_key(child, return_kernel, raw_eff_key);
  }

  INTEGRATOR_STATE_WRITE(state, path, flag) = branch_flag;
  INTEGRATOR_STATE_WRITE(state, path, mnee) = base_mnee | adrrs_pack_split_index_mnee(0);
  integrator_path_next_sorted_raw_key(
      state, DEVICE_KERNEL_INTEGRATOR_ADRRS_SPLIT, return_kernel, raw_eff_key);
}

#endif /* __KERNEL_GPU__ && __KERNEL_GUIDING__ */

#ifndef __KERNEL_GPU__

ccl_device_inline void adrrs_snapshot_cpu_state(KernelGlobals kg,
                                                const IntegratorStateCPU *state,
                                                IntegratorSplitBranchCPU *dst)
{
  dst->render_pixel_index = state->path.render_pixel_index;
  dst->sample = state->path.sample;
  dst->bounce = state->path.bounce;
  dst->transparent_bounce = state->path.transparent_bounce;
  dst->diffuse_bounce = state->path.diffuse_bounce;
  dst->glossy_bounce = state->path.glossy_bounce;
  dst->transmission_bounce = state->path.transmission_bounce;
  dst->volume_bounce = state->path.volume_bounce;
  dst->volume_bounds_bounce = state->path.volume_bounds_bounce;
  dst->portal_bounce = state->path.portal_bounce;
  dst->queued_kernel = state->path.queued_kernel;
  dst->rng_pixel = state->path.rng_pixel;
  dst->rng_offset = state->path.rng_offset;
  dst->visibility = state->path.visibility;
  dst->flag = state->path.flag;
  dst->mnee = state->path.mnee;
  dst->optical_depth = state->path.optical_depth;
  dst->mis_ray_pdf = state->path.mis_ray_pdf;
  dst->mis_ray_receiver_light_set = state->path.mis_ray_receiver_light_set;
  dst->mis_origin_n = state->path.mis_origin_n;
  dst->min_ray_pdf = state->path.min_ray_pdf;
  dst->continuation_probability = state->path.continuation_probability;
  dst->throughput = state->path.throughput;
  dst->unguided_throughput = state->path.unguided_throughput;
  dst->split_clamp_scale = state->path.split_clamp_scale;
  dst->pass_diffuse_weight = state->path.pass_diffuse_weight;
  dst->pass_glossy_weight = state->path.pass_glossy_weight;
  dst->denoising_feature_throughput = state->path.denoising_feature_throughput;

  dst->ray_P = state->ray.P;
  dst->ray_D = state->ray.D;
  dst->ray_tmin = state->ray.tmin;
  dst->ray_tmax = state->ray.tmax;
  dst->ray_dP = state->ray.dP;
  dst->ray_dD = state->ray.dD;
  dst->ray_time = state->ray.time;
  dst->ray_previous_dt = state->ray.previous_dt;

  dst->isect_prim = state->isect.prim;
  dst->isect_object = state->isect.object;
  dst->isect_instance = state->isect.instance;
  dst->isect_type = state->isect.type;
  dst->isect_inst_idx = state->isect.inst_idx;
  dst->isect_inst_entries = state->isect.inst_entries;

  dst->guiding_current_cell_idx = state->guiding.current_cell_idx;
  dst->guiding_prev_cell_idx = state->guiding.prev_cell_idx;
  if (kernel_data.integrator.train_guiding) {
    dst->guiding_prev_wi_oct = state->guiding.prev_wi_oct;
    dst->guiding_prev_hit_dist = state->guiding.prev_hit_dist;
    dst->guiding_prev_trans_over_pdf = state->guiding.prev_trans_over_pdf;
    dst->guiding_prev_unguided_pdf = state->guiding.prev_unguided_pdf;
    dst->guiding_prev_guided_pdf = state->guiding.prev_guided_pdf;
  }
  dst->guiding_adrrs_ref_energy = state->guiding.adrrs_ref_energy;

  dst->shadow_link_last_isect_prim = state->shadow_link.last_isect_prim;
  dst->shadow_link_last_isect_object = state->shadow_link.last_isect_object;

  int vcount = 0;
#  ifdef __VOLUME__
  if (kernel_data.kernel_features & KERNEL_FEATURE_VOLUME) {
    int shader;
    do {
      shader = state->volume_stack[vcount].shader;
      dst->volume_stack_object[vcount] = state->volume_stack[vcount].object;
      dst->volume_stack_shader[vcount] = shader;
      ++vcount;
    } while (shader != SHADER_NONE && vcount < MAX_VOLUME_STACK_SIZE);
  }
#  else
  (void)kg;
#  endif
  dst->volume_stack_count = vcount;
}

ccl_device_inline void adrrs_restore_cpu_state(KernelGlobals kg,
                                               IntegratorStateCPU *state,
                                               const IntegratorSplitBranchCPU *src)
{
  state->path.render_pixel_index = src->render_pixel_index;
  state->path.sample = src->sample;
  state->path.bounce = src->bounce;
  state->path.transparent_bounce = src->transparent_bounce;
  state->path.diffuse_bounce = src->diffuse_bounce;
  state->path.glossy_bounce = src->glossy_bounce;
  state->path.transmission_bounce = src->transmission_bounce;
  state->path.volume_bounce = src->volume_bounce;
  state->path.volume_bounds_bounce = src->volume_bounds_bounce;
  state->path.portal_bounce = src->portal_bounce;
  state->path.queued_kernel = src->queued_kernel;
  state->path.rng_pixel = src->rng_pixel;
  state->path.rng_offset = src->rng_offset;
  state->path.visibility = src->visibility;
  state->path.flag = src->flag;
  state->path.mnee = src->mnee;
  state->path.optical_depth = src->optical_depth;
  state->path.mis_ray_pdf = src->mis_ray_pdf;
  state->path.mis_ray_receiver_light_set = src->mis_ray_receiver_light_set;
  state->path.mis_origin_n = src->mis_origin_n;
  state->path.min_ray_pdf = src->min_ray_pdf;
  state->path.continuation_probability = src->continuation_probability;
  state->path.throughput = src->throughput;
  state->path.unguided_throughput = src->unguided_throughput;
  state->path.split_clamp_scale = src->split_clamp_scale;
  state->path.pass_diffuse_weight = src->pass_diffuse_weight;
  state->path.pass_glossy_weight = src->pass_glossy_weight;
  state->path.denoising_feature_throughput = src->denoising_feature_throughput;

  state->ray.P = src->ray_P;
  state->ray.D = src->ray_D;
  state->ray.tmin = src->ray_tmin;
  state->ray.tmax = src->ray_tmax;
  state->ray.dP = src->ray_dP;
  state->ray.dD = src->ray_dD;
  state->ray.time = src->ray_time;
  state->ray.previous_dt = src->ray_previous_dt;

  state->isect.prim = src->isect_prim;
  state->isect.object = src->isect_object;
  state->isect.instance = src->isect_instance;
  state->isect.type = src->isect_type;
  state->isect.inst_idx = src->isect_inst_idx;
  state->isect.inst_entries = src->isect_inst_entries;

  state->guiding.current_cell_idx = src->guiding_current_cell_idx;
  state->guiding.prev_cell_idx = src->guiding_prev_cell_idx;
  if (kernel_data.integrator.train_guiding) {
    state->guiding.prev_wi_oct = src->guiding_prev_wi_oct;
    state->guiding.prev_hit_dist = src->guiding_prev_hit_dist;
    state->guiding.prev_trans_over_pdf = src->guiding_prev_trans_over_pdf;
    state->guiding.prev_unguided_pdf = src->guiding_prev_unguided_pdf;
    state->guiding.prev_guided_pdf = src->guiding_prev_guided_pdf;
  }
  state->guiding.adrrs_ref_energy = src->guiding_adrrs_ref_energy;

  state->shadow_link.last_isect_prim = src->shadow_link_last_isect_prim;
  state->shadow_link.last_isect_object = src->shadow_link_last_isect_object;

  (void)kg;
#  ifdef __VOLUME__
  if (src->volume_stack_count > 0) {
    for (int i = 0; i < src->volume_stack_count; ++i) {
      state->volume_stack[i].object = src->volume_stack_object[i];
      state->volume_stack[i].shader = src->volume_stack_shader[i];
    }
  }
#  endif
}

ccl_device_inline int adrrs_cpu_split_stack_avail(KernelGlobals kg)
{
  return (kg->adrrs_split_stack != nullptr) ?
             max(ADRRS_CPU_SPLIT_STACK_SIZE - kg->adrrs_split_stack_top, 0) :
             0;
}

ccl_device_inline void adrrs_pop_cpu_split_branch(KernelGlobals kg, IntegratorStateCPU *state)
{
  kernel_assert(kg->adrrs_split_stack != nullptr && kg->adrrs_split_stack_top > 0);
  const IntegratorSplitBranchCPU *branch = &kg->adrrs_split_stack[--kg->adrrs_split_stack_top];
  adrrs_restore_cpu_state(kg, state, branch);
  INTEGRATOR_STATE_WRITE(&state->shadow, shadow_path, queued_kernel) = 0;
  INTEGRATOR_STATE_WRITE(&state->ao, shadow_path, queued_kernel) = 0;
}

#endif /* !__KERNEL_GPU__ */

CCL_NAMESPACE_END
