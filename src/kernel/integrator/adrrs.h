/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* P3.3: Dual-Backend Adjoint-Driven Russian Roulette & Path Splitting (ADRRS)
 * (Vorba & Krivanek 2016)
 *
 * Evaluates a race-free weight window [W_low, W_high] around each camera path's
 * barrier-frozen reference indirect energy (adrrs_ref_energy, locked from
 * GuidingReadCell::irradiance_est at the first non-delta trained surface hit):
 *   - ratio = C_est / ref_E < W_low  : Adjoint Russian Roulette (min survival 0.05)
 *   - ratio in [W_low, W_high]       : Normal 1-path continuation
 *   - ratio > W_high                 : Bounded Path Splitting (up to 8x at bounce 1,
 *                                      4x at bounce 2, 2x at bounce 3)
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
#define ADRRS_MIN_REF_ENERGY 1.0e-3f
#define ADRRS_MIN_SPLIT_SAMPLES 16.0f
#define ADRRS_MAX_SPLIT_FACTOR 4

struct ADRRSDecision {
  int num_splits;      /* 0 = RR terminated; 1 = normal; 2..8 = split */
  float rr_inv_weight; /* 1 / p_surv on RR survival, else 1.0f */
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

/* Estimate scalar BSDF reflectance albedo in [0, 1] for non-transparent closures. */
ccl_device_forceinline float adrrs_surface_albedo_estimate(const ccl_private ShaderData *sd)
{
  float albedo_sum = 0.0f;
  for (int i = 0; i < sd->num_closure; ++i) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (CLOSURE_IS_BSDF(sc->type) && !CLOSURE_IS_BSDF_TRANSPARENT(sc->type)) {
      albedo_sum += fabsf(average(sc->weight));
    }
  }
  return clamp(albedo_sum, 0.0f, 1.0f);
}

/* Pure weight-window evaluator (also callable directly from standalone unit tests). */
ccl_device_forceinline ADRRSDecision adrrs_decide_from_ratio(const float ratio,
                                                             const int bounce,
                                                             const int min_bounce,
                                                             const bool allow_split,
                                                             const float rand_u)
{
  ADRRSDecision out = {1, 1.0f};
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

/* Stage 1 (Pre-NEE): Lock adrrs_ref_energy on first trained non-delta hit and evaluate Adjoint
 * Russian Roulette BEFORE vMF product guiding and NEE shadow rays so low-contribution paths
 * terminate cheaply. Also computes desired continuation split count for Stage 2 (Post-NEE). */
ccl_device_inline ADRRSDecision adrrs_evaluate_surface_continuation(
    KernelGlobals kg,
    IntegratorState state,
    const ccl_private ShaderData *sd,
    const ccl_private RNGState *rng_state)
{
  ADRRSDecision out = {1, 1.0f};
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.use_guiding)
  {
    return out;
  }

  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  if (path_flag & PATH_RAY_SHADOW_CATCHER_PASS) {
    return out;
  }

  const int bounce = INTEGRATOR_STATE(state, path, bounce);
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
  const float avg_tp = average(fabs(throughput));
  const bool has_non_delta_bsdf = (sd->runtime_flag & SR_BSDF_HAS_EVAL) != 0;
  const float albedo = has_non_delta_bsdf ? adrrs_surface_albedo_estimate(sd) : 0.0f;

  float ref_E = INTEGRATOR_STATE(state, guiding, adrrs_ref_energy);
  const uint32_t handle = INTEGRATOR_STATE(state, guiding, current_cell_idx);

  bool cell_trained = false;
  bool cell_gated_off = false;
  float cell_irr = 0.0f;
  float cell_samples = 0.0f;
  if (handle != GUIDING_CELL_INVALID) {
    const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
    if (fine_idx < kernel_data.integrator.guiding_fine_capacity) {
      const ccl_global GuidingReadCell *cell = &kernel_data_array(guiding_cells_read)[fine_idx];
      if ((cell->flags & GUIDING_CELL_FLAG_TRAINED) != 0u) {
        cell_trained = true;
        cell_gated_off = (cell->flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u;
        cell_irr = fmaxf(cell->irradiance_est, 0.0f);
        cell_samples = cell->sample_count;
      }
    }
  }

  /* Lock reference energy on the first non-delta trained surface hit along the path. */
  if (ref_E <= 0.0f) {
    if (cell_trained && has_non_delta_bsdf && albedo > 1.0e-4f) {
      const float C_est = avg_tp * fmaxf(albedo, 0.10f) * cell_irr;
      INTEGRATOR_STATE_WRITE(state, guiding, adrrs_ref_energy) = fmaxf(C_est,
                                                                       ADRRS_MIN_REF_ENERGY);
    }
    return out;
  }

  /* Never split or RR primary camera bounce. */
  if (bounce <= 0) {
    return out;
  }

  /* If current hit landed on an untrained/invalid cell or pure delta surface while ADRRS
   * deferred intersect_closest RR, fall back cleanly to standard Cycles throughput RR. */
  if (!cell_trained || !has_non_delta_bsdf) {
    if (bounce > kernel_data.integrator.min_bounce) {
      const float unguided_scale = INTEGRATOR_STATE(state, path, unguided_throughput);
      const float p_surv = min(sqrtf(reduce_max(fabs(throughput * unguided_scale))), 1.0f);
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
    }
    return out;
  }

  const float C_est = avg_tp * fmaxf(albedo, 0.10f) * cell_irr;
  const float ratio = C_est / ref_E;

  /* Only split in cells with active directional contrast (never in uniform/KL-gated cells)
   * and at bounces 1..2 (up to 4x at bounce 1, 2x at bounce 2). */
  const bool allow_split =
      !cell_gated_off && !kernel_data.integrator.has_shadow_catcher &&
      !(sd->runtime_flag & (SR_BSSRDF | SR_RAY_PORTAL | SR_TRANSPARENT)) &&
      !(path_flag & (PATH_RAY_TERMINATE_AFTER_TRANSPARENT | PATH_RAY_TERMINATE_ON_NEXT_SURFACE)) &&
      (bounce <= 2) && (bounce + 1 < kernel_data.integrator.max_bounce) &&
      (cell_samples >= ADRRS_MIN_SPLIT_SAMPLES);

  const float u_rr = (ratio < ADRRS_WW_LOW) ?
                         path_state_rng_1D(kg, rng_state, PRNG_SURFACE_ADRRS) :
                         0.0f;

  return adrrs_decide_from_ratio(
      ratio, bounce, kernel_data.integrator.min_bounce, allow_split, u_rr);
#else
  (void)kg;
  (void)state;
  (void)sd;
  (void)rng_state;
  return out;
#endif
}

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
  dst->mis_ray_object = state->path.mis_ray_object;
  dst->mis_origin_n = state->path.mis_origin_n;
  dst->min_ray_pdf = state->path.min_ray_pdf;
  dst->continuation_probability = state->path.continuation_probability;
  dst->throughput = state->path.throughput;
  dst->unguided_throughput = state->path.unguided_throughput;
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

  dst->guiding_current_cell_idx = state->guiding.current_cell_idx;
  dst->guiding_prev_cell_idx = state->guiding.prev_cell_idx;
  dst->guiding_prev_wi_oct = state->guiding.prev_wi_oct;
  dst->guiding_prev_hit_dist = state->guiding.prev_hit_dist;
  dst->guiding_prev_trans_over_pdf = state->guiding.prev_trans_over_pdf;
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
  state->path.mis_ray_object = src->mis_ray_object;
  state->path.mis_origin_n = src->mis_origin_n;
  state->path.min_ray_pdf = src->min_ray_pdf;
  state->path.continuation_probability = src->continuation_probability;
  state->path.throughput = src->throughput;
  state->path.unguided_throughput = src->unguided_throughput;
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

  state->guiding.current_cell_idx = src->guiding_current_cell_idx;
  state->guiding.prev_cell_idx = src->guiding_prev_cell_idx;
  state->guiding.prev_wi_oct = src->guiding_prev_wi_oct;
  state->guiding.prev_hit_dist = src->guiding_prev_hit_dist;
  state->guiding.prev_trans_over_pdf = src->guiding_prev_trans_over_pdf;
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

ccl_device_inline void adrrs_pop_cpu_split_branch(KernelGlobals kg, IntegratorStateCPU *state)
{
  kernel_assert(state->split_stack_top > 0);
  const IntegratorSplitBranchCPU branch = state->split_stack[--state->split_stack_top];
  adrrs_restore_cpu_state(kg, state, &branch);
  INTEGRATOR_STATE_WRITE(&state->shadow, shadow_path, queued_kernel) = 0;
  INTEGRATOR_STATE_WRITE(&state->ao, shadow_path, queued_kernel) = 0;
}

#endif /* !__KERNEL_GPU__ */

CCL_NAMESPACE_END
