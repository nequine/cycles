/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"
#include "kernel/types.h"

#include "kernel/film/write.h"

#include "kernel/integrator/state.h"

#ifdef __KERNEL_GPU__
#  include "util/atomic.h"
#endif

CCL_NAMESPACE_BEGIN

/* Control Flow
 *
 * Utilities for control flow between kernels. The implementation is different between CPU and
 * GPU devices. For the latter part of the logic is handled on the host side with wavefronts.
 *
 * There is a main path for regular path tracing camera for path tracing. Shadows for next
 * event estimation branch off from this into their own path, that may be computed in
 * parallel while the main path continues. Additionally, shading kernels are sorted using
 * a key for coherence.
 *
 * Each kernel on the main path must call one of these functions. These may not be called
 * multiple times from the same kernel.
 *
 * integrator_path_init(state, next_kernel)
 * integrator_path_next(state, current_kernel, next_kernel)
 * integrator_path_terminate(state, current_kernel)
 *
 * For the shadow path similar functions are used, and again each shadow kernel must call
 * one of them, and only once.
 */

ccl_device_forceinline bool integrator_path_is_terminated(ConstIntegratorState state)
{
  return INTEGRATOR_STATE(state, path, queued_kernel) == 0;
}

ccl_device_forceinline bool integrator_shadow_path_is_terminated(ConstIntegratorShadowState state)
{
  return INTEGRATOR_STATE(state, shadow_path, queued_kernel) == 0;
}

ccl_device_inline void write_optical_depth(KernelGlobals kg,
                                           IntegratorState state,
                                           ccl_global float *ccl_restrict render_buffer)
{
  if (!render_buffer) {
    return;
  }

  if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_VOLUME_PRIMARY_TRANSMIT) {
    kernel_assert(kernel_data.film.pass_volume_majorant != PASS_UNUSED);

    float sample_weight = 1.0f;
#  if defined(__KERNEL_GUIDING__)
    if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding &&
        (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_ADRRS_SPLIT) != 0)
    {
      sample_weight = INTEGRATOR_STATE(state, path, split_clamp_scale);
    }
#  endif
    const float optical_depth = INTEGRATOR_STATE(state, path, optical_depth);
    ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);
    film_write_pass_float(buffer + kernel_data.film.pass_volume_majorant,
                          optical_depth * sample_weight);
    film_write_pass_float(buffer + kernel_data.film.pass_volume_majorant_sample_count,
                          sample_weight);
  }
}

#ifdef __KERNEL_GPU__

ccl_device_forceinline void integrator_path_init(IntegratorState state,
                                                 const DeviceKernel next_kernel)
{
  atomic_fetch_and_add_uint32(&kernel_integrator_state.queue_counter->num_queued[next_kernel], 1);
  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = next_kernel;
}

ccl_device_forceinline void integrator_path_next(IntegratorState state,
                                                 const DeviceKernel current_kernel,
                                                 const DeviceKernel next_kernel)
{
  atomic_fetch_and_sub_uint32(&kernel_integrator_state.queue_counter->num_queued[current_kernel],
                              1);
  atomic_fetch_and_add_uint32(&kernel_integrator_state.queue_counter->num_queued[next_kernel], 1);
  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = next_kernel;
}

ccl_device_forceinline void integrator_path_terminate(KernelGlobals kg,
                                                      IntegratorState state,
                                                      ccl_global float *ccl_restrict render_buffer,
                                                      const DeviceKernel current_kernel)
{
  write_optical_depth(kg, state, render_buffer);

  atomic_fetch_and_sub_uint32(&kernel_integrator_state.queue_counter->num_queued[current_kernel],
                              1);
  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = 0;
}

ccl_device_forceinline void integrator_path_cache_miss(IntegratorState state,
                                                       const DeviceKernel /*current_kernel*/)
{
  /* Queued kernel and counter is unmodified, so it will be re-executed. */
  kernel_integrator_state.queue_counter->cache_miss = true;
}

ccl_device_forceinline void integrator_path_cache_miss_sorted(IntegratorState state,
                                                              const DeviceKernel current_kernel)
{
  /* Queued kernel and counter is unmodified, so it will be re-executed. */
  kernel_integrator_state.queue_counter->cache_miss = true;

  if (!kernel_integrator_state.sort_key_counter[current_kernel]) {
    return;
  }

  const int key_ = INTEGRATOR_STATE_WRITE(state, path, shader_sort_key);
  atomic_fetch_and_add_uint32(&kernel_integrator_state.sort_key_counter[current_kernel][key_], 1);
}

ccl_device_forceinline IntegratorShadowState integrator_shadow_path_init(
    KernelGlobals kg, IntegratorState state, const DeviceKernel next_kernel, const bool is_ao)
{
  IntegratorShadowState shadow_state = atomic_fetch_and_add_uint32(
      &kernel_integrator_state.next_shadow_path_index[0], 1);
  atomic_fetch_and_add_uint32(&kernel_integrator_state.queue_counter->num_queued[next_kernel], 1);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, queued_kernel) = next_kernel;
#  if defined(__KERNEL_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      kernel_data.integrator.use_guiding)
  {
    if ((kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_ADRRS_SPLIT) != 0) {
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, split_clamp_scale) = 1.0f;
    }
    if (kernel_data.integrator.train_guiding) {
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_cell_idx) = 0xFFFFFFFFu;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_splat_scale) = 0.0f;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, nee_cell_and_cluster) = 0u;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, bounce0_inv_albedo) = 1.0f;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_unguided_pdf) = 0.0f;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_guided_pdf) = -1.0f;
    }
  }
#  endif
  return shadow_state;
}

ccl_device_forceinline void integrator_shadow_path_next(IntegratorShadowState state,
                                                        const DeviceKernel current_kernel,
                                                        const DeviceKernel next_kernel)
{
  atomic_fetch_and_sub_uint32(&kernel_integrator_state.queue_counter->num_queued[current_kernel],
                              1);
  atomic_fetch_and_add_uint32(&kernel_integrator_state.queue_counter->num_queued[next_kernel], 1);
  INTEGRATOR_STATE_WRITE(state, shadow_path, queued_kernel) = next_kernel;
}

ccl_device_forceinline void integrator_shadow_path_terminate(IntegratorShadowState state,
                                                             const DeviceKernel current_kernel)
{
  atomic_fetch_and_sub_uint32(&kernel_integrator_state.queue_counter->num_queued[current_kernel],
                              1);
  INTEGRATOR_STATE_WRITE(state, shadow_path, queued_kernel) = 0;
}

ccl_device_forceinline void integrator_shadow_path_cache_miss(
    IntegratorShadowState state, const DeviceKernel /*current_kernel*/)
{
  /* Queued kernel and counter is unmodified, so it will be re-executed. */
  kernel_integrator_state.queue_counter->cache_miss = true;
}

/* Sort first by truncated state index (for good locality), then by key (for good coherence). */
#  define INTEGRATOR_SORT_KEY(key, state) \
    ((key) + kernel_data.max_sort_keys * ((state) / kernel_integrator_state.sort_partition_divisor))

/* Tier 2.4: Augment shader sort key with (bounce-1 ADRRS split cohort, 3D spatial tile) when
 * guiding is active so SIMD-groups coalesce GuidingReadCell loads and ADRRS split loops. */
ccl_device_forceinline uint32_t integrator_coherence_sort_key(KernelGlobals kg,
                                                              ConstIntegratorState state,
                                                              const uint32_t shader_key)
{
  const uint32_t subbuckets = kernel_data.sort_coherence_subbuckets;
  if (subbuckets <= 1u) {
    return shader_key;
  }
  const uint32_t bounce = INTEGRATOR_STATE(state, path, bounce);
  const float3 ray_P = INTEGRATOR_STATE(state, ray, P);
  const float3 ray_D = INTEGRATOR_STATE(state, ray, D);
  const float hit_t = INTEGRATOR_STATE(state, isect, t);
  const float3 hit_P = ray_P + ray_D * fminf(fmaxf(hit_t, 0.0f), 1.0e5f);
  const float4 grid = kernel_data.integrator.guiding_grid_min_cell;
  const float inv_cell = 1.0f / fmaxf(grid.w * 4.0f, 0.25f);
  const uint32_t ix = (uint32_t)(int32_t)floorf((hit_P.x - grid.x) * inv_cell);
  const uint32_t iy = (uint32_t)(int32_t)floorf((hit_P.y - grid.y) * inv_cell);
  const uint32_t iz = (uint32_t)(int32_t)floorf((hit_P.z - grid.z) * inv_cell);
  const uint32_t spatial_3 = (ix & 1u) | ((iy & 1u) << 1u) | ((iz & 1u) << 2u);
  const uint32_t sub_key = (((bounce == 1u) ? 8u : 0u) | spatial_3) & (subbuckets - 1u);
  return shader_key * subbuckets + sub_key;
}

ccl_device_forceinline void integrator_path_init_sorted_raw_key(IntegratorState state,
                                                                const DeviceKernel next_kernel,
                                                                const uint32_t raw_eff_key)
{
  const int key_ = INTEGRATOR_SORT_KEY(raw_eff_key, state);
  atomic_fetch_and_add_uint32(&kernel_integrator_state.queue_counter->num_queued[next_kernel], 1);
  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = next_kernel;
  INTEGRATOR_STATE_WRITE(state, path, shader_sort_key) = key_;

  if (!kernel_integrator_state.sort_key_counter[next_kernel]) {
    return;
  }

  atomic_fetch_and_add_uint32(&kernel_integrator_state.sort_key_counter[next_kernel][key_], 1);
}

ccl_device_forceinline void integrator_path_next_sorted_raw_key(IntegratorState state,
                                                                const DeviceKernel current_kernel,
                                                                const DeviceKernel next_kernel,
                                                                const uint32_t raw_eff_key)
{
  const int key_ = INTEGRATOR_SORT_KEY(raw_eff_key, state);
  atomic_fetch_and_sub_uint32(&kernel_integrator_state.queue_counter->num_queued[current_kernel],
                              1);
  atomic_fetch_and_add_uint32(&kernel_integrator_state.queue_counter->num_queued[next_kernel], 1);
  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = next_kernel;
  INTEGRATOR_STATE_WRITE(state, path, shader_sort_key) = key_;

  if (!kernel_integrator_state.sort_key_counter[next_kernel]) {
    return;
  }

  atomic_fetch_and_add_uint32(&kernel_integrator_state.sort_key_counter[next_kernel][key_], 1);
}

ccl_device_forceinline void integrator_path_init_sorted(KernelGlobals kg,
                                                        IntegratorState state,
                                                        const DeviceKernel next_kernel,
                                                        const uint32_t key)
{
  const uint32_t eff_key = integrator_coherence_sort_key(kg, state, key);
  integrator_path_init_sorted_raw_key(state, next_kernel, eff_key);
}

ccl_device_forceinline void integrator_path_next_sorted(KernelGlobals kg,
                                                        IntegratorState state,
                                                        const DeviceKernel current_kernel,
                                                        const DeviceKernel next_kernel,
                                                        const uint32_t key)
{
  const uint32_t eff_key = integrator_coherence_sort_key(kg, state, key);
  integrator_path_next_sorted_raw_key(state, current_kernel, next_kernel, eff_key);
}

#else

ccl_device_forceinline void integrator_path_init(IntegratorState state,
                                                 const DeviceKernel next_kernel)
{
  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = next_kernel;
}

ccl_device_forceinline void integrator_path_init_sorted(KernelGlobals /*kg*/,
                                                        IntegratorState state,
                                                        const DeviceKernel next_kernel,
                                                        const uint32_t key)
{
  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = next_kernel;
  (void)key;
}

ccl_device_forceinline void integrator_path_next(IntegratorState state,
                                                 const DeviceKernel current_kernel,
                                                 const DeviceKernel next_kernel)
{
  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = next_kernel;
  (void)current_kernel;
}

ccl_device_forceinline void integrator_path_terminate(KernelGlobals kg,
                                                      IntegratorState state,
                                                      ccl_global float *ccl_restrict render_buffer,
                                                      const DeviceKernel current_kernel)
{
  write_optical_depth(kg, state, render_buffer);

  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = 0;
  (void)current_kernel;
}

ccl_device_forceinline void integrator_path_cache_miss(IntegratorState /*state*/,
                                                       const DeviceKernel /*current_kernel*/)
{
  kernel_assert(!"CPU kernel does not use texture cache miss mechanism");
}

ccl_device_forceinline void integrator_path_cache_miss_sorted(
    IntegratorState /*state*/, const DeviceKernel /*current_kernel*/)
{
  kernel_assert(!"CPU kernel does not use texture cache miss mechanism");
}

ccl_device_forceinline void integrator_path_next_sorted(KernelGlobals /*kg*/,
                                                        IntegratorState state,
                                                        const DeviceKernel current_kernel,
                                                        const DeviceKernel next_kernel,
                                                        const uint32_t key)
{
  INTEGRATOR_STATE_WRITE(state, path, queued_kernel) = next_kernel;
  (void)key;
  (void)current_kernel;
}

ccl_device_forceinline IntegratorShadowState
integrator_shadow_path_init(ccl_attr_maybe_unused KernelGlobals kg,
                            IntegratorState state,
                            const DeviceKernel next_kernel,
                            const bool is_ao)
{
  IntegratorShadowState shadow_state = (is_ao) ? &state->ao : &state->shadow;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, queued_kernel) = next_kernel;
#  if defined(__KERNEL_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      kernel_data.integrator.use_guiding)
  {
    if ((kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_ADRRS_SPLIT) != 0) {
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, split_clamp_scale) = 1.0f;
    }
    if (kernel_data.integrator.train_guiding) {
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_cell_idx) = 0xFFFFFFFFu;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_splat_scale) = 0.0f;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, nee_cell_and_cluster) = 0u;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, bounce0_inv_albedo) = 1.0f;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_unguided_pdf) = 0.0f;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_guided_pdf) = -1.0f;
    }
  }
#  else
  (void)kg;
#  endif
  return shadow_state;
}

ccl_device_forceinline void integrator_shadow_path_next(IntegratorShadowState state,
                                                        const DeviceKernel current_kernel,
                                                        const DeviceKernel next_kernel)
{
  INTEGRATOR_STATE_WRITE(state, shadow_path, queued_kernel) = next_kernel;
  (void)current_kernel;
}

ccl_device_forceinline void integrator_shadow_path_terminate(IntegratorShadowState state,
                                                             const DeviceKernel current_kernel)
{
  INTEGRATOR_STATE_WRITE(state, shadow_path, queued_kernel) = 0;
  (void)current_kernel;
}

ccl_device_forceinline void integrator_shadow_path_cache_miss(
    IntegratorShadowState /*state*/, const DeviceKernel /*current_kernel*/)
{
  kernel_assert(!"CPU kernel does not use texture cache miss mechanism");
}

#endif

CCL_NAMESPACE_END
