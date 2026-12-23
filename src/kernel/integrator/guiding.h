/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Cross-Platform 2-Tier Spatial-Hash vMF Path Guider (CPU + Metal/CUDA/HIP/oneAPI).
 *
 * Architecture:
 *  - Tier-1 Coarse Hash Table (32B GuidingCoarseCell + 64B GuidingCoarseStats):
 *    Tracks per-octant log-luminance gradients across 2x2x2 sub-octants (Zheng et al. 2026),
 *    unlocking fine Tier-2 cells strictly where spatial illumination diverges.
 *  - Tier-2 Fine Hash Table (128B GuidingReadCell + 160B GuidingWriteStats):
 *    Stores 6 parallax-aware von Mises-Fisher (vMF) lobes (Ruppert et al. 2020), scalar adjoint
 *    irradiance E(x), indirect irradiance E_ind(x) for zero-double-counting multi-bounce
 *    bootstrapping, per-cell KL auto-gating alpha, and reserved 32-bit Light-Tree visibility mask.
 *  - Spin-Free 32-Bit Two-Phase CAS Probing with LOCKED guard & non-zero key invariants:
 *    Zero intra-warp SIMT spin-deadlocks on Apple Metal's 32-bit relaxed atomic model.
 *  - Jakob (2012) log-delta vMF sampling & overflow-free PDF up to kappa = 512.
 *  - Closed-form log-space vMF x BSDF product importance sampling (Herholz et al. 2016) +
 *    Streaming Defensive RIS (Rath et al. 2025) with exact M-invariant MIS density.
 */

#pragma once

#include "kernel/globals.h"
#include "kernel/types.h"

#include "kernel/integrator/state.h"
#include "kernel/util/colorspace.h"

/* FIXME: The below include could be guarded behind `ifdef WITH_CYCLES_DEBUG`, but Metal
 * pre-processing is not expanding guarded include files properly. */
#include "kernel/closure/bsdf.h"

#include "util/atomic.h"
#include "util/color.h"
#include "util/hash.h"
#include "util/math_fast.h"

CCL_NAMESPACE_BEGIN

#if !defined(__KERNEL_GPU__)
#  define ccl_device_guiding_cold static inline ccl_never_inline
#else
#  define ccl_device_guiding_cold ccl_device_noinline
#endif

#define GUIDING_FLT_LARGE 1.844e18f
#define GUIDING_MAX_LIGHT_DISTANCE 1e6f

#define GUIDING_MAX_PROBE_STEPS 4u
#define GUIDING_CELL_INVALID 0xFFFFFFFFu
#define GUIDING_KEY_EMPTY 0x00000000u
#define GUIDING_KEY_LOCKED 0xFFFFFFFFu

#define GUIDING_CELL_FLAG_TRAINED (1u << 0)
#define GUIDING_CELL_FLAG_VOLUME (1u << 1)
#define GUIDING_CELL_FLAG_GATED_OFF (1u << 2)
#define GUIDING_CELL_FLAG_IS_FINE (1u << 3)

#define GUIDING_FLAGS_PACK(is_vol, is_fine, lod, coarse_idx) \
  (((is_vol) ? GUIDING_CELL_FLAG_VOLUME : 0u) | \
   ((is_fine) ? GUIDING_CELL_FLAG_IS_FINE : 0u) | \
   (((uint32_t)(lod) & 0xFu) << 4u) | \
   (((uint32_t)(coarse_idx) & 0x00FFFFFFu) << 8u))
#define GUIDING_FLAGS_GET_LOD(flags) (((flags) >> 4u) & 0xFu)
#define GUIDING_FLAGS_GET_COARSE(flags) (((flags) >> 8u) & 0x00FFFFFFu)

/* Packed cell handle stored in IntegratorState::guiding.{current,prev}_cell_idx:
 *  bits  0..27: fine cell index into guiding_cells_read / guiding_cells_write
 *  bits 28..30: 2x2x2 sub-octant index inside parent coarse cell (0..7)
 *  bit      31: 1 if using coarse cell's unsplit fallback fine cell, 0 if fine split cell
 */
#define GUIDING_HANDLE_INDEX_MASK 0x0FFFFFFFu
#define GUIDING_HANDLE_UNSPLIT_BIT 0x80000000u
#define GUIDING_HANDLE_PACK(idx, oct, is_unsplit) \
  (((uint32_t)(idx) & GUIDING_HANDLE_INDEX_MASK) | \
   (((uint32_t)(oct) & 0x7u) << 28u) | \
   ((is_unsplit) ? GUIDING_HANDLE_UNSPLIT_BIT : 0u))
#define GUIDING_HANDLE_GET_INDEX(h) ((h) & GUIDING_HANDLE_INDEX_MASK)
#define GUIDING_HANDLE_GET_OCTANT(h) (((h) >> 28u) & 0x7u)
#define GUIDING_HANDLE_IS_UNSPLIT(h) (((h) & GUIDING_HANDLE_UNSPLIT_BIT) != 0u)

#define GUIDING_KAPPA_MIN 0.10f
#define GUIDING_KAPPA_MAX 512.0f
#define GUIDING_KAPPA_PRIOR_STRENGTH 2.50f
#define GUIDING_WEIGHT_DIRICHLET_PRIOR 0.002f
#define GUIDING_EM_FORGET_POWER 1.25f
#define GUIDING_OVERHEAD_COST_FRAC 0.16f
#define GUIDING_ALPHA_MIN 0.15f
#define GUIDING_ALPHA_MAX 0.85f
#define GUIDING_DIST_INF 1.0e6f
#define GUIDING_MIN_OCTANT_HITS 8u
#define GUIDING_MIN_TRAIN_SPLATS 4u
#define GUIDING_COARSE_SUBDIV_THRESH 0.45f
#define GUIDING_DEFAULT_GATE_KL 0.22f
#define GUIDING_DEFAULT_COARSE_CAPACITY (1u << 16u) /* 65,536 coarse cells (2MB + 4MB) */
#define GUIDING_DEFAULT_FINE_CAPACITY (1u << 18u)   /* 262,144 fine cells (32MB + 40MB) */

/* P3.2 / Tier 2.3 4-Bit Fractional Light-Tree Visibility Sketch constants.
 * Each byte of GuidingVisStats packs: bits 0..3 = attempts [0..15], bits 4..7 = passes [0..15]. */
#ifndef GUIDING_LIGHT_VIS_FLOOR
#  define GUIDING_LIGHT_VIS_FLOOR 0.05f
#endif
#define GUIDING_VIS_MIN_SAMPLES 4u
#define GUIDING_VIS_MIN_MISSES 10u
#define GUIDING_VIS_MAX_ATTEMPTS 15u
#define GUIDING_VIS_CELL_INDEX_MASK 0x00FFFFFFu
#define GUIDING_VIS_ATTEMPT_RECORDED_BIT (1u << 25u)

/* Fixed-point log2(1 + L) packing for GuidingCoarseCell::octant_lum_fp16[8].
 * 10 fractional bits => range [0, 63.999] stops with 0.001-stop resolution, zero fp16 type quirks. */
ccl_device_forceinline uint16_t guiding_pack_log_lum(const float log_lum)
{
  return (uint16_t)clamp(log_lum * 1024.0f + 0.5f, 0.0f, 65535.0f);
}

ccl_device_forceinline float guiding_unpack_log_lum(const uint16_t packed)
{
  return (float)packed * (1.0f / 1024.0f);
}

/* --------------------------------------------------------------------------
 * Octahedral Direction Encoding (32-bit 16x16 snorm + 6-bit normal bin)
 * -------------------------------------------------------------------------- */

ccl_device_forceinline float2 guiding_oct_project(const float3 v)
{
  const float inv_l1 = 1.0f / fmaxf(fabsf(v.x) + fabsf(v.y) + fabsf(v.z), 1.0e-8f);
  float ox = v.x * inv_l1;
  float oy = v.y * inv_l1;
  if (v.z < 0.0f) {
    const float tx = (1.0f - fabsf(oy)) * ((ox >= 0.0f) ? 1.0f : -1.0f);
    const float ty = (1.0f - fabsf(ox)) * ((oy >= 0.0f) ? 1.0f : -1.0f);
    ox = tx;
    oy = ty;
  }
  return make_float2(ox, oy);
}

ccl_device_forceinline float3 guiding_oct_unproject(const float2 o)
{
  float3 v = make_float3(o.x, o.y, 1.0f - fabsf(o.x) - fabsf(o.y));
  if (v.z < 0.0f) {
    const float tx = (1.0f - fabsf(v.y)) * ((v.x >= 0.0f) ? 1.0f : -1.0f);
    const float ty = (1.0f - fabsf(v.x)) * ((v.y >= 0.0f) ? 1.0f : -1.0f);
    v.x = tx;
    v.y = ty;
  }
  return safe_normalize(v);
}

ccl_device_forceinline uint32_t guiding_oct_encode(const float3 v)
{
  const float2 o = guiding_oct_project(v);
  const int32_t ix = clamp((int32_t)floorf(o.x * 32767.0f + 0.5f), -32767, 32767);
  const int32_t iy = clamp((int32_t)floorf(o.y * 32767.0f + 0.5f), -32767, 32767);
  return ((uint32_t)(uint16_t)(int16_t)ix) | (((uint32_t)(uint16_t)(int16_t)iy) << 16u);
}

ccl_device_forceinline float3 guiding_oct_decode(const uint32_t packed)
{
  const int16_t ix = (int16_t)(packed & 0xFFFFu);
  const int16_t iy = (int16_t)((packed >> 16u) & 0xFFFFu);
  return guiding_oct_unproject(
      make_float2((float)ix * (1.0f / 32767.0f), (float)iy * (1.0f / 32767.0f)));
}

/* 6-bit octahedral normal index (8x8 bins) to prevent thin-wall light bleeding. */
ccl_device_forceinline uint32_t guiding_normal_oct6_encode(const float3 N)
{
  const float2 o = guiding_oct_project(N);
  const uint32_t bx = (uint32_t)clamp((int32_t)floorf((o.x * 0.5f + 0.5f) * 8.0f), 0, 7);
  const uint32_t by = (uint32_t)clamp((int32_t)floorf((o.y * 0.5f + 0.5f) * 8.0f), 0, 7);
  return bx | (by << 3u);
}

ccl_device_forceinline float3 guiding_normal_oct6_decode(const uint32_t oct6)
{
  const float ox = (((float)(oct6 & 7u) + 0.5f) * (1.0f / 8.0f)) * 2.0f - 1.0f;
  const float oy = (((float)((oct6 >> 3u) & 7u) + 0.5f) * (1.0f / 8.0f)) * 2.0f - 1.0f;
  return guiding_oct_unproject(make_float2(ox, oy));
}

/* --------------------------------------------------------------------------
 * Numerically Stable von Mises-Fisher (vMF) Math (up to kappa = 512)
 * -------------------------------------------------------------------------- */

ccl_device_forceinline float guiding_vmf_A3(const float kappa)
{
  if (kappa < 0.05f) {
    const float k2 = kappa * kappa;
    return kappa * ((1.0f / 3.0f) - k2 * (1.0f / 45.0f));
  }
  if (kappa > 20.0f) {
    return 1.0f - (1.0f / kappa);
  }
  const float e = expf(-2.0f * kappa);
  return (1.0f + e) / fmaxf(1.0f - e, 1.0e-8f) - (1.0f / kappa);
}

ccl_device_forceinline float guiding_vmf_inv_A3(const float r_in)
{
  const float r_max = 1.0f - (1.0f / GUIDING_KAPPA_MAX);
  const float r = clamp(r_in, 0.0f, r_max);
  if (r < 1.0e-4f) {
    return GUIDING_KAPPA_MIN;
  }
  /* Sra (2012) approximation + 2 Newton-Raphson iterations. */
  float k = r * (3.0f - r * r) / fmaxf(1.0f - r * r, 1.0e-6f);
  k = clamp(k, GUIDING_KAPPA_MIN, GUIDING_KAPPA_MAX);
  for (int it = 0; it < 2; ++it) {
    const float a = guiding_vmf_A3(k);
    const float da = 1.0f - a * a - (2.0f / k) * a;
    if (fabsf(da) > 1.0e-7f) {
      k = clamp(k - (a - r) / da, GUIDING_KAPPA_MIN, GUIDING_KAPPA_MAX);
    }
  }
  return k;
}

/* Overflow-free vMF PDF:
 *   v(wo; mu, k) = [k / (2*pi * (1 - exp(-2*k)))] * exp(k * (dot(mu, wo) - 1))
 * Safe across kappa in [0, 512+]. */
ccl_device_forceinline float guiding_vmf_pdf(const float3 mu, const float kappa, const float3 wo)
{
  if (kappa < 1.0e-4f) {
    return M_1_4PI_F;
  }
  const float cos_theta = clamp(dot(mu, wo), -1.0f, 1.0f);
  const float norm = (kappa > 20.0f) ? (kappa * M_1_2PI_F) :
                                       (kappa * M_1_2PI_F / fmaxf(1.0f - expf(-2.0f * kappa), 1.0e-8f));
  return norm * expf(kappa * (cos_theta - 1.0f));
}

/* Jakob (2012) log-delta vMF sampler: computes W - 1 directly in log space so
 * sin_theta = sqrt(-(W-1) * (2 + (W-1))) avoids FP32 catastrophic cancellation at kappa = 512. */
ccl_device_forceinline float3 guiding_vmf_sample(const float3 mu, const float kappa, const float2 u)
{
  const float phi = M_2PI_F * u.y;
  float cos_theta;
  float sin_theta;

  if (kappa < 1.0e-4f) {
    cos_theta = 1.0f - 2.0f * u.x;
    sin_theta = safe_sqrtf(1.0f - cos_theta * cos_theta);
  }
  else {
    const float xi = fmaxf(u.x, 1.0e-7f);
    const float e2k = (kappa > 20.0f) ? 0.0f : expf(-2.0f * kappa);
    /* W_minus_1 = cos(theta) - 1 in [-2, 0]. */
    const float w_minus_1 = fmaxf(logf(xi + (1.0f - xi) * e2k) / kappa, -2.0f);
    cos_theta = 1.0f + w_minus_1;
    sin_theta = safe_sqrtf(-w_minus_1 * (2.0f + w_minus_1));
  }

  float3 T, B;
  make_orthonormals(mu, &T, &B);
  const float cos_phi = cosf(phi);
  const float sin_phi = sinf(phi);
  return safe_normalize(T * (sin_theta * cos_phi) + B * (sin_theta * sin_phi) + mu * cos_theta);
}

/* Overflow-free log-space integral of product of two normalized vMF lobes:
 *   I = integral_{S^2} v(w; mu1, k1) * v(w; mu2, k2) dw
 *     = [k1 * k2 / (2*pi * kp)] * exp(kp - k1 - k2) * (1 - exp(-2*kp)) / ((1-exp(-2*k1))*(1-exp(-2*k2)))
 * Since kp <= k1 + k2 by triangle inequality, (kp - k1 - k2) <= 0 always (zero overflow!). */
ccl_device_forceinline float guiding_vmf_product_integral(const float k1,
                                                          const float k2,
                                                          const float kp)
{
  if (k1 < 1.0e-4f || k2 < 1.0e-4f) {
    return M_1_4PI_F;
  }
  if (kp < 1.0e-4f) {
    const float d1 = (k1 > 20.0f) ? 1.0f : fmaxf(1.0f - expf(-2.0f * k1), 1.0e-8f);
    const float d2 = (k2 > 20.0f) ? 1.0f : fmaxf(1.0f - expf(-2.0f * k2), 1.0e-8f);
    return (k1 * k2 * M_1_PI_F / (d1 * d2)) * expf(-(k1 + k2));
  }
  const float d1 = (k1 > 20.0f) ? 1.0f : fmaxf(1.0f - expf(-2.0f * k1), 1.0e-8f);
  const float d2 = (k2 > 20.0f) ? 1.0f : fmaxf(1.0f - expf(-2.0f * k2), 1.0e-8f);
  const float dp = (kp > 20.0f) ? 1.0f : fmaxf(1.0f - expf(-2.0f * kp), 1.0e-8f);
  const float prefac = ((k1 * k2 * M_1_2PI_F) / kp) * (dp / (d1 * d2));
  return prefac * expf(fmaxf(kp - k1 - k2, -80.0f));
}

/* --------------------------------------------------------------------------
 * 60-Bit Collision-Free Spatial-Hash Key & Spin-Free Two-Phase CAS Probing
 * -------------------------------------------------------------------------- */

ccl_device_forceinline void guiding_pack_key(const int32_t ix,
                                             const int32_t iy,
                                             const int32_t iz,
                                             const uint32_t lod,
                                             const uint32_t n_oct6,
                                             const bool is_vol,
                                             const bool is_fine,
                                             ccl_private uint32_t *out_lo,
                                             ccl_private uint32_t *out_hi)
{
  const uint32_t ux = (uint32_t)(ix + 32768) & 0xFFFFu; /* 16 bits */
  const uint32_t uy = (uint32_t)(iy + 32768) & 0xFFFFu; /* 16 bits */
  const uint32_t uz = (uint32_t)(iz + 32768) & 0xFFFFu; /* 16 bits */
  /* bit31=0, bit30=1 => key_lo is strictly in [0x40000000, 0x7FFFFFFF], never EMPTY or LOCKED. */
  *out_lo = 0x40000000u | ux | ((uy & 0x3FFFu) << 16u);
  /* bit31=1 => key_hi is strictly non-zero (distinguishes relaxed visibility races on Metal).
   * Bits [0..1]=uy[15:14], [2..17]=uz[15:0], [18]=spare, [19..22]=lod, [23..28]=n_oct6,
   * [29]=is_vol, [30]=is_fine, [31]=1. */
  *out_hi = 0x80000000u | ((uy >> 14u) & 0x3u) | (uz << 2u) | ((lod & 0xFu) << 19u) |
            ((n_oct6 & 0x3Fu) << 23u) | ((is_vol ? 1u : 0u) << 29u) |
            ((is_fine ? 1u : 0u) << 30u);
}

ccl_device_forceinline uint32_t guiding_key_get_oct6(const uint32_t key_hi)
{
  return (key_hi >> 23u) & 0x3Fu;
}

ccl_device_forceinline uint32_t guiding_hash_key(const uint32_t kl, const uint32_t kh)
{
  uint32_t h = kl ^ (kh * 0x9E3779B9u);
  h ^= h >> 16u;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13u;
  h *= 0xC2B2AE35u;
  h ^= h >> 16u;
  return h;
}

ccl_device_forceinline uint32_t guiding_compute_lod(KernelGlobals kg, const float3 P)
{
  const float4 grid = kernel_data.integrator.guiding_grid_min_cell;
  const float4 cam = kernel_data.integrator.guiding_cam_pos_tan;
  const float base_size = fmaxf(grid.w, 1.0e-4f);
  const float lod_tan = cam.w;
  if (lod_tan <= 0.0f) {
    return 0u;
  }
  const float dist = len(P - make_float3(cam.x, cam.y, cam.z));
  const float ratio = (dist * lod_tan) / base_size;
  if (ratio <= 1.0f) {
    return 0u;
  }
  const int lod = (int)floorf(logf(ratio) * 1.44269504f);
  return (uint32_t)clamp(lod, 0, 15);
}

/* Spin-free 32-bit two-phase CAS probe for Tier-1 coarse table. */
ccl_device_inline uint32_t guiding_probe_coarse(KernelGlobals kg,
                                                const uint32_t kl,
                                                const uint32_t kh,
                                                const bool allow_insert)
{
#if defined(__KERNEL_GUIDING__)
  const uint32_t cap = kernel_data.integrator.guiding_coarse_capacity;
  if (cap == 0u) {
    return GUIDING_CELL_INVALID;
  }
  const uint32_t mask = cap - 1u;
  const uint32_t base = guiding_hash_key(kl, kh) & mask;
  const bool need_acq = (kernel_data.integrator.train_guiding != 0) || allow_insert;
  ccl_global GuidingCoarseCell *table = kernel_data_array(guiding_coarse_read);

  for (uint32_t step = 0u; step < GUIDING_MAX_PROBE_STEPS; ++step) {
    const uint32_t idx = (base + step) & mask;
    ccl_global GuidingCoarseCell *cell = &table[idx];
    const uint32_t cur_lo = atomic_load_uint32(&cell->key_lo);

    if (cur_lo == GUIDING_KEY_LOCKED) {
      return GUIDING_CELL_INVALID;
    }
    if (cur_lo == kl) {
      if (need_acq) {
        atomic_thread_fence_acquire();
      }
      const uint32_t cur_hi = atomic_load_uint32(&cell->key_hi);
      if (cur_hi == kh) {
        return idx;
      }
      if (cur_hi == 0u) {
        return GUIDING_CELL_INVALID;
      }
      continue;
    }
    if (cur_lo == GUIDING_KEY_EMPTY) {
      if (!allow_insert) {
        return GUIDING_CELL_INVALID;
      }
      const uint32_t prev = atomic_compare_and_swap_uint32(
          &cell->key_lo, GUIDING_KEY_EMPTY, GUIDING_KEY_LOCKED);
      if (prev == GUIDING_KEY_EMPTY) {
        atomic_store_uint32(&cell->key_hi, kh);
        atomic_thread_fence_release();
        atomic_store_uint32(&cell->key_lo, kl);
        if (kernel_data.integrator.guiding_use_active_list != 0) {
          const uint32_t slot = atomic_fetch_and_inc_uint32(
              &kernel_data_array(guiding_active_counts)[0]);
          if (slot < cap) {
            kernel_data_array(guiding_active_coarse)[slot] = idx;
          }
        }
        return idx;
      }
      if (prev == GUIDING_KEY_LOCKED) {
        return GUIDING_CELL_INVALID;
      }
      if (prev == kl) {
        atomic_thread_fence_acquire();
        const uint32_t cur_hi = atomic_load_uint32(&cell->key_hi);
        if (cur_hi == kh) {
          return idx;
        }
        if (cur_hi == 0u) {
          return GUIDING_CELL_INVALID;
        }
      }
    }
  }
#endif
  return GUIDING_CELL_INVALID;
}

/* Spin-free 32-bit two-phase CAS probe for Tier-2 fine table. */
ccl_device_inline uint32_t guiding_probe_fine(KernelGlobals kg,
                                              const uint32_t kl,
                                              const uint32_t kh,
                                              const uint32_t init_flags,
                                              const bool allow_insert)
{
#if defined(__KERNEL_GUIDING__)
  const uint32_t cap = kernel_data.integrator.guiding_fine_capacity;
  if (cap == 0u) {
    return GUIDING_CELL_INVALID;
  }
  const uint32_t mask = cap - 1u;
  const uint32_t base = guiding_hash_key(kl, kh) & mask;
  const bool need_acq = (kernel_data.integrator.train_guiding != 0) || allow_insert;
  ccl_global GuidingReadCell *table = kernel_data_array(guiding_cells_read);

  for (uint32_t step = 0u; step < GUIDING_MAX_PROBE_STEPS; ++step) {
    const uint32_t idx = (base + step) & mask;
    ccl_global GuidingReadCell *cell = &table[idx];
    const uint32_t cur_lo = atomic_load_uint32(&cell->key_lo);

    if (cur_lo == GUIDING_KEY_LOCKED) {
      return GUIDING_CELL_INVALID;
    }
    if (cur_lo == kl) {
      if (need_acq) {
        atomic_thread_fence_acquire();
      }
      const uint32_t cur_hi = atomic_load_uint32(&cell->key_hi);
      if (cur_hi == kh) {
        return idx;
      }
      if (cur_hi == 0u) {
        return GUIDING_CELL_INVALID;
      }
      continue;
    }
    if (cur_lo == GUIDING_KEY_EMPTY) {
      if (!allow_insert) {
        return GUIDING_CELL_INVALID;
      }
      const uint32_t prev = atomic_compare_and_swap_uint32(
          &cell->key_lo, GUIDING_KEY_EMPTY, GUIDING_KEY_LOCKED);
      if (prev == GUIDING_KEY_EMPTY) {
        cell->flags = init_flags;
        cell->light_tree_vis_mask = 0xFFFFFFFFu;
        cell->irradiance_est = 0.0f;
        cell->sample_count = 0.0f;
        cell->guiding_alpha = 0.0f;
        cell->indirect_irradiance_est = 0.0f;
        atomic_store_uint32(&cell->key_hi, kh);
        atomic_thread_fence_release();
        atomic_store_uint32(&cell->key_lo, kl);
        if (kernel_data.integrator.guiding_use_active_list != 0) {
          const uint32_t slot = atomic_fetch_and_inc_uint32(
              &kernel_data_array(guiding_active_counts)[1]);
          if (slot < cap) {
            kernel_data_array(guiding_active_fine)[slot] = idx;
          }
        }
        return idx;
      }
      if (prev == GUIDING_KEY_LOCKED) {
        return GUIDING_CELL_INVALID;
      }
      if (prev == kl) {
        atomic_thread_fence_acquire();
        const uint32_t cur_hi = atomic_load_uint32(&cell->key_hi);
        if (cur_hi == kh) {
          return idx;
        }
        if (cur_hi == 0u) {
          return GUIDING_CELL_INVALID;
        }
      }
    }
  }
#endif
  return GUIDING_CELL_INVALID;
}

/* 2-Tier Spatial-Hash Resolution: resolves coarse Tier-1 cell, checks 2x2x2 lookahead
 * subdivision mask, and returns a packed handle pointing to the active Tier-2 GuidingReadCell
 * along with its deterministic world-space cell center for parallax shifting. */
ccl_device_guiding_cold uint32_t guiding_resolve_cell(KernelGlobals kg,
                                                const float3 P,
                                                const float3 N,
                                                const bool is_volume,
                                                const bool allow_insert,
                                                ccl_private float3 *out_center)
{
#if defined(__KERNEL_GUIDING__)
  const float4 grid = kernel_data.integrator.guiding_grid_min_cell;
  const float base_size = grid.w;
  if (base_size <= 0.0f || kernel_data.integrator.guiding_coarse_capacity == 0u ||
      kernel_data.integrator.guiding_fine_capacity == 0u)
  {
    return GUIDING_CELL_INVALID;
  }

  const uint32_t lod = guiding_compute_lod(kg, P);
  const float fine_size = base_size * (float)(1u << lod);
  const float inv_fine = 1.0f / fine_size;
  const float3 grid_min = make_float3(grid.x, grid.y, grid.z);
  const float3 rel = (P - grid_min) * inv_fine;

  const int32_t fx = (int32_t)floorf(rel.x);
  const int32_t fy = (int32_t)floorf(rel.y);
  const int32_t fz = (int32_t)floorf(rel.z);

  const int32_t cx = fx >> 1;
  const int32_t cy = fy >> 1;
  const int32_t cz = fz >> 1;
  const uint32_t oct = (uint32_t)((fx & 1) | ((fy & 1) << 1) | ((fz & 1) << 2));
  const uint32_t n_oct6 = is_volume ? 0u : guiding_normal_oct6_encode(N);

  uint32_t c_lo, c_hi;
  guiding_pack_key(cx, cy, cz, lod, n_oct6, is_volume, false, &c_lo, &c_hi);
  const uint32_t coarse_idx = guiding_probe_coarse(kg, c_lo, c_hi, allow_insert);
  if (coarse_idx == GUIDING_CELL_INVALID) {
    return GUIDING_CELL_INVALID;
  }

  ccl_global GuidingCoarseCell *coarse = &kernel_data_array(guiding_coarse_read)[coarse_idx];
  const uint32_t subdiv_mask = atomic_load_uint32(&coarse->fine_subdiv_mask);
  const bool is_split = ((subdiv_mask & (1u << oct)) != 0u);

  if (is_split) {
    uint32_t f_lo, f_hi;
    guiding_pack_key(fx, fy, fz, lod, n_oct6, is_volume, true, &f_lo, &f_hi);
    const uint32_t init_flags = GUIDING_FLAGS_PACK(is_volume, true, lod, coarse_idx);
    const uint32_t fine_idx = guiding_probe_fine(kg, f_lo, f_hi, init_flags, allow_insert);
    if (fine_idx != GUIDING_CELL_INVALID) {
      if (out_center) {
        *out_center = grid_min + make_float3((float)fx + 0.5f, (float)fy + 0.5f, (float)fz + 0.5f) *
                                     fine_size;
      }
      return GUIDING_HANDLE_PACK(fine_idx, oct, false);
    }
    /* Fine table full for this split cell: fall back cleanly to coarse fallback cell if present. */
  }

  /* Unsplit coarse cell (or split fallback): share one GuidingReadCell keyed with is_fine=false. */
  uint32_t fb_plus1 = atomic_load_uint32(&coarse->fine_fallback_plus1);
  uint32_t fb_idx = GUIDING_CELL_INVALID;
  if (fb_plus1 != 0u) {
    if ((kernel_data.integrator.train_guiding != 0) || allow_insert) {
      atomic_thread_fence_acquire();
    }
    fb_idx = fb_plus1 - 1u;
  }
  else {
    const uint32_t init_flags = GUIDING_FLAGS_PACK(is_volume, false, lod, coarse_idx);
    fb_idx = guiding_probe_fine(kg, c_lo, c_hi, init_flags, allow_insert);
    if (fb_idx != GUIDING_CELL_INVALID) {
      atomic_thread_fence_release();
      atomic_compare_and_swap_uint32(&coarse->fine_fallback_plus1, 0u, fb_idx + 1u);
    }
  }

  if (fb_idx == GUIDING_CELL_INVALID) {
    return GUIDING_CELL_INVALID;
  }
  if (out_center) {
    const float coarse_size = 2.0f * fine_size;
    *out_center = grid_min + make_float3((float)cx + 0.5f, (float)cy + 0.5f, (float)cz + 0.5f) *
                                 coarse_size;
  }
  return GUIDING_HANDLE_PACK(fb_idx, oct, true);
#else
  (void)kg;
  (void)P;
  (void)N;
  (void)is_volume;
  (void)allow_insert;
  (void)out_center;
  return GUIDING_CELL_INVALID;
#endif
}

/* Recompute deterministic world-space cell center from shading point P and cell handle/flags. */
ccl_device_forceinline float3 guiding_cell_center_from_handle(KernelGlobals kg,
                                                              const float3 P,
                                                              const uint32_t cell_handle,
                                                              const uint32_t cell_flags)
{
  const float4 grid = kernel_data.integrator.guiding_grid_min_cell;
  const float3 grid_min = make_float3(grid.x, grid.y, grid.z);
  const uint32_t lod = GUIDING_FLAGS_GET_LOD(cell_flags);
  const float fine_size = fmaxf(grid.w, 1.0e-4f) * (float)(1u << lod);
  const float cell_size = GUIDING_HANDLE_IS_UNSPLIT(cell_handle) ? (2.0f * fine_size) : fine_size;
  const float3 rel = (P - grid_min) / cell_size;
  return grid_min + (floor(rel) + make_float3(0.5f, 0.5f, 0.5f)) * cell_size;
}

/* Recompute parent coarse voxel center matching guiding_resolve_cell(..., allow_insert=false)
 * bit-for-bit so newly split fine cells inherit exact parent parallax shift and MIS parity. */
ccl_device_forceinline float3 guiding_coarse_center(KernelGlobals kg,
                                                    const float3 P,
                                                    const uint32_t lod)
{
  const float4 grid = kernel_data.integrator.guiding_grid_min_cell;
  const float3 grid_min = make_float3(grid.x, grid.y, grid.z);
  const float fine_size = fmaxf(grid.w, 1.0e-4f) * (float)(1u << lod);
  const float inv_fine = 1.0f / fine_size;
  const float3 rel = (P - grid_min) * inv_fine;
  const int32_t cx = ((int32_t)floorf(rel.x)) >> 1;
  const int32_t cy = ((int32_t)floorf(rel.y)) >> 1;
  const int32_t cz = ((int32_t)floorf(rel.z)) >> 1;
  const float coarse_size = 2.0f * fine_size;
  return grid_min +
         make_float3((float)cx + 0.5f, (float)cy + 0.5f, (float)cz + 0.5f) * coarse_size;
}

/* Resolve the active immutable GuidingReadCell for sampling/PDF evaluation.
 * If fine_idx is a newly split fine child (IS_FINE && !TRAINED), transparently fall back to its
 * trained parent coarse fallback cell and coarse voxel center until the child completes its first
 * M-step, preventing 1-wave guiding blackouts and preserving exact NEE/forward MIS parity. */
ccl_device_forceinline const ccl_global GuidingReadCell *guiding_resolve_trained_cell(
    KernelGlobals kg,
    const uint32_t fine_idx,
    const float3 P,
    ccl_private float3 *io_cell_center)
{
#if defined(__KERNEL_GUIDING__)
  if (fine_idx >= kernel_data.integrator.guiding_fine_capacity) {
    return nullptr;
  }
  const ccl_global GuidingReadCell *cell = &kernel_data_array(guiding_cells_read)[fine_idx];
  const uint32_t flags = cell->flags;
  if ((flags & GUIDING_CELL_FLAG_TRAINED) == 0u && (flags & GUIDING_CELL_FLAG_IS_FINE) != 0u) {
    const uint32_t coarse_idx = GUIDING_FLAGS_GET_COARSE(flags);
    if (coarse_idx < kernel_data.integrator.guiding_coarse_capacity) {
      const uint32_t fb_plus1 = atomic_load_uint32(
          &kernel_data_array(guiding_coarse_read)[coarse_idx].fine_fallback_plus1);
      if (fb_plus1 != 0u) {
        if (kernel_data.integrator.train_guiding != 0) {
          atomic_thread_fence_acquire();
        }
        const uint32_t fb_idx = fb_plus1 - 1u;
        if (fb_idx < kernel_data.integrator.guiding_fine_capacity && fb_idx != fine_idx) {
          cell = &kernel_data_array(guiding_cells_read)[fb_idx];
          if (io_cell_center) {
            *io_cell_center = guiding_coarse_center(kg, P, GUIDING_FLAGS_GET_LOD(flags));
          }
        }
      }
    }
  }
  return cell;
#else
  (void)kg;
  (void)fine_idx;
  (void)P;
  (void)io_cell_center;
  return nullptr;
#endif
}

/* --------------------------------------------------------------------------
 * Stack-Local Parallax-Shifted & Analytical Product vMF Surface Distribution
 * -------------------------------------------------------------------------- */

/* Compact packing for stack-local product vMF lobes (cuts GuidingSurfaceDist/GuidingVolumeDist
 * GPU register footprint by ~2.5x-3x with zero bias because sample & PDF share exact decode).
 *  low  16 bits: weight_u16 in [0..65535] (exact sum == 65535 across lobes)
 *  high 16 bits: kappa_u16  in [0..65535] with scale 127.0 (step 0.0079, range [0, 516.0]) */
ccl_device_forceinline uint32_t guiding_pack_kw(const uint32_t weight_u16, const float kappa)
{
  const uint32_t k_u16 = (uint32_t)clamp((int32_t)floorf(kappa * 127.0f + 0.5f), 0, 65535);
  return (weight_u16 & 0xFFFFu) | (k_u16 << 16u);
}

ccl_device_forceinline float guiding_unpack_weight(const uint32_t kw)
{
  return (float)(kw & 0xFFFFu) * (1.0f / 65535.0f);
}

ccl_device_forceinline float guiding_unpack_kappa(const uint32_t kw)
{
  return (float)(kw >> 16u) * (1.0f / 127.0f);
}

/* Quantize normalized lobe weights to exact-sum 16-bit integers (sum == 65535) and pack lobes. */
ccl_device_forceinline void guiding_pack_product_lobes(const ccl_private float3 *mup,
                                                       const ccl_private float *prod_k,
                                                       const ccl_private float *pw,
                                                       const float sum_prod_w,
                                                       ccl_private uint32_t *out_mu_oct,
                                                       ccl_private uint32_t *out_kw)
{
  const float inv_prod = 1.0f / sum_prod_w;
  uint32_t w_u16[GUIDING_VMF_NUM_LOBES];
  uint32_t sum_u16 = 0u;
  int max_k = 0;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    const uint32_t q = (uint32_t)clamp(
        (int32_t)floorf(pw[k] * inv_prod * 65535.0f + 0.5f), 0, 65535);
    w_u16[k] = q;
    sum_u16 += q;
    if (q > w_u16[max_k]) {
      max_k = k;
    }
  }
  const int32_t adjusted = clamp((int32_t)w_u16[max_k] + (65535 - (int32_t)sum_u16), 0, 65535);
  w_u16[max_k] = (uint32_t)adjusted;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    out_mu_oct[k] = guiding_oct_encode(mup[k]);
    out_kw[k] = guiding_pack_kw(w_u16[k], prod_k[k]);
  }
}

struct GuidingSurfaceDist {
  uint32_t prod_mu_oct[GUIDING_VMF_NUM_LOBES];
  uint32_t prod_kw[GUIDING_VMF_NUM_LOBES];

  uint32_t bsdf_mu_oct; /* Representative BSDF lobe mean mu_b (for O(1) exact rad_pdf in RIS) */
  float bsdf_kappa;     /* Representative BSDF lobe kappa_b */
  float prod_norm_Z;    /* Exact sum_k (w_k * I(kappa_k, kappa_b, kappa_p)) */
  float alpha;          /* Online auto-gated guiding probability in [0, ALPHA_MAX] */
  float non_sing_prob;  /* Sum of non-singular BSDF closure weights / total weights */
  bool valid;
};

/* Determine representative BSDF vMF lobe (mu_b, kappa_b) for analytical product IS.
 * Preserves sharp/dominant glossy reflection lobes around R, flips pure transmission/translucent
 * closures onto -N, and falls back to an isotropic sphere lobe (kappa_b == 0.0f) when both front
 * and back hemispheres are active (glass or mixed reflection + transmission) so neither
 * hemisphere is attenuated. */
ccl_device_forceinline void guiding_surface_bsdf_lobe(KernelGlobals kg,
                                                      const ccl_private ShaderData *sd,
                                                      ccl_private float3 *out_mu_b,
                                                      ccl_private float *out_kappa_b,
                                                      ccl_private float *out_non_sing_prob,
                                                      ccl_private float *out_guidable_prob)
{
  const float rough_thresh = kernel_data.integrator.guiding_roughness_threshold;
  float sum_all = 0.0f;
  float sum_non_sing = 0.0f;
  float sum_guidable = 0.0f;
  float sum_diffuse = 0.0f;
  float sum_glossy = 0.0f;
  float sum_glossy_rough2 = 0.0f;
  float sum_trans = 0.0f;
  float sum_glass = 0.0f;
  float3 N_avg = zero_float3();

  for (int i = 0; i < sd->num_closure; ++i) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (!CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      continue;
    }
    const float sw = sc->sample_weight;
    sum_all += sw;
    if (sc->type == CLOSURE_BSDF_HAIR_HUANG_ID) {
      /* bsdf_hair_huang_eval() returns a dummy pdf = 1.0f with un-divided eval while
       * bsdf_hair_huang_sample() returns pre-divided eval, which breaks
       * _surface_shader_bsdf_eval_mis and mixture PDFs if any sibling closure is guided. */
      *out_mu_b = sd->N;
      *out_kappa_b = 2.1885f;
      *out_non_sing_prob = 0.0f;
      *out_guidable_prob = 0.0f;
      return;
    }
    if (!bsdf_is_evaluable_for_guiding(sc)) {
      continue;
    }
    const float r2 = bsdf_get_specular_roughness_squared(sc);
    sum_non_sing += sw;
    N_avg += sc->N * sw;
    if (r2 >= rough_thresh) {
      sum_guidable += sw;
    }
    if (CLOSURE_IS_GLASS(sc->type) || sc->type == CLOSURE_BSDF_HAIR_CHIANG_ID) {
      sum_glass += sw;
    }
    else if (sc->type == CLOSURE_BSDF_TRANSLUCENT_ID ||
             sc->type == CLOSURE_BSDF_ROUGH_TRANSLUCENT_ID ||
             CLOSURE_IS_BSDF_TRANSMISSION(sc->type))
    {
      sum_trans += sw;
    }
    else if (CLOSURE_IS_BSDF_DIFFUSE(sc->type)) {
      sum_diffuse += sw;
    }
    else if (CLOSURE_IS_BSDF_GLOSSY(sc->type)) {
      sum_glossy += sw;
      sum_glossy_rough2 += sw * r2;
    }
  }

  *out_non_sing_prob = (sum_all > 0.0f) ? (sum_non_sing / sum_all) : 0.0f;
  *out_guidable_prob = (sum_all > 0.0f) ? (sum_guidable / sum_all) : 0.0f;

  const float3 N_use = is_zero(N_avg) ? sd->N : safe_normalize(N_avg);
  const float sum_front = sum_diffuse + sum_glossy;
  const float sum_back = sum_trans;
  const float hemi_eps = 1.0e-6f * sum_non_sing;

  if (sum_glass > hemi_eps || (sum_front > hemi_eps && sum_back > hemi_eps)) {
    /* Bidirectional reflection + transmission (glass or mixed front/back closures): use uniform
     * sphere v_b = 1/(4*pi) so neither hemisphere is attenuated. */
    *out_mu_b = N_use;
    *out_kappa_b = 0.0f;
  }
  else if (sum_back > hemi_eps) {
    /* Pure transmission or translucent closure (f(wo) == 0 on +N): flip cosine lobe to -N. */
    *out_mu_b = -N_use;
    *out_kappa_b = 2.1885f;
  }
  else if (sum_glossy > 0.0f) {
    const float mean_r2 = sum_glossy_rough2 / fmaxf(sum_glossy, 1.0e-8f);
    if (sum_glossy >= sum_diffuse || (mean_r2 < 0.04f && sum_glossy >= 0.15f * sum_diffuse)) {
      /* Dominant or sharp glossy reflection lobe (including dielectric glossy floors):
       * align product lobe around mirror reflection vector R. */
      const float3 R = safe_normalize(2.0f * dot(N_use, sd->wi) * N_use - sd->wi);
      *out_mu_b = is_zero(R) ? N_use : R;
      *out_kappa_b = clamp(1.0f / fmaxf(mean_r2, 1.0e-4f), 2.1885f, 256.0f);
    }
    else {
      /* Diffuse-dominated broad surface: cosine hemisphere approximation around +N. */
      *out_mu_b = N_use;
      *out_kappa_b = 2.1885f;
    }
  }
  else {
    /* Cosine hemisphere approximation (exact 1st-moment vMF match to clamped cosine). */
    *out_mu_b = N_use;
    *out_kappa_b = 2.1885f;
  }
}

/* Shared multi-bounce guiding weight guard constants & helpers.
 * 1 / unguided_throughput tracks the exact cumulative product of (p_unguided / q_mix) across
 * prior bounces on this path prefix. Uses Cycles' canonical unclamped sentinel (< FLT_MAX,
 * matching integrator.cpp and adrrs.h) so mixed surface/volume paths always make identical
 * clamped-vs-unclamped decisions. */
ccl_device_forceinline bool guiding_has_indirect_clamp(KernelGlobals kg)
{
  return (kernel_data.integrator.sample_clamp_indirect < FLT_MAX);
}

ccl_device_forceinline bool guiding_weight_guard_eval(const bool has_indirect_clamp,
                                                      const float unguided_throughput,
                                                      ccl_private float *out_taper,
                                                      ccl_private float *out_alpha_cap)
{
  const float ung_lo = has_indirect_clamp ? 0.60f : 0.30f;
  const float ung_hi = has_indirect_clamp ? 0.90f : 0.70f;
  if (!(unguided_throughput > ung_lo)) {
    *out_taper = 0.0f;
    *out_alpha_cap = 0.0f;
    return false;
  }
  *out_taper = smoothstep(ung_lo, ung_hi, unguided_throughput);
  *out_alpha_cap = fmaxf(0.0f, 1.0f - (ung_lo / unguided_throughput) - 1.0e-6f);
  return true;
}

/* Safe update for path.unguided_throughput across guided surface and volume bounces.
 * Any non-finite or non-positive ratio fails safe to the lower clamp (1e-4f), which disables
 * further guiding on this path prefix while keeping Russian Roulette strictly positive and
 * unbiased (never 0.0f, which would trigger an uncompensated hard kill in path_state.h). */
ccl_device_forceinline float guiding_update_unguided_throughput(const float prev_ung,
                                                                const float guided_pdf,
                                                                const float unguided_pdf)
{
  if (!(prev_ung > 0.0f) || !(guided_pdf > 0.0f) || !(unguided_pdf > 0.0f)) {
    return 1.0e-4f;
  }
  const float next_ung = prev_ung * (guided_pdf / unguided_pdf);
  return isfinite_safe(next_ung) ? clamp(next_ung, 1.0e-4f, 1.0e6f) : 1.0e-4f;
}

/* Build parallax-shifted incident radiance lobes and analytical vMF x BSDF product lobes. */
ccl_device_noinline bool guiding_surface_dist_init(KernelGlobals kg,
                                                 const uint32_t cell_handle,
                                                 const float3 P,
                                                 const float3 cell_center,
                                                 const float3 mu_b,
                                                 const float kappa_b,
                                                 const float non_sing_prob,
                                                 const float guidable_prob,
                                                 const float unguided_throughput,
                                                 ccl_private GuidingSurfaceDist *dist)
{
  dist->valid = false;
  dist->alpha = 0.0f;
  dist->prod_norm_Z = 0.0f;
  dist->non_sing_prob = non_sing_prob;

#if defined(__KERNEL_GUIDING__)
  if (cell_handle == GUIDING_CELL_INVALID || non_sing_prob <= 1.0e-6f ||
      guidable_prob <= 1.0e-6f)
  {
    return false;
  }
  /* Cumulative multi-bounce guiding weight guard shared identically with volume guiding:
   * smoothly taper alpha to zero once cumulative boost reaches ~3.3x (unclamped) or ~1.67x
   * (indirect clamped), and bound alpha <= 1 - (ung_lo / unguided_throughput). */
  const bool has_clamp = guiding_has_indirect_clamp(kg);
  float ung_taper = 0.0f;
  float alpha_cap = 0.0f;
  if (!guiding_weight_guard_eval(has_clamp, unguided_throughput, &ung_taper, &alpha_cap)) {
    return false;
  }

  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(cell_handle);
  float3 eff_center = cell_center;
  const ccl_global GuidingReadCell *cell = guiding_resolve_trained_cell(
      kg, fine_idx, P, &eff_center);
  if (cell == nullptr) {
    return false;
  }
  const uint32_t flags = cell->flags;
  if ((flags & GUIDING_CELL_FLAG_TRAINED) == 0u || (flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u) {
    return false;
  }

  const float cell_alpha = cell->guiding_alpha;
  if (cell_alpha <= 1.0e-4f) {
    return false;
  }

  /* Scale alpha by fraction of non-singular closures that are guidable (rough >= threshold),
   * and apply the smooth post-bounce weight guard. */
  const float guidable_frac = clamp(guidable_prob / non_sing_prob, 0.0f, 1.0f);
  const float alpha = clamp(
      cell_alpha * guidable_frac * ung_taper, 0.0f, fminf(GUIDING_ALPHA_MAX, alpha_cap));
  if (alpha <= 1.0e-4f) {
    return false;
  }

  const float3 offset = eff_center - P;
  const uint32_t mu_b_oct = guiding_oct_encode(mu_b);
  dist->bsdf_mu_oct = mu_b_oct;
  dist->bsdf_kappa = kappa_b;
  float3 mup_arr[GUIDING_VMF_NUM_LOBES];
  float prod_k_arr[GUIDING_VMF_NUM_LOBES];
  float pw_arr[GUIDING_VMF_NUM_LOBES];
  float sum_prod_w = 0.0f;

  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    const GuidingVMFLobe lobe = cell->lobes[k];
    float3 mu = guiding_oct_decode(lobe.mu_oct);
    float kappa = clamp(lobe.kappa, GUIDING_KAPPA_MIN, GUIDING_KAPPA_MAX);
    const float w = fmaxf(lobe.weight, 0.0f);

    /* Ruppert et al. (2020) Parallax Shift (infinite sun/sky has inv_mean_dist == 0 => unshifted). */
    if (lobe.inv_mean_dist > 1.0e-5f) {
      const float3 d_vec = mu + offset * lobe.inv_mean_dist;
      const float d_len = len(d_vec);
      if (d_len > 0.15f) {
        mu = d_vec / d_len;
        kappa = clamp(kappa * (d_len * d_len), GUIDING_KAPPA_MIN, GUIDING_KAPPA_MAX);
      }
    }

    float3 mup;
    float prod_k;
    float prod_i;
    if (kappa_b < 1.0e-4f) {
      /* Isotropic / bidirectional BSDF (v_b = 1/(4*pi) across S^2): preserve parallax-shifted
       * incident radiance lobes on both hemispheres without attenuation. */
      mup = mu;
      prod_k = kappa;
      prod_i = M_1_4PI_F;
    }
    else {
      /* Closed-form analytical vMF x BSDF product lobe. */
      const float3 vp = mu * kappa + mu_b * kappa_b;
      const float kp = len(vp);
      mup = (kp > 1.0e-5f) ? (vp / kp) : mu_b;
      prod_k = clamp(kp, GUIDING_KAPPA_MIN, GUIDING_KAPPA_MAX);
      prod_i = guiding_vmf_product_integral(kappa, kappa_b, kp);
    }
    const float pw = w * prod_i;

    mup_arr[k] = mup;
    prod_k_arr[k] = prod_k;
    pw_arr[k] = pw;
    sum_prod_w += pw;
  }

  if (!(sum_prod_w >= 1.0e-6f)) {
    /* Degenerate backside / orthogonal radiance (Z_prod < 1e-6f): fall back cleanly to pure BSDF
     * so NEE MIS and forward sampling stay consistent without glossy RIS weight blow-up. */
    return false;
  }

  dist->prod_norm_Z = sum_prod_w;
  guiding_pack_product_lobes(
      mup_arr, prod_k_arr, pw_arr, sum_prod_w, dist->prod_mu_oct, dist->prod_kw);

  dist->alpha = alpha;
  dist->valid = true;
  return true;
#else
  (void)kg;
  (void)cell_handle;
  (void)P;
  (void)cell_center;
  (void)mu_b;
  (void)kappa_b;
  (void)guidable_prob;
  (void)unguided_throughput;
  return false;
#endif
}

#ifdef __KERNEL_GPU__
ccl_device_noinline
#else
ccl_device_forceinline
#endif
    float guiding_surface_dist_pdf(const ccl_private GuidingSurfaceDist *dist, const float3 wo)
{
  float pdf = 0.0f;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    const uint32_t kw = dist->prod_kw[k];
    if ((kw & 0xFFFFu) != 0u) {
      pdf += guiding_unpack_weight(kw) *
             guiding_vmf_pdf(guiding_oct_decode(dist->prod_mu_oct[k]), guiding_unpack_kappa(kw), wo);
    }
  }
  return pdf;
}

/* Tier 2.4: Exact algebraic product identity for O(1), zero-VRAM-reload incident radiance PDF:
 *   p_rad(wo) * v(wo; mu_b, kappa_b) == prod_norm_Z * p_prod(wo)
 * Replaces 128B global GuidingReadCell reloads + 6 parallax shifts + 6 vMF evaluations per RIS
 * candidate with a single vMF evaluation + divide (exact for diffuse kappa_b = 2.1885 where
 * min v_b = 0.0087 >> 1e-4, and smoothly bounded on glossy backsides). */
ccl_device_forceinline float guiding_surface_dist_rad_pdf_from_prod(
    const ccl_private GuidingSurfaceDist *dist, const float3 wo, const float prod_pdf)
{
  if (dist->prod_norm_Z <= 1.0e-12f) {
    return M_1_4PI_F;
  }
  if (dist->bsdf_kappa < 1.0e-4f) {
    /* Isotropic BSDF lobe (v_b = 1/(4*pi) == prod_norm_Z): p_rad(wo) == prod_pdf directly. */
    return fminf(prod_pdf, GUIDING_KAPPA_MAX * M_1_2PI_F);
  }
  const float v_b = guiding_vmf_pdf(guiding_oct_decode(dist->bsdf_mu_oct), dist->bsdf_kappa, wo);
  return fminf((dist->prod_norm_Z * prod_pdf) / fmaxf(v_b, 1.0e-4f), GUIDING_KAPPA_MAX * M_1_2PI_F);
}

ccl_device_forceinline float guiding_surface_dist_rad_pdf(
    ccl_attr_maybe_unused KernelGlobals kg,
    const ccl_private GuidingSurfaceDist *dist,
    const float3 wo)
{
  return guiding_surface_dist_rad_pdf_from_prod(dist, wo, guiding_surface_dist_pdf(dist, wo));
}

#ifdef __KERNEL_GPU__
ccl_device_noinline
#else
ccl_device_forceinline
#endif
    float guiding_surface_dist_sample(const ccl_private GuidingSurfaceDist *dist,
                                      const float3 u,
                                      ccl_private float3 *wo)
{
  /* Pick lobe k using u.z, tracking the last non-zero-weight lobe so floating-point
   * rounding at u.z -> 1 can never fall through to a zero-weight lobe excluded by eval. */
  int chosen = 0;
  float cdf = 0.0f;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    const uint32_t kw = dist->prod_kw[k];
    if ((kw & 0xFFFFu) != 0u) {
      chosen = k;
      cdf += guiding_unpack_weight(kw);
      if (u.z < cdf) {
        break;
      }
    }
  }
  *wo = guiding_vmf_sample(guiding_oct_decode(dist->prod_mu_oct[chosen]),
                           guiding_unpack_kappa(dist->prod_kw[chosen]),
                           make_float2(u.x, u.y));
  return guiding_surface_dist_pdf(dist, *wo);
}

/* --------------------------------------------------------------------------
 * Streaming Defensive RIS Utilities (Rath et al. 2025)
 * -------------------------------------------------------------------------- */

struct GuidingRISSample {
  float3 rand;
  float2 sampled_roughness;
  float eta{1.0f};
  int label{LABEL_NONE};
  float3 wo;
  float bsdf_pdf{0.0f};
  float guide_pdf{0.0f};
  float ris_target{0.0f};
  float ris_pdf{0.0f};
  float ris_weight{0.0f};

  float incoming_radiance_pdf{0.0f};
  BsdfEval bsdf_eval;
  float avg_bsdf_eval{0.0f};
  Spectrum eval{zero_spectrum()};
};

/* Unbiased Defensive RIS weight for candidate drawn from mixture of BSDF & guiding:
 *   q_mix(w) = (1 - alpha) * p_bsdf(w) + alpha * p_guide_scaled(w)
 *   p_hat(w) = avg(f(w)) * [(1 - alpha) / (2*pi) + alpha * p_rad(w)]
 * Never drops a valid BSDF sample even if guide_pdf underflows at high kappa! */
ccl_device_forceinline bool calculate_ris_target(
    ccl_attr_maybe_unused ccl_private GuidingRISSample *ris_sample,
    ccl_attr_maybe_unused const float alpha)
{
#if defined(__KERNEL_GUIDING__)
  const float q_mix = (1.0f - alpha) * ris_sample->bsdf_pdf + alpha * ris_sample->guide_pdf;
  if (ris_sample->avg_bsdf_eval > 0.0f && q_mix > 1.0e-12f && ris_sample->bsdf_pdf > 0.0f) {
    const float rad_term = (1.0f - alpha) * M_1_2PI_F +
                           alpha * fmaxf(ris_sample->incoming_radiance_pdf, 0.0f);
    ris_sample->ris_target = ris_sample->avg_bsdf_eval * rad_term;
    ris_sample->ris_pdf = q_mix;
    ris_sample->ris_weight = ris_sample->ris_target / q_mix;
    return isfinite_safe(ris_sample->ris_weight) && ris_sample->ris_weight > 0.0f;
  }
  ris_sample->ris_target = 0.0f;
  ris_sample->ris_pdf = 0.0f;
  ris_sample->ris_weight = 0.0f;
  return false;
#else
  return false;
#endif
}

/* --------------------------------------------------------------------------
 * Online Training Splats (E-Step into GuidingWriteStats & GuidingCoarseStats)
 * -------------------------------------------------------------------------- */

/* Progressive hot-cell thinning stride: keeps 100% of samples on sparse/warmup cells (< 256
 * samples/wave) and thins hot cells by 4x/8x/16x with exact weight/count scaling (zero bias). */
ccl_device_forceinline uint32_t guiding_thin_stride(const uint32_t count)
{
  if (count < 256u) {
    return 1u;
  }
  if (count < 1024u) {
    return 4u;
  }
  if (count < 4096u) {
    return 8u;
  }
  return 16u;
}

ccl_device_forceinline bool guiding_thin_accept(const uint32_t stride,
                                                const uint32_t h0,
                                                const uint32_t h1)
{
  if (stride <= 1u) {
    return true;
  }
  uint32_t h = h0 ^ (h1 * 0x9E3779B9u);
  h ^= h >> 16u;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13u;
  return (h & (stride - 1u)) == 0u;
}

ccl_device_forceinline void guiding_inc_queries_thinned(ccl_global GuidingWriteStats *wstats,
                                                        const uint32_t fine_idx,
                                                        const uint32_t seed)
{
  const uint32_t cur_q = atomic_load_uint32(&wstats->num_queries);
  const uint32_t stride = guiding_thin_stride(cur_q);
  if (guiding_thin_accept(stride, fine_idx ^ cur_q, seed)) {
    atomic_fetch_and_add_uint32(&wstats->num_queries, stride);
  }
}

ccl_device_guiding_cold void guiding_splat_radiance(KernelGlobals kg,
                                              const uint32_t cell_handle,
                                              const uint32_t wi_oct,
                                              const float hit_dist,
                                              const float radiance_w_in,
                                              const bool is_indirect,
                                              const float sample_pb = -1.0f,
                                              const float sample_pg = -1.0f)
{
#if defined(__KERNEL_GUIDING__)
  if (!kernel_data.integrator.train_guiding || cell_handle == GUIDING_CELL_INVALID) {
    return;
  }
  if (!isfinite_safe(radiance_w_in) || radiance_w_in <= 1.0e-8f) {
    return;
  }
  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(cell_handle);
  if (fine_idx >= kernel_data.integrator.guiding_fine_capacity) {
    return;
  }

  const ccl_global GuidingReadCell *rcell = &kernel_data_array(guiding_cells_read)[fine_idx];
  const uint32_t flags = rcell->flags;
  if ((flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u) {
    /* Cell already converged to isotropic/uniform illumination and auto-gated off; skip atomics. */
    return;
  }

  ccl_global GuidingWriteStats *wstats = &kernel_data_array(guiding_cells_write)[fine_idx];
  const uint32_t cur_splats = atomic_load_uint32(&wstats->num_splats);
  const uint32_t stride = guiding_thin_stride(cur_splats);
  if (!guiding_thin_accept(stride, fine_idx ^ wi_oct, cur_splats ^ __float_as_uint(radiance_w_in)))
  {
    return;
  }
  const float thin_scale = (float)stride;
  const bool is_trained = (flags & GUIDING_CELL_FLAG_TRAINED) != 0u;

  /* Firefly-safe Huber cap on training weights ONLY (rendering PDF stays 100% unbiased!). */
  float max_w = 1.0e4f;
  if (is_trained && rcell->irradiance_est > 1.0e-4f) {
    max_w = fmaxf(rcell->irradiance_est * 64.0f, 1.0e4f);
  }
  if (guiding_has_indirect_clamp(kg)) {
    max_w = fminf(max_w, kernel_data.integrator.sample_clamp_indirect * 8.0f);
  }
  const float w_raw = fminf(radiance_w_in, max_w);
  const float3 dir = guiding_oct_decode(wi_oct);
  const float inv_d = (hit_dist < GUIDING_DIST_INF * 0.5f && hit_dist > 1.0e-4f) ?
                          fminf(1.0f / hit_dist, 1.0e3f) :
                          0.0f;

  /* Cosine-weighted hemispherical irradiance contribution (unit-albedo diffuse mean radiance). */
  const uint32_t n_oct6 = guiding_key_get_oct6(rcell->key_hi);
  const float3 cell_N = guiding_normal_oct6_decode(n_oct6);
  const float cos_n = ((flags & GUIDING_CELL_FLAG_VOLUME) != 0u) ? 0.25f :
                                                                   fmaxf(dot(dir, cell_N), 0.0f);
  const float irr_raw = w_raw * cos_n * M_1_PI_F;
  const float w = w_raw * thin_scale;
  const float irr_sample = irr_raw * thin_scale;

  atomic_add_and_fetch_float(&wstats->sum_irradiance, irr_sample);
  if (is_indirect) {
    atomic_add_and_fetch_float(&wstats->sum_irradiance_indirect, irr_sample);
  }
  atomic_add_and_fetch_float(&wstats->sum_weight, w);
  atomic_fetch_and_add_uint32(&wstats->num_splats, stride);

  /* Update Tier-1 coarse cell sub-octant log-luminance for lookahead subdivision only while
   * the cell is unsplit and its octant has not yet saturated this wave (saves 2 atomics/splat). */
  if ((flags & GUIDING_CELL_FLAG_IS_FINE) == 0u) {
    const uint32_t coarse_idx = GUIDING_FLAGS_GET_COARSE(flags);
    if (coarse_idx < kernel_data.integrator.guiding_coarse_capacity) {
      const uint32_t oct = GUIDING_HANDLE_GET_OCTANT(cell_handle);
      ccl_global GuidingCoarseStats *cstats = &kernel_data_array(guiding_coarse_write)[coarse_idx];
      if (atomic_load_uint32(&cstats->octant_hit_count[oct]) < 64u) {
        atomic_add_and_fetch_float(&cstats->octant_sum_lum[oct],
                                   logf(1.0f + irr_raw) * 1.44269504f);
        atomic_fetch_and_inc_uint32(&cstats->octant_hit_count[oct]);
      }
    }
  }

  /* E-Step: assign directional splat to vMF lobes. */
  if (!is_trained) {
    /* Cold-start wave 1: partition cleanly across the 6 canonical cube-face axes (+X,-X,+Y,-Y,+Z,-Z)
     * so lobes immediately separate directional modes without collapsing onto lobe 0. */
    const float ax = fabsf(dir.x);
    const float ay = fabsf(dir.y);
    const float az = fabsf(dir.z);
    int lobe_idx;
    if (ax >= ay && ax >= az) {
      lobe_idx = (dir.x >= 0.0f) ? 0 : 1;
    }
    else if (ay >= az) {
      lobe_idx = (dir.y >= 0.0f) ? 2 : 3;
    }
    else {
      lobe_idx = (dir.z >= 0.0f) ? 4 : 5;
    }
    atomic_add_and_fetch_float(&wstats->lobe_sum_w[lobe_idx], w);
    atomic_add_and_fetch_float(&wstats->lobe_sum_x[lobe_idx], w * dir.x);
    atomic_add_and_fetch_float(&wstats->lobe_sum_y[lobe_idx], w * dir.y);
    atomic_add_and_fetch_float(&wstats->lobe_sum_z[lobe_idx], w * dir.z);
    atomic_add_and_fetch_float(&wstats->lobe_sum_inv_d[lobe_idx], w * inv_d);
  }
  else {
    /* Soft EM responsibilities across top-2 lobes (keeps atomic pressure low while splitting modes).
     * When exact per-path (sample_pb, sample_pg) are provided (all guided surface/volume bounces),
     * track_var_alpha uses the exact glossy/transmissive/parallax-shifted proposal densities directly
     * and skips the 6-lobe product-integral fallback; when sample_pb >= 0 && sample_pg < 0 (unguided
     * bounce, Huang hair bypass, or SSS exit), track_var_alpha is skipped cleanly. */
    const bool is_vol_cell = (flags & GUIDING_CELL_FLAG_VOLUME) != 0u;
    const bool has_exact_pdfs = (sample_pb > 0.0f && sample_pg >= 0.0f);
    const bool explicit_unguided = (sample_pb >= 0.0f && sample_pg < 0.0f);
    const bool track_var_alpha = !explicit_unguided && (rcell->guiding_alpha > 0.05f) &&
                                 (irr_raw > 1.0e-7f) && (is_vol_cell || cos_n > 1.0e-4f);
    const bool need_cell_pdf_fallback = track_var_alpha && !has_exact_pdfs;
    int best0 = 0;
    int best1 = 1;
    float p0 = -1.0f;
    float p1 = -1.0f;
    float p_rad_sum = 0.0f;
    float z_prod_sum = 0.0f;
    for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
      const GuidingVMFLobe lobe = rcell->lobes[k];
      const float3 lmu = guiding_oct_decode(lobe.mu_oct);
      const float pk = lobe.weight * guiding_vmf_pdf(lmu, lobe.kappa, dir);
      if (need_cell_pdf_fallback && lobe.weight > 0.0f) {
        p_rad_sum += pk;
        if (!is_vol_cell) {
          const float kp = len(lmu * lobe.kappa + cell_N * 2.1885f);
          z_prod_sum += lobe.weight * guiding_vmf_product_integral(lobe.kappa, 2.1885f, kp);
        }
      }
      if (pk > p0) {
        p1 = p0;
        best1 = best0;
        p0 = pk;
        best0 = k;
      }
      else if (pk > p1) {
        p1 = pk;
        best1 = k;
      }
    }

    if (track_var_alpha && (has_exact_pdfs || is_vol_cell || z_prod_sum > 1.0e-8f)) {
      const float alpha0 = rcell->guiding_alpha;
      const float p_b = has_exact_pdfs ? sample_pb :
                                         (is_vol_cell ? M_1_4PI_F : (cos_n * M_1_PI_F));
      const float p_g = has_exact_pdfs ?
                            sample_pg :
                            (is_vol_cell ?
                                 p_rad_sum :
                                 ((p_rad_sum * guiding_vmf_pdf(cell_N, 2.1885f, dir)) /
                                  z_prod_sum));
      const float q_a0 = (1.0f - alpha0) * p_b + alpha0 * p_g;
      if (q_a0 > 1.0e-5f) {
        const float r_var = (p_b - p_g) / q_a0;
        const float uncap_fac = (q_a0 < M_1_4PI_F) ? (M_1_4PI_F / q_a0) : 1.0f;
        const float scale_E = fmaxf(
            rcell->indirect_irradiance_est, fmaxf(rcell->irradiance_est * 0.25f, 1.0e-3f));
        /* Symmetric winsorization <= 256.0f guards only against FP32 square overflow (256^2=65536)
         * without asymmetrically truncating defensive-tail fireflies that must yield S'(a0) > 0. */
        const float y_norm = fminf((irr_raw * uncap_fac) / scale_E, 256.0f);
        const float y2 = (y_norm * y_norm) * thin_scale;
        atomic_add_and_fetch_float(&wstats->sum_irradiance_sq, y2);
        atomic_add_and_fetch_float(&wstats->sum_irradiance_sq_guided, y2 * r_var);
        atomic_add_and_fetch_float(&wstats->sum_irradiance_sq_bsdf, y2 * r_var * r_var);
      }
    }

    const float psum = p0 + fmaxf(p1, 0.0f);
    if (psum > 1.0e-12f) {
      const float r0 = p0 / psum;
      const float r1 = 1.0f - r0;
      const bool split_second = (r1 > 0.12f && best1 != best0);
      const float w0 = split_second ? (w * r0) : w;
      atomic_add_and_fetch_float(&wstats->lobe_sum_w[best0], w0);
      atomic_add_and_fetch_float(&wstats->lobe_sum_x[best0], w0 * dir.x);
      atomic_add_and_fetch_float(&wstats->lobe_sum_y[best0], w0 * dir.y);
      atomic_add_and_fetch_float(&wstats->lobe_sum_z[best0], w0 * dir.z);
      atomic_add_and_fetch_float(&wstats->lobe_sum_inv_d[best0], w0 * inv_d);
      if (split_second) {
        const float w1 = w * r1;
        atomic_add_and_fetch_float(&wstats->lobe_sum_w[best1], w1);
        atomic_add_and_fetch_float(&wstats->lobe_sum_x[best1], w1 * dir.x);
        atomic_add_and_fetch_float(&wstats->lobe_sum_y[best1], w1 * dir.y);
        atomic_add_and_fetch_float(&wstats->lobe_sum_z[best1], w1 * dir.z);
        atomic_add_and_fetch_float(&wstats->lobe_sum_inv_d[best1], w1 * inv_d);
      }
    }
    else {
      /* Direction landed in zero-density tail of all lobes: assign to lowest-weight lobe to capture it. */
      int min_k = 0;
      float min_w = rcell->lobes[0].weight;
      for (int k = 1; k < GUIDING_VMF_NUM_LOBES; ++k) {
        if (rcell->lobes[k].weight < min_w) {
          min_w = rcell->lobes[k].weight;
          min_k = k;
        }
      }
      atomic_add_and_fetch_float(&wstats->lobe_sum_w[min_k], w);
      atomic_add_and_fetch_float(&wstats->lobe_sum_x[min_k], w * dir.x);
      atomic_add_and_fetch_float(&wstats->lobe_sum_y[min_k], w * dir.y);
      atomic_add_and_fetch_float(&wstats->lobe_sum_z[min_k], w * dir.z);
      atomic_add_and_fetch_float(&wstats->lobe_sum_inv_d[min_k], w * inv_d);
    }
  }
#else
  (void)kg;
  (void)cell_handle;
  (void)wi_oct;
  (void)hit_dist;
  (void)radiance_w_in;
  (void)is_indirect;
#endif
}

/* --------------------------------------------------------------------------
 * Post-Wave Coherent Compute Kernels (M-Step & Coarse Lookahead Subdivision)
 * -------------------------------------------------------------------------- */

/* Tier-1 Lookahead Illumination Subdivision update (Zheng et al. 2026). */
ccl_device void integrator_guiding_update_coarse(KernelGlobals kg,
                                                 const int work_idx,
                                                 const float split_thresh)
{
#if defined(__KERNEL_GUIDING__)
  uint32_t coarse_idx = (uint32_t)work_idx;
  if (kernel_data.integrator.guiding_use_active_list != 0) {
    coarse_idx = kernel_data_array(guiding_active_coarse)[work_idx];
  }
  if (coarse_idx >= kernel_data.integrator.guiding_coarse_capacity) {
    return;
  }
  ccl_global GuidingCoarseCell *cell = &kernel_data_array(guiding_coarse_read)[coarse_idx];
  const uint32_t kl = cell->key_lo;
  if (kl == GUIDING_KEY_EMPTY || kl == GUIDING_KEY_LOCKED) {
    return;
  }

  ccl_global GuidingCoarseStats *stats = &kernel_data_array(guiding_coarse_write)[coarse_idx];
  uint32_t mask_and_hits = cell->fine_subdiv_mask;
  uint32_t subdiv_bits = mask_and_hits & 0xFFu;
  uint32_t total_hits = mask_and_hits >> 8u;

  int populated = 0;
  float min_lum = 1.0e30f;
  float max_lum = -1.0f;
  uint32_t populated_mask = 0u;

  for (uint32_t o = 0u; o < 8u; ++o) {
    const uint32_t h = stats->octant_hit_count[o];
    const float sum_l = stats->octant_sum_lum[o];
    stats->octant_hit_count[o] = 0u;
    stats->octant_sum_lum[o] = 0.0f;

    float prev_lum = guiding_unpack_log_lum(cell->octant_lum_fp16[o]);
    if (h > 0u) {
      const float wave_lum = sum_l / (float)h;
      prev_lum = (prev_lum > 0.0f) ? (0.5f * prev_lum + 0.5f * wave_lum) : wave_lum;
      cell->octant_lum_fp16[o] = guiding_pack_log_lum(prev_lum);
      total_hits = min(total_hits + h, 0x00FFFFFFu);
    }
    if (prev_lum > 0.0f && (h >= GUIDING_MIN_OCTANT_HITS || total_hits >= GUIDING_MIN_OCTANT_HITS * 4u)) {
      min_lum = fminf(min_lum, prev_lum);
      max_lum = fmaxf(max_lum, prev_lum);
      populated_mask |= (1u << o);
      populated++;
    }
  }

  if (populated >= 2 && (max_lum - min_lum) > split_thresh) {
    subdiv_bits |= populated_mask;
  }

  cell->fine_subdiv_mask = (subdiv_bits & 0xFFu) | (total_hits << 8u);
#else
  (void)kg;
  (void)work_idx;
  (void)split_thresh;
#endif
}

ccl_device_forceinline void guiding_em_record_summary(KernelGlobals kg,
                                                      const ccl_global GuidingReadCell *cell,
                                                      const bool is_sss_cell,
                                                      const bool converged)
{
#ifndef __KERNEL_GPU__
  if (kg->guiding_em_summary.data == nullptr) {
    return;
  }
#endif
  ccl_global uint *summary = kernel_data_array(guiding_em_summary);
  if (is_sss_cell) {
    atomic_fetch_and_inc_uint32(&summary[GUIDING_EM_SUMMARY_SSS_ACTIVE]);
    if (converged) {
      atomic_fetch_and_inc_uint32(&summary[GUIDING_EM_SUMMARY_SSS_CONVERGED]);
    }
  }
  if (cell->light_tree_vis_mask != 0xFFFFFFFFu) {
    atomic_fetch_and_inc_uint32(&summary[GUIDING_EM_SUMMARY_VIS_OCCLUDED]);
  }
  const uint32_t f = cell->flags;
  if ((f & GUIDING_CELL_FLAG_TRAINED) == 0u || cell->sample_count < 12.0f) {
    return;
  }
  const bool is_vol = (cell->key_hi & (1u << 29u)) != 0u;
  if (is_vol) {
    if (!is_sss_cell) {
      atomic_fetch_and_inc_uint32(&summary[GUIDING_EM_SUMMARY_VOL_TRAINED]);
      if ((f & GUIDING_CELL_FLAG_GATED_OFF) != 0u || cell->guiding_alpha <= 1.0e-4f) {
        atomic_fetch_and_inc_uint32(&summary[GUIDING_EM_SUMMARY_VOL_GATED_OFF]);
      }
      if (converged) {
        atomic_fetch_and_inc_uint32(&summary[GUIDING_EM_SUMMARY_VOL_CONVERGED]);
      }
    }
  }
  else {
    atomic_fetch_and_inc_uint32(&summary[GUIDING_EM_SUMMARY_SURF_TRAINED]);
    if ((f & GUIDING_CELL_FLAG_GATED_OFF) != 0u || cell->guiding_alpha <= 1.0e-4f) {
      atomic_fetch_and_inc_uint32(&summary[GUIDING_EM_SUMMARY_SURF_GATED_OFF]);
    }
    if (converged) {
      atomic_fetch_and_inc_uint32(&summary[GUIDING_EM_SUMMARY_SURF_CONVERGED]);
    }
  }
}

/* Tier-2 Incremental MAP-EM M-Step + KL-Divergence Auto-Gating. */
ccl_device void integrator_guiding_update_em(KernelGlobals kg,
                                             const int work_idx,
                                             const int completed_samples)
{
#if defined(__KERNEL_GUIDING__)
  uint32_t fine_idx = (uint32_t)work_idx;
  if (kernel_data.integrator.guiding_use_active_list != 0) {
    fine_idx = kernel_data_array(guiding_active_fine)[work_idx];
  }
  if (fine_idx >= kernel_data.integrator.guiding_fine_capacity) {
    return;
  }
  ccl_global GuidingReadCell *cell = &kernel_data_array(guiding_cells_read)[fine_idx];
  const uint32_t kl = cell->key_lo;
  if (kl == GUIDING_KEY_EMPTY || kl == GUIDING_KEY_LOCKED) {
    return;
  }

  /* Barrier-separated Pass 2 (completed_samples < 0): fine children (IS_FINE != 0) inherit
   * (1) warm-start vMF lobes/irradiance/alpha when still untrained (unconditionally, even with
   * light tree disabled), and (2) unmeasured visibility lanes (raw_att == 0) + 0/10
   * proven-occluded seed when light tree is enabled, from finalized read-only coarse parent
   * cells (IS_FINE == 0). Because {IS_FINE != 0} and {IS_FINE == 0} are strictly disjoint and
   * this pass runs after a full CPU/GPU barrier following Pass 1, there is zero aliasing, zero
   * cross-cell EM race, and guiding_cells_read / guiding_vis_read / light_tree_vis_mask remain
   * 100% barrier-immutable during SHADE_SURFACE rendering. */
  if (completed_samples < 0) {
    const uint32_t cell_flags = cell->flags;
    if ((cell_flags & GUIDING_CELL_FLAG_IS_FINE) == 0u) {
      return;
    }
    const uint32_t coarse_idx = GUIDING_FLAGS_GET_COARSE(cell_flags);
    if (coarse_idx >= kernel_data.integrator.guiding_coarse_capacity) {
      return;
    }
    const uint32_t fb_plus1 =
        kernel_data_array(guiding_coarse_read)[coarse_idx].fine_fallback_plus1;
    if (fb_plus1 == 0u) {
      return;
    }
    const uint32_t fb_idx = fb_plus1 - 1u;
    if (fb_idx >= kernel_data.integrator.guiding_fine_capacity || fb_idx == fine_idx) {
      return;
    }

    if ((cell_flags & GUIDING_CELL_FLAG_TRAINED) == 0u) {
      const ccl_global GuidingReadCell *parent =
          &kernel_data_array(guiding_cells_read)[fb_idx];
      if ((parent->flags & GUIDING_CELL_FLAG_TRAINED) != 0u) {
        for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
          cell->lobes[k] = parent->lobes[k];
        }
        cell->irradiance_est = parent->irradiance_est;
        cell->indirect_irradiance_est = parent->indirect_irradiance_est;
        cell->guiding_alpha = parent->guiding_alpha;
        cell->sample_count = fminf(parent->sample_count * 0.25f, 8.0f);
        cell->flags = (cell_flags | GUIDING_CELL_FLAG_TRAINED) |
                      (parent->flags & GUIDING_CELL_FLAG_GATED_OFF);
      }
    }

    if (!kernel_data.integrator.use_light_tree) {
      return;
    }
    const uint32_t pmask = kernel_data_array(guiding_cells_read)[fb_idx].light_tree_vis_mask;
    if (pmask == 0xFFFFFFFFu) {
      return;
    }

    GuidingVisRead pvis = {{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}};
    bool have_vis_read = true;
#  ifndef __KERNEL_GPU__
    if (kg->guiding_vis_read.data == nullptr) {
      have_vis_read = false;
      for (uint32_t c = 0u; c < 32u; ++c) {
        if ((pmask & (1u << c)) == 0u) {
          pvis.words[c >> 3u] &= ~(0xFu << ((c & 7u) * 4u));
        }
      }
    }
    else
#  endif
    {
      pvis = kernel_data_array(guiding_vis_read)[fb_idx];
    }

    uint32_t cmask = cell->light_tree_vis_mask;
    GuidingVisRead cvis = {{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}};
    if (cmask != 0xFFFFFFFFu) {
      if (have_vis_read) {
        cvis = kernel_data_array(guiding_vis_read)[fine_idx];
      }
      else {
        for (uint32_t c = 0u; c < 32u; ++c) {
          if ((cmask & (1u << c)) == 0u) {
            cvis.words[c >> 3u] &= ~(0xFu << ((c & 7u) * 4u));
          }
        }
      }
    }

    ccl_global GuidingVisStats *vstats = &kernel_data_array(guiding_vis_stats)[fine_idx];
    bool any_inherited = false;
    for (uint32_t w = 0u; w < 8u; ++w) {
      uint32_t word = vstats->cluster_bytes[w];
      bool word_modified = false;
      const uint32_t rw = w >> 1u;
      const uint32_t rshift_base = (w & 1u) * 16u;
      for (uint32_t lane = 0u; lane < 4u; ++lane) {
        const uint32_t raw_att = (word >> (lane * 8u)) & 0x0Fu;
        if (raw_att != 0u) {
          continue;
        }
        const uint32_t nshift = rshift_base + lane * 4u;
        const uint32_t pq = (pvis.words[rw] >> nshift) & 0xFu;
        if (pq < 15u) {
          const uint32_t c = w * 4u + lane;
          cvis.words[rw] = (cvis.words[rw] & ~(0xFu << nshift)) | (pq << nshift);
          cmask &= ~(1u << c);
          any_inherited = true;
          if (pq == 0u) {
            word = (word & ~(0xFFu << (lane * 8u))) | (GUIDING_VIS_MIN_MISSES << (lane * 8u));
            word_modified = true;
          }
        }
      }
      if (word_modified) {
        vstats->cluster_bytes[w] = word;
      }
    }

    if (any_inherited) {
      uint32_t min_q = 15u;
      uint32_t max_q = 0u;
      for (uint32_t c = 0u; c < 32u; ++c) {
        const uint32_t q = (cvis.words[c >> 3u] >> ((c & 7u) * 4u)) & 0xFu;
        min_q = min(min_q, q);
        max_q = max(max_q, q);
      }
      if (min_q == max_q) {
        cmask = 0xFFFFFFFFu;
      }
      else if (have_vis_read) {
        kernel_data_array(guiding_vis_read)[fine_idx] = cvis;
      }
      cell->light_tree_vis_mask = cmask;
    }
    return;
  }

  /* P3.2 / Tier 2.3 4-Bit Fractional Light-Tree Visibility Sketch M-Step:
   * Update immutable read-table bitmask + 32x4-bit fractional visibility nibbles BEFORE any early
   * returns for vMF splats, so bounce-0 direct-light and KL-gated cells still prune occluded and
   * partially occluded light clusters smoothly in [GUIDING_LIGHT_VIS_FLOOR, 1.0]. */
  if (kernel_data.integrator.use_light_tree) {
    ccl_global GuidingVisStats *vstats = &kernel_data_array(guiding_vis_stats)[fine_idx];
    uint32_t new_vis_mask = 0xFFFFFFFFu;
    GuidingVisRead vis_q = {{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}};

    /* Pass 1: compute per-cluster Cauchy-Schwarz fractional visibility weight sqrt(p_vis)
     * and track max_vis_w across proven-visible (eff_pas > 0) clusters in this cell.
     * Normalizing proven-visible weights by max_vis_w preserves the exact Cauchy-Schwarz
     * sqrt(p_i)/sqrt(p_j) allocation between partially- and fully-visible clusters while
     * maintaining the full 20:1 pruning contrast against proven-occluded (0/10+) clusters
     * even when a visible light shares a light-tree leaf with occluded neighbors.
     * Strictly per-cell (no cross-cell reads/writes); fine children inherit unmeasured parent
     * lanes in barrier-separated Pass 2 (completed_samples < 0). */
    float raw_w[32];
    uint8_t raw_state[32]; /* 0 = untested (q=15), 1 = proven occluded (q=0), 2 = pas>0, 3 = 0-pass soft */
    float max_vis_w = 0.0f;
    bool any_stats = false;
    for (uint32_t w = 0u; w < 8u; ++w) {
      const uint32_t word = atomic_load_uint32(&vstats->cluster_bytes[w]);
      const uint32_t base = w * 4u;
      if (word == 0u) {
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
          raw_w[base + lane] = 1.0f;
          raw_state[base + lane] = 0u;
        }
        continue;
      }
      any_stats = true;
      uint32_t aged_word = word;
      bool any_aged = false;
      for (uint32_t lane = 0u; lane < 4u; ++lane) {
        const uint32_t b = (word >> (lane * 8u)) & 0xFFu;
        const uint32_t eff_att = b & 0x0Fu;
        const uint32_t eff_pas = (b >> 4u) & 0x0Fu;
        /* Wave aging: halve saturated bytes (att >= 12) after reading so visibility converges
         * smoothly across waves instead of locking permanently at the first 15 rays. For
         * zero-pass proven-occluded lanes (eff_pas == 0), clamp aged_att to at least
         * GUIDING_VIS_MIN_MISSES (10) so 0-hit exploration waves preserve full 20:1 pruning
         * (q == 0) while still reopening 5 fresh trial slots per wave. */
        if (eff_att >= 12u) {
          uint32_t aged_att = (eff_att + 1u) >> 1u;
          const uint32_t aged_pas = (eff_pas + 1u) >> 1u;
          if (aged_pas == 0u && aged_att < GUIDING_VIS_MIN_MISSES) {
            aged_att = GUIDING_VIS_MIN_MISSES;
          }
          const uint32_t aged_b = (aged_pas << 4u) | aged_att;
          aged_word = (aged_word & ~(0xFFu << (lane * 8u))) | (aged_b << (lane * 8u));
          any_aged = true;
        }
        if (eff_att < GUIDING_VIS_MIN_SAMPLES) {
          raw_w[base + lane] = 1.0f;
          raw_state[base + lane] = 0u;
        }
        else if (eff_att >= GUIDING_VIS_MIN_MISSES && eff_pas == 0u) {
          raw_w[base + lane] = 0.0f;
          raw_state[base + lane] = 1u;
        }
        else {
          const float p_vis = ((float)eff_pas + 0.75f) / ((float)eff_att + 1.5f);
          const float w_vis = safe_sqrtf(p_vis);
          raw_w[base + lane] = w_vis;
          if (eff_pas > 0u) {
            raw_state[base + lane] = 2u;
            max_vis_w = fmaxf(max_vis_w, w_vis);
          }
          else {
            raw_state[base + lane] = 3u;
          }
        }
      }
      if (any_aged) {
        atomic_store_uint32(&vstats->cluster_bytes[w], aged_word);
      }
    }

    if (any_stats) {
      const float inv_max_vis_w = (max_vis_w > 1.0e-4f) ? (1.0f / max_vis_w) : 1.0f;
      uint32_t min_q = 15u;
      uint32_t max_q = 0u;
      for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t base = w * 4u;
        const uint32_t rw = w >> 1u;
        const uint32_t rshift_base = (w & 1u) * 16u;
        uint32_t nib_pack = 0u;
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
          const uint32_t c = base + lane;
          const uint8_t st = raw_state[c];
          uint32_t q = 15u;
          if (st == 1u) {
            q = 0u;
          }
          else if (st == 2u) {
            const float w_norm = fminf(raw_w[c] * inv_max_vis_w, 1.0f);
            const float norm_v = (w_norm - GUIDING_LIGHT_VIS_FLOOR) /
                                 (1.0f - GUIDING_LIGHT_VIS_FLOOR);
            q = (uint32_t)clamp((int32_t)floorf(norm_v * 15.0f + 0.5f), 1, 15);
          }
          else if (st == 3u) {
            const float norm_v = (raw_w[c] - GUIDING_LIGHT_VIS_FLOOR) /
                                 (1.0f - GUIDING_LIGHT_VIS_FLOOR);
            q = (uint32_t)clamp((int32_t)floorf(norm_v * 15.0f + 0.5f), 1, 15);
          }
          if (q < 15u) {
            new_vis_mask &= ~(1u << c);
          }
          min_q = min(min_q, q);
          max_q = max(max_q, q);
          nib_pack |= (q << (lane * 4u));
        }
        const uint32_t half_mask = 0xFFFFu << rshift_base;
        vis_q.words[rw] = (vis_q.words[rw] & ~half_mask) | (nib_pack << rshift_base);
      }
      /* If every cluster has identical visibility (e.g. 1-light scene or all-occluded cell),
       * light-tree reweighting is a no-op -> keep fast-path mask 0xFFFFFFFFu (zero VRAM reads). */
      if (min_q == max_q) {
        new_vis_mask = 0xFFFFFFFFu;
        vis_q.words[0] = 0xFFFFFFFFu;
        vis_q.words[1] = 0xFFFFFFFFu;
        vis_q.words[2] = 0xFFFFFFFFu;
        vis_q.words[3] = 0xFFFFFFFFu;
      }
      if (new_vis_mask != 0xFFFFFFFFu) {
#  ifndef __KERNEL_GPU__
        if (kg->guiding_vis_read.data != nullptr)
#  endif
        {
          kernel_data_array(guiding_vis_read)[fine_idx] = vis_q;
        }
      }
    }
    cell->light_tree_vis_mask = new_vis_mask;
  }

  ccl_global GuidingWriteStats *stats = &kernel_data_array(guiding_cells_write)[fine_idx];

  /* Snapshot and clear stats atomically-free (coherent post-wave barrier). */
  float sw[GUIDING_VMF_NUM_LOBES];
  float sx[GUIDING_VMF_NUM_LOBES];
  float sy[GUIDING_VMF_NUM_LOBES];
  float sz[GUIDING_VMF_NUM_LOBES];
  float sid[GUIDING_VMF_NUM_LOBES];
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    sw[k] = stats->lobe_sum_w[k];
    sx[k] = stats->lobe_sum_x[k];
    sy[k] = stats->lobe_sum_y[k];
    sz[k] = stats->lobe_sum_z[k];
    sid[k] = stats->lobe_sum_inv_d[k];
    stats->lobe_sum_w[k] = 0.0f;
    stats->lobe_sum_x[k] = 0.0f;
    stats->lobe_sum_y[k] = 0.0f;
    stats->lobe_sum_z[k] = 0.0f;
    stats->lobe_sum_inv_d[k] = 0.0f;
  }
  const float wave_sum_irr = stats->sum_irradiance;
  const float wave_sum_irr_ind = stats->sum_irradiance_indirect;
  const float wave_var_s0 = stats->sum_irradiance_sq;
  const float wave_var_g = stats->sum_irradiance_sq_guided;
  const float wave_var_h2 = stats->sum_irradiance_sq_bsdf;
  const float wave_sum_w = stats->sum_weight;
  const uint32_t wave_splats = stats->num_splats;
  const uint32_t wave_queries = stats->num_queries;
  const bool is_sss_cell = (stats->sss_queries != 0u);
  stats->sum_irradiance = 0.0f;
  stats->sum_irradiance_indirect = 0.0f;
  stats->sum_irradiance_sq = 0.0f;
  stats->sum_irradiance_sq_guided = 0.0f;
  stats->sum_irradiance_sq_bsdf = 0.0f;
  stats->sum_weight = 0.0f;
  stats->num_splats = 0u;
  stats->num_queries = 0u;

  const uint32_t flags = cell->flags;
  const bool was_trained = (flags & GUIDING_CELL_FLAG_TRAINED) != 0u;
  const float prev_irr_est = cell->irradiance_est;
  const float prev_alpha = cell->guiding_alpha;

  if (wave_splats == 0u && wave_queries == 0u) {
    /* Idle / off-screen cell this wave: keep world-space cache warm across camera orbits without
     * polluting the current-view EM summary (prevents off-screen exterior GATED_OFF cells from
     * disabling guiding when panning into an interior room). Untrained fine children are
     * warm-started from finalized parents in barrier-separated Pass 2 (completed_samples < 0). */
    return;
  }

  if ((flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u) {
    /* On-screen touched GATED_OFF cell (marked via num_queries = 1): preserve finalized cache
     * fields and report into the active-view EM summary so scene-level auto-gating still fires
     * on open-sky views without atomic contention or cache corruption. */
    guiding_em_record_summary(kg, cell, is_sss_cell, was_trained);
    return;
  }

  /* Update irradiance estimates (ADRRS + multi-bounce bootstrap).
   * Normalize per-query (not per-splat) whenever wave_queries > 0 so dual NEE + bootstrap splats
   * from a single path vertex do not halve irradiance_est and indirect_irradiance_est. */
  const float old_n = cell->sample_count;
  const float new_n = (wave_queries > 0u) ? fmaxf((float)wave_queries, 1.0f) : (float)wave_splats;
  const float forget = (old_n > 0.0f) ?
                           powf(old_n / fmaxf(old_n + new_n, 1.0f), GUIDING_EM_FORGET_POWER - 1.0f) :
                           0.0f;
  const float eff_old_n = old_n * forget;
  const float tot_n = eff_old_n + new_n;

  if (tot_n > 0.0f) {
    const float wave_E = wave_sum_irr / fmaxf(new_n, 1.0f);
    const float wave_E_ind = wave_sum_irr_ind / fmaxf(new_n, 1.0f);
    cell->irradiance_est = (eff_old_n * cell->irradiance_est + new_n * wave_E) / tot_n;
    cell->indirect_irradiance_est =
        (eff_old_n * cell->indirect_irradiance_est + new_n * wave_E_ind) / tot_n;
    cell->sample_count = fminf(tot_n, 1.0e5f);
  }

  if (!was_trained && wave_splats < GUIDING_MIN_TRAIN_SPLATS) {
    guiding_em_record_summary(kg, cell, is_sss_cell, false);
    return;
  }
  if (wave_sum_w <= 1.0e-12f && !was_trained) {
    guiding_em_record_summary(kg, cell, is_sss_cell, false);
    return;
  }

  /* Reconstruct prior sufficient statistics from current lobes (if trained) and blend with wave.
   * Use avg_splat_w (exact lobe_sum_w units) rather than irradiance_est so adding direct NEE to
   * irradiance_est for ADRRS total-radiance reference never inflates directional EM priors. */
  const float avg_splat_w = (wave_splats > 0u) ? (wave_sum_w / (float)wave_splats) :
                                                 fmaxf(cell->indirect_irradiance_est, 1.0e-3f);
  const float old_total_w = was_trained ? (eff_old_n * fmaxf(avg_splat_w, 1.0e-4f)) : 0.0f;
  const float kappa_prior = GUIDING_KAPPA_PRIOR_STRENGTH * avg_splat_w;

  const float3 kCanonAxes[6] = {
      make_float3(1.0f, 0.0f, 0.0f),
      make_float3(-1.0f, 0.0f, 0.0f),
      make_float3(0.0f, 1.0f, 0.0f),
      make_float3(0.0f, -1.0f, 0.0f),
      make_float3(0.0f, 0.0f, 1.0f),
      make_float3(0.0f, 0.0f, -1.0f),
  };

  float lobe_w[GUIDING_VMF_NUM_LOBES];
  float3 lobe_mu[GUIDING_VMF_NUM_LOBES];
  float lobe_k[GUIDING_VMF_NUM_LOBES];
  float lobe_inv_d[GUIDING_VMF_NUM_LOBES];
  float sum_tot_w = 0.0f;

  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    float prev_w = 0.0f;
    float3 prev_vec = zero_float3();
    float prev_inv_d = 0.0f;
    float3 fallback_mu = kCanonAxes[k];

    if (was_trained) {
      const GuidingVMFLobe old_l = cell->lobes[k];
      fallback_mu = guiding_oct_decode(old_l.mu_oct);
      prev_w = old_total_w * old_l.weight;
      prev_vec = fallback_mu * (prev_w * guiding_vmf_A3(old_l.kappa));
      prev_inv_d = prev_w * old_l.inv_mean_dist;
    }

    const float tw = prev_w + sw[k];
    const float3 tvec = prev_vec + make_float3(sx[k], sy[k], sz[k]);
    const float tid = prev_inv_d + sid[k];
    const float tlen = len(tvec);

    lobe_w[k] = tw;
    sum_tot_w += tw;
    if (tlen > 1.0e-8f && tw > 1.0e-8f) {
      lobe_mu[k] = tvec / tlen;
      const float r_map = tlen / (tw + kappa_prior);
      lobe_k[k] = guiding_vmf_inv_A3(r_map);
      lobe_inv_d[k] = clamp(tid / tw, 0.0f, 1.0e3f);
    }
    else {
      lobe_mu[k] = fallback_mu;
      lobe_k[k] = GUIDING_KAPPA_MIN;
      lobe_inv_d[k] = 0.0f;
    }
  }

  if (sum_tot_w <= 1.0e-12f) {
    guiding_em_record_summary(kg, cell, is_sss_cell, false);
    return;
  }

  /* MAP-EM Dirichlet weight normalization. */
  const float dir_prior = GUIDING_WEIGHT_DIRICHLET_PRIOR * sum_tot_w;
  const float norm_denom = sum_tot_w + (float)GUIDING_VMF_NUM_LOBES * dir_prior;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    lobe_w[k] = (lobe_w[k] + dir_prior) / norm_denom;
  }

  /* Lobe revitalization: split a dominant broad lobe into any near-empty lobe slot. */
  int min_idx = 0;
  int max_idx = 0;
  for (int k = 1; k < GUIDING_VMF_NUM_LOBES; ++k) {
    if (lobe_w[k] < lobe_w[min_idx]) {
      min_idx = k;
    }
    if (lobe_w[k] > lobe_w[max_idx]) {
      max_idx = k;
    }
  }
  if (min_idx != max_idx && lobe_w[min_idx] < 0.01f && lobe_w[max_idx] > 0.35f &&
      lobe_k[max_idx] < 6.0f)
  {
    float3 T, B;
    make_orthonormals(lobe_mu[max_idx], &T, &B);
    const float3 base_mu = lobe_mu[max_idx];
    const float split_w = 0.5f * (lobe_w[max_idx] + lobe_w[min_idx]);
    lobe_mu[max_idx] = safe_normalize(base_mu + 0.25f * T);
    lobe_mu[min_idx] = safe_normalize(base_mu - 0.25f * T);
    lobe_w[max_idx] = split_w;
    lobe_w[min_idx] = split_w;
    lobe_k[min_idx] = fminf(lobe_k[max_idx] * 1.5f, GUIDING_KAPPA_MAX);
    lobe_k[max_idx] = lobe_k[min_idx];
    lobe_inv_d[min_idx] = lobe_inv_d[max_idx];
  }

  /* Write updated lobes into read table. */
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    cell->lobes[k].mu_oct = guiding_oct_encode(lobe_mu[k]);
    cell->lobes[k].kappa = lobe_k[k];
    cell->lobes[k].weight = lobe_w[k];
    cell->lobes[k].inv_mean_dist = lobe_inv_d[k];
  }

  /* Compute mixture KL-divergence D_KL(P_vMF || P_baseline) for auto-gating using a 5-point
   * unscented quadrature per lobe (apex weight 1/3 + 4 ring points at cos_theta=(3*A3(k)-1)/2
   * with weight 1/6 each). This is exact for any isolated vMF lobe (kappa in [0, 512]) and
   * measures the true information gain over unguided sampling:
   *  - Surface cells compare against the cosine hemisphere max(w.N, 0.05)/pi that diffuse BSDF
   *    sampling already provides for free (so uniform/zenith open skies yield ~0.00-0.05 nats
   *    and auto-gate OFF, while grazing/off-axis doorways & bounce slits yield 0.3-5.0+ nats).
   *  - Volume cells compare against the isotropic full sphere 1/(4*pi). */
  const bool is_vol_cell = (cell->key_hi & (1u << 29u)) != 0u;
  const float3 cell_N = guiding_normal_oct6_decode(guiding_key_get_oct6(cell->key_hi));
  float kl_est = 0.0f;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    if (lobe_w[k] <= 1.0e-6f) {
      continue;
    }
    float3 T, B;
    make_orthonormals(lobe_mu[k], &T, &B);
    const float a3 = guiding_vmf_A3(lobe_k[k]);
    const float tr = 0.5f * (3.0f * a3 - 1.0f);
    const float sr = safe_sqrtf(1.0f - tr * tr);
    const float3 q_pts[5] = {
        lobe_mu[k],
        lobe_mu[k] * tr + T * sr,
        lobe_mu[k] * tr - T * sr,
        lobe_mu[k] * tr + B * sr,
        lobe_mu[k] * tr - B * sr,
    };
    const float q_wts[5] = {1.0f / 3.0f, 1.0f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f, 1.0f / 6.0f};
    for (int q = 0; q < 5; ++q) {
      float p_mix = 0.0f;
      for (int j = 0; j < GUIDING_VMF_NUM_LOBES; ++j) {
        p_mix += lobe_w[j] * guiding_vmf_pdf(lobe_mu[j], lobe_k[j], q_pts[q]);
      }
      const float p_base = is_vol_cell ?
                               M_1_4PI_F :
                               fmaxf(dot(q_pts[q], cell_N) * M_1_PI_F, M_1_2PI_F);
      const float ratio = fmaxf(p_mix / p_base, 1.0e-6f);
      kl_est += lobe_w[k] * q_wts[q] * logf(ratio);
    }
  }
  kl_est = fmaxf(kl_est, 0.0f);

  const float gate_kl = kernel_data.integrator.guiding_auto_gate_kl;
  /* Keep volume KL thresholds calibrated independently of surface gate_kl so moderate-KL
   * interior fog (e.g. doorway shafts) stays fully guided while open-sky clouds gate off. */
  const float vol_gate_kl = fminf(gate_kl * 2.0f, 0.30f);
  const float eff_gate_kl = is_vol_cell ? vol_gate_kl : gate_kl;
  const float user_prob = clamp(
      is_vol_cell ? kernel_data.integrator.volume_guiding_probability :
                    kernel_data.integrator.surface_guiding_probability,
      0.0f,
      1.0f);
  uint32_t new_flags = (flags | GUIDING_CELL_FLAG_TRAINED) & ~GUIDING_CELL_FLAG_GATED_OFF;

  /* Two-stage auto-gating:
   *  - Wave 1 (!was_trained, cold-start 6-axis cube-face fit): NEVER set permanent GATED_OFF!
   *    If kl_est <= eff_gate_kl, set guiding_alpha = 0.0f while keeping TRAINED so Wave 2
   *    (4..8 spp) runs a real soft-EM pass at zero Wave-2 guiding noise (protecting Cornell-box
   *    and moderate-KL interior walls from premature cold-start death while incurring zero
   *    guiding variance on flat open skies).
   *  - Wave >= 2 (was_trained && completed_samples >= 8): permanently set GATED_OFF if
   *    kl_est <= eff_gate_kl or Newton variance derivative S'(alpha0) > 0.05 * S(0).
   *  - For non-SSS 3D volume cells, an open-sky hemisphere already has KL(hemisphere || S^2) =
   *    ln(2) (~0.693 nats), so soft-zero volume guiding_alpha <= 0.65 + vol_gate_kl without
   *    setting permanent GATED_OFF (keeping Dwivedi SSS interior cells intact and splats alive). */
  if (eff_gate_kl > 0.0f && completed_samples >= 4 && cell->sample_count >= 12.0f &&
      kl_est <= eff_gate_kl)
  {
    if (was_trained && completed_samples >= 8) {
      new_flags |= GUIDING_CELL_FLAG_GATED_OFF;
    }
    cell->guiding_alpha = 0.0f;
  }
  else if (is_vol_cell && !is_sss_cell && gate_kl > 0.0f && completed_samples >= 4 &&
           cell->sample_count >= 12.0f && kl_est <= (0.65f + vol_gate_kl))
  {
    cell->guiding_alpha = 0.0f;
  }
  else {
    /* Smoothly ramp alpha with directional concentration as wave-1 warm-start prior. Anchor the
     * ramp at 0.15 nats so raising the surface auto-gate threshold never weakens active cells. */
    const float kl_t = clamp((kl_est - 0.15f) / 1.25f, 0.0f, 1.0f);
    const float target_alpha = is_vol_cell ? (user_prob * (0.45f + 0.70f * kl_t)) :
                                             (user_prob * (0.35f + 1.15f * kl_t));
    const float max_alpha = is_vol_cell ? 0.65f :
                                          clamp(user_prob * 1.70f, 0.0f, GUIDING_ALPHA_MAX);
    const float kl_alpha = (user_prob > 0.0f) ? clamp(target_alpha, GUIDING_ALPHA_MIN, max_alpha) :
                                                0.0f;

    /* Tier 2.1: Online 1D Newton variance-optimal per-cell alpha refinement for trained surface
     * and non-SSS 3D volume cells using exact unbiased second-moment derivatives S'(alpha0) and
     * S''(alpha0). Upward excursion is smoothly bounded on low-KL cells to prevent multi-bounce
     * (1-alpha)^-b defensive-tail fireflies on open skies / directly-lit walls, while high-KL
     * indirect-only cells retain full [0, max_alpha] range. */
    if (!is_sss_cell && was_trained && prev_alpha > 0.05f && wave_var_s0 > 1.0e-6f &&
        wave_splats >= 12u && user_prob > 0.0f)
    {
      const float kl_high_t = clamp((kl_est - (is_vol_cell ? 0.90f : 0.50f)) / 0.35f, 0.0f, 1.0f);
      const float cell_max_alpha = mix(fminf(max_alpha, kl_alpha + 0.08f), max_alpha, kl_high_t);
      const float delta_a = clamp(
          -wave_var_g / (2.0f * wave_var_h2 + 0.5f * wave_var_s0), -0.25f, 0.25f);
      const float newton_alpha = clamp(prev_alpha + delta_a, 0.0f, cell_max_alpha);

      if (gate_kl > 0.0f && completed_samples >= 8 && wave_splats >= 24u &&
          wave_var_g > 0.05f * wave_var_s0 &&
          (newton_alpha < 0.08f || kl_est < (is_vol_cell ? 1.25f : 0.75f)))
      {
        /* Guiding provably increases variance above BSDF/phase sampling in this cell -> gate off. */
        new_flags |= GUIDING_CELL_FLAG_GATED_OFF;
        cell->guiding_alpha = 0.0f;
      }
      else {
        const float opt_conf = clamp(((float)wave_splats - 12.0f) / 36.0f, 0.25f, 1.0f);
        const float anchor_alpha = (wave_var_g > 0.0f) ? fminf(kl_alpha, prev_alpha) : kl_alpha;
        cell->guiding_alpha = clamp(
            mix(anchor_alpha, newton_alpha, opt_conf), 0.08f, cell_max_alpha);
      }
    }
    else {
      cell->guiding_alpha = kl_alpha;
    }
  }

  cell->flags = new_flags;

  const float irr_delta = fabsf(cell->irradiance_est - prev_irr_est) /
                          fmaxf(cell->irradiance_est, 1.0e-4f);
  const float alpha_delta = fabsf(cell->guiding_alpha - prev_alpha);
  const bool converged = is_sss_cell ?
                             (was_trained && cell->sample_count >= 16.0f && irr_delta < 0.12f) :
                             (was_trained && cell->sample_count >= 32.0f && irr_delta < 0.08f &&
                              alpha_delta < 0.04f);
  guiding_em_record_summary(kg, cell, is_sss_cell, converged);
#else
  (void)kg;
  (void)work_idx;
  (void)completed_samples;
#endif
}

/* --------------------------------------------------------------------------
 * P3.2 Light-Tree Visibility Sketch Helpers (Carry-Free Saturating 32-Bit CAS)
 * -------------------------------------------------------------------------- */

ccl_device_forceinline uint32_t guiding_cluster_code_to_mask(const uint32_t cluster_code,
                                                             const bool has_distant)
{
  if (cluster_code == 0u || cluster_code > 63u) {
    return 0u;
  }
  if (has_distant && cluster_code == 63u) {
    return 0x80000000u;
  }
  /* Branchless floor(log2(cluster_code)) for cluster_code in [1..63]. */
  uint32_t d = 0u;
  if (cluster_code >= 32u) {
    d = 5u;
  }
  else if (cluster_code >= 16u) {
    d = 4u;
  }
  else if (cluster_code >= 8u) {
    d = 3u;
  }
  else if (cluster_code >= 4u) {
    d = 2u;
  }
  else if (cluster_code >= 2u) {
    d = 1u;
  }
  const uint32_t prefix = cluster_code ^ (1u << d);
  const uint32_t span = 1u << (5u - d);
  const uint32_t base = prefix << (5u - d);
  const uint32_t raw_mask = (span >= 32u) ? 0xFFFFFFFFu : (((1u << span) - 1u) << base);
  return has_distant ? (raw_mask & 0x7FFFFFFFu) : raw_mask;
}

/* Commutative merge of two packed 4-cluster visibility words (bits 0..3 = attempts <= 15,
 * bits 4..7 = passes <= attempts). Scales proportionally when merged attempts exceed 15. */
ccl_device_forceinline uint32_t guiding_merge_vis_stats_word(const uint32_t dst,
                                                             const uint32_t src)
{
  uint32_t out = 0u;
  for (uint32_t b = 0u; b < 4u; ++b) {
    const uint32_t shift = b * 8u;
    const uint32_t db = (dst >> shift) & 0xFFu;
    const uint32_t sb = (src >> shift) & 0xFFu;
    uint32_t att = (db & 0x0Fu) + (sb & 0x0Fu);
    uint32_t pas = ((db >> 4u) & 0x0Fu) + ((sb >> 4u) & 0x0Fu);
    if (att > GUIDING_VIS_MAX_ATTEMPTS) {
      pas = (pas * GUIDING_VIS_MAX_ATTEMPTS + (att >> 1u)) / att;
      att = GUIDING_VIS_MAX_ATTEMPTS;
    }
    if (pas > att) {
      pas = att;
    }
    out |= ((pas << 4u) | att) << shift;
  }
  return out;
}

/* Read barrier-immutable 32-bit Light-Tree visibility bitmask for a cell handle.
 * Returns 0xFFFFFFFFu (all clusters at full 1.0 visibility) when guiding is inactive or invalid. */
ccl_device_forceinline uint32_t guiding_get_light_tree_vis_mask(
    ccl_attr_maybe_unused KernelGlobals kg, ccl_attr_maybe_unused const uint32_t cell_handle)
{
#if defined(__KERNEL_GUIDING__)
  if ((kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_VIS) == 0 ||
      cell_handle == GUIDING_CELL_INVALID)
  {
    return 0xFFFFFFFFu;
  }
  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(cell_handle);
  if (fine_idx >= kernel_data.integrator.guiding_fine_capacity) {
    return 0xFFFFFFFFu;
  }
  return kernel_data_array(guiding_cells_read)[fine_idx].light_tree_vis_mask;
#else
  return 0xFFFFFFFFu;
#endif
}

/* Fetch barrier-immutable 16-byte 4-bit fractional Light-Tree visibility table ONLY when
 * vis_mask_cell != 0xFFFFFFFFu (zero memory traffic on unoccluded cells/scenes). */
ccl_device_forceinline GuidingVisRead guiding_get_light_tree_vis_nibbles(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused const uint32_t cell_handle,
    const uint32_t vis_mask_cell)
{
  GuidingVisRead all_vis = {{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}};
#if defined(__KERNEL_GUIDING__)
  if (vis_mask_cell == 0xFFFFFFFFu || cell_handle == GUIDING_CELL_INVALID) {
    return all_vis;
  }
  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(cell_handle);
  if (fine_idx >= kernel_data.integrator.guiding_fine_capacity) {
    return all_vis;
  }
#  ifndef __KERNEL_GPU__
  if (kg->guiding_vis_read.data == nullptr) {
    GuidingVisRead fallback_binary = {{0u, 0u, 0u, 0u}};
    return fallback_binary;
  }
#  endif
  return kernel_data_array(guiding_vis_read)[fine_idx];
#else
  (void)vis_mask_cell;
  return all_vis;
#endif
}

/* Record an NEE shadow-ray visibility attempt into GuidingVisStats via branchless SWAR
 * carry-free 4-bit saturating CAS (bits 0..3 saturate cleanly at 15 with zero carry into bit 4).
 * Returns GUIDING_VIS_ATTEMPT_RECORDED_BIT iff at least one target lane incremented att.
 * Never inspects in-flight pas counters during SHADE_SURFACE (wave aging at each EM barrier
 * guarantees >= 5 fresh trial slots per wave), ensuring bit-identical pas counts between
 * batched GPU split-kernel execution and interleaved CPU megakernel execution across all waves. */
ccl_device_guiding_cold uint32_t guiding_record_light_tree_attempt_cell(KernelGlobals kg,
                                                                    const uint32_t cell_idx,
                                                                    const uint32_t cluster_code)
{
#if defined(__KERNEL_GUIDING__)
  const bool has_distant = (kernel_data.integrator.num_distant_lights > 0);
  const uint32_t slice_mask = guiding_cluster_code_to_mask(cluster_code, has_distant);
  if (slice_mask == 0u) {
    return 0u;
  }
  ccl_global GuidingVisStats *vstats = &kernel_data_array(guiding_vis_stats)[cell_idx];
  uint32_t flags_out = 0u;

  uint32_t rem = slice_mask;
  uint32_t w = 0u;
  while (rem != 0u) {
    const uint32_t nib = rem & 0xFu;
    if (nib != 0u) {
      const uint32_t nib_lsb = ((nib & 1u) ? 0x00000001u : 0u) |
                               ((nib & 2u) ? 0x00000100u : 0u) |
                               ((nib & 4u) ? 0x00010000u : 0u) |
                               ((nib & 8u) ? 0x01000000u : 0u);
      ccl_global uint32_t *word_ptr = &vstats->cluster_bytes[w];
      uint32_t cur = atomic_load_uint32(word_ptr);
      for (int tries = 0; tries < 16; ++tries) {
        /* Branchless SWAR check: low nibble == 0xF iff all 4 bits are 1. */
        const uint32_t full_att = cur & (cur >> 1u) & (cur >> 2u) & (cur >> 3u) & 0x01010101u;
        const uint32_t add_mask = ((~full_att) & 0x01010101u) & nib_lsb;
        if (add_mask == 0u) {
          break;
        }
#  ifdef __KERNEL_METAL__
        if (atomic_compare_exchange_weak_explicit((device metal::atomic_uint *)word_ptr,
                                                  &cur,
                                                  cur + add_mask,
                                                  metal::memory_order_relaxed,
                                                  metal::memory_order_relaxed))
        {
          flags_out |= GUIDING_VIS_ATTEMPT_RECORDED_BIT;
          break;
        }
#  else
        const uint32_t prev = atomic_compare_and_swap_uint32(word_ptr, cur, cur + add_mask);
        if (prev == cur) {
          flags_out |= GUIDING_VIS_ATTEMPT_RECORDED_BIT;
          break;
        }
        cur = prev;
#  endif
      }
    }
    rem >>= 4u;
    w++;
  }
  return flags_out;
#else
  (void)kg;
  (void)cell_idx;
  (void)cluster_code;
  return 0u;
#endif
}

/* Increment 4-bit pass counters (bits 4..7) in GuidingVisStats for clusters in slice_mask. */
ccl_device_guiding_cold void guiding_record_light_tree_pass_cell(KernelGlobals kg,
                                                             const uint32_t cell_idx,
                                                             const uint32_t cluster_code)
{
#if defined(__KERNEL_GUIDING__)
  const bool has_distant = (kernel_data.integrator.num_distant_lights > 0);
  const uint32_t slice_mask = guiding_cluster_code_to_mask(cluster_code, has_distant);
  ccl_global GuidingVisStats *vstats = &kernel_data_array(guiding_vis_stats)[cell_idx];
  uint32_t rem = slice_mask;
  uint32_t w = 0u;
  while (rem != 0u) {
    const uint32_t nib = rem & 0xFu;
    if (nib != 0u) {
      ccl_global uint32_t *word_ptr = &vstats->cluster_bytes[w];
      uint32_t cur = atomic_load_uint32(word_ptr);
      for (int tries = 0; tries < 16; ++tries) {
        uint32_t add_mask = 0u;
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
          if ((nib & (1u << lane)) != 0u) {
            const uint32_t byte_v = (cur >> (lane * 8u)) & 0xFFu;
            const uint32_t att = byte_v & 0x0Fu;
            const uint32_t pas = (byte_v >> 4u) & 0x0Fu;
            if (pas < att && pas < GUIDING_VIS_MAX_ATTEMPTS) {
              add_mask |= (0x10u << (lane * 8u));
            }
          }
        }
        if (add_mask == 0u) {
          break;
        }
#  ifdef __KERNEL_METAL__
        if (atomic_compare_exchange_weak_explicit((device metal::atomic_uint *)word_ptr,
                                                  &cur,
                                                  cur + add_mask,
                                                  metal::memory_order_relaxed,
                                                  metal::memory_order_relaxed))
        {
          break;
        }
#  else
        const uint32_t prev = atomic_compare_and_swap_uint32(word_ptr, cur, cur + add_mask);
        if (prev == cur) {
          break;
        }
        cur = prev;
#  endif
      }
    }
    rem >>= 4u;
    w++;
  }
#else
  (void)kg;
  (void)cell_idx;
  (void)cluster_code;
#endif
}

/* True iff cluster_code spans the entire active light tree (so visibility reweighting is a
 * mathematical no-op across all 32 clusters and global CAS loops can be skipped cleanly).
 * Handles emissive mesh lights accurately:
 *  - cluster_code == 1u spans all 32 local clusters -> single cluster iff no distant lights
 *    and no background MIS.
 *  - cluster_code == 63u is the distant-light cluster ONLY when num_distant_lights > 0 (when
 *    num_distant_lights == 0, code 63 is local leaf d=5, p=31 and MUST NOT be bypassed!);
 *    it is a single cluster iff the local+mesh subtree is empty (root vis_mask == 0x80000000u). */
ccl_device_forceinline bool guiding_is_single_vis_cluster(
    ccl_attr_maybe_unused KernelGlobals kg, const uint32_t cluster_code)
{
#if defined(__KERNEL_GUIDING__)
  if (cluster_code == 1u) {
    return (kernel_data.integrator.num_distant_lights == 0 && !kernel_data.background.use_mis);
  }
  if (cluster_code == 63u && kernel_data.integrator.num_distant_lights > 0 &&
      !kernel_data.background.use_mis &&
      !(kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING))
  {
#  ifndef __KERNEL_GPU__
    if (kg->light_tree_nodes.data != nullptr && kg->light_tree_nodes.width > 0) {
      return kernel_data_array(light_tree_nodes)[0].vis_mask == 0x80000000u;
    }
    return false;
#  else
    return kernel_data_array(light_tree_nodes)[0].vis_mask == 0x80000000u;
#  endif
  }
#else
  (void)cluster_code;
#endif
  return false;
}

ccl_device_forceinline void guiding_record_light_tree_attempt(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused ConstIntegratorState state,
    ccl_attr_maybe_unused IntegratorShadowState shadow_state,
    ccl_attr_maybe_unused const uint32_t cluster_code,
    ccl_attr_maybe_unused const bool record_attempt_now = true)
{
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.train_guiding || !kernel_data.integrator.use_light_tree ||
      cluster_code == 0u || cluster_code > 63u)
  {
    if (kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) {
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, nee_cell_and_cluster) = 0u;
    }
    return;
  }
  const uint32_t curr_handle = INTEGRATOR_STATE(state, guiding, current_cell_idx);
  if (curr_handle == GUIDING_CELL_INVALID) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, nee_cell_and_cluster) = 0u;
    return;
  }
  const uint32_t cell_idx = GUIDING_HANDLE_GET_INDEX(curr_handle);
  if (cell_idx >= kernel_data.integrator.guiding_fine_capacity ||
      cell_idx > GUIDING_VIS_CELL_INDEX_MASK)
  {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, nee_cell_and_cluster) = 0u;
    return;
  }

  uint32_t rec_flags = 0u;
  /* Skip visibility CAS atomics when cluster_code spans the sole active visibility cluster,
   * and defer non-constant light shaders until SHADE_LIGHT_NEE confirms non-zero light emission.
   * Always pack cell_idx + cluster_code so bounce-0 direct irradiance accumulates for ADRRS. */
  if (record_attempt_now && !guiding_is_single_vis_cluster(kg, cluster_code)) {
    rec_flags = guiding_record_light_tree_attempt_cell(kg, cell_idx, cluster_code);
  }
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, nee_cell_and_cluster) =
      ((cluster_code & 0x3Fu) << 26u) | rec_flags | (cell_idx & GUIDING_VIS_CELL_INDEX_MASK);
#endif
}

/* Deferred light-tree visibility attempt for non-constant light shaders (gobo/IES/textured):
 * invoked in SHADE_LIGHT_NEE only after non-zero light emission is confirmed. */
ccl_device_forceinline void guiding_record_light_tree_attempt_deferred(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorShadowState shadow_state)
{
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.train_guiding || !kernel_data.integrator.use_light_tree)
  {
    return;
  }
  const uint32_t nee_packed = INTEGRATOR_STATE(shadow_state, shadow_guiding, nee_cell_and_cluster);
  if (nee_packed == 0u || (nee_packed & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
    return;
  }
  const uint32_t cluster_code = (nee_packed >> 26u) & 0x3Fu;
  const uint32_t cell_idx = nee_packed & GUIDING_VIS_CELL_INDEX_MASK;
  if (cluster_code == 0u || cell_idx >= kernel_data.integrator.guiding_fine_capacity) {
    return;
  }
  if (guiding_is_single_vis_cluster(kg, cluster_code)) {
    return;
  }
  const uint32_t rec_flags = guiding_record_light_tree_attempt_cell(kg, cell_idx, cluster_code);
  if (rec_flags != 0u) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, nee_cell_and_cluster) =
        nee_packed | rec_flags;
  }
#endif
}

/* --------------------------------------------------------------------------
 * Path Recording Hooks (Cross-Platform CPU + GPU)
 * -------------------------------------------------------------------------- */

#if defined(__KERNEL_GUIDING__)
ccl_device_noinline void guiding_record_surface_segment_impl(KernelGlobals kg,
                                                             IntegratorState state,
                                                             const ccl_private ShaderData *sd,
                                                             const bool train)
{
  const uint32_t handle = guiding_resolve_cell(kg, sd->P, sd->N, false, train, nullptr);
  INTEGRATOR_STATE_WRITE(state, guiding, current_cell_idx) = handle;

  if (train && handle != GUIDING_CELL_INVALID) {
    const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
    if (fine_idx < kernel_data.integrator.guiding_fine_capacity) {
      const ccl_global GuidingReadCell *cur_cell =
          &kernel_data_array(guiding_cells_read)[fine_idx];
      ccl_global GuidingWriteStats *wstats = &kernel_data_array(guiding_cells_write)[fine_idx];
      if ((cur_cell->flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u) {
        const uint32_t q_seed = INTEGRATOR_STATE(state, path, rng_pixel) ^
                                ((uint32_t)INTEGRATOR_STATE(state, path, sample) * 0x9E3779B9u +
                                 (uint32_t)INTEGRATOR_STATE(state, path, bounce));
        guiding_inc_queries_thinned(wstats, fine_idx, q_seed);
      }
      else if (atomic_load_uint32(&wstats->num_queries) == 0u) {
        atomic_store_uint32(&wstats->num_queries, 1u);
      }

      /* Multi-bounce indirect bootstrapping (zero double-counting of direct NEE):
       * Splat reflected indirect irradiance of this surface back to the previous path vertex. */
      const uint32_t prev_h = INTEGRATOR_STATE(state, guiding, prev_cell_idx);
      const float prev_scale = INTEGRATOR_STATE(state, guiding, prev_trans_over_pdf);
      if (prev_h != GUIDING_CELL_INVALID && prev_scale > 0.0f &&
          !(sd->runtime_flag & SR_TRANSPARENT))
      {
        if ((cur_cell->flags & GUIDING_CELL_FLAG_TRAINED) != 0u &&
            cur_cell->indirect_irradiance_est > 1.0e-6f)
        {
          float albedo_est = 0.0f;
          if ((INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SUBSURFACE) != 0u) {
            /* Subsurface exit point gets a unit-weight diffuse closure right after this call. */
            albedo_est = 1.0f;
          }
          else {
            for (int i = 0; i < sd->num_closure; ++i) {
              const ccl_private ShaderClosure *sc = &sd->closure[i];
              if (CLOSURE_IS_BSDF_DIFFUSE(sc->type) || CLOSURE_IS_BSDF_GLOSSY(sc->type)) {
                albedo_est += fabsf(average(sc->weight));
              }
            }
            albedo_est = fminf(albedo_est, 1.0f);
          }
          if (albedo_est > 1.0e-4f) {
            const float dist = INTEGRATOR_STATE(state, guiding, prev_hit_dist) + sd->ray_length;
            const uint32_t prev_wi = INTEGRATOR_STATE(state, guiding, prev_wi_oct);
            const float prev_pb = INTEGRATOR_STATE(state, guiding, prev_unguided_pdf);
            const float prev_pg = INTEGRATOR_STATE(state, guiding, prev_guided_pdf);
            guiding_splat_radiance(kg,
                                   prev_h,
                                   prev_wi,
                                   dist,
                                   albedo_est * cur_cell->indirect_irradiance_est * prev_scale,
                                   true,
                                   prev_pb,
                                   prev_pg);
          }
        }
      }
    }
  }
}
#endif

ccl_device_forceinline void guiding_record_surface_segment(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const ccl_private ShaderData *sd)
{
#if defined(__KERNEL_GUIDING__)
  if (!kernel_data.integrator.use_guiding) {
    return;
  }
  const bool train = (kernel_data.integrator.train_guiding != 0);
  const uint32_t rt_flags = (uint32_t)kernel_data.integrator.guiding_runtime_flags;
  const bool need_vis = ((rt_flags & GUIDING_RUNTIME_VIS) != 0u) &&
                        (INTEGRATOR_STATE(state, path, bounce) == 0);
  if (!train && !need_vis && (rt_flags & (GUIDING_RUNTIME_SURFACE | GUIDING_RUNTIME_ADRRS)) == 0u)
  {
    INTEGRATOR_STATE_WRITE(state, guiding, current_cell_idx) = GUIDING_CELL_INVALID;
    return;
  }
  if ((INTEGRATOR_STATE(state, path, flag) &
       (PATH_RAY_SHADOW_CATCHER_PASS | PATH_RAY_TERMINATE_ON_NEXT_SURFACE)) != 0u)
  {
    INTEGRATOR_STATE_WRITE(state, guiding, current_cell_idx) = GUIDING_CELL_INVALID;
    return;
  }
  if ((sd->shader_flag & SD_HAS_ONLY_VOLUME) != 0) {
    INTEGRATOR_STATE_WRITE(state, guiding, current_cell_idx) = GUIDING_CELL_INVALID;
    return;
  }
  guiding_record_surface_segment_impl(kg, state, sd, train);
#endif
}

ccl_device_forceinline void guiding_record_surface_bounce(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const Spectrum weight,
    ccl_attr_maybe_unused const float pdf,
    ccl_attr_maybe_unused const float3 N,
    ccl_attr_maybe_unused const float3 wo,
    ccl_attr_maybe_unused const float2 roughness,
    ccl_attr_maybe_unused const float eta,
    ccl_attr_maybe_unused const int label = LABEL_NONE,
    ccl_attr_maybe_unused const float ray_length = 0.0f)
{
#if defined(__KERNEL_GUIDING__)
  if (!kernel_data.integrator.use_guiding) {
    return;
  }
  if ((INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SHADOW_CATCHER_PASS) != 0u) {
    if (!(label & LABEL_TRANSPARENT)) {
      INTEGRATOR_STATE_WRITE(state, guiding, prev_cell_idx) = GUIDING_CELL_INVALID;
      INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 0.0f;
      INTEGRATOR_STATE_WRITE(state, guiding, prev_unguided_pdf) = 0.0f;
      INTEGRATOR_STATE_WRITE(state, guiding, prev_guided_pdf) = -1.0f;
    }
    return;
  }

  const bool train = (kernel_data.integrator.train_guiding != 0);
  if (label & LABEL_TRANSPARENT) {
    /* Pass-through transparent window: keep parent interior cell intact for both training
     * and exact forward-MIS Light-Tree visibility parity (matching mis_origin_n & ray.P). */
    if (train) {
      const float prev_scale = INTEGRATOR_STATE(state, guiding, prev_trans_over_pdf);
      if (prev_scale > 0.0f) {
        INTEGRATOR_STATE_WRITE(state, guiding, prev_hit_dist) += ray_length;
        INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) =
            prev_scale * clamp(average(weight), 0.0f, 1.0f);
      }
    }
    return;
  }

  /* Propagate prev_cell_idx during training and when post-training VIS needs bounce-0 -> bounce-1
   * forward BSDF-hit light_tree_pdf() parity (path_state_next() already incremented bounce). */
  const bool need_vis_prev = ((kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_VIS) !=
                              0) &&
                             (INTEGRATOR_STATE(state, path, bounce) == 1);
  if (train || need_vis_prev) {
    const uint32_t cur_h = INTEGRATOR_STATE(state, guiding, current_cell_idx);
    INTEGRATOR_STATE_WRITE(state, guiding, prev_cell_idx) = cur_h;

    if (train) {
      if (cur_h != GUIDING_CELL_INVALID && pdf > 1.0e-7f) {
        INTEGRATOR_STATE_WRITE(state, guiding, prev_wi_oct) = guiding_oct_encode(wo);
        INTEGRATOR_STATE_WRITE(state, guiding, prev_hit_dist) = 0.0f;
        /* Monte Carlo density weight 1 / p_sample, capped at 4*pi to prevent grazing-angle
         * (cos_theta -> 0) horizon samples from injecting 100x spikes into vMF training. */
        INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 1.0f / fmaxf(pdf, M_1_4PI_F);
      }
      else {
        INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 0.0f;
      }
    }
  }
  (void)N;
  (void)roughness;
  (void)eta;
#endif
}

/* Stationary direct-emitter training MIS weight: evaluates the power heuristic against the
 * previous bounce's unguided BSDF/phase PDF instead of guided q_mix so guiding cannot steal
 * NEE's MIS share in a self-reinforcing positive feedback loop across training waves. */
ccl_device_forceinline float guiding_direct_light_train_mis_weight(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused ConstIntegratorState state,
    const float mis_weight,
    ccl_attr_maybe_unused const float nee_pdf)
{
#if defined(__KERNEL_GUIDING__)
  if (kernel_data.integrator.use_direct_light && nee_pdf > 0.0f &&
      kernel_data.integrator.direct_light_sampling_type == DIRECT_LIGHT_SAMPLING_MIS)
  {
    const float prev_ung = INTEGRATOR_STATE(state, guiding, prev_unguided_pdf);
    if (!(prev_ung > 0.0f)) {
      return 0.0f;
    }
    const float r = nee_pdf / prev_ung;
    return 1.0f / (1.0f + r * r);
  }
#endif
  return mis_weight;
}

ccl_device_forceinline void guiding_record_surface_emission(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const Spectrum Le,
    ccl_attr_maybe_unused const float mis_weight,
    ccl_attr_maybe_unused const float nee_pdf = 0.0f)
{
#if defined(__KERNEL_GUIDING__)
  if (!kernel_data.integrator.train_guiding || !kernel_data.integrator.use_guiding_direct_light) {
    return;
  }
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  if ((path_flag & PATH_RAY_SHADOW_CATCHER_PASS) != 0u) {
    return;
  }
  /* If RR terminated this path on an emissive surface (0 < p_cont < 1), surviving paths already
   * carry 1/p_cont in prev_trans_over_pdf -> skip terminated paths so emission is not over-counted. */
  if ((path_flag & PATH_RAY_TERMINATE_ON_NEXT_SURFACE) != 0u) {
    const float p_cont = float(INTEGRATOR_STATE(state, path, continuation_probability));
    if (p_cont > 0.0f && p_cont < 1.0f) {
      return;
    }
  }
  const uint32_t prev_h = INTEGRATOR_STATE(state, guiding, prev_cell_idx);
  const float prev_scale = INTEGRATOR_STATE(state, guiding, prev_trans_over_pdf);
  if (prev_h == GUIDING_CELL_INVALID || prev_scale <= 0.0f) {
    return;
  }
  const float train_mis = guiding_direct_light_train_mis_weight(kg, state, mis_weight, nee_pdf);
  const float eff_mis = kernel_data.integrator.use_guiding_mis_weights ? train_mis : 1.0f;
  const float lum = average(Le) * eff_mis;
  if (lum > 1.0e-8f) {
    const float hit_t = INTEGRATOR_STATE(state, isect, t);
    const float dist = INTEGRATOR_STATE(state, guiding, prev_hit_dist) + hit_t;
    const uint32_t prev_wi = INTEGRATOR_STATE(state, guiding, prev_wi_oct);
    const float prev_pb = INTEGRATOR_STATE(state, guiding, prev_unguided_pdf);
    const float prev_pg = INTEGRATOR_STATE(state, guiding, prev_guided_pdf);
    guiding_splat_radiance(kg, prev_h, prev_wi, dist, lum * prev_scale, false, prev_pb, prev_pg);
  }
#endif
}

ccl_device_forceinline void guiding_record_light_surface_segment(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const ccl_private Intersection *ccl_restrict isect)
{
  /* Virtual light emission is splatted into prev_cell_idx by guiding_record_surface_emission. */
}

ccl_device_forceinline void guiding_record_background(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const Spectrum L,
    ccl_attr_maybe_unused const float mis_weight,
    ccl_attr_maybe_unused const float nee_pdf = 0.0f)
{
#if defined(__KERNEL_GUIDING__)
  if (!kernel_data.integrator.train_guiding || !kernel_data.integrator.use_guiding_direct_light) {
    return;
  }
  if ((INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SHADOW_CATCHER_PASS) != 0u) {
    return;
  }
  const uint32_t prev_h = INTEGRATOR_STATE(state, guiding, prev_cell_idx);
  const float prev_scale = INTEGRATOR_STATE(state, guiding, prev_trans_over_pdf);
  if (prev_h == GUIDING_CELL_INVALID || prev_scale <= 0.0f) {
    return;
  }
  const float train_mis = guiding_direct_light_train_mis_weight(kg, state, mis_weight, nee_pdf);
  const float eff_mis = kernel_data.integrator.use_guiding_mis_weights ? train_mis : 1.0f;
  const float lum = average(L) * eff_mis;
  if (lum > 1.0e-8f) {
    const uint32_t prev_wi = INTEGRATOR_STATE(state, guiding, prev_wi_oct);
    const float prev_pb = INTEGRATOR_STATE(state, guiding, prev_unguided_pdf);
    const float prev_pg = INTEGRATOR_STATE(state, guiding, prev_guided_pdf);
    /* Infinite background/sun: pass GUIDING_DIST_INF so inv_mean_dist == 0 (no parallax shift). */
    guiding_splat_radiance(
        kg, prev_h, prev_wi, GUIDING_DIST_INF, lum * prev_scale, false, prev_pb, prev_pg);
  }
#endif
}

ccl_device_forceinline void guiding_record_direct_light(
    ccl_attr_maybe_unused KernelGlobals kg, ccl_attr_maybe_unused IntegratorShadowState state)
{
#if defined(__KERNEL_GUIDING__)
  if (!kernel_data.integrator.train_guiding) {
    return;
  }
  const uint32_t path_flag = INTEGRATOR_STATE(state, shadow_path, flag);
  if (path_flag & (PATH_RAY_SHADOW_FOR_AO | PATH_RAY_SHADOW_CATCHER_PASS)) {
    return;
  }

  const Spectrum shadow_tp = INTEGRATOR_STATE(state, shadow_path, throughput);

  /* P3.2 Light-Tree Visibility Sketch sticky-pass recording: must execute BEFORE checking
   * parent_cell_idx so bounce-0 primary camera hits also mark visible light clusters!
   * Also accumulate bounce-0 direct NEE radiance into sum_irradiance (not sum_irradiance_indirect
   * and not directional lobes) so ADRRS adrrs_ref_energy tracks total pixel radiance (direct +
   * indirect, Vorba & Krivanek 2016 Eq. 7) without spurious splitting on directly-lit surfaces. */
  const uint32_t nee_packed = INTEGRATOR_STATE(state, shadow_guiding, nee_cell_and_cluster);
  if (nee_packed != 0u && !is_zero(shadow_tp)) {
    const uint32_t cell_idx = nee_packed & GUIDING_VIS_CELL_INDEX_MASK;
    const uint32_t cluster_code = (nee_packed >> 26u) & 0x3Fu;
    if (cell_idx < kernel_data.integrator.guiding_fine_capacity && cluster_code != 0u) {
      if ((nee_packed & GUIDING_VIS_ATTEMPT_RECORDED_BIT) != 0u) {
        guiding_record_light_tree_pass_cell(kg, cell_idx, cluster_code);
      }
      if (INTEGRATOR_STATE(state, shadow_path, bounce) == 0) {
        const ccl_global GuidingReadCell *dcell = &kernel_data_array(guiding_cells_read)[cell_idx];
        if ((dcell->flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u) {
          /* Demodulate bounce-0 shadow throughput by surface albedo (and unlit throughput) so
           * sum_irradiance stays in unit-albedo incident irradiance units (E_dir + E_ind)
           * matching guiding_splat_radiance() and keeping adrrs_ref_energy linear in rho_0. */
          const float inv_albedo = INTEGRATOR_STATE(state, shadow_guiding, bounce0_inv_albedo);
          const float eff_inv_albedo = (inv_albedo > 0.0f) ? inv_albedo : 1.0f;
          const float dir_lum = average(shadow_tp) * eff_inv_albedo;
          if (isfinite_safe(dir_lum) && dir_lum > 1.0e-8f) {
            ccl_global GuidingWriteStats *dwstats =
                &kernel_data_array(guiding_cells_write)[cell_idx];
            const uint32_t cur_q = atomic_load_uint32(&dwstats->num_queries);
            const uint32_t stride = guiding_thin_stride(cur_q);
            const uint32_t seed = INTEGRATOR_STATE(state, shadow_path, rng_pixel) ^
                                  __float_as_uint(dir_lum);
            if (guiding_thin_accept(stride, cell_idx ^ cur_q, seed)) {
              const float capped_dir = fminf(dir_lum, 1.0e4f) * (float)stride;
              atomic_add_and_fetch_float(&dwstats->sum_irradiance, capped_dir);
            }
          }
        }
      }
    }
  }

  const uint32_t parent_h = INTEGRATOR_STATE(state, shadow_guiding, parent_cell_idx);
  const float splat_scale = INTEGRATOR_STATE(state, shadow_guiding, parent_splat_scale);
  if (parent_h == GUIDING_CELL_INVALID || splat_scale <= 0.0f) {
    return;
  }
  const float lum = average(shadow_tp) * splat_scale;
  if (lum > 1.0e-8f) {
    const uint32_t parent_wi = INTEGRATOR_STATE(state, shadow_guiding, parent_wi_oct);
    const float parent_dist = INTEGRATOR_STATE(state, shadow_guiding, parent_hit_dist);
    const float parent_pb = INTEGRATOR_STATE(state, shadow_guiding, parent_unguided_pdf);
    const float parent_pg = INTEGRATOR_STATE(state, shadow_guiding, parent_guided_pdf);
    /* Direct NEE reflected off the next surface is indirect illumination arriving at parent_h! */
    guiding_splat_radiance(
        kg, parent_h, parent_wi, parent_dist, lum, true, parent_pb, parent_pg);
  }
#endif
}

/* --------------------------------------------------------------------------
 * P3.4: 3D Volumetric Guiding (vMF x Phase Convolution + Similarity Prior)
 *       and Illumination-Steered Dwivedi SSS Guiding
 * -------------------------------------------------------------------------- */

#define GUIDING_VOL_SIMILARITY_START_BOUNCE 16
#define GUIDING_VOL_SIMILARITY_RAMP_BOUNCES 16

struct GuidingVolumeDist {
  uint32_t prod_mu_oct[GUIDING_VMF_NUM_LOBES];
  uint32_t prod_kw[GUIDING_VMF_NUM_LOBES];
  float alpha;
  bool valid;
};

/* Build deterministic stack-local parallax-shifted vMF x phase product distribution for volumes.
 * Uses exact spherical convolution weights (v_k * p_HG)(D) with g_conv = A3(kappa) * eff_g
 * (preserving HG heavy tails without exponential underflow), local HG log-gradient concentration
 * to avoid pulling off-axis bright lights off-target, and Zhao et al. (2014) similarity prior
 * relaxation for deep scatter orders (volume_bounce > 16).
 * Deterministic from (P, D, phase_g, volume_bounce) + barrier-immutable guiding_cells_read so
 * NEE MIS (volume_shader_phase_eval) and indirect sampling match to machine precision. */
ccl_device_noinline bool guiding_volume_dist_init(KernelGlobals kg,
                                                  const float3 P,
                                                  const float3 D,
                                                  const float phase_g,
                                                  const int volume_bounce,
                                                  const float unguided_throughput,
                                                  ccl_private GuidingVolumeDist *dist)
{
  dist->valid = false;
  dist->alpha = 0.0f;

#if defined(__KERNEL_GUIDING__)
  if ((kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_VOLUME) == 0) {
    return false;
  }
  /* Cumulative multi-bounce guiding weight guard shared identically with surface guiding:
   * uses Cycles' canonical < FLT_MAX sentinel and 0.60/0.30 floors (0.90/0.70 hi) so mixed
   * surface/volume paths make consistent guiding decisions across bounces. */
  const bool has_indirect_clamp = guiding_has_indirect_clamp(kg);
  float weight_guard = 0.0f;
  float alpha_cap = 0.0f;
  if (!guiding_weight_guard_eval(
          has_indirect_clamp, unguided_throughput, &weight_guard, &alpha_cap) ||
      weight_guard <= 1.0e-4f)
  {
    return false;
  }

  float3 cell_center = zero_float3();
  const uint32_t handle = guiding_resolve_cell(kg, P, zero_float3(), true, false, &cell_center);
  if (handle == GUIDING_CELL_INVALID) {
    return false;
  }
  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
  const ccl_global GuidingReadCell *cell = guiding_resolve_trained_cell(
      kg, fine_idx, P, &cell_center);
  if (cell == nullptr) {
    return false;
  }
  const uint32_t flags = cell->flags;
  if ((flags & GUIDING_CELL_FLAG_TRAINED) == 0u || (flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u) {
    return false;
  }
  const float cell_alpha = cell->guiding_alpha;
  if (cell_alpha <= 1.0e-4f || cell->sample_count < 4.0f) {
    return false;
  }

  /* Similarity prior for deep scatter orders (b > 16): smoothly relax phase anisotropy and
   * guiding weight as multiple scattering enters the asymptotic diffusion regime. */
  const float sim_t = clamp((float)(volume_bounce - GUIDING_VOL_SIMILARITY_START_BOUNCE) /
                                (float)GUIDING_VOL_SIMILARITY_RAMP_BOUNCES,
                            0.0f,
                            1.0f);
  const float phys_g = clamp(phase_g, -0.95f, 0.95f);
  const float phys_abs_g = fabsf(phys_g);
  const float eff_g = phys_g * (1.0f - 0.5f * sim_t);
  const float abs_g = fabsf(eff_g);
  /* Preserve generous exact-phase coverage on strongly forward-peaked media (g >= 0.70) using
   * the physical phase anisotropy (not similarity-relaxed eff_g) so alpha always decays
   * monotonically for deep scatter orders b > 16 and stays clamping-safe. Under indirect
   * clamping, strongly forward-peaked HG/Mie clouds (|g| >= 0.72) already concentrate tighter
   * than a broad vMF mixture, so taper aniso_scale smoothly to 0 over |g| in [0.55, 0.72] to
   * eliminate multi-bounce clamping energy loss on 64-bounce clouds while preserving 100% gain
   * on moderate-anisotropy interior volumes (|g| <= 0.50). */
  const float aniso_scale = has_indirect_clamp ?
                                ((phys_abs_g <= 0.55f) ?
                                     (1.0f - 0.55f * phys_abs_g * phys_abs_g) :
                                     clamp((0.72f - phys_abs_g) / 0.17f, 0.0f, 1.0f) *
                                         (1.0f - 0.55f * 0.55f * 0.55f)) :
                                (1.0f - 0.55f * phys_abs_g * phys_abs_g);
  const float cell_conf = clamp((cell->sample_count - 4.0f) / 12.0f, 0.25f, 1.0f);
  const float max_alpha = has_indirect_clamp ? 0.45f : 0.65f;
  const float alpha = clamp(
      cell_alpha * cell_conf * aniso_scale * weight_guard * (1.0f - 0.45f * sim_t),
      0.0f,
      fminf(max_alpha, alpha_cap));
  if (alpha <= 1.0e-4f) {
    return false;
  }

  const float3 phase_axis = (eff_g >= 0.0f) ? D : -D;
  const float kappa_p_cap = (abs_g > 1.0e-3f) ? fminf(guiding_vmf_inv_A3(abs_g), 24.0f) : 0.0f;

  const float3 offset = cell_center - P;
  float3 mup_arr[GUIDING_VMF_NUM_LOBES];
  float prod_k_arr[GUIDING_VMF_NUM_LOBES];
  float pw_arr[GUIDING_VMF_NUM_LOBES];
  float sum_prod_w = 0.0f;

  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    const GuidingVMFLobe lobe = cell->lobes[k];
    float3 mu = guiding_oct_decode(lobe.mu_oct);
    float kappa = clamp(lobe.kappa, GUIDING_KAPPA_MIN, GUIDING_KAPPA_MAX);
    const float w = fmaxf(lobe.weight, 0.0f);

    /* Ruppert et al. (2020) parallax shift inside 3D volume cell. */
    if (lobe.inv_mean_dist > 1.0e-5f) {
      const float3 d_vec = mu + offset * lobe.inv_mean_dist;
      const float d_len = len(d_vec);
      if (d_len > 0.15f) {
        mu = d_vec / d_len;
        kappa = clamp(kappa * (d_len * d_len), GUIDING_KAPPA_MIN, GUIDING_KAPPA_MAX);
      }
    }

    float conv_w = M_1_4PI_F;
    float3 mup = mu;
    float prod_k = kappa;

    if (abs_g > 1.0e-3f) {
      const float cos_d = clamp(dot(mu, D), -1.0f, 1.0f);
      /* Exact Legendre 1st-moment spherical convolution (v_k * p_HG)(D). */
      const float g_conv = clamp(guiding_vmf_A3(kappa) * eff_g, -0.98f, 0.98f);
      const float fac = fmaxf(1.0f + g_conv * (g_conv - 2.0f * cos_d), 1.0e-4f);
      conv_w = (1.0f - g_conv * g_conv) / (M_4PI_F * fac * sqrtf(fac));

      /* Local log-gradient of HG phase at mu.D: sharpens forward-aligned lobes without pulling
       * narrow off-axis bright lights away from their angular center. */
      const float denom = fmaxf(1.0f + eff_g * (eff_g - 2.0f * cos_d), 1.0e-3f);
      const float kp_local = fminf((3.0f * abs_g) / denom, kappa_p_cap);
      const float3 vp = mu * kappa + phase_axis * kp_local;
      const float vp_len = len(vp);
      if (vp_len > 1.0e-5f) {
        mup = vp / vp_len;
        prod_k = clamp(vp_len, GUIDING_KAPPA_MIN, GUIDING_KAPPA_MAX);
      }
    }

    const float pw = w * conv_w;
    mup_arr[k] = mup;
    prod_k_arr[k] = prod_k;
    pw_arr[k] = pw;
    sum_prod_w += pw;
  }

  if (sum_prod_w > 1.0e-12f) {
    guiding_pack_product_lobes(
        mup_arr, prod_k_arr, pw_arr, sum_prod_w, dist->prod_mu_oct, dist->prod_kw);
  }
  else {
    return false;
  }

  dist->alpha = alpha;
  dist->valid = true;
  return true;
#else
  (void)kg;
  (void)P;
  (void)D;
  (void)phase_g;
  (void)volume_bounce;
  return false;
#endif
}

#ifdef __KERNEL_GPU__
ccl_device_noinline
#else
ccl_device_forceinline
#endif
    float guiding_volume_dist_pdf(const ccl_private GuidingVolumeDist *dist, const float3 wo)
{
  float pdf = 0.0f;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    const uint32_t kw = dist->prod_kw[k];
    if ((kw & 0xFFFFu) != 0u) {
      pdf += guiding_unpack_weight(kw) *
             guiding_vmf_pdf(guiding_oct_decode(dist->prod_mu_oct[k]), guiding_unpack_kappa(kw), wo);
    }
  }
  return pdf;
}

#ifdef __KERNEL_GPU__
ccl_device_noinline
#else
ccl_device_forceinline
#endif
    float guiding_volume_dist_sample(const ccl_private GuidingVolumeDist *dist,
                                     const float3 u,
                                     ccl_private float3 *wo)
{
  /* Pick lobe k using u.z, tracking the last non-zero-weight lobe so floating-point
   * rounding at u.z -> 1 can never fall through to a zero-weight lobe excluded by eval. */
  int chosen = 0;
  float cdf = 0.0f;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    const uint32_t kw = dist->prod_kw[k];
    if ((kw & 0xFFFFu) != 0u) {
      chosen = k;
      cdf += guiding_unpack_weight(kw);
      if (u.z < cdf) {
        break;
      }
    }
  }
  *wo = guiding_vmf_sample(guiding_oct_decode(dist->prod_mu_oct[chosen]),
                           guiding_unpack_kappa(dist->prod_kw[chosen]),
                           make_float2(u.x, u.y));
  return guiding_volume_dist_pdf(dist, *wo);
}

/* Illumination-Steered Dwivedi SSS query: reads the 3D spatial-hash cell at entry point P
 * (trained with radiance-weighted exit drift vectors) to compute a smooth 3D drift axis N_guide
 * and front-vs-back log-irradiance bias for Meng et al. (2016) slab guiding. Strictly unbiased
 * because the returned deterministic (N_guide, back_bias, steered_two_way, steered_back_frac) are
 * shared identically by Dwivedi sampling and MIS PDF evaluation across CPU and GPU step-cap
 * passes. */
ccl_device_guiding_cold void guiding_subsurface_dwivedi_params(
    KernelGlobals kg,
    const float3 P,
    const float3 N,
    ccl_private float3 *out_N_guide,
    ccl_private float *out_back_bias,
    ccl_private bool *out_steered_two_way,
    ccl_private float *out_steered_back_frac)
{
  *out_N_guide = N;
  *out_back_bias = 0.0f;
  *out_steered_two_way = false;
  *out_steered_back_frac = 0.0f;

#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.use_guiding ||
      (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_SSS) == 0)
  {
    return;
  }

  const uint32_t handle = guiding_resolve_cell(kg, P, zero_float3(), true, false, nullptr);
  if (handle == GUIDING_CELL_INVALID) {
    return;
  }
  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
  const ccl_global GuidingReadCell *cell = guiding_resolve_trained_cell(kg, fine_idx, P, nullptr);
  if (cell == nullptr) {
    return;
  }
  const uint32_t flags = cell->flags;
  if ((flags & GUIDING_CELL_FLAG_TRAINED) == 0u || (flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u ||
      cell->sample_count < 8.0f)
  {
    return;
  }

  float3 mean_dir = zero_float3();
  float w_sum = 0.0f;
  for (int k = 0; k < GUIDING_VMF_NUM_LOBES; ++k) {
    const GuidingVMFLobe lobe = cell->lobes[k];
    if (lobe.weight <= 0.0f) {
      continue;
    }
    const float3 mu = guiding_oct_decode(lobe.mu_oct);
    const float a3 = guiding_vmf_A3(clamp(lobe.kappa, GUIDING_KAPPA_MIN, GUIDING_KAPPA_MAX));
    mean_dir += mu * (lobe.weight * a3);
    w_sum += lobe.weight;
  }

  const float R = len(mean_dir);
  if (R <= 0.15f) {
    return;
  }

  const float3 D_illum = mean_dir / R;
  const float conf = clamp((cell->sample_count - 8.0f) / 24.0f, 0.0f, 1.0f);
  const float dir_strength = conf * clamp((R - 0.15f) / 0.55f, 0.0f, 0.85f);
  /* Smoothly align illumination axis into the +N hemisphere across grazing rim angles
   * (|dot(D_illum, N)| < 0.25) so N_guide and back_bias remain C^1 continuous at dot == 0
   * instead of flipping sign discontinuously across the grazing silhouette. */
  const float d_dot_n = dot(D_illum, N);
  const float rim_t = smoothstep(0.0f, 0.25f, fabsf(d_dot_n));
  const float3 D_hem = (d_dot_n >= 0.0f) ? D_illum : -D_illum;
  const float3 D_align = safe_normalize(mix(N, D_hem, rim_t));
  const float3 N_guide = safe_normalize(mix(N, D_align, dir_strength * 0.85f));

  /* Exact single-pass projection: sum_k w_k * (0.5 +/- 0.5 * a3_k * dot(mu_k, N_guide))
   * == 0.5 * (w_sum +/- dot(mean_dir, N_guide)), eliminating the redundant 2nd 6-lobe loop. */
  const float mean_proj = dot(mean_dir, N_guide);
  const float w_pos = 0.5f * (w_sum + mean_proj);
  const float w_neg = 0.5f * (w_sum - mean_proj);

  *out_N_guide = N_guide;
  *out_back_bias = conf * clamp(logf(fmaxf(w_neg, 0.02f) / fmaxf(w_pos, 0.02f)), -3.0f, 3.0f);
  if (w_neg > w_pos * 1.15f) {
    *out_steered_two_way = true;
    *out_steered_back_frac = clamp(conf * (w_neg / fmaxf(w_pos + w_neg, 1.0e-4f)), 0.05f, 0.85f);
  }
#else
  (void)kg;
  (void)P;
#endif
}

/* BSSRDF & Volume recording hooks (P3.4). */
ccl_device_forceinline void guiding_record_bssrdf_segment(ccl_attr_maybe_unused KernelGlobals kg,
                                                          ccl_attr_maybe_unused IntegratorState
                                                              state,
                                                          ccl_attr_maybe_unused const float3 P,
                                                          ccl_attr_maybe_unused const float3 wi)
{
}

ccl_device_forceinline void guiding_record_bssrdf_weight(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const Spectrum weight,
    ccl_attr_maybe_unused const Spectrum albedo)
{
}

/* Disk-SSS compatibility hook: clear stale entry-cell handle before exit shading. */
ccl_device_forceinline void guiding_record_bssrdf_bounce(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const float pdf,
    ccl_attr_maybe_unused const float3 N,
    ccl_attr_maybe_unused const float3 wo,
    ccl_attr_maybe_unused const Spectrum weight,
    ccl_attr_maybe_unused const Spectrum albedo)
{
#if defined(__KERNEL_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      kernel_data.integrator.use_guiding)
  {
    INTEGRATOR_STATE_WRITE(state, guiding, prev_cell_idx) = GUIDING_CELL_INVALID;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_unguided_pdf) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_guided_pdf) = -1.0f;
  }
#endif
}

/* Random-walk SSS exit hook: binds the 3D interior hash cell at P_in as prev_cell_idx with
 * drift direction safe_normalize(N_exit + 0.5 * d_hat), so direct NEE and indirect GI arriving
 * at P_exit automatically train the 3D Dwivedi illumination drift field for P_in.
 * Outlined on GPU so spatial-hash probing/atomics never spill registers in intersect_subsurface. */
#ifdef __KERNEL_GPU__
ccl_device_noinline
#else
ccl_device_forceinline
#endif
    void guiding_record_bssrdf_exit(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const float3 P_in,
    ccl_attr_maybe_unused const float3 P_exit,
    ccl_attr_maybe_unused const float3 N_exit,
    ccl_attr_maybe_unused const Spectrum walk_throughput)
{
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.use_guiding)
  {
    return;
  }
  if (!kernel_data.integrator.train_guiding ||
      (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SHADOW_CATCHER_PASS) != 0u)
  {
    INTEGRATOR_STATE_WRITE(state, guiding, prev_cell_idx) = GUIDING_CELL_INVALID;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_unguided_pdf) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_guided_pdf) = -1.0f;
    return;
  }

  const uint32_t sss_cell = guiding_resolve_cell(kg, P_in, zero_float3(), true, true, nullptr);
  INTEGRATOR_STATE_WRITE(state, guiding, prev_cell_idx) = sss_cell;
  if (sss_cell != GUIDING_CELL_INVALID) {
    const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(sss_cell);
    if (fine_idx < kernel_data.integrator.guiding_fine_capacity) {
      const ccl_global GuidingReadCell *cur_cell =
          &kernel_data_array(guiding_cells_read)[fine_idx];
      ccl_global GuidingWriteStats *wstats = &kernel_data_array(guiding_cells_write)[fine_idx];
      if ((cur_cell->flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u) {
        const uint32_t q_seed = INTEGRATOR_STATE(state, path, rng_pixel) ^
                                ((uint32_t)INTEGRATOR_STATE(state, path, sample) * 0x9E3779B9u +
                                 (uint32_t)INTEGRATOR_STATE(state, path, bounce));
        guiding_inc_queries_thinned(wstats, fine_idx, q_seed);
      }
      else if (atomic_load_uint32(&wstats->num_queries) == 0u) {
        atomic_store_uint32(&wstats->num_queries, 1u);
      }
      if (atomic_load_uint32(&wstats->sss_queries) == 0u) {
        atomic_store_uint32(&wstats->sss_queries, 1u);
      }
    }
    const float3 delta = P_exit - P_in;
    const float dist = len(delta);
    const float3 d_hat = (dist > 1.0e-5f) ? (delta / dist) : N_exit;
    const float3 drift_dir = safe_normalize(N_exit + 0.5f * d_hat);
    INTEGRATOR_STATE_WRITE(state, guiding, prev_wi_oct) = guiding_oct_encode(drift_dir);
    INTEGRATOR_STATE_WRITE(state, guiding, prev_hit_dist) = dist;
    const float entry_tp_avg = fmaxf(INTEGRATOR_STATE(state, subsurface, entry_tp_avg), 1.0e-8f);
    const float local_trans = average(fabs(walk_throughput)) / entry_tp_avg;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = isfinite_safe(local_trans) ?
                                                                      fminf(local_trans, 4.0f) :
                                                                      0.0f;
    /* SSS exit splats train 3D Dwivedi drift only, never surface/volume Newton alpha. */
    INTEGRATOR_STATE_WRITE(state, guiding, prev_unguided_pdf) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_guided_pdf) = -1.0f;
  }
  else {
    INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_unguided_pdf) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_guided_pdf) = -1.0f;
  }
#endif
}

ccl_device_forceinline void guiding_record_volume_segment(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const float3 P,
    ccl_attr_maybe_unused const float3 I,
    ccl_attr_maybe_unused const float hit_t = 0.0f,
    ccl_attr_maybe_unused const Spectrum scatter_albedo_weight = one_spectrum())
{
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.use_guiding)
  {
    return;
  }
  if ((INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SHADOW_CATCHER_PASS) != 0u) {
    INTEGRATOR_STATE_WRITE(state, guiding, current_cell_idx) = GUIDING_CELL_INVALID;
    return;
  }

  const bool train = (kernel_data.integrator.train_guiding != 0);
  if (!train && (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_VOLUME) == 0) {
    INTEGRATOR_STATE_WRITE(state, guiding, current_cell_idx) = GUIDING_CELL_INVALID;
    return;
  }
  const uint32_t handle = guiding_resolve_cell(kg, P, zero_float3(), true, train, nullptr);
  INTEGRATOR_STATE_WRITE(state, guiding, current_cell_idx) = handle;

  if (train && handle != GUIDING_CELL_INVALID) {
    const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
    if (fine_idx < kernel_data.integrator.guiding_fine_capacity) {
      const ccl_global GuidingReadCell *cur_cell =
          &kernel_data_array(guiding_cells_read)[fine_idx];
      ccl_global GuidingWriteStats *wstats = &kernel_data_array(guiding_cells_write)[fine_idx];
      if ((cur_cell->flags & GUIDING_CELL_FLAG_GATED_OFF) == 0u) {
        const uint32_t q_seed = INTEGRATOR_STATE(state, path, rng_pixel) ^
                                ((uint32_t)INTEGRATOR_STATE(state, path, sample) * 0x9E3779B9u +
                                 (uint32_t)INTEGRATOR_STATE(state, path, bounce));
        guiding_inc_queries_thinned(wstats, fine_idx, q_seed);
      }
      else if (atomic_load_uint32(&wstats->num_queries) == 0u) {
        atomic_store_uint32(&wstats->num_queries, 1u);
      }

      /* Multi-bounce volume indirect bootstrapping: propagate trained mean spherical indirect
       * radiance back to the previous surface/volume cell so deep cloud cores converge quickly. */
      const uint32_t prev_h = INTEGRATOR_STATE(state, guiding, prev_cell_idx);
      const float prev_scale = INTEGRATOR_STATE(state, guiding, prev_trans_over_pdf);
      if (prev_h != GUIDING_CELL_INVALID && prev_scale > 0.0f &&
          (cur_cell->flags & GUIDING_CELL_FLAG_TRAINED) != 0u &&
          cur_cell->indirect_irradiance_est > 1.0e-6f)
      {
        const float scatter_w = clamp(average(scatter_albedo_weight), 0.0f, 4.0f);
        if (scatter_w > 1.0e-4f) {
          const float dist = INTEGRATOR_STATE(state, guiding, prev_hit_dist) + hit_t;
          const uint32_t prev_wi = INTEGRATOR_STATE(state, guiding, prev_wi_oct);
          const float prev_pb = INTEGRATOR_STATE(state, guiding, prev_unguided_pdf);
          const float prev_pg = INTEGRATOR_STATE(state, guiding, prev_guided_pdf);
          guiding_splat_radiance(kg,
                                 prev_h,
                                 prev_wi,
                                 dist,
                                 scatter_w * cur_cell->indirect_irradiance_est * prev_scale,
                                 true,
                                 prev_pb,
                                 prev_pg);
        }
      }
    }
  }
  (void)I;
#endif
}

ccl_device_forceinline void guiding_record_volume_bounce(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const Spectrum weight,
    ccl_attr_maybe_unused const float pdf,
    ccl_attr_maybe_unused const float3 wo,
    ccl_attr_maybe_unused const float roughness)
{
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.use_guiding)
  {
    return;
  }
  if ((INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SHADOW_CATCHER_PASS) != 0u) {
    INTEGRATOR_STATE_WRITE(state, guiding, prev_cell_idx) = GUIDING_CELL_INVALID;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_unguided_pdf) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_guided_pdf) = -1.0f;
    return;
  }

  /* Always propagate prev_cell_idx (even when train_guiding == 0) so forward BSDF/phase-hit
   * light_tree_pdf() reads the volume cell's 0xFFFFFFFFu visibility mask instead of a stale
   * surface cell mask from prior bounces. */
  const uint32_t cur_h = INTEGRATOR_STATE(state, guiding, current_cell_idx);
  INTEGRATOR_STATE_WRITE(state, guiding, prev_cell_idx) = cur_h;

  if (kernel_data.integrator.train_guiding != 0) {
    if (cur_h != GUIDING_CELL_INVALID && pdf > 1.0e-7f) {
      INTEGRATOR_STATE_WRITE(state, guiding, prev_wi_oct) = guiding_oct_encode(wo);
      INTEGRATOR_STATE_WRITE(state, guiding, prev_hit_dist) = 0.0f;
      INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 1.0f / fmaxf(pdf, M_1_4PI_F);
    }
    else {
      INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 0.0f;
    }
  }
  (void)weight;
  (void)roughness;
#endif
}

ccl_device_forceinline void guiding_record_volume_transmission(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const float3 transmittance_weight)
{
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.train_guiding)
  {
    return;
  }
  if ((INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SHADOW_CATCHER_PASS) != 0u) {
    return;
  }
  const float prev_scale = INTEGRATOR_STATE(state, guiding, prev_trans_over_pdf);
  if (prev_scale > 0.0f) {
    /* Preserve unbiased volume transmission / ratio-tracking weights > 1.0 (no [0, 1] upper cap). */
    const float tw = fmaxf(average(transmittance_weight), 0.0f);
    INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = isfinite_safe(tw) ?
                                                                      (prev_scale * tw) :
                                                                      0.0f;
  }
#endif
}

ccl_device_forceinline void guiding_record_volume_emission(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const Spectrum Le,
    ccl_attr_maybe_unused const float emit_dist = 1.0f)
{
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.train_guiding)
  {
    return;
  }
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  if ((path_flag & PATH_RAY_SHADOW_CATCHER_PASS) != 0u) {
    return;
  }
  if ((path_flag & PATH_RAY_TERMINATE_IN_NEXT_VOLUME) != 0u) {
    const float p_cont = float(INTEGRATOR_STATE(state, path, continuation_probability));
    if (p_cont > 0.0f && p_cont < 1.0f) {
      return;
    }
  }
  const uint32_t prev_h = INTEGRATOR_STATE(state, guiding, prev_cell_idx);
  const float prev_scale = INTEGRATOR_STATE(state, guiding, prev_trans_over_pdf);
  if (prev_h == GUIDING_CELL_INVALID || prev_scale <= 0.0f) {
    return;
  }
  const float lum = average(Le);
  if (lum > 1.0e-8f) {
    const float dist = INTEGRATOR_STATE(state, guiding, prev_hit_dist) + fmaxf(emit_dist, 1.0e-3f);
    const uint32_t prev_wi = INTEGRATOR_STATE(state, guiding, prev_wi_oct);
    const float prev_pb = INTEGRATOR_STATE(state, guiding, prev_unguided_pdf);
    const float prev_pg = INTEGRATOR_STATE(state, guiding, prev_guided_pdf);
    guiding_splat_radiance(kg, prev_h, prev_wi, dist, lum * prev_scale, false, prev_pb, prev_pg);
  }
#endif
}

ccl_device_forceinline void guiding_record_continuation_probability(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const float continuation_probability)
{
#if defined(__KERNEL_GUIDING__)
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) ||
      !kernel_data.integrator.train_guiding)
  {
    return;
  }
  if ((INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SHADOW_CATCHER_PASS) != 0u) {
    return;
  }
  if (continuation_probability > 0.0f && continuation_probability < 1.0f) {
    const float prev_scale = INTEGRATOR_STATE(state, guiding, prev_trans_over_pdf);
    if (prev_scale > 0.0f) {
      INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) =
          prev_scale * (1.0f / fmaxf(continuation_probability, 0.05f));
    }
  }
#endif
}

ccl_device_forceinline void guiding_write_debug_passes(
    ccl_attr_maybe_unused KernelGlobals kg,
    ccl_attr_maybe_unused IntegratorState state,
    ccl_attr_maybe_unused const ccl_private ShaderData *sd,
    ccl_attr_maybe_unused ccl_global float *ccl_restrict render_buffer)
{
}

CCL_NAMESPACE_END
