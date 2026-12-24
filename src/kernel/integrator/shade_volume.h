/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/closure/volume.h"

#include "kernel/film/denoising_passes.h"
#include "kernel/film/light_passes.h"

#include "kernel/integrator/guiding.h"
#include "kernel/integrator/intersect_closest.h"
#include "kernel/integrator/path_state.h"
#include "kernel/integrator/shadow_linking.h"
#include "kernel/integrator/state.h"
#include "kernel/integrator/state_flow.h"
#include "kernel/integrator/volume_shader.h"
#include "kernel/integrator/volume_stack.h"

#include "kernel/light/light.h"
#include "kernel/light/sample.h"

#include "kernel/geom/shader_data.h"

#include "kernel/sample/lcg.h"

#include "util/atomic.h"

CCL_NAMESPACE_BEGIN

/* Events for probabilistic scattering. */

enum VolumeIntegrateEvent {
  VOLUME_PATH_SCATTERED = 0,
  VOLUME_PATH_ATTENUATED = 1,
  VOLUME_PATH_MISSED = 2,
  VOLUME_PATH_CACHE_MISS = 3
};

#ifdef __VOLUME__

struct VolumeIntegrateResult {
  /* Throughput and offset for direct light scattering. */
  bool direct_scatter;
  Spectrum direct_throughput;
  float direct_t;
  ShaderVolumePhases direct_phases;
#  if defined(__PATH_GUIDING__)
  VolumeSampleMethod direct_sample_method;
#  endif

  /* Throughput and offset for indirect light scattering. */
  bool indirect_scatter;
  Spectrum indirect_throughput;
  float indirect_t;
  ShaderVolumePhases indirect_phases;
};

/* We use both volume octree and volume stack, sometimes they disagree on whether a point is inside
 * a volume or not. We accept small numerical precision issues, above this threshold the volume
 * stack shall prevail. */
/* TODO(weizhen): tweak this value. */
#  define OVERLAP_EXP 5e-4f
/* Restrict the number of steps in case of numerical problems */
#  define VOLUME_MAX_STEPS 1024
/* Number of mantissa bits of floating-point numbers. */
#  define MANTISSA_BITS 23

/* Volume shader properties
 *
 * extinction coefficient = absorption coefficient + scattering coefficient
 * sigma_t = sigma_a + sigma_s */

struct VolumeShaderCoefficients {
  Spectrum sigma_t;
  Spectrum sigma_s;
  Spectrum emission;
};

struct EquiangularCoefficients {
  float3 P;
  Interval<float> t_range;
};

/* Evaluate extinction coefficient at `sd->P`. */
template<const bool shadow, typename IntegratorGenericState>
ccl_device_inline Spectrum volume_shader_eval_extinction(KernelGlobals kg,
                                                         const IntegratorGenericState state,
                                                         ccl_private ShaderData *ccl_restrict sd,
                                                         const PathRayVisibility path_visibility,
                                                         uint32_t path_flag)
{
  /* Use extinction flag to avoid storing phase function and evaluating emission. */
  path_flag |= PATH_RAY_EXTINCTION;

  volume_shader_eval<shadow>(kg, state, sd, path_visibility, path_flag);

  return (sd->runtime_flag & SR_EXTINCTION) ? sd->closure_transparent_extinction : zero_spectrum();
}

/* Evaluate shader to get absorption, scattering and emission at P. */
ccl_device_inline bool volume_shader_sample(KernelGlobals kg,
                                            IntegratorState state,
                                            ccl_private ShaderData *ccl_restrict sd,
                                            ccl_private VolumeShaderCoefficients *coeff)
{
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  volume_shader_eval<false>(kg, state, sd, path_visibility, path_flag);

  if (!(sd->runtime_flag & (SR_EXTINCTION | SR_SCATTER | SR_EMISSION))) {
    return false;
  }

  coeff->sigma_s = zero_spectrum();
  coeff->sigma_t = (sd->runtime_flag & SR_EXTINCTION) ? sd->closure_transparent_extinction :
                                                        zero_spectrum();
  coeff->emission = (sd->runtime_flag & SR_EMISSION) ? sd->closure_emission_background :
                                                       zero_spectrum();

  if (sd->runtime_flag & SR_SCATTER) {
    for (int i = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd->closure[i];

      if (CLOSURE_IS_VOLUME(sc->type)) {
        coeff->sigma_s += sc->weight;
      }
    }
  }

  return true;
}

/* -------------------------------------------------------------------- */
/** \name Hierarchical DDA for ray tracing the volume octree
 *
 * Following "Efficient Sparse Voxel Octrees" by Samuli Laine and Tero Karras,
 * and the implementation in https://dubiousconst282.github.io/2024/10/03/voxel-ray-tracing/
 *
 * The ray segment is transformed into octree space [1, 2), with `ray->D` pointing all negative
 * directions. At each ray tracing step, we intersect the backface of the current active leaf node
 * to find `t.max`, then store a point `current_P` which lies in the adjacent leaf node. The next
 * leaf node is found by checking the higher bits of `current_P`.
 *
 * The paper suggests to keep a stack of parent nodes, in practice such a stack (even when the size
 * is just 8) slows down performance on GPU. Instead we store the parent index in the leaf node
 * directly, since there is sufficient space due to alignment.
 *
 * \{ */

struct OctreeTracing {
  /* Index of current active leaf node in `volume_tree_nodes` (-1 if unset). */
  int node_idx = -1;

  /* Index of current active octree root in `volume_tree_roots` (-1 if unset). */
  int root_idx = -1;

  /* Current active ray segment, typically spans from the front face to the back face of the
   * current leaf node. */
  Interval<float> t;

  /* Ray origin in octree coordinate space. */
  packed_float3 ray_P;

  /* Ray direction in octree coordinate space. */
  packed_float3 ray_D;

  /* Current active position in octree coordinate space. */
  uint3 current_P;

  /* Object and shader which the octree represents. */
  VolumeStack entry = {OBJECT_NONE, SHADER_NONE};

  /* Scale of the current active leaf node, relative to the smallest possible size representable by
   * float. Initialize to the number of float mantissa bits. */
  uint8_t scale = MANTISSA_BITS;
  uint8_t next_scale;
  /* Mark the dimension (x,y,z) to negate the ray so that we find the correct octant. */
  uint8_t octant_mask;

  /* Whether multiple volumes overlap in the ray segment. */
  bool no_overlap = false;

  /* Maximum and minimum per-channel extinction/emission in the current segment. */
  Extrema<Spectrum> sigma = {zero_spectrum(), zero_spectrum()};

  ccl_device_inline_method OctreeTracing(const float tmin)
  {
    /* Initialize t.max to FLT_MAX so that any intersection with the node face is smaller. */
    t = {tmin, FLT_MAX};
  }

  enum Dimension { DIM_X = 1U << 0U, DIM_Y = 1U << 1U, DIM_Z = 1U << 2U };

  /* Given ray origin `P` and direction `D` in object space, convert them into octree space
   * [1.0, 2.0).
   * Returns false if ray is leaving the octree or octree has degenerate shape. */
  ccl_device_inline_method bool to_octree_space(ccl_private const float3 &P,
                                                ccl_private const float3 &D,
                                                const float3 scale,
                                                const float3 translation)
  {
    if (!isfinite_safe(scale)) {
      /* Octree with a degenerate shape. */
      return false;
    }

    /* Starting point of octree tracing. */
    float3 local_P = (P + D * t.min) * scale + translation;
    ray_D = D * scale;

    /* Select octant mask to mirror the coordinate system so that ray direction is negative along
     * each axis, and adjust `local_P` accordingly. */
    const auto positive = ray_D > 0.0f;
    octant_mask = (!!positive.x * DIM_X) | (!!positive.y * DIM_Y) | (!!positive.z * DIM_Z);
    local_P = select(positive, 3.0f - local_P, local_P);

    /* Clamp to the largest floating-point number smaller than 2.0f, for numerical stability. */
    local_P = min(local_P, make_float3(1.9999999f));
    current_P = float3_as_uint3(local_P);

    ray_D = -fabs(ray_D);

    /* Ray origin. */
    ray_P = local_P - ray_D * t.min;

    /* Returns false if point lies outside of the octree and the ray is leaving the octree. */
    return all(local_P > 1.0f);
  }

  /* Find the bounding box min of the node that `current_P` lies in within the current scale. */
  ccl_device_inline_method float3 floor_pos() const
  {
    /* Erase bits lower than scale. */
    const uint mask = ~0u << scale;
    return make_float3(__uint_as_float(current_P.x & mask),
                       __uint_as_float(current_P.y & mask),
                       __uint_as_float(current_P.z & mask));
  }

  /* Find arbitrary position inside the next node.
   * We use the end of the current segment offsetted by half of the minimal node size in the normal
   * direction of the last face intersection. */
  ccl_device_inline_method void find_next_pos(const float3 bbox_min,
                                              const float3 t,
                                              const float tmax)
  {
    constexpr float half_size = 1.0f / (2 << VOLUME_OCTREE_MAX_DEPTH);
    const uint3 next_P = float3_as_uint3(
        select(t == tmax, bbox_min - half_size, ray_D * tmax + ray_P));

    /* Find the nearest common ancestor of two positions by checking the shared higher bits. */
    const uint diff = (current_P.x ^ next_P.x) | (current_P.y ^ next_P.y) |
                      (current_P.z ^ next_P.z);

    current_P = next_P;
    next_scale = 32u - count_leading_zeros(diff);
  }

  /* See `ray_aabb_intersect()`. We only need to intersect the 3 back sides because the ray
   * direction is all negative. */
  ccl_device_inline_method float ray_voxel_intersect(const float ray_tmax)
  {
    const float3 bbox_min = floor_pos();

    /* Distances to the three surfaces. */
    float3 intersect_t = (bbox_min - ray_P) / ray_D;

    /* Select the smallest element that is larger than `t.min`, to avoid self intersection. */
    intersect_t = select(intersect_t > t.min, intersect_t, make_float3(FLT_MAX));

    /* The first intersection is given by the smallest t. */
    const float tmax = reduce_min(intersect_t);

    find_next_pos(bbox_min, intersect_t, tmax);

    return fminf(tmax, ray_tmax);
  }

  /* Returns the octant of `current_P` in the node at given scale. */
  ccl_device_inline_method int get_octant() const
  {
    const uint8_t x = (current_P.x >> scale) & 1u;
    const uint8_t y = ((current_P.y >> scale) & 1u) << 1u;
    const uint8_t z = ((current_P.z >> scale) & 1u) << 2u;
    return (x | y | z) ^ octant_mask;
  }
};

/* Unpack density extrema from a flattened 16B octree node (plus optional chromatic sideband). */
ccl_device_inline Extrema<Spectrum> volume_node_get_sigma(KernelGlobals kg,
                                                          const int node_idx,
                                                          const int root_idx)
{
  if (kernel_data.integrator.use_spectral_volume_majorants && root_idx >= 0) {
    const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots, root_idx);
    if (kroot->spectral_node_offset >= 0) {
      const ccl_global KernelOctreeSpectralNode *kspec =
          &kernel_data_array(volume_tree_nodes_spectral)[kroot->spectral_node_offset +
                                                         (node_idx - kroot->id)];
      return {
          rgb_to_spectrum(make_float3(kspec->sigma_min[0], kspec->sigma_min[1], kspec->sigma_min[2])),
          rgb_to_spectrum(make_float3(kspec->sigma_max[0], kspec->sigma_max[1], kspec->sigma_max[2]))};
    }
  }
  const ccl_global KernelOctreeNode *knode = &kernel_data_array(volume_tree_nodes)[node_idx];
  return {make_spectrum(knode->sigma_min), make_spectrum(knode->sigma_max)};
}

/* Lock-free monotonic leaf majorant refinement (Misso et al. 2023). Plain-read guard ensures
 * converged leaves execute zero atomic instructions. */
ccl_device_inline void volume_node_refine_max(KernelGlobals kg,
                                              const int node_idx,
                                              const int root_idx,
                                              const float3 candidate_unscaled)
{
  ccl_global KernelOctreeNode *knode = &kernel_data_array(volume_tree_nodes)[node_idx];
  const float scalar_cand = reduce_max(candidate_unscaled);
  if (scalar_cand > knode->sigma_max && isfinite_safe(scalar_cand)) {
    atomic_max_nonneg_float(&knode->sigma_max, scalar_cand);
  }
  if (root_idx >= 0) {
    const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots, root_idx);
    if (kroot->spectral_node_offset >= 0) {
      ccl_global KernelOctreeSpectralNode *kspec =
          &kernel_data_array(volume_tree_nodes_spectral)[kroot->spectral_node_offset +
                                                         (node_idx - kroot->id)];
      if (candidate_unscaled.x > kspec->sigma_max[0] && isfinite_safe(candidate_unscaled.x)) {
        atomic_max_nonneg_float(&kspec->sigma_max[0], candidate_unscaled.x);
      }
      if (candidate_unscaled.y > kspec->sigma_max[1] && isfinite_safe(candidate_unscaled.y)) {
        atomic_max_nonneg_float(&kspec->sigma_max[1], candidate_unscaled.y);
      }
      if (candidate_unscaled.z > kspec->sigma_max[2] && isfinite_safe(candidate_unscaled.z)) {
        atomic_max_nonneg_float(&kspec->sigma_max[2], candidate_unscaled.z);
      }
    }
  }
}

/* Lock-free monotonic leaf minorant refinement (tightens P1.3 lower bound on procedural holes). */
ccl_device_inline void volume_node_refine_min(KernelGlobals kg,
                                              const int node_idx,
                                              const int root_idx,
                                              const float3 observed_unscaled)
{
  ccl_global KernelOctreeNode *knode = &kernel_data_array(volume_tree_nodes)[node_idx];
  const float scalar_obs = reduce_max(observed_unscaled);
  if (scalar_obs < knode->sigma_min && scalar_obs >= 0.0f) {
    atomic_min_nonneg_float(&knode->sigma_min, scalar_obs);
  }
  if (root_idx >= 0) {
    const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots, root_idx);
    if (kroot->spectral_node_offset >= 0) {
      ccl_global KernelOctreeSpectralNode *kspec =
          &kernel_data_array(volume_tree_nodes_spectral)[kroot->spectral_node_offset +
                                                         (node_idx - kroot->id)];
      if (observed_unscaled.x < kspec->sigma_min[0] && observed_unscaled.x >= 0.0f) {
        atomic_min_nonneg_float(&kspec->sigma_min[0], observed_unscaled.x);
      }
      if (observed_unscaled.y < kspec->sigma_min[1] && observed_unscaled.y >= 0.0f) {
        atomic_min_nonneg_float(&kspec->sigma_min[1], observed_unscaled.y);
      }
      if (observed_unscaled.z < kspec->sigma_min[2] && observed_unscaled.z >= 0.0f) {
        atomic_min_nonneg_float(&kspec->sigma_min[2], observed_unscaled.z);
      }
    }
  }
}

/* Returns true when all spectral channels share the same majorant (zero overhead fast path). */
ccl_device_inline bool volume_majorant_is_scalar(const Spectrum sigma_max)
{
  const float hi = reduce_max(sigma_max);
  const float lo = reduce_min(sigma_max);
  return (hi - lo) <= 1e-6f * hi;
}

/* Throughput-weighted spectral channel selection PDF p_c = |beta_c| / sum_k |beta_k|
 * (Miller et al. 2019). Preserves exact multi-voxel telescoping across octree boundaries. */
ccl_device_inline Spectrum volume_spectral_channel_pdf(const Spectrum throughput)
{
  const Spectrum w = fabs(throughput);
  const float sum = reduce_add(w);
  if ((1.0f - sum) < 1.0f) {
    return w / sum;
  }
  return make_spectrum(1.0f / SPECTRUM_CHANNELS);
}

/* Sample hero channel majorant rate according to `p_ch` directly in registers (avoids dynamic
 * stack indexing on GPU), never selecting a zero-probability channel. */
ccl_device_inline float volume_spectral_sample_sigma(const Spectrum sigma_max,
                                                     const Spectrum p_ch,
                                                     const float r)
{
  if (r < p_ch.x) {
    return sigma_max.x;
  }
  if (r < p_ch.x + p_ch.y) {
    return sigma_max.y;
  }
  return (p_ch.z > 0.0f) ? sigma_max.z : ((p_ch.y > 0.0f) ? sigma_max.y : sigma_max.x);
}

/* Compute log-sum-exp stabilized spectral voxel-exit weight:
 *   w_exit[c] = exp(-sigma_max[c] * dt) / sum_k(p_ch[k] * exp(-sigma_max[k] * dt))
 * and optional mixture hazard rate sigma_mis = p_mix(dt) / P_mix(dt) for Equiangular MIS. */
ccl_device_inline Spectrum volume_spectral_exit_weight(const Spectrum sigma_max,
                                                       const Spectrum p_ch,
                                                       const float dt,
                                                       const bool compute_mis,
                                                       ccl_private float &sigma_mis)
{
  const Spectrum tau = sigma_max * dt;
  const float mu = reduce_min(select(p_ch > 0.0f, tau, make_spectrum(FLT_MAX)));
  const Spectrum e = select(p_ch > 0.0f, exp(-max(tau - mu, zero_spectrum())), zero_spectrum());
  const float P_mix = dot(p_ch, e);
  if (compute_mis) {
    sigma_mis = safe_divide(dot(p_ch, sigma_max * e), P_mix);
  }
  return safe_divide(e, P_mix);
}

/* Compute log-sum-exp stabilized dimensionless spectral collision weight:
 *   W_coll[c] = actual_majorant[c] * exp(-actual_majorant[c] * dt) / p_mix(dt)
 * where p_mix(dt) = sum_k(p_ch[k] * sigma_max[k] * exp(-sigma_max[k] * dt)),
 * plus optional mixture hazard rate sigma_mis = p_mix(dt) / P_mix(dt) for Equiangular MIS. */
ccl_device_inline Spectrum volume_spectral_collision_weight(const Spectrum sigma_max,
                                                            const Spectrum actual_majorant,
                                                            const Spectrum p_ch,
                                                            const float dt,
                                                            const bool compute_mis,
                                                            ccl_private float &sigma_mis)
{
  const Spectrum tau_m = sigma_max * dt;
  const Spectrum active_m = p_ch * sigma_max;
  const float mu = reduce_min(select(active_m > 0.0f, tau_m, make_spectrum(FLT_MAX)));
  const Spectrum e_m = select(
      active_m > 0.0f, exp(-max(tau_m - mu, zero_spectrum())), zero_spectrum());
  const float D_mix = dot(p_ch, sigma_max * e_m);
  if (compute_mis) {
    const Spectrum e_zero = select(
        p_ch > 0.0f, make_spectrum(expf(fminf(mu, 80.0f))), zero_spectrum());
    const float P_mix = dot(p_ch, select(active_m > 0.0f, e_m, e_zero));
    sigma_mis = fmaxf(safe_divide(D_mix, P_mix), FLT_MIN);
  }
  Spectrum e_a = e_m;
  if (!is_zero(actual_majorant - sigma_max)) {
    const Spectrum tau_a = actual_majorant * dt;
    const Spectrum exp_a = select(sigma_max > 0.0f,
                                  max(tau_a - mu, zero_spectrum()),
                                  max(tau_a - mu, make_spectrum(-20.0f)));
    e_a = select((p_ch * actual_majorant) > 0.0f, exp(-exp_a), zero_spectrum());
  }
  return safe_divide(actual_majorant * e_a, D_mix);
}

/* Check if an octree node is leaf node. */
ccl_device_inline bool volume_node_is_leaf(const ccl_global KernelOctreeNode *knode)
{
  return knode->first_child == -1;
}

/* Find the leaf node of the current position, and replace `octree.node_idx` with that node. */
ccl_device void volume_voxel_get(KernelGlobals kg, ccl_private OctreeTracing &octree)
{
  while (true) {
    const int first_child = kernel_data_array(volume_tree_nodes)[octree.node_idx].first_child;
    if (first_child == -1) {
      break;
    }
    octree.scale -= 1;
    octree.node_idx = first_child + octree.get_octant();
  }
}

/* If there exists a Light Path Node, it could affect the density evaluation at runtime.
 * Randomly sample a few points on the ray to estimate the extrema. */
template<const bool shadow, typename IntegratorGenericState>
ccl_device_noinline Extrema<Spectrum> volume_estimate_extrema(
    KernelGlobals kg,
    const ccl_private Ray *ccl_restrict ray,
    ccl_private ShaderData *ccl_restrict sd,
    const IntegratorGenericState state,
    const ccl_private RNGState *rng_state,
    const PathRayVisibility path_visibility,
    const uint32_t path_flag,
/* Work around apparent HIP compiler bug. */
#  ifdef __KERNEL_HIP__
    const ccl_private OctreeTracing &octree
#  else
    const Interval<float> t,
    const VolumeStack entry
#  endif
)
{
#  ifdef __KERNEL_HIP__
  const ccl_private Interval<float> &t = octree.t;
  const ccl_private VolumeStack &entry = octree.entry;
#  endif
  const bool homogeneous = volume_is_homogeneous(kg, entry);
  const int samples = homogeneous ? 1 : 4;
  const float shade_offset = homogeneous ?
                                 0.5f :
                                 path_state_rng_2D(kg, rng_state, PRNG_VOLUME_SHADE_OFFSET).y;
  const float step_size = t.length() / float(samples);

  /* Do not allocate closures. */
  sd->num_closure_left = 0;

  Extrema<Spectrum> extrema = {make_spectrum(FLT_MAX), make_spectrum(-FLT_MAX)};
  for (int i = 0; i < samples; i++) {
    const float shade_t = t.min + (shade_offset + i) * step_size;
    sd->P = ray->P + ray->D * shade_t;

    sd->closure_transparent_extinction = zero_float3();
    sd->closure_emission_background = zero_float3();

    volume_shader_eval_entry<shadow, KERNEL_FEATURE_NODE_MASK_VOLUME>(
        kg, state, sd, entry, path_visibility, path_flag);

    const Spectrum sigma = sd->closure_transparent_extinction;
    const Spectrum emission = sd->closure_emission_background;

    extrema = merge(extrema, max(sigma, emission));
  }

  if (!homogeneous) {
    /* Slightly increase the majorant in case the estimation is not accurate. */
    extrema.max = max(make_spectrum(0.5f), extrema.max * 1.5f);
  }

  return extrema;
}

/* Given an octree node, compute its per-channel extrema.
 * In most common cases, the extrema are already stored in the node, but if the shader contains
 * a light path node, we need to evaluate the densities on the fly. */
template<const bool shadow, typename IntegratorGenericState>
ccl_device_inline Extrema<Spectrum> volume_object_get_extrema(
    KernelGlobals kg,
    const ccl_private Ray *ccl_restrict ray,
    ccl_private ShaderData *ccl_restrict sd,
    const IntegratorGenericState state,
    const ccl_private OctreeTracing &octree,
    const ccl_private RNGState *rng_state,
    const PathRayVisibility path_visibility,
    const uint32_t path_flag)
{
  const int shader_flag = kernel_data_fetch(shaders, (octree.entry.shader & SHADER_MASK)).flags;
  Extrema<Spectrum> extrema;
  if ((path_visibility & PATH_RAY_VISIBILITY_CAMERA) || !(shader_flag & SD_HAS_LIGHT_PATH_NODE)) {
    /* Use the baked volume density extrema. */
    const float density_scale = object_volume_density(kg, octree.entry.object);
    extrema = volume_node_get_sigma(kg, octree.node_idx, octree.root_idx) *
              make_spectrum(density_scale);
  }
  else {
#  ifdef __KERNEL_HIP__
    extrema = volume_estimate_extrema<shadow>(
        kg, ray, sd, state, rng_state, path_visibility, path_flag, octree);
#  else
    extrema = volume_estimate_extrema<shadow>(
        kg, ray, sd, state, rng_state, path_visibility, path_flag, octree.t, octree.entry);
#  endif
  }

  if (!kernel_data.integrator.use_spectral_volume_majorants) {
    return {make_spectrum(reduce_max(extrema.min)), make_spectrum(reduce_max(extrema.max))};
  }
  return extrema;
}

/* Find the octree root index in the kernel array that corresponds to the volume stack entry. */
ccl_device_inline int volume_find_octree_root_index(KernelGlobals kg, const VolumeStack entry)
{
  int root = kernel_data_fetch(volume_tree_root_ids, entry.object);
  const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots, root);
  while ((entry.shader & SHADER_MASK) != kroot->shader) {
    /* If one object has multiple shaders, we store the index of the last shader, and search
     * backwards for the octree with the corresponding shader. */
    kroot = &kernel_data_fetch(volume_tree_roots, --root);
  }
  return root;
}

template<const bool shadow, typename IntegratorGenericState>
ccl_device bool volume_octree_setup_single(KernelGlobals kg,
                                           const ccl_private Ray *ccl_restrict ray,
                                           ccl_private ShaderData *ccl_restrict sd,
                                           const IntegratorGenericState state,
                                           const ccl_private RNGState *rng_state,
                                           const PathRayVisibility path_visibility,
                                           const uint32_t path_flag,
                                           ccl_private OctreeTracing &local,
                                           const VolumeStack skip,
                                           const int index)
{
  const VolumeStack entry = volume_stack_read<shadow>(state, index);

  if (entry.shader == SHADER_NONE) {
    return false;
  }

  if (entry.object == skip.object && entry.shader == skip.shader) {
    return true;
  }

  const int root_idx = volume_find_octree_root_index(kg, entry);
  const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots, root_idx);

  local.node_idx = kroot->id;
  local.root_idx = root_idx;
  local.entry = entry;

  /* Convert to object space. */
  float3 local_P = ray->P, local_D = ray->D;
  if (!(kernel_data_fetch(object_flag, entry.object) & SD_OBJECT_TRANSFORM_APPLIED)) {
    const Transform itfm = object_fetch_transform(kg, entry.object, OBJECT_INVERSE_TRANSFORM);
    local_P = transform_point(&itfm, ray->P);
    local_D = transform_direction(&itfm, ray->D);
  }

  /* Convert to octree space. */
  if (local.to_octree_space(local_P, local_D, kroot->scale, kroot->translation)) {
    volume_voxel_get(kg, local);
    local.t.max = local.ray_voxel_intersect(ray->tmax);
  }
  else {
    /* Current ray segment lies outside of the octree, usually happens with implicit volume, i.e.
     * everything behind a surface is considered as volume. */
    local.t.max = ray->tmax;
  }

  local.sigma = volume_object_get_extrema<shadow>(
      kg, ray, sd, state, local, rng_state, path_visibility, path_flag);
  return true;
}

/* Find the current active ray segment.
 * We might have multiple overlapping octrees, so find the smallest `tmax` of all and store the
 * information of that octree in `OctreeTracing`.
 * Meanwhile, accumulate the density of all the leaf nodes that overlap with the active segment. */
template<const bool shadow, typename IntegratorGenericState>
ccl_device bool volume_octree_setup(KernelGlobals kg,
                                    const ccl_private Ray *ccl_restrict ray,
                                    ccl_private ShaderData *ccl_restrict sd,
                                    const IntegratorGenericState state,
                                    const ccl_private RNGState *rng_state,
                                    const PathRayVisibility path_visibility,
                                    const uint32_t path_flag,
                                    ccl_private OctreeTracing &global)
{
  if (global.no_overlap) {
    /* If the current active octree is already set up. */
    return !global.t.is_empty();
  }

  const VolumeStack skip = global.entry;

  int i = 0;
  for (;; i++) {
    /* Loop through all the object in the volume stack and find their octrees. */
    OctreeTracing local(global.t.min);
    if (!volume_octree_setup_single<shadow>(
            kg, ray, sd, state, rng_state, path_visibility, path_flag, local, skip, i))
    {
      break;
    }

    global.sigma += local.sigma;
    if (local.t.max <= global.t.max) {
      /* Replace the current active octree with the one that has the smallest `tmax`. */
      local.sigma = global.sigma;
      global = local;
    }
  }

  if (i == 1) {
    global.no_overlap = true;
  }

  return (global.node_idx >= 0) && !global.t.is_empty();
}

/* Advance to the next adjacent leaf node and update the active interval. */
template<const bool shadow, typename IntegratorGenericState>
ccl_device_inline bool volume_octree_advance(KernelGlobals kg,
                                             const ccl_private Ray *ccl_restrict ray,
                                             ccl_private ShaderData *ccl_restrict sd,
                                             const IntegratorGenericState state,
                                             const ccl_private RNGState *rng_state,
                                             const PathRayVisibility path_visibility,
                                             const uint32_t path_flag,
                                             ccl_private OctreeTracing &octree)
{
  if (octree.t.max >= ray->tmax) {
    /* Reached the last segment. */
    return false;
  }

  if (octree.next_scale > MANTISSA_BITS) {
    if (fabsf(octree.t.max - ray->tmax) <= OVERLAP_EXP) {
      /* This could happen due to numerical issues, when the bounding box overlaps with a
       * primitive, but different intersections are registered for octree and ray intersection. */
      return false;
    }

    /* Outside of the root node, continue tracing using the extrema of the root node. */
    octree.t = {octree.t.max, ray->tmax};
    const int root_idx = (octree.root_idx >= 0) ?
                             octree.root_idx :
                             volume_find_octree_root_index(kg, octree.entry);
    octree.node_idx = kernel_data_fetch(volume_tree_roots, root_idx).id;
  }
  else {
    kernel_assert(octree.next_scale > octree.scale);

    /* Fetch the common ancestor of the current and the next leaf nodes. */
    for (; octree.scale < octree.next_scale; octree.scale++) {
      const int parent = kernel_data_array(volume_tree_nodes)[octree.node_idx].parent;
      kernel_assert(parent != -1);
      octree.node_idx = parent;
    }

    /* Find the current active leaf node. */
    volume_voxel_get(kg, octree);

    /* Advance to the next segment. */
    octree.t.min = octree.t.max;
    octree.t.max = octree.ray_voxel_intersect(ray->tmax);
  }

  octree.sigma = volume_object_get_extrema<shadow>(
      kg, ray, sd, state, octree, rng_state, path_visibility, path_flag);
  return volume_octree_setup<shadow>(
      kg, ray, sd, state, rng_state, path_visibility, path_flag, octree);
}

/** \} */

/* Volume Shadows
 *
 * These functions are used to attenuate shadow rays to lights. Both absorption
 * and scattering will block light, represented by the extinction coefficient. */

/* Advance until the majorant optical depth is at least one, or we have reached the end of the
 * volume. Because telescoping has to take at least one sample per segment, having a larger
 * segment helps to take less samples. */
ccl_device_inline bool volume_octree_advance_shadow(KernelGlobals kg,
                                                    const ccl_private Ray *ccl_restrict ray,
                                                    ccl_private ShaderData *ccl_restrict sd,
                                                    const IntegratorShadowState state,
                                                    ccl_private RNGState *rng_state,
                                                    const PathRayVisibility path_visibility,
                                                    const uint32_t path_flag,
                                                    ccl_private OctreeTracing &octree)
{
  /* Advance random number offset. */
  rng_state->rng_offset += PRNG_BOUNCE_NUM;

  Extrema<Spectrum> sigma = octree.t.is_empty() ?
                                Extrema<Spectrum>(make_spectrum(FLT_MAX),
                                                  make_spectrum(-FLT_MAX)) :
                                octree.sigma;
  const float tmin = octree.t.min;

  while (octree.t.is_empty() || reduce_max(sigma.range()) * octree.t.length() < 1.0f) {
    if (!volume_octree_advance<true>(
            kg, ray, sd, state, rng_state, path_visibility, path_flag, octree))
    {
      return !octree.t.is_empty();
    }

    octree.sigma = sigma = merge(sigma, octree.sigma);
    octree.t.min = tmin;
  }

  return true;
}

/**
 * Compute transmittance along the ray using
 * "Unbiased and consistent rendering using biased estimators" by Misso et. al,
 * https://cs.dartmouth.edu/~wjarosz/publications/misso22unbiased.html
 *
 * The telescoping sum is
 *         T = T_k + \sum_{j=k}^\infty(T_{j+1} - T_{j})
 * where T_k is a biased estimation of the transmittance T by taking k samples,
 * and (T_{j+1} - T_{j}) is the debiasing term.
 * We decide the order k based on the optical thickness, and randomly pick a debiasing term of
 * order j to evaluate.
 * In the practice we take the powers of 2 to reuse samples for all orders.
 *
 * \param sigma_c: the difference between the density majorant and minorant
 * \param t: the ray segment between which we compute the transmittance
 */
template<const bool shadow, typename IntegratorGenericState>
ccl_device Spectrum volume_transmittance(KernelGlobals kg,
                                         IntegratorGenericState state,
                                         const ccl_private Ray *ray,
                                         ccl_private ShaderData *ccl_restrict sd,
                                         const float sigma_c,
                                         const Interval<float> t,
                                         const ccl_private RNGState *rng_state,
                                         const PathRayVisibility path_visibility,
                                         const uint32_t path_flag)
{
  constexpr float r = 0.65f;
  const float ray_length = t.length();

  /* Expected number of steps with residual ratio tracking. */
  const float expected_steps = sigma_c * ray_length;
  /* Number of samples for the biased estimator. */
  const int k = clamp(int(roundf(expected_steps)), 1, VOLUME_MAX_STEPS);

  /* Sample the evaluation order of the debiasing term.
   * Use per-warp (32-pixel) coherent RNG to eliminate image-wide synchronized telescoping spikes
   * while preserving GPU warp coherence across adjacent pixels. */
  const float rand = path_rng_1D(kg,
                                 rng_state->rng_pixel >> 5,
                                 rng_state->sample,
                                 rng_state->rng_offset + PRNG_VOLUME_EXPANSION_ORDER);
  /* A hard cut-off to prevent taking too many samples on the GPU. With r = 0.65 and
   * cut_off = 4, the probability of exceeding this order is (1 - r)^(cut_off + 1) ≈ 5.3e-3f. */
  constexpr int cut_off = 4;
  float pmf;
  /* Number of independent estimators of T_k. */
  const int N = (sigma_c == 0.0f) ?
                    1 :
                    power_of_2(sample_geometric_distribution(rand, r, pmf, cut_off));

  /* Total number of density evaluations. */
  const int samples = N * k;

  const float shade_offset = path_state_rng_1D(kg, rng_state, PRNG_VOLUME_SHADE_OFFSET);
  const float step_size = ray_length / float(samples);

  if (N == 1) {
    /* Only compute the biased estimator. */
    Spectrum tau_k = zero_spectrum();
    for (int i = 0; i < k; i++) {
      const float shade_t = min(t.max, t.min + (shade_offset + i) * step_size);
      sd->P = ray->P + ray->D * shade_t;
      tau_k += volume_shader_eval_extinction<shadow>(kg, state, sd, path_visibility, path_flag);
    }
    /* OneAPI has some problem with exp(-0 * FLT_MAX). */
    return is_zero(tau_k) ? one_spectrum() : exp(-tau_k * step_size);
  }

  /* Estimations of optical thickness. */
  Spectrum tau_j[2];
  tau_j[0] = zero_spectrum();
  tau_j[1] = zero_spectrum();
  Spectrum tau_j_1 = zero_spectrum();

  Spectrum T_k = zero_spectrum();
  for (int n = 0; n < N; n++) {
    Spectrum tau_k = zero_spectrum();
    for (int i = 0; i < k; i++) {
      const int step = i * N + n;
      const float shade_t = min(t.max, t.min + (shade_offset + step) * step_size);
      sd->P = ray->P + ray->D * shade_t;

      const Spectrum tau = step_size * volume_shader_eval_extinction<shadow>(
                                           kg, state, sd, path_visibility, path_flag);

      tau_k += tau * N;
      tau_j[step % 2] += tau * 2.0f;
      tau_j_1 += tau;
    }
    T_k += exp(-tau_k);
  }

  const Spectrum T_j_1 = exp(-tau_j_1);

  /* Eq (16). This is the secondary estimator which averages a few independent estimations. */
  T_k /= float(N);
  const Spectrum T_j = 0.5f * (exp(-tau_j[0]) + exp(-tau_j[1]));

  /* Eq (14), single-term primary estimator. */
  return T_k + (T_j_1 - T_j) / pmf;
}

/* Compute the volumetric transmittance of the segment [ray->tmin, ray->tmax],
 * used for the shadow ray throughput. */
ccl_device void volume_shadow_null_scattering(KernelGlobals kg,
                                              IntegratorShadowState state,
                                              ccl_private Ray *ccl_restrict ray,
                                              ccl_private ShaderData *ccl_restrict sd,
                                              ccl_private Spectrum *ccl_restrict throughput)
{
  if (volume_is_homogeneous<true>(kg, state)) {
    const Spectrum extinction = volume_shader_eval_extinction<true>(
        kg, state, sd, PATH_RAY_VISIBILITY_SHADOW, PATH_RAY_FLAG_NONE);
    if (!is_zero(extinction)) {
      *throughput *= volume_color_transmittance(extinction, ray->tmax - ray->tmin);
    }
    return;
  }

  /* Load random number state. */
  RNGState rng_state;
  shadow_path_state_rng_load(state, &rng_state);

  /* For stochastic texture sampling. */
  sd->lcg_state = lcg_state_init(
      rng_state.rng_pixel, rng_state.rng_offset, rng_state.sample, 0xd9111870);

  path_state_rng_scramble(&rng_state, 0x8647ace4);

  OctreeTracing octree(ray->tmin);
  const PathRayVisibility path_visibility = PATH_RAY_VISIBILITY_SHADOW;
  const uint32_t path_flag = PATH_RAY_FLAG_NONE;
  if (!volume_octree_setup<true>(
          kg, ray, sd, state, &rng_state, path_visibility, path_flag, octree))
  {
    return;
  }

  /* Compact per-ray shadow flags (1 byte in registers across volume_transmittance):
   * bit 0: control early-out eligible; bit 1: progressive octree; bit 2: chromatic octree. */
  uint8_t shadow_flags = 0u;
  if (octree.no_overlap && octree.root_idx >= 0) {
    const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots,
                                                                  octree.root_idx);
    if (kroot->control_flags & KERNEL_VOLUME_OCTREE_PROGRESSIVE) {
      shadow_flags |= 2u;
    }
    if (kernel_data.integrator.use_spectral_volume_majorants && kroot->spectral_node_offset >= 0) {
      shadow_flags |= 4u;
    }
    if (kernel_data.integrator.use_volume_decomposition_tracking &&
        (kroot->control_flags & KERNEL_VOLUME_CONTROL_VALID))
    {
      const int shader_flag = kernel_data_fetch(shaders, (octree.entry.shader & SHADER_MASK)).flags;
      bool motion = false;
#  ifdef __OBJECT_MOTION__
      motion = (octree.entry.object != OBJECT_NONE) &&
               ((kernel_data_fetch(object_flag, octree.entry.object) & SD_OBJECT_MOTION) != 0);
#  endif
      if (!(shader_flag & SD_HAS_LIGHT_PATH_NODE) && !motion) {
        shadow_flags |= 1u;
      }
    }
  }
  else if (kernel_data.integrator.use_spectral_volume_majorants) {
    shadow_flags |= 4u;
  }

  while (volume_octree_advance_shadow(
      kg, ray, sd, state, &rng_state, path_visibility, path_flag, octree))
  {
    const Spectrum sigma_range = octree.sigma.range();
    const float max_range = reduce_max(sigma_range);
    if ((shadow_flags & 1u) && !is_zero(octree.sigma.min)) {
      /* Conservative per-channel early-out (0.85x safety margin, gated by max(tau_min) > 5.0 to
       * skip exp() on thin cells and prevent false termination on 16-sample non-eroded leaves). */
      const float seg_len = octree.t.length();
      if (reduce_max(octree.sigma.min) * seg_len > 5.88f) {
        const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots,
                                                                      octree.root_idx);
        const Spectrum sigma_min_t =
            (shadow_flags & 4u) ?
                octree.sigma.min :
                (octree.sigma.min * rgb_to_spectrum(make_float3(kroot->control_sigma_t)));
        const Spectrum tau_min = (sigma_min_t * 0.85f) * seg_len;
        if (reduce_max(fabs(*throughput) * exp(-tau_min)) < VOLUME_THROUGHPUT_EPSILON) {
          *throughput = zero_spectrum();
          return;
        }
      }
    }
    const Spectrum active_mask = select(
        fabs(*throughput) > VOLUME_THROUGHPUT_EPSILON, one_spectrum(), zero_spectrum());
    const float sigma_c = (max_range == 0.0f && !(shadow_flags & 2u)) ?
                              0.0f :
                              fmaxf(reduce_max(sigma_range * active_mask), 1.0e-6f);
    *throughput *= volume_transmittance<true>(
        kg, state, ray, sd, sigma_c, octree.t, &rng_state, path_visibility, path_flag);

    if (reduce_max(fabs(*throughput)) < VOLUME_THROUGHPUT_EPSILON) {
      return;
    }
    octree.t.min = octree.t.max;
  }
}

/* Equiangular sampling as in:
 * "Importance Sampling Techniques for Path Tracing in Participating Media" */

/* Below this pdf we ignore samples, as they tend to lead to very long distances.
 * This can cause performance issues with BVH traversal in OptiX, leading it to
 * traverse many nodes. Since these contribute very little to the image, just ignore
 * those samples. */
#  define VOLUME_SAMPLE_PDF_CUTOFF 1e-8f

ccl_device float volume_equiangular_sample(const ccl_private Ray *ccl_restrict ray,
                                           const ccl_private EquiangularCoefficients &coeffs,
                                           const float xi,
                                           ccl_private float *pdf)
{
  const float delta = dot((coeffs.P - ray->P), ray->D);
  const float D = len(coeffs.P - ray->P - ray->D * delta);
  if (UNLIKELY(D == 0.0f)) {
    *pdf = 0.0f;
    return 0.0f;
  }
  const float tmin = coeffs.t_range.min;
  const float tmax = coeffs.t_range.max;

  const float theta_a = atan2f(tmin - delta, D);
  const float theta_b = atan2f(tmax - delta, D);
  const float theta_d = theta_b - theta_a;
  if (UNLIKELY(theta_d < 1e-6f)) {
    /* Use uniform sampling when `theta_d` is too small. */
    *pdf = safe_divide(1.0f, tmax - tmin);
    return mix(tmin, tmax, xi);
  }

  const float t_ = D * tanf((xi * theta_b) + (1 - xi) * theta_a);
  *pdf = D / (theta_d * (D * D + t_ * t_));

  return clamp(delta + t_, tmin, tmax); /* clamp is only for float precision errors */
}

ccl_device float volume_equiangular_pdf(const ccl_private Ray *ccl_restrict ray,
                                        const ccl_private EquiangularCoefficients &coeffs,
                                        const float sample_t)
{
  const float delta = dot((coeffs.P - ray->P), ray->D);
  const float D = len(coeffs.P - ray->P - ray->D * delta);
  if (UNLIKELY(D == 0.0f)) {
    return 0.0f;
  }

  const float tmin = coeffs.t_range.min;
  const float tmax = coeffs.t_range.max;

  const float theta_a = atan2f(tmin - delta, D);
  const float theta_b = atan2f(tmax - delta, D);
  const float theta_d = theta_b - theta_a;
  if (UNLIKELY(theta_d < 1e-6f)) {
    return safe_divide(1.0f, tmax - tmin);
  }

  const float t_ = sample_t - delta;
  const float pdf = D / (theta_d * (D * D + t_ * t_));

  return pdf;
}

/* Compute ray segment directly visible to the sampled light. */
ccl_device_inline bool volume_valid_direct_ray_segment(KernelGlobals kg,
                                                       const float3 ray_P,
                                                       const float3 ray_D,
                                                       ccl_private Interval<float> *t_range,
                                                       const ccl_private LightSample *ls)
{
  if (ls->type == LIGHT_SPOT) {
    const ccl_global KernelLight *klight = &kernel_data_fetch(lights, ls->prim);
    return spot_light_valid_ray_segment(kg, klight, ray_P, ray_D, t_range);
  }
  if (ls->type == LIGHT_AREA) {
    const ccl_global KernelLight *klight = &kernel_data_fetch(lights, ls->prim);
    return area_light_valid_ray_segment(&klight->area, ray_P - klight->co, ray_D, t_range);
  }
  if (ls->type == LIGHT_TRIANGLE) {
    return triangle_light_valid_ray_segment(kg, ray_P - ls->P, ray_D, t_range, ls);
  }

  /* Point light or distant light, the whole range of the ray is visible. */
  kernel_assert(ls->type == LIGHT_POINT || ls->t == FLT_MAX);
  return !t_range->is_empty();
}

/* Emission */

ccl_device Spectrum volume_emission_integrate(ccl_private VolumeShaderCoefficients *coeff,
                                              const int runtime_flag,
                                              const float t)
{
  /* integral E * exp(-sigma_t * t) from 0 to t = E * (1 - exp(-sigma_t * t))/sigma_t
   * this goes to E * t as sigma_t goes to zero. */
  Spectrum emission = coeff->emission;

  if (runtime_flag & SR_EXTINCTION) {
    const Spectrum optical_depth = coeff->sigma_t * t;
    emission *= select(optical_depth > 1e-5f,
                       (1.0f - exp(-optical_depth)) / coeff->sigma_t,
                       /* Second order Taylor expansion to avoid precision issue. */
                       t * (1.0f - 0.5f * optical_depth));
  }
  else {
    emission *= t;
  }

  return emission;
}

/* Volume Integration */

enum VolumeDecompFlag : uint8_t {
  VOLUME_DECOMP_NONE = 0u,
  VOLUME_DECOMP_VALID = (1u << 0),
  VOLUME_DECOMP_GRAY = (1u << 1),
  VOLUME_DECOMP_PROGRESSIVE = (1u << 2),
};

struct VolumeIntegrateState {
  /* Random number. */
  float rscatter;

  /* Method used for sampling direct scatter position. */
  VolumeSampleMethod direct_sample_method;
  /* Probability of sampling the scatter position using null scattering. */
  float distance_pdf;
  /* Probability of sampling the scatter position using equiangular sampling. */
  float equiangular_pdf;
  /* Per-channel majorant at the equiangular scatter position. Used to compute the pdf. */
  PackedSpectrum sigma_max;
  /* Channel selection PDF p_ch used to sample the current spectral free-flight step. */
  PackedSpectrum step_p_ch;
  /* Control / Residual Decomposition Tracking compact per-ray state. */
  uint decomp_lcg;
  /* Accumulated scalar analytic control optical depth along prefix [0, t] for gray-extinction
   * Equiangular+Distance MIS (shared by Distance MIS and Equiangular expf(-direct_control_tau)). */
  float direct_control_tau;
  /* Equiangular prefix residual null-survival product (matches Distance transmittance for MIS). */
  float direct_transmittance;
  /* Control fraction alpha_ctrl at equiangular scatter position (0.0f for standard null). */
  float direct_control_alpha;
  /* VolumeDecompFlag bitmask (valid, gray control, progressive octree). */
  uint8_t decomp_flags;

  /* Ratio tracking estimator of the volume transmittance, with MIS applied. */
  float transmittance;
  /* Current sample position. */
  float t;
  /* Majorant optical depth until now. */
  float optical_depth;
  /* Steps taken while tracking. Should not exceed `VOLUME_MAX_STEPS`. */
  uint16_t step;
  /* Multiple importance sampling. */
  bool use_mis;

  /* Volume scattering probability guiding. */
  bool vspg;
  /* The guided probability that the ray is scattered in the volume. `P_vol` in the paper. */
  float scatter_prob;
  /* Minimal scale of majorant for achieving the desired scatter probability. */
  float majorant_scale;
  /* Scale to apply after direct throughput due to Russian Roulette. */
  float direct_rr_scale;

  /* Extra fields for path guiding and denoising. */
  PackedSpectrum emission;
#  ifdef __DENOISING_FEATURES__
  PackedSpectrum albedo;
#  endif

  /* The distance between the current and the last sample position. */
  float dt;
  /* `dt` at equiangular scatter position. Used to compute the pdf. */
  float sample_dt;
};

/* Accumulate transmittance for equiangular distance sampling without MIS. Using telescoping to
 * reduce noise. */
ccl_device_inline void volume_equiangular_transmittance(
    KernelGlobals kg,
    const IntegratorState state,
    const ccl_private Ray *ccl_restrict ray,
    const ccl_private Extrema<Spectrum> &sigma,
    const ccl_private Interval<float> &interval,
    ccl_private ShaderData *ccl_restrict sd,
    const ccl_private RNGState *rng_state,
    const ccl_private VolumeIntegrateState &ccl_restrict vstate,
    ccl_private VolumeIntegrateResult &ccl_restrict result)
{
  if (vstate.direct_sample_method != VOLUME_SAMPLE_EQUIANGULAR || vstate.use_mis ||
      result.direct_scatter)
  {
    return;
  }

  Interval<float> t;
  if (interval.contains(result.direct_t)) {
    /* Compute transmittance until the direct scatter position. */
    t = {interval.min, result.direct_t};
    result.direct_scatter = true;
  }
  else {
    /* Compute transmittance of the whole segment. */
    t = interval;
  }

  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  result.direct_throughput *= volume_transmittance<false>(
      kg, state, ray, sd, reduce_max(sigma.range()), t, rng_state, path_visibility, path_flag);
}

/* Control / Residual Decomposition Tracking (Kutz et al. 2017) helpers. */

/* Initialize compact per-ray control medium and progressive octree flags once before stepping. */
ccl_device_inline void volume_control_init(KernelGlobals kg,
                                           const ccl_private OctreeTracing &octree,
                                           const uint lcg_seed,
                                           ccl_private VolumeIntegrateState &vstate)
{
  vstate.decomp_flags = VOLUME_DECOMP_NONE;
  vstate.decomp_lcg = lcg_seed ^ 0x9e3779b9u;

  if (!octree.no_overlap || octree.root_idx < 0) {
    return;
  }

  const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots,
                                                                octree.root_idx);
  if (kernel_data.integrator.use_progressive_volume_majorants &&
      (kroot->control_flags & KERNEL_VOLUME_OCTREE_PROGRESSIVE))
  {
    vstate.decomp_flags |= VOLUME_DECOMP_PROGRESSIVE;
  }

  if (!kernel_data.integrator.use_volume_decomposition_tracking ||
      !(kroot->control_flags & KERNEL_VOLUME_CONTROL_VALID))
  {
    return;
  }

  const int shader_flag = kernel_data_fetch(shaders, (octree.entry.shader & SHADER_MASK)).flags;
  if (shader_flag & SD_HAS_LIGHT_PATH_NODE) {
    return;
  }

#  ifdef __OBJECT_MOTION__
  if (octree.entry.object != OBJECT_NONE &&
      (kernel_data_fetch(object_flag, octree.entry.object) & SD_OBJECT_MOTION))
  {
    return;
  }
#  endif

  const float3 ctrl_t = make_float3(kroot->control_sigma_t);
  const bool is_gray = (reduce_min(ctrl_t) >= 1.0f - 1e-6f);
  if (vstate.use_mis && (!is_gray || kroot->spectral_node_offset >= 0)) {
    /* Under Equiangular+Distance MIS on chromatic-extinction or spectral octrees, use exact
     * Miller 2019 spectral null-scattering without Branch A decomposition so spectral
     * collision/exit weights, p_ch, and sigma_mis match pointwise (w_dist + w_equi == 1). */
    return;
  }
  vstate.decomp_flags |= VOLUME_DECOMP_VALID | (is_gray ? VOLUME_DECOMP_GRAY : 0u);
}

/* Return scalar control extinction rate sigma_c for the current leaf segment (scalar majorant
 * fast path: neutral media or spectral majorants disabled). */
ccl_device_inline float volume_control_get_sigma(const ccl_private VolumeIntegrateState &vstate,
                                                 const ccl_private OctreeTracing &octree,
                                                 const float sigma_max)
{
  const float sigma_min = reduce_max(octree.sigma.min);
  if (!(vstate.decomp_flags & VOLUME_DECOMP_VALID) || sigma_min <= 0.02f * sigma_max ||
      sigma_max <= 0.0f)
  {
    return 0.0f;
  }

  /* Conservative 0.95 safety factor keeps residual majorant sigma_r = sigma_max - sigma_c strictly
   * positive so any rare bake overshoot is still sampled and corrected unbiasedly by the residual
   * branch. */
  return fminf(sigma_min * 0.95f, sigma_max * 0.95f);
}

/* Return control fraction alpha_ctrl in [0, 0.95] such that alpha_ctrl * sigma_max <= 0.95 *
 * octree.sigma.min on every active channel. Register-only SIMD (no stack indexing on GPU). */
ccl_device_inline float volume_control_get_alpha(const ccl_private VolumeIntegrateState &vstate,
                                                 const ccl_private OctreeTracing &octree,
                                                 const Spectrum sigma_max)
{
  if (!(vstate.decomp_flags & VOLUME_DECOMP_VALID)) {
    return 0.0f;
  }

  const Spectrum ratios = select(sigma_max > 0.0f,
                                 safe_divide_color(octree.sigma.min, sigma_max, 1.0f),
                                 make_spectrum(2.0f));
  const float min_ratio = reduce_min(ratios);
  if (min_ratio > 1.0f || min_ratio <= 0.02f) {
    return 0.0f;
  }
  return fminf(min_ratio * 0.95f, 0.95f);
}

/* Compute scatter probability for the constant control medium (scale-invariant in sigma_c). */
ccl_device_inline float volume_control_scatter_probability(const Spectrum control_sigma_t,
                                                           const Spectrum control_sigma_s,
                                                           const Spectrum throughput)
{
  if (reduce_add(control_sigma_s) == 0.0f) {
    return 0.0f;
  }
  const Spectrum control_sigma_n = one_spectrum() - control_sigma_t;
  const Spectrum sigma_c_eff = control_sigma_s + control_sigma_n;
  const Spectrum albedo = safe_divide_color(control_sigma_s, control_sigma_t, 1.0f);
  const Spectrum channel_pdf = volume_sample_channel_pdf(albedo, throughput);
  return dot(safe_divide_color(control_sigma_s, sigma_c_eff, 0.0f), channel_pdf);
}

/* Populate phase closures directly from KernelOctreeRoot control data (zero shader evaluation). */
ccl_device_inline void volume_control_setup_phases(const ccl_global KernelOctreeRoot *kroot,
                                                   ccl_private ShaderVolumePhases *ccl_restrict
                                                       phases)
{
  phases->num_closure = 0;

  switch (kroot->control_phase_type) {
    case CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID: {
      ccl_private HenyeyGreensteinVolume *vol = (ccl_private HenyeyGreensteinVolume *)&phases
                                                    ->closure[0];
      vol->weight = one_spectrum();
      vol->sample_weight = 1.0f;
      vol->g = kroot->control_phase_param1;
      volume_henyey_greenstein_setup(vol);
      phases->num_closure = 1;
      break;
    }
    case CLOSURE_VOLUME_FOURNIER_FORAND_ID: {
      ccl_private FournierForandVolume *vol = (ccl_private FournierForandVolume *)&phases
                                                  ->closure[0];
      vol->weight = one_spectrum();
      vol->sample_weight = 1.0f;
      volume_fournier_forand_setup(vol, kroot->control_phase_param_extra, kroot->control_phase_param1);
      phases->num_closure = 1;
      break;
    }
    case CLOSURE_VOLUME_RAYLEIGH_ID: {
      ccl_private RayleighVolume *vol = (ccl_private RayleighVolume *)&phases->closure[0];
      vol->weight = one_spectrum();
      vol->sample_weight = 1.0f;
      volume_rayleigh_setup(vol);
      phases->num_closure = 1;
      break;
    }
    case CLOSURE_VOLUME_DRAINE_ID: {
      ccl_private DraineVolume *vol = (ccl_private DraineVolume *)&phases->closure[0];
      vol->weight = one_spectrum();
      vol->sample_weight = 1.0f;
      vol->g = kroot->control_phase_param1;
      vol->alpha = kroot->control_phase_param_extra;
      volume_draine_setup(vol);
      phases->num_closure = 1;
      break;
    }
    case CLOSURE_VOLUME_MIE_ID: {
      float g_HG, g_D, alpha, mixture;
      phase_mie_fitted_parameters(kroot->control_phase_param1, &g_HG, &g_D, &alpha, &mixture);
      ccl_private HenyeyGreensteinVolume *hg = (ccl_private HenyeyGreensteinVolume *)&phases
                                                   ->closure[0];
      hg->weight = make_spectrum(1.0f - mixture);
      hg->sample_weight = 1.0f - mixture;
      hg->g = g_HG;
      volume_henyey_greenstein_setup(hg);

      ccl_private DraineVolume *draine = (ccl_private DraineVolume *)&phases->closure[1];
      draine->weight = make_spectrum(mixture);
      draine->sample_weight = mixture;
      draine->g = g_D;
      draine->alpha = alpha;
      volume_draine_setup(draine);
      phases->num_closure = 2;
      break;
    }
    default:
      break;
  }
}

/* Sample the next candidate indirect scatter position following exponential distribution (scalar
 * fast path when all channels share one majorant, or Miller 2019 throughput-weighted spectral
 * mixture sampling when RGB majorants differ), and compute the direct throughput for equiangular
 * sampling if using MIS. Returns true if should continue advancing to the next voxel. */
ccl_device_inline bool volume_indirect_scatter_advance(KernelGlobals kg,
                                                       const ccl_private OctreeTracing &octree,
                                                       const bool equiangular,
                                                       ccl_private float &residual_optical_depth,
                                                       ccl_private VolumeIntegrateState &vstate,
                                                       ccl_private VolumeIntegrateResult &result)
{
  const Spectrum sigma_max = octree.sigma.max * vstate.majorant_scale;
  if (is_zero(sigma_max)) {
    residual_optical_depth = 0.0f;
    return true;
  }

  const float t_prev = vstate.t;
  const bool segment_has_equiangular = equiangular && octree.t.contains(result.direct_t);
  const bool is_scalar = volume_majorant_is_scalar(sigma_max);
  const bool decomp_gray = ((vstate.decomp_flags & (VOLUME_DECOMP_VALID | VOLUME_DECOMP_GRAY)) ==
                            (VOLUME_DECOMP_VALID | VOLUME_DECOMP_GRAY));

  if (is_scalar) {
    const float sm = reduce_max(sigma_max);
    residual_optical_depth = (octree.t.max - t_prev) * sm;

    vstate.dt = sample_exponential_distribution(vstate.rscatter, sm);
    vstate.t = t_prev + vstate.dt;

    const float sigma_t_c = (decomp_gray && vstate.use_mis && !result.direct_scatter) ?
                                volume_control_get_sigma(vstate, octree, sm) :
                                0.0f;
    const float alpha_ctrl = (sigma_t_c > 0.0f) ? (sigma_t_c / sm) : 0.0f;

    if (segment_has_equiangular && vstate.t > result.direct_t && !result.direct_scatter) {
      const float delta_t = result.direct_t - t_prev;
      result.direct_scatter = true;
      vstate.sample_dt = delta_t;
      vstate.sigma_max = make_spectrum(sm);
      if (decomp_gray) {
        if (sigma_t_c > 0.0f) {
          vstate.direct_control_tau += sigma_t_c * delta_t;
        }
        result.direct_throughput *= vstate.direct_rr_scale;
        vstate.distance_pdf = vstate.direct_transmittance * expf(-vstate.direct_control_tau) * sm;
        vstate.direct_control_alpha = alpha_ctrl;
      }
      else {
        result.direct_throughput = result.indirect_throughput * vstate.transmittance *
                                   vstate.direct_rr_scale;
        vstate.distance_pdf = vstate.transmittance * sm;
        vstate.direct_control_alpha = 0.0f;
      }
    }

    const bool exited = (vstate.t > octree.t.max);
    if (sigma_t_c > 0.0f && !result.direct_scatter) {
      const float step_dt = exited ? (octree.t.max - t_prev) : vstate.dt;
      vstate.direct_control_tau += sigma_t_c * step_dt;
    }
    return exited;
  }

  /* Throughput-weighted spectral majorant distance sampling (Miller et al. 2019).
   * Note: volume_control_init disables VOLUME_DECOMP_VALID whenever vstate.use_mis is active on
   * chromatic/spectral octrees, so spectral Equiangular+Distance MIS always uses exact Miller
   * 2019 null-scattering without Branch A perturbations. */
  const Spectrum p_ch = volume_spectral_channel_pdf(result.indirect_throughput);
  const float r_ch = lcg_step_float(&vstate.decomp_lcg);
  const float sigma_h = volume_spectral_sample_sigma(sigma_max, p_ch, r_ch);

  if (sigma_h > 0.0f) {
    residual_optical_depth = (octree.t.max - t_prev) * sigma_h;
    vstate.dt = sample_exponential_distribution(vstate.rscatter, sigma_h);
    vstate.t = t_prev + vstate.dt;
  }
  else {
    residual_optical_depth = 0.0f;
    vstate.dt = FLT_MAX;
    vstate.t = FLT_MAX;
  }

  if (segment_has_equiangular && vstate.t > result.direct_t && !result.direct_scatter) {
    const float delta_t = result.direct_t - t_prev;
    float sigma_mis = 0.0f;
    const Spectrum w_direct = volume_spectral_exit_weight(
        sigma_max, p_ch, delta_t, true, sigma_mis);
    result.direct_scatter = true;
    vstate.sample_dt = delta_t;
    vstate.sigma_max = sigma_max;
    result.direct_throughput = result.indirect_throughput * w_direct *
                               (vstate.transmittance * vstate.direct_rr_scale);
    vstate.distance_pdf = vstate.transmittance * sigma_mis;
    vstate.direct_control_alpha = 0.0f;
  }

  const bool exited = (vstate.t > octree.t.max);
  if (exited) {
    const float exit_dt = octree.t.max - t_prev;
    float unused_mis = 0.0f;
    result.indirect_throughput *= volume_spectral_exit_weight(
        sigma_max, p_ch, exit_dt, false, unused_mis);
  }
  else {
    vstate.step_p_ch = p_ch;
  }
  return exited;
}

/** Advance to the next candidate indirect scatter position, and compute the direct throughput. */
ccl_device_inline bool volume_integrate_advance(KernelGlobals kg,
                                                const ccl_private Ray *ccl_restrict ray,
                                                ccl_private ShaderData *ccl_restrict sd,
                                                const IntegratorState state,
                                                ccl_private RNGState *rng_state,
                                                const PathRayVisibility path_visibility,
                                                const uint32_t path_flag,
                                                ccl_private OctreeTracing &octree,
                                                ccl_private VolumeIntegrateState &vstate,
                                                ccl_private VolumeIntegrateResult &result)
{
  if (vstate.step++ > VOLUME_MAX_STEPS) {
    /* Exceeds maximal steps. */
    return false;
  }

  float residual_optical_depth;
  vstate.rscatter = path_state_rng_1D(kg, rng_state, PRNG_VOLUME_SCATTER_DISTANCE);
  const bool equiangular = (vstate.direct_sample_method == VOLUME_SAMPLE_EQUIANGULAR) &&
                           vstate.use_mis;

  while (volume_indirect_scatter_advance(
      kg, octree, equiangular, residual_optical_depth, vstate, result))
  {
    /* Advance to the next voxel if the sampled distance is beyond the current voxel. */
    if (!volume_octree_advance<false>(
            kg, ray, sd, state, rng_state, path_visibility, path_flag, octree))
    {
      return false;
    }

    const Spectrum opt_tp = is_zero(result.indirect_throughput) ? result.direct_throughput :
                                                                  result.indirect_throughput;
    const Spectrum opt_p_ch = volume_spectral_channel_pdf(opt_tp);
    vstate.optical_depth += dot(octree.sigma.max, opt_p_ch) * octree.t.length();
    vstate.t = octree.t.min;
    volume_equiangular_transmittance(
        kg, state, ray, octree.sigma, octree.t, sd, rng_state, vstate, result);

    /* Scale the random number by the residual depth for reusing. */
    vstate.rscatter = saturatef(1.0f - (1.0f - vstate.rscatter) * expf(residual_optical_depth));
  }

  /* Advance random number offset. */
  rng_state->rng_offset += PRNG_BOUNCE_NUM;

  return true;
}

/* -------------------------------------------------------------------- */
/** \name Volume Scattering Probability Guiding
 *
 * Following https://kehanxuuu.github.io/vspg-website/ by Kehan Xu et. al.
 *
 * Instead of stopping at the first real scatter event, we step through the entire ray to gather
 * candidate scatter positions, and guide the probability of scattering inside a volume or
 * transmitting through the volume by the contribution of both types of events.
 *
 * We only guide primary rays, secondary rays could be supported in the OpenPGL in the future.
 * \{ */

/* Candidate scatter position for VSPG. */
struct VolumeSampleCandidate {
  PackedSpectrum emission;
  float t;
  PackedSpectrum throughput;
  float distance_pdf;
#  ifdef __DENOISING_FEATURES__
  PackedSpectrum albedo;
#  endif
  /* Remember the random number so that we sample the sample point for stochastic evaluation. */
  uint lcg_state;
};

/* Sample reservoir for VSPG. */
struct VolumeSampleReservoir {
  float total_weight = 0.0f;
  float rand;
  VolumeSampleCandidate candidate;

  ccl_device_inline_method VolumeSampleReservoir(const float rand_) : rand(rand_) {}

  /* Stream the candidate samples through the reservoir. */
  ccl_device_inline_method void add_sample(const float weight,
                                           const VolumeSampleCandidate new_candidate)
  {
    if (!(weight > 0.0f)) {
      return;
    }

    total_weight += weight;
    const float thresh = weight / total_weight;

    if ((rand <= thresh) || (total_weight == weight)) {
      /* Explicitly select the first candidate in case of numerical issues. */
      candidate = new_candidate;
      rand /= thresh;
    }
    else {
      rand = (rand - thresh) / (1.0f - thresh);
    }

    /* Ensure the `rand` is always within 0..1 range, which could be violated above when
     * `-ffast-math` is used. */
    rand = saturatef(rand);
  }

  ccl_device_inline_method bool is_empty() const
  {
    return total_weight == 0.0f;
  }
};

/* Estimate volume majorant optical depth `\sum\sigma_{max}t` along the ray, by accumulating the
 * result from previous samples in a render buffer. */
ccl_device_inline float volume_majorant_optical_depth(KernelGlobals kg,
                                                      const ccl_global float *buffer)
{
  kernel_assert(kernel_data.film.pass_volume_majorant != PASS_UNUSED);
  kernel_assert(kernel_data.film.pass_volume_majorant_sample_count != PASS_UNUSED);

  const ccl_global float *accumulated_optical_depth = buffer +
                                                      kernel_data.film.pass_volume_majorant;
  const ccl_global float *count = buffer + kernel_data.film.pass_volume_majorant_sample_count;

  /* Assume `FLT_MAX` when we have no information of the optical depth. */
  return (*count == 0.0f) ? FLT_MAX : *accumulated_optical_depth / *count;
}

/* Compute guided volume scatter probability and the majorant scale needed for achieving the
 * scatter probability, for heterogeneous volume. */
ccl_device_inline void volume_scatter_probability_heterogeneous(
    KernelGlobals kg,
    const IntegratorState state,
    ccl_global float *ccl_restrict render_buffer,
    ccl_private VolumeIntegrateState &vstate)
{
  if (!vstate.vspg) {
    return;
  }

  const ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  kernel_assert(kernel_data.film.pass_volume_scatter_denoised != PASS_UNUSED);
  kernel_assert(kernel_data.film.pass_volume_transmit_denoised != PASS_UNUSED);

  /* Contribution based criterion, see Eq. (15). */
  const float L_scattered = reduce_add(
      kernel_read_pass_rgbe(buffer + kernel_data.film.pass_volume_scatter_denoised));
  const float L_transmitted = reduce_add(
      kernel_read_pass_rgbe(buffer + kernel_data.film.pass_volume_transmit_denoised));
  const float L_volume = L_transmitted + L_scattered;

  /* Compute guided scattering probability. */
  if (L_volume == 0.0f) {
    /* Equal probability if no information gathered yet. */
    vstate.scatter_prob = 0.5f;
  }
  else {
    /* Exponential distribution has non-zero probability beyond the boundary, so the scatter
     * probability can never reach 1. Clamp to avoid scaling the majorant to infinity. */
    vstate.scatter_prob = fminf(L_scattered / L_volume, 0.9999f);
  }

  const float optical_depth = volume_majorant_optical_depth(kg, buffer);

  /* There is a non-zero probability of sampling no scatter events in the volume segment. In order
   * to reach the desired scattering probability, we might need to upscale the majorant and/or the
   * guiding scattering probability. See Eq (25,26). */
  vstate.majorant_scale = (optical_depth == 0.0f) ?
                              1.0f :
                              -fast_logf(1.0f - vstate.scatter_prob) / optical_depth;
  if (vstate.majorant_scale < 1.0f) {
    vstate.majorant_scale = 1.0f;
    vstate.scatter_prob = safe_divide(vstate.scatter_prob, 1.0f - fast_expf(-optical_depth));
  }
  else {
    vstate.scatter_prob = 1.0f;
  }
}

/* Final guiding decision on sampling scatter or transmit event. */
ccl_device_inline void volume_distance_sampling_finalize(
    KernelGlobals kg,
    const IntegratorState state,
    const ccl_private Ray *ccl_restrict ray,
    const ccl_private OctreeTracing &octree,
    ccl_private ShaderData *ccl_restrict sd,
    ccl_private VolumeIntegrateState &ccl_restrict vstate,
    ccl_private VolumeIntegrateResult &ccl_restrict result,
    ccl_private VolumeSampleReservoir &reservoir)
{
  if (reservoir.is_empty()) {
    return;
  }

  const bool sample_distance = !(INTEGRATOR_STATE(state, path, flag) & PATH_RAY_TERMINATE) &&
                               (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE);

  if (!vstate.vspg) {
    result.indirect_throughput = reservoir.candidate.throughput;
    vstate.emission = reservoir.candidate.emission;
#  ifdef __DENOISING_FEATURES__
    vstate.albedo = reservoir.candidate.albedo;
#  endif
    result.indirect_t = reservoir.candidate.t;

    if (sample_distance) {
      /* If using distance sampling for direct light, just copy parameters of indirect light
       * since we scatter at the same point. */
      result.direct_scatter = true;
      result.direct_t = result.indirect_t;
      result.direct_throughput = result.indirect_throughput;
      if (vstate.use_mis) {
        vstate.distance_pdf = reservoir.candidate.distance_pdf;
      }
    }
    return;
  }

  const uint lcg_state = reservoir.candidate.lcg_state;

  if (sample_distance) {
    /* Always sample direct scatter, regardless of indirect scatter guiding decision. */
    result.direct_throughput = reservoir.candidate.throughput * reservoir.total_weight;
    vstate.distance_pdf = reservoir.candidate.distance_pdf;
  }

  /* We only guide scatter decisions, no need to apply on emission and albedo. */
  vstate.emission = mix(vstate.emission, reservoir.candidate.emission, reservoir.total_weight);
#  ifdef __DENOISING_FEATURES__
  vstate.albedo = mix(vstate.albedo, reservoir.candidate.albedo, reservoir.total_weight);
#  endif

  const float unguided_scatter_prob = reservoir.total_weight;
  float guided_scatter_prob;
  if (is_zero(result.indirect_throughput)) {
    /* Always sample scatter event if the contribution of transmitted event is zero. */
    guided_scatter_prob = 1.0f;
  }
  else {
    /* Defensive resampling. */
    const float alpha = 0.75f;
    reservoir.total_weight = mix(reservoir.total_weight, vstate.scatter_prob, alpha);
    guided_scatter_prob = reservoir.total_weight;

    /* Add transmitted candidate. */
    reservoir.add_sample(
        1.0f - guided_scatter_prob,
#  ifdef __DENOISING_FEATURES__
        { vstate.emission, reservoir.candidate.t, result.indirect_throughput, 0.0f, vstate.albedo }
#  else
        {vstate.emission, reservoir.candidate.t, result.indirect_throughput, 0.0f}
#  endif
    );
  }

  const bool scatter = (reservoir.candidate.distance_pdf > 0.0f);
  const float scale = scatter ? unguided_scatter_prob / guided_scatter_prob :
                                (1.0f - unguided_scatter_prob) / (1.0f - guided_scatter_prob);
  result.indirect_throughput = reservoir.candidate.throughput * scale;

  if (!scatter && !sample_distance) {
    /* No scatter event sampled. */
    return;
  }

  /* Recover the volume phase functions at the scatter position.
   * For separable constant-control volumes, copy the analytic control phase directly without
   * re-evaluating the volume shader. */
  if (kernel_data.integrator.use_volume_decomposition_tracking && octree.no_overlap &&
      octree.root_idx >= 0)
  {
    const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots,
                                                                  octree.root_idx);
    if ((kroot->control_flags & KERNEL_VOLUME_CONTROL_VALID) &&
        kroot->control_phase_type != CLOSURE_NONE_ID)
    {
      sd->P = ray->P + ray->D * reservoir.candidate.t;
      sd->object = octree.entry.object;
      sd->shader = octree.entry.shader;
      sd->runtime_flag |= (SR_SCATTER | SR_EXTINCTION);

      if (sample_distance) {
        result.direct_scatter = true;
        result.direct_t = reservoir.candidate.t;
        volume_control_setup_phases(kroot, &result.direct_phases);
      }

      if (scatter) {
        result.indirect_scatter = true;
        result.indirect_t = reservoir.candidate.t;
        volume_control_setup_phases(kroot, &result.indirect_phases);
      }
      return;
    }
  }

  /* Recover the volume coefficients at the scatter position. */
  sd->P = ray->P + ray->D * reservoir.candidate.t;
  sd->lcg_state = lcg_state;
  VolumeShaderCoefficients coeff ccl_optional_struct_init;
  if (!volume_shader_sample(kg, state, sd, &coeff)) {
    kernel_assert(false);
    return;
  }

  kernel_assert(sd->runtime_flag & SR_SCATTER);
  if (sample_distance) {
    /* Direct scatter. */
    result.direct_scatter = true;
    result.direct_t = reservoir.candidate.t;
    volume_shader_copy_phases(&result.direct_phases, sd);
  }

  if (scatter) {
    /* Indirect scatter. */
    result.indirect_scatter = true;
    result.indirect_t = reservoir.candidate.t;
    volume_shader_copy_phases(&result.indirect_phases, sd);
  }
}

/** \} */

ccl_device bool volume_integrate_should_stop(const ccl_private VolumeIntegrateResult &result)
{
  if (is_zero(result.indirect_throughput) &&
      (result.direct_scatter || is_zero(result.direct_throughput)))
  {
    /* Stopped during Russian Roulette or Branch A control completion. */
    return true;
  }

  /* If we have scattering data for both direct and indirect, we're done. */
  return (result.direct_scatter && result.indirect_scatter);
}

/* Perform Russian Roulette termination to avoid drawing too many samples for indirect scatter, but
 * only if both direct and indirect scatter positions are available, or if no scattering is needed.
 */
ccl_device_inline bool volume_russian_roulette_termination(
    const IntegratorState state,
    ccl_private VolumeSampleReservoir &reservoir,
    ccl_private VolumeIntegrateResult &ccl_restrict result,
    ccl_private VolumeIntegrateState &ccl_restrict vstate)
{
  if (result.direct_scatter && result.indirect_scatter) {
    return true;
  }

  /* Whether equiangular estimator of the direct throughput is still stepping its prefix. */
  const bool equiangular = (vstate.direct_sample_method == VOLUME_SAMPLE_EQUIANGULAR) &&
                           vstate.use_mis && !result.direct_scatter;
  const bool decoupled_direct = equiangular &&
                                ((vstate.decomp_flags &
                                  (VOLUME_DECOMP_VALID | VOLUME_DECOMP_GRAY)) ==
                                 (VOLUME_DECOMP_VALID | VOLUME_DECOMP_GRAY));

  if (decoupled_direct && is_zero(result.indirect_throughput)) {
    /* Indirect already completed via Branch A; apply RR only to the decoupled direct prefix. */
    const float thresh_dir = reduce_max(fabs(result.direct_throughput)) *
                             expf(-vstate.direct_control_tau) * vstate.direct_rr_scale;
    if (thresh_dir > 0.05f) {
      return false;
    }
    if (!(thresh_dir > 0.0f) || reservoir.rand >= thresh_dir) {
      result.direct_scatter = true;
      result.direct_throughput = zero_spectrum();
      reservoir.rand = (thresh_dir > 0.0f && thresh_dir < 1.0f) ?
                           saturatef((reservoir.rand - thresh_dir) / (1.0f - thresh_dir)) :
                           reservoir.rand;
      return true;
    }
    reservoir.rand = saturatef(reservoir.rand / thresh_dir);
    vstate.direct_rr_scale /= thresh_dir;
    return false;
  }

  const float thresh = reduce_max(fabs(result.indirect_throughput));
  if (thresh > 0.05f) {
    /* Only stop if contribution is low enough. */
    return false;
  }

  /* Whether both indirect and direct scatter are possible. */
  const bool has_scatter_samples = !reservoir.is_empty() && !equiangular;
  /* The path is to be terminated, no scatter position is needed along the ray. */
  const bool absorption_only = INTEGRATOR_STATE(state, path, flag) & PATH_RAY_TERMINATE;

  /* Randomly stop indirect scatter. */
  if (absorption_only || has_scatter_samples) {
    if (!(thresh > 0.0f) || reservoir.rand >= thresh) {
      result.indirect_throughput = zero_spectrum();
      if (decoupled_direct) {
        /* Decoupled direct prefix continues independently via analytic control + residual. */
        reservoir.rand = (thresh > 0.0f) ?
                             saturatef((reservoir.rand - thresh) / (1.0f - thresh)) :
                             reservoir.rand;
        return false;
      }
      if (equiangular || (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE)) {
        /* Direct throughput depends on the indirect throughput, set to 0 for early termination. */
        result.direct_throughput = zero_spectrum();
      }
      return true;
    }

    reservoir.rand = saturatef(reservoir.rand / thresh);
    result.indirect_throughput /= thresh;
  }

  /* Randomly stop direct scatter. */
  if (equiangular) {
    const float thresh_dir = decoupled_direct ?
                                 (reduce_max(fabs(result.direct_throughput)) *
                                  expf(-vstate.direct_control_tau) * vstate.direct_rr_scale) :
                                 thresh;
    if (thresh_dir <= 0.05f) {
      if (!(thresh_dir > 0.0f) || reservoir.rand >= thresh_dir) {
        result.direct_scatter = true;
        result.direct_throughput = zero_spectrum();
        reservoir.rand = (thresh_dir > 0.0f) ?
                             ((reservoir.rand - thresh_dir) / (1.0f - thresh_dir)) :
                             reservoir.rand;
      }
      else {
        reservoir.rand /= thresh_dir;
        vstate.direct_rr_scale /= thresh_dir;
      }
      reservoir.rand = saturatef(reservoir.rand);
    }
  }

  return false;
}

/* -------------------------------------------------------------------- */
/** \name Null Scattering
 * \{ */

/* In a null-scattering framework, we fill the volume with fictitious particles, so that the
 * density is `majorant` everywhere. The null-scattering coefficients `sigma_n` is then defined by
 * the density of such particles. */
ccl_device_inline Spectrum volume_null_event_coefficients(const Spectrum sigma_t,
                                                          const float sigma_max,
                                                          ccl_private float &majorant)
{
  majorant = fmaxf(reduce_max(sigma_t), sigma_max);
  return make_spectrum(majorant) - sigma_t;
}

/* The probability of sampling real scattering event at each candidate point of delta tracking
 * (scalar majorant fast path). */
ccl_device_inline float volume_scatter_probability(
    const ccl_private VolumeShaderCoefficients &coeff,
    const Spectrum sigma_n,
    const Spectrum throughput)
{
  /* We use `sigma_s` instead of `sigma_t` to skip sampling the absorption event, because it
   * always returns zero and has high variance. */
  const Spectrum sigma_c = coeff.sigma_s + sigma_n;

  /* Set `albedo` to 1 for the channel where extinction coefficient `sigma_t` is zero, to make
   * sure that we sample a distance outside the current segment when that channel is picked,
   * meaning light passes through without attenuation. */
  const Spectrum albedo = safe_divide_color(coeff.sigma_s, coeff.sigma_t, 1.0f);

  /* Assign weights per channel to pick scattering event based on throughput and single
   * scattering albedo. */
  const Spectrum channel_pdf = volume_sample_channel_pdf(albedo, throughput);

  return dot(safe_divide_color(coeff.sigma_s, sigma_c, 0.0f), channel_pdf);
}

/* Optimal throughput-weighted scatter probability P_s = W_s / (W_s + W_n) for spectral
 * null-scattering (Miller et al. 2019). Strictly positive whenever any active channel can scatter,
 * strictly < 1 whenever any active channel has non-zero null weight, and scale-invariant in
 * `throughput` for exact Equiangular MIS unity. */
ccl_device_inline float volume_scatter_probability_spectral(const Spectrum sigma_s,
                                                            const Spectrum sigma_n,
                                                            const Spectrum throughput)
{
  const float w_s = reduce_add(fabs(throughput * sigma_s));
  const float w_n = reduce_add(fabs(throughput * sigma_n));
  const float w_tot = w_s + w_n;
  return (w_tot > 0.0f) ? (w_s / w_tot) : 0.0f;
}

/* Decide between real and null scatter events at the current position. */
ccl_device_inline void volume_sample_indirect_scatter(
    const float sigma_max,
    const float prob_s,
    const Spectrum sigma_s,
    ccl_private ShaderData *ccl_restrict sd,
    ccl_private VolumeIntegrateState &ccl_restrict vstate,
    ccl_private VolumeIntegrateResult &ccl_restrict result,
    const uint lcg_state,
    ccl_private VolumeSampleReservoir &reservoir)
{
  const float weight = vstate.transmittance * prob_s;
  const float mis_ctrl_trans = (vstate.direct_control_tau > 0.0f) ?
                                   expf(-vstate.direct_control_tau) :
                                   1.0f;
  const float distance_pdf = weight * mis_ctrl_trans * sigma_max;
  const Spectrum throughput = result.indirect_throughput * sigma_s / prob_s;

  if (vstate.vspg) {
    /* If we guide the scatter probability, simply put the candidate in the reservoir. */
    reservoir.add_sample(
#  ifdef __DENOISING_FEATURES__
        weight,
        {vstate.emission, vstate.t, throughput, distance_pdf, vstate.albedo, lcg_state}
#  else
        weight, {vstate.emission, vstate.t, throughput, distance_pdf, lcg_state}
#  endif
    );
  }
  else if (!result.indirect_scatter) {
    /* If no guiding and indirect scatter position has not been found, decide between real and null
     * scatter events. */
    if (reservoir.rand <= prob_s) {
      /* Rescale random number for reusing. */
      reservoir.rand /= prob_s;

      /* Sampled scatter event. */
      result.indirect_scatter = true;
      volume_shader_copy_phases(&result.indirect_phases, sd);
      reservoir.add_sample(
#  ifdef __DENOISING_FEATURES__
          weight,
          {vstate.emission, vstate.t, throughput, distance_pdf, vstate.albedo, lcg_state}
#  else
          weight, {vstate.emission, vstate.t, throughput, distance_pdf, lcg_state}
#  endif
      );

      if (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE) {
        result.direct_scatter = true;
        volume_shader_copy_phases(&result.direct_phases, sd);
      }
    }
    else {
      /* Rescale random number for reusing. */
      reservoir.rand = (reservoir.rand - prob_s) / (1.0f - prob_s);
    }
    reservoir.rand = saturatef(reservoir.rand);
  }
}

/* Decide between real and null scatter events for decomposition tracking, copying constant control
 * phase closures directly from KernelOctreeRoot without shader evaluation. */
ccl_device_inline void volume_sample_indirect_scatter_control(
    const ccl_global KernelOctreeRoot *kroot,
    const float distance_pdf,
    const float prob_s,
    const Spectrum sigma_s,
    ccl_private VolumeIntegrateState &ccl_restrict vstate,
    ccl_private VolumeIntegrateResult &ccl_restrict result,
    const uint lcg_state,
    ccl_private VolumeSampleReservoir &reservoir)
{
  const float weight = vstate.transmittance * prob_s;
  const Spectrum throughput = result.indirect_throughput * sigma_s / prob_s;

  if (vstate.vspg) {
    reservoir.add_sample(
#  ifdef __DENOISING_FEATURES__
        weight,
        {vstate.emission, vstate.t, throughput, distance_pdf, vstate.albedo, lcg_state}
#  else
        weight, {vstate.emission, vstate.t, throughput, distance_pdf, lcg_state}
#  endif
    );
  }
  else if (!result.indirect_scatter) {
    if (reservoir.rand <= prob_s) {
      reservoir.rand /= prob_s;

      result.indirect_scatter = true;
      volume_control_setup_phases(kroot, &result.indirect_phases);
      reservoir.add_sample(
#  ifdef __DENOISING_FEATURES__
          weight,
          {vstate.emission, vstate.t, throughput, distance_pdf, vstate.albedo, lcg_state}
#  else
          weight, {vstate.emission, vstate.t, throughput, distance_pdf, lcg_state}
#  endif
      );

      if (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE) {
        result.direct_scatter = true;
        volume_control_setup_phases(kroot, &result.direct_phases);
      }
    }
    else {
      reservoir.rand = (reservoir.rand - prob_s) / (1.0f - prob_s);
    }
    reservoir.rand = saturatef(reservoir.rand);
  }
}

/* Compute residual Branch B scatter probability p_s^(B) identically across Branch A (when
 * Distance+MIS needs exact marginal prob_s_mis), Branch B, and volume_equiangular_direct_scatter
 * so Veach MIS weights satisfy w_dist + w_equi == 1 pointwise with zero bias. */
ccl_device_noinline float volume_control_residual_prob_s(
    const bool is_scalar,
    const Spectrum sigma_max,
    const Spectrum actual_majorant,
    const float alpha_ctrl,
    const Spectrum control_sigma_t,
    const Spectrum control_sigma_s,
    const ccl_private VolumeShaderCoefficients *coeff,
    const Spectrum throughput)
{
  const float sigma_max_s = reduce_max(sigma_max);
  const Spectrum sigma_s_c = is_scalar ?
                                 ((alpha_ctrl * sigma_max_s) * control_sigma_s) :
                                 ((alpha_ctrl * sigma_max) *
                                  safe_divide_color(control_sigma_s, control_sigma_t, 0.0f));
  const Spectrum sigma_n_c = is_scalar ?
                                 ((alpha_ctrl * sigma_max_s) *
                                  (one_spectrum() - control_sigma_t)) :
                                 zero_spectrum();
  const Spectrum sigma_n_r = (actual_majorant - coeff->sigma_t) - sigma_n_c;
  const Spectrum sigma_s_r = coeff->sigma_s - sigma_s_c;

  if (reduce_add(fabs(sigma_s_r)) == 0.0f) {
    return 0.0f;
  }

  const Spectrum sigma_n_r_ratio = safe_divide_color(sigma_n_r, actual_majorant, 0.0f);
  const Spectrum sigma_s_r_ratio = safe_divide_color(sigma_s_r, actual_majorant, 0.0f);

  if (is_scalar) {
    const Spectrum abs_s = fabs(sigma_s_r_ratio);
    const Spectrum abs_n = fabs(sigma_n_r_ratio);
    const Spectrum albedo = safe_divide_color(control_sigma_s, control_sigma_t, 1.0f);
    const Spectrum channel_pdf = volume_sample_channel_pdf(albedo, throughput);
    return dot(safe_divide_color(abs_s, abs_s + abs_n, 0.0f), channel_pdf);
  }
  return volume_scatter_probability_spectral(sigma_s_r_ratio, sigma_n_r_ratio, throughput);
}

/* Effective collision majorant shared across distance/control-residual/equiangular paths.
 * On progressive octrees, keep the sampling rate sigma_max on every sampled channel so
 * null-scattering weights remain unbiased; only unsampled zero channels fall back to sigma_t. */
ccl_device_forceinline Spectrum volume_actual_majorant(const bool is_progressive,
                                                       const bool is_scalar,
                                                       const Spectrum sigma_max,
                                                       const float sigma_max_s,
                                                       const Spectrum sigma_t)
{
  if (is_progressive) {
    return is_scalar ? make_spectrum(sigma_max_s) :
                       select(sigma_max > 0.0f, sigma_max, max(sigma_t, sigma_max));
  }
  return is_scalar ? make_spectrum(fmaxf(reduce_max(sigma_t), sigma_max_s)) :
                     max(sigma_t, sigma_max);
}

/**
 * Integrate volume based on weighted delta tracking and Control / Residual Decomposition Tracking,
 * from [Spectral and Decomposition Tracking for Rendering Heterogeneous Volumes]
 * (https://disneyanimation.com/publications/spectral-and-decomposition-tracking-for-rendering-heterogeneous-volumes)
 * by Peter Kutz et. al.
 *
 * The recursive Monte Carlo estimation of the Radiative Transfer Equation is
 * <L> = T(x -> y) / p(x -> y) * (L_e + sigma_s * L_s + sigma_n * L),
 * where T(x -> y) = exp(-sigma_max * dt) is the majorant transmittance between points x and y,
 * and p(x -> y) = sigma_max * exp(-sigma_max * dt) is the probability of sampling point y from
 * point x following exponential distribution.
 *
 * When a leaf has a positive homogeneous control lower bound sigma_c <= sigma_min <= sigma_max
 * on a separable constant-albedo/phase non-emissive medium, we split the collision event into:
 * - Control collision (probability sigma_c / sigma_max): resolved analytically in registers with
 *   ZERO volume shader evaluations or VDB lookups (and Rao-Blackwellized via analytic
 *   exp(-sigma_t_c * dt) on equiangular prefixes so Branch A never terminates direct_throughput).
 * - Residual collision (probability (sigma_max - sigma_c) / sigma_max): evaluates the shader and
 *   applies unbiased signed residual weighted delta tracking on (sigma_s - sigma_s_c, sigma_n_r).
 */
ccl_device void volume_integrate_step_scattering(
    KernelGlobals kg,
    const IntegratorState state,
    const ccl_private Ray *ccl_restrict ray,
    ccl_private OctreeTracing &octree,
    const ccl_private RNGState *rng_state,
    const Spectrum sigma_max,
    ccl_private ShaderData *ccl_restrict sd,
    ccl_private VolumeIntegrateState &ccl_restrict vstate,
    ccl_private VolumeIntegrateResult &ccl_restrict result,
    ccl_private VolumeSampleReservoir &reservoir)
{
  if (volume_russian_roulette_termination(state, reservoir, result, vstate)) {
    return;
  }

  kernel_assert(!is_zero(sigma_max));

  const bool is_scalar = volume_majorant_is_scalar(sigma_max);
  const float sigma_max_s = reduce_max(sigma_max);
  const float alpha_ctrl = is_scalar ?
                               (volume_control_get_sigma(vstate, octree, sigma_max_s) /
                                sigma_max_s) :
                               volume_control_get_alpha(vstate, octree, sigma_max);
  const bool track_direct = (vstate.direct_sample_method == VOLUME_SAMPLE_EQUIANGULAR) &&
                            vstate.use_mis &&
                            ((vstate.decomp_flags & (VOLUME_DECOMP_VALID | VOLUME_DECOMP_GRAY)) ==
                             (VOLUME_DECOMP_VALID | VOLUME_DECOMP_GRAY)) &&
                            !result.direct_scatter;
  const bool indirect_alive = !is_zero(result.indirect_throughput);
  if (!indirect_alive && !track_direct) {
    return;
  }
  const bool is_progressive = (vstate.decomp_flags & VOLUME_DECOMP_PROGRESSIVE) != 0u;
  const bool is_branch_a = (alpha_ctrl > 0.0f) &&
                           (lcg_step_float(&vstate.decomp_lcg) < alpha_ctrl);
  const bool branch_a_eval_mis = is_branch_a && indirect_alive && vstate.use_mis &&
                                 (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE);

  /* Unified single volume_shader_sample() call site for ALL non-control collisions (and Branch A
   * Distance+MIS marginal prob_s_mis evaluation). Keeping a single call site avoids GPU warp
   * serialization and prevents Metal AGX CFG/register explosion. */
  VolumeShaderCoefficients coeff ccl_optional_struct_init;
  const uint lcg_state = sd->lcg_state;
  bool has_shader = false;
  if (!is_branch_a || branch_a_eval_mis) {
    sd->P = ray->P + ray->D * vstate.t;
    has_shader = volume_shader_sample(kg, state, sd, &coeff);
    if (sd->runtime_flag & SR_CACHE_MISS) {
      return;
    }
    if (!has_shader) {
      if (alpha_ctrl == 0.0f && is_scalar) {
        return;
      }
      coeff.sigma_t = zero_spectrum();
      coeff.sigma_s = zero_spectrum();
      coeff.emission = zero_spectrum();
    }
  }

  if (is_branch_a) {
    /* Branch A: Control collision — zero shader evaluation on all non-MIS / Equiangular paths.
     * On Equiangular prefixes (track_direct), analytic control transmittance exp(-sigma_t_c * dt)
     * is accumulated in direct_control_tau so Branch A multiplies direct_throughput by 1 (after
     * spectral w_coll) and never terminates direct_throughput or direct_transmittance. */
    const bool terminate = (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_TERMINATE) != 0;
    const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots,
                                                                  octree.root_idx);
    const Spectrum control_sigma_t = rgb_to_spectrum(make_float3(kroot->control_sigma_t));
    const Spectrum control_sigma_s = terminate ?
                                         zero_spectrum() :
                                         rgb_to_spectrum(make_float3(kroot->control_sigma_s));
    const bool zero_null_ctrl = (!is_scalar) || ((vstate.decomp_flags & VOLUME_DECOMP_GRAY) != 0u);

    float sigma_mis = is_scalar ? sigma_max_s : 1.0f;
    if (!is_scalar) {
      const Spectrum w_coll = volume_spectral_collision_weight(
          sigma_max, sigma_max, vstate.step_p_ch, vstate.dt, vstate.use_mis, sigma_mis);
      result.indirect_throughput *= w_coll;
      if (track_direct) {
        result.direct_throughput *= w_coll;
      }
    }

    const float mis_ctrl_trans = (vstate.use_mis && vstate.direct_control_tau > 0.0f) ?
                                     expf(-vstate.direct_control_tau) :
                                     1.0f;

    float prob_s_b = 0.0f;
    if (branch_a_eval_mis && reduce_add(control_sigma_s) > 0.0f) {
      const Spectrum actual_majorant_a = volume_actual_majorant(
          is_progressive, is_scalar, sigma_max, sigma_max_s, coeff.sigma_t);
      prob_s_b = volume_control_residual_prob_s(is_scalar,
                                                sigma_max,
                                                actual_majorant_a,
                                                alpha_ctrl,
                                                control_sigma_t,
                                                control_sigma_s,
                                                &coeff,
                                                result.indirect_throughput);
    }

    if (zero_null_ctrl) {
      if (!indirect_alive) {
        return;
      }
      const Spectrum scatter_ratio = is_scalar ?
                                         control_sigma_s :
                                         safe_divide_color(
                                             control_sigma_s, control_sigma_t, 0.0f);
      if (reduce_add(scatter_ratio) == 0.0f) {
        result.indirect_throughput = zero_spectrum();
        if (!track_direct && vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE) {
          result.direct_throughput = zero_spectrum();
        }
        vstate.transmittance = 0.0f;
        return;
      }

#  ifdef __DENOISING_FEATURES__
      if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_DENOISING_FEATURES) {
        vstate.albedo += result.indirect_throughput * scatter_ratio;
      }
#  endif

      sd->object = octree.entry.object;
      sd->shader = octree.entry.shader;
      sd->runtime_flag |= (SR_SCATTER | SR_EXTINCTION);

      const float prob_s_mis = branch_a_eval_mis ? (alpha_ctrl + (1.0f - alpha_ctrl) * prob_s_b) :
                                                   1.0f;
      const float distance_pdf = vstate.transmittance * mis_ctrl_trans * sigma_mis * prob_s_mis;
      if (!vstate.vspg && !result.indirect_scatter &&
          vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE)
      {
        result.indirect_scatter = true;
        result.indirect_t = vstate.t;
        result.indirect_throughput *= scatter_ratio;
        volume_control_setup_phases(kroot, &result.indirect_phases);

        result.direct_scatter = true;
        result.direct_t = vstate.t;
        result.direct_throughput = result.indirect_throughput;
        result.direct_phases = result.indirect_phases;
        if (vstate.use_mis) {
          vstate.distance_pdf = distance_pdf;
        }
        return;
      }

      volume_sample_indirect_scatter_control(kroot,
                                             distance_pdf,
                                             1.0f,
                                             scatter_ratio,
                                             vstate,
                                             result,
                                             lcg_state,
                                             reservoir);
      result.indirect_throughput = zero_spectrum();
      if (!track_direct && vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE) {
        result.direct_throughput = zero_spectrum();
      }
      vstate.transmittance = 0.0f;
      return;
    }

    /* Scalar-majorant chromatic control medium (only when spectral majorants are disabled). */
    const Spectrum sigma_n_ratio = one_spectrum() - control_sigma_t;
    if (reduce_add(control_sigma_s) == 0.0f) {
      result.indirect_throughput *= sigma_n_ratio;
      if (track_direct) {
        result.direct_throughput *= sigma_n_ratio;
      }
      return;
    }

    const Spectrum tp_prob = indirect_alive ? result.indirect_throughput :
                                              result.direct_throughput;
    const float prob_s = volume_control_scatter_probability(
        control_sigma_t, control_sigma_s, tp_prob);
    const float prob_n = 1.0f - prob_s;

    if (indirect_alive) {
#  ifdef __DENOISING_FEATURES__
      if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_DENOISING_FEATURES) {
        vstate.albedo += result.indirect_throughput * control_sigma_s;
      }
#  endif
      const float prob_s_mis = branch_a_eval_mis ?
                                   (alpha_ctrl * prob_s + (1.0f - alpha_ctrl) * prob_s_b) :
                                   prob_s;
      const float distance_pdf = vstate.transmittance * mis_ctrl_trans * sigma_mis * prob_s_mis;

      sd->object = octree.entry.object;
      sd->shader = octree.entry.shader;
      sd->runtime_flag |= (SR_SCATTER | SR_EXTINCTION);

      if (prob_s > 0.0f) {
        volume_sample_indirect_scatter_control(kroot,
                                               distance_pdf,
                                               prob_s,
                                               control_sigma_s,
                                               vstate,
                                               result,
                                               lcg_state,
                                               reservoir);
      }

      result.indirect_throughput *= safe_divide(sigma_n_ratio, prob_n);
      vstate.transmittance *= prob_n;
    }
    if (track_direct) {
      result.direct_throughput *= sigma_n_ratio;
      vstate.direct_transmittance *= prob_n;
    }
    return;
  }

  /* Progressive monotonic majorant/minorant refinement (Misso et al. 2023):
   * Enabled on all heterogeneous octrees (procedural and OpenVDB) when progressive majorants are
   * active, guaranteeing unbiased signed null-scattering and lock-free atomic leaf refinement
   * whenever finite Sobol probes or cubic filter overshoot underestimate sigma_t. */
  if (is_progressive && has_shader) {
    const Spectrum obs = max(coeff.sigma_t, coeff.emission);
    const bool max_overshoot = reduce_min(octree.sigma.max - obs) < 0.0f;
    const bool min_undershoot = (alpha_ctrl > 0.0f) &&
                                (reduce_min(coeff.sigma_t - octree.sigma.min) < 0.0f);
    if (max_overshoot || min_undershoot) {
      const int shader_flag = kernel_data_fetch(shaders, (octree.entry.shader & SHADER_MASK)).flags;
      const bool can_refine_node = octree.no_overlap && (octree.node_idx >= 0) &&
                                   !(shader_flag & SD_HAS_LIGHT_PATH_NODE);
      const float density_scale = can_refine_node ?
                                      object_volume_density(kg, octree.entry.object) :
                                      1.0f;
      if (max_overshoot) {
        const Spectrum target = max(octree.sigma.max, obs * 1.05f);
        if (can_refine_node) {
          volume_node_refine_max(kg,
                                 octree.node_idx,
                                 octree.root_idx,
                                 spectrum_to_rgb(target) / fmaxf(density_scale, 1e-8f));
        }
        octree.sigma.max = kernel_data.integrator.use_spectral_volume_majorants ?
                               target :
                               make_spectrum(reduce_max(target));
      }
      if (min_undershoot) {
        const Spectrum new_min = min(octree.sigma.min, max(coeff.sigma_t, zero_spectrum()));
        if (can_refine_node) {
          volume_node_refine_min(kg,
                                 octree.node_idx,
                                 octree.root_idx,
                                 spectrum_to_rgb(new_min) / fmaxf(density_scale, 1e-8f));
        }
        octree.sigma.min = kernel_data.integrator.use_spectral_volume_majorants ?
                               new_min :
                               make_spectrum(reduce_max(new_min));
      }
    }
  }

  /* Single shared free-flight weight computation for empty-point null, Branch B, and Standard.
   * On progressive octrees (VOLUME_DECOMP_PROGRESSIVE), the candidate step dt and segment exit
   * were sampled at rate sigma_max, so keeping actual_majorant == sigma_max (yielding signed
   * null ratio (sigma_max - sigma_t) / sigma_max when sigma_t > sigma_max) is the unique
   * unbiased null-scattering estimator. Only channels with sigma_max == 0 (never sampled) fall
   * back to coeff.sigma_t. Subsequent steps immediately see the refined octree.sigma.max. */
  const Spectrum actual_majorant = volume_actual_majorant(
      is_progressive, is_scalar, sigma_max, sigma_max_s, coeff.sigma_t);
  float sigma_mis = is_scalar ? sigma_max_s : 1.0f;
  if (is_scalar) {
    const float am = reduce_max(actual_majorant);
    if (am != sigma_max_s) {
      /* Standard null scattering uses the majorant as the rate parameter for distance sampling,
       * thus the MC estimator is
       *   <L> = T(t) / p(t) * (L_e + sigma_s * L_s + sigma_n * L)
       *       = 1 / majorant * (L_e + sigma_s * L_s + sigma_n * L).
       * If we use another rate parameter sigma for distance sampling, there is a scaling of
       * majorant / sigma * exp(-(majorant - sigma) * t).
       * NOTE: this is not really unbiased, because the scaling is only applied when we sample an
       * event inside the segment, but in practice, if the majorant is reasonable (bounding
       * non-progressive octrees), this doesn't happen too often and shouldn't affect the result
       * much. */
      const float am_w = am * expf((sigma_max_s - am) * vstate.dt) / sigma_max_s;
      result.indirect_throughput *= am_w;
      if (track_direct) {
        result.direct_throughput *= am_w;
      }
    }
  }
  else {
    const Spectrum w_coll = volume_spectral_collision_weight(
        sigma_max,
        actual_majorant,
        vstate.step_p_ch,
        vstate.dt,
        has_shader && vstate.use_mis,
        sigma_mis);
    result.indirect_throughput *= w_coll;
    if (track_direct) {
      result.direct_throughput *= w_coll;
    }
  }

  if (alpha_ctrl == 0.0f && !has_shader) {
    return;
  }

  const Spectrum tp_for_prob = indirect_alive ? result.indirect_throughput :
                                                result.direct_throughput;

  if (alpha_ctrl > 0.0f) {
    /* Branch B: Residual collision (unified scalar + spectral). */
    const bool terminate = (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_TERMINATE) != 0;
    const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots,
                                                                  octree.root_idx);
    const Spectrum control_sigma_t = rgb_to_spectrum(make_float3(kroot->control_sigma_t));
    const Spectrum control_sigma_s = terminate ?
                                         zero_spectrum() :
                                         rgb_to_spectrum(make_float3(kroot->control_sigma_s));
    const bool zero_null_ctrl = (!is_scalar) || ((vstate.decomp_flags & VOLUME_DECOMP_GRAY) != 0u);
    const float inv_one_minus_alpha = 1.0f / (1.0f - alpha_ctrl);

    const Spectrum sigma_s_c = is_scalar ?
                                   ((alpha_ctrl * sigma_max_s) * control_sigma_s) :
                                   ((alpha_ctrl * sigma_max) *
                                    safe_divide_color(control_sigma_s, control_sigma_t, 0.0f));
    const Spectrum sigma_n_c = is_scalar ?
                                   ((alpha_ctrl * sigma_max_s) *
                                    (one_spectrum() - control_sigma_t)) :
                                   zero_spectrum();
    const Spectrum sigma_n_r = (actual_majorant - coeff.sigma_t) - sigma_n_c;
    const Spectrum sigma_s_r = coeff.sigma_s - sigma_s_c;

    const Spectrum sigma_n_r_ratio = safe_divide_color(sigma_n_r, actual_majorant, 0.0f);
    if (reduce_add(fabs(sigma_s_r)) == 0.0f) {
      if (indirect_alive) {
        result.indirect_throughput *= sigma_n_r_ratio * inv_one_minus_alpha;
      }
      if (track_direct) {
        result.direct_throughput *= sigma_n_r_ratio * inv_one_minus_alpha;
      }
      return;
    }

    const Spectrum sigma_s_r_ratio = safe_divide_color(sigma_s_r, actual_majorant, 0.0f);

    const float prob_s = volume_control_residual_prob_s(is_scalar,
                                                        sigma_max,
                                                        actual_majorant,
                                                        alpha_ctrl,
                                                        control_sigma_t,
                                                        control_sigma_s,
                                                        &coeff,
                                                        tp_for_prob);
    const float p_s_a = zero_null_ctrl ? (is_zero(control_sigma_s) ? 0.0f : 1.0f) :
                                         volume_control_scatter_probability(
                                             control_sigma_t, control_sigma_s, tp_for_prob);
    const float prob_s_mis = vstate.use_mis ? (alpha_ctrl * p_s_a + (1.0f - alpha_ctrl) * prob_s) :
                                              prob_s;
    const float prob_n = 1.0f - prob_s;

    if (indirect_alive) {
      result.indirect_throughput *= inv_one_minus_alpha;

#  ifdef __DENOISING_FEATURES__
      if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_DENOISING_FEATURES) {
        vstate.albedo += result.indirect_throughput * sigma_s_r_ratio;
      }
#  endif

      const float mis_ctrl_trans = (vstate.use_mis && vstate.direct_control_tau > 0.0f) ?
                                       expf(-vstate.direct_control_tau) :
                                       1.0f;
      const float distance_pdf = vstate.transmittance * mis_ctrl_trans * sigma_mis * prob_s_mis;

      if (prob_s > 0.0f) {
        sd->object = octree.entry.object;
        sd->shader = octree.entry.shader;
        sd->runtime_flag |= (SR_SCATTER | SR_EXTINCTION);
        volume_sample_indirect_scatter_control(kroot,
                                               distance_pdf,
                                               prob_s,
                                               sigma_s_r_ratio,
                                               vstate,
                                               result,
                                               lcg_state,
                                               reservoir);
      }

      result.indirect_throughput *= safe_divide(sigma_n_r_ratio, prob_n);
      vstate.transmittance *= prob_n;
    }
    if (track_direct) {
      result.direct_throughput *= sigma_n_r_ratio * inv_one_minus_alpha;
      vstate.direct_transmittance *= prob_n;
    }
    return;
  }

  /* Standard null-scattering step (scalar fast path + Miller 2019 spectral path). */
  const Spectrum sigma_n = actual_majorant - coeff.sigma_t;

  /* Emission. */
  if (indirect_alive && (sd->runtime_flag & SR_EMISSION)) {
    const Spectrum emission_ratio = safe_divide_color(coeff.emission, actual_majorant, 0.0f);
    vstate.emission += result.indirect_throughput * emission_ratio;
  }

  const Spectrum sigma_n_ratio = safe_divide_color(sigma_n, actual_majorant, 0.0f);
  if (reduce_add(coeff.sigma_s) == 0.0f) {
    /* Absorption only. Deterministically choose null scattering. */
    result.indirect_throughput *= sigma_n_ratio;
    if (track_direct) {
      result.direct_throughput *= sigma_n_ratio;
    }
    return;
  }

  const Spectrum sigma_s_ratio = safe_divide_color(coeff.sigma_s, actual_majorant, 0.0f);

  /* Indirect scatter. Use signed-safe throughput-weighted probability whenever spectral majorants
   * are active or any channel has a negative non-bounding null coefficient (Misso 2023). */
  const bool has_negative_null = (reduce_min(sigma_n) < 0.0f);
  const float prob_s = (is_scalar && !has_negative_null) ?
                           volume_scatter_probability(coeff, sigma_n, tp_for_prob) :
                           volume_scatter_probability_spectral(
                               sigma_s_ratio, sigma_n_ratio, tp_for_prob);
  const float prob_n = 1.0f - prob_s;

  if (indirect_alive) {
#  ifdef __DENOISING_FEATURES__
    if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_DENOISING_FEATURES) {
      vstate.albedo += result.indirect_throughput * sigma_s_ratio;
    }
#  endif
    if (prob_s > 0.0f) {
      volume_sample_indirect_scatter(
          sigma_mis, prob_s, sigma_s_ratio, sd, vstate, result, lcg_state, reservoir);
    }

    /* Null scattering. Accumulate weight and continue. */
    result.indirect_throughput *= safe_divide(sigma_n_ratio, prob_n);
    vstate.transmittance *= prob_n;
  }
  if (track_direct) {
    result.direct_throughput *= sigma_n_ratio;
    vstate.direct_transmittance *= prob_n;
  }
}

/* Evaluate coefficients at the equiangular scatter position, and update the direct throughput. */
ccl_device_inline void volume_equiangular_direct_scatter(
    KernelGlobals kg,
    const IntegratorState state,
    const ccl_private Ray *ccl_restrict ray,
    const int octree_root_idx,
    ccl_private ShaderData *ccl_restrict sd,
    ccl_private VolumeIntegrateState &vstate,
    ccl_private VolumeIntegrateResult &ccl_restrict result)
{
  if (vstate.direct_sample_method != VOLUME_SAMPLE_EQUIANGULAR || !result.direct_scatter) {
    return;
  }

  sd->P = ray->P + ray->D * result.direct_t;
  VolumeShaderCoefficients coeff ccl_optional_struct_init;
  if (volume_shader_sample(kg, state, sd, &coeff) && (sd->runtime_flag & SR_SCATTER)) {
    volume_shader_copy_phases(&result.direct_phases, sd);

    if (vstate.direct_control_tau > 0.0f) {
      result.direct_throughput *= expf(-vstate.direct_control_tau);
    }

    if (vstate.use_mis) {
      /* Compute distance pdf for multiple importance sampling. */
      const Spectrum v_sigma_max = vstate.sigma_max;
      const bool is_scalar = volume_majorant_is_scalar(v_sigma_max);
      const bool is_progressive = (vstate.decomp_flags & VOLUME_DECOMP_PROGRESSIVE) != 0u;
      const Spectrum actual_majorant = volume_actual_majorant(
          is_progressive, is_scalar, v_sigma_max, reduce_max(v_sigma_max), coeff.sigma_t);
      const Spectrum sigma_n = actual_majorant - coeff.sigma_t;
      if ((vstate.sample_dt != FLT_MAX) && !is_zero(actual_majorant - v_sigma_max)) {
        result.direct_throughput *= exp((v_sigma_max - actual_majorant) * vstate.sample_dt);
      }
      if (vstate.direct_control_alpha > 0.0f && octree_root_idx >= 0) {
        const ccl_global KernelOctreeRoot *kroot = &kernel_data_fetch(volume_tree_roots,
                                                                      octree_root_idx);
        const Spectrum control_sigma_t = rgb_to_spectrum(make_float3(kroot->control_sigma_t));
        const Spectrum control_sigma_s = rgb_to_spectrum(make_float3(kroot->control_sigma_s));
        const bool zero_null_ctrl = (!is_scalar) ||
                                    ((vstate.decomp_flags & VOLUME_DECOMP_GRAY) != 0u);
        const float p_s_a = zero_null_ctrl ?
                                (is_zero(control_sigma_s) ? 0.0f : 1.0f) :
                                volume_control_scatter_probability(
                                    control_sigma_t, control_sigma_s, result.direct_throughput);
        const float p_s_b = volume_control_residual_prob_s(is_scalar,
                                                           v_sigma_max,
                                                           actual_majorant,
                                                           vstate.direct_control_alpha,
                                                           control_sigma_t,
                                                           control_sigma_s,
                                                           &coeff,
                                                           result.direct_throughput);
        vstate.distance_pdf *= vstate.direct_control_alpha * p_s_a +
                               (1.0f - vstate.direct_control_alpha) * p_s_b;
      }
      else if (is_scalar && reduce_min(sigma_n) >= 0.0f) {
        vstate.distance_pdf *= volume_scatter_probability(
            coeff, sigma_n, result.direct_throughput);
      }
      else {
        vstate.distance_pdf *= volume_scatter_probability_spectral(
            coeff.sigma_s, sigma_n, result.direct_throughput);
      }
    }

    result.direct_throughput *= safe_divide(coeff.sigma_s, vstate.equiangular_pdf);
  }
  else {
    /* Scattering coefficient is zero at the sampled position. */
    result.direct_scatter = false;
  }
}

/* Multiple Importance Sampling between equiangular sampling and distance sampling.
 *
 * According to [A null-scattering path integral formulation of light transport]
 * (https://cs.dartmouth.edu/~wjarosz/publications/miller19null.html), the pdf of sampling a
 * scattering event at point P using distance sampling is the probability of sampling a series of
 * null events, and then a scatter event at P, i.e.
 *
 *                distance_pdf = (∏p_dist * p_null) * p_dist * p_scatter,
 *
 * where `p_dist = sigma_max * exp(-sigma_max * dt)` is the probability of sampling an incremental
 * distance `dt` following exponential distribution, and `p_null = sigma_n / sigma_c` is the
 * probability of sampling a null event at a certain point, `p_scatter = sigma_s / sigma_c` the
 * probability of sampling a scatter event.
 *
 * The pdf of sampling a scattering event at point P using equiangular sampling is the probability
 * of sampling a series of null events deterministically, and then a scatter event at the point of
 * equiangular sampling, i.e.
 *
 *                     equiangular_pdf = (∏p_dist * 1) * T * p_equi,
 *
 * where `T = exp(-sigma_max * dt)` is the probability of sampling a distance beyond `dt` following
 * exponential distribution, `p_equi` is the equiangular pdf. Since the null events are sampled
 * deterministically, the pdf is 1 instead of `p_null`.
 *
 * When performing MIS between distance and equiangular sampling, since we use single-channel
 * majorant, `p_dist` is shared in both pdfs, therefore we can write
 *
 *       distance_pdf / equiangular_pdf = (∏p_null) * sigma_max * p_scatter / p_equi.
 *
 * If we want to use multi-channel majorants in the future, the components do not cancel, but we
 * can divide by the `p_dist` of the hero channel to alleviate numerical issues.
 */
ccl_device_inline void volume_direct_scatter_mis(
    const ccl_private Ray *ccl_restrict ray,
    const ccl_private VolumeIntegrateState &ccl_restrict vstate,
    const ccl_private EquiangularCoefficients &equiangular_coeffs,
    ccl_private VolumeIntegrateResult &ccl_restrict result)
{
  if (!vstate.use_mis || !result.direct_scatter) {
    return;
  }

  float mis_weight;
  if (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE) {
    const float equiangular_pdf = volume_equiangular_pdf(ray, equiangular_coeffs, result.direct_t);
    mis_weight = power_heuristic(vstate.distance_pdf, equiangular_pdf);
  }
  else {
    kernel_assert(vstate.direct_sample_method == VOLUME_SAMPLE_EQUIANGULAR);
    mis_weight = power_heuristic(vstate.equiangular_pdf, vstate.distance_pdf);
  }

  result.direct_throughput *= 2.0f * mis_weight;
}

/** \} */

ccl_device_inline void volume_integrate_state_init(KernelGlobals kg,
                                                   const IntegratorState state,
                                                   const VolumeSampleMethod direct_sample_method,
                                                   const ccl_private RNGState *rng_state,
                                                   const float tmin,
                                                   ccl_private VolumeIntegrateState &vstate)
{
  vstate.rscatter = path_state_rng_1D(kg, rng_state, PRNG_VOLUME_SCATTER_DISTANCE);

  /* Multiple importance sampling: pick between equiangular and distance sampling strategy. */
  vstate.direct_sample_method = direct_sample_method;
  vstate.use_mis = (direct_sample_method == VOLUME_SAMPLE_MIS);
  if (vstate.use_mis) {
    if (vstate.rscatter < 0.5f) {
      vstate.direct_sample_method = VOLUME_SAMPLE_DISTANCE;
      vstate.rscatter *= 2.0f;
    }
    else {
      /* Rescale for equiangular distance sampling. */
      vstate.rscatter = (vstate.rscatter - 0.5f) * 2.0f;
      vstate.direct_sample_method = VOLUME_SAMPLE_EQUIANGULAR;
    }
  }

  vstate.distance_pdf = 0.0f;
  vstate.equiangular_pdf = 0.0f;
  vstate.sigma_max = zero_spectrum();
  vstate.step_p_ch = make_spectrum(1.0f / SPECTRUM_CHANNELS);
  vstate.direct_control_tau = 0.0f;
  vstate.direct_transmittance = 1.0f;
  vstate.direct_control_alpha = 0.0f;
  vstate.transmittance = 1.0f;
  vstate.t = tmin;
  vstate.optical_depth = 0.0f;
  vstate.step = 0;
  /* Only guide primary rays. */
  vstate.vspg = (INTEGRATOR_STATE(state, path, bounce) == 0);
  vstate.scatter_prob = 1.0f;
  vstate.majorant_scale = 1.0f;
  vstate.direct_rr_scale = 1.0f;
  vstate.emission = zero_spectrum();
#  ifdef __DENOISING_FEATURES__
  vstate.albedo = zero_spectrum();
#  endif
}

ccl_device_inline void volume_integrate_result_init(
    ConstIntegratorState state,
    const ccl_private Ray *ccl_restrict ray,
    ccl_private VolumeIntegrateState &vstate,
    const ccl_private EquiangularCoefficients &equiangular_coeffs,
    ccl_private VolumeIntegrateResult &result)
{
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
  result.direct_throughput = (vstate.direct_sample_method == VOLUME_SAMPLE_NONE) ?
                                 zero_spectrum() :
                                 throughput;
  result.indirect_throughput = throughput;

  /* Equiangular sampling: compute distance and PDF in advance. */
  if (vstate.direct_sample_method == VOLUME_SAMPLE_EQUIANGULAR) {
    result.direct_t = volume_equiangular_sample(
        ray, equiangular_coeffs, vstate.rscatter, &vstate.equiangular_pdf);
  }

#  if defined(__PATH_GUIDING__)
  result.direct_sample_method = vstate.direct_sample_method;
#  endif
}

/* Compute guided volume scatter probability and the majorant scale needed for achieving the
 * scatter probability, for homogeneous volume. */
ccl_device_inline Spectrum
volume_scatter_probability_homogeneous(KernelGlobals kg,
                                       const IntegratorState state,
                                       ccl_global float *ccl_restrict render_buffer,
                                       const float ray_length,
                                       const ccl_private VolumeShaderCoefficients &coeff,
                                       ccl_private VolumeIntegrateState &vstate)
{
  const bool attenuation_only = (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_TERMINATE) ||
                                is_zero(coeff.sigma_s);
  if (attenuation_only) {
    return zero_spectrum();
  }

  const Spectrum attenuation = 1.0f - volume_color_transmittance(coeff.sigma_t, ray_length);
  if (!vstate.vspg) {
    return attenuation;
  }

  const ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  kernel_assert(kernel_data.film.pass_volume_scatter_denoised != PASS_UNUSED);
  kernel_assert(kernel_data.film.pass_volume_transmit_denoised != PASS_UNUSED);

  /* Contribution based criterion, see Eq. (15). */
  const Spectrum L_scattered = kernel_read_pass_rgbe(
      buffer + kernel_data.film.pass_volume_scatter_denoised);
  const Spectrum L_transmitted = kernel_read_pass_rgbe(
      buffer + kernel_data.film.pass_volume_transmit_denoised);
  const Spectrum L_volume = L_transmitted + L_scattered;

  Spectrum guided_scatter_prob;
  if (is_zero(L_volume)) {
    /* Equal probability if no information gathered yet. */
    guided_scatter_prob = select(coeff.sigma_t > 0.0f, make_spectrum(0.5f), zero_spectrum());
  }
  else {
    /* VSPG guide the scattering probability along the primary ray, but not necessarily in the
     * current segment. Scale the probability based on the relative majorant transmittance. */
    /* TODO(weizhen): spectrum optical depth. */
    const float optical_depth = volume_majorant_optical_depth(kg, buffer);
    const float scale = reduce_max(attenuation) / (1.0f - expf(-optical_depth));

    guided_scatter_prob = clamp(
        safe_divide(L_scattered, L_volume) * scale, zero_spectrum(), one_spectrum());
  }

  /* Defensive sampling. */
  return mix(attenuation, guided_scatter_prob, 0.75f);
}

/* Homogeneous volume distance sampling, using analytic solution to avoid drawing multiple samples
 * with the reservoir.
 * Decide the indirect scatter probability, and sample an indirect scatter position inside the
 * volume or transmit through the volume.
 * Direct scatter is always sampled, if possible. */
ccl_device_forceinline void volume_integrate_homogeneous(KernelGlobals kg,
                                                         const IntegratorState state,
                                                         const ccl_private Ray *ccl_restrict ray,
                                                         ccl_private ShaderData *ccl_restrict sd,
                                                         const ccl_private RNGState *rng_state,
                                                         ccl_global float *ccl_restrict
                                                             render_buffer,
                                                         ccl_private VolumeIntegrateState &vstate,
                                                         const Interval<float> interval,
                                                         ccl_private VolumeIntegrateResult &result)
{
  sd->P = ray->P + ray->D * ray->tmin;
  VolumeShaderCoefficients coeff ccl_optional_struct_init;
  if (!volume_shader_sample(kg, state, sd, &coeff)) {
    return;
  }

  const float ray_length = ray->tmax - ray->tmin;
  vstate.optical_depth = reduce_max(coeff.sigma_t) * ray_length;

  /* Emission. */
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
  if (sd->runtime_flag & SR_EMISSION) {
    const Spectrum emission = volume_emission_integrate(&coeff, sd->runtime_flag, ray_length);
    vstate.emission = throughput * emission;
  }

  /* Transmittance of the complete ray segment. */
  const Spectrum transmittance = volume_color_transmittance(coeff.sigma_t, ray_length);
  if ((INTEGRATOR_STATE(state, path, flag) & PATH_RAY_TERMINATE) || is_zero(coeff.sigma_s)) {
    /* Attenuation only. */
    result.indirect_throughput *= transmittance;
    return;
  }

  float rchannel = path_state_rng_1D(kg, rng_state, PRNG_VOLUME_RESERVOIR);
  /* Single scattering albedo. */
  const Spectrum albedo = safe_divide_color(coeff.sigma_s, coeff.sigma_t);
  /* Multiple scattering albedo. */
  vstate.albedo = albedo * (1.0f - transmittance) * throughput;

  /* Indirect scatter. */
  {
    /* Consider the contribution of both scattering and transmission when sampling indirect
     * scatter. */
    Spectrum channel_pdf;
    const int channel = volume_sample_channel(
        vstate.albedo + transmittance, throughput, &rchannel, &channel_pdf);

    const Spectrum scatter_prob = volume_scatter_probability_homogeneous(
        kg, state, render_buffer, ray_length, coeff, vstate);
    const float scatter_pdf_channel = volume_channel_get(scatter_prob, channel);

    if (vstate.rscatter < scatter_pdf_channel) {
      /* Sampled scatter event. */
      vstate.rscatter /= scatter_pdf_channel;
      const Interval<float> t_range = {0.0f, ray_length};
      result.indirect_scatter = !t_range.is_empty();
      const float sigma = volume_channel_get(coeff.sigma_t, channel);
      const float dt = sample_exponential_distribution(vstate.rscatter, sigma, t_range);
      result.indirect_t = ray->tmin + dt;
      const Spectrum distance_pdf = pdf_exponential_distribution(dt, coeff.sigma_t, t_range);
      const float indirect_distance_pdf = dot(distance_pdf * scatter_prob, channel_pdf);
      const Spectrum transmittance = volume_color_transmittance(coeff.sigma_t, dt);
      result.indirect_throughput *= safe_divide(coeff.sigma_s * transmittance,
                                                indirect_distance_pdf);
      volume_shader_copy_phases(&result.indirect_phases, sd);
    }
    else {
      /* Sampled transmit event. */
      const float indirect_distance_pdf = dot((1.0f - scatter_prob), channel_pdf);
      result.indirect_throughput *= safe_divide(transmittance, indirect_distance_pdf);
      vstate.rscatter = (vstate.rscatter - scatter_pdf_channel) / (1.0f - scatter_pdf_channel);
    }
  }

  /* Direct scatter. */
  if (vstate.direct_sample_method == VOLUME_SAMPLE_NONE) {
    return;
  }

  /* Sample inside the valid ray segment. */
  const Interval<float> t_range = {interval.min - ray->tmin, interval.max - ray->tmin};
  result.direct_scatter = !t_range.is_empty();
  volume_shader_copy_phases(&result.direct_phases, sd);

  Spectrum channel_pdf;
  const int channel = volume_sample_channel(vstate.albedo, throughput, &rchannel, &channel_pdf);

  if (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE) {
    const float sigma = volume_channel_get(coeff.sigma_t, channel);
    const float dt = sample_exponential_distribution(vstate.rscatter, sigma, t_range);
    result.direct_t = ray->tmin + dt;
    const Spectrum distance_pdf = pdf_exponential_distribution(dt, coeff.sigma_t, t_range);
    vstate.distance_pdf = dot(distance_pdf, channel_pdf);
    const Spectrum transmittance = volume_color_transmittance(coeff.sigma_t, dt);
    result.direct_throughput *= safe_divide(coeff.sigma_s * transmittance, vstate.distance_pdf);
  }
  else {
    kernel_assert(vstate.direct_sample_method == VOLUME_SAMPLE_EQUIANGULAR);
    const float dt = result.direct_t - ray->tmin;
    const Spectrum transmittance = volume_color_transmittance(coeff.sigma_t, dt);
    result.direct_throughput *= safe_divide(coeff.sigma_s * transmittance, vstate.equiangular_pdf);
    if (vstate.use_mis) {
      vstate.distance_pdf = dot(pdf_exponential_distribution(dt, coeff.sigma_t, t_range),
                                channel_pdf);
    }
  }
}

/* heterogeneous volume distance sampling: integrate stepping through the
 * volume until we reach the end, get absorbed entirely, or run out of
 * iterations. this does probabilistically scatter or get transmitted through
 * for path tracing where we don't want to branch. */
ccl_device_forceinline void volume_integrate_heterogeneous(
    KernelGlobals kg,
    const IntegratorState state,
    const ccl_private Ray *ccl_restrict ray,
    ccl_private ShaderData *ccl_restrict sd,
    RNGState rng_state,
    ccl_global float *ccl_restrict render_buffer,
    ccl_private VolumeIntegrateState &vstate,
    ccl_private VolumeIntegrateResult &result)
{
  OctreeTracing octree(ray->tmin);
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  if (!volume_octree_setup<false>(
          kg, ray, sd, state, &rng_state, path_visibility, path_flag, octree))
  {
    return;
  }

  /* Prepare struct for guiding. */
  const Spectrum opt_p_ch = volume_spectral_channel_pdf(result.indirect_throughput);
  vstate.optical_depth = dot(octree.sigma.max, opt_p_ch) * octree.t.length();
  volume_scatter_probability_heterogeneous(kg, state, render_buffer, vstate);

  /* Hoist control medium flags once per ray segment. */
  volume_control_init(kg, octree, sd->lcg_state, vstate);

  /* Initialize reservoir for sampling scatter position. */
  VolumeSampleReservoir reservoir = path_state_rng_1D(kg, &rng_state, PRNG_VOLUME_RESERVOIR);

  /* Scramble for stepping through volume. */
  path_state_rng_scramble(&rng_state, 0xe35fad82);

  volume_equiangular_transmittance(
      kg, state, ray, octree.sigma, octree.t, sd, &rng_state, vstate, result);

  while (volume_integrate_advance(
      kg, ray, sd, state, &rng_state, path_visibility, path_flag, octree, vstate, result))
  {
    const Spectrum sigma_max = octree.sigma.max * vstate.majorant_scale;
    volume_integrate_step_scattering(
        kg, state, ray, octree, &rng_state, sigma_max, sd, vstate, result, reservoir);

    if (volume_integrate_should_stop(result)) {
      break;
    }
  }

  volume_distance_sampling_finalize(kg, state, ray, octree, sd, vstate, result, reservoir);
  volume_equiangular_direct_scatter(kg, state, ray, octree.root_idx, sd, vstate, result);
}

/* Path tracing: sample point on light using equiangular sampling. */
ccl_device_forceinline bool integrate_volume_sample_direct_light(
    KernelGlobals kg,
    const IntegratorState state,
    const ccl_private Ray *ccl_restrict ray,
    const ccl_private ShaderData *ccl_restrict sd,
    const ccl_private RNGState *ccl_restrict rng_state,
    ccl_private EquiangularCoefficients *ccl_restrict equiangular_coeffs,
    ccl_private LightSample *ccl_restrict ls)
{
  /* Test if there is a light or BSDF that needs direct light. */
  if (!kernel_data.integrator.use_direct_light) {
    return false;
  }

  /* Sample position on a light. */
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  const uint bounce = INTEGRATOR_STATE(state, path, bounce);
  const float3 rand_light = path_state_rng_3D(kg, rng_state, PRNG_LIGHT);

  if (!light_sample_from_volume_segment(kg,
                                        rand_light,
                                        sd->time,
                                        sd->P,
                                        ray->D,
                                        ray->tmax - ray->tmin,
                                        light_link_receiver_nee(kg, sd),
                                        bounce,
                                        path_flag,
                                        ls))
  {
    ls->emitter_id = EMITTER_NONE;
    return false;
  }

  if (ls->shader & SHADER_EXCLUDE_SCATTER) {
    ls->emitter_id = EMITTER_NONE;
    return false;
  }

  equiangular_coeffs->P = ls->P;

  return volume_valid_direct_ray_segment(kg, ray->P, ray->D, &equiangular_coeffs->t_range, ls);
}

/* Determine the method to sample direct light, based on the volume property and settings. */
ccl_device_forceinline VolumeSampleMethod
volume_direct_sample_method(KernelGlobals kg,
                            const IntegratorState state,
                            const ccl_private Ray *ccl_restrict ray,
                            const ccl_private ShaderData *ccl_restrict sd,
                            const ccl_private RNGState *ccl_restrict rng_state,
                            ccl_private EquiangularCoefficients *coeffs,
                            ccl_private LightSample *ccl_restrict ls)
{
  if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_TERMINATE) {
    return VOLUME_SAMPLE_NONE;
  }

  if (!integrate_volume_sample_direct_light(kg, state, ray, sd, rng_state, coeffs, ls)) {
    return VOLUME_SAMPLE_NONE;
  }

  /* Sample the scatter position with distance sampling for distant light. */
  const bool has_equiangular_sample = (ls->t != FLT_MAX);
  return has_equiangular_sample ? volume_stack_sample_method(kg, state) : VOLUME_SAMPLE_DISTANCE;
}

/* Shared function of integrating homogeneous and heterogeneous volume. */
ccl_device void volume_integrate_null_scattering(KernelGlobals kg,
                                                 const IntegratorState state,
                                                 const ccl_private Ray *ccl_restrict ray,
                                                 ccl_private ShaderData *ccl_restrict sd,
                                                 const ccl_private RNGState *rng_state,
                                                 ccl_global float *ccl_restrict render_buffer,
                                                 ccl_private LightSample *ls,
                                                 ccl_private VolumeIntegrateResult &result)
{
  PROFILING_INIT(kg, PROFILING_SHADE_VOLUME_INTEGRATE);

  EquiangularCoefficients equiangular_coeffs = {zero_float3(), {ray->tmin, ray->tmax}};
  const VolumeSampleMethod direct_sample_method = volume_direct_sample_method(
      kg, state, ray, sd, rng_state, &equiangular_coeffs, ls);

  /* Initialize volume integration state. */
  VolumeIntegrateState vstate ccl_optional_struct_init;
  volume_integrate_state_init(kg, state, direct_sample_method, rng_state, ray->tmin, vstate);

  /* Initialize volume integration result. */
  volume_integrate_result_init(state, ray, vstate, equiangular_coeffs, result);

  if (volume_is_homogeneous<false>(kg, state)) {
    volume_integrate_homogeneous(
        kg, state, ray, sd, rng_state, render_buffer, vstate, equiangular_coeffs.t_range, result);
  }
  else {
    volume_integrate_heterogeneous(kg, state, ray, sd, *rng_state, render_buffer, vstate, result);
  }

  volume_direct_scatter_mis(ray, vstate, equiangular_coeffs, result);

  if (sd->runtime_flag & SR_CACHE_MISS) {
    return;
  }

  /* Write accumulated emission. */
  if (!is_zero(vstate.emission)) {
    if (light_link_object_match(kg, light_link_receiver_forward(kg, state), sd->object)) {
      film_write_volume_emission(
          kg, state, vstate.emission, render_buffer, object_lightgroup(kg, sd->object));
    }
    const Spectrum init_tp = INTEGRATOR_STATE(state, path, throughput);
    const float emit_t = result.indirect_scatter ?
                             (0.5f * (ray->tmin + result.indirect_t)) :
                             (0.5f * (ray->tmin + fminf(ray->tmax, 100.0f)));
    guiding_record_volume_emission(
        kg, state, safe_divide_color(vstate.emission, init_tp, 0.0f), emit_t);
  }

#  ifdef __DENOISING_FEATURES__
  /* Write denoising features. */
  if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_DENOISING_FEATURES) {
    film_write_denoising_features_volume(
        kg, state, vstate.albedo, result.indirect_scatter, render_buffer);
  }
#  endif /* __DENOISING_FEATURES__ */

  if (INTEGRATOR_STATE(state, path, bounce) == 0) {
    INTEGRATOR_STATE_WRITE(state, path, optical_depth) += vstate.optical_depth;
  }
}

/* -------------------------------------------------------------------- */
/** \name Ray Marching
 * \{ */

/* Determines the next shading position. */
struct VolumeStep {
  /* Shift starting point of all segments by a random amount to avoid banding artifacts due to
   * biased ray marching with insufficient step size. */
  float offset;

  /* Step size taken at each marching step. */
  float size;

  /* Perform shading at this offset within a step, to integrate over the entire step segment. */
  float shade_offset;

  /* Maximal steps allowed between `ray->tmin` and `ray->tmax`. */
  int max_steps;

  /* Current active segment. */
  Interval<float> t;
};

template<const bool shadow>
ccl_device_forceinline void volume_step_init(KernelGlobals kg,
                                             const ccl_private RNGState *rng_state,
                                             const float object_step_size,
                                             const float tmin,
                                             const float tmax,
                                             ccl_private VolumeStep *vstep)
{
  vstep->t.min = vstep->t.max = tmin;

  if (object_step_size == FLT_MAX) {
    /* Homogeneous volume. */
    vstep->size = tmax - tmin;
    vstep->shade_offset = 0.0f;
    vstep->offset = 1.0f;
    vstep->max_steps = 1;
  }
  else {
    /* Heterogeneous volume. */
    vstep->max_steps = kernel_data.integrator.volume_max_steps;
    const float t = tmax - tmin;
    float step_size = min(object_step_size, t);

    if (t > vstep->max_steps * step_size) {
      /* Increase step size to cover the whole ray segment. */
      step_size = t / (float)vstep->max_steps;
    }

    vstep->size = step_size;
    vstep->shade_offset = path_state_rng_1D(kg, rng_state, PRNG_VOLUME_SHADE_OFFSET);

    if (shadow) {
      /* For shadows we do not offset all segments, since the starting point is already a random
       * distance inside the volume. It also appears to create banding artifacts for unknown
       * reasons. */
      vstep->offset = 1.0f;
    }
    else {
      vstep->offset = path_state_rng_1D(kg, rng_state, PRNG_VOLUME_OFFSET);
    }
  }
}

ccl_device_inline bool volume_ray_marching_advance(const int step,
                                                   const ccl_private Ray *ccl_restrict ray,
                                                   ccl_private float3 *shade_P,
                                                   ccl_private VolumeStep &vstep)
{
  if (vstep.t.max == ray->tmax) {
    /* Reached the last segment. */
    return false;
  }

  /* Advance to new position. */
  vstep.t.min = vstep.t.max;
  vstep.t.max = min(ray->tmax, ray->tmin + (step + vstep.offset) * vstep.size);
  const float shade_t = mix(vstep.t.min, vstep.t.max, vstep.shade_offset);
  *shade_P = ray->P + ray->D * shade_t;

  return step < vstep.max_steps;
}

ccl_device void volume_shadow_ray_marching(KernelGlobals kg,
                                           IntegratorShadowState state,
                                           ccl_private Ray *ccl_restrict ray,
                                           ccl_private ShaderData *ccl_restrict sd,
                                           ccl_private Spectrum *ccl_restrict throughput,
                                           const float object_step_size)
{
  /* Load random number state. */
  RNGState rng_state;
  shadow_path_state_rng_load(state, &rng_state);

  /* For stochastic texture sampling. */
  sd->lcg_state = lcg_state_init(
      rng_state.rng_pixel, rng_state.rng_offset, rng_state.sample, 0xd9111870);

  Spectrum tp = *throughput;

  /* Prepare for stepping. */
  VolumeStep vstep;
  volume_step_init<true>(kg, &rng_state, object_step_size, ray->tmin, ray->tmax, &vstep);

  /* compute extinction at the start */
  Spectrum sum = zero_spectrum();
  for (int step = 0; volume_ray_marching_advance(step, ray, &sd->P, vstep); step++) {
    /* compute attenuation over segment */
    const Spectrum sigma_t = volume_shader_eval_extinction<true>(
        kg, state, sd, PATH_RAY_VISIBILITY_SHADOW, PATH_RAY_FLAG_NONE);
    /* Compute `expf()` only for every Nth step, to save some calculations
     * because `exp(a)*exp(b) = exp(a+b)`, also do a quick #VOLUME_THROUGHPUT_EPSILON
     * check then. */
    sum += (-sigma_t * vstep.t.length());
    if ((step & 0x07) == 0) { /* TODO: Other interval? */
      tp = *throughput * exp(sum);

      /* stop if nearly all light is blocked */
      if (reduce_max(tp) < VOLUME_THROUGHPUT_EPSILON) {
        break;
      }
    }
  }

  if (vstep.t.max == ray->tmax) {
    /* Update throughput in case we haven't done it above. */
    tp = *throughput * exp(sum);
  }

  *throughput = tp;
}

struct VolumeRayMarchingState {
  /* Random numbers for scattering. */
  float rscatter;
  float rchannel;

  /* Multiple importance sampling. */
  VolumeSampleMethod direct_sample_method;
  bool use_mis;
  float distance_pdf;
  float equiangular_pdf;
};

ccl_device_inline void volume_ray_marching_state_init(
    KernelGlobals kg,
    const ccl_private RNGState *rng_state,
    const VolumeSampleMethod direct_sample_method,
    ccl_private VolumeRayMarchingState &vstate)
{
  vstate.rscatter = path_state_rng_1D(kg, rng_state, PRNG_VOLUME_SCATTER_DISTANCE);
  vstate.rchannel = path_state_rng_1D(kg, rng_state, PRNG_VOLUME_COLOR_CHANNEL);

  /* Multiple importance sampling: pick between equiangular and distance sampling strategy. */
  vstate.direct_sample_method = direct_sample_method;
  vstate.use_mis = (direct_sample_method == VOLUME_SAMPLE_MIS);
  if (vstate.use_mis) {
    if (vstate.rscatter < 0.5f) {
      vstate.rscatter *= 2.0f;
      vstate.direct_sample_method = VOLUME_SAMPLE_DISTANCE;
    }
    else {
      vstate.rscatter = (vstate.rscatter - 0.5f) * 2.0f;
      vstate.direct_sample_method = VOLUME_SAMPLE_EQUIANGULAR;
    }
  }
  vstate.equiangular_pdf = 0.0f;
  vstate.distance_pdf = 1.0f;
}

/* Returns true if we found the indirect scatter position within the current active ray segment. */
ccl_device bool volume_sample_indirect_scatter_ray_marching(
    const Spectrum transmittance,
    const Spectrum channel_pdf,
    const int channel,
    const ccl_private ShaderData *ccl_restrict sd,
    const ccl_private VolumeShaderCoefficients &ccl_restrict coeff,
    const ccl_private Interval<float> &t,
    ccl_private VolumeRayMarchingState &ccl_restrict vstate,
    ccl_private VolumeIntegrateResult &ccl_restrict result)
{
  if (result.indirect_scatter) {
    /* Already sampled indirect scatter position. */
    return false;
  }

  /* If sampled distance does not go beyond the current segment, we have found the scatter
   * position. Otherwise continue searching and accumulate the transmittance along the ray. */
  const float sample_transmittance = volume_channel_get(transmittance, channel);
  if (1.0f - vstate.rscatter >= sample_transmittance) {
    /* Pick `sigma_t` from a random channel. */
    const float sample_sigma_t = volume_channel_get(coeff.sigma_t, channel);

    /* Generate the next distance using random walk, following exponential distribution
     * p(dt) = sigma_t * exp(-sigma_t * dt). */
    const float new_dt = -logf(1.0f - vstate.rscatter) / sample_sigma_t;
    const float new_t = t.min + new_dt;

    const Spectrum new_transmittance = volume_color_transmittance(coeff.sigma_t, new_dt);
    /* PDF for density-based distance sampling is handled implicitly via
     * transmittance / pdf = exp(-sigma_t * dt) / (sigma_t * exp(-sigma_t * dt)) = 1 / sigma_t. */
    const float distance_pdf = dot(channel_pdf, coeff.sigma_t * new_transmittance);

    if (vstate.distance_pdf * distance_pdf > VOLUME_SAMPLE_PDF_CUTOFF) {
      /* Update throughput. */
      result.indirect_scatter = true;
      result.indirect_t = new_t;
      result.indirect_throughput *= coeff.sigma_s * new_transmittance / distance_pdf;
      if (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE) {
        vstate.distance_pdf *= distance_pdf;
      }

      volume_shader_copy_phases(&result.indirect_phases, sd);

      return true;
    }
  }
  else {
    /* Update throughput. */
    const float distance_pdf = dot(channel_pdf, transmittance);
    result.indirect_throughput *= transmittance / distance_pdf;
    if (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE) {
      vstate.distance_pdf *= distance_pdf;
    }

    /* Remap rscatter so we can reuse it and keep thing stratified. */
    vstate.rscatter = 1.0f - (1.0f - vstate.rscatter) / sample_transmittance;
  }

  return false;
}

/* Find direct and indirect scatter positions. */
ccl_device_forceinline void volume_ray_marching_step_scattering(
    const ccl_private ShaderData *sd,
    const ccl_private Ray *ray,
    const ccl_private EquiangularCoefficients &equiangular_coeffs,
    const ccl_private VolumeShaderCoefficients &ccl_restrict coeff,
    const Spectrum transmittance,
    const ccl_private Interval<float> &t,
    ccl_private VolumeRayMarchingState &ccl_restrict vstate,
    ccl_private VolumeIntegrateResult &ccl_restrict result)
{
  /* Pick random color channel for sampling the scatter distance. We use the Veach one-sample model
   * with balance heuristic for the channels.
   * Set `albedo` to 1 for the channel where extinction coefficient `sigma_t` is zero, to make sure
   * that we sample a distance outside the current segment when that channel is picked, meaning
   * light passes through without attenuation. */
  const Spectrum albedo = safe_divide_color(coeff.sigma_s, coeff.sigma_t, 1.0f);
  Spectrum channel_pdf;
  const int channel = volume_sample_channel(
      albedo, result.indirect_throughput, &vstate.rchannel, &channel_pdf);

  /* Equiangular sampling for direct lighting. */
  if (vstate.direct_sample_method == VOLUME_SAMPLE_EQUIANGULAR && !result.direct_scatter) {
    if (t.contains(result.direct_t) && vstate.equiangular_pdf > VOLUME_SAMPLE_PDF_CUTOFF) {
      const float new_dt = result.direct_t - t.min;
      const Spectrum new_transmittance = volume_color_transmittance(coeff.sigma_t, new_dt);

      result.direct_scatter = true;
      result.direct_throughput *= safe_divide(coeff.sigma_s * new_transmittance,
                                              vstate.equiangular_pdf);
      volume_shader_copy_phases(&result.direct_phases, sd);

      /* Multiple importance sampling. */
      if (vstate.use_mis) {
        const float distance_pdf = vstate.distance_pdf *
                                   dot(channel_pdf, coeff.sigma_t * new_transmittance);
        const float mis_weight = 2.0f * power_heuristic(vstate.equiangular_pdf, distance_pdf);
        result.direct_throughput *= mis_weight;
      }
    }
    else {
      result.direct_throughput *= transmittance;
      vstate.distance_pdf *= dot(channel_pdf, transmittance);
    }
  }

  /* Distance sampling for indirect and optional direct lighting. */
  if (volume_sample_indirect_scatter_ray_marching(
          transmittance, channel_pdf, channel, sd, coeff, t, vstate, result))
  {
    if (vstate.direct_sample_method == VOLUME_SAMPLE_DISTANCE) {
      /* If using distance sampling for direct light, just copy parameters of indirect light
       * since we scatter at the same point. */
      result.direct_scatter = true;
      result.direct_t = result.indirect_t;
      result.direct_throughput = result.indirect_throughput;
      volume_shader_copy_phases(&result.direct_phases, sd);

      /* Multiple importance sampling. */
      if (vstate.use_mis) {
        const float equiangular_pdf = volume_equiangular_pdf(
            ray, equiangular_coeffs, result.indirect_t);
        const float mis_weight = power_heuristic(vstate.distance_pdf, equiangular_pdf);
        result.direct_throughput *= 2.0f * mis_weight;
      }
    }
  }
}

/* heterogeneous volume distance sampling: integrate stepping through the
 * volume until we reach the end, get absorbed entirely, or run out of
 * iterations. this does probabilistically scatter or get transmitted through
 * for path tracing where we don't want to branch. */
ccl_device_forceinline void volume_integrate_ray_marching(
    KernelGlobals kg,
    const IntegratorState state,
    const ccl_private Ray *ccl_restrict ray,
    ccl_private ShaderData *ccl_restrict sd,
    const ccl_private RNGState *ccl_restrict rng_state,
    ccl_global float *ccl_restrict render_buffer,
    const float object_step_size,
    ccl_private LightSample *ls,
    ccl_private VolumeIntegrateResult &result)
{
  PROFILING_INIT(kg, PROFILING_SHADE_VOLUME_INTEGRATE);

  EquiangularCoefficients equiangular_coeffs = {zero_float3(), {ray->tmin, ray->tmax}};
  const VolumeSampleMethod direct_sample_method = volume_direct_sample_method(
      kg, state, ray, sd, rng_state, &equiangular_coeffs, ls);

  /* Prepare for stepping. */
  VolumeStep vstep;
  volume_step_init<false>(kg, rng_state, object_step_size, ray->tmin, ray->tmax, &vstep);

  /* Initialize volume integration state. */
  VolumeRayMarchingState vstate ccl_optional_struct_init;
  volume_ray_marching_state_init(kg, rng_state, direct_sample_method, vstate);

  /* Initialize volume integration result. */
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
  result.direct_throughput = (vstate.direct_sample_method == VOLUME_SAMPLE_NONE) ?
                                 zero_spectrum() :
                                 throughput;
  result.indirect_throughput = throughput;

  /* Equiangular sampling: compute distance and PDF in advance. */
  if (vstate.direct_sample_method == VOLUME_SAMPLE_EQUIANGULAR) {
    result.direct_t = volume_equiangular_sample(
        ray, equiangular_coeffs, vstate.rscatter, &vstate.equiangular_pdf);
  }
#  if defined(__PATH_GUIDING__)
  result.direct_sample_method = vstate.direct_sample_method;
#  endif

#  ifdef __DENOISING_FEATURES__
  const bool write_denoising_features = (INTEGRATOR_STATE(state, path, flag) &
                                         PATH_RAY_DENOISING_FEATURES);
  Spectrum accum_albedo = zero_spectrum();
#  endif
  Spectrum accum_emission = zero_spectrum();

  for (int step = 0; volume_ray_marching_advance(step, ray, &sd->P, vstep); step++) {
    /* compute segment */
    VolumeShaderCoefficients coeff ccl_optional_struct_init;
    if (volume_shader_sample(kg, state, sd, &coeff)) {
      const int runtime_flag = sd->runtime_flag;

      /* Evaluate transmittance over segment. */
      const float dt = vstep.t.length();
      const Spectrum transmittance = (runtime_flag & SR_EXTINCTION) ?
                                         volume_color_transmittance(coeff.sigma_t, dt) :
                                         one_spectrum();

      /* Emission. */
      if (runtime_flag & SR_EMISSION) {
        /* Only write emission before indirect light scatter position, since we terminate
         * stepping at that point if we have already found a direct light scatter position. */
        if (!result.indirect_scatter) {
          const Spectrum emission = volume_emission_integrate(&coeff, runtime_flag, dt);
          accum_emission += result.indirect_throughput * emission;
        }
      }

      if (runtime_flag & SR_SCATTER) {
#  ifdef __DENOISING_FEATURES__
        /* Accumulate albedo for denoising features. */
        if (write_denoising_features && (runtime_flag & SR_SCATTER)) {
          const Spectrum albedo = safe_divide_color(coeff.sigma_s, coeff.sigma_t);
          accum_albedo += result.indirect_throughput * albedo * (one_spectrum() - transmittance);
        }
#  endif

        /* Scattering and absorption. */
        volume_ray_marching_step_scattering(
            sd, ray, equiangular_coeffs, coeff, transmittance, vstep.t, vstate, result);
      }
      else if (runtime_flag & SR_EXTINCTION) {
        /* Absorption only. */
        result.indirect_throughput *= transmittance;
        result.direct_throughput *= transmittance;
      }

      if (volume_integrate_should_stop(result)) {
        break;
      }
    }
  }

  if (sd->runtime_flag & SR_CACHE_MISS) {
    return;
  }

  /* Write accumulated emission. */
  if (!is_zero(accum_emission)) {
    if (light_link_object_match(kg, light_link_receiver_forward(kg, state), sd->object)) {
      film_write_volume_emission(
          kg, state, accum_emission, render_buffer, object_lightgroup(kg, sd->object));
    }
    const float emit_t = result.indirect_scatter ?
                             (0.5f * (ray->tmin + result.indirect_t)) :
                             (0.5f * (ray->tmin + fminf(ray->tmax, 100.0f)));
    guiding_record_volume_emission(
        kg, state, safe_divide_color(accum_emission, throughput, 0.0f), emit_t);
  }

#  ifdef __DENOISING_FEATURES__
  /* Write denoising features. */
  if (write_denoising_features) {
    film_write_denoising_features_volume(
        kg, state, accum_albedo, result.indirect_scatter, render_buffer);
  }
#  endif /* __DENOISING_FEATURES__ */
}

/** \} */

/* Path tracing: sample point on light and evaluate light shader, then
 * queue shadow ray to be traced. */
ccl_device_forceinline void integrate_volume_direct_light(
    KernelGlobals kg,
    IntegratorState state,
    const ccl_private ShaderData *ccl_restrict sd,
    const ccl_private RNGState *ccl_restrict rng_state,
    const float3 P,
    const ccl_private ShaderVolumePhases *ccl_restrict phases,
#  if defined(__KERNEL_GUIDING__)
    const ccl_private GuidingVolumeDist *vol_dist,
    const ccl_private Spectrum unlit_throughput,
    const float direct_t,
#  endif
    const ccl_private Spectrum throughput,
    ccl_private LightSample &ccl_restrict ls)
{
  PROFILING_INIT(kg, PROFILING_SHADE_VOLUME_DIRECT_LIGHT);

  if (!kernel_data.integrator.use_direct_light || ls.emitter_id == EMITTER_NONE) {
    return;
  }

  /* Sample position on the same light again, now from the shading point where we scattered. */
  {
    const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
    const uint bounce = INTEGRATOR_STATE(state, path, bounce);
    const float3 rand_light = path_state_rng_3D(kg, rng_state, PRNG_LIGHT);
    const float3 N = zero_float3();
    const int object_receiver = light_link_receiver_nee(kg, sd);
    const int runtime_flags = SR_BSDF_HAS_TRANSMISSION;

    if (!light_sample<false>(kg,
                             rand_light,
                             sd->time,
                             P,
                             N,
                             object_receiver,
                             runtime_flags,
                             bounce,
                             path_flag,
                             &ls))
    {
      return;
    }
  }

  if (ls.shader & SHADER_EXCLUDE_SCATTER) {
    return;
  }

  /* Evaluate constant part of light shader, rest will optionally be done in another kernel. */
  Spectrum light_shader_eval ccl_optional_struct_init;
  const bool is_constant_light_shader = light_sample_shader_eval_nee_constant(
      kg, ls.shader, ls.prim, ls.type != LIGHT_TRIANGLE, light_shader_eval);

  /* Evaluate phase function (matching exact guiding MIS PDF when vol_dist is active). */
  BsdfEval phase_eval ccl_optional_struct_init;
  const float phase_pdf = volume_shader_phase_eval(kg,
                                                   state,
                                                   sd,
                                                   phases,
                                                   ls.D,
                                                   &phase_eval,
                                                   ls.shader
#  if defined(__KERNEL_GUIDING__)
                                                   ,
                                                   vol_dist
#  endif
  );
  const float mis_weight = light_sample_mis_weight_nee(kg, ls.pdf, phase_pdf);
  bsdf_eval_mul(&phase_eval, light_shader_eval * ls.eval_fac / ls.pdf * mis_weight);

  /* Path termination for constant light shader. */
  if (is_constant_light_shader && !(kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_TREE)) {
    const float terminate = path_state_rng_light_termination(kg, rng_state);
    if (light_sample_terminate(kg, &phase_eval, terminate)) {
      return;
    }
  }
  /* For non-constant light shader, probabilistic termination happens in
   * SHADE_LIGHT_NEE when the full contribution is known. */
  else if (bsdf_eval_is_zero(&phase_eval)) {
    return;
  }

  /* Create shadow ray. */
  Ray ray ccl_optional_struct_init;
  light_sample_to_volume_shadow_ray(sd, &ls, P, &ray);

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state = integrator_shadow_path_init(
      kg,
      state,
      (is_constant_light_shader) ? DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW :
                                   DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_NEE,
      false);

  /* Write shadow ray and associated state to global memory. */
  integrator_state_write_shadow_ray(shadow_state, &ray);
  integrator_state_write_shadow_ray_self(kg, shadow_state, &ray);

  /* Copy state from main path to shadow path. */
  const uint16_t bounce = INTEGRATOR_STATE(state, path, bounce);
  const uint16_t transparent_bounce = INTEGRATOR_STATE(state, path, transparent_bounce);
  PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  uint32_t shadow_flag = INTEGRATOR_STATE(state, path, flag);
  const Spectrum phase_sum = bsdf_eval_sum(&phase_eval);
  const Spectrum throughput_phase = throughput * phase_sum;

  if (!(kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_TREE)) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bsdf_eval_average) = average(phase_sum);
  }

  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) {
    PackedSpectrum pass_diffuse_weight;
    PackedSpectrum pass_glossy_weight;

    if (shadow_flag & PATH_RAY_ANY_PASS) {
      /* Indirect bounce, use weights from earlier surface or volume bounce. */
      pass_diffuse_weight = INTEGRATOR_STATE(state, path, pass_diffuse_weight);
      pass_glossy_weight = INTEGRATOR_STATE(state, path, pass_glossy_weight);
    }
    else {
      /* Direct light, no diffuse/glossy distinction needed for volumes. */
      shadow_flag |= PATH_RAY_VOLUME_PASS;
      pass_diffuse_weight = one_spectrum();
      pass_glossy_weight = zero_spectrum();
    }

    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, pass_diffuse_weight) = pass_diffuse_weight;
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, pass_glossy_weight) = pass_glossy_weight;
  }

  if (bounce == 0) {
    path_visibility |= PATH_RAY_VISIBILITY_VOLUME_SCATTER;
    shadow_flag &= ~PATH_RAY_VOLUME_PRIMARY_TRANSMIT;
  }

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, render_pixel_index) = INTEGRATOR_STATE(
      state, path, render_pixel_index);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_offset) = INTEGRATOR_STATE(
      state, path, rng_offset);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_pixel) = INTEGRATOR_STATE(
      state, path, rng_pixel);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, sample) = INTEGRATOR_STATE(
      state, path, sample);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, visibility) = path_visibility;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, flag) = shadow_flag;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bounce) = bounce;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transparent_bounce) = transparent_bounce;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, diffuse_bounce) = INTEGRATOR_STATE(
      state, path, diffuse_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, glossy_bounce) = INTEGRATOR_STATE(
      state, path, glossy_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transmission_bounce) = INTEGRATOR_STATE(
      state, path, transmission_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, volume_bounds_bounce) = INTEGRATOR_STATE(
      state, path, volume_bounds_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, throughput) = throughput_phase;

  /* Write Light-group, +1 as light-group is int but we need to encode into a uint8_t. */
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, lightgroup) = ls.group + 1;

#  if defined(__KERNEL_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      kernel_data.integrator.use_guiding)
  {
    if ((kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_ADRRS_SPLIT) != 0) {
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, split_clamp_scale) = INTEGRATOR_STATE(
          state, path, split_clamp_scale);
    }
    if (kernel_data.integrator.train_guiding) {
      const uint32_t prev_h = INTEGRATOR_STATE(state, guiding, prev_cell_idx);
      const float prev_scale = INTEGRATOR_STATE(state, guiding, prev_trans_over_pdf);
      const float unlit_avg = average(fabs(unlit_throughput));
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_cell_idx) = prev_h;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_wi_oct) = INTEGRATOR_STATE(
          state, guiding, prev_wi_oct);
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_hit_dist) =
          INTEGRATOR_STATE(state, guiding, prev_hit_dist) + direct_t;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_splat_scale) =
          (prev_h != GUIDING_CELL_INVALID && prev_scale > 0.0f && unlit_avg > 1.0e-8f) ?
              (prev_scale / unlit_avg) :
              0.0f;
      /* Keep volume cells at 0xFFFFFFFFu visibility mask so volume Light-Tree MIS stays exact. */
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, nee_cell_and_cluster) = 0u;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, bounce0_inv_albedo) = 1.0f;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_unguided_pdf) = INTEGRATOR_STATE(
          state, guiding, prev_unguided_pdf);
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_guided_pdf) = INTEGRATOR_STATE(
          state, guiding, prev_guided_pdf);
    }
  }
#  endif

  integrator_state_copy_volume_stack_to_shadow(kg, shadow_state, state);
}

/* Path tracing: scatter in new direction using phase function */
ccl_device_forceinline bool integrate_volume_phase_scatter(
    KernelGlobals kg,
    IntegratorState state,
    ccl_private ShaderData *sd,
    const ccl_private Ray *ray,
    const ccl_private RNGState *rng_state,
    const ccl_private ShaderVolumePhases *phases
#  if defined(__KERNEL_GUIDING__)
    ,
    const ccl_private GuidingVolumeDist *vol_dist,
    const float rand_phase_guiding
#  endif
)
{
  PROFILING_INIT(kg, PROFILING_SHADE_VOLUME_INDIRECT_LIGHT);

  float2 rand_phase = path_state_rng_2D(kg, rng_state, PRNG_VOLUME_PHASE);

  /* Phase closure, sample direction. */
  float phase_pdf = 0.0f;
  float unguided_phase_pdf = 0.0f;
  float guided_phase_pdf = -1.0f;
  BsdfEval phase_eval ccl_optional_struct_init;
  float3 phase_wo ccl_optional_struct_init;
  float sampled_roughness = 1.0f;
  int label;

#  if defined(__KERNEL_GUIDING__)
  if (vol_dist != nullptr && vol_dist->valid) {
    /* Pass un-folded rand_phase so guided vMF sampling keeps exact 2D QMC stratification on
     * multi-closure media (e.g. Mie HG+Draine); closure picking is deferred to the unguided
     * branch inside volume_shader_phase_guided_sample. */
    label = volume_shader_phase_guided_sample(sd,
                                              phases,
                                              rand_phase,
                                              rand_phase_guiding,
                                              vol_dist,
                                              &phase_eval,
                                              &phase_wo,
                                              &phase_pdf,
                                              &unguided_phase_pdf,
                                              &sampled_roughness,
                                              &guided_phase_pdf);

    if (phase_pdf == 0.0f || bsdf_eval_is_zero(&phase_eval)) {
      return false;
    }

    if (guided_phase_pdf >= 0.0f) {
      const float prev_ung = INTEGRATOR_STATE(state, path, unguided_throughput);
      INTEGRATOR_STATE_WRITE(state, path, unguided_throughput) =
          guiding_update_unguided_throughput(prev_ung, phase_pdf, unguided_phase_pdf);
    }
  }
  else
#  endif
  {
    const ccl_private ShaderVolumeClosure *svc = volume_shader_phase_pick(phases, &rand_phase);
    label = volume_shader_phase_sample(
        sd, phases, svc, rand_phase, &phase_eval, &phase_wo, &phase_pdf, &sampled_roughness);

    if (phase_pdf == 0.0f || bsdf_eval_is_zero(&phase_eval)) {
      return false;
    }

    unguided_phase_pdf = phase_pdf;
  }

  /* Setup ray. */
  INTEGRATOR_STATE_WRITE(state, ray, P) = sd->P;
  INTEGRATOR_STATE_WRITE(state, ray, D) = normalize(phase_wo);
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
#  ifdef __LIGHT_TREE__
  if (kernel_data.integrator.use_light_tree) {
    INTEGRATOR_STATE_WRITE(state, ray, previous_dt) = ray->tmax - ray->tmin;
  }
#  endif
  INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#  ifdef __RAY_DIFFERENTIALS__
  INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);
  INTEGRATOR_STATE_WRITE(state, ray, dD) = volume_phase_widen_dD(
      kg, INTEGRATOR_STATE(state, ray, dD), sampled_roughness);
#  endif
  // Save memory by storing last hit prim and object in isect
  INTEGRATOR_STATE_WRITE(state, isect, prim) = sd->prim;
  INTEGRATOR_STATE_WRITE(state, isect, object) = sd->object;

  const Spectrum phase_weight = bsdf_eval_sum(&phase_eval) / phase_pdf;

  /* Add phase function sampling data to the path segment. */
  guiding_record_volume_bounce(
      kg, state, phase_weight, phase_pdf, normalize(phase_wo), sampled_roughness);

  /* Update throughput. */
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
  const Spectrum throughput_phase = throughput * phase_weight;
  INTEGRATOR_STATE_WRITE(state, path, throughput) = throughput_phase;

  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) {
    if (INTEGRATOR_STATE(state, path, bounce) == 0) {
      INTEGRATOR_STATE_WRITE(state, path, pass_diffuse_weight) = one_spectrum();
      INTEGRATOR_STATE_WRITE(state, path, pass_glossy_weight) = zero_spectrum();
    }
  }

  /* Update path state */
  INTEGRATOR_STATE_WRITE(state, path, mis_ray_pdf) = phase_pdf;
  const float3 previous_P = ray->P + ray->D * ray->tmin;
  INTEGRATOR_STATE_WRITE(state, path, mis_origin_n) = sd->P - previous_P;
  INTEGRATOR_STATE_WRITE(state, path, min_ray_pdf) = fminf(
      unguided_phase_pdf, INTEGRATOR_STATE(state, path, min_ray_pdf));
#  if defined(__KERNEL_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      kernel_data.integrator.use_guiding)
  {
    INTEGRATOR_STATE_WRITE(state, guiding, prev_unguided_pdf) = unguided_phase_pdf;
    INTEGRATOR_STATE_WRITE(state, guiding, prev_guided_pdf) = guided_phase_pdf;
  }
#  endif

#  ifdef __LIGHT_LINKING__
  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING) {
    INTEGRATOR_STATE_WRITE(state, path, mis_ray_receiver_light_set) = sd->receiver_light_set;
  }
#  endif

  path_state_next(kg, state, label, sd->runtime_flag);
  return true;
}

#  ifdef __KERNEL_GPU__
ccl_device_noinline
#  else
ccl_device_inline
#  endif
    VolumeIntegrateEvent volume_integrate_event(KernelGlobals kg,
                                                IntegratorState state,
                                                const ccl_private Ray *ccl_restrict ray,
                                                ccl_private ShaderData *sd,
                                                const ccl_private RNGState *rng_state,
                                                ccl_private LightSample &ls,
                                                ccl_private VolumeIntegrateResult &result)
{
#  if defined(__KERNEL_GUIDING__)
  const Spectrum initial_throughput = INTEGRATOR_STATE(state, path, throughput);
  GuidingVolumeDist vol_dist;
  vol_dist.valid = false;
  vol_dist.alpha = 0.0f;
#  endif

  /* Perform path termination. The intersect_closest will have already marked this path
   * to be terminated. That will shading evaluating to leave out any scattering closures,
   * but emission and absorption are still handled for multiple importance sampling. */
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
  const float continuation_probability = (path_flag & PATH_RAY_TERMINATE_IN_NEXT_VOLUME) ?
                                             0.0f :
                                             float(INTEGRATOR_STATE(
                                                 state, path, continuation_probability));
  if (continuation_probability == 0.0f) {
    return VOLUME_PATH_MISSED;
  }

  /* Direct light. */
  if (result.direct_scatter) {
    const float3 direct_P = ray->P + result.direct_t * ray->D;

#  if defined(__KERNEL_GUIDING__)
    volume_shader_prepare_guiding(kg, state, direct_P, ray->D, &result.direct_phases, &vol_dist);
    const Spectrum unlit_throughput = initial_throughput / continuation_probability;
#  endif

    result.direct_throughput /= continuation_probability;
    integrate_volume_direct_light(kg,
                                  state,
                                  sd,
                                  rng_state,
                                  direct_P,
                                  &result.direct_phases,
#  if defined(__KERNEL_GUIDING__)
                                  vol_dist.valid ? &vol_dist : nullptr,
                                  unlit_throughput,
                                  result.direct_t,
#  endif
                                  result.direct_throughput,
                                  ls);
  }

  /* Indirect light.
   *
   * Only divide throughput by continuation_probability if we scatter. For the attenuation
   * case the next surface will already do this division. */
#  if defined(__KERNEL_GUIDING__)
  const Spectrum segment_weight = safe_divide_color(
      result.indirect_throughput, initial_throughput, 0.0f);
#  endif
  if (result.indirect_scatter) {
    result.indirect_throughput /= continuation_probability;
  }
  INTEGRATOR_STATE_WRITE(state, path, throughput) = result.indirect_throughput;

  if (result.indirect_scatter) {
    sd->P = ray->P + result.indirect_t * ray->D;

#  if defined(__KERNEL_GUIDING__)
    guiding_record_volume_segment(kg, state, sd->P, sd->wi, result.indirect_t, segment_weight);

    if (!(result.direct_scatter && result.direct_t == result.indirect_t)) {
      volume_shader_prepare_guiding(
          kg, state, sd->P, ray->D, &result.indirect_phases, &vol_dist);
    }
    const ccl_private GuidingVolumeDist *vol_dist_ptr = vol_dist.valid ? &vol_dist : nullptr;
    const float rand_phase_guiding =
        (vol_dist_ptr != nullptr) ?
            path_state_rng_1D(kg, rng_state, PRNG_VOLUME_PHASE_GUIDING_DISTANCE) :
            0.5f;
#  endif

    if (integrate_volume_phase_scatter(kg,
                                       state,
                                       sd,
                                       ray,
                                       rng_state,
                                       &result.indirect_phases
#  if defined(__KERNEL_GUIDING__)
                                       ,
                                       vol_dist_ptr,
                                       rand_phase_guiding
#  endif
                                       ))
    {
      return VOLUME_PATH_SCATTERED;
    }
    return VOLUME_PATH_MISSED;
  }

#  if defined(__KERNEL_GUIDING__)
  guiding_record_volume_transmission(kg, state, spectrum_to_rgb(segment_weight));
#  endif
  return VOLUME_PATH_ATTENUATED;
}

/* get the volume attenuation and emission over line segment defined by
 * ray, with the assumption that there are no surfaces blocking light
 * between the endpoints. distance sampling is used to decide if we will
 * scatter or not. */
ccl_device VolumeIntegrateEvent volume_integrate(KernelGlobals kg,
                                                 IntegratorState state,
                                                 ccl_private Ray *ccl_restrict ray,
                                                 ccl_global float *ccl_restrict render_buffer)
{
  kernel_assert(!kernel_data.integrator.volume_ray_marching);

  if (integrator_state_volume_stack_is_empty(kg, state)) {
    return VOLUME_PATH_ATTENUATED;
  }

  ShaderData sd;
  /* FIXME: `object` is used for light linking. We read the bottom of the stack for simplicity, but
   * this does not work for overlapping volumes. */
  shader_setup_from_volume(&sd, ray, INTEGRATOR_STATE_ARRAY(state, volume_stack, 0, object));
#  ifdef __LIGHT_LINKING__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING) && sd.object != OBJECT_NONE) {
    sd.receiver_light_set = kernel_data_fetch(objects, sd.object).receiver_light_set;
  }
#  endif

  /* Load random number state. */
  RNGState rng_state;
  path_state_rng_load(state, &rng_state);

  /* For stochastic texture sampling. */
  sd.lcg_state = lcg_state_init(
      rng_state.rng_pixel, rng_state.rng_offset, rng_state.sample, 0x15b4f88d);

  LightSample ls ccl_optional_struct_init;

  /* TODO: expensive to zero closures? */
  VolumeIntegrateResult result = {};
  volume_integrate_null_scattering(kg, state, ray, &sd, &rng_state, render_buffer, &ls, result);

  if (sd.runtime_flag & SR_CACHE_MISS) {
    return VOLUME_PATH_CACHE_MISS;
  }

  return volume_integrate_event(kg, state, ray, &sd, &rng_state, ls, result);
}

ccl_device VolumeIntegrateEvent
volume_integrate_ray_marching(KernelGlobals kg,
                              IntegratorState state,
                              ccl_private Ray *ccl_restrict ray,
                              ccl_global float *ccl_restrict render_buffer)
{
  kernel_assert(kernel_data.integrator.volume_ray_marching);

  if (integrator_state_volume_stack_is_empty(kg, state)) {
    return VOLUME_PATH_ATTENUATED;
  }

  ShaderData sd;
  /* FIXME: `object` is used for light linking. We read the bottom of the stack for simplicity, but
   * this does not work for overlapping volumes. */
  shader_setup_from_volume(&sd, ray, INTEGRATOR_STATE_ARRAY(state, volume_stack, 0, object));
#  ifdef __LIGHT_LINKING__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING) && sd.object != OBJECT_NONE) {
    sd.receiver_light_set = kernel_data_fetch(objects, sd.object).receiver_light_set;
  }
#  endif

  /* Load random number state. */
  RNGState rng_state;
  path_state_rng_load(state, &rng_state);

  /* For stochastic texture sampling. */
  sd.lcg_state = lcg_state_init(
      rng_state.rng_pixel, rng_state.rng_offset, rng_state.sample, 0x15b4f88d);

  LightSample ls ccl_optional_struct_init;

  /* TODO: expensive to zero closures? */
  VolumeIntegrateResult result = {};

  const float step_size = volume_stack_step_size<false>(kg, state);
  volume_integrate_ray_marching(
      kg, state, ray, &sd, &rng_state, render_buffer, step_size, &ls, result);

  if (sd.runtime_flag & SR_CACHE_MISS) {
    return VOLUME_PATH_CACHE_MISS;
  }

  return volume_integrate_event(kg, state, ray, &sd, &rng_state, ls, result);
}

#endif

#ifdef __VOLUME__
ccl_device_inline void integrator_shade_volume_setup(KernelGlobals kg,
                                                     IntegratorState state,
                                                     ccl_private Ray *ccl_restrict ray,
                                                     ccl_private Intersection *ccl_restrict isect)
{
  PROFILING_INIT(kg, PROFILING_SHADE_VOLUME_SETUP);

  /* Setup shader data. */
  integrator_state_read_ray(state, ray);
  integrator_state_read_isect(state, isect);

  /* Set ray length to current segment. */
  ray->tmax = (isect->prim != PRIM_NONE) ? isect->t : FLT_MAX;

  /* Clean volume stack for background rays. */
  if (isect->prim == PRIM_NONE) {
    volume_stack_clean(kg, state);
  }

  /* Assign flag to transmitted volume rays for scattering probability guiding. */
  if (INTEGRATOR_STATE(state, path, bounce) == 0) {
    INTEGRATOR_STATE_WRITE(state, path, flag) |= PATH_RAY_VOLUME_PRIMARY_TRANSMIT;
  }
}
#endif

template<DeviceKernel volume_kernel>
ccl_device_inline void integrator_next_kernel_after_shade_volume(
    KernelGlobals kg,
    const IntegratorState state,
    ccl_global float *ccl_restrict render_buffer,
    const ccl_private Intersection *ccl_restrict isect,
    const VolumeIntegrateEvent event)
{
  if (event == VOLUME_PATH_MISSED) {
    /* End path. */
    integrator_path_terminate(kg, state, render_buffer, volume_kernel);
    return;
  }

  if (event == VOLUME_PATH_ATTENUATED) {
    /* Continue to background, light or surface. */
    integrator_intersect_next_kernel_after_volume<volume_kernel>(kg, state, isect, render_buffer);
    return;
  }

#ifdef __SHADOW_LINKING__
  if (shadow_linking_schedule_intersection_kernel<volume_kernel>(kg, state)) {
    return;
  }
#endif /* __SHADOW_LINKING__ */

  kernel_assert(event == VOLUME_PATH_SCATTERED);

  /* Queue intersect_closest kernel. */
  integrator_path_next(state, volume_kernel, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
}

ccl_device void integrator_shade_volume(KernelGlobals kg,
                                        IntegratorState state,
                                        ccl_global float *ccl_restrict render_buffer)
{
#ifdef __VOLUME__
  Ray ray ccl_optional_struct_init;
  Intersection isect ccl_optional_struct_init;
  integrator_shade_volume_setup(kg, state, &ray, &isect);

  const VolumeIntegrateEvent event = volume_integrate(kg, state, &ray, render_buffer);
  if (event == VOLUME_PATH_CACHE_MISS) {
    integrator_path_cache_miss(state, DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME);
    return;
  }
  integrator_next_kernel_after_shade_volume<DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME>(
      kg, state, render_buffer, &isect, event);

#endif /* __VOLUME__ */
}

ccl_device void integrator_shade_volume_ray_marching(KernelGlobals kg,
                                                     IntegratorState state,
                                                     ccl_global float *ccl_restrict render_buffer)
{
#ifdef __VOLUME__
  Ray ray ccl_optional_struct_init;
  Intersection isect ccl_optional_struct_init;
  integrator_shade_volume_setup(kg, state, &ray, &isect);

  const VolumeIntegrateEvent event = volume_integrate_ray_marching(kg, state, &ray, render_buffer);
  if (event == VOLUME_PATH_CACHE_MISS) {
    integrator_path_cache_miss(state, DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME_RAY_MARCHING);
    return;
  }
  integrator_next_kernel_after_shade_volume<DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME_RAY_MARCHING>(
      kg, state, render_buffer, &isect, event);

#endif /* __VOLUME__ */
}
CCL_NAMESPACE_END
