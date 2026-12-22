/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"
#include "kernel/integrator/state.h"
#include "kernel/types.h"
#include "util/types_rgbe.h"

CCL_NAMESPACE_BEGIN

ccl_device_inline bool intersection_ray_valid(const ccl_private Ray *ray)
{
  /* NOTE: Due to some vectorization code  non-finite origin point might
   * cause lots of false-positive intersections which will overflow traversal
   * stack.
   * This code is a quick way to perform early output, to avoid crashes in
   * such cases.
   * From production scenes so far it seems it's enough to test first element
   * only.
   * Scene intersection may also called with empty rays for conditional trace
   * calls that evaluate to false, so filter those out.
   */
  return isfinite_safe(ray->P.x) && isfinite_safe(ray->D.x) && len_squared(ray->D) != 0.0f &&
         ray->tmin < FLT_MAX;
}

/* Offset intersection distance by the smallest possible amount, to skip
 * intersections at this distance. This works in cases where the ray start
 * position is unchanged and only tmin is updated, since for self
 * intersection we'll be comparing against the exact same distances.
 *
 * Always returns normalized floating point value. */
ccl_device_forceinline float intersection_t_offset(const float t)
{
  /* This is a simplified version of `nextafterf(t, FLT_MAX)`, only dealing with
   * non-negative and finite t. */
  kernel_assert(t >= 0.0f && isfinite_safe(t));

  /* Special handling of zero, which also includes handling of denormal values:
   * always return smallest normalized value. If a denormalized zero is returned
   * it will cause false-positive intersection detection with a distance of 0.
   *
   * The check relies on the fact that comparison of denormal values with zero
   * returns true. */
  if (t == 0.0f) {
    /* The exact bit value of this should be 0x1p-126, but hex floating point values notation is
     * not available in CUDA/OptiX. */
    return FLT_MIN;
  }

  const uint32_t bits = __float_as_uint(t) + 1;
  const float result = __uint_as_float(bits);

  /* Assert that the calculated value is indeed considered to be offset from the
   * original value. */
  kernel_assert(result > t);

  return result;
}

/* Ray offset to avoid self intersection.
 *
 * This function can be used to compute a modified ray start position for rays
 * leaving from a surface. This is from:
 * "A Fast and Robust Method for Avoiding Self-Intersection"
 * Ray Tracing Gems, chapter 6.
 */
ccl_device_inline float3 ray_offset(const float3 P, const float3 Ng)
{
  const float int_scale = 256.0f;
  const int3 of_i = make_int3(
      (int)(int_scale * Ng.x), (int)(int_scale * Ng.y), (int)(int_scale * Ng.z));

  const float3 p_i = make_float3(
      __int_as_float(__float_as_int(P.x) + ((P.x < 0) ? -of_i.x : of_i.x)),
      __int_as_float(__float_as_int(P.y) + ((P.y < 0) ? -of_i.y : of_i.y)),
      __int_as_float(__float_as_int(P.z) + ((P.z < 0) ? -of_i.z : of_i.z)));
  const float origin = 1.0f / 32.0f;
  const float float_scale = 1.0f / 65536.0f;
  return make_float3(fabsf(P.x) < origin ? P.x + float_scale * Ng.x : p_i.x,
                     fabsf(P.y) < origin ? P.y + float_scale * Ng.y : p_i.y,
                     fabsf(P.z) < origin ? P.z + float_scale * Ng.z : p_i.z);
}

#ifndef __KERNEL_GPU__
ccl_device int intersections_compare(const void *a, const void *b)
{
  const Intersection *isect_a = (const Intersection *)a;
  const Intersection *isect_b = (const Intersection *)b;

  if (isect_a->t < isect_b->t) {
    return -1;
  }
  if (isect_a->t > isect_b->t) {
    return 1;
  }
  return 0;
}
#endif

/* For subsurface scattering, only sorting a small amount of intersections
 * so bubble sort is fine for CPU and GPU. */
ccl_device_inline void sort_intersections_and_normals(ccl_private Intersection *hits,
                                                      ccl_private float3 *Ng,
                                                      uint num_hits)
{
  bool swapped;
  do {
    swapped = false;
    for (uint j = 0; j < num_hits - 1; ++j) {
      if (hits[j].t > hits[j + 1].t) {
        Intersection tmp_hit = hits[j];
        float3 tmp_Ng = Ng[j];
        hits[j] = hits[j + 1];
        Ng[j] = Ng[j + 1];
        hits[j + 1] = tmp_hit;
        Ng[j + 1] = tmp_Ng;
        swapped = true;
      }
    }
    --num_hits;
  } while (swapped);
}

/* Utility to quickly get flags from an intersection. */

ccl_device_forceinline int intersection_get_shader_flags(KernelGlobals kg,
                                                         const int prim,
                                                         const int type)
{
  int shader = 0;

  if (type & PRIMITIVE_TRIANGLE) {
    shader = kernel_data_fetch(tri_shader, prim);
  }
#ifdef __POINTCLOUD__
  else if (type & PRIMITIVE_ANY_POINT) {
    shader = kernel_data_fetch(points_shader, prim);
  }
#endif
#ifdef __HAIR__
  else if (type & PRIMITIVE_CURVE) {
    shader = kernel_data_fetch(curves, prim).shader_id;
  }
#endif

  return kernel_data_fetch(shaders, (shader & SHADER_MASK)).flags;
}

ccl_device_forceinline uint intersection_get_raw_shader_from_isect_prim(KernelGlobals kg,
                                                                        const int prim,
                                                                        const int isect_type)
{
  uint shader = 0u;

  if (isect_type & PRIMITIVE_TRIANGLE) {
    shader = kernel_data_fetch(tri_shader, prim);
  }
#ifdef __POINTCLOUD__
  else if (isect_type & PRIMITIVE_ANY_POINT) {
    shader = kernel_data_fetch(points_shader, prim);
  }
#endif
#ifdef __HAIR__
  else if (isect_type & PRIMITIVE_CURVE) {
    shader = uint(kernel_data_fetch(curves, prim).shader_id);
  }
#endif

  return shader;
}

ccl_device_forceinline int intersection_get_shader_from_isect_prim(KernelGlobals kg,
                                                                   const int prim,
                                                                   const int isect_type)
{
  return int(intersection_get_raw_shader_from_isect_prim(kg, prim, isect_type) &
             uint(SHADER_MASK));
}

ccl_device_inline uint multilevel_resolve_shader(KernelGlobals kg,
                                                 const uint prim_shader,
                                                 const int object,
                                                 const uint2 inst_entries,
                                                 const uint4 inst_idx)
{
  if (inst_idx.x == INSTANCE_LEVEL_NONE) {
    return prim_shader;
  }

  int weak_override = -1;
  for (uint level = 0u; level < 4u; ++level) {
    const uint local_idx = multilevel_get_inst_idx(inst_idx, level);
    if (local_idx == INSTANCE_LEVEL_NONE) {
      break;
    }
    const uint entry_id = multilevel_unpack_entry_id(inst_entries, level);
    const KernelInstanceEntry entry = kernel_data_fetch(instance_entries, entry_id);

    int level_shader = -1;
    if (entry.shader_override_index >= 0) {
      level_shader = entry.shader_override_index;
    }
    else if (entry.shader_override_index == -2) {
      level_shader = kernel_data_fetch(instance_shader_overrides,
                                       entry.shader_override_offset + local_idx);
    }

    if (level_shader >= 0) {
      if (entry.flags & INSTANCE_ENTRY_STRONGER_SHADER) {
        /* Outermost strong override wins immediately. */
        return (prim_shader & ~uint(SHADER_MASK)) | (uint(level_shader) & uint(SHADER_MASK));
      }
      /* Track innermost weak override. */
      weak_override = level_shader;
    }
  }

  if (weak_override >= 0 && (kernel_data_fetch(object_flag, object) & SD_OBJECT_DEFAULT_SURFACE)) {
    return (prim_shader & ~uint(SHADER_MASK)) | (uint(weak_override) & uint(SHADER_MASK));
  }

  return prim_shader;
}

ccl_device_inline uint multilevel_resolve_blocker_shadow_set(KernelGlobals kg,
                                                             const int object,
                                                             const uint2 inst_entries,
                                                             const uint4 inst_idx)
{
  uint blocker_set = kernel_data_fetch(objects, object).blocker_shadow_set;
  if (!kernel_data.bvh.have_multilevel_shadow_linking || inst_idx.x == INSTANCE_LEVEL_NONE) {
    return blocker_set;
  }

  for (uint level = 0u; level < 4u; ++level) {
    const uint local_idx = multilevel_get_inst_idx(inst_idx, level);
    if (local_idx == INSTANCE_LEVEL_NONE) {
      break;
    }
    const uint entry_id = multilevel_unpack_entry_id(inst_entries, level);
    const KernelInstanceEntry entry = kernel_data_fetch(instance_entries, entry_id);
    if (entry.flags & INSTANCE_ENTRY_OVERRIDE_SHADOW_SET) {
      /* Innermost overriding level wins. */
      blocker_set = entry.blocker_shadow_set;
    }
  }
  return blocker_set;
}

ccl_device_inline uint multilevel_resolve_receiver_light_set(KernelGlobals kg,
                                                             const int object,
                                                             const uint2 inst_entries,
                                                             const uint4 inst_idx)
{
  if (object == OBJECT_NONE) {
    return 0u;
  }
  uint receiver_set = kernel_data_fetch(objects, object).receiver_light_set;
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING) ||
      inst_idx.x == INSTANCE_LEVEL_NONE)
  {
    return receiver_set;
  }

  for (uint level = 0u; level < 4u; ++level) {
    const uint local_idx = multilevel_get_inst_idx(inst_idx, level);
    if (local_idx == INSTANCE_LEVEL_NONE) {
      break;
    }
    const uint entry_id = multilevel_unpack_entry_id(inst_entries, level);
    const KernelInstanceEntry entry = kernel_data_fetch(instance_entries, entry_id);
    if (entry.flags & INSTANCE_ENTRY_OVERRIDE_LIGHT_SET) {
      /* Innermost overriding level wins. */
      receiver_set = entry.receiver_light_set;
    }
  }
  return receiver_set;
}

ccl_device_forceinline int intersection_get_shader(
    KernelGlobals kg, const ccl_private Intersection *ccl_restrict isect)
{
  return intersection_get_shader_from_isect_prim(kg, isect->prim, isect->type);
}

ccl_device_forceinline uint
intersection_get_object_flags(KernelGlobals kg, const ccl_private Intersection *ccl_restrict isect)
{
  return kernel_data_fetch(object_flag, isect->object);
}

/* TODO: find a better (faster) solution for this. Maybe store offset per object for
 * attributes needed in intersection? */
ccl_device_inline int intersection_find_attribute(KernelGlobals kg,
                                                  const int object,
                                                  const uint id)
{
  uint attr_offset = kernel_data_fetch(objects, object).attribute_map_offset;
  AttributeMap attr_map = kernel_data_fetch(attributes_map, attr_offset);

  while (attr_map.id != id) {
    if (UNLIKELY(attr_map.id == ATTR_STD_NONE)) {
      if (UNLIKELY(attr_map.element == 0)) {
        return (int)ATTR_STD_NOT_FOUND;
      }
      /* Chain jump to a different part of the table. */
      attr_offset = attr_map.offset;
    }
    else {
      attr_offset += ATTR_PRIM_TYPES;
    }
    attr_map = kernel_data_fetch(attributes_map, attr_offset);
  }

  /* return result */
  return (attr_map.element == ATTR_ELEMENT_NONE) ? (int)ATTR_STD_NOT_FOUND : attr_map.offset;
}

/* Transparent Shadows */

/* Cut-off value to stop transparent shadow tracing when practically opaque. */
#define CURVE_SHADOW_TRANSPARENCY_CUTOFF 0.001f

ccl_device_inline float3 intersection_curve_shadow_transparency(
    KernelGlobals kg, const int object, const int prim, const int type, const float u)
{
  /* Find attribute. */
  const int offset = intersection_find_attribute(kg, object, ATTR_STD_SHADOW_TRANSPARENCY);
  if (offset == ATTR_STD_NOT_FOUND) {
    /* If no shadow transparency attribute, assume opaque. */
    return zero_float3();
  }

  /* Interpolate transparency between curve keys. */
  const KernelCurve kcurve = kernel_data_fetch(curves, prim);
  const int k0 = kcurve.first_key + PRIMITIVE_UNPACK_SEGMENT(type);
  const int k1 = k0 + 1;

  const float f0_encoded = kernel_data_fetch(attributes_float, offset + k0);
  const float f1_encoded = kernel_data_fetch(attributes_float, offset + k1);

  const float3 f0 = rgbe_to_rgb(RGBE(f0_encoded));
  const float3 f1 = rgbe_to_rgb(RGBE(f1_encoded));

  return (1.0f - u) * f0 + u * f1;
}

ccl_device_inline bool intersection_skip_self(const ccl_ray_data RaySelfPrimitives &self,
                                              const int object,
                                              const int prim,
                                              const uint64_t hit_instance_hash = 0ull)
{
  return (self.prim == prim) && (self.object == object) &&
         (self.instance_hash == hit_instance_hash);
}

ccl_device_inline bool intersection_skip_self_shadow(const ccl_ray_data RaySelfPrimitives &self,
                                                     const int object,
                                                     const int prim,
                                                     const uint64_t hit_instance_hash = 0ull)
{
  return ((self.prim == prim) && (self.object == object) &&
          (self.instance_hash == hit_instance_hash)) ||
         ((self.light_prim == prim) && (self.light_object == object));
}

ccl_device_inline bool intersection_skip_self_local(const ccl_ray_data RaySelfPrimitives &self,
                                                    const int prim)
{
  return (self.prim == prim);
}

#ifdef __SHADOW_LINKING__
ccl_device_inline uint64_t
ray_get_shadow_set_membership(KernelGlobals kg, const ccl_ray_data RaySelfPrimitives &self)
{
  if (self.light_object != OBJECT_NONE) {
    return kernel_data_fetch(objects, self.light_object).shadow_set_membership;
  }

  return LIGHT_LINK_MASK_ALL;
}
#endif

ccl_device_inline bool intersection_skip_shadow_link(
    KernelGlobals kg,
    const ccl_ray_data RaySelfPrimitives &self,
    const int isect_object,
    const uint2 inst_entries = make_uint2(0u, 0u),
    const uint4 inst_idx = make_uint4(INSTANCE_LEVEL_NONE,
                                      INSTANCE_LEVEL_NONE,
                                      INSTANCE_LEVEL_NONE,
                                      INSTANCE_LEVEL_NONE))
{
#ifdef __SHADOW_LINKING__
  if (!(kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING)) {
    return false;
  }

  const uint64_t set_membership = ray_get_shadow_set_membership(kg, self);
  if (set_membership == LIGHT_LINK_MASK_ALL) {
    return false;
  }

  const uint blocker_set = multilevel_resolve_blocker_shadow_set(
      kg, isect_object, inst_entries, inst_idx);
  return ((uint64_t(1) << uint64_t(blocker_set)) & set_membership) == 0;
#else
  return false;
#endif
}

/* Check whether an intersection denoted by its object, primitive, and instance path hash is to be
 * skipped due to it being already recoded.
 * The situation when primitive is already recoded happens when BVH spatial splits are used. */
ccl_device_forceinline bool intersection_skip_shadow_already_recoded(
    KernelGlobals kg,
    IntegratorShadowState state,
    const int object,
    const int prim,
    const uint num_hits,
    const uint64_t hit_instance_hash = 0ull)
{
  const uint num_recorded_hits = min(num_hits, INTEGRATOR_SHADOW_ISECT_SIZE);
  const bool use_multilevel = (kernel_data.kernel_features &
                               KERNEL_FEATURE_MULTILEVEL_INSTANCING) != 0;
  for (uint i = 0; i < num_recorded_hits; ++i) {
    const int isect_object = INTEGRATOR_STATE_ARRAY(state, shadow_isect, i, object);
    const int isect_prim = INTEGRATOR_STATE_ARRAY(state, shadow_isect, i, prim);
    if (object == isect_object && prim == isect_prim) {
      if (!use_multilevel) {
        return true;
      }
      const uint4 rec_inst_idx = INTEGRATOR_STATE_ARRAY(state, shadow_isect, i, inst_idx);
      const uint2 rec_inst_entries = INTEGRATOR_STATE_ARRAY(state, shadow_isect, i, inst_entries);
      if (multilevel_instance_hash(rec_inst_entries, rec_inst_idx) == hit_instance_hash) {
        return true;
      }
    }
  }
  return false;
}

CCL_NAMESPACE_END
