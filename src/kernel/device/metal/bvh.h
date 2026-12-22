/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* MetalRT implementation of ray-scene intersection. */

#pragma once

#include "kernel/bvh/types.h"
#include "kernel/bvh/util.h"

CCL_NAMESPACE_BEGIN

/* Payload types.
 *
 * Best practice is to minimize the size of MetalRT payloads to avoid heavy spilling during
 * intersection tests.
 */

struct MetalRTIntersectionPayload {
  int self_prim;
  int self_object;
  uint visibility;
#if defined(__METALRT_MULTILEVEL__)
  uint64_t self_instance_hash;
#endif
};

struct MetalRTIntersectionLocalPayload_single_hit {
  int self_prim;
#if defined(__METALRT_MOTION__)
  int self_object;
#endif
#if defined(__METALRT_MULTILEVEL__)
  uint64_t target_instance_hash;
#endif
};

struct MetalRTIntersectionLocalGroupPayload {
  int self_prim;
  int self_object;
  int group_geom_offset;
};

struct MetalRTLocalHit {
  uint prim;
  float t, u, v;
};

/* Payload for the local intersection queries.
 * It embeds a subset of storage that is typically found in the LocalIntersection. This is because
 * it is not possible to store a pointer to the actual LocalIntersection in the payload. So some
 * data is duplicated into the payload and then copied back to the LocalIntersection. */
struct MetalRTIntersectionLocalPayload {
  int self_prim;
#if defined(__METALRT_MOTION__)
  int self_object;
#endif
#if defined(__METALRT_MULTILEVEL__)
  uint64_t target_instance_hash;
#endif

  uint lcg_state;
  MetalRTLocalHit hits[LOCAL_MAX_HITS];
  int max_hits;
  int num_hits;
  bool has_lcg_state;
};

struct MetalRTIntersectionShadowPayload {
  RaySelfPrimitives self;
  uint visibility;
};

#ifdef __HAIR__
ccl_device_forceinline bool curve_ribbon_accept(KernelGlobals kg,
                                                const float u,
                                                float t,
                                                const ccl_private Ray *ray,
                                                const int object,
                                                const int prim,
                                                const int type)
{
  KernelCurve kcurve = kernel_data_fetch(curves, prim);

  int k0 = kcurve.first_key + PRIMITIVE_UNPACK_SEGMENT(type);
  int k1 = k0 + 1;
  int ka = max(k0 - 1, kcurve.first_key);
  int kb = min(k1 + 1, kcurve.first_key + kcurve.num_keys - 1);

  /* We can ignore motion blur here because we don't need the positions, and it doesn't affect the
   * radius. */
  const int position_offset = kernel_data_fetch(objects, object).position_offset;
  float radius[4];
  radius[0] = kernel_data_fetch(curve_keys, position_offset + ka).w;
  radius[1] = kernel_data_fetch(curve_keys, position_offset + k0).w;
  radius[2] = kernel_data_fetch(curve_keys, position_offset + k1).w;
  radius[3] = kernel_data_fetch(curve_keys, position_offset + kb).w;
  const float r = metal::catmull_rom(u, radius[0], radius[1], radius[2], radius[3]);

  /* MPJ TODO: Can we ignore motion and/or object transforms here? Depends on scaling? */
  float3 ray_P = ray->P;
  float3 ray_D = ray->D;
  if (!(kernel_data_fetch(object_flag, object) & SD_OBJECT_TRANSFORM_APPLIED)) {
    float3 idir;
#  if defined(__METALRT_MOTION__)
    bvh_instance_motion_push(nullptr, object, ray, &ray_P, &ray_D, &idir);
#  else
    bvh_instance_push(nullptr, object, ray, &ray_P, &ray_D, &idir);
#  endif
  }

  /* ignore self intersections */
  const float avoidance_factor = 2.0f;
  return t * len(ray_D) > avoidance_factor * r;
}

ccl_device_forceinline float curve_ribbon_v(KernelGlobals kg,
                                            const float u,
                                            float t,
                                            const ccl_private Ray *ray,
                                            const int object,
                                            const int prim,
                                            const int type)
{
#  if defined(__METALRT_MOTION__)
  float time = ray->time;
#  else
  float time = 0.0f;
#  endif

  const bool is_motion = (type & PRIMITIVE_MOTION);

  KernelCurve kcurve = kernel_data_fetch(curves, prim);

  int k0 = kcurve.first_key + PRIMITIVE_UNPACK_SEGMENT(type);
  int k1 = k0 + 1;
  int ka = max(k0 - 1, kcurve.first_key);
  int kb = min(k1 + 1, kcurve.first_key + kcurve.num_keys - 1);

  float4 curve[4];
  if (!is_motion) {
    const int position_offset = kernel_data_fetch(objects, object).position_offset;
    curve[0] = kernel_data_fetch(curve_keys, position_offset + ka);
    curve[1] = kernel_data_fetch(curve_keys, position_offset + k0);
    curve[2] = kernel_data_fetch(curve_keys, position_offset + k1);
    curve[3] = kernel_data_fetch(curve_keys, position_offset + kb);
  }
  else {
    motion_curve_keys(kg, object, time, ka, k0, k1, kb, curve);
  }

  float3 ray_P = ray->P;
  float3 ray_D = ray->D;
  if (!(kernel_data_fetch(object_flag, object) & SD_OBJECT_TRANSFORM_APPLIED)) {
    float3 idir;
#  if defined(__METALRT_MOTION__)
    bvh_instance_motion_push(nullptr, object, ray, &ray_P, &ray_D, &idir);
#  else
    bvh_instance_push(nullptr, object, ray, &ray_P, &ray_D, &idir);
#  endif
  }

  const float4 P_curve4 = metal::catmull_rom(u, curve[0], curve[1], curve[2], curve[3]);
  const float r_curve = P_curve4.w;

  float3 P = ray_P + ray_D * t;
  const float3 P_curve = make_float3(P_curve4);

  const float4 dPdu4 = metal::catmull_rom_derivative(u, curve[0], curve[1], curve[2], curve[3]);
  const float3 dPdu = make_float3(dPdu4);

  const float3 tangent = normalize(dPdu);
  const float3 bitangent = normalize(cross(tangent, -ray_D));

  float v = dot(P - P_curve, bitangent) / r_curve;
  return clamp(v, -1.0, 1.0f);
}
#endif /* __HAIR__ */

/* Scene intersection. */

#if defined(__METALRT_MULTILEVEL__)
/* Must match src/device/metal/bvh_policy.h. */
static constant constexpr uint METALRT_MULTILEVEL_USER_ID_FLAG = (1u << 31);
static constant constexpr uint METALRT_MULTILEVEL_WRAPPER_FLAG = (1u << 30);
static constant constexpr uint METALRT_MULTILEVEL_ENTRY_ID_MASK = 0xFFFFu;

template<typename T, size_t N>
static ccl_device_inline uint metalrt_array_size(const thread T (&)[N])
{
  return uint(N);
}

template<typename T>
static ccl_device_inline uint metalrt_array_size(const thread T &arr)
{
  return uint(arr.size());
}

/* Decode a MetalRT hit (from either intersection_result's fixed arrays or an
 * [[intersection]] function's metal::array_ref<const uint>) into leaf object,
 * legacy packed instance index, primitive offset, and MultilevelInstancePath.
 * Unused 16-bit half-words in ml_path.inst_entries remain zeroed for
 * cross-backend multilevel_instance_hash() parity. */
template<typename InstIDArray, typename UserIDArray>
ccl_device_inline bool metalrt_resolve_hit(const uint instance_count,
                                           const thread InstIDArray &inst_ids,
                                           const thread UserIDArray &user_ids,
                                           ccl_private int *out_object,
                                           ccl_private int *out_instance,
                                           ccl_private uint *out_prim_offset,
                                           ccl_private MultilevelInstancePath *out_ml_path) const
{
  *out_ml_path = multilevel_instance_path_none();
  *out_instance = OBJECT_NONE;

  const uint inst_id_len = metalrt_array_size(inst_ids);
  const uint user_id_len = metalrt_array_size(user_ids);
  if (instance_count == 0u || user_id_len != inst_id_len || instance_count > inst_id_len) {
    *out_object = OBJECT_NONE;
    *out_prim_offset = 0u;
    return false;
  }

  const uint uid0 = user_ids[0];
  if ((uid0 & METALRT_MULTILEVEL_USER_ID_FLAG) == 0u) {
    const uint inst0 = inst_ids[0];
    int object = int(inst0);
    uint prim_offset = uid0;
    const uint packed_offset = kernel_data.packed_tlas_offset;
    if (packed_offset != 0u && inst0 >= packed_offset) {
      object = int(uid0);
      *out_instance = int((inst0 - packed_offset) -
                          kernel_data_fetch(objects, object).instance_offset);
      prim_offset = kernel_data_fetch(object_prim_offset, object);
    }
    *out_object = object;
    *out_prim_offset = prim_offset;
    return false;
  }

  /* Walk outermost (0) to innermost (instance_count - 1); skip transparent
   * identity root wrappers (bits 31 and 30 both set). */
  constexpr uint kWrapperMask = METALRT_MULTILEVEL_USER_ID_FLAG | METALRT_MULTILEVEL_WRAPPER_FLAG;
  MultilevelInstancePath ml_path = multilevel_instance_path_none();
  uint out_level = 0u;
  int leaf_object = OBJECT_NONE;
  const uint max_lvl = min(instance_count, uint(METALRT_MAX_LEVELS - 1));

  for (uint lvl = 0u; lvl < max_lvl; ++lvl) {
    const uint uid = user_ids[lvl];
    if ((uid & kWrapperMask) == kWrapperMask) {
      continue;
    }
    if ((uid & METALRT_MULTILEVEL_USER_ID_FLAG) == 0u || out_level >= 4u) {
      leaf_object = OBJECT_NONE;
      break;
    }
    const uint entry_id = uid & METALRT_MULTILEVEL_ENTRY_ID_MASK;
    const KernelInstanceEntry entry = kernel_data_fetch(instance_entries, entry_id);
    if (inst_ids[lvl] < entry.ias_instance_base) {
      leaf_object = OBJECT_NONE;
      break;
    }
    const uint local_idx = inst_ids[lvl] - entry.ias_instance_base;
    ml_path.inst_entries = multilevel_pack_entry_id(ml_path.inst_entries, out_level, entry_id);
    ml_path.inst_idx = multilevel_set_inst_idx(ml_path.inst_idx, out_level, local_idx);
    leaf_object = entry.leaf_object_index;
    ++out_level;
  }

  if (leaf_object == OBJECT_NONE || out_level == 0u) {
    *out_object = OBJECT_NONE;
    *out_prim_offset = 0u;
    return false;
  }

  *out_object = leaf_object;
  *out_prim_offset = kernel_data_fetch(object_prim_offset, leaf_object);
  *out_ml_path = ml_path;
  return true;
}
#endif

ccl_device_intersect bool scene_intersect(
    KernelGlobals kg,
    const ccl_private Ray *ray,
    const uint visibility,
    ccl_private Intersection *isect,
    ccl_private MultilevelInstancePath *out_ml_path = nullptr)
{
  if (out_ml_path != nullptr) {
    *out_ml_path = multilevel_instance_path_none();
  }

  metal::raytracing::ray r(ray->P, ray->D, ray->tmin, ray->tmax);
  metalrt_intersector_type metalrt_intersect;
  metalrt_intersect.force_opacity(metal::raytracing::forced_opacity::non_opaque);
  metalrt_intersect.assume_geometry_type(
      metal::raytracing::geometry_type::triangle |
      (kernel_data.bvh.have_curves ? metal::raytracing::geometry_type::curve :
                                     metal::raytracing::geometry_type::none) |
      (kernel_data.bvh.have_points ? metal::raytracing::geometry_type::bounding_box :
                                     metal::raytracing::geometry_type::none));

  typename metalrt_intersector_type::result_type intersection;

  MetalRTIntersectionPayload payload;
  payload.self_prim = ray->self.prim;
  payload.self_object = ray->self.object;
  payload.visibility = visibility;
#if defined(__METALRT_MULTILEVEL__)
  payload.self_instance_hash = ray->self.instance_hash;
#endif

  uint ray_mask = visibility & 0xFF;
  if (0 == ray_mask && (visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

#if defined(__METALRT_MOTION__)
  intersection = metalrt_intersect.intersect(r,
                                             metal_ancillaries->accel_struct,
                                             ray_mask,
                                             ray->time,
                                             metal_ancillaries->ift_default,
                                             payload);
#else
  intersection = metalrt_intersect.intersect(
      r, metal_ancillaries->accel_struct, ray_mask, metal_ancillaries->ift_default, payload);
#endif

  if (intersection.type == metal::raytracing::intersection_type::none) {
    isect->t = ray->tmax;
    isect->type = PRIMITIVE_NONE;

    return false;
  }

#if defined(__METALRT_MULTILEVEL__)
  int object = OBJECT_NONE;
  int instance = OBJECT_NONE;
  uint prim_offset = 0u;
  MultilevelInstancePath ml_path = multilevel_instance_path_none();
  metalrt_resolve_hit(intersection.instance_count,
                      intersection.instance_id,
                      intersection.user_instance_id,
                      &object,
                      &instance,
                      &prim_offset,
                      &ml_path);
  if (object == OBJECT_NONE) {
    isect->t = ray->tmax;
    isect->type = PRIMITIVE_NONE;
    return false;
  }
  if (out_ml_path != nullptr) {
    *out_ml_path = ml_path;
  }
#else
  int object = (int)intersection.instance_id;
  int instance = OBJECT_NONE;
  uint prim_offset = intersection.user_instance_id;
  const uint packed_offset = kernel_data.packed_tlas_offset;
  if (packed_offset != 0 && intersection.instance_id >= packed_offset) {
    object = (int)intersection.user_instance_id;
    instance = (int)((intersection.instance_id - packed_offset) -
                     kernel_data_fetch(objects, object).instance_offset);
    prim_offset = kernel_data_fetch(object_prim_offset, object);
  }
#endif

  isect->object = object;
  isect->instance = instance;
  isect->t = intersection.distance;
  if (intersection.type == metal::raytracing::intersection_type::triangle) {
    isect->prim = intersection.primitive_id + prim_offset;
    isect->type = kernel_data_fetch(objects, object).primitive_type;
    isect->u = intersection.triangle_barycentric_coord.x;
    isect->v = intersection.triangle_barycentric_coord.y;
  }
#ifdef __HAIR__
  else if (kernel_data.bvh.have_curves &&
           intersection.type == metal::raytracing::intersection_type::curve)
  {
    int prim = intersection.primitive_id + prim_offset;
    const KernelCurveSegment segment = kernel_data_fetch(curve_segments, prim);
    isect->prim = segment.prim;
    isect->type = segment.type;
    isect->u = intersection.curve_parameter;

    if ((segment.type & PRIMITIVE_CURVE) == PRIMITIVE_CURVE_RIBBON) {
      isect->v = curve_ribbon_v(kg,
                                intersection.curve_parameter,
                                intersection.distance,
                                ray,
                                object,
                                segment.prim,
                                segment.type);
    }
    else {
      isect->v = 0.0f;
    }
  }
#endif /* __HAIR__ */
#ifdef __POINTCLOUD__
  else if (kernel_data.bvh.have_points &&
           intersection.type == metal::raytracing::intersection_type::bounding_box)
  {
    isect->prim = intersection.primitive_id + prim_offset;
    isect->type = kernel_data_fetch(objects, object).primitive_type;
    isect->u = 0.0f;
    isect->v = 0.0f;
  }
#endif /* __POINTCLOUD__ */

  return true;
}

ccl_device_intersect bool scene_intersect_shadow(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 const uint visibility)
{
  metal::raytracing::ray r(ray->P, ray->D, ray->tmin, ray->tmax);
  metalrt_intersector_type metalrt_intersect;
  metalrt_intersect.force_opacity(metal::raytracing::forced_opacity::non_opaque);
  metalrt_intersect.assume_geometry_type(
      metal::raytracing::geometry_type::triangle |
      (kernel_data.bvh.have_curves ? metal::raytracing::geometry_type::curve :
                                     metal::raytracing::geometry_type::none) |
      (kernel_data.bvh.have_points ? metal::raytracing::geometry_type::bounding_box :
                                     metal::raytracing::geometry_type::none));

  typename metalrt_intersector_type::result_type intersection;

  metalrt_intersect.accept_any_intersection(true);

  MetalRTIntersectionShadowPayload payload;
  payload.self = ray->self;
  payload.visibility = visibility;

  uint ray_mask = visibility & 0xFF;
  if (0 == ray_mask && (visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

#if defined(__METALRT_MOTION__)
  intersection = metalrt_intersect.intersect(r,
                                             metal_ancillaries->accel_struct,
                                             ray_mask,
                                             ray->time,
                                             metal_ancillaries->ift_shadow,
                                             payload);
#else
  intersection = metalrt_intersect.intersect(
      r, metal_ancillaries->accel_struct, ray_mask, metal_ancillaries->ift_shadow, payload);
#endif
  return (intersection.type != metal::raytracing::intersection_type::none);
}

#ifdef __BVH_LOCAL__
template<bool single_hit = false>
ccl_device_intersect bool scene_intersect_local(
    KernelGlobals kg,
    const ccl_private Ray *ray,
    ccl_private LocalIntersection *local_isect,
    const int local_object,
    ccl_private uint *lcg_state,
    const int max_hits,
    const ccl_private Transform *ccl_restrict local_itfm = nullptr,
    const uint64_t target_instance_hash = 0ull)
{
  uint primitive_id_offset = kernel_data_fetch(object_prim_offset, local_object);

  metal::raytracing::ray r(ray->P, ray->D, ray->tmin, ray->tmax);

#  if defined(__METALRT_MOTION__)
  (void)local_itfm;
  metalrt_intersector_type metalrt_intersect;
  typename metalrt_intersector_type::result_type intersection;
#  else
  metalrt_blas_intersector_type metalrt_intersect;
  typename metalrt_blas_intersector_type::result_type intersection;

  if (!(kernel_data_fetch(object_flag, local_object) & SD_OBJECT_TRANSFORM_APPLIED)) {
    /* Transform the ray into object's local space. */
    const Transform itfm = (local_itfm != nullptr) ?
                               *local_itfm :
                               kernel_data_fetch(objects, local_object).itfm;
    r.origin = transform_point(&itfm, r.origin);
    r.direction = transform_direction(&itfm, r.direction);
  }
#  endif

  metalrt_intersect.assume_geometry_type(metal::raytracing::geometry_type::triangle);

  if (single_hit) {
    MetalRTIntersectionLocalPayload_single_hit payload;
    payload.self_prim = ray->self.prim - primitive_id_offset;
#  if defined(__METALRT_MULTILEVEL__)
    payload.target_instance_hash = target_instance_hash;
#  else
    (void)target_instance_hash;
#  endif

#  if defined(__METALRT_MOTION__)
    /* We can't skip over the top-level BVH in the motion blur case, so still need to do
     * the self-object check. */
    payload.self_object = local_object;
    metalrt_intersect.force_opacity(metal::raytracing::forced_opacity::non_opaque);
    intersection = metalrt_intersect.intersect(r,
                                               metal_ancillaries->accel_struct,
                                               ~0,
                                               ray->time,
                                               metal_ancillaries->ift_local_single_hit_mblur,
                                               payload);
#  else
    /* We only need custom intersection filtering (i.e. non_opaque) if we are performing a
     * self-primitive intersection check. */
    metalrt_intersect.force_opacity((ray->self.prim == PRIM_NONE) ?
                                        metal::raytracing::forced_opacity::opaque :
                                        metal::raytracing::forced_opacity::non_opaque);
    intersection = metalrt_intersect.intersect(
        r,
        metal_ancillaries->blas_accel_structs[local_object].blas,
        metal_ancillaries->ift_local_single_hit,
        payload);
#  endif

    if (intersection.type == metal::raytracing::intersection_type::none) {
      local_isect->num_hits = 0;
      return false;
    }

    uint prim = intersection.primitive_id + primitive_id_offset;
    int prim_type = kernel_data_fetch(objects, local_object).primitive_type;

    local_isect->num_hits = 1;
    local_isect->hits[0].prim = prim;
    local_isect->hits[0].type = prim_type;
    local_isect->hits[0].object = local_object;
    local_isect->hits[0].instance = OBJECT_NONE;
    local_isect->hits[0].u = intersection.triangle_barycentric_coord.x;
    local_isect->hits[0].v = intersection.triangle_barycentric_coord.y;
    local_isect->hits[0].t = intersection.distance;

    const int position_offset = kernel_data_fetch(objects, local_object).position_offset;
    const packed_uint3 tri_vindex = kernel_data_fetch(tri_vindex, prim);
    const float3 tri_a = float3(kernel_data_fetch(tri_verts, position_offset + tri_vindex.x));
    const float3 tri_b = float3(kernel_data_fetch(tri_verts, position_offset + tri_vindex.y));
    const float3 tri_c = float3(kernel_data_fetch(tri_verts, position_offset + tri_vindex.z));
    local_isect->Ng[0] = normalize(cross(tri_b - tri_a, tri_c - tri_a));
    return true;
  }
  else {
    MetalRTIntersectionLocalPayload payload;
    payload.self_prim = ray->self.prim - primitive_id_offset;
#  if defined(__METALRT_MULTILEVEL__)
    payload.target_instance_hash = target_instance_hash;
#  else
    (void)target_instance_hash;
#  endif
    payload.max_hits = max_hits;
    payload.num_hits = 0;
    if (lcg_state) {
      payload.has_lcg_state = true;
      payload.lcg_state = *lcg_state;
    }
    else {
      payload.has_lcg_state = false;
    }

    metalrt_intersect.force_opacity(metal::raytracing::forced_opacity::non_opaque);

#  if defined(__METALRT_MOTION__)
    /* We can't skip over the top-level BVH in the motion blur case, so still need to do
     * the self-object check. */
    payload.self_object = local_object;
    intersection = metalrt_intersect.intersect(r,
                                               metal_ancillaries->accel_struct,
                                               ~0,
                                               ray->time,
                                               metal_ancillaries->ift_local_mblur,
                                               payload);
#  else
    intersection = metalrt_intersect.intersect(
        r,
        metal_ancillaries->blas_accel_structs[local_object].blas,
        metal_ancillaries->ift_local,
        payload);
#  endif

    if (max_hits == 0) {
      /* Special case for when no hit information is requested, just report that something was hit
       */
      return (intersection.type != metal::raytracing::intersection_type::none);
    }

    if (lcg_state) {
      *lcg_state = payload.lcg_state;
    }

    const int num_hits = payload.num_hits;
    if (local_isect) {

      /* Record geometric normal */
      int prim_type = kernel_data_fetch(objects, local_object).primitive_type;

      /* Number of hits counted can be higher than recorded due to reservoir sampling. */
      local_isect->num_hits = num_hits;
      const int num_recorded_hits = min(payload.num_hits, max_hits);
      for (int hit = 0; hit < num_recorded_hits; hit++) {
        const uint prim = payload.hits[hit].prim + primitive_id_offset;
        local_isect->hits[hit].prim = prim;
        local_isect->hits[hit].t = payload.hits[hit].t;
        local_isect->hits[hit].u = payload.hits[hit].u;
        local_isect->hits[hit].v = payload.hits[hit].v;
        local_isect->hits[hit].object = local_object;
        local_isect->hits[hit].instance = OBJECT_NONE;
        local_isect->hits[hit].type = prim_type;

        const int position_offset = kernel_data_fetch(objects, local_object).position_offset;
        const packed_uint3 tri_vindex = kernel_data_fetch(tri_vindex, prim);
        const float3 tri_a = float3(kernel_data_fetch(tri_verts, position_offset + tri_vindex.x));
        const float3 tri_b = float3(kernel_data_fetch(tri_verts, position_offset + tri_vindex.y));
        const float3 tri_c = float3(kernel_data_fetch(tri_verts, position_offset + tri_vindex.z));
        local_isect->Ng[hit] = normalize(cross(tri_b - tri_a, tri_c - tri_a));
      }
    }
    return num_hits > 0;
  }
}

/* Unified single-hit SSS intersection on MetalRT:
 * When have_sss_groups == 0 (compile-time Metal function constant), delegates directly to the
 * original single-object BLAS path.
 * When have_sss_groups == 1 (non-motion), BOTH ungrouped objects (group_index == 0) and grouped
 * multi-object SSS groups (group_index > 0) share ONE single 1-level metalrt_blas_intersector_type
 * intersect() call site — eliminating 2-level TLAS indirection and keeping peak GPU occupancy. */
ccl_device_intersect bool scene_intersect_local_group(
    KernelGlobals kg,
    const ccl_private Ray *ray,
    ccl_private LocalIntersection *local_isect,
    const int local_object,
    const int group_index,
    const ccl_private Transform *ccl_restrict local_itfm = nullptr,
    const uint64_t target_instance_hash = 0ull)
{
  local_isect->num_hits = 0;

  if (!intersection_ray_valid(ray)) {
    return false;
  }

#  if defined(__METALRT_MOTION__)
  if (group_index <= 0) {
    return scene_intersect_local<true>(
        kg, ray, local_isect, local_object, nullptr, 1, local_itfm, target_instance_hash);
  }
  metal::raytracing::ray r(ray->P, ray->D, ray->tmin, ray->tmax);
  metalrt_intersector_type metalrt_intersect;
  typename metalrt_intersector_type::result_type intersection;
  metalrt_intersect.assume_geometry_type(metal::raytracing::geometry_type::triangle);
  metalrt_intersect.force_opacity((ray->self.prim == PRIM_NONE) ?
                                      metal::raytracing::forced_opacity::opaque :
                                      metal::raytracing::forced_opacity::non_opaque);
  MetalRTIntersectionLocalGroupPayload payload;
  payload.self_prim = ray->self.prim;
  payload.self_object = ray->self.object;
  payload.group_geom_offset = 0;
  intersection = metalrt_intersect.intersect(
      r,
      metal_ancillaries->sss_group_tlas_structs[group_index - 1].tlas,
      0xFF,
      ray->time,
      metal_ancillaries->ift_local_group_single_hit,
      payload);
  if (intersection.type == metal::raytracing::intersection_type::none) {
    return false;
  }
#    if defined(__METALRT_MULTILEVEL__)
  const int hit_object = int(intersection.user_instance_id[0]);
#    else
  const int hit_object = int(intersection.user_instance_id);
#    endif
  const uint prim_offset = kernel_data_fetch(object_prim_offset, hit_object);
  const uint prim = intersection.primitive_id + prim_offset;
  local_isect->num_hits = 1;
  local_isect->hits[0].prim = prim;
  local_isect->hits[0].type = kernel_data_fetch(objects, hit_object).primitive_type;
  local_isect->hits[0].object = hit_object;
  local_isect->hits[0].instance = OBJECT_NONE;
  local_isect->hits[0].u = intersection.triangle_barycentric_coord.x;
  local_isect->hits[0].v = intersection.triangle_barycentric_coord.y;
  local_isect->hits[0].t = intersection.distance;
  return true;
#  else
  metal::raytracing::ray r(ray->P, ray->D, ray->tmin, ray->tmax);
  metalrt_blas_intersector_type metalrt_intersect;
  typename metalrt_blas_intersector_type::result_type intersection;

  metalrt_intersect.assume_geometry_type(metal::raytracing::geometry_type::triangle);
  metalrt_intersect.force_opacity((ray->self.prim == PRIM_NONE) ?
                                      metal::raytracing::forced_opacity::opaque :
                                      metal::raytracing::forced_opacity::non_opaque);

  const bool is_grouped = (group_index > 0);
  int group_geom_offset = -1;
  MetalRTIntersectionLocalGroupPayload payload;
  metalrt_blas_as_type target_blas;

  if (is_grouped) {
    group_geom_offset = kernel_data_fetch(sss_group_geom_offset, group_index - 1);
    payload.self_prim = ray->self.prim;
    payload.self_object = ray->self.object;
    payload.group_geom_offset = group_geom_offset;
    target_blas = metal_ancillaries->sss_group_tlas_structs[group_index - 1].blas;
  }
  else {
    (void)target_instance_hash;
    const uint prim_id_offset = kernel_data_fetch(object_prim_offset, local_object);
    if (!(kernel_data_fetch(object_flag, local_object) & SD_OBJECT_TRANSFORM_APPLIED)) {
      const Transform itfm = (local_itfm != nullptr) ?
                                 *local_itfm :
                                 kernel_data_fetch(objects, local_object).itfm;
      r.origin = transform_point(&itfm, r.origin);
      r.direction = transform_direction(&itfm, r.direction);
    }
    payload.self_prim = ray->self.prim - int(prim_id_offset);
    payload.self_object = local_object;
    payload.group_geom_offset = -1;
    target_blas = metal_ancillaries->blas_accel_structs[local_object].blas;
  }

  /* Single unified 1-level hardware BLAS intersector call site for both grouped & ungrouped SSS. */
  intersection = metalrt_intersect.intersect(
      r, target_blas, metal_ancillaries->ift_local_group_single_hit, payload);

  if (intersection.type == metal::raytracing::intersection_type::none) {
    return false;
  }

  const int hit_object = is_grouped ?
                             kernel_data_fetch(sss_group_geom_object,
                                               group_geom_offset + int(intersection.geometry_id)) :
                             local_object;
  const uint prim_offset = kernel_data_fetch(object_prim_offset, hit_object);
  const uint prim = intersection.primitive_id + prim_offset;

  local_isect->num_hits = 1;
  local_isect->hits[0].prim = prim;
  local_isect->hits[0].type = kernel_data_fetch(objects, hit_object).primitive_type;
  local_isect->hits[0].object = hit_object;
  local_isect->hits[0].instance = OBJECT_NONE;
  local_isect->hits[0].u = intersection.triangle_barycentric_coord.x;
  local_isect->hits[0].v = intersection.triangle_barycentric_coord.y;
  local_isect->hits[0].t = intersection.distance;
  return true;
#  endif
}
#endif

#ifdef __TRANSPARENT_SHADOWS__
ccl_device_intersect void scene_intersect_shadow_all_metalrt(
    const ccl_private Ray *ray, ccl_private BVHShadowAllPayload &ccl_restrict payload)
{
  metal::raytracing::ray r(ray->P, ray->D, ray->tmin, ray->tmax);
  metalrt_intersector_type metalrt_intersect;
  metalrt_intersect.force_opacity(metal::raytracing::forced_opacity::non_opaque);
  metalrt_intersect.assume_geometry_type(
      metal::raytracing::geometry_type::triangle |
      (kernel_data.bvh.have_curves ? metal::raytracing::geometry_type::curve :
                                     metal::raytracing::geometry_type::none) |
      (kernel_data.bvh.have_points ? metal::raytracing::geometry_type::bounding_box :
                                     metal::raytracing::geometry_type::none));

  uint ray_mask = payload.base.ray_visibility & 0xFF;
  if (0 == ray_mask && (payload.base.ray_visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

  typename metalrt_intersector_type::result_type intersection;

#  if defined(__METALRT_MOTION__)
  intersection = metalrt_intersect.intersect(r,
                                             metal_ancillaries->accel_struct,
                                             ray_mask,
                                             ray->time,
                                             metal_ancillaries->ift_shadow_all,
                                             payload);
#  else
  intersection = metalrt_intersect.intersect(
      r, metal_ancillaries->accel_struct, ray_mask, metal_ancillaries->ift_shadow_all, payload);
#  endif

  (void)intersection;
}
#endif

#ifdef __VOLUME__
ccl_device_intersect bool scene_intersect_volume(KernelGlobals kg,
                                                 const ccl_private Ray *ray,
                                                 ccl_private Intersection *isect,
                                                 const uint visibility)
{
  metal::raytracing::ray r(ray->P, ray->D, ray->tmin, ray->tmax);
  metalrt_intersector_type metalrt_intersect;
  metalrt_intersect.force_opacity(metal::raytracing::forced_opacity::non_opaque);
  metalrt_intersect.set_geometry_cull_mode(metal::raytracing::geometry_cull_mode::bounding_box |
                                           metal::raytracing::geometry_cull_mode::curve);
  metalrt_intersect.assume_geometry_type(
      metal::raytracing::geometry_type::triangle |
      (kernel_data.bvh.have_curves ? metal::raytracing::geometry_type::curve :
                                     metal::raytracing::geometry_type::none) |
      (kernel_data.bvh.have_points ? metal::raytracing::geometry_type::bounding_box :
                                     metal::raytracing::geometry_type::none));

  MetalRTIntersectionShadowPayload payload;
  payload.self = ray->self;
  payload.visibility = visibility;

  uint ray_mask = visibility & 0xFF;
  if (0 == ray_mask && (visibility & ~0xFF) != 0) {
    ray_mask = 0xFF;
  }

  typename metalrt_intersector_type::result_type intersection;

#  if defined(__METALRT_MOTION__)
  intersection = metalrt_intersect.intersect(r,
                                             metal_ancillaries->accel_struct,
                                             ray_mask,
                                             ray->time,
                                             metal_ancillaries->ift_volume,
                                             payload);
#  else
  intersection = metalrt_intersect.intersect(
      r, metal_ancillaries->accel_struct, ray_mask, metal_ancillaries->ift_volume, payload);
#  endif

  if (intersection.type == metal::raytracing::intersection_type::triangle) {
#  if defined(__METALRT_MULTILEVEL__)
    int object = OBJECT_NONE;
    int instance = OBJECT_NONE;
    uint prim_offset = 0u;
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    metalrt_resolve_hit(intersection.instance_count,
                        intersection.instance_id,
                        intersection.user_instance_id,
                        &object,
                        &instance,
                        &prim_offset,
                        &ml_path);
    if (object == OBJECT_NONE) {
      return false;
    }
#  else
    int object = (int)intersection.instance_id;
    uint prim_offset = intersection.user_instance_id;
    const uint packed_offset = kernel_data.packed_tlas_offset;
    if (packed_offset != 0 && intersection.instance_id >= packed_offset) {
      object = (int)intersection.user_instance_id;
      prim_offset = kernel_data_fetch(object_prim_offset, object);
    }
#  endif
    isect->prim = intersection.primitive_id + prim_offset;
    isect->type = kernel_data_fetch(objects, object).primitive_type;
    isect->u = intersection.triangle_barycentric_coord.x;
    isect->v = intersection.triangle_barycentric_coord.y;
    isect->object = object;
    isect->instance = OBJECT_NONE;
    isect->t = intersection.distance;
    return true;
  }
  return false;
}
#endif

CCL_NAMESPACE_END
