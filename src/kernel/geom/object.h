/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Object Primitive
 *
 * All mesh and curve primitives are part of an object. The same mesh and curves
 * may be instanced multiple times by different objects.
 *
 * If the mesh is not instanced multiple times, the object will not be explicitly
 * stored as a primitive in the BVH, rather the bare triangles are curved are
 * directly primitives in the BVH with world space locations applied, and the object
 * ID is looked up afterwards. */

#pragma once

#include "kernel/globals.h"
#include "kernel/types.h"
#include "util/hash.h"

CCL_NAMESPACE_BEGIN

/* Object attributes, for now a fixed size and contents */

enum ObjectTransform {
  OBJECT_TRANSFORM = 0,
  OBJECT_INVERSE_TRANSFORM = 1,
};

enum ObjectVectorTransform { OBJECT_PASS_MOTION_PRE = 0, OBJECT_PASS_MOTION_POST = 1 };

/* Object to world space transformation */

ccl_device_inline Transform object_fetch_transform(KernelGlobals kg,
                                                   const int object,
                                                   enum ObjectTransform type)
{
  if (type == OBJECT_INVERSE_TRANSFORM) {
    return kernel_data_fetch(objects, object).itfm;
  }
  return kernel_data_fetch(objects, object).tfm;
}

/* Atelier packed instances (docs/cycles-instancing.md): shading on a hit
 * from a packed prototype object must use the hit instance's transform,
 * fetched from the flat per-instance arrays. Non-packed hits carry
 * OBJECT_NONE in sd->instance and take the regular per-object path. */
ccl_device_inline Transform object_fetch_transform_sd(KernelGlobals kg,
                                                     const ccl_private ShaderData *sd,
                                                     enum ObjectTransform type)
{
  if (sd->instance != OBJECT_NONE) {
    const uint offset = kernel_data_fetch(objects, sd->object).instance_offset +
                        (uint)sd->instance;
    if (type == OBJECT_INVERSE_TRANSFORM) {
      return kernel_data_fetch(instance_itfm, offset);
    }
    return kernel_data_fetch(instance_tfm, offset);
  }
  return object_fetch_transform(kg, sd->object, type);
}

/* Object to world space transformation for motion vectors */

ccl_device_inline Transform object_fetch_motion_pass_transform(KernelGlobals kg,
                                                               const int object,
                                                               enum ObjectVectorTransform type)
{
  const int offset = object * OBJECT_MOTION_PASS_SIZE + (int)type;
  return kernel_data_fetch(object_motion_pass, offset);
}

/* Motion blurred object transformations */

#ifdef __OBJECT_MOTION__
ccl_device_inline Transform object_fetch_transform_motion(KernelGlobals kg,
                                                          const int object,
                                                          const float time)
{
  const uint motion_offset = kernel_data_fetch(objects, object).motion_offset;
  const ccl_global DecomposedTransform *motion = &kernel_data_fetch(object_motion, motion_offset);
  const int num_steps = kernel_data_fetch(objects, object).num_tfm_steps;

  Transform tfm;
  transform_motion_array_interpolate(&tfm, motion, num_steps, time);

  return tfm;
}
#endif /* __OBJECT_MOTION__ */

ccl_device_inline Transform object_fetch_transform_motion_test(KernelGlobals kg,
                                                               const int object,
                                                               const float time,
                                                               ccl_private Transform *itfm)
{
#ifdef __OBJECT_MOTION__
  const uint object_flag = kernel_data_fetch(object_flag, object);
  if (object_flag & SD_OBJECT_MOTION) {
    /* if we do motion blur */
    Transform tfm = object_fetch_transform_motion(kg, object, time);

    if (itfm) {
      *itfm = transform_inverse(tfm);
    }

    return tfm;
  }

#endif /* __OBJECT_MOTION__ */

  Transform tfm = object_fetch_transform(kg, object, OBJECT_TRANSFORM);
  if (itfm) {
    *itfm = object_fetch_transform(kg, object, OBJECT_INVERSE_TRANSFORM);
  }

  return tfm;
}

/* Multi-level instance transform composition. */

ccl_device_inline Transform multilevel_transform_identity()
{
  return make_transform(1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f);
}

ccl_device_inline Transform multilevel_transform_mul(const Transform a, const Transform b)
{
  const float4 c_x = make_float4(b.x.x, b.y.x, b.z.x, 0.0f);
  const float4 c_y = make_float4(b.x.y, b.y.y, b.z.y, 0.0f);
  const float4 c_z = make_float4(b.x.z, b.y.z, b.z.z, 0.0f);
  const float4 c_w = make_float4(b.x.w, b.y.w, b.z.w, 1.0f);

  Transform t;
  t.x = make_float4(dot(a.x, c_x), dot(a.x, c_y), dot(a.x, c_z), dot(a.x, c_w));
  t.y = make_float4(dot(a.y, c_x), dot(a.y, c_y), dot(a.y, c_z), dot(a.y, c_w));
  t.z = make_float4(dot(a.z, c_x), dot(a.z, c_y), dot(a.z, c_z), dot(a.z, c_w));
  return t;
}

ccl_device_inline bool multilevel_transform_negative_scale(const Transform tfm)
{
  const float3 c0 = make_float3(tfm.x.x, tfm.y.x, tfm.z.x);
  const float3 c1 = make_float3(tfm.x.y, tfm.y.y, tfm.z.y);
  const float3 c2 = make_float3(tfm.x.z, tfm.y.z, tfm.z.z);
  return (dot(cross(c0, c1), c2) < 0.0f);
}

ccl_device_inline Transform multilevel_fetch_entry_transform(KernelGlobals kg,
                                                             const KernelInstanceEntry entry,
                                                             const uint local_idx,
                                                             const float time)
{
  if (entry.num_motion_steps > 1u) {
    const uint steps = uint(entry.num_motion_steps);
    const ccl_global DecomposedTransform *motion = &kernel_data_fetch(
        instance_motion, entry.tfm_offset + local_idx * steps);
    Transform tfm;
    transform_motion_array_interpolate(&tfm, motion, int(steps), time);
    return tfm;
  }
  return kernel_data_fetch(instance_tfm, entry.tfm_offset + local_idx);
}

ccl_device_inline void multilevel_compose_object_transform(KernelGlobals kg,
                                                           const int object,
                                                           const uint2 inst_entries,
                                                           const uint4 inst_idx,
                                                           const float time,
                                                           ccl_private Transform *out_tfm,
                                                           ccl_private Transform *out_itfm)
{
  Transform tfm = multilevel_transform_identity();
  for (uint level = 0u; level < 4u; ++level) {
    const uint local_idx = multilevel_get_inst_idx(inst_idx, level);
    if (local_idx == INSTANCE_LEVEL_NONE) {
      break;
    }
    const uint entry_id = multilevel_unpack_entry_id(inst_entries, level);
    const KernelInstanceEntry entry = kernel_data_fetch(instance_entries, entry_id);
    tfm = multilevel_transform_mul(tfm, multilevel_fetch_entry_transform(kg, entry, local_idx, time));
  }
  if (object != OBJECT_NONE) {
    const uint leaf_flag = kernel_data_fetch(object_flag, object);
#ifdef __OBJECT_MOTION__
    if (leaf_flag & SD_OBJECT_MOTION) {
      tfm = multilevel_transform_mul(tfm, object_fetch_transform_motion(kg, object, time));
    }
    else
#endif
        if (!(leaf_flag & SD_OBJECT_TRANSFORM_APPLIED))
    {
      tfm = multilevel_transform_mul(tfm, object_fetch_transform(kg, object, OBJECT_TRANSFORM));
    }
  }
  *out_tfm = tfm;
  if (out_itfm) {
    *out_itfm = transform_inverse(tfm);
  }
}

ccl_device_inline void shader_setup_object_transforms(KernelGlobals kg,
                                                      ccl_private ShaderData *ccl_restrict sd,
                                                      const float time)
{
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING) &&
      sd->inst_idx.x != INSTANCE_LEVEL_NONE)
  {
    multilevel_compose_object_transform(kg,
                                        sd->object,
                                        sd->inst_entries,
                                        sd->inst_idx,
                                        time,
                                        &sd->ob_tfm_motion,
                                        &sd->ob_itfm_motion);
    sd->object_flag |= SD_OBJECT_MULTILEVEL_TRANSFORM;
    if (multilevel_transform_negative_scale(sd->ob_tfm_motion)) {
      sd->object_flag |= SD_OBJECT_NEGATIVE_SCALE;
    }
    else {
      sd->object_flag &= ~SD_OBJECT_NEGATIVE_SCALE;
    }
    return;
  }

  sd->object_flag &= ~SD_OBJECT_MULTILEVEL_TRANSFORM;
#ifdef __OBJECT_MOTION__
  if (sd->object_flag & SD_OBJECT_MOTION) {
    sd->ob_tfm_motion = object_fetch_transform_motion(kg, sd->object, time);
    sd->ob_itfm_motion = transform_inverse(sd->ob_tfm_motion);
  }
#endif
}

ccl_device_inline Transform object_fetch_motion_pass_transform_sd(
    KernelGlobals kg, const ccl_private ShaderData *sd, enum ObjectVectorTransform type)
{
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING) &&
      sd->inst_idx.x != INSTANCE_LEVEL_NONE)
  {
    Transform tfm = multilevel_transform_identity();
    const uint step_offset = (type == OBJECT_PASS_MOTION_POST) ? 1u : 0u;
    for (uint level = 0u; level < 4u; ++level) {
      const uint local_idx = multilevel_get_inst_idx(sd->inst_idx, level);
      if (local_idx == INSTANCE_LEVEL_NONE) {
        break;
      }
      const uint entry_id = multilevel_unpack_entry_id(sd->inst_entries, level);
      const KernelInstanceEntry entry = kernel_data_fetch(instance_entries, entry_id);
      if (entry.motion_pass_offset != 0xFFFFFFFFu) {
        tfm = multilevel_transform_mul(
            tfm,
            kernel_data_fetch(instance_motion_pass,
                              entry.motion_pass_offset + local_idx * 2u + step_offset));
      }
      else if (entry.num_motion_steps > 1u) {
        const float t = (type == OBJECT_PASS_MOTION_POST) ? 1.0f : 0.0f;
        tfm = multilevel_transform_mul(tfm,
                                       multilevel_fetch_entry_transform(kg, entry, local_idx, t));
      }
      else {
        tfm = multilevel_transform_mul(tfm,
                                       kernel_data_fetch(instance_tfm, entry.tfm_offset + local_idx));
      }
    }
    if (sd->object != OBJECT_NONE) {
      const uint leaf_flag = kernel_data_fetch(object_flag, sd->object);
#ifdef __OBJECT_MOTION__
      if (leaf_flag & SD_OBJECT_MOTION) {
        /* Scene::MOTION_BLUR sets SD_OBJECT_MOTION and leaves object_motion_pass unallocated;
         * interpolate object_motion directly at shutter open/close. */
        const float t = (type == OBJECT_PASS_MOTION_POST) ? 1.0f : 0.0f;
        tfm = multilevel_transform_mul(tfm, object_fetch_transform_motion(kg, sd->object, t));
      }
      else
#endif
          if (leaf_flag & SD_OBJECT_HAS_VERTEX_MOTION)
      {
        /* Scene::MOTION_PASS stores T_leaf(0) / T_leaf(1) directly for deforming leaves. */
        tfm = multilevel_transform_mul(tfm,
                                       object_fetch_motion_pass_transform(kg, sd->object, type));
      }
      else if (!(leaf_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
        /* Scene::MOTION_PASS stores T_leaf(t) * inv(T_leaf(0.5)) (object.cpp:723) or identity
         * when static (object.cpp:728); right-multiplying T_leaf(0.5) recovers T_leaf(t). */
        tfm = multilevel_transform_mul(
            multilevel_transform_mul(tfm,
                                     object_fetch_motion_pass_transform(kg, sd->object, type)),
            object_fetch_transform(kg, sd->object, OBJECT_TRANSFORM));
      }
      else {
        tfm = multilevel_transform_mul(tfm,
                                       object_fetch_motion_pass_transform(kg, sd->object, type));
      }
    }
    return tfm;
  }
  return object_fetch_motion_pass_transform(kg, sd->object, type);
}

/* Get transform matrix for shading point. */

ccl_device_inline Transform object_get_transform(KernelGlobals kg,
                                                 const ccl_private ShaderData *sd)
{
  return (sd->object_flag & (SD_OBJECT_MOTION | SD_OBJECT_MULTILEVEL_TRANSFORM)) ?
             sd->ob_tfm_motion :
             object_fetch_transform_sd(kg, sd, OBJECT_TRANSFORM);
}

ccl_device_inline Transform object_get_inverse_transform(KernelGlobals kg,
                                                         const ccl_private ShaderData *sd)
{
  return (sd->object_flag & (SD_OBJECT_MOTION | SD_OBJECT_MULTILEVEL_TRANSFORM)) ?
             sd->ob_itfm_motion :
             object_fetch_transform_sd(kg, sd, OBJECT_INVERSE_TRANSFORM);
}

ccl_device_inline Transform lamp_get_inverse_transform(KernelGlobals kg,
                                                       const ccl_global KernelLight *klight)
{
  return object_fetch_transform(kg, klight->object_id, OBJECT_INVERSE_TRANSFORM);
}

/* Transform position from object to world space */

template<class T>
ccl_device_inline void object_position_transform(KernelGlobals kg,
                                                 const ccl_private ShaderData *sd,
                                                 ccl_private T *P)
{
  if (sd->object_flag & (SD_OBJECT_MOTION | SD_OBJECT_MULTILEVEL_TRANSFORM)) {
    *P = transform_point_auto(&sd->ob_tfm_motion, *P);
    return;
  }

  const Transform tfm = object_fetch_transform_sd(kg, sd, OBJECT_TRANSFORM);
  *P = transform_point(&tfm, *P);
}

/* Transform position from world to object space */

template<class T>
ccl_device_inline void object_inverse_position_transform(KernelGlobals kg,
                                                         const ccl_private ShaderData *sd,
                                                         ccl_private T *P)
{
  if (sd->object_flag & (SD_OBJECT_MOTION | SD_OBJECT_MULTILEVEL_TRANSFORM)) {
    *P = transform_point_auto(&sd->ob_itfm_motion, *P);
    return;
  }

  const Transform tfm = object_fetch_transform_sd(kg, sd, OBJECT_INVERSE_TRANSFORM);
  *P = transform_point(&tfm, *P);
}

/* Convenience wrapper that checks for OBJECT_NONE before transforming.
 * Works with both plain types (float3) and dual types (dual3). */
template<class Float3Type>
ccl_device_inline void object_inverse_position_transform_if_object(
    KernelGlobals kg, const ccl_private ShaderData *sd, ccl_private Float3Type *P)
{
  if (sd->object != OBJECT_NONE) {
    object_inverse_position_transform(kg, sd, P);
  }
}

/* Transform normal from world to object space */

ccl_device_inline void object_inverse_normal_transform(KernelGlobals kg,
                                                       const ccl_private ShaderData *sd,
                                                       ccl_private float3 *N)
{
  if (sd->object_flag & (SD_OBJECT_MOTION | SD_OBJECT_MULTILEVEL_TRANSFORM)) {
    if (sd->object != OBJECT_NONE) {
      *N = safe_normalize(transform_direction_transposed_auto(&sd->ob_tfm_motion, *N));
    }
    return;
  }

  if (sd->object != OBJECT_NONE) {
    const Transform tfm = object_fetch_transform_sd(kg, sd, OBJECT_TRANSFORM);
    *N = safe_normalize(transform_direction_transposed(&tfm, *N));
  }
}

/* Transform normal from object to world space */
template<class T>
ccl_device_inline void object_normal_transform(KernelGlobals kg,
                                               const ccl_private ShaderData *sd,
                                               ccl_private T *N)
{
  if (sd->object_flag & (SD_OBJECT_MOTION | SD_OBJECT_MULTILEVEL_TRANSFORM)) {
    *N = normalize(transform_direction_transposed_auto(&sd->ob_itfm_motion, *N));
    return;
  }

  if (sd->object != OBJECT_NONE) {
    const Transform tfm = object_fetch_transform_sd(kg, sd, OBJECT_INVERSE_TRANSFORM);
    *N = normalize(transform_direction_transposed(&tfm, *N));
  }
}

ccl_device_inline bool object_negative_scale_applied(const uint object_flag)
{
  return ((object_flag & SD_OBJECT_NEGATIVE_SCALE) && (object_flag & SD_OBJECT_TRANSFORM_APPLIED));
}

/* Transform direction vector from object to world space */

ccl_device_inline void object_dir_transform(KernelGlobals kg,
                                            const ccl_private ShaderData *sd,
                                            ccl_private float3 *D)
{
  if (sd->object_flag & (SD_OBJECT_MOTION | SD_OBJECT_MULTILEVEL_TRANSFORM)) {
    *D = transform_direction_auto(&sd->ob_tfm_motion, *D);
    return;
  }

  const Transform tfm = object_fetch_transform_sd(kg, sd, OBJECT_TRANSFORM);
  *D = transform_direction(&tfm, *D);
}

/* Transform direction vector from world to object space */

ccl_device_inline void object_inverse_dir_transform(KernelGlobals kg,
                                                    const ccl_private ShaderData *sd,
                                                    ccl_private float3 *D)
{
  if (sd->object_flag & (SD_OBJECT_MOTION | SD_OBJECT_MULTILEVEL_TRANSFORM)) {
    *D = transform_direction_auto(&sd->ob_itfm_motion, *D);
    return;
  }

  const Transform tfm = object_fetch_transform_sd(kg, sd, OBJECT_INVERSE_TRANSFORM);
  *D = transform_direction(&tfm, *D);
}

/* Object center position */

ccl_device_inline float3 object_location(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  if (sd->object == OBJECT_NONE) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }

  if (sd->object_flag & (SD_OBJECT_MOTION | SD_OBJECT_MULTILEVEL_TRANSFORM)) {
    return make_float3(sd->ob_tfm_motion.x.w, sd->ob_tfm_motion.y.w, sd->ob_tfm_motion.z.w);
  }

  const Transform tfm = object_fetch_transform_sd(kg, sd, OBJECT_TRANSFORM);
  return make_float3(tfm.x.w, tfm.y.w, tfm.z.w);
}

/* Color of the object */

ccl_device_inline float3 object_color(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }

  const ccl_global KernelObject *kobject = &kernel_data_fetch(objects, object);
  return make_float3(kobject->color[0], kobject->color[1], kobject->color[2]);
}

/* Alpha of the object */

ccl_device_inline float object_alpha(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return 0.0f;
  }

  return kernel_data_fetch(objects, object).alpha;
}

/* Pass ID number of object */

ccl_device_inline float object_pass_id(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return 0.0f;
  }

  return kernel_data_fetch(objects, object).pass_id;
}

ccl_device_inline float object_pass_id_sd(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  if (sd->object == OBJECT_NONE) {
    return 0.0f;
  }

  if ((kernel_data.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING) &&
      sd->inst_idx.x != INSTANCE_LEVEL_NONE)
  {
    int pass_id = 0;
    bool has_override = false;
    for (uint level = 0u; level < 4u; ++level) {
      const uint local_idx = multilevel_get_inst_idx(sd->inst_idx, level);
      if (local_idx == INSTANCE_LEVEL_NONE) {
        break;
      }
      const uint entry_id = multilevel_unpack_entry_id(sd->inst_entries, level);
      const KernelInstanceEntry entry = kernel_data_fetch(instance_entries, entry_id);
      if ((entry.flags & INSTANCE_ENTRY_OVERRIDE_PASS_ID) && entry.pass_id != 0) {
        pass_id = entry.pass_id;
        has_override = true;
      }
    }
    if (has_override) {
      return float(pass_id);
    }
  }

  return object_pass_id(kg, sd->object);
}

/* Light-group of object. */

ccl_device_inline int object_lightgroup(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return LIGHTGROUP_NONE;
  }

  return kernel_data_fetch(objects, object).lightgroup;
}

/* Per object random number for shader variation */

ccl_device_inline float object_random_number(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return 0.0f;
  }

  return kernel_data_fetch(objects, object).random_number;
}

ccl_device_inline float object_random_number_sd(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  if (sd->object == OBJECT_NONE) {
    return 0.0f;
  }

  const float base = object_random_number(kg, sd->object);
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING) &&
      sd->inst_idx.x != INSTANCE_LEVEL_NONE)
  {
    const uint64_t path_hash = multilevel_instance_hash(sd->inst_entries, sd->inst_idx);
    const uint mixed = hash_uint2(__float_as_uint(base), uint(path_hash ^ (path_hash >> 32u)));
    return uint_to_float_excl(mixed);
  }

  return base;
}

/* Particle ID from which this object was generated */

ccl_device_inline int object_particle_id(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return 0;
  }

  return kernel_data_fetch(objects, object).particle_index;
}

/* Generated texture coordinate on surface from where object was instanced */

ccl_device_inline float3 object_dupli_generated(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }

  const ccl_global KernelObject *kobject = &kernel_data_fetch(objects, object);
  return make_float3(
      kobject->dupli_generated[0], kobject->dupli_generated[1], kobject->dupli_generated[2]);
}

/* UV texture coordinate on surface from where object was instanced */

ccl_device_inline float3 object_dupli_uv(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }

  const ccl_global KernelObject *kobject = &kernel_data_fetch(objects, object);
  return make_float3(kobject->dupli_uv[0], kobject->dupli_uv[1], 0.0f);
}

/* Volume density */

ccl_device_inline float object_volume_density(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return 1.0f;
  }

  if (kernel_data_fetch(objects, object).primitive_type & PRIMITIVE_TRIANGLE) {
    return kernel_data_fetch(objects, object).mesh_volume.volume_density;
  }

  return 1.0f;
}

/* Pass ID for shader */

ccl_device int shader_pass_id(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  return kernel_data_fetch(shaders, (sd->shader & SHADER_MASK)).pass_id;
}

/* Cryptomatte ID */

ccl_device_inline float object_cryptomatte_id(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return 0.0f;
  }

  return kernel_data_fetch(objects, object).cryptomatte_object;
}

ccl_device_inline float object_cryptomatte_asset_id(KernelGlobals kg, const int object)
{
  if (object == OBJECT_NONE) {
    return 0;
  }

  return kernel_data_fetch(objects, object).cryptomatte_asset;
}

/* Particle data from which object was instanced */

ccl_device_inline uint particle_index(KernelGlobals kg, const int particle)
{
  return kernel_data_fetch(particles, particle).index;
}

ccl_device float particle_age(KernelGlobals kg, const int particle)
{
  return kernel_data_fetch(particles, particle).age;
}

ccl_device float particle_lifetime(KernelGlobals kg, const int particle)
{
  return kernel_data_fetch(particles, particle).lifetime;
}

ccl_device float particle_size(KernelGlobals kg, const int particle)
{
  return kernel_data_fetch(particles, particle).size;
}

ccl_device float4 particle_rotation(KernelGlobals kg, const int particle)
{
  return kernel_data_fetch(particles, particle).rotation;
}

ccl_device float3 particle_location(KernelGlobals kg, const int particle)
{
  return make_float3(kernel_data_fetch(particles, particle).location);
}

ccl_device float3 particle_velocity(KernelGlobals kg, const int particle)
{
  return make_float3(kernel_data_fetch(particles, particle).velocity);
}

ccl_device float3 particle_angular_velocity(KernelGlobals kg, const int particle)
{
  return make_float3(kernel_data_fetch(particles, particle).angular_velocity);
}

/* Object intersection in BVH */

ccl_device_inline float3 bvh_clamp_direction(const float3 dir)
{
  const float ooeps = 8.271806E-25f;
  return make_float3((fabsf(dir.x) > ooeps) ? dir.x : copysignf(ooeps, dir.x),
                     (fabsf(dir.y) > ooeps) ? dir.y : copysignf(ooeps, dir.y),
                     (fabsf(dir.z) > ooeps) ? dir.z : copysignf(ooeps, dir.z));
}

ccl_device_inline float3 bvh_inverse_direction(const float3 dir)
{
  return reciprocal(dir);
}

/* Transform ray into object space to enter static object in BVH */

ccl_device_inline void bvh_instance_push(KernelGlobals kg,
                                         const int object,
                                         const ccl_private Ray *ray,
                                         ccl_private float3 *P,
                                         ccl_private float3 *dir,
                                         ccl_private float3 *idir)
{
  const Transform tfm = object_fetch_transform(kg, object, OBJECT_INVERSE_TRANSFORM);

  *P = transform_point(&tfm, ray->P);

  *dir = bvh_clamp_direction(transform_direction(&tfm, ray->D));
  *idir = bvh_inverse_direction(*dir);
}

#ifdef __OBJECT_MOTION__
/* Transform ray into object space to enter motion blurred object in BVH */

ccl_device_inline void bvh_instance_motion_push(KernelGlobals kg,
                                                const int object,
                                                const ccl_private Ray *ray,
                                                ccl_private float3 *P,
                                                ccl_private float3 *dir,
                                                ccl_private float3 *idir)
{
  Transform tfm;
  object_fetch_transform_motion_test(kg, object, ray->time, &tfm);

  *P = transform_point(&tfm, ray->P);

  *dir = bvh_clamp_direction(transform_direction(&tfm, ray->D));
  *idir = bvh_inverse_direction(*dir);
}

#endif

/* Transform ray to exit static object in BVH. */

ccl_device_inline void bvh_instance_pop(const ccl_private Ray *ray,
                                        ccl_private float3 *P,
                                        ccl_private float3 *dir,
                                        ccl_private float3 *idir)
{
  *P = ray->P;
  *dir = bvh_clamp_direction(ray->D);
  *idir = bvh_inverse_direction(*dir);
}

CCL_NAMESPACE_END
