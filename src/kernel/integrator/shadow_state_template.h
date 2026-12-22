/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/********************************* Shadow Path State **************************/

KERNEL_STRUCT_BEGIN(shadow_path)
/* Index of a pixel within the device render buffer. */
KERNEL_STRUCT_MEMBER(shadow_path, uint32_t, render_pixel_index, KERNEL_FEATURE_PATH_TRACING)
/* Current sample number. */
KERNEL_STRUCT_MEMBER(shadow_path, uint32_t, sample, KERNEL_FEATURE_PATH_TRACING)
/* Random number generator per-pixel info. */
KERNEL_STRUCT_MEMBER(shadow_path, uint32_t, rng_pixel, KERNEL_FEATURE_PATH_TRACING)
/* Random number dimension offset. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, rng_offset, KERNEL_FEATURE_PATH_TRACING)
/* Current ray bounce depth. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, bounce, KERNEL_FEATURE_PATH_TRACING)
/* Current transparent ray bounce depth. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, transparent_bounce, KERNEL_FEATURE_PATH_TRACING)
/* Current diffuse ray bounce depth. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, diffuse_bounce, KERNEL_FEATURE_PATH_TRACING)
/* Current glossy ray bounce depth. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, glossy_bounce, KERNEL_FEATURE_PATH_TRACING)
/* Current transmission ray bounce depth. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, transmission_bounce, KERNEL_FEATURE_PATH_TRACING)
/* Current volume bounds ray bounce depth. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, volume_bounds_bounce, KERNEL_FEATURE_PATH_TRACING)
/* Current portal ray bounce depth. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, portal_bounce, KERNEL_FEATURE_NODE_PORTAL)
/* DeviceKernel bit indicating queued kernels. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, queued_kernel, KERNEL_FEATURE_PATH_TRACING)
/* enum PathRayVisibilityFlag, limited to bits from PATH_RAY_VISIBILITY_ALL  */
KERNEL_STRUCT_MEMBER(shadow_path, uint8_t, visibility, KERNEL_FEATURE_PATH_TRACING)
/* enum PathRayFlag */
KERNEL_STRUCT_MEMBER(shadow_path, uint32_t, flag, KERNEL_FEATURE_PATH_TRACING)
/* Throughput. */
KERNEL_STRUCT_MEMBER(shadow_path, PackedSpectrum, throughput, KERNEL_FEATURE_PATH_TRACING)
/* Throughput for shadow pass. */
KERNEL_STRUCT_MEMBER(shadow_path,
                     PackedSpectrum,
                     unshadowed_throughput,
                     KERNEL_FEATURE_AO_ADDITIVE)
/* Ratio of throughput to distinguish diffuse / glossy / transmission render passes. */
KERNEL_STRUCT_MEMBER(shadow_path,
                     SpectrumCompressedOnGPU,
                     pass_diffuse_weight,
                     KERNEL_FEATURE_LIGHT_PASSES)
KERNEL_STRUCT_MEMBER(shadow_path,
                     SpectrumCompressedOnGPU,
                     pass_glossy_weight,
                     KERNEL_FEATURE_LIGHT_PASSES)
/* Packed number of intersections found by ray-tracing, and on GPU also the resume hit index
 * and skip_volume flag for cache miss handling.
 * Note that this is the total number of intersections for the shadow ray.
 * The number of recorded intersections in the shadow_isect array might be different as it contains
 * up INTEGRATOR_SHADOW_ISECT_SIZE closest intersections. */
KERNEL_STRUCT_MEMBER(shadow_path, uint16_t, packed_num_hits, KERNEL_FEATURE_PATH_TRACING)
/* Light group. */
KERNEL_STRUCT_MEMBER(shadow_path, uint8_t, lightgroup, KERNEL_FEATURE_PATH_TRACING)
#if defined(__PATH_GUIDING__)
/* Legacy CPU OpenPGL shadow path guiding. */
KERNEL_STRUCT_MEMBER(shadow_path,
                     SpectrumCompressedOnGPU,
                     unlit_throughput,
                     KERNEL_FEATURE_PATH_GUIDING)
KERNEL_STRUCT_MEMBER(shadow_path,
                     openpgl::cpp::PathSegment *,
                     path_segment,
                     KERNEL_FEATURE_PATH_GUIDING)
KERNEL_STRUCT_MEMBER(shadow_path,
                     float,
                     guiding_light_linking_mis_weight,
                     KERNEL_FEATURE_PATH_GUIDING)
#endif
/* Only need when path tracing without the light tree. Stored as a single float to save
 * space, as we do not expect to make it a big difference. */
KERNEL_STRUCT_MEMBER(shadow_path,
                     float,
                     bsdf_eval_average,
                     KernelFeatureRequest(KERNEL_FEATURE_PATH_TRACING, KERNEL_FEATURE_LIGHT_TREE))
KERNEL_STRUCT_END(shadow_path)

/********************************** Shadow Ray *******************************/

KERNEL_STRUCT_BEGIN_PACKED(shadow_ray, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER_PACKED(shadow_ray, packed_float3, P, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER_PACKED(shadow_ray, packed_float3, D, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER_PACKED(shadow_ray, float, tmin, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER_PACKED(shadow_ray, float, tmax, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER_PACKED(shadow_ray, float, dP, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER_PACKED(shadow_ray, int, self_light_object, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER_PACKED(shadow_ray, int, self_light_prim, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER_PACKED(shadow_ray, FloatCompressedOnGPU, time, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER_PACKED(shadow_ray, FloatCompressedOnGPU, dD, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_MEMBER(shadow_ray, uint64_t, self_instance_hash, KERNEL_FEATURE_MULTILEVEL_INSTANCING)
KERNEL_STRUCT_END(shadow_ray)

/*********************** Shadow Intersection result **************************/

/* Result from scene intersection.
 * It contains INTEGRATOR_SHADOW_ISECT_SIZE closest intersections of the shadow ray. */
KERNEL_STRUCT_BEGIN(shadow_isect)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_isect, float, t, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_isect, float, u, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_isect, float, v, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_isect, int, prim, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_isect, int, object, KERNEL_FEATURE_PATH_TRACING)
/* Atelier packed instances (docs/cycles-instancing.md). */
KERNEL_STRUCT_ARRAY_MEMBER(shadow_isect, int, instance, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_isect, int, type, KERNEL_FEATURE_PATH_TRACING)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_isect, uint4, inst_idx, KERNEL_FEATURE_MULTILEVEL_INSTANCING)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_isect, uint2, inst_entries, KERNEL_FEATURE_MULTILEVEL_INSTANCING)
KERNEL_STRUCT_END_ARRAY(shadow_isect,
                        INTEGRATOR_SHADOW_ISECT_SIZE_CPU,
                        INTEGRATOR_SHADOW_ISECT_SIZE_GPU)

/**************************** Shadow Volume Stack *****************************/

KERNEL_STRUCT_BEGIN(shadow_volume_stack)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_volume_stack, int, object, KERNEL_FEATURE_VOLUME)
KERNEL_STRUCT_ARRAY_MEMBER(shadow_volume_stack, int, shader, KERNEL_FEATURE_VOLUME)
KERNEL_STRUCT_END_ARRAY(shadow_volume_stack,
                        KERNEL_STRUCT_VOLUME_STACK_SIZE,
                        KERNEL_STRUCT_VOLUME_STACK_SIZE)

/**************************** Shadow Path Guiding *****************************/

KERNEL_STRUCT_BEGIN(shadow_guiding)
KERNEL_STRUCT_MEMBER(shadow_guiding, uint32_t, parent_cell_idx, KERNEL_FEATURE_PATH_GUIDING)
KERNEL_STRUCT_MEMBER(shadow_guiding, uint32_t, parent_wi_oct, KERNEL_FEATURE_PATH_GUIDING)
KERNEL_STRUCT_MEMBER(shadow_guiding, float, parent_hit_dist, KERNEL_FEATURE_PATH_GUIDING)
KERNEL_STRUCT_MEMBER(shadow_guiding, float, parent_splat_scale, KERNEL_FEATURE_PATH_GUIDING)
/* Packed P3.2 NEE visibility cell & cluster: bits 26..31 = cluster_code (1..63), bits 0..25 = fine_idx. */
KERNEL_STRUCT_MEMBER(shadow_guiding, uint32_t, nee_cell_and_cluster, KERNEL_FEATURE_PATH_GUIDING)
/* Inverse surface albedo (and unlit throughput) to demodulate bounce-0 direct NEE into
 * unit-albedo incident irradiance units matching guiding_splat_radiance(). */
KERNEL_STRUCT_MEMBER(shadow_guiding, float, bounce0_inv_albedo, KERNEL_FEATURE_PATH_GUIDING)
/* Cumulative ADRRS split factor (prod 1/K_b) inherited from main path for split-invariant clamping. */
KERNEL_STRUCT_MEMBER(shadow_guiding, float, split_clamp_scale, KERNEL_FEATURE_PATH_GUIDING)
/* Exact parent bounce unguided BSDF/phase PDF and parallax-shifted guided PDF for Newton alpha. */
KERNEL_STRUCT_MEMBER(shadow_guiding, float, parent_unguided_pdf, KERNEL_FEATURE_PATH_GUIDING)
KERNEL_STRUCT_MEMBER(shadow_guiding, float, parent_guided_pdf, KERNEL_FEATURE_PATH_GUIDING)
KERNEL_STRUCT_END(shadow_guiding)
