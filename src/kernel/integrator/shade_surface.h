/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/integrator/path_state.h"
#include "kernel/integrator/surface_shader.h"

#include "kernel/film/data_passes.h"
#include "kernel/film/denoising_passes.h"
#include "kernel/film/light_passes.h"

#include "kernel/light/sample.h"

#include "kernel/geom/motion_triangle.h"
#include "kernel/geom/triangle.h"

#include "kernel/integrator/adrrs.h"
#include "kernel/integrator/guiding.h"
#include "kernel/integrator/shadow_linking.h"
#include "kernel/integrator/subsurface.h"
#include "kernel/integrator/volume_stack.h"

#include "kernel/types.h"
#include "util/math_intersect.h"

CCL_NAMESPACE_BEGIN

ccl_device_forceinline void integrate_surface_shader_setup(KernelGlobals kg,
                                                           ConstIntegratorState state,
                                                           ccl_private ShaderData *sd)
{
  Intersection isect ccl_optional_struct_init;
  integrator_state_read_isect(state, &isect);

  Ray ray ccl_optional_struct_init;
  integrator_state_read_ray(state, &ray);

  MultilevelInstancePath ml_path ccl_optional_struct_init;
  integrator_state_read_isect_multilevel(kg, state, &ml_path);

  shader_setup_from_ray(kg, sd, &ray, &isect, &ml_path);

#ifdef __SPECTRAL__
  shader_setup_wavelength(kg, sd, state);
#endif
}

ccl_device_forceinline float3 integrate_surface_ray_offset(KernelGlobals kg,
                                                           const ccl_private ShaderData *sd,
                                                           const float3 ray_P,
                                                           const float3 ray_D)
{
  /* No ray offset needed for other primitive types. */
  if (!(sd->type & PRIMITIVE_TRIANGLE)) {
    return ray_P;
  }

  /* Self intersection tests already account for the case where a ray hits the
   * same primitive. However precision issues can still cause neighboring
   * triangles to be hit. Here we test if the ray-triangle intersection with
   * the same primitive would miss, implying that a neighboring triangle would
   * be hit instead.
   *
   * This relies on triangle intersection to be watertight, and the object inverse
   * object transform to match the one used by ray intersection exactly.
   *
   * Potential improvements:
   * - It appears this happens when either barycentric coordinates are small,
   *   or dot(sd->Ng, ray_D)  is small. Detect such cases and skip test?
   * - Instead of ray offset, can we tweak P to lie within the triangle?
   */

  /* TODO: Investigate if there are better ray offsetting algorithms for each BVH.
   * Cycles and Custom BVH triangle tests aren't numerically identical, meaning
   * this method isn't ideal for them. */

  float3 verts[3];
  if (sd->type == PRIMITIVE_TRIANGLE) {
    triangle_vertices(kg, sd->object, sd->prim, verts);
  }
  else {
    kernel_assert(sd->type == PRIMITIVE_MOTION_TRIANGLE);
    motion_triangle_vertices(kg, sd->object, sd->prim, sd->time, verts);
  }

  float3 local_ray_P = ray_P;
  float3 local_ray_D = ray_D;

  if (!(sd->object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
    const Transform itfm = object_get_inverse_transform(kg, sd);
    local_ray_P = transform_point(&itfm, local_ray_P);
    local_ray_D = transform_direction(&itfm, local_ray_D);
  }

  if (ray_triangle_intersect_self(local_ray_P, local_ray_D, verts)) {
    return ray_P;
  }
  return ray_offset(ray_P, sd->Ng);
}

ccl_device_forceinline bool integrate_surface_holdout(KernelGlobals kg,
                                                      ConstIntegratorState state,
                                                      ccl_private ShaderData *sd,
                                                      ccl_global float *ccl_restrict render_buffer)
{
  /* Write holdout transparency to render buffer and stop if fully holdout. */
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  if (((sd->runtime_flag & SR_HOLDOUT) || (sd->object_flag & SD_OBJECT_HOLDOUT_MASK)) &&
      (path_flag & PATH_RAY_TRANSPARENT_BACKGROUND))
  {
    const Spectrum holdout_weight = surface_shader_apply_holdout(sd);
    const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
    const float transparent = average(holdout_weight * throughput);
    film_write_holdout(kg, state, path_flag, transparent, render_buffer);
    if (isequal(holdout_weight, one_spectrum())) {
      return false;
    }
  }

  return true;
}

ccl_device_forceinline void integrate_surface_emission(KernelGlobals kg,
                                                       IntegratorState state,
                                                       const ccl_private ShaderData *sd,
                                                       ccl_global float *ccl_restrict
                                                           render_buffer)
{
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

#ifdef __LIGHT_LINKING__
  if (!(path_visibility & PATH_RAY_VISIBILITY_CAMERA) &&
      !light_link_object_match(kg, light_link_receiver_forward(kg, state), sd->object))
  {
    return;
  }
#endif

#ifdef __SHADOW_LINKING__
  /* Indirect emission of shadow-linked emissive surfaces is done via shadow rays to dedicated
   * light sources. */
  if (kernel_data.kernel_features & KERNEL_FEATURE_SHADOW_LINKING) {
    if (!(path_visibility & PATH_RAY_VISIBILITY_CAMERA) &&
        kernel_data_fetch(objects, sd->object).shadow_set_membership != LIGHT_LINK_MASK_ALL)
    {
      return;
    }
  }
#endif

  /* Evaluate emissive closure. */
  const Spectrum L = surface_shader_emission(sd);

  float nee_pdf = 0.0f;
  const float mis_weight = light_sample_mis_weight_forward_surface(
      kg, state, path_visibility, path_flag, sd, &nee_pdf);

  guiding_record_surface_emission(kg, state, L, mis_weight, nee_pdf);
  film_write_surface_emission(
      kg, state, L, mis_weight, render_buffer, object_lightgroup(kg, sd->object));
}

ccl_device int integrate_surface_ray_portal(KernelGlobals kg,
                                            IntegratorState state,
                                            ccl_private ShaderData *sd,
                                            const ccl_private ShaderClosure *sc)
{
  const ccl_private RayPortalClosure *pc = (const ccl_private RayPortalClosure *)sc;

  float sum_sample_weight = 0.0f;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      sum_sample_weight += sc->sample_weight;
    }
  }
  if (sum_sample_weight <= 0.0f) {
    return LABEL_NONE;
  }

  if (len_squared(sd->P - pc->P) > 1e-9f) {
    /* if the ray origin is changed, unset the current object,
     * so we can potentially hit the same polygon again */
    INTEGRATOR_STATE_WRITE(state, isect, object) = OBJECT_NONE;
    INTEGRATOR_STATE_WRITE(state, ray, P) = pc->P;
  }
  else {
    INTEGRATOR_STATE_WRITE(state, ray, P) = integrate_surface_ray_offset(kg, sd, pc->P, pc->D);
  }
  INTEGRATOR_STATE_WRITE(state, ray, D) = pc->D;
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
  INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
  INTEGRATOR_STATE_WRITE(state, ray, dP) = differential_make_compact(sd->dP);
#endif

  const float pick_pdf = pc->sample_weight / sum_sample_weight;
  INTEGRATOR_STATE_WRITE(state, path, throughput) *= pc->weight / pick_pdf;

  const int label = LABEL_TRANSMIT | LABEL_RAY_PORTAL;
  path_state_next(kg, state, label, sd->runtime_flag);

  return label;
}

/* Branch off a shadow path and initialize common part of it.
 * THe common is between the surface shading and configuration of a special shadow ray for the
 * shadow linking. */
ccl_device_inline IntegratorShadowState
integrate_direct_light_shadow_init_common(KernelGlobals kg,
                                          IntegratorState state,
                                          const ccl_private Ray *ccl_restrict ray,
                                          const Spectrum bsdf_spectrum,
                                          const int light_group,
                                          const int mnee_vertex_count,
                                          const bool constant_light_shader)
{
  const DeviceKernel next_kernel = (constant_light_shader) ?
                                       DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW :
                                       DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_NEE;

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state;
#ifdef __MNEE__
  if (mnee_vertex_count > 0) {
    /* Reuse shadow path that was already allocated by intersect_mnee. */
    shadow_state = integrator_state_get_mnee_shadow_state(state);
    integrator_shadow_path_next(
        shadow_state, DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING, next_kernel);
  }
  else
#endif
  {
    shadow_state = integrator_shadow_path_init(kg, state, next_kernel, false);
  }

#ifdef __VOLUME__
  /* Copy volume stack and enter/exit volume. */
  integrator_state_copy_volume_stack_to_shadow(kg, shadow_state, state);
#endif

  /* Write shadow ray and associated state to global memory. */
  integrator_state_write_shadow_ray(shadow_state, ray);
  integrator_state_write_shadow_ray_self(kg, shadow_state, ray);

  /* Copy state from main path to shadow path. */
  const Spectrum unlit_throughput = INTEGRATOR_STATE(state, path, throughput);
  const Spectrum throughput = unlit_throughput * bsdf_spectrum;

  if (!(kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_TREE)) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bsdf_eval_average) = average(bsdf_spectrum);
  }

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, render_pixel_index) = INTEGRATOR_STATE(
      state, path, render_pixel_index);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_offset) = INTEGRATOR_STATE(
      state, path, rng_offset);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_pixel) = INTEGRATOR_STATE(
      state, path, rng_pixel);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, sample) = INTEGRATOR_STATE(
      state, path, sample);

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transparent_bounce) = INTEGRATOR_STATE(
      state, path, transparent_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, volume_bounds_bounce) = INTEGRATOR_STATE(
      state, path, volume_bounds_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, glossy_bounce) = INTEGRATOR_STATE(
      state, path, glossy_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, throughput) = throughput;

  if ((kernel_data.kernel_features & KERNEL_FEATURE_NODE_PORTAL)) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, portal_bounce) = INTEGRATOR_STATE(
        state, path, portal_bounce);
  }

#ifdef __MNEE__
  if (mnee_vertex_count > 0) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transmission_bounce) =
        INTEGRATOR_STATE(state, path, transmission_bounce) + mnee_vertex_count - 1;
    INTEGRATOR_STATE_WRITE(shadow_state,
                           shadow_path,
                           diffuse_bounce) = INTEGRATOR_STATE(state, path, diffuse_bounce) + 1;
    INTEGRATOR_STATE_WRITE(shadow_state,
                           shadow_path,
                           bounce) = INTEGRATOR_STATE(state, path, bounce) + mnee_vertex_count;
  }
  else
#endif
  {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transmission_bounce) = INTEGRATOR_STATE(
        state, path, transmission_bounce);
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, diffuse_bounce) = INTEGRATOR_STATE(
        state, path, diffuse_bounce);
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bounce) = INTEGRATOR_STATE(
        state, path, bounce);
  }

  /* Write Light-group, +1 as light-group is int but we need to encode into a uint8_t. */
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, lightgroup) = light_group + 1;

#if defined(__KERNEL_GUIDING__)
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
          INTEGRATOR_STATE(state, guiding, prev_hit_dist) + INTEGRATOR_STATE(state, isect, t);
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_splat_scale) =
          (prev_h != GUIDING_CELL_INVALID && prev_scale > 0.0f && unlit_avg > 1.0e-8f) ?
              (prev_scale / unlit_avg) :
              0.0f;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, nee_cell_and_cluster) = 0u;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, bounce0_inv_albedo) = 1.0f;
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_unguided_pdf) = INTEGRATOR_STATE(
          state, guiding, prev_unguided_pdf);
      INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, parent_guided_pdf) = INTEGRATOR_STATE(
          state, guiding, prev_guided_pdf);
    }
  }
#endif

  return shadow_state;
}

/* Consistent Path-Space Regularization (P1.4):
 * Compact ray-cone propagation (DoF CoC + smooth-normal curvature) and
 * asymptotically consistent secondary roughness mollification. */

ccl_device_inline float integrate_surface_motion_angular_spread(
    KernelGlobals kg, const ccl_private ShaderData *sd)
{
#ifdef __OBJECT_MOTION__
  if (sd->object_flag & SD_OBJECT_MOTION) {
    const Transform itfm = object_get_inverse_transform(kg, sd);
    const float3 P_local = transform_point(&itfm, sd->P);
    float3 N_local = sd->N;
    object_inverse_normal_transform(kg, sd, &N_local);
    const Transform tfm0 = object_fetch_transform_motion(kg, sd->object, 0.0f);
    const Transform tfm1 = object_fetch_transform_motion(kg, sd->object, 1.0f);
    const float3 P0 = transform_point(&tfm0, P_local);
    const float3 P1 = transform_point(&tfm1, P_local);
    const float3 N0 = safe_normalize(transform_direction(&tfm0, N_local));
    const float3 N1 = safe_normalize(transform_direction(&tfm1, N_local));
    const float trans_ang = len(P1 - P0) / fmaxf(sd->ray_length, 1e-3f);
    const float rot_ang = len(N1 - N0);
    return fminf(0.5f * (trans_ang + rot_ang), 0.5f);
  }
#else
  (void)kg;
  (void)sd;
#endif
  return 0.0f;
}

ccl_device_inline void integrate_surface_regularize_closures(KernelGlobals kg,
                                                             ConstIntegratorState state,
                                                             ccl_private ShaderData *sd)
{
  if (!kernel_data.integrator.use_consistent_path_regularization) {
    return;
  }

  /* Never mollify primary camera visibility (bounce 0): keeps direct mirrors, glass, and
   * out-of-focus bokeh shapes razor sharp. */
  const uint16_t bounce = INTEGRATOR_STATE(state, path, bounce);
  if (bounce == 0) {
    return;
  }

#ifdef __MNEE__
  if (INTEGRATOR_STATE(state, path, mnee) & PATH_MNEE_VALID) {
    return;
  }
#endif

  /* Fast-path exit on purely diffuse/rough hits (zero cost on diffuse scenes). */
  float min_alpha_sq = 1.0f;
  bool has_regularizable_closure = false;
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (CLOSURE_IS_BSDF_MICROFACET(sc->type) || sc->type == CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID) {
      const ccl_private MicrofacetBsdf *bsdf = (const ccl_private MicrofacetBsdf *)sc;
      const float a_sq = bsdf->alpha_x * bsdf->alpha_y;
      if (a_sq < min_alpha_sq) {
        min_alpha_sq = a_sq;
      }
      has_regularizable_closure = true;
    }
#ifdef __PRINCIPLED_HAIR__
    else if (sc->type == CLOSURE_BSDF_HAIR_CHIANG_ID) {
      const ccl_private ChiangHairBSDF *bsdf = (const ccl_private ChiangHairBSDF *)sc;
      const float a_sq = fminf(bsdf->v, bsdf->m0_roughness);
      if (a_sq < min_alpha_sq) {
        min_alpha_sq = a_sq;
      }
      has_regularizable_closure = true;
    }
    else if (sc->type == CLOSURE_BSDF_HAIR_HUANG_ID) {
      const ccl_private HuangHairBSDF *bsdf = (const ccl_private HuangHairBSDF *)sc;
      const float a_sq = sqr(bsdf->roughness);
      if (a_sq < min_alpha_sq) {
        min_alpha_sq = a_sq;
      }
      has_regularizable_closure = true;
    }
#endif
  }

  if (!has_regularizable_closure || min_alpha_sq >= 0.25f) {
    return;
  }

  /* 1. Stochastic path-space angular spread from minimum upstream BSDF/volume PDF.
   * Continuous generalization of filter_glossy: ~0.5 after diffuse, ~alpha/2 after glossy,
   * ~0 after pure mirror/clear glass. */
  const float min_ray_pdf = INTEGRATOR_STATE(state, path, min_ray_pdf);
  const float tau_pdf = (min_ray_pdf > 0.0f && min_ray_pdf < FLT_MAX) ?
                            fminf(0.5f / sqrtf(M_PI_F * min_ray_pdf), 0.5f) :
                            0.0f;

  /* Path roughness monotonicity gate (Jendersie & Grosch 2019):
   * Regularize only when upstream stochastic spread exceeds the current BSDF's native
   * roughness (rougher -> sharper, e.g. D->S or G->S). Purely monotonic S->S / S->G
   * paths (such as clear glass entry->exit or mirror->glossy floor) stay crystal sharp. */
  const float min_alpha = sqrtf(min_alpha_sq);
  const float non_mono = (tau_pdf > min_alpha) ?
                             saturatef((tau_pdf - min_alpha) / fmaxf(tau_pdf, 1e-4f)) :
                             0.0f;

  /* 4. Motion-blur roughness widening on moving objects (zero cost on static meshes). */
  const float tau_motion = integrate_surface_motion_angular_spread(kg, sd);

  if (non_mono <= 0.0f && tau_motion <= 0.0f) {
    return;
  }

  /* 2. Stochastic DoF Circle-of-Confusion angular spread for non-monotonic bounce >= 1 paths.
   * Bounded to gentle stationary angular mollification (<= 0.05 rad) so out-of-focus specular
   * caustics stay crisp while suppressing sub-pixel glint fireflies. */
  float tau_dof = 0.0f;
  if (non_mono > 0.0f && kernel_data.cam.aperturesize > 0.0f &&
      kernel_data.cam.type == CAMERA_PERSPECTIVE)
  {
    const float fd = kernel_data.cam.focaldistance;
    const float ap = kernel_data.cam.aperturesize;
    if (fd > 1e-5f) {
      const float3 cam_P = make_float3(kernel_data.cam.cameratoworld.x.w,
                                       kernel_data.cam.cameratoworld.y.w,
                                       kernel_data.cam.cameratoworld.z.w);
      const float dist_cam = len(sd->P - cam_P);
      const float coc_r = ap * fabsf(dist_cam - fd) / fd;
      tau_dof = fminf(0.15f * coc_r / fmaxf(dist_cam, 1e-3f), 0.05f) * non_mono;
    }
  }

  const float tau_in = sqrtf(sqr(tau_pdf * non_mono) + sqr(tau_dof));

  /* 3. Local smooth-normal curvature variance over the STOCHASTIC ray-cone footprint
   * (computed only on sharp non-monotonic glossy/specular hits with alpha < 0.25). */
  float tau_curv = 0.0f;
#ifdef __RAY_DIFFERENTIALS__
  if (non_mono > 0.0f && min_alpha_sq < 0.0625f && sd->dP > 1e-6f && tau_in > 1e-4f) {
    const float curv_at_dP = triangle_smooth_normal_curvature_spread(kg, sd);
    if (curv_at_dP > 0.0f) {
      const float kappa = fminf(curv_at_dP / sd->dP, 50.0f);
      const float r_stoch = sd->ray_length * tau_in;
      tau_curv = fminf(kappa * r_stoch, 0.25f) * non_mono;
    }
  }
#endif

  /* Pure stationary roughness mollification (independent of sample index): guarantees zero
   * adaptive-sampling stopping contours and preserves Owen-Sobol dyadic stratification while
   * keeping energy preservation (E_old / E_new) and Jendersie-Grosch monotonicity gating. */
  const float strength = 1.0f / kernel_data.integrator.filter_glossy;
  const float reg_alpha_sq = sqr(strength) * (sqr(tau_in) + sqr(tau_curv) + sqr(tau_motion));

  if (reg_alpha_sq <= 1e-10f) {
    return;
  }

  bool any_evaluable = false;
  for (int i = 0; i < sd->num_closure; i++) {
    ccl_private ShaderClosure *sc = &sd->closure[i];
    if (CLOSURE_IS_BSDF(sc->type)) {
      if (bsdf_regularize(kg, sd, sc, reg_alpha_sq)) {
        any_evaluable = true;
      }
    }
  }

  if (any_evaluable) {
    sd->runtime_flag |= SR_BSDF_HAS_EVAL;
  }
}

#ifdef __RAY_DIFFERENTIALS__
ccl_device_forceinline void integrate_surface_widen_ray_cone(KernelGlobals kg,
                                                             ConstIntegratorState state,
                                                             const ccl_private ShaderData *sd,
                                                             const float avg_roughness_squared,
                                                             ccl_private float &r_dP,
                                                             ccl_private float &r_dD)
{
  float dP = differential_make_compact(sd->dP);
  float dD = bsdf_widen_dD(kg, INTEGRATOR_STATE(state, ray, dD), avg_roughness_squared);

  if (kernel_data.integrator.use_consistent_path_regularization &&
      INTEGRATOR_STATE(state, path, bounce) == 0 && kernel_data.cam.aperturesize > 0.0f &&
      kernel_data.cam.type == CAMERA_PERSPECTIVE)
  {
    const float t0 = sd->ray_length;
    const float fd = kernel_data.cam.focaldistance;
    const float ap = kernel_data.cam.aperturesize;
    if (fd > 1e-5f) {
      const float coc_r = ap * fabsf(t0 - fd) / fd;
      const float defocus_ang = fminf(coc_r / fmaxf(t0, 1e-3f), 0.25f);
      dP = sqrtf(sqr(dP) + sqr(coc_r));
      dD = sqrtf(sqr(dD) + sqr(defocus_ang));
    }
  }

  r_dP = dP;
  r_dD = dD;
}
#endif

/* Path tracing: sample point on light and evaluate light shader, then
 * queue shadow ray to be traced. */
template<uint64_t node_feature_mask>
#if defined(__KERNEL_HIP__)
/* Inlining the function makes gfx1102 crash rendering principled_bsdf_bevel_emission_137420.blend
 * using SDK 7.2.1. */
ccl_device_noinline
#elif defined(__KERNEL_GPU__)
ccl_device_forceinline
#else
/* MSVC has very long compilation time (x20) if we force inline this function */
ccl_device
#endif
    ShaderEvalResult integrate_surface_direct_light(
        KernelGlobals kg,
        IntegratorState state,
        ccl_private ShaderData *sd,
        const ccl_private RNGState *rng_state,
        const ccl_private GuidingSurfaceDist *guiding_dist = nullptr)
{
  /* Test if there is a light or BSDF that needs direct light. */
  if (!(kernel_data.integrator.use_direct_light && (sd->runtime_flag & SR_BSDF_HAS_EVAL))) {
    return SHADER_EVAL_EMPTY;
  }

  LightSample ls ccl_optional_struct_init;
  int mnee_vertex_count = 0;  // NOLINT

#ifdef __MNEE__
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      (INTEGRATOR_STATE(state, path, mnee) & PATH_MNEE_SAMPLED))
  {
    /* MNEE already sampled a light and caustics casters. */
    integrator_state_read_mnee(state, &ls, &mnee_vertex_count);
  }
  else
#endif
  {
    /* Sample position on a light. */
    const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);
    const uint bounce = INTEGRATOR_STATE(state, path, bounce);
    const float3 rand_light = path_state_rng_3D(kg, rng_state, PRNG_LIGHT);
#if defined(__KERNEL_GUIDING__)
    uint32_t vis_mask_cell = 0xFFFFFFFFu;
    GuidingVisRead vis_q_cell = {{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}};
    if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding &&
        (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_VIS) != 0 && bounce == 0)
    {
      const uint32_t vis_cell_handle = INTEGRATOR_STATE(state, guiding, current_cell_idx);
      vis_mask_cell = guiding_get_light_tree_vis_mask(kg, vis_cell_handle);
      if (vis_mask_cell != 0xFFFFFFFFu) {
        vis_q_cell = guiding_get_light_tree_vis_nibbles(kg, vis_cell_handle, vis_mask_cell);
      }
    }
#else
    const uint32_t vis_mask_cell = 0xFFFFFFFFu;
    const GuidingVisRead vis_q_cell = {{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu}};
#endif

    if (!light_sample_from_position(kg,
                                    rand_light,
                                    sd->time,
                                    sd->P,
                                    sd->N,
                                    light_link_receiver_nee(kg, sd),
                                    sd->runtime_flag,
                                    bounce,
                                    path_flag,
                                    &ls,
                                    vis_mask_cell,
                                    vis_q_cell))
    {
      return SHADER_EVAL_EMPTY;
    }
  }

  kernel_assert(ls.pdf != 0.0f);

  const bool is_transmission = dot(ls.D, sd->N) < 0.0f;

  if (ls.prim != PRIM_NONE && ls.prim == sd->prim && ls.object == sd->object) {
    /* Skip self intersection if light direction lies in the same hemisphere as the geometric
     * normal. */
    if (dot(ls.D, is_transmission ? -sd->Ng : sd->Ng) > 0.0f) {
      return SHADER_EVAL_EMPTY;
    }
  }

#ifdef __MNEE__
  /* On a caustic caster, a caustic light's contribution is delivered to receivers by
   * MNEE and does not need to be computed again here. */
  if (kernel_data.kernel_features & KERNEL_FEATURE_MNEE) {
    if (mnee_vertex_count == 0 && is_transmission &&
        (sd->object_flag & SD_OBJECT_CAUSTICS_CASTER) && ls.type != LIGHT_TRIANGLE &&
        kernel_data_fetch(lights, ls.prim).use_caustics)
    {
      return SHADER_EVAL_EMPTY;
    }
  }
#endif

  /* Evaluate constant part of light shader, rest will optionally be done in another kernel. */
  Spectrum light_shader_eval ccl_optional_struct_init;
  const bool is_constant_light_shader = light_sample_shader_eval_nee_constant(
      kg, ls.shader, ls.prim, ls.type != LIGHT_TRIANGLE, light_shader_eval);

  /* Evaluate BSDF. */
  BsdfEval bsdf_eval ccl_optional_struct_init;
  float avg_roughness_squared = 0.0f;
  const float bsdf_pdf = surface_shader_bsdf_eval(
      kg, state, sd, ls.D, &bsdf_eval, ls.shader, avg_roughness_squared, guiding_dist);

  Ray ray ccl_optional_struct_init;

#ifdef __MNEE__
  if (mnee_vertex_count > 0) {
    light_shader_eval *= integrator_state_read_mnee_throughput(state);
    bsdf_eval_mul(&bsdf_eval, light_shader_eval);

    if (bsdf_eval_is_zero(&bsdf_eval)) {
      return SHADER_EVAL_EMPTY;
    }

    integrator_state_read_mnee_ray(state, &ls, &ray);
  }
  else
#endif /* __MNEE__ */
  {
    const float mis_weight = light_sample_mis_weight_nee(kg, ls.pdf, bsdf_pdf);
    bsdf_eval_mul(&bsdf_eval, light_shader_eval * ls.eval_fac / ls.pdf * mis_weight);

    /* Path termination for constant light shader. */
    if (is_constant_light_shader && !(kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_TREE)) {
      const float terminate = path_state_rng_light_termination(kg, rng_state);
      if (light_sample_terminate(kg, &bsdf_eval, terminate)) {
        return SHADER_EVAL_EMPTY;
      }
    }
    /* For non-constant light shader, probabilistic termination happens in
     * SHADE_LIGHT_NEE when the full contribution is known. */
    else if (bsdf_eval_is_zero(&bsdf_eval)) {
      return SHADER_EVAL_EMPTY;
    }

    /* Create shadow ray. */
    light_sample_to_surface_shadow_ray(kg, sd, &ls, &ray);

#ifdef __RAY_DIFFERENTIALS__
    /* Widen ray differences, with same logic as forward sampling to ensure
     * both MIS strategies converge to the same result. */
    float shadow_dP = ray.dP;
    float shadow_dD = ray.dD;
    integrate_surface_widen_ray_cone(kg, state, sd, avg_roughness_squared, shadow_dP, shadow_dD);
    ray.dP = shadow_dP;
    ray.dD = shadow_dD;
#endif
  }

  if (ray.self.object != OBJECT_NONE) {
    ray.P = integrate_surface_ray_offset(kg, sd, ray.P, ray.D);
  }

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state = integrate_direct_light_shadow_init_common(
      kg,
      state,
      &ray,
      bsdf_eval_sum(&bsdf_eval),
      ls.group,
      mnee_vertex_count,
      is_constant_light_shader);

  if (INTEGRATOR_STATE(state, path, bounce) == 0) {
    /* Record light-tree visibility for both direct NEE and MNEE shadow rays so caustic lights
     * delivering energy through a caustic caster are not pruned as occluded by VIS. */
    guiding_record_light_tree_attempt(
        kg, state, shadow_state, ls.vis_cluster_code, is_constant_light_shader);
#if defined(__KERNEL_GUIDING__)
    if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding && kernel_data.integrator.train_guiding)
    {
      if (mnee_vertex_count == 0) {
        const float surf_albedo = adrrs_surface_albedo_estimate(sd);
        const float unlit_avg = average(fabs(INTEGRATOR_STATE(state, path, throughput)));
        const float denom = fmaxf(surf_albedo, 0.04f) * fmaxf(unlit_avg, 0.04f);
        INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, bounce0_inv_albedo) = 1.0f / denom;
      }
      else {
        INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, bounce0_inv_albedo) = 0.0f;
      }
    }
#endif
  }

  if (is_transmission) {
#ifdef __VOLUME__
    volume_stack_enter_exit<true>(kg, shadow_state, sd);
#endif
  }

  uint32_t shadow_flag = INTEGRATOR_STATE(state, path, flag);

  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) {
    PackedSpectrum pass_diffuse_weight;
    PackedSpectrum pass_glossy_weight;

    if (shadow_flag & PATH_RAY_ANY_PASS) {
      /* Indirect bounce, use weights from earlier surface or volume bounce. */
      pass_diffuse_weight = INTEGRATOR_STATE(state, path, pass_diffuse_weight);
      pass_glossy_weight = INTEGRATOR_STATE(state, path, pass_glossy_weight);
    }
    else {
      /* Direct light, use BSDFs at this bounce. */
      shadow_flag |= PATH_RAY_SURFACE_PASS;
      pass_diffuse_weight = PackedSpectrum(bsdf_eval_pass_diffuse_weight(&bsdf_eval));
      pass_glossy_weight = PackedSpectrum(bsdf_eval_pass_glossy_weight(&bsdf_eval));
    }

    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, pass_diffuse_weight) = pass_diffuse_weight;
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, pass_glossy_weight) = pass_glossy_weight;
  }

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, visibility) = INTEGRATOR_STATE(
      state, path, visibility);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, flag) = shadow_flag;

  return SHADER_EVAL_OK;
}

/* Path tracing: bounce off or through surface with new direction. */
ccl_device_forceinline int integrate_surface_bsdf_bssrdf_bounce(
    KernelGlobals kg,
    IntegratorState state,
    ccl_private ShaderData *sd,
    const ccl_private RNGState *rng_state,
    const ccl_private GuidingSurfaceDist *guiding_dist = nullptr,
    ccl_private float *out_sampled_alpha = nullptr,
    const int split_i = 0,
    const int num_splits = 1,
    const uint32_t split_seed = 0u)
{
  if (out_sampled_alpha != nullptr) {
    *out_sampled_alpha = 0.0f;
  }
  /* Sample BSDF or BSSRDF. */
  if (!(sd->runtime_flag & (SR_BSDF | SR_BSSRDF))) {
    return LABEL_NONE;
  }

  float3 rand_bsdf = path_state_rng_3D(kg, rng_state, PRNG_SURFACE_BSDF);
#if defined(__KERNEL_GUIDING__)
  if (num_splits > 1) {
    rand_bsdf = adrrs_stratify_3D(rand_bsdf, split_i, num_splits, split_seed);
  }
#else
  (void)split_i;
  (void)num_splits;
  (void)split_seed;
#endif
  const ccl_private ShaderClosure *sc = surface_shader_bsdf_bssrdf_pick(sd, &rand_bsdf);

#ifdef __SUBSURFACE__
  /* BSSRDF closure, we schedule subsurface intersection kernel. */
  if (CLOSURE_IS_BSSRDF(sc->type)) {
    return subsurface_bounce(kg, state, sd, sc);
  }
#endif
  if (CLOSURE_IS_RAY_PORTAL(sc->type)) {
    return integrate_surface_ray_portal(kg, state, sd, sc);
  }

  /* BSDF closure, sample direction. */
  float bsdf_pdf = 0.0f;
  float unguided_bsdf_pdf = 0.0f;
  float guided_bsdf_pdf = -1.0f;
  BsdfEval bsdf_eval ccl_optional_struct_init;
  float3 bsdf_wo ccl_optional_struct_init;
  int label;

  float2 bsdf_sampled_roughness = make_float2(1.0f, 1.0f);
  float bsdf_eta = 1.0f;
  float mis_pdf = 1.0f;

  float bsdf_avg_roughness_squared = 0.0f;

#if defined(__KERNEL_GUIDING__)
  const bool have_valid_guiding = (guiding_dist != nullptr && guiding_dist->valid);
  float rand_bsdf_guiding =
      have_valid_guiding ? path_state_rng_1D(kg, rng_state, PRNG_SURFACE_BSDF_GUIDING) : 1.0f;
  if (num_splits > 1 && have_valid_guiding) {
    rand_bsdf_guiding = adrrs_stratify_1D(
        rand_bsdf_guiding, split_i, num_splits, hash_hp_seeded_uint(split_seed, 0x165667B1u));
  }
  label = surface_shader_bsdf_unified_sample_closure(kg,
                                                     sd,
                                                     sc,
                                                     rand_bsdf,
                                                     rand_bsdf_guiding,
                                                     guiding_dist,
                                                     &bsdf_eval,
                                                     &bsdf_wo,
                                                     &bsdf_pdf,
                                                     &mis_pdf,
                                                     &unguided_bsdf_pdf,
                                                     &bsdf_sampled_roughness,
                                                     &bsdf_eta,
                                                     rng_state,
                                                     bsdf_avg_roughness_squared,
                                                     split_i,
                                                     num_splits,
                                                     split_seed,
                                                     &guided_bsdf_pdf);

  if (bsdf_pdf == 0.0f || bsdf_eval_is_zero(&bsdf_eval)) {
    return LABEL_NONE;
  }

  if (kernel_data.integrator.use_guiding && kernel_data.integrator.use_surface_guiding &&
      (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_SURFACE) != 0 &&
      (kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      guiding_dist != nullptr && guiding_dist->valid && guided_bsdf_pdf >= 0.0f)
  {
    const float prev_ung = INTEGRATOR_STATE(state, path, unguided_throughput);
    INTEGRATOR_STATE_WRITE(state, path, unguided_throughput) =
        guiding_update_unguided_throughput(prev_ung, bsdf_pdf, unguided_bsdf_pdf);
  }
#else
  label = surface_shader_bsdf_sample_closure(kg,
                                             sd,
                                             sc,
                                             rand_bsdf,
                                             &bsdf_eval,
                                             &bsdf_wo,
                                             &bsdf_pdf,
                                             &bsdf_sampled_roughness,
                                             &bsdf_eta,
                                             bsdf_avg_roughness_squared);

  if (bsdf_pdf == 0.0f || bsdf_eval_is_zero(&bsdf_eval)) {
    return LABEL_NONE;
  }
  mis_pdf = bsdf_pdf;
  unguided_bsdf_pdf = bsdf_pdf;
#endif

  if (label & LABEL_TRANSPARENT) {
    /* Only need to modify start distance for transparent. */
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = intersection_t_offset(sd->ray_length);
  }
  else {
    /* Setup ray with changed origin and direction. */
    const float3 D = normalize(bsdf_wo);
    INTEGRATOR_STATE_WRITE(state, ray, P) = integrate_surface_ray_offset(kg, sd, sd->P, D);
    INTEGRATOR_STATE_WRITE(state, ray, D) = D;
    INTEGRATOR_STATE_WRITE(state, ray, tmin) = 0.0f;
    INTEGRATOR_STATE_WRITE(state, ray, tmax) = FLT_MAX;
#ifdef __RAY_DIFFERENTIALS__
    /* Widen compact ray cone (including DoF CoC on bounce 0->1), matching NEE shadow ray
     * widening for exact MIS. */
    float next_dP;
    float next_dD;
    integrate_surface_widen_ray_cone(
        kg, state, sd, bsdf_avg_roughness_squared, next_dP, next_dD);
    INTEGRATOR_STATE_WRITE(state, ray, dP) = next_dP;
    INTEGRATOR_STATE_WRITE(state, ray, dD) = next_dD;
#endif
  }

  /* Update throughput. */
  const Spectrum bsdf_weight = bsdf_eval_sum(&bsdf_eval) / bsdf_pdf;
  INTEGRATOR_STATE_WRITE(state, path, throughput) *= bsdf_weight;

  if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_PASSES) {
    if (INTEGRATOR_STATE(state, path, bounce) == 0) {
      INTEGRATOR_STATE_WRITE(state, path, pass_diffuse_weight) = bsdf_eval_pass_diffuse_weight(
          &bsdf_eval);
      INTEGRATOR_STATE_WRITE(state, path, pass_glossy_weight) = bsdf_eval_pass_glossy_weight(
          &bsdf_eval);
    }
  }

  /* Update path state */
  if (!(label & LABEL_TRANSPARENT)) {
    const float min_ray_pdf = INTEGRATOR_STATE(state, path, min_ray_pdf);
    INTEGRATOR_STATE_WRITE(state, path, mis_ray_pdf) = mis_pdf;
    INTEGRATOR_STATE_WRITE(state, path, mis_origin_n) = sd->N;
    INTEGRATOR_STATE_WRITE(state, path, min_ray_pdf) = fminf(unguided_bsdf_pdf, min_ray_pdf);
#if defined(__KERNEL_GUIDING__)
    if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding && kernel_data.integrator.train_guiding)
    {
      INTEGRATOR_STATE_WRITE(state, guiding, prev_unguided_pdf) = unguided_bsdf_pdf;
      INTEGRATOR_STATE_WRITE(state, guiding, prev_guided_pdf) = guided_bsdf_pdf;
    }
#endif

#ifdef __LIGHT_LINKING__
    if (kernel_data.kernel_features & KERNEL_FEATURE_LIGHT_LINKING) {
      INTEGRATOR_STATE_WRITE(state, path, mis_ray_receiver_light_set) = sd->receiver_light_set;
    }
#endif
  }

  path_state_next(kg, state, label, sd->runtime_flag);

  guiding_record_surface_bounce(kg,
                                state,
                                bsdf_weight,
                                bsdf_pdf,
                                sd->N,
                                normalize(bsdf_wo),
                                bsdf_sampled_roughness,
                                bsdf_eta,
                                label,
                                sd->ray_length);

  if (out_sampled_alpha != nullptr) {
    *out_sampled_alpha = sqrtf(fmaxf(bsdf_sampled_roughness.x * bsdf_sampled_roughness.y, 0.0f));
  }

  return label;
}

#ifdef __VOLUME__
ccl_device_forceinline int integrate_surface_volume_only_bounce(IntegratorState state,
                                                                ccl_private ShaderData *sd)
{
  if (!path_state_volume_next(state)) {
    return LABEL_NONE;
  }

  /* Only modify start distance. */
  INTEGRATOR_STATE_WRITE(state, ray, tmin) = intersection_t_offset(sd->ray_length);

  return LABEL_TRANSMIT | LABEL_TRANSPARENT;
}
#endif

ccl_device_forceinline bool integrate_surface_terminate(IntegratorState state,
                                                        const uint32_t path_flag)
{
  const float continuation_probability = (path_flag & PATH_RAY_TERMINATE_ON_NEXT_SURFACE) ?
                                             0.0f :
                                             float(INTEGRATOR_STATE(
                                                 state, path, continuation_probability));
  if (continuation_probability == 0.0f) {
    return true;
  }
  if (continuation_probability != 1.0f) {
    INTEGRATOR_STATE_WRITE(state, path, throughput) /= continuation_probability;
  }

  return false;
}

#if defined(__AO__)
ccl_device_forceinline void integrate_surface_ao(KernelGlobals kg,
                                                 IntegratorState state,
                                                 const ccl_private ShaderData *ccl_restrict sd,
                                                 const ccl_private RNGState *ccl_restrict
                                                     rng_state)
{
  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  if (!(kernel_data.kernel_features & KERNEL_FEATURE_AO_ADDITIVE) &&
      !(path_visibility & PATH_RAY_VISIBILITY_CAMERA))
  {
    return;
  }

  /* Skip AO for paths that were split off for shadow catchers to avoid double-counting. */
  if (path_flag & PATH_RAY_SHADOW_CATCHER_PASS) {
    return;
  }

  const float2 rand_bsdf = path_state_rng_2D(kg, rng_state, PRNG_SURFACE_BSDF);

  float3 ao_N;
  const Spectrum ao_weight = surface_shader_ao(
      sd, kernel_data.integrator.ao_additive_factor, &ao_N);

  float3 ao_D;
  float ao_pdf;
  sample_cos_hemisphere(ao_N, rand_bsdf, &ao_D, &ao_pdf);

  bool skip_self = true;

  Ray ray ccl_optional_struct_init;
  ray.P = shadow_ray_offset(kg, sd, ao_D, &skip_self);
  ray.D = ao_D;
  if (skip_self) {
    ray.P = integrate_surface_ray_offset(kg, sd, ray.P, ray.D);
  }
  ray.tmin = 0.0f;
  ray.tmax = kernel_data.integrator.ao_bounces_distance;
  ray.time = sd->time;
  ray.self.object = (skip_self) ? sd->object : OBJECT_NONE;
  ray.self.prim = (skip_self) ? sd->prim : PRIM_NONE;
  ray.self.light_object = OBJECT_NONE;
  ray.self.light_prim = PRIM_NONE;
  ray.self.instance_hash = (skip_self) ? multilevel_instance_hash(sd->inst_entries, sd->inst_idx) :
                                         0ull;
  ray.dP = differential_zero_compact();
  ray.dD = differential_zero_compact();

  /* Branch off shadow kernel. */
  IntegratorShadowState shadow_state = integrator_shadow_path_init(
      kg, state, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, true);

#  ifdef __VOLUME__
  /* Copy volume stack and enter/exit volume. */
  integrator_state_copy_volume_stack_to_shadow(kg, shadow_state, state);
#  endif

  /* Write shadow ray and associated state to global memory. */
  integrator_state_write_shadow_ray(shadow_state, &ray);
  integrator_state_write_shadow_ray_self(kg, shadow_state, &ray);

  /* Copy state from main path to shadow path. */
  const uint16_t bounce = INTEGRATOR_STATE(state, path, bounce);
  const uint16_t transparent_bounce = INTEGRATOR_STATE(state, path, transparent_bounce);
  const uint32_t shadow_flag = INTEGRATOR_STATE(state, path, flag) | PATH_RAY_SHADOW_FOR_AO;
  const Spectrum throughput = INTEGRATOR_STATE(state, path, throughput) * surface_shader_alpha(sd);

  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, render_pixel_index) = INTEGRATOR_STATE(
      state, path, render_pixel_index);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_offset) = INTEGRATOR_STATE(
      state, path, rng_offset);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, rng_pixel) = INTEGRATOR_STATE(
      state, path, rng_pixel);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, sample) = INTEGRATOR_STATE(
      state, path, sample);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, visibility) = INTEGRATOR_STATE(
      state, path, visibility);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, flag) = shadow_flag;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, bounce) = bounce;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, transparent_bounce) = transparent_bounce;
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, volume_bounds_bounce) = INTEGRATOR_STATE(
      state, path, volume_bounds_bounce);
  INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, throughput) = throughput;

  if (kernel_data.kernel_features & KERNEL_FEATURE_AO_ADDITIVE) {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_path, unshadowed_throughput) = ao_weight;
  }
#  if defined(__KERNEL_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      kernel_data.integrator.use_guiding &&
      (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_ADRRS_SPLIT) != 0)
  {
    INTEGRATOR_STATE_WRITE(shadow_state, shadow_guiding, split_clamp_scale) = INTEGRATOR_STATE(
        state, path, split_clamp_scale);
  }
#  endif
}
#endif /* defined(__AO__) */

template<uint64_t node_feature_mask,
         DeviceKernel current_kernel = DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE>
ccl_device int integrate_surface(KernelGlobals kg,
                                 IntegratorState state,
                                 ccl_global float *ccl_restrict render_buffer)

{
  PROFILING_INIT_FOR_SHADER(kg, PROFILING_SHADE_SURFACE_SETUP);

  /* Setup shader data. */
  ShaderData sd;
  integrate_surface_shader_setup(kg, state, &sd);
  PROFILING_SHADER(sd.object, sd.shader);

  int continue_path_label = 0;

  const PathRayVisibility path_visibility = INTEGRATOR_STATE(state, path, visibility);
  const uint32_t path_flag = INTEGRATOR_STATE(state, path, flag);

  /* Skip most work for volume bounding surface. */
#ifdef __VOLUME__
  if (!(sd.shader_flag & SD_HAS_ONLY_VOLUME)) {
#endif
#if defined(__KERNEL_GPU__) && defined(__KERNEL_GUIDING__)
    const bool is_adrrs_split_branch =
        (kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding &&
        (path_flag & PATH_RAY_ADRRS_SPLIT_BRANCH) != 0u;
#else
    const bool is_adrrs_split_branch = false;
#endif
#ifdef __SUBSURFACE__
    /* Can skip shader evaluation for BSSRDF exit point without bump mapping. */
    if (!(path_flag & PATH_RAY_SUBSURFACE) || ((sd.shader_flag & SD_HAS_BSSRDF_BUMP)))
#endif
    {
      /* Evaluate shader. */
      PROFILING_EVENT(PROFILING_SHADE_SURFACE_EVAL);
      surface_shader_eval<node_feature_mask>(kg,
                                             state,
                                             &sd,
                                             is_adrrs_split_branch ? nullptr : render_buffer,
                                             path_visibility,
                                             path_flag);
    }

    if (sd.runtime_flag & SR_CACHE_MISS) {
      return LABEL_CACHE_MISS;
    }

#if defined(__KERNEL_GPU__) && defined(__KERNEL_GUIDING__)
    int split_i = 0;
    int actual_splits = 1;
    if (is_adrrs_split_branch) {
      actual_splits = adrrs_unpack_split_count(path_flag);
      split_i = adrrs_unpack_split_index(INTEGRATOR_STATE(state, path, mnee));
      INTEGRATOR_STATE_WRITE(state, path, flag) = path_flag & ~PATH_RAY_ADRRS_SPLIT_MASK;
      INTEGRATOR_STATE_WRITE(state, path, mnee) &= (uint8_t)~PATH_MNEE_ADRRS_SPLIT_INDEX_MASK;
    }
#endif

#ifdef __SPECTRAL__
    if (!is_adrrs_split_branch && (sd.runtime_flag & SR_BSDF_HAS_DISPERSION)) {
      update_path_throughput_for_dispersion(kg, state, sd.rand_wavelength);
    }
#endif

    if (!is_adrrs_split_branch) {
      /* After shader evaluation, in case of texture cache miss. */
      guiding_record_surface_segment(kg, state, &sd);
    }

#ifdef __SUBSURFACE__
    if (!is_adrrs_split_branch && (path_flag & PATH_RAY_SUBSURFACE)) {
      /* When coming from inside subsurface scattering, setup a diffuse
       * closure to perform lighting at the exit point. */
      subsurface_shader_data_setup(kg, &sd);
      INTEGRATOR_STATE_WRITE(state, path, flag) &= ~PATH_RAY_SUBSURFACE;
    }
    else
#endif
    {
      /* Filter closures. */
      surface_shader_prepare_closures(kg, state, &sd, path_visibility);

      if (!is_adrrs_split_branch) {
        /* Evaluate holdout. */
        if (!integrate_surface_holdout(kg, state, &sd, render_buffer)) {
          return LABEL_NONE;
        }

        /* Write emission. */
        if (sd.runtime_flag & SR_EMISSION) {
          integrate_surface_emission(kg, state, &sd, render_buffer);
        }

        /* Perform path termination. Most paths have already been terminated in
         * the intersect_closest kernel, this is just for emission and for dividing
         * throughput by the probability at the right moment.
         *
         * Also ensure we don't do it twice for SSS at both the entry and exit point. */
        if (integrate_surface_terminate(state, path_flag)) {
          return LABEL_NONE;
        }

        /* Write render passes. */
#ifdef __PASSES__
        PROFILING_EVENT(PROFILING_SHADE_SURFACE_PASSES);
        film_write_data_passes(kg, state, path_flag, &sd, render_buffer);
#endif

#ifdef __DENOISING_FEATURES__
        film_write_denoising_features_surface(kg, state, path_flag, &sd, render_buffer);
#endif
      }
    }

    /* Apply consistent path-space roughness regularization AFTER denoising AOV writes
     * and BEFORE guiding / NEE / BSDF bounce so AOVs stay unmollified and MIS stays exact. */
    integrate_surface_regularize_closures(kg, state, &sd);

    /* Load random number state. */
    RNGState rng_state;
    path_state_rng_load(state, &rng_state);

#if defined(__KERNEL_GUIDING__)
    ADRRSDecision adrrs = {1, 1.0f, false, 1.0f, 1.0f, 0.0f};
    if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding && !is_adrrs_split_branch)
    {
      /* Stage 1 (Pre-NEE ADRRS): lock reference energy on bounce 0 and terminate low-importance
       * bounce >= 1 paths BEFORE vMF guiding setup and NEE shadow rays to avoid wasted work. */
      adrrs = adrrs_evaluate_surface_continuation(kg, state, &sd, &rng_state, path_flag);
      if (adrrs.num_splits == 0) {
        return LABEL_NONE;
      }
      if (adrrs.rr_inv_weight != 1.0f) {
        INTEGRATOR_STATE_WRITE(state, path, throughput) *= adrrs.rr_inv_weight;
        if (kernel_data.integrator.train_guiding) {
          INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) *= adrrs.rr_inv_weight;
        }
      }
    }

    GuidingSurfaceDist guiding_dist;
    guiding_dist.valid = false;
    guiding_dist.alpha = 0.0f;
    guiding_dist.non_sing_prob = 0.0f;
    if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding)
    {
      if (kernel_data.integrator.use_surface_guiding &&
          (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_SURFACE) != 0)
      {
        surface_shader_prepare_guiding(kg, state, &sd, &guiding_dist);
      }
      if (!is_adrrs_split_branch) {
        guiding_write_debug_passes(kg, state, &sd, render_buffer);
      }
    }
    const ccl_private GuidingSurfaceDist *guiding_dist_ptr = guiding_dist.valid ? &guiding_dist :
                                                                                  nullptr;
#else
    const ccl_private GuidingSurfaceDist *guiding_dist_ptr = nullptr;
#endif
    if (!is_adrrs_split_branch) {
      /* Direct light. */
      PROFILING_EVENT(PROFILING_SHADE_SURFACE_DIRECT_LIGHT);
      const ShaderEvalResult result = integrate_surface_direct_light<node_feature_mask>(
          kg, state, &sd, &rng_state, guiding_dist_ptr);
      if (result == SHADER_EVAL_CACHE_MISS) {
#if defined(__KERNEL_GUIDING__)
        if (adrrs.rr_inv_weight != 1.0f) {
          INTEGRATOR_STATE_WRITE(state, path, throughput) /= adrrs.rr_inv_weight;
          if (kernel_data.integrator.train_guiding) {
            INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) /= adrrs.rr_inv_weight;
          }
        }
#endif
        return LABEL_CACHE_MISS;
      }

#if defined(__AO__)
      /* Ambient occlusion pass. */
      if (kernel_data.kernel_features & KERNEL_FEATURE_AO) {
        PROFILING_EVENT(PROFILING_SHADE_SURFACE_AO);
        integrate_surface_ao(kg, state, &sd, &rng_state);
      }
#endif
    }

    PROFILING_EVENT(PROFILING_SHADE_SURFACE_INDIRECT_LIGHT);
#if defined(__KERNEL_GUIDING__)
#  if defined(__KERNEL_GPU__)
    /* GPU Stage 2 (Post-NEE ADRRS): hand split requests off to dedicated
     * DEVICE_KERNEL_INTEGRATOR_ADRRS_SPLIT so SHADE_SURFACE carries zero split loop, zero
     * integrator_state_copy_only(), and zero pool-allocation atomics. */
    int split_i_arg = 0;
    int actual_splits_arg = 1;
    uint32_t split_seed = 0u;
    if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding)
    {
      if (!is_adrrs_split_branch && adrrs.num_splits > 1) {
        const uint32_t cur_flag = INTEGRATOR_STATE(state, path, flag);
        INTEGRATOR_STATE_WRITE(state, path, flag) =
            (cur_flag & ~PATH_RAY_ADRRS_SPLIT_MASK) |
            adrrs_pack_split_request_flags(
                adrrs.num_splits,
                current_kernel == DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE);
        return LABEL_ADRRS_SPLIT;
      }

      split_i_arg = split_i;
      actual_splits_arg = actual_splits;
      split_seed =
          (actual_splits > 1) ?
              adrrs_gpu_split_seed(INTEGRATOR_STATE(state, path, render_pixel_index),
                                   INTEGRATOR_STATE(state, path, sample),
                                   INTEGRATOR_STATE(state, path, bounce),
                                   rng_state.rng_offset) :
              0u;
    }
    float sampled_alpha = 0.0f;
    continue_path_label = integrate_surface_bsdf_bssrdf_bounce(kg,
                                                                 state,
                                                                 &sd,
                                                                 &rng_state,
                                                                 guiding_dist_ptr,
                                                                 &sampled_alpha,
                                                                 split_i_arg,
                                                                 actual_splits_arg,
                                                                 split_seed);
    if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding)
    {
      if (!is_adrrs_split_branch && adrrs.defer_rr_post_bsdf) {
        continue_path_label = adrrs_apply_post_bsdf_rr(
            kg, state, &sd, &rng_state, &adrrs, continue_path_label, sampled_alpha);
      }
      if (kernel_data.integrator.train_guiding && split_i > 0) {
        /* Only split_i == 0 splats radiance back into this vertex's GuidingWriteStats so
         * num_queries:splat remains 1:1 (zero irradiance inflation feedback), while prev_cell_idx
         * stays intact for exact P3.2 Light-Tree forward-MIS visibility parity. */
        INTEGRATOR_STATE_WRITE(state, guiding, prev_trans_over_pdf) = 0.0f;
      }
    }
#  else
    /* Stage 2 (Post-NEE ADRRS): CPU DFS split stack stored on ThreadKernelGlobalsCPU. */
    int actual_splits = 1;
    if (adrrs.num_splits > 1) {
      const int avail = adrrs_cpu_split_stack_avail(kg);
      const int granted = min(adrrs.num_splits - 1, avail);
      actual_splits = 1 + granted;
    }
    IntegratorSplitBranchCPU *adrrs_pre_bounce =
        (actual_splits > 1) ? &kg->adrrs_split_stack[ADRRS_CPU_SPLIT_STACK_SIZE] : nullptr;

    const uint32_t parent_rng_pixel = rng_state.rng_pixel;
    const int parent_bounce = INTEGRATOR_STATE(state, path, bounce);
    const uint32_t split_seed =
        (actual_splits > 1) ?
            hash_hp_seeded_uint(parent_rng_pixel,
                                ((uint32_t)parent_bounce * 0x9E3779B9u) ^
                                    ((uint32_t)rng_state.rng_offset * 0x85EBCA6Bu) ^ 0xD1B54A35u) :
            0u;
    if (actual_splits > 1) {
      const float inv_splits = 1.0f / (float)actual_splits;
      INTEGRATOR_STATE_WRITE(state, path, throughput) *= inv_splits;
      INTEGRATOR_STATE_WRITE(state, path, split_clamp_scale) *= inv_splits;
#    ifdef __DENOISING_FEATURES__
      if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_DENOISING_FEATURES) {
        const Spectrum dft = INTEGRATOR_STATE(state, path, denoising_feature_throughput);
        INTEGRATOR_STATE_WRITE(state, path, denoising_feature_throughput) = dft * inv_splits;
      }
#    endif
      adrrs_snapshot_cpu_state(kg, state, adrrs_pre_bounce);
    }

    for (int split_i = actual_splits - 1; split_i >= 0; --split_i) {
      IntegratorState target_state = state;
      RNGState branch_rng = rng_state;

      if (split_i > 0) {
        branch_rng.rng_pixel = adrrs_branch_rng_pixel(
            parent_rng_pixel, split_i, parent_bounce, rng_state.rng_offset);
        if (split_i < actual_splits - 1) {
          adrrs_restore_cpu_state(kg, state, adrrs_pre_bounce);
        }
        INTEGRATOR_STATE_WRITE(target_state, path, rng_pixel) = branch_rng.rng_pixel;
        /* Preserve PATH_RAY_VOLUME_PRIMARY_TRANSMIT on all split branches: throughput (and
         * transparent alpha) is already scaled by 1 / actual_splits, so stripping it would drop
         * (K-1)/K of transmitted surface energy from VSPG pass_volume_transmit and misclassify
         * subsequent fog scatters into pass_volume_scatter. */
#    ifdef __MNEE__
        INTEGRATOR_STATE_WRITE(target_state, path, mnee) &= ~PATH_MNEE_SAMPLED;
#    endif
      }
      else if (actual_splits > 1) {
        adrrs_restore_cpu_state(kg, state, adrrs_pre_bounce);
      }

      float sampled_alpha = 0.0f;
      int branch_label = integrate_surface_bsdf_bssrdf_bounce(kg,
                                                              target_state,
                                                              &sd,
                                                              &branch_rng,
                                                              guiding_dist_ptr,
                                                              &sampled_alpha,
                                                              split_i,
                                                              actual_splits,
                                                              split_seed);

      if (split_i == 0 && adrrs.defer_rr_post_bsdf) {
        branch_label = adrrs_apply_post_bsdf_rr(
            kg, state, &sd, &rng_state, &adrrs, branch_label, sampled_alpha);
      }

      if (split_i > 0) {
        /* Only split_i == 0 splats radiance back into this vertex's GuidingWriteStats so
         * num_queries:splat remains 1:1 (zero irradiance inflation feedback), while prev_cell_idx
         * stays intact for exact P3.2 Light-Tree forward-MIS visibility parity. */
        if (kernel_data.integrator.train_guiding) {
          INTEGRATOR_STATE_WRITE(target_state, guiding, prev_trans_over_pdf) = 0.0f;
        }

#    ifdef __VOLUME__
        if (branch_label & LABEL_TRANSMIT) {
          volume_stack_enter_exit<false>(kg, target_state, &sd);
        }
#    endif

        DeviceKernel child_kernel = DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST;
        if (branch_label == LABEL_NONE) {
          child_kernel = (DeviceKernel)0;
        }
#    ifdef __SHADOW_LINKING__
        else if ((branch_label & (LABEL_TRANSPARENT | LABEL_SUBSURFACE_SCATTER)) == 0 &&
                 shadow_linking_scene_need_shadow_ray(kg))
        {
          child_kernel = DEVICE_KERNEL_INTEGRATOR_INTERSECT_DEDICATED_LIGHT;
        }
#    endif
        else if (INTEGRATOR_STATE(target_state, path, flag) & PATH_RAY_SUBSURFACE) {
          child_kernel = DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE;
        }

        if (child_kernel != (DeviceKernel)0) {
          INTEGRATOR_STATE_WRITE(target_state, path, queued_kernel) = (uint16_t)child_kernel;
          adrrs_snapshot_cpu_state(
              kg, target_state, &kg->adrrs_split_stack[kg->adrrs_split_stack_top++]);
        }
      }
      else {
        continue_path_label = branch_label;
      }
    }
#  endif /* __KERNEL_GPU__ */
#else
    continue_path_label = integrate_surface_bsdf_bssrdf_bounce(
        kg, state, &sd, &rng_state, guiding_dist_ptr);
#endif
#ifdef __VOLUME__
  }
  else {
    if (integrate_surface_terminate(state, path_flag)) {
      return LABEL_NONE;
    }

#  ifdef __DENOISING_FEATURES__
    film_write_denoising_features_surface_volume(kg, state, &sd, render_buffer);
#  endif

    PROFILING_EVENT(PROFILING_SHADE_SURFACE_INDIRECT_LIGHT);
    continue_path_label = integrate_surface_volume_only_bounce(state, &sd);
  }

  if (continue_path_label & LABEL_TRANSMIT) {
    /* Enter/Exit volume. */
    volume_stack_enter_exit<false>(kg, state, &sd);
  }
#endif

  return continue_path_label;
}

template<DeviceKernel current_kernel>
ccl_device_forceinline void integrator_shade_surface_next_kernel(IntegratorState state)
{
  if (INTEGRATOR_STATE(state, path, flag) & PATH_RAY_SUBSURFACE) {
    integrator_path_next(state, current_kernel, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE);
  }
  else {
    kernel_assert(INTEGRATOR_STATE(state, ray, tmax) != 0.0f);
    integrator_path_next(state, current_kernel, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST);
  }
}

template<uint64_t node_feature_mask = KERNEL_FEATURE_NODE_MASK_SURFACE &
                                      ~KERNEL_FEATURE_NODE_RAYTRACE,
         DeviceKernel current_kernel = DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE>
ccl_device_forceinline void integrator_shade_surface(KernelGlobals kg,
                                                     IntegratorState state,
                                                     ccl_global float *ccl_restrict render_buffer)
{
  const int continue_path_label = integrate_surface<node_feature_mask, current_kernel>(
      kg, state, render_buffer);
  if (continue_path_label == LABEL_CACHE_MISS) {
    integrator_path_cache_miss_sorted(state, current_kernel);
    return;
  }

#ifdef __MNEE__
  /* Cleanup MNEE flag and shadow path if it was not reused for shadow trace. */
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MNEE) &&
      (INTEGRATOR_STATE(state, path, mnee) & PATH_MNEE_SAMPLED))
  {
    INTEGRATOR_STATE_WRITE(state, path, mnee) &= ~PATH_MNEE_SAMPLED;

    const IntegratorShadowState shadow_state = integrator_state_get_mnee_shadow_state(state);
    if (INTEGRATOR_STATE(shadow_state, shadow_path, queued_kernel) ==
        DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING)
    {
      integrator_shadow_path_terminate(shadow_state,
                                       DEVICE_KERNEL_INTEGRATOR_SHADOW_PATH_MNEE_PENDING);
    }
  }
#endif

#if defined(__KERNEL_GPU__) && defined(__KERNEL_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      kernel_data.integrator.use_guiding && continue_path_label == LABEL_ADRRS_SPLIT)
  {
    integrator_path_next(state, current_kernel, DEVICE_KERNEL_INTEGRATOR_ADRRS_SPLIT);
    return;
  }
#endif

  if (continue_path_label == LABEL_NONE) {
    integrator_path_terminate(kg, state, render_buffer, current_kernel);
    return;
  }

#ifdef __SHADOW_LINKING__
  /* No need to cast shadow linking rays at a transparent bounce: the lights will be accumulated
   * via the main path in this case. BSSRDF bounces continue with intersect_subsurface. */
  if ((continue_path_label & (LABEL_TRANSPARENT | LABEL_SUBSURFACE_SCATTER)) == 0) {
    if (shadow_linking_schedule_intersection_kernel<current_kernel>(kg, state)) {
      return;
    }
  }
#endif

  integrator_shade_surface_next_kernel<current_kernel>(state);
}

ccl_device_forceinline void integrator_shade_surface_raytrace(
    KernelGlobals kg, IntegratorState state, ccl_global float *ccl_restrict render_buffer)
{
  integrator_shade_surface<KERNEL_FEATURE_NODE_MASK_SURFACE,
                           DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE>(
      kg, state, render_buffer);
}

CCL_NAMESPACE_END
