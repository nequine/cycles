/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "kernel/bvh/bvh.h"

#include "kernel/closure/volume.h"
#include "kernel/geom/object.h"

#include "kernel/integrator/guiding.h"
#include "kernel/integrator/path_state.h"
#include "kernel/sample/mapping.h"

#include "util/color.h"
#include "util/half.h"

CCL_NAMESPACE_BEGIN

#ifdef __SUBSURFACE__

/* Random walk subsurface scattering.
 *
 * "Practical and Controllable Subsurface Scattering for Production Path
 *  Tracing". Matt Jen-Yuan Chiang, Peter Kutz, Brent Burley. SIGGRAPH 2016. */

/* Support for anisotropy from:
 * "Path Traced Subsurface Scattering using Anisotropic Phase Functions
 * and Non-Exponential Free Flights".
 * Magnus Wrenninge, Ryusuke Villemin, Christophe Hery.
 * https://graphics.pixar.com/library/PathTracedSubsurface/ */

ccl_device void subsurface_random_walk_remap(const float albedo,
                                             const float d,
                                             const float g,
                                             ccl_private float *sigma_t,
                                             ccl_private float *alpha)
{
  /* Compute attenuation and scattering coefficients from albedo. */
  const float g2 = g * g;
  const float g3 = g2 * g;
  const float g4 = g3 * g;
  const float g5 = g4 * g;
  const float g6 = g5 * g;
  const float g7 = g6 * g;

  const float A = 1.8260523782f + -1.28451056436f * g + -1.79904629312f * g2 +
                  9.19393289202f * g3 + -22.8215585862f * g4 + 32.0234874259f * g5 +
                  -23.6264803333f * g6 + 7.21067002658f * g7;
  const float B = 4.98511194385f +
                  0.127355959438f *
                      expf(31.1491581433f * g + -201.847017512f * g2 + 841.576016723f * g3 +
                           -2018.09288505f * g4 + 2731.71560286f * g5 + -1935.41424244f * g6 +
                           559.009054474f * g7);
  const float C = 1.09686102424f + -0.394704063468f * g + 1.05258115941f * g2 +
                  -8.83963712726f * g3 + 28.8643230661f * g4 + -46.8802913581f * g5 +
                  38.5402837518f * g6 + -12.7181042538f * g7;
  const float D = 0.496310210422f + 0.360146581622f * g + -2.15139309747f * g2 +
                  17.8896899217f * g3 + -55.2984010333f * g4 + 82.065982243f * g5 +
                  -58.5106008578f * g6 + 15.8478295021f * g7;
  const float E = 4.23190299701f +
                  0.00310603949088f *
                      expf(76.7316253952f * g + -594.356773233f * g2 + 2448.8834203f * g3 +
                           -5576.68528998f * g4 + 7116.60171912f * g5 + -4763.54467887f * g6 +
                           1303.5318055f * g7);
  const float F = 2.40602999408f + -2.51814844609f * g + 9.18494908356f * g2 +
                  -79.2191708682f * g3 + 259.082868209f * g4 + -403.613804597f * g5 +
                  302.85712436f * g6 + -87.4370473567f * g7;

  const float blend = powf(albedo, 0.25f);

  *alpha = (1.0f - blend) * A * powf(atanf(B * albedo), C) +
           blend * D * powf(atanf(E * albedo), F);
  *alpha = clamp(*alpha, 0.0f, 0.999999f);  // because of numerical precision

  const float sigma_t_prime = 1.0f / fmaxf(d, 1e-16f);
  *sigma_t = sigma_t_prime / (1.0f - g);
}

/* Mapping from subsurface color and anisotropy to single scatter albedo, taken from
 * "A Hitchhiker's Guide to Multiple Scattering" by Eugene d'Eon, v0.3.2 Eq (53.7),
 * https://eugenedeon.com/hitchhikers
 */
ccl_device void subsurface_random_walk_remap(const Spectrum color,
                                             const Spectrum radius,
                                             const float g,
                                             ccl_private Spectrum *sigma_t,
                                             ccl_private Spectrum *alpha)
{
  const Spectrum s_sq = sqr(4.20863f * color -
                            sqrt(9.59217f + 41.6808f * color + 17.7126f * sqr(color)) + 4.09712f);
  *alpha = safe_divide(1.0f - s_sq, 1.0f - g * s_sq);

  /* Clamp to avoid numerical issues. */
  *alpha = clamp(*alpha, zero_spectrum(), make_spectrum(0.999999f));

  *sigma_t = reciprocal(max(radius, make_spectrum(1e-16f)));
}

ccl_device void subsurface_random_walk_coefficients(const Spectrum albedo,
                                                    const Spectrum radius,
                                                    const float anisotropy,
                                                    const bool van_de_hulst,
                                                    const bool adjust_throughput,
                                                    ccl_private Spectrum *sigma_t,
                                                    ccl_private Spectrum *alpha,
                                                    ccl_private Spectrum *throughput)
{
  if (van_de_hulst) {
    subsurface_random_walk_remap(albedo, radius, anisotropy, sigma_t, alpha);
  }
  else {
    FOREACH_SPECTRUM_CHANNEL (i) {
      subsurface_random_walk_remap(GET_SPECTRUM_CHANNEL(albedo, i),
                                   GET_SPECTRUM_CHANNEL(radius, i),
                                   anisotropy,
                                   &GET_SPECTRUM_CHANNEL(*sigma_t, i),
                                   &GET_SPECTRUM_CHANNEL(*alpha, i));
    }
  }

  /* Throughput already contains closure weight at this point, which includes the
   * albedo, as well as closure mixing and Fresnel weights. Divide out the albedo
   * which will be added through scattering (only on initial entry bounce == 0). */
  if (adjust_throughput) {
    *throughput = safe_divide_color(*throughput, albedo);
  }

  /* With low albedo values (like 0.025) we get diffusion_length 1.0 and
   * infinite phase functions. To avoid a sharp discontinuity as we go from
   * such values to 0.0, increase alpha and reduce the throughput to compensate. */
  const float min_alpha = 0.2f;
  FOREACH_SPECTRUM_CHANNEL (i) {
    if (GET_SPECTRUM_CHANNEL(*alpha, i) < min_alpha) {
      if (adjust_throughput) {
        GET_SPECTRUM_CHANNEL(*throughput, i) *= GET_SPECTRUM_CHANNEL(*alpha, i) / min_alpha;
      }
      GET_SPECTRUM_CHANNEL(*alpha, i) = min_alpha;
    }
  }
}

/* References for Dwivedi sampling:
 *
 * [1] "A Zero-variance-based Sampling Scheme for Monte Carlo Subsurface Scattering"
 * by Jaroslav Křivánek and Eugene d'Eon (SIGGRAPH 2014)
 * https://cgg.mff.cuni.cz/~jaroslav/papers/2014-zerovar/
 *
 * [2] "Improving the Dwivedi Sampling Scheme"
 * by Johannes Meng, Johannes Hanika, and Carsten Dachsbacher (EGSR 2016)
 * https://cg.ivd.kit.edu/1951.php
 *
 * [3] "Zero-Variance Theory for Efficient Subsurface Scattering"
 * by Eugene d'Eon and Jaroslav Křivánek (SIGGRAPH 2020)
 * https://iliyan.com/publications/RenderingCourse2020
 */

ccl_device_forceinline float eval_phase_dwivedi(const float v,
                                                const float phase_log,
                                                const float cos_theta)
{
  /* Eq. 9 from [2] using precomputed log((v + 1) / (v - 1)) */
  return 1.0f / ((v - cos_theta) * phase_log);
}

ccl_device_forceinline float sample_phase_dwivedi(const float v,
                                                  const float phase_log,
                                                  const float rand)
{
  /* Based on Eq. 10 from [2]: `v - (v + 1) * pow((v - 1) / (v + 1), rand)`
   * Since we're already pre-computing `phase_log = log((v + 1) / (v - 1))` for the evaluation,
   * we can implement the power function like this. */
  return v - (v + 1.0f) * expf(-rand * phase_log);
}

ccl_device_forceinline float diffusion_length_dwivedi(const float alpha)
{
  /* Eq. 67 from [3] */
  return 1.0f / sqrtf(1.0f - powf(alpha, 2.44294f - 0.0215813f * alpha + 0.578637f / alpha));
}

ccl_device_forceinline float3 direction_from_cosine(const float3 D,
                                                    const float cos_theta,
                                                    const float randv)
{
  const float phi = M_2PI_F * randv;
  const float3 dir = spherical_cos_to_direction(cos_theta, phi);

  float3 T;
  float3 B;
  make_orthonormals(D, &T, &B);
  return to_global(dir, T, B, D);
}

ccl_device_forceinline Spectrum subsurface_random_walk_pdf(Spectrum sigma_t,
                                                           const float t,
                                                           bool hit,
                                                           ccl_private Spectrum *transmittance)
{
  const Spectrum T = volume_color_transmittance(sigma_t, t);
  if (transmittance) {
    *transmittance = T;
  }
  return hit ? T : sigma_t * T;
}

/* Define the below variable to get the similarity code active,
 * and the value represents the cutoff level */
#  define SUBSURFACE_RANDOM_WALK_SIMILARITY_LEVEL 9

enum SubsurfaceWalkStatus {
  SUBSURFACE_WALK_TERMINATED = 0,
  SUBSURFACE_WALK_HIT = 1,
  SUBSURFACE_WALK_CONTINUE = 2,
};

#  define SUBSURFACE_WALK_BOUNCE_MASK 0xffffu
#  define SUBSURFACE_WALK_HAS_OPPOSITE (1u << 16u)
#  define SUBSURFACE_STACK_EMPTY 0xffffffffu
#  define SUBSURFACE_STACK_SHADER_NONE 0xffffffffu
#  define SUBSURFACE_STACK_OBJ_MASK 0x00ffffffu

ccl_device_forceinline uint32_t subsurface_stack_pack(const int obj, const int16_t prio)
{
  const uint32_t biased_prio = uint32_t(clamp(int(prio), -128, 127) + 128);
  return (biased_prio << 24u) | (uint32_t(obj) & SUBSURFACE_STACK_OBJ_MASK);
}

ccl_device_forceinline int subsurface_stack_obj(const uint32_t entry)
{
  return int(entry & SUBSURFACE_STACK_OBJ_MASK);
}

ccl_device_forceinline uint32_t subsurface_stack_prio(const uint32_t entry)
{
  return entry >> 24u;
}

/* Register-only 4-entry priority stack (zero dynamic array indexing -> zero GPU stack spill).
 * Tracks both (prio, object) and the entered face shader index so multi-material nested SSS
 * meshes load the exact entered material's KernelSubsurfaceProxy across medium transitions. */
struct SubsurfacePriorityStack4 {
  uint32_t s0;
  uint32_t s1;
  uint32_t s2;
  uint32_t s3;
  uint32_t sh0;
  uint32_t sh1;
  uint32_t sh2;
  uint32_t sh3;
};

ccl_device_forceinline int subsurface_stack4_active(const SubsurfacePriorityStack4 st,
                                                    ccl_private int &out_shader)
{
  uint32_t best = st.s0;
  uint32_t best_sh = st.sh0;
  if (st.s1 != SUBSURFACE_STACK_EMPTY &&
      subsurface_stack_prio(st.s1) >= subsurface_stack_prio(best))
  {
    best = st.s1;
    best_sh = st.sh1;
  }
  if (st.s2 != SUBSURFACE_STACK_EMPTY &&
      subsurface_stack_prio(st.s2) >= subsurface_stack_prio(best))
  {
    best = st.s2;
    best_sh = st.sh2;
  }
  if (st.s3 != SUBSURFACE_STACK_EMPTY &&
      subsurface_stack_prio(st.s3) >= subsurface_stack_prio(best))
  {
    best = st.s3;
    best_sh = st.sh3;
  }
  out_shader = (best_sh == SUBSURFACE_STACK_SHADER_NONE) ? -1 : int(best_sh);
  return subsurface_stack_obj(best);
}

ccl_device_forceinline int subsurface_stack4_active_object(const SubsurfacePriorityStack4 st)
{
  int dummy_shader = -1;
  return subsurface_stack4_active(st, dummy_shader);
}

ccl_device_forceinline void subsurface_stack4_push(
    ccl_private SubsurfacePriorityStack4 &st,
    const int obj,
    const int16_t prio,
    const uint32_t shader = SUBSURFACE_STACK_SHADER_NONE)
{
  if ((st.s0 != SUBSURFACE_STACK_EMPTY && subsurface_stack_obj(st.s0) == obj) ||
      (st.s1 != SUBSURFACE_STACK_EMPTY && subsurface_stack_obj(st.s1) == obj) ||
      (st.s2 != SUBSURFACE_STACK_EMPTY && subsurface_stack_obj(st.s2) == obj) ||
      (st.s3 != SUBSURFACE_STACK_EMPTY && subsurface_stack_obj(st.s3) == obj))
  {
    return;
  }
  const uint32_t entry = subsurface_stack_pack(obj, prio);
  if (st.s1 == SUBSURFACE_STACK_EMPTY) {
    st.s1 = entry;
    st.sh1 = shader;
  }
  else if (st.s2 == SUBSURFACE_STACK_EMPTY) {
    st.s2 = entry;
    st.sh2 = shader;
  }
  else if (st.s3 == SUBSURFACE_STACK_EMPTY) {
    st.s3 = entry;
    st.sh3 = shader;
  }
  else {
    /* Replace lowest-priority slot among s1..s3 if incoming medium has higher/equal priority.
     * Never evict s0 (the outermost enclosing boundary medium) so >4 nested translucent overlaps
     * cannot prematurely trigger pop_res == 2 (exit-to-air) on an internal interface. */
    const uint32_t p1 = subsurface_stack_prio(st.s1);
    const uint32_t p2 = subsurface_stack_prio(st.s2);
    const uint32_t p3 = subsurface_stack_prio(st.s3);
    const uint32_t pn = subsurface_stack_prio(entry);
    uint32_t pmin = p1;
    int min_slot = 1;
    if (p2 < pmin) {
      pmin = p2;
      min_slot = 2;
    }
    if (p3 < pmin) {
      pmin = p3;
      min_slot = 3;
    }
    if (pn >= pmin) {
      if (min_slot == 1) {
        st.s1 = entry;
        st.sh1 = shader;
      }
      else if (min_slot == 2) {
        st.s2 = entry;
        st.sh2 = shader;
      }
      else {
        st.s3 = entry;
        st.sh3 = shader;
      }
    }
  }
}

/* Returns: 0 = not found, 1 = popped (stack still non-empty), 2 = popped (stack now empty -> air). */
ccl_device_forceinline int subsurface_stack4_pop(ccl_private SubsurfacePriorityStack4 &st,
                                                 const int obj)
{
  if (st.s0 != SUBSURFACE_STACK_EMPTY && subsurface_stack_obj(st.s0) == obj) {
    st.s0 = st.s1;
    st.s1 = st.s2;
    st.s2 = st.s3;
    st.s3 = SUBSURFACE_STACK_EMPTY;
    st.sh0 = st.sh1;
    st.sh1 = st.sh2;
    st.sh2 = st.sh3;
    st.sh3 = SUBSURFACE_STACK_SHADER_NONE;
    return (st.s0 == SUBSURFACE_STACK_EMPTY) ? 2 : 1;
  }
  if (st.s1 != SUBSURFACE_STACK_EMPTY && subsurface_stack_obj(st.s1) == obj) {
    st.s1 = st.s2;
    st.s2 = st.s3;
    st.s3 = SUBSURFACE_STACK_EMPTY;
    st.sh1 = st.sh2;
    st.sh2 = st.sh3;
    st.sh3 = SUBSURFACE_STACK_SHADER_NONE;
    return 1;
  }
  if (st.s2 != SUBSURFACE_STACK_EMPTY && subsurface_stack_obj(st.s2) == obj) {
    st.s2 = st.s3;
    st.s3 = SUBSURFACE_STACK_EMPTY;
    st.sh2 = st.sh3;
    st.sh3 = SUBSURFACE_STACK_SHADER_NONE;
    return 1;
  }
  if (st.s3 != SUBSURFACE_STACK_EMPTY && subsurface_stack_obj(st.s3) == obj) {
    st.s3 = SUBSURFACE_STACK_EMPTY;
    st.sh3 = SUBSURFACE_STACK_SHADER_NONE;
    return 1;
  }
  return 0;
}

ccl_device_forceinline KernelSubsurfaceProxy subsurface_fetch_prim_proxy(
    KernelGlobals kg, const int hit_obj, const int hit_prim, ccl_private int *out_shader)
{
  if (hit_prim != PRIM_NONE) {
    const int sh = int(kernel_data_fetch(tri_shader, hit_prim) & SHADER_MASK);
    if (out_shader) {
      *out_shader = sh;
    }
    return kernel_data_fetch(shader_sss_proxy, sh);
  }
  if (out_shader) {
    *out_shader = -1;
  }
  return kernel_data_fetch(object_sss_proxy, hit_obj);
}

ccl_device_inline float3 subsurface_hit_world_normal(
    KernelGlobals kg,
    const int hit_object,
    const int hit_prim,
    const float time,
    const ccl_private Transform *ccl_restrict local_itfm = nullptr)
{
  const int position_offset = kernel_data_fetch(objects, hit_object).position_offset;
  const packed_uint3 vindex = kernel_data_fetch(tri_vindex, hit_prim);
  const float3 v0 = float3(kernel_data_fetch(tri_verts, position_offset + vindex.x));
  const float3 v1 = float3(kernel_data_fetch(tri_verts, position_offset + vindex.y));
  const float3 v2 = float3(kernel_data_fetch(tri_verts, position_offset + vindex.z));

  const uint object_flag = kernel_data_fetch(object_flag, hit_object);
  float3 Ng = object_negative_scale_applied(object_flag) ? cross(v2 - v0, v1 - v0) :
                                                           cross(v1 - v0, v2 - v0);
  if (!(object_flag & SD_OBJECT_TRANSFORM_APPLIED)) {
    Transform itfm;
    if (local_itfm != nullptr) {
      itfm = *local_itfm;
    }
    else {
#  ifdef __OBJECT_MOTION__
      object_fetch_transform_motion_test(kg, hit_object, time, &itfm);
#  else
      (void)time;
      itfm = object_fetch_transform(kg, hit_object, OBJECT_INVERSE_TRANSFORM);
#  endif
    }
    Ng = transform_direction_transposed(&itfm, Ng);
  }
  return safe_normalize(Ng);
}

ccl_device_inline void subsurface_load_medium(KernelGlobals kg,
                                              IntegratorState state,
                                              const int active_object,
                                              const int active_shader,
                                              const int entry_object,
                                              ccl_private Spectrum &sigma_t_out,
                                              ccl_private Spectrum &alpha_out,
                                              ccl_private Spectrum &sigma_s_out,
                                              ccl_private float &anisotropy_out,
                                              ccl_private Spectrum &sigma_t_star_out,
                                              ccl_private Spectrum &sigma_s_star_out,
                                              ccl_private float &diffusion_length_out,
                                              ccl_private float &phase_log_out,
                                              ccl_private float &guided_fraction_out)
{
  if (active_object == entry_object) {
    const Spectrum albedo = INTEGRATOR_STATE(state, subsurface, albedo);
    const Spectrum radius = INTEGRATOR_STATE(state, subsurface, radius);
    float anisotropy = INTEGRATOR_STATE(state, subsurface, anisotropy);
    bool van_de_hulst;
    if (anisotropy >= 1.0f) {
      anisotropy -= 2.0f;
      van_de_hulst = anisotropy < 0.0f;
    }
    else {
      van_de_hulst = true;
    }
    Spectrum dummy_tp = one_spectrum();
    subsurface_random_walk_coefficients(
        albedo, radius, anisotropy, van_de_hulst, false, &sigma_t_out, &alpha_out, &dummy_tp);
    anisotropy_out = anisotropy;
  }
  else {
    const KernelSubsurfaceProxy proxy = (active_shader >= 0) ?
                                            kernel_data_fetch(shader_sss_proxy, active_shader) :
                                            kernel_data_fetch(object_sss_proxy, active_object);
    sigma_t_out = max(packed_half3_to_float3(proxy.sigma_t), make_float3(1e-4f, 1e-4f, 1e-4f));
    const float q0 = float(proxy.c0) * (1.0f / 255.0f);
    const float q1 = float(proxy.c1) * (1.0f / 255.0f);
    const float q2 = float(proxy.c2) * (1.0f / 255.0f);
    alpha_out = clamp(make_float3(1.0f - q0 * q0, 1.0f - q1 * q1, 1.0f - q2 * q2),
                      make_spectrum(1e-4f),
                      make_spectrum(0.999999f));
    anisotropy_out = clamp(float(proxy.anisotropy) * (1.0f / 127.0f), -0.99f, 0.99f);
  }

  sigma_s_out = sigma_t_out * alpha_out;
  sigma_s_star_out = sigma_s_out * (1.0f - anisotropy_out);
  sigma_t_star_out = sigma_t_out - sigma_s_out + sigma_s_star_out;
  diffusion_length_out = diffusion_length_dwivedi(fmaxf(reduce_max(alpha_out), 0.2f));
  phase_log_out = logf((diffusion_length_out + 1.0f) / (diffusion_length_out - 1.0f));
  guided_fraction_out = 1.0f - fmaxf(0.5f, powf(fabsf(anisotropy_out), 0.125f));
}

ccl_device_forceinline float subsurface_dwivedi_guided_fraction(const float cur_guided_fraction,
                                                                const float cur_anisotropy,
                                                                const float dwivedi_back_bias)
{
  /* Similarity-scaled anisotropic Dwivedi guiding fraction: smoothly ramp early-bounce
   * Dwivedi usage across weak-to-strong illumination asymmetry (|dwivedi_back_bias| in
   * [0.15, 1.0]) on isotropic or moderately anisotropic SSS (|g| < 0.85, e.g. g = 0.4 skin
   * or g = 0.5 jade), tapering off over |g| in [0.55, 0.85]. Zero perturbation when guiding
   * is off or illumination is near-uniform (|dwivedi_back_bias| <= 0.15). Shared identically
   * in sampling & one-sample MIS PDF, and hoisted out of the random-walk bounce loop. */
  const float abs_bias = fabsf(dwivedi_back_bias);
  const float abs_g = fabsf(cur_anisotropy);
  if (abs_bias > 0.15f && abs_g < 0.85f) {
    const float bias_t = smoothstep(0.15f, 1.0f, abs_bias);
    const float aniso_taper = 1.0f - smoothstep(0.55f, 0.85f, abs_g);
    const float target = (0.50f + 0.25f * saturatef(0.5f * (abs_bias - 1.0f))) * aniso_taper;
    return mix(cur_guided_fraction, fmaxf(cur_guided_fraction, target), bias_t);
  }
  return cur_guided_fraction;
}

ccl_device_inline SubsurfaceWalkStatus subsurface_random_walk(KernelGlobals kg,
                                                              IntegratorState state,
                                                              RNGState rng_state,
                                                              ccl_private Ray &ray,
                                                              ccl_private LocalIntersection &ss_isect,
                                                              const int work_size)
{
  const float3 P = INTEGRATOR_STATE(state, ray, P);
  const float3 D = INTEGRATOR_STATE(state, ray, D);
  const float ray_dP = INTEGRATOR_STATE(state, ray, dP);
  const float time = INTEGRATOR_STATE(state, ray, time);
  const float3 N = INTEGRATOR_STATE(state, subsurface, N);
  const int object = INTEGRATOR_STATE(state, isect, object);
  const int prim = INTEGRATOR_STATE(state, isect, prim);

  MultilevelInstancePath ml_path ccl_optional_struct_init;
  integrator_state_read_isect_multilevel(kg, state, &ml_path);
  const uint64_t target_instance_hash = multilevel_instance_hash(ml_path.inst_entries,
                                                                 ml_path.inst_idx);
  Transform composed_tfm;
  Transform composed_itfm;
  const ccl_private Transform *local_itfm = nullptr;
  if ((kernel_data.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING) &&
      ml_path.inst_idx.x != INSTANCE_LEVEL_NONE)
  {
    multilevel_compose_object_transform(kg,
                                        object,
                                        ml_path.inst_entries,
                                        ml_path.inst_idx,
                                        time,
                                        &composed_tfm,
                                        &composed_itfm);
    local_itfm = &composed_itfm;
  }

#  ifdef __KERNEL_GPU__
  const uint32_t walk_state = INTEGRATOR_STATE(state, subsurface, walk_state);
  const int start_bounce = int(walk_state & SUBSURFACE_WALK_BOUNCE_MASK);
  const int max_steps_per_pass = kernel_data.integrator.subsurface_max_steps_per_pass;
  const int min_paths_for_cap = kernel_data.integrator.subsurface_step_cap_min_paths;
  const bool use_step_cap = (max_steps_per_pass > 0) &&
                            (max_steps_per_pass < BSSRDF_MAX_BOUNCES) &&
                            (work_size == 0 || work_size > min_paths_for_cap);
  const int end_bounce = use_step_cap ? min(BSSRDF_MAX_BOUNCES, start_bounce + max_steps_per_pass) :
                                        BSSRDF_MAX_BOUNCES;
#  else
  (void)work_size;
  const int start_bounce = 0;
#  endif

#  ifdef __KERNEL_GPU__
  if (start_bounce == 0) {
    ray.P = P;
    ray.D = D;
    ray.self.object = object;
    ray.self.prim = prim;
  }
  else {
    ray.P = INTEGRATOR_STATE(state, subsurface, walk_P);
    ray.D = INTEGRATOR_STATE(state, subsurface, walk_D);
    ray.self.object = OBJECT_NONE;
    ray.self.prim = PRIM_NONE;
  }
#  else
  ray.P = P;
  ray.D = D;
  ray.self.object = object;
  ray.self.prim = prim;
#  endif
  ray.tmin = 0.0f;
  ray.tmax = FLT_MAX;
  ray.time = time;
  ray.dP = ray_dP;
  ray.dD = differential_zero_compact();
  ray.self.light_object = OBJECT_NONE;
  ray.self.light_prim = PRIM_NONE;
  ray.self.instance_hash = 0ull;

  Spectrum sigma_t_org;
  Spectrum alpha;
  Spectrum throughput = INTEGRATOR_STATE(state, path, throughput);
  float anisotropy_org;
  {
    const Spectrum albedo = INTEGRATOR_STATE(state, subsurface, albedo);
    const Spectrum radius = INTEGRATOR_STATE(state, subsurface, radius);
    float anisotropy = INTEGRATOR_STATE(state, subsurface, anisotropy);
    bool van_de_hulst;
    if (anisotropy >= 1.0f) {
      anisotropy -= 2.0f;
      van_de_hulst = anisotropy < 0.0f;
    }
    else {
      van_de_hulst = true;
    }
    subsurface_random_walk_coefficients(albedo,
                                        radius,
                                        anisotropy,
                                        van_de_hulst,
                                        start_bounce == 0,
                                        &sigma_t_org,
                                        &alpha,
                                        &throughput);
    anisotropy_org = anisotropy;
  }
  if (start_bounce == 0) {
    INTEGRATOR_STATE_WRITE(state, subsurface, entry_tp_avg) = fmaxf(
        average(fabs(throughput)), 1.0e-8f);
  }
  Spectrum sigma_s_org = sigma_t_org * alpha;

  float diffusion_length = diffusion_length_dwivedi(reduce_max(alpha));
  if (diffusion_length == 1.0f) {
    return SUBSURFACE_WALK_TERMINATED;
  }

  float phase_log = logf((diffusion_length + 1.0f) / (diffusion_length - 1.0f));

  path_state_rng_scramble(&rng_state, 0xdeadbeef);
#  ifdef __KERNEL_GPU__
  rng_state.rng_offset += uint32_t(start_bounce) * PRNG_BOUNCE_NUM;
#  endif

  /* Nested SSS group state (compile-time dead-code eliminated on Metal when
   * kernel_data.bvh.have_sss_groups == 0). */
  const uint16_t group_index = kernel_data.bvh.have_sss_groups ?
                                   kernel_data_fetch(object_sss_proxy, object).group_index :
                                   0u;
  SubsurfacePriorityStack4 priority_stack;
  int active_object = object;
  int active_shader = -1;
  if (kernel_data.bvh.have_sss_groups && group_index > 0u) {
#  ifdef __KERNEL_GPU__
    if (start_bounce > 0) {
      const uint4 saved_stack = INTEGRATOR_STATE(state, subsurface, walk_stack);
      const uint4 saved_shaders = INTEGRATOR_STATE(state, subsurface, walk_stack_shaders);
      priority_stack.s0 = saved_stack.x;
      priority_stack.s1 = saved_stack.y;
      priority_stack.s2 = saved_stack.z;
      priority_stack.s3 = saved_stack.w;
      priority_stack.sh0 = saved_shaders.x;
      priority_stack.sh1 = saved_shaders.y;
      priority_stack.sh2 = saved_shaders.z;
      priority_stack.sh3 = saved_shaders.w;
      active_object = subsurface_stack4_active(priority_stack, active_shader);
    }
    else
#  endif
    {
      priority_stack.s0 = subsurface_stack_pack(
          object, kernel_data_fetch(object_sss_proxy, object).priority);
      priority_stack.s1 = SUBSURFACE_STACK_EMPTY;
      priority_stack.s2 = SUBSURFACE_STACK_EMPTY;
      priority_stack.s3 = SUBSURFACE_STACK_EMPTY;
      priority_stack.sh0 = SUBSURFACE_STACK_SHADER_NONE;
      priority_stack.sh1 = SUBSURFACE_STACK_SHADER_NONE;
      priority_stack.sh2 = SUBSURFACE_STACK_SHADER_NONE;
      priority_stack.sh3 = SUBSURFACE_STACK_SHADER_NONE;
    }
  }
  else {
    priority_stack.s0 = SUBSURFACE_STACK_EMPTY;
    priority_stack.s1 = SUBSURFACE_STACK_EMPTY;
    priority_stack.s2 = SUBSURFACE_STACK_EMPTY;
    priority_stack.s3 = SUBSURFACE_STACK_EMPTY;
    priority_stack.sh0 = SUBSURFACE_STACK_SHADER_NONE;
    priority_stack.sh1 = SUBSURFACE_STACK_SHADER_NONE;
    priority_stack.sh2 = SUBSURFACE_STACK_SHADER_NONE;
    priority_stack.sh3 = SUBSURFACE_STACK_SHADER_NONE;
  }
  bool skip_scatter_dir = (start_bounce == 0);

  bool hit = false;
  bool terminated = false;
#  ifdef __KERNEL_GPU__
  int yield_bounce = 0;
  bool have_opposite_interface = (start_bounce > 0) &&
                                 ((walk_state & SUBSURFACE_WALK_HAS_OPPOSITE) != 0u);
  float opposite_distance = (start_bounce > 0) ?
                                INTEGRATOR_STATE(state, subsurface, opposite_distance) :
                                0.0f;
#  else
  bool have_opposite_interface = false;
  float opposite_distance = 0.0f;
#  endif

  float guided_fraction_org = 1.0f - fmaxf(0.5f, powf(fabsf(anisotropy_org), 0.125f));
#  ifdef SUBSURFACE_RANDOM_WALK_SIMILARITY_LEVEL
  Spectrum sigma_s_star = sigma_s_org * (1.0f - anisotropy_org);
  Spectrum sigma_t_star = sigma_t_org - sigma_s_org + sigma_s_star;
#  endif

  /* P3.4 Illumination-Steered Dwivedi SSS: read deterministic 3D illumination drift axis and
   * front-vs-back log-irradiance bias from the spatial-hash adjoint cache once per walk pass. */
  float3 N_guide = N;
  float dwivedi_back_bias = 0.0f;
  bool steered_two_way = false;
  float steered_back_frac = 0.0f;
#  if defined(__KERNEL_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      kernel_data.integrator.use_guiding &&
      (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_SSS) != 0)
  {
    guiding_subsurface_dwivedi_params(
        kg, P, N, &N_guide, &dwivedi_back_bias, &steered_two_way, &steered_back_frac);
  }
#  endif

#  ifdef __KERNEL_GPU__
  if (kernel_data.bvh.have_sss_groups && group_index > 0u && start_bounce > 0 &&
      active_object != object)
  {
    Spectrum tmp_t_star, tmp_s_star;
    subsurface_load_medium(kg,
                           state,
                           active_object,
                           active_shader,
                           object,
                           sigma_t_org,
                           alpha,
                           sigma_s_org,
                           anisotropy_org,
#    ifdef SUBSURFACE_RANDOM_WALK_SIMILARITY_LEVEL
                           sigma_t_star,
                           sigma_s_star,
#    else
                           tmp_t_star,
                           tmp_s_star,
#    endif
                           diffusion_length,
                           phase_log,
                           guided_fraction_org);
    (void)tmp_t_star;
    (void)tmp_s_star;
  }
#  endif

  /* Hoist Dwivedi guided fraction and distance-only regime check out of the bounce loop:
   * both depend only on the active medium and per-walk dwivedi_back_bias (recomputed only
   * when nested SSS switches media). For bounces > SUBSURFACE_RANDOM_WALK_SIMILARITY_LEVEL,
   * cur_anisotropy == 0 and cur_guided_fraction == 0.75f >= max target, so 0.75f is exact. */
  float eff_guided_fraction_org = subsurface_dwivedi_guided_fraction(
      guided_fraction_org, anisotropy_org, dwivedi_back_bias);
  bool aniso_dist_only_org = (fabsf(anisotropy_org) >= 0.05f) &&
                             (eff_guided_fraction_org > guided_fraction_org);

  for (int bounce = start_bounce; bounce < BSSRDF_MAX_BOUNCES; bounce++) {
    rng_state.rng_offset += PRNG_BOUNCE_NUM;

#  ifdef SUBSURFACE_RANDOM_WALK_SIMILARITY_LEVEL
    float cur_anisotropy;
    float eff_guided_fraction;
    bool aniso_dist_only;
    Spectrum cur_sigma_s;
    Spectrum cur_sigma_t;
    if (bounce <= SUBSURFACE_RANDOM_WALK_SIMILARITY_LEVEL) {
      cur_anisotropy = anisotropy_org;
      eff_guided_fraction = eff_guided_fraction_org;
      aniso_dist_only = aniso_dist_only_org;
      cur_sigma_t = sigma_t_org;
      cur_sigma_s = sigma_s_org;
    }
    else {
      cur_anisotropy = 0.0f;
      eff_guided_fraction = 0.75f;
      aniso_dist_only = false;
      cur_sigma_t = sigma_t_star;
      cur_sigma_s = sigma_s_star;
    }
#  else
    const float cur_anisotropy = anisotropy_org;
    const float eff_guided_fraction = eff_guided_fraction_org;
    const bool aniso_dist_only = aniso_dist_only_org;
    const Spectrum cur_sigma_t = sigma_t_org;
    const Spectrum cur_sigma_s = sigma_s_org;
#  endif

    float rchannel = path_state_rng_1D(kg, &rng_state, PRNG_SUBSURFACE_COLOR_CHANNEL);
    Spectrum channel_pdf;
    const int channel = volume_sample_channel(alpha, throughput, &rchannel, &channel_pdf);
    float sample_sigma_t = volume_channel_get(cur_sigma_t, channel);
    const float randt = path_state_rng_1D(kg, &rng_state, PRNG_SUBSURFACE_SCATTER_DISTANCE);

    float backward_fraction = 0.0f;
    float forward_pdf_factor = 0.0f;
    float forward_stretching = 1.0f;
    float backward_pdf_factor = 0.0f;
    float backward_stretching = 1.0f;

    const bool sample_scatter_dir = !skip_scatter_dir;
    const bool use_two_way = have_opposite_interface || steered_two_way;
    if (sample_scatter_dir) {
      const bool guided = (path_state_rng_1D(kg, &rng_state, PRNG_SUBSURFACE_GUIDE_STRATEGY) <
                           eff_guided_fraction);

      bool guide_backward = false;
      if (have_opposite_interface) {
        const float x = clamp(dot(ray.P - P, -N), 0.0f, opposite_distance);
        backward_fraction = 1.0f /
                            (1.0f + expf((opposite_distance - 2.0f * x) / diffusion_length -
                                         dwivedi_back_bias));
        if (dwivedi_back_bias != 0.0f) {
          backward_fraction = clamp(backward_fraction, 0.05f, 0.95f);
        }
        guide_backward = path_state_rng_1D(kg, &rng_state, PRNG_SUBSURFACE_GUIDE_DIRECTION) <
                         backward_fraction;
      }
      else if (steered_two_way) {
        backward_fraction = steered_back_frac;
        guide_backward = path_state_rng_1D(kg, &rng_state, PRNG_SUBSURFACE_GUIDE_DIRECTION) <
                         backward_fraction;
      }

      const float2 rand_scatter = path_state_rng_2D(kg, &rng_state, PRNG_SUBSURFACE_BSDF);
      float cos_theta;
      float hg_pdf;
      /* For anisotropic early bounces (|g| >= 0.05) with steered Dwivedi guiding, keep exact
       * Henyey-Greenstein directional sampling and apply two-way Dwivedi stretching to
       * free-flight distance only: eliminates compounding (1 / (1 - eff_guided_fraction))^k
       * directional MIS variance against the forward HG cone while preserving exact one-sample
       * MIS (forward_pdf_factor = backward_pdf_factor = 1.0f). */
      if (guided && !aniso_dist_only) {
        cos_theta = sample_phase_dwivedi(diffusion_length, phase_log, rand_scatter.x);
        if (guide_backward) {
          cos_theta = -cos_theta;
        }
        const float3 newD = direction_from_cosine(N_guide, cos_theta, rand_scatter.y);
        hg_pdf = phase_henyey_greenstein(dot(ray.D, newD), cur_anisotropy);
        ray.D = newD;
      }
      else {
        const float3 newD = phase_henyey_greenstein_sample(
            ray.D, cur_anisotropy, rand_scatter, &hg_pdf);
        cos_theta = dot(newD, N_guide);
        ray.D = newD;
      }

      if (aniso_dist_only) {
        forward_pdf_factor = 1.0f;
        backward_pdf_factor = 1.0f;
      }
      else {
        forward_pdf_factor = M_1_2PI_F *
                             eval_phase_dwivedi(diffusion_length, phase_log, cos_theta) / hg_pdf;
        backward_pdf_factor = M_1_2PI_F *
                              eval_phase_dwivedi(diffusion_length, phase_log, -cos_theta) / hg_pdf;
      }

      forward_stretching = (1.0f - cos_theta / diffusion_length);
      backward_stretching = (1.0f + cos_theta / diffusion_length);
      if (guided) {
        sample_sigma_t *= guide_backward ? backward_stretching : forward_stretching;
      }
    }

    float t = -logf(1.0f - randt) / sample_sigma_t;

    if (bounce == 0) {
      ray.tmax = max(t, 10.0f / (reduce_min(cur_sigma_t)));
    }
    else {
      ray.tmax = t;
      if (sample_scatter_dir) {
        ray.self.object = OBJECT_NONE;
        ray.self.prim = PRIM_NONE;
      }
    }

    /* On MetalRT when have_sss_groups == 1, scene_intersect_local_group handles BOTH grouped
     * (group_index > 0) and ungrouped (group_index == 0) via ONE single 1-level BLAS intersector
     * call site; when have_sss_groups == 0, dead-code elimination leaves only single-BLAS. */
    if (kernel_data.bvh.have_sss_groups) {
      scene_intersect_local_group(
          kg, &ray, &ss_isect, object, int(group_index), local_itfm, target_instance_hash);
    }
    else {
      scene_intersect_local<true>(
          kg, &ray, &ss_isect, object, nullptr, 1, local_itfm, target_instance_hash);
    }
    hit = (ss_isect.num_hits > 0);

    if (hit) {
      ray.tmax = ss_isect.hits[0].t;
    }

    if (bounce == 0) {
      if (hit) {
        if (kernel_data.bvh.have_sss_groups && group_index > 0u) {
          const int probe_obj = ss_isect.hits[0].object;
          const int probe_prim = ss_isect.hits[0].prim;
          const KernelSubsurfaceProxy probe_proxy = subsurface_fetch_prim_proxy(
              kg, probe_obj, probe_prim, nullptr);
          if ((probe_proxy.flags & SUBSURFACE_PROXY_TRANSLUCENT) != 0 && probe_obj == object) {
            const float3 probe_Ng = subsurface_hit_world_normal(kg, probe_obj, probe_prim, time);
            if (dot(probe_Ng, ray.D) > 0.0f) {
              have_opposite_interface = true;
              opposite_distance = dot(ray.P + ray.tmax * ray.D - P, -N);
            }
          }
        }
        else {
          have_opposite_interface = true;
          opposite_distance = dot(ray.P + ray.tmax * ray.D - P, -N);
        }
      }
      hit = hit && (ray.tmax < t);
    }

    if (hit) {
      t = ray.tmax;
    }

    ray.P += t * ray.D;

    Spectrum transmittance;
    Spectrum pdf = subsurface_random_walk_pdf(cur_sigma_t, t, hit, &transmittance);
    if (sample_scatter_dir) {
      Spectrum guided_pdf = subsurface_random_walk_pdf(
          forward_stretching * cur_sigma_t, t, hit, nullptr);

      if (use_two_way) {
        const Spectrum back_pdf = subsurface_random_walk_pdf(
            backward_stretching * cur_sigma_t, t, hit, nullptr);
        guided_pdf = mix(
            guided_pdf * forward_pdf_factor, back_pdf * backward_pdf_factor, backward_fraction);
      }
      else {
        guided_pdf *= forward_pdf_factor;
      }

      pdf = mix(pdf, guided_pdf, eff_guided_fraction);
    }

    throughput *= (hit ? transmittance : cur_sigma_s * transmittance) / dot(channel_pdf, pdf);
    skip_scatter_dir = false;

    if (hit) {
      if (kernel_data.bvh.have_sss_groups && group_index > 0u) {
        const int hit_obj = ss_isect.hits[0].object;
        const int hit_prim = ss_isect.hits[0].prim;
        int hit_shader = -1;
        const KernelSubsurfaceProxy hit_proxy = subsurface_fetch_prim_proxy(
            kg, hit_obj, hit_prim, &hit_shader);
        const float3 Ng_world = subsurface_hit_world_normal(kg, hit_obj, hit_prim, time);
        const bool entering = (dot(Ng_world, ray.D) < 0.0f);

        if ((hit_proxy.flags & SUBSURFACE_PROXY_OPAQUE) != 0) {
          const float3 N_refl = entering ? Ng_world : -Ng_world;
          const Spectrum blocker_albedo = make_float3(float(hit_proxy.c0) * (1.0f / 255.0f),
                                                      float(hit_proxy.c1) * (1.0f / 255.0f),
                                                      float(hit_proxy.c2) * (1.0f / 255.0f));
          throughput *= blocker_albedo;
          if (reduce_max(throughput) < VOLUME_THROUGHPUT_EPSILON) {
            hit = false;
            terminated = true;
            break;
          }

          const float2 rand_refl = path_state_rng_2D(
              kg, &rng_state, PRNG_SUBSURFACE_BLOCKER_REFLECT);
          float3 refl_D;
          float refl_pdf;
          sample_cos_hemisphere(N_refl, rand_refl, &refl_D, &refl_pdf);
          ray.P = ray_offset(ray.P, N_refl);
          ray.D = refl_D;
          ray.self.object = hit_obj;
          ray.self.prim = hit_prim;
          skip_scatter_dir = true;
          hit = false;
        }
        else {
          bool check_medium_change = false;
          if (entering) {
            const int16_t hit_priority = kernel_data_fetch(object_sss_proxy, hit_obj).priority;
            subsurface_stack4_push(priority_stack,
                                   hit_obj,
                                   hit_priority,
                                   (hit_shader >= 0) ? uint32_t(hit_shader) :
                                                       SUBSURFACE_STACK_SHADER_NONE);
            ray.P = ray_offset(ray.P, -Ng_world);
            ray.self.object = hit_obj;
            ray.self.prim = hit_prim;
            skip_scatter_dir = true;
            hit = false;
            check_medium_change = true;
          }
          else {
            const int pop_res = subsurface_stack4_pop(priority_stack, hit_obj);
            if (pop_res == 2) {
              /* Exited outermost translucent surface into air. */
              break;
            }
            ray.P = ray_offset(ray.P, Ng_world);
            ray.self.object = hit_obj;
            ray.self.prim = hit_prim;
            skip_scatter_dir = true;
            hit = false;
            check_medium_change = (pop_res == 1);
          }

          if (check_medium_change) {
            int new_shader = -1;
            const int new_active = subsurface_stack4_active(priority_stack, new_shader);
            if (new_active != active_object || new_shader != active_shader) {
              active_object = new_active;
              active_shader = new_shader;
              Spectrum tmp_t_star, tmp_s_star;
              subsurface_load_medium(kg,
                                     state,
                                     active_object,
                                     active_shader,
                                     object,
                                     sigma_t_org,
                                     alpha,
                                     sigma_s_org,
                                     anisotropy_org,
#  ifdef SUBSURFACE_RANDOM_WALK_SIMILARITY_LEVEL
                                     sigma_t_star,
                                     sigma_s_star,
#  else
                                     tmp_t_star,
                                     tmp_s_star,
#  endif
                                     diffusion_length,
                                     phase_log,
                                     guided_fraction_org);
              (void)tmp_t_star;
              (void)tmp_s_star;
              eff_guided_fraction_org = subsurface_dwivedi_guided_fraction(
                  guided_fraction_org, anisotropy_org, dwivedi_back_bias);
              aniso_dist_only_org = (fabsf(anisotropy_org) >= 0.05f) &&
                                    (eff_guided_fraction_org > guided_fraction_org);
            }
          }
        }
      }
      else {
        break;
      }
    }

    if (reduce_max(throughput) < VOLUME_THROUGHPUT_EPSILON) {
      terminated = true;
      break;
    }

#  ifdef __KERNEL_GPU__
    if (use_step_cap && (bounce + 1) >= end_bounce && (bounce + 1) < BSSRDF_MAX_BOUNCES &&
        !skip_scatter_dir)
    {
      yield_bounce = bounce + 1;
      break;
    }
#  endif
  }

  if (hit) {
    kernel_assert(isfinite_safe(throughput));

#  if defined(__KERNEL_GUIDING__)
    if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
        kernel_data.integrator.use_guiding)
    {
      float3 N_exit = N;
      if (kernel_data.integrator.train_guiding) {
        N_exit = subsurface_hit_world_normal(
            kg, ss_isect.hits[0].object, ss_isect.hits[0].prim, time, local_itfm);
        if (dot(N_exit, ray.D) < 0.0f) {
          N_exit = -N_exit;
        }
      }
      guiding_record_bssrdf_exit(kg, state, P, ray.P, N_exit, throughput);
    }
#  endif

    INTEGRATOR_STATE_WRITE(state, path, throughput) = throughput;
    return SUBSURFACE_WALK_HIT;
  }

#  ifdef __KERNEL_GPU__
  if (!terminated && yield_bounce > 0 && yield_bounce < BSSRDF_MAX_BOUNCES) {
    INTEGRATOR_STATE_WRITE(state, path, throughput) = throughput;
    INTEGRATOR_STATE_WRITE(state, subsurface, walk_P) = ray.P;
    INTEGRATOR_STATE_WRITE(state, subsurface, walk_D) = ray.D;
    INTEGRATOR_STATE_WRITE(state, subsurface, opposite_distance) = opposite_distance;
    INTEGRATOR_STATE_WRITE(state, subsurface, walk_state) =
        uint32_t(yield_bounce) | (have_opposite_interface ? SUBSURFACE_WALK_HAS_OPPOSITE : 0u);
    if (kernel_data.bvh.have_sss_groups && group_index > 0u) {
      INTEGRATOR_STATE_WRITE(state, subsurface, walk_stack) = make_uint4(
          priority_stack.s0, priority_stack.s1, priority_stack.s2, priority_stack.s3);
      INTEGRATOR_STATE_WRITE(state, subsurface, walk_stack_shaders) = make_uint4(
          priority_stack.sh0, priority_stack.sh1, priority_stack.sh2, priority_stack.sh3);
    }
    return SUBSURFACE_WALK_CONTINUE;
  }
#  else
  (void)terminated;
#  endif

  return SUBSURFACE_WALK_TERMINATED;
}

#endif /* __SUBSURFACE__ */

CCL_NAMESPACE_END
