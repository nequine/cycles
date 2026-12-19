/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Functions to evaluate shaders. */

#pragma once

#include "kernel/closure/bsdf.h"
#include "kernel/closure/emissive.h"

#include "kernel/film/light_passes.h"

#include "kernel/integrator/adrrs.h"
#include "kernel/integrator/guiding.h"
#include "kernel/integrator/state_util.h"

#ifdef __SVM__
#  include "kernel/svm/svm.h"
#endif
#ifdef __OSL__
#  include "kernel/osl/osl.h"
#endif

CCL_NAMESPACE_BEGIN

/* Guiding */

#if defined(__KERNEL_GUIDING__)

ccl_device_noinline void surface_shader_prepare_guiding_impl(
    KernelGlobals kg,
    ConstIntegratorState state,
    ccl_private ShaderData *sd,
    ccl_private GuidingSurfaceDist *guiding_dist)
{
  const uint32_t handle = INTEGRATOR_STATE(state, guiding, current_cell_idx);
  if (handle == GUIDING_CELL_INVALID) {
    return;
  }

  const uint32_t fine_idx = GUIDING_HANDLE_GET_INDEX(handle);
  if (fine_idx >= kernel_data.integrator.guiding_fine_capacity) {
    return;
  }

  const ccl_global GuidingReadCell *raw_cell = &kernel_data_array(guiding_cells_read)[fine_idx];
  const uint32_t raw_flags = raw_cell->flags;
  float3 cell_center = guiding_cell_center_from_handle(kg, sd->P, handle, raw_flags);
  const ccl_global GuidingReadCell *cell = guiding_resolve_trained_cell(
      kg, fine_idx, sd->P, &cell_center);
  if (cell == nullptr) {
    return;
  }
  const uint32_t flags = cell->flags;
  if ((flags & GUIDING_CELL_FLAG_TRAINED) == 0u || (flags & GUIDING_CELL_FLAG_GATED_OFF) != 0u ||
      cell->guiding_alpha <= 1.0e-4f)
  {
    return;
  }

  float3 mu_b;
  float kappa_b;
  float non_sing_prob;
  float guidable_prob;
  guiding_surface_bsdf_lobe(kg, sd, &mu_b, &kappa_b, &non_sing_prob, &guidable_prob);

  const float unguided_throughput = INTEGRATOR_STATE(state, path, unguided_throughput);
  guiding_surface_dist_init(kg,
                            handle,
                            sd->P,
                            cell_center,
                            mu_b,
                            kappa_b,
                            non_sing_prob,
                            guidable_prob,
                            unguided_throughput,
                            guiding_dist);
}

ccl_device_inline void surface_shader_prepare_guiding(KernelGlobals kg,
                                                      ConstIntegratorState state,
                                                      ccl_private ShaderData *sd,
                                                      ccl_private GuidingSurfaceDist *guiding_dist)
{
  guiding_dist->valid = false;
  guiding_dist->alpha = 0.0f;
  guiding_dist->prod_norm_Z = 0.0f;
  guiding_dist->non_sing_prob = 0.0f;

  /* Have any BSDF to guide? */
  if (!(kernel_data.integrator.use_guiding && kernel_data.integrator.use_surface_guiding &&
        (kernel_data.integrator.guiding_runtime_flags & GUIDING_RUNTIME_SURFACE) != 0 &&
        (sd->runtime_flag & SR_BSDF_HAS_EVAL)))
  {
    return;
  }

  surface_shader_prepare_guiding_impl(kg, state, sd, guiding_dist);
}
#endif

ccl_device_inline void surface_shader_prepare_closures(KernelGlobals kg,
                                                       ConstIntegratorState state,
                                                       ccl_private ShaderData *sd,
                                                       const PathRayVisibility path_visibility)
{
  /* Filter out closures. */
  if (kernel_data.integrator.filter_closures) {
    const int filter_closures = kernel_data.integrator.filter_closures;
    if (filter_closures & FILTER_CLOSURE_EMISSION) {
      sd->closure_emission_background = zero_spectrum();
    }

    if (path_visibility & PATH_RAY_VISIBILITY_CAMERA) {
      if (filter_closures & FILTER_CLOSURE_DIRECT_LIGHT) {
        sd->runtime_flag &= ~SR_BSDF_HAS_EVAL;
      }
      bool has_bsdf_closure = false;
      for (int i = 0; i < sd->num_closure; i++) {
        ccl_private ShaderClosure *sc = &sd->closure[i];

        const bool filter_diffuse = (filter_closures & FILTER_CLOSURE_DIFFUSE);
        const bool filter_glossy = (filter_closures & FILTER_CLOSURE_GLOSSY);
        const bool filter_transmission = (filter_closures & FILTER_CLOSURE_TRANSMISSION);
        const bool filter_glass = filter_glossy && filter_transmission;
        if ((CLOSURE_IS_BSDF_DIFFUSE(sc->type) && filter_diffuse) ||
            (CLOSURE_IS_BSDF_GLOSSY(sc->type) && filter_glossy) ||
            (CLOSURE_IS_BSDF_TRANSMISSION(sc->type) && filter_transmission) ||
            (CLOSURE_IS_GLASS(sc->type) && filter_glass))
        {
          sc->type = CLOSURE_NONE_ID;
          sc->sample_weight = 0.0f;
        }
        else if ((CLOSURE_IS_BSDF_TRANSPARENT(sc->type) &&
                  (filter_closures & FILTER_CLOSURE_TRANSPARENT)))
        {
          sc->type = CLOSURE_HOLDOUT_ID;
          sc->sample_weight = 0.0f;
          sd->runtime_flag |= SR_HOLDOUT;
        }
        else if (CLOSURE_IS_BSDF(sc->type)) {
          has_bsdf_closure = true;
        }
      }
      if (!has_bsdf_closure) {
        sd->runtime_flag &= ~SR_BSDF;
      }
    }
  }

  /* Filter glossy (legacy non-decaying mode).
   * When consistent path-space regularization is enabled, regularization runs
   * after denoising AOV writes in integrate_surface() so bounce-0 and
   * follow-reflection AOVs always see unmollified roughness. */
  if (kernel_data.integrator.filter_glossy != FLT_MAX &&
      !kernel_data.integrator.use_consistent_path_regularization
#ifdef __MNEE__
      && !(INTEGRATOR_STATE(state, path, mnee) & PATH_MNEE_VALID)
#endif
  )
  {
    const float blur_pdf = kernel_data.integrator.filter_glossy *
                           INTEGRATOR_STATE(state, path, min_ray_pdf);

    if (blur_pdf < 1.0f) {
      const float blur_roughness = sqrtf(1.0f - blur_pdf) * 0.5f;

      for (int i = 0; i < sd->num_closure; i++) {
        ccl_private ShaderClosure *sc = &sd->closure[i];
        if (CLOSURE_IS_BSDF(sc->type)) {
          bsdf_blur(sc, blur_roughness);
        }
      }

      /* NOTE: this is a sufficient condition. If `blur_roughness < THRESH < original_roughness`
       * then the flag was already set. */
      if (!alpha_is_almost_specular(blur_roughness, blur_roughness)) {
        sd->runtime_flag |= SR_BSDF_HAS_EVAL;
      }
    }
  }
}

/* BSDF */
#ifdef WITH_CYCLES_DEBUG
ccl_device_inline void surface_shader_validate_bsdf_sample(const KernelGlobals kg,
                                                           const ccl_private ShaderClosure *sc,
                                                           const float3 wo,
                                                           const int org_label,
                                                           const float2 org_roughness,
                                                           const float org_eta)
{
  /* Validate the #bsdf_label and #bsdf_roughness_eta functions
   * by estimating the values after a BSDF sample. */
  kernel_assert(org_label == bsdf_label(kg, sc, wo));
  (void)kg;

  float2 comp_roughness;
  float comp_eta;
  bsdf_roughness_eta(sc, wo, &comp_roughness, &comp_eta);
  kernel_assert(org_eta == comp_eta);
  kernel_assert(org_roughness.x == comp_roughness.x);
  kernel_assert(org_roughness.y == comp_roughness.y);
}
#endif

ccl_device_forceinline bool _surface_shader_exclude(ClosureType type,
                                                    const uint light_shader_flags)
{
  if (!(light_shader_flags & SHADER_EXCLUDE_ANY)) {
    return false;
  }
  if (light_shader_flags & SHADER_EXCLUDE_DIFFUSE) {
    if (CLOSURE_IS_BSDF_DIFFUSE(type)) {
      return true;
    }
  }
  if (light_shader_flags & SHADER_EXCLUDE_GLOSSY) {
    if (CLOSURE_IS_BSDF_GLOSSY(type)) {
      return true;
    }
  }
  if (light_shader_flags & SHADER_EXCLUDE_TRANSMIT) {
    if (CLOSURE_IS_BSDF_TRANSMISSION(type)) {
      return true;
    }
  }
  /* Glass closures are both glossy and transmissive, so only exclude them if both are filtered. */
  const uint exclude_glass = SHADER_EXCLUDE_TRANSMIT | SHADER_EXCLUDE_GLOSSY;
  if ((light_shader_flags & exclude_glass) == exclude_glass) {
    if (CLOSURE_IS_GLASS(type)) {
      return true;
    }
  }
  return false;
}

ccl_device_inline float _surface_shader_bsdf_eval_mis(KernelGlobals kg,
                                                      ccl_private ShaderData *sd,
                                                      const float3 wo,
                                                      const ccl_private ShaderClosure *skip_sc,
                                                      ccl_private BsdfEval *result_eval,
                                                      float sum_pdf,
                                                      float sum_sample_weight,
                                                      const uint light_shader_flags,
                                                      float sum_pdf_roughness_squared,
                                                      ccl_private float &r_avg_roughness_squared,
                                                      const float pick_rand = -1.0f,
                                                      ccl_private int *picked_idx = nullptr)
{
  int best_idx = 0;
  float u = pick_rand;

  /* This is the veach one-sample model with balance heuristic,
   * some PDF factors drop out when using balance heuristic weighting. */
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (sc == skip_sc) {
      continue;
    }

    if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      if (CLOSURE_IS_BSDF(sc->type)) {
        float bsdf_pdf = 0.0f;
        const Spectrum eval = bsdf_eval(kg, sd, sc, wo, &bsdf_pdf);

        if (bsdf_pdf != 0.0f) {
          if (!_surface_shader_exclude(sc->type, light_shader_flags)) {
            bsdf_eval_accum(result_eval, sc, wo, eval * sc->weight);
          }

          const float weight = bsdf_pdf * sc->sample_weight;
          sum_pdf += weight;

          /* See #bsdf_widen_dD for the motivation for this weighted average roughness. */
          sum_pdf_roughness_squared += weight * bsdf_get_specular_roughness_squared(sc);

          if (picked_idx != nullptr && sum_pdf > 0.0f) {
            const float p_accept = weight / sum_pdf;
            if (u < p_accept) {
              best_idx = i;
              u = u / fmaxf(p_accept, 1.0e-7f);
            }
            else {
              u = (u - p_accept) / fmaxf(1.0f - p_accept, 1.0e-7f);
            }
          }
        }
      }

      sum_sample_weight += sc->sample_weight;
    }
  }

  if (picked_idx != nullptr) {
    *picked_idx = best_idx;
  }

  r_avg_roughness_squared = (sum_pdf > 0.0f) ? sum_pdf_roughness_squared / sum_pdf : 0.0f;

  return (sum_sample_weight > 0.0f) ? sum_pdf / sum_sample_weight : 0.0f;
}

ccl_device_inline float surface_shader_bsdf_eval_pdfs(const KernelGlobals kg,
                                                      ccl_private ShaderData *sd,
                                                      const float3 wo,
                                                      ccl_private BsdfEval *result_eval,
                                                      ccl_private float *pdfs,
                                                      const uint light_shader_flags,
                                                      ccl_private float &r_avg_roughness_squared)
{
  /* This is the veach one-sample model with balance heuristic, some pdf
   * factors drop out when using balance heuristic weighting. */
  float sum_pdf = 0.0f;
  float sum_sample_weight = 0.0f;
  float sum_pdf_roughness_squared = 0.0f;
  bsdf_eval_init(result_eval, zero_spectrum());
  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      if (CLOSURE_IS_BSDF(sc->type)) {
        float bsdf_pdf = 0.0f;
        const Spectrum eval = bsdf_eval(kg, sd, sc, wo, &bsdf_pdf);
        kernel_assert(bsdf_pdf >= 0.0f);
        if (bsdf_pdf != 0.0f) {
          if (!_surface_shader_exclude(sc->type, light_shader_flags)) {
            bsdf_eval_accum(result_eval, sc, wo, eval * sc->weight);
          }

          const float weight = bsdf_pdf * sc->sample_weight;
          sum_pdf += weight;
          kernel_assert(weight >= 0.0f);
          pdfs[i] = weight;

          /* See #bsdf_widen_dD for the motivation for this weighted average roughness. */
          sum_pdf_roughness_squared += weight * bsdf_get_specular_roughness_squared(sc);
        }
        else {
          pdfs[i] = 0.0f;
        }
      }
      else {
        pdfs[i] = 0.0f;
      }

      sum_sample_weight += sc->sample_weight;
    }
    else {
      pdfs[i] = 0.0f;
    }
  }
  if (sum_pdf > 0.0f) {
    for (int i = 0; i < sd->num_closure; i++) {
      pdfs[i] /= sum_pdf;
    }
  }

  r_avg_roughness_squared = (sum_pdf > 0.0f) ? sum_pdf_roughness_squared / sum_pdf : 0.0f;

  return (sum_sample_weight > 0.0f) ? sum_pdf / sum_sample_weight : 0.0f;
}

#ifndef __KERNEL_CUDA__
ccl_device
#else
ccl_device_inline
#endif
    float surface_shader_bsdf_eval(KernelGlobals kg,
                                   ccl_attr_maybe_unused IntegratorState state,
                                   ccl_private ShaderData *sd,
                                   const float3 wo,
                                   ccl_private BsdfEval *bsdf_eval,
                                   const uint light_shader_flags,
                                   ccl_private float &r_avg_roughness_squared,
                                   ccl_attr_maybe_unused const ccl_private GuidingSurfaceDist
                                       *guiding_dist = nullptr)
{
  bsdf_eval_init(bsdf_eval, zero_spectrum());

  float pdf = _surface_shader_bsdf_eval_mis(kg,
                                            sd,
                                            wo,
                                            nullptr,
                                            bsdf_eval,
                                            0.0f,
                                            0.0f,
                                            light_shader_flags,
                                            0.0f,
                                            r_avg_roughness_squared);

  /* If the light does not use MIS, then it is only sampled via NEE, so the probability of hitting
   * the light using BSDF sampling is zero. */
  if (!(light_shader_flags & SHADER_USE_MIS)) {
    pdf = 0.0f;
  }

#if defined(__KERNEL_GUIDING__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
      kernel_data.integrator.use_guiding)
  {
    if (pdf > 0.0f && guiding_dist != nullptr && guiding_dist->valid) {
      const float alpha = guiding_dist->alpha;
      const float guide_pdf = guiding_surface_dist_pdf(guiding_dist, wo) *
                              guiding_dist->non_sing_prob;
      pdf = (1.0f - alpha) * pdf + alpha * guide_pdf;
    }
  }
#endif

  return pdf;
}

/* Randomly sample a BSSRDF or BSDF proportional to ShaderClosure.sample_weight. */
const ccl_device_inline ccl_private ShaderClosure *surface_shader_bsdf_bssrdf_pick(
    const ccl_private ShaderData *ccl_restrict sd, ccl_private float3 *rand_bsdf)
{
  int sampled = 0;

  if (sd->num_closure > 1) {
    /* Pick a BSDF or based on sample weights. */
    float sum = 0.0f;

    for (int i = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd->closure[i];

      if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
        sum += sc->sample_weight;
      }
    }

    const float r = (*rand_bsdf).z * sum;
    float partial_sum = 0.0f;

    for (int i = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd->closure[i];

      if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
        const float next_sum = partial_sum + sc->sample_weight;

        if (r < next_sum) {
          sampled = i;

          /* Rescale to reuse for direction sample, to better preserve stratification. */
          (*rand_bsdf).z = (r - partial_sum) / sc->sample_weight;
          break;
        }

        partial_sum = next_sum;
      }
    }
  }

  return &sd->closure[sampled];
}

/* Return weight for picked BSSRDF. */
ccl_device_inline Spectrum
surface_shader_bssrdf_sample_weight(const ccl_private ShaderData *ccl_restrict sd,
                                    const ccl_private ShaderClosure *ccl_restrict bssrdf_sc)
{
  Spectrum weight = bssrdf_sc->weight;

  if (sd->num_closure > 1) {
    float sum = 0.0f;
    for (int i = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd->closure[i];

      if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
        sum += sc->sample_weight;
      }
    }
    weight *= sum / bssrdf_sc->sample_weight;
  }

  return weight;
}

/* Sample direction for picked BSDF, and return evaluation and pdf for all
 * BSDFs combined using MIS. */
ccl_device_noinline int surface_shader_bsdf_sample_closure(KernelGlobals kg,
                                                           ccl_private ShaderData *sd,
                                                           const ccl_private ShaderClosure *sc,
                                                           const float3 rand_bsdf,
                                                           ccl_private BsdfEval *bsdf_eval,
                                                           ccl_private float3 *wo,
                                                           ccl_private float *pdf,
                                                           ccl_private float2 *sampled_roughness,
                                                           ccl_private float *eta,
                                                           ccl_private float &r_avg_roughness_squared)
{
  /* BSSRDF should already have been handled elsewhere. */
  kernel_assert(CLOSURE_IS_BSDF(sc->type));

  int label;
  Spectrum eval = zero_spectrum();

  *pdf = 0.0f;
  label = bsdf_sample(kg, sd, sc, rand_bsdf, &eval, wo, pdf, sampled_roughness, eta);

  if (*pdf != 0.0f) {
    bsdf_eval_init(bsdf_eval, sc, *wo, eval * sc->weight);

    const float sweight = sc->sample_weight;
    const float roughness_squared = bsdf_get_specular_roughness_squared(sc);

    if (sd->num_closure > 1) {
      const float weight = *pdf * sweight;
      *pdf = _surface_shader_bsdf_eval_mis(kg,
                                           sd,
                                           *wo,
                                           sc,
                                           bsdf_eval,
                                           weight,
                                           sweight,
                                           0,
                                           weight * roughness_squared,
                                           r_avg_roughness_squared);
    }
    else {
      r_avg_roughness_squared = roughness_squared;
    }
  }
  else {
    bsdf_eval_init(bsdf_eval, zero_spectrum());
    r_avg_roughness_squared = 0.0f;
  }

  return label;
}

#if defined(__KERNEL_GUIDING__)
/* Out-of-line guided BSDF candidate evaluation & RIS/MIS combination so Metal AGX keeps
 * _surface_shader_bsdf_eval_mis() and its secondary BsdfEval out of integrate_surface()'s hot
 * register frame when surface guiding is inactive or auto-gated off. */
ccl_device_noinline int surface_shader_bsdf_guided_finish(
    KernelGlobals kg,
    ccl_private ShaderData *sd,
    const float3 rand_bsdf,
    const float rand_g_sel,
    const ccl_private GuidingSurfaceDist *guiding_dist,
    const bool did_bsdf_sample,
    const int c0_label,
    const float c0_pdf,
    const float c0_rough2,
    ccl_private BsdfEval *bsdf_eval,
    ccl_private float3 *wo,
    ccl_private float *bsdf_pdf,
    ccl_private float *mis_pdf,
    ccl_private float *unguided_bsdf_pdf,
    ccl_private float2 *sampled_roughness,
    ccl_private float *eta,
    const ccl_private RNGState *rng_state,
    ccl_private float &r_avg_roughness_squared,
    const int split_i,
    const int num_splits,
    const uint32_t split_seed,
    ccl_private float *guided_bsdf_pdf)
{
  const float alpha = guiding_dist->alpha;
  const float non_sing_prob = guiding_dist->non_sing_prob;
  const bool has_valid_prod_Z = (guiding_dist->prod_norm_Z >= 1.0e-6f);
  const float inv_Z = has_valid_prod_Z ? (1.0f / guiding_dist->prod_norm_Z) : 0.0f;
  const bool use_ris = (kernel_data.integrator.guiding_directional_sampling_type ==
                        GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS);
  const bool do_guide_sample = use_ris || (rand_g_sel < alpha);

  int label = LABEL_NONE;
  float ris_sum_w = 0.0f;
  float ris_sel_target = 0.0f;
  float ris_sel_q_mix = 0.0f;
  float ris_sel_g_pdf = -1.0f;

  if (did_bsdf_sample) {
    if (c0_pdf > 0.0f) {
      const float prod_pdf = guiding_surface_dist_pdf(guiding_dist, *wo);
      const float g_pdf = prod_pdf * non_sing_prob;
      const float q_mix = (1.0f - alpha) * c0_pdf + alpha * g_pdf;
      if (!use_ris) {
        *unguided_bsdf_pdf = c0_pdf;
        *bsdf_pdf = q_mix;
        *mis_pdf = q_mix;
        if (guided_bsdf_pdf) {
          *guided_bsdf_pdf = g_pdf;
        }
        r_avg_roughness_squared = c0_rough2;
        return c0_label;
      }
      const float avg_f = average(bsdf_eval->sum);
      if (avg_f > 0.0f && q_mix > 1.0e-12f) {
        const float rad_pdf = has_valid_prod_Z ?
                                  guiding_surface_dist_rad_pdf_from_prod(
                                      guiding_dist, *wo, prod_pdf) :
                                  0.0f;
        const float p_hat = avg_f * ((1.0f - alpha) + alpha * (fmaxf(rad_pdf, 0.0f) * inv_Z));
        const float w0 = (1.0f - alpha) * (p_hat / q_mix);
        if (isfinite_safe(w0) && w0 > 0.0f) {
          ris_sum_w = w0;
          ris_sel_target = p_hat;
          ris_sel_q_mix = q_mix;
          ris_sel_g_pdf = g_pdf;
          *unguided_bsdf_pdf = c0_pdf;
          r_avg_roughness_squared = c0_rough2;
          label = c0_label;
        }
      }
    }
    else if (!use_ris) {
      return c0_label;
    }
  }

  if (do_guide_sample) {
    float3 rand_g = use_ris ? path_state_rng_3D(kg, rng_state, PRNG_SURFACE_RIS_GUIDING_0) :
                              rand_bsdf;
    if (use_ris && num_splits > 1) {
      rand_g = adrrs_stratify_3D(
          rand_g, split_i, num_splits, hash_hp_seeded_uint(split_seed, 0x94D049BBu));
    }
    const float pick_u = use_ris ? path_state_rng_1D(kg, rng_state, PRNG_SURFACE_RIS_GUIDING_1) :
                                   (rand_g_sel / fmaxf(alpha, 1.0e-6f));
    float3 c1_wo;
    const float c1_guide_raw = guiding_surface_dist_sample(guiding_dist, rand_g, &c1_wo);
    if (c1_guide_raw > 0.0f) {
      BsdfEval c1_eval;
      bsdf_eval_init(&c1_eval, zero_spectrum());
      int c1_idx = 0;
      float c1_rough2 = 0.0f;
      const float c1_bsdf_pdf = _surface_shader_bsdf_eval_mis(
          kg, sd, c1_wo, nullptr, &c1_eval, 0.0f, 0.0f, 0, 0.0f, c1_rough2, pick_u, &c1_idx);
      const float g_pdf = c1_guide_raw * non_sing_prob;
      const float q_mix = (1.0f - alpha) * c1_bsdf_pdf + alpha * g_pdf;

      if (!use_ris) {
        if (c1_bsdf_pdf > 0.0f && q_mix > 1.0e-12f) {
          *wo = c1_wo;
          *bsdf_eval = c1_eval;
          *unguided_bsdf_pdf = c1_bsdf_pdf;
          *bsdf_pdf = q_mix;
          *mis_pdf = q_mix;
          if (guided_bsdf_pdf) {
            *guided_bsdf_pdf = g_pdf;
          }
          r_avg_roughness_squared = c1_rough2;
          label = bsdf_label(kg, &sd->closure[c1_idx], c1_wo);
          bsdf_roughness_eta(&sd->closure[c1_idx], c1_wo, sampled_roughness, eta);
        }
        return label;
      }

      const float avg_f = average(c1_eval.sum);
      if (c1_bsdf_pdf > 0.0f && avg_f > 0.0f && q_mix > 1.0e-12f) {
        const float rad_pdf = has_valid_prod_Z ?
                                  guiding_surface_dist_rad_pdf_from_prod(
                                      guiding_dist, c1_wo, c1_guide_raw) :
                                  0.0f;
        const float p_hat = avg_f * ((1.0f - alpha) + alpha * (fmaxf(rad_pdf, 0.0f) * inv_Z));
        const float w1 = alpha * (p_hat / q_mix);
        if (isfinite_safe(w1) && w1 > 0.0f) {
          ris_sum_w += w1;
          if (ris_sum_w == w1 || rand_g_sel * ris_sum_w < w1) {
            *wo = c1_wo;
            *bsdf_eval = c1_eval;
            *unguided_bsdf_pdf = c1_bsdf_pdf;
            r_avg_roughness_squared = c1_rough2;
            ris_sel_target = p_hat;
            ris_sel_q_mix = q_mix;
            ris_sel_g_pdf = g_pdf;
            label = bsdf_label(kg, &sd->closure[c1_idx], c1_wo);
            bsdf_roughness_eta(&sd->closure[c1_idx], c1_wo, sampled_roughness, eta);
          }
        }
      }
    }
  }

  if (use_ris) {
    if (!(ris_sum_w > 1.0e-12f) || !(*unguided_bsdf_pdf > 0.0f)) {
      *bsdf_pdf = 0.0f;
      *mis_pdf = 0.0f;
      *unguided_bsdf_pdf = 0.0f;
      if (guided_bsdf_pdf) {
        *guided_bsdf_pdf = -1.0f;
      }
      return LABEL_NONE;
    }
    *bsdf_pdf = ris_sel_target / ris_sum_w;
    *mis_pdf = ris_sel_q_mix;
    if (!isfinite_safe(*bsdf_pdf) || !(*bsdf_pdf > 1.0e-12f)) {
      *bsdf_pdf = 0.0f;
      *mis_pdf = 0.0f;
      *unguided_bsdf_pdf = 0.0f;
      if (guided_bsdf_pdf) {
        *guided_bsdf_pdf = -1.0f;
      }
      return LABEL_NONE;
    }
    if (guided_bsdf_pdf) {
      *guided_bsdf_pdf = ris_sel_g_pdf;
    }
  }
  return label;
}

/* Unified single-call-site surface BSDF + Guiding sampler:
 *  - Only ONE surface_shader_bsdf_sample_closure() call site inline, with the guided
 *    _surface_shader_bsdf_eval_mis() + RIS/MIS path kept out-of-line so Metal AGX register
 *    allocation & occupancy stay tight even when surface guiding is compiled in. */
ccl_device_inline int surface_shader_bsdf_unified_sample_closure(
    KernelGlobals kg,
    ccl_private ShaderData *sd,
    const ccl_private ShaderClosure *sc,
    const float3 rand_bsdf,
    const float rand_bsdf_guiding,
    const ccl_private GuidingSurfaceDist *guiding_dist,
    ccl_private BsdfEval *bsdf_eval,
    ccl_private float3 *wo,
    ccl_private float *bsdf_pdf,
    ccl_private float *mis_pdf,
    ccl_private float *unguided_bsdf_pdf,
    ccl_private float2 *sampled_roughness,
    ccl_private float *eta,
    const ccl_private RNGState *rng_state,
    ccl_private float &r_avg_roughness_squared,
    const int split_i = 0,
    const int num_splits = 1,
    const uint32_t split_seed = 0u,
    ccl_private float *guided_bsdf_pdf = nullptr)
{
  kernel_assert(CLOSURE_IS_BSDF(sc->type));
  r_avg_roughness_squared = 0.0f;
  *bsdf_pdf = 0.0f;
  *mis_pdf = 0.0f;
  *unguided_bsdf_pdf = 0.0f;
  if (guided_bsdf_pdf) {
    *guided_bsdf_pdf = -1.0f;
  }

  const bool active_guiding = (kernel_data.kernel_features & KERNEL_FEATURE_PATH_GUIDING) &&
                              kernel_data.integrator.use_guiding &&
                              kernel_data.integrator.use_surface_guiding &&
                              (kernel_data.integrator.guiding_runtime_flags &
                               GUIDING_RUNTIME_SURFACE) != 0 &&
                              guiding_dist != nullptr && guiding_dist->valid &&
                              !CLOSURE_IS_BSDF_TRANSPARENT(sc->type) &&
                              (sc->type != CLOSURE_BSDF_HAIR_HUANG_ID) &&
                              (bsdf_get_specular_roughness_squared(sc) > 1.0e-8f);

  const bool use_ris = active_guiding &&
                       (kernel_data.integrator.guiding_directional_sampling_type ==
                        GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS);
  const bool do_bsdf_sample = (!active_guiding) || use_ris ||
                              (rand_bsdf_guiding >= guiding_dist->alpha);

  int c0_label = LABEL_NONE;
  float c0_pdf = 0.0f;
  float c0_rough2 = 0.0f;

  /* --- Single BSDF sample call site --- */
  if (do_bsdf_sample) {
    c0_label = surface_shader_bsdf_sample_closure(
        kg, sd, sc, rand_bsdf, bsdf_eval, wo, &c0_pdf, sampled_roughness, eta, c0_rough2);

    if (!active_guiding) {
      *unguided_bsdf_pdf = c0_pdf;
      *bsdf_pdf = c0_pdf;
      *mis_pdf = c0_pdf;
      r_avg_roughness_squared = c0_rough2;
      return c0_label;
    }
  }

  return surface_shader_bsdf_guided_finish(kg,
                                           sd,
                                           rand_bsdf,
                                           rand_bsdf_guiding,
                                           guiding_dist,
                                           do_bsdf_sample,
                                           c0_label,
                                           c0_pdf,
                                           c0_rough2,
                                           bsdf_eval,
                                           wo,
                                           bsdf_pdf,
                                           mis_pdf,
                                           unguided_bsdf_pdf,
                                           sampled_roughness,
                                           eta,
                                           rng_state,
                                           r_avg_roughness_squared,
                                           split_i,
                                           num_splits,
                                           split_seed,
                                           guided_bsdf_pdf);
}

#endif

ccl_device float surface_shader_average_roughness(const ccl_private ShaderData *sd)
{
  float roughness = 0.0f;
  float sum_weight = 0.0f;

  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSDF(sc->type)) {
      /* `sqrt()` once to undo the squaring from multiplying roughness on the
       * two axes, and once for the squared roughness convention. */
      const float value = bsdf_get_roughness_pass_squared(sc);
      if (value >= 0.0f) {
        const float weight = fabsf(average(sc->weight));
        roughness += weight * sqrtf(sqrtf(value));
        sum_weight += weight;
      }
    }
  }

  return (sum_weight > 0.0f) ? roughness / sum_weight : 1.0f;
}

ccl_device Spectrum surface_shader_transparency(const ccl_private ShaderData *sd)
{
  if (sd->shader_flag & SD_HAS_ONLY_VOLUME) {
    return one_spectrum();
  }
  if (sd->runtime_flag & (SR_TRANSPARENT | SR_RAY_PORTAL)) {
    return sd->closure_transparent_extinction;
  }
  return zero_spectrum();
}

ccl_device Spectrum surface_shader_alpha(const ccl_private ShaderData *sd)
{
  Spectrum alpha = one_spectrum() - surface_shader_transparency(sd);

  alpha = saturate(alpha);

  return alpha;
}

ccl_device Spectrum surface_shader_diffuse(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  Spectrum eval = zero_spectrum();

  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSDF_DIFFUSE(sc->type) || CLOSURE_IS_BSSRDF(sc->type)) {
      eval += closure_albedo(kg, sd, sc, true, true);
    }
  }

  return eval;
}

ccl_device Spectrum surface_shader_glossy(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  Spectrum eval = zero_spectrum();

  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSDF_GLOSSY(sc->type) || CLOSURE_IS_GLASS(sc->type)) {
      eval += closure_albedo(kg, sd, sc, true, false);
    }
  }

  return eval;
}

ccl_device Spectrum surface_shader_transmission(KernelGlobals kg, const ccl_private ShaderData *sd)
{
  Spectrum eval = zero_spectrum();

  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSDF_TRANSMISSION(sc->type) || CLOSURE_IS_GLASS(sc->type)) {
      eval += closure_albedo(kg, sd, sc, false, true);
    }
  }

  return eval;
}

ccl_device float3 surface_shader_average_normal(const ccl_private ShaderData *sd)
{
  float3 N = zero_float3();

  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];
    if (CLOSURE_IS_BSDF_OR_BSSRDF(sc->type)) {
      N += sc->N * fabsf(average(sc->weight));
    }
  }

  return (is_zero(N)) ? sd->N : normalize(N);
}

ccl_device Spectrum surface_shader_ao(const ccl_private ShaderData *sd,
                                      const float ao_factor,
                                      ccl_private float3 *N_)
{
  Spectrum eval = zero_spectrum();
  float3 N = zero_float3();

  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSDF_DIFFUSE(sc->type)) {
      const ccl_private DiffuseBsdf *bsdf = (const ccl_private DiffuseBsdf *)sc;
      eval += sc->weight * ao_factor;
      N += bsdf->N * fabsf(average(sc->weight));
    }
  }

  *N_ = (is_zero(N)) ? sd->N : normalize(N);
  return eval;
}

#ifdef __SUBSURFACE__
ccl_device float3 surface_shader_bssrdf_normal(const ccl_private ShaderData *sd)
{
  float3 N = zero_float3();

  for (int i = 0; i < sd->num_closure; i++) {
    const ccl_private ShaderClosure *sc = &sd->closure[i];

    if (CLOSURE_IS_BSSRDF(sc->type)) {
      const ccl_private Bssrdf *bssrdf = (const ccl_private Bssrdf *)sc;
      const float avg_weight = fabsf(average(sc->weight));

      N += bssrdf->N * avg_weight;
    }
  }

  return (is_zero(N)) ? sd->N : normalize(N);
}
#endif /* __SUBSURFACE__ */

/* Constant emission optimization */

ccl_device bool surface_shader_constant_emission(KernelGlobals kg,
                                                 const int shader,
                                                 ccl_private Spectrum *eval)
{
  const int shader_index = shader & SHADER_MASK;
  const int shader_flag = kernel_data_fetch(shaders, shader_index).flags;

  if (shader_flag & SD_HAS_CONSTANT_EMISSION) {
    const float3 emission_rgb = make_float3(
        kernel_data_fetch(shaders, shader_index).constant_emission[0],
        kernel_data_fetch(shaders, shader_index).constant_emission[1],
        kernel_data_fetch(shaders, shader_index).constant_emission[2]);
    *eval = rgb_to_spectrum(emission_rgb);

    return true;
  }

  return false;
}

/* Background */

ccl_device Spectrum surface_shader_background(const ccl_private ShaderData *sd)
{
  if (sd->runtime_flag & SR_EMISSION) {
    return sd->closure_emission_background;
  }
  return zero_spectrum();
}

/* Emission */

ccl_device Spectrum surface_shader_emission(const ccl_private ShaderData *sd)
{
  if (sd->runtime_flag & SR_EMISSION) {
    return emissive_simple_eval(sd->Ng, sd->wi) * sd->closure_emission_background;
  }
  return zero_spectrum();
}

/* Holdout */

ccl_device Spectrum surface_shader_apply_holdout(ccl_private ShaderData *sd)
{
  Spectrum weight = zero_spectrum();

  /* For objects marked as holdout, preserve transparency and remove all other
   * closures, replacing them with a holdout weight. */
  if (sd->object_flag & SD_OBJECT_HOLDOUT_MASK) {
    if ((sd->runtime_flag & SR_TRANSPARENT) && !(sd->shader_flag & SD_HAS_ONLY_VOLUME)) {
      weight = one_spectrum() - sd->closure_transparent_extinction;

      for (int i = 0; i < sd->num_closure; i++) {
        ccl_private ShaderClosure *sc = &sd->closure[i];
        if (!CLOSURE_IS_BSDF_TRANSPARENT(sc->type)) {
          sc->type = NBUILTIN_CLOSURES;
        }
      }

      sd->runtime_flag &= (~SR_CLOSURE_FLAG | SR_TRANSPARENT | SR_BSDF);
    }
    else {
      weight = one_spectrum();
    }
  }
  else {
    for (int i = 0; i < sd->num_closure; i++) {
      const ccl_private ShaderClosure *sc = &sd->closure[i];
      if (CLOSURE_IS_HOLDOUT(sc->type)) {
        weight += sc->weight;
      }
    }
  }

  return weight;
}

/* Surface Evaluation */

template<uint64_t node_feature_mask, typename ConstIntegratorGenericState>
ccl_device void surface_shader_eval(KernelGlobals kg,
                                    ConstIntegratorGenericState state,
                                    ccl_private ShaderData *ccl_restrict sd,
                                    ccl_global float *ccl_restrict buffer,
                                    const PathRayVisibility path_visibility,
                                    const uint32_t path_flag,
                                    bool use_caustics_storage = false)
{
  /* Initialize additional RNG for BSDFs and image textures. */
  sd->lcg_state = integrator_state_lcg_init(state, 0xb4bc3953);

  /* If path is being terminated, we are tracing a shadow ray or evaluating
   * emission, then we don't need to store closures. The emission and shadow
   * shader data also do not have a closure array to save GPU memory. */
  int max_closures;
  if ((path_visibility & PATH_RAY_VISIBILITY_SHADOW) ||
      (path_flag & (PATH_RAY_TERMINATE | PATH_RAY_EMISSION)))
  {
    max_closures = 0;
  }
  else {
    max_closures = use_caustics_storage ? CAUSTICS_MAX_CLOSURE : kernel_data.max_closures;
  }

  sd->num_closure = 0;
  sd->num_closure_left = max_closures;
  sd->closure_transparent_extinction = zero_spectrum();

#ifdef __OSL__
  if (kernel_data.kernel_features & KERNEL_FEATURE_OSL_SHADING) {
    osl_eval_nodes<SHADER_TYPE_SURFACE>(kg, state, sd, path_visibility, path_flag);
  }
  else
#endif
  {
#ifdef __SVM__
    svm_eval_nodes<node_feature_mask, SHADER_TYPE_SURFACE>(
        kg, state, sd, buffer, path_visibility, path_flag);
#else
    if (sd->object == OBJECT_NONE) {
      sd->closure_emission_background = make_spectrum(0.8f);
      sd->runtime_flag |= SR_EMISSION;
    }
    else {
      bsdf_diffuse_setup(sd, sd->N, make_spectrum(0.8f));
    }
#endif
  }
}

CCL_NAMESPACE_END
