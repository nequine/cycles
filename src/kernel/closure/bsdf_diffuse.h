/* SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Adapted code from Open Shading Language. */

#pragma once

#include "kernel/constants.h"
#include "kernel/types.h"

#include "kernel/closure/alloc.h"
#include "kernel/sample/mapping.h"
#include "kernel/util/lookup_table.h"

CCL_NAMESPACE_BEGIN

/* Optional reciprocal dielectric top-layer coupling (Kulla-Conty / OpenPBR) for Principled
 * dielectric specular over diffuse / Oren-Nayar: scales the base lobe by
 * `(1 - E_s(wo)) / (1 - E_avg_s)` so that combined with `closure_layering_weight` `(1 - E_s(wi))`
 * the layered BRDF satisfies exact Helmholtz reciprocity and white-furnace energy conservation. */
struct DiffuseLayerExtra {
  float rough_idx;
  float ior_z;
  float is_multi;
  float _pad;
  Spectrum f0;
  Spectrum F_ms;
  Spectrum inv_tavg;
};

static_assert(sizeof(ShaderClosure) >= sizeof(DiffuseLayerExtra),
              "DiffuseLayerExtra is too large!");

struct DiffuseBsdf {
  SHADER_CLOSURE_BASE;

  ccl_private const DiffuseLayerExtra *layer;
};

static_assert(sizeof(ShaderClosure) >= sizeof(DiffuseBsdf), "DiffuseBsdf is too large!");

ccl_device_inline Spectrum bsdf_dielectric_layer_albedo_y(KernelGlobals kg,
                                                          const float rough_idx,
                                                          const float ior_z,
                                                          const float y,
                                                          const Spectrum f0,
                                                          const Spectrum F_ms,
                                                          const bool is_multi)
{
  const float s = lookup_table_read_3D(kg,
                                       rough_idx,
                                       y,
                                       ior_z,
                                       kernel_data.tables.ggx_gen_schlick_ior_s,
                                       GGX_GEN_SCHLICK_IOR_S_RES_ROUGH,
                                       GGX_GEN_SCHLICK_IOR_S_RES_MU,
                                       GGX_GEN_SCHLICK_IOR_S_RES_IOR);
  Spectrum refl = mix(f0, one_spectrum(), s);
  if (is_multi) {
    const float E = lookup_table_read_2D(kg,
                                         rough_idx,
                                         y,
                                         kernel_data.tables.ggx_E,
                                         GGX_E_RES_ROUGH,
                                         GGX_E_RES_MU);
    refl = refl * E + F_ms * (1.0f - E);
  }
  return clamp(refl, zero_spectrum(), one_spectrum());
}

ccl_device_inline Spectrum bsdf_dielectric_layer_transmission(
    KernelGlobals kg, const ccl_private DiffuseLayerExtra *layer, const float cos_N)
{
  const float y = safe_sqrtf(fmaxf(cos_N, 0.0f));
  const Spectrum E_o = bsdf_dielectric_layer_albedo_y(
      kg, layer->rough_idx, layer->ior_z, y, layer->f0, layer->F_ms, layer->is_multi > 0.5f);
  return (one_spectrum() - E_o) * layer->inv_tavg;
}

ccl_device_inline ccl_private const DiffuseLayerExtra *bsdf_dielectric_layer_alloc(
    KernelGlobals kg,
    ccl_private ShaderData *sd,
    const float rough_idx,
    const float ior_z,
    const Spectrum f0,
    const Spectrum F_ms,
    const bool is_multi)
{
  if (sd->num_closure_left < 2) {
    return nullptr;
  }

  ccl_private DiffuseLayerExtra *extra = (ccl_private DiffuseLayerExtra *)closure_alloc_extra(
      sd, sizeof(DiffuseLayerExtra));
  if (!extra) {
    return nullptr;
  }

  /* 4-point Gauss-Legendre quadrature in native LUT coordinate y = sqrt(mu) for
   * E_avg = 2 * int_0^1 E_s(mu) mu dmu = int_0^1 4 y^3 E_s(y^2) dy (<0.03% error even at r=0). */
  const float y0 = 0.0694318442f;
  const float y1 = 0.3300094782f;
  const float y2 = 0.6699905218f;
  const float y3 = 0.9305681558f;
  const float w0 = 0.0002328538f;
  const float w1 = 0.0468740254f;
  const float w2 = 0.3922926413f;
  const float w3 = 0.5606004795f;

  const Spectrum E_avg =
      w0 * bsdf_dielectric_layer_albedo_y(kg, rough_idx, ior_z, y0, f0, F_ms, is_multi) +
      w1 * bsdf_dielectric_layer_albedo_y(kg, rough_idx, ior_z, y1, f0, F_ms, is_multi) +
      w2 * bsdf_dielectric_layer_albedo_y(kg, rough_idx, ior_z, y2, f0, F_ms, is_multi) +
      w3 * bsdf_dielectric_layer_albedo_y(kg, rough_idx, ior_z, y3, f0, F_ms, is_multi);
  const Spectrum T_avg = max(one_spectrum() - E_avg, make_spectrum(1e-4f));

  extra->rough_idx = rough_idx;
  extra->ior_z = ior_z;
  extra->is_multi = is_multi ? 1.0f : 0.0f;
  extra->_pad = 0.0f;
  extra->f0 = f0;
  extra->F_ms = F_ms;
  extra->inv_tavg = one_spectrum() / T_avg;
  return extra;
}

/* DIFFUSE */

ccl_device void bsdf_diffuse_setup(ccl_private ShaderData *sd,
                                   const float3 N,
                                   const Spectrum weight,
                                   ccl_private const DiffuseLayerExtra *layer = nullptr)
{
  ccl_private DiffuseBsdf *bsdf = (ccl_private DiffuseBsdf *)bsdf_alloc(
      sd, sizeof(DiffuseBsdf), weight);
  if (bsdf) {
    bsdf->N = N;
    bsdf->type = CLOSURE_BSDF_DIFFUSE_ID;
    bsdf->layer = layer;
    sd->runtime_flag |= (SR_BSDF | SR_BSDF_HAS_EVAL);
  }
}

ccl_device Spectrum bsdf_diffuse_eval(KernelGlobals kg,
                                      const ccl_private ShaderClosure *sc,
                                      const float3 /*wi*/,
                                      const float3 wo,
                                      ccl_private float *pdf)
{
  const ccl_private DiffuseBsdf *bsdf = (const ccl_private DiffuseBsdf *)sc;
  const float3 N = bsdf->N;

  const float cosNO = fmaxf(dot(N, wo), 0.0f);
  const float pdf_val = cosNO * M_1_PI_F;
  *pdf = pdf_val;
  if (bsdf->layer != nullptr && cosNO > 0.0f) {
    return make_spectrum(pdf_val) * bsdf_dielectric_layer_transmission(kg, bsdf->layer, cosNO);
  }
  return make_spectrum(pdf_val);
}

ccl_device int bsdf_diffuse_sample(KernelGlobals kg,
                                   const ccl_private ShaderClosure *sc,
                                   const float3 Ng,
                                   const float3 /*wi*/,
                                   const float2 rand,
                                   ccl_private Spectrum *eval,
                                   ccl_private float3 *wo,
                                   ccl_private float *pdf)
{
  const ccl_private DiffuseBsdf *bsdf = (const ccl_private DiffuseBsdf *)sc;
  const float3 N = bsdf->N;

  // distribution over the hemisphere
  sample_cos_hemisphere(N, rand, wo, pdf);

  if (dot(Ng, *wo) > 0.0f) {
    if (bsdf->layer != nullptr) {
      const float cosNO = fmaxf(dot(N, *wo), 0.0f);
      *eval = make_spectrum(*pdf) * bsdf_dielectric_layer_transmission(kg, bsdf->layer, cosNO);
    }
    else {
      *eval = make_spectrum(*pdf);
    }
  }
  else {
    *pdf = 0.0f;
    *eval = zero_spectrum();
  }
  return LABEL_REFLECT | LABEL_DIFFUSE;
}

/* TRANSLUCENT */

ccl_device void bsdf_translucent_setup(ccl_private ShaderData *sd,
                                       const float3 N,
                                       const Spectrum weight)
{
  ccl_private DiffuseBsdf *bsdf = (ccl_private DiffuseBsdf *)bsdf_alloc(
      sd, sizeof(DiffuseBsdf), weight);
  if (bsdf) {
    bsdf->N = N;
    bsdf->type = CLOSURE_BSDF_TRANSLUCENT_ID;
    bsdf->layer = nullptr;
    sd->runtime_flag |= (SR_BSDF | SR_BSDF_HAS_EVAL | SR_BSDF_HAS_TRANSMISSION);
  }
}

ccl_device Spectrum bsdf_translucent_eval(const ccl_private ShaderClosure *sc,
                                          const float3 /*wi*/,
                                          const float3 wo,
                                          ccl_private float *pdf)
{
  const ccl_private DiffuseBsdf *bsdf = (const ccl_private DiffuseBsdf *)sc;
  const float3 N = bsdf->N;

  const float cosNO = fmaxf(-dot(N, wo), 0.0f) * M_1_PI_F;
  *pdf = cosNO;
  return make_spectrum(cosNO);
}

ccl_device int bsdf_translucent_sample(const ccl_private ShaderClosure *sc,
                                       const float3 Ng,
                                       const float3 /*wi*/,
                                       const float2 rand,
                                       ccl_private Spectrum *eval,
                                       ccl_private float3 *wo,
                                       ccl_private float *pdf)
{
  const ccl_private DiffuseBsdf *bsdf = (const ccl_private DiffuseBsdf *)sc;
  const float3 N = bsdf->N;

  // we are viewing the surface from the right side - send a ray out with cosine
  // distribution over the hemisphere
  sample_cos_hemisphere(-N, rand, wo, pdf);
  if (dot(Ng, *wo) < 0) {
    *eval = make_spectrum(*pdf);
  }
  else {
    *pdf = 0;
    *eval = zero_spectrum();
  }
  return LABEL_TRANSMIT | LABEL_DIFFUSE;
}

CCL_NAMESPACE_END
