/* SPDX-FileCopyrightText: 2023 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <map>

#include "util/string.h"

#include "util/array.h"
#include "util/hash.h"
#include "util/tbb.h"

#include "kernel/closure/bsdf_microfacet.h"
#include "kernel/sample/sobol_burley.h"

#include <iostream>

CCL_NAMESPACE_BEGIN

static float precompute_ggx_E(const float rough, const float mu, const float3 rand)
{
  MicrofacetBsdf bsdf;
  bsdf.weight = one_float3();
  bsdf.sample_weight = 1.0f;
  bsdf.N = make_float3(0.0f, 0.0f, 1.0f);
  bsdf.alpha_x = bsdf.alpha_y = sqr(rough);
  bsdf.ior = 1.0f;
  bsdf.T = make_float3(1.0f, 0.0f, 0.0f);

  bsdf_microfacet_ggx_setup(&bsdf);

  float3 omega_in;
  Spectrum eval;
  float pdf = 0.0f;
  float sampled_eta;
  float2 sampled_roughness;
  bsdf_microfacet_ggx_sample(nullptr,
                             (ShaderClosure *)&bsdf,
                             make_float3(0.0f, 0.0f, 1.0f),
                             make_float3(sqrtf(1.0f - sqr(mu)), 0.0f, mu),
                             rand,
                             &eval,
                             &omega_in,
                             &pdf,
                             &sampled_roughness,
                             &sampled_eta);
  if (pdf != 0.0f) {
    return average(eval) / pdf;
  }
  return 0.0f;
}

static float precompute_ggx_glass_E(const float rough,
                                    const float mu,
                                    const float eta,
                                    const float3 rand)
{
  MicrofacetBsdf bsdf;
  bsdf.weight = one_float3();
  bsdf.sample_weight = 1.0f;
  bsdf.N = make_float3(0.0f, 0.0f, 1.0f);
  bsdf.alpha_x = bsdf.alpha_y = sqr(rough);
  bsdf.ior = eta;
  bsdf.T = make_float3(1.0f, 0.0f, 0.0f);

  bsdf_microfacet_ggx_glass_setup(&bsdf);

  float3 omega_in;
  Spectrum eval;
  float pdf = 0.0f;
  float sampled_eta;
  float2 sampled_roughness;
  bsdf_microfacet_ggx_sample(nullptr,
                             (ShaderClosure *)&bsdf,
                             make_float3(0.0f, 0.0f, 1.0f),
                             make_float3(sqrtf(1.0f - sqr(mu)), 0.0f, mu),
                             rand,
                             &eval,
                             &omega_in,
                             &pdf,
                             &sampled_roughness,
                             &sampled_eta);
  if (pdf != 0.0f) {
    return average(eval) / pdf;
  }
  return 0.0f;
}

static float precompute_ggx_gen_schlick_s(
    const float rough, const float mu, const float eta, const float exponent, const float3 rand)
{
  MicrofacetBsdf bsdf;
  bsdf.weight = one_float3();
  bsdf.sample_weight = 1.0f;
  bsdf.N = make_float3(0.0f, 0.0f, 1.0f);
  bsdf.alpha_x = bsdf.alpha_y = sqr(rough);
  bsdf.ior = eta;
  bsdf.T = make_float3(1.0f, 0.0f, 0.0f);

  bsdf_microfacet_ggx_setup(&bsdf);

  FresnelGeneralizedSchlick fresnel;
  fresnel.tint = {one_float3(), one_float3()};
  fresnel.f0 = make_float3(0.0f, 1.0f, 0.0f);
  fresnel.f90 = make_float3(1.0f, 1.0f, 0.0f);
  fresnel.exponent = exponent;

  bsdf.fresnel_type = MicrofacetFresnel::GENERALIZED_SCHLICK;
  bsdf.fresnel = &fresnel;

  float3 omega_in;
  Spectrum eval;
  float pdf = 0.0f;
  float sampled_eta;
  float2 sampled_roughness;
  bsdf_microfacet_ggx_sample(nullptr,
                             (ShaderClosure *)&bsdf,
                             make_float3(0.0f, 0.0f, 1.0f),
                             make_float3(sqrtf(1.0f - sqr(mu)), 0.0f, mu),
                             rand,
                             &eval,
                             &omega_in,
                             &pdf,
                             &sampled_roughness,
                             &sampled_eta);
  if (pdf != 0.0f) {
    /* The idea here is that the resulting Fresnel factor is always bounded by
     * F0..F90, so it's enough to precompute and store the interpolation factor. */
    return saturatef(eval.x / eval.y);
  }
  return 0.0f;
}

/* -------------------------------------------------------------------- */
/** \name Symmetric Additive Sinkhorn Multi-GGX Precomputation
 *
 * Precomputes the symmetric Sinkhorn factors `m` (and anisotropic `E`, `Eavg`)
 * such that the reciprocal multi-scattering BRDF
 *   f(wi, wo) = (F + F_ms * m(wi) * m(wo)) * f_1(wi, wo)
 * conserves energy exactly across all angles while preserving the sharp
 * single-scatter VNDF distribution and single-sample efficiency.
 * \{ */

static float precompute_mu_smith(const float3 w, const float alpha_x, const float alpha_y)
{
  const float amax = max(alpha_x, alpha_y);
  if (amax <= 1e-7f) {
    return clamp(w.z, 1e-5f, 1.0f);
  }
  const float d = sqrtf(sqr(alpha_x * w.x) + sqr(alpha_y * w.y) + sqr(amax * w.z));
  return (d > 1e-12f) ? clamp((amax * w.z) / d, 1e-5f, 1.0f) : 1.0f;
}

static float precompute_c_smith_minor_x(const float3 w, const float alpha_x, const float alpha_y)
{
  const float ax2 = sqr(alpha_x * w.x);
  const float ay2 = sqr(alpha_y * w.y);
  const float denom = ax2 + ay2;
  return (denom > 1e-18f) ? saturatef(ax2 / denom) : 0.5f;
}

/* Solve m[a] * sum_b(S[a][b] * m[b]) = max(0, W[a] - sum_b(S[a][b]))
 * for a symmetric non-negative transition matrix S. */
static void solve_sinkhorn_system(const int n,
                                  const std::vector<double> &W,
                                  const std::vector<double> &S,
                                  std::vector<double> &E_out,
                                  std::vector<double> &m_out)
{
  E_out.assign(n, 1.0);
  m_out.assign(n, 0.0);
  std::vector<double> target(n, 0.0);

  for (int a = 0; a < n; a++) {
    double row_sum = 0.0;
    for (int b = 0; b < n; b++) {
      row_sum += S[a * n + b];
    }
    if (W[a] > 1e-18) {
      E_out[a] = std::clamp(row_sum / W[a], 0.0, 1.0);
      target[a] = std::max(W[a] - row_sum, 0.0);
    }
    else {
      E_out[a] = 1.0;
      target[a] = 0.0;
    }
    m_out[a] = (target[a] > 1e-18) ?
                   std::sqrt(std::max(1.0 - E_out[a], 0.0) / std::max(E_out[a], 1e-4)) :
                   0.0;
  }

  std::vector<double> m_new(n, 0.0);
  for (int iter = 0; iter < 2000; iter++) {
    double max_rel = 0.0;
    for (int a = 0; a < n; a++) {
      if (target[a] <= 1e-18) {
        m_new[a] = 0.0;
        continue;
      }
      double acc = 0.0;
      for (int b = 0; b < n; b++) {
        acc += S[a * n + b] * m_out[b];
      }
      if (acc <= 1e-24) {
        m_new[a] = 0.0;
        continue;
      }
      const double mn = std::sqrt(m_out[a] * target[a] / acc);
      if (m_out[a] > 1e-12) {
        max_rel = std::max(max_rel, std::fabs(mn - m_out[a]) / m_out[a]);
      }
      m_new[a] = mn;
    }
    m_out.swap(m_new);
    if (max_rel < 1e-11) {
      break;
    }
  }
}

static void print_cpp_table(const std::string &name,
                            const std::vector<float> &data,
                            const int nx,
                            const int ny,
                            const int nz_total)
{
  std::cout << "static const float table_" << name << "[" << data.size() << "] = {" << std::endl;
  for (int z = 0; z < nz_total; z++) {
    for (int y = 0; y < ny; y++) {
      std::cout << "  ";
      for (int x = 0; x < nx; x++) {
        const size_t idx = (size_t(z) * ny + y) * nx + x;
        std::cout << std::to_string(data[idx]);
        if (x + 1 < nx) {
          std::cout << "f, ";
        }
        else if (y + 1 < ny || z + 1 < nz_total) {
          std::cout << "f,";
        }
        else {
          std::cout << "f";
        }
      }
      std::cout << std::endl;
    }
    if (ny > 1 && z + 1 < nz_total) {
      std::cout << std::endl;
    }
  }
  std::cout << "};" << std::endl;
}

static bool precompute_ggx_m_table()
{
  const int NR = GGX_M_RES_ROUGH;
  const int NY = GGX_M_RES_MU;
  const int samples_per_bin = 1 << 18;

  std::vector<float> table(NR * NY, 0.0f);

  parallel_for(0, NR, [&](int64_t ir) {
    if (ir == 0) {
      for (int iy = 0; iy < NY; iy++) {
        table[iy * NR + ir] = 0.0f;
      }
      return;
    }

    const float rough = float(ir) / float(NR - 1);
    const float alpha = sqr(rough);
    const float alpha2 = sqr(alpha);

    std::vector<double> W(NY, 0.0);
    std::vector<double> S_raw(NY * NY, 0.0);

    for (int iy = 0; iy < NY; iy++) {
      const float y_lo = (iy == 0) ? 0.0f : (float(iy) - 0.5f) / float(NY - 1);
      const float y_hi = (iy == NY - 1) ? 1.0f : (float(iy) + 0.5f) / float(NY - 1);
      const float dy = y_hi - y_lo;
      const uint seed = hash_uint2(uint(ir), uint(iy));

      for (int s = 0; s < samples_per_bin; s++) {
        const float4 rand = sobol_burley_sample_4D(s, 0, seed, 0xffffffff);
        const float yi = y_lo + dy * rand.z;
        const float mu = max(1e-5f, yi * yi);
        const double jac = 4.0 * double(yi) * double(yi) * double(yi) * double(dy) /
                           double(samples_per_bin);
        W[iy] += jac;

        const float sin_i = safe_sqrtf(1.0f - mu * mu);
        const float3 wi = make_float3(sin_i, 0.0f, mu);
        const float lambdaI = bsdf_lambda<MicrofacetType::GGX>(alpha2, mu);

        const float3 H = microfacet_ggx_sample_vndf(wi, alpha, alpha, make_float2(rand.x, rand.y));
        const float cos_HI = dot(wi, H);
        if (cos_HI <= 0.0f) {
          continue;
        }
        const float3 wo = 2.0f * cos_HI * H - wi;
        if (wo.z <= 0.0f) {
          continue;
        }
        const float lambdaO = bsdf_lambda<MicrofacetType::GGX>(alpha2, wo.z);
        const double w1 = double(1.0f + lambdaI) / double(1.0f + lambdaI + lambdaO);

        const float yo = safe_sqrtf(wo.z);
        const int jy = clamp(int(yo * float(NY - 1) + 0.5f), 0, NY - 1);
        S_raw[iy * NY + jy] += jac * w1;
      }
    }

    /* Inverse-variance weighted symmetrization (exact unbiased estimator of S_ij = S_ji). */
    std::vector<double> S_sym(NY * NY, 0.0);
    for (int a = 0; a < NY; a++) {
      S_sym[a * NY + a] = S_raw[a * NY + a];
      for (int b = a + 1; b < NY; b++) {
        const double denom = W[a] + W[b];
        const double val = (denom > 1e-30) ?
                               (W[b] * S_raw[a * NY + b] + W[a] * S_raw[b * NY + a]) / denom :
                               0.0;
        S_sym[a * NY + b] = S_sym[b * NY + a] = val;
      }
    }

    std::vector<double> E, m;
    solve_sinkhorn_system(NY, W, S_sym, E, m);
    for (int iy = 0; iy < NY; iy++) {
      table[iy * NR + ir] = max(0.0f, float(m[iy]));
    }
  });

  print_cpp_table("ggx_m", table, NR, NY, 1);
  return true;
}

struct AnisoPrecomputeResult {
  std::vector<float> table_m;
  std::vector<float> table_E;
  std::vector<float> table_Eavg;
};

static AnisoPrecomputeResult compute_ggx_aniso_tables()
{
  const int NR = GGX_ANISO_RES_ROUGH;
  const int NY = GGX_ANISO_RES_MU;
  const int NK = GGX_ANISO_RES_KAPPA;
  const int NP = GGX_ANISO_RES_PHI;
  const int NS = NY * NP;
  const int samples_per_slice = 1 << 21;

  AnisoPrecomputeResult res;
  res.table_m.assign(NR * NY * NK * NP, 0.0f);
  res.table_E.assign(NR * NY * NK * NP, 1.0f);
  res.table_Eavg.assign(NR * NK, 1.0f);

  parallel_for(0, NR * NK, [&](int64_t slice_idx) {
    const int ir = int(slice_idx % NR);
    const int ik = int(slice_idx / NR);

    if (ir == 0) {
      res.table_Eavg[ik * NR + ir] = 1.0f;
      for (int ip = 0; ip < NP; ip++) {
        for (int iy = 0; iy < NY; iy++) {
          const size_t idx = (((size_t(ip) * NK + ik) * NY) + iy) * NR + ir;
          res.table_E[idx] = 1.0f;
          res.table_m[idx] = 0.0f;
        }
      }
      return;
    }

    const float rmax = float(ir) / float(NR - 1);
    const float amax = sqr(rmax);
    const float zk = float(ik) / float(NK - 1);
    const float kappa = sqr(zk);
    const bool collapse_phi = (ik == 0 || ik == NK - 1);
    const int n_bins = collapse_phi ? NY : NS;

    const float ax = (ik == 0) ? 1e-6f : max(1e-6f, amax * kappa);
    const float ay = amax;

    std::vector<double> W(n_bins, 0.0);
    std::vector<int64_t> cnt(n_bins, 0);
    std::vector<double> S_raw(n_bins * n_bins, 0.0);

    const uint seed = hash_uint2(uint(ir), uint(ik) + 1024u);
    const double inv_n = 1.0 / double(samples_per_slice);

    for (int s = 0; s < samples_per_slice; s++) {
      const float4 rand = sobol_burley_sample_4D(s, 0, seed, 0xffffffff);

      /* Importance-sample directions smoothly so every bin is densely populated,
       * including extreme anisotropy near kappa -> 0 and grazing y_smith -> 0. */
      const float ys = clamp(rand.z, 1e-4f, 1.0f);
      double phi;
      float mu;
      double jac;
      if (ik == 0) {
        /* 1D groove limit (kappa = 0): sample (y_mu = sqrt(mu), phi) directly with bounded
         * Jacobian 4 * y_mu^3 (avoids the 1/sin^2(phi) singularity at phi -> 0, ys -> 1). */
        phi = double(M_PI_2_F) * double(rand.w);
        mu = clamp(ys * ys, 1e-6f, 1.0f);
        jac = 4.0 * double(ys) * double(ys) * double(ys) * inv_n;
      }
      else {
        /* Stretched azimuth: tan(phi) = kappa * tan(psi) maps cos^2(psi) == c_smith uniformly. */
        const double u = double(ys) * double(ys);
        const double u2 = u * u;
        const double psi = double(M_PI_2_F) * double(rand.w);
        const double cpsi = std::cos(psi);
        const double spsi = std::sin(psi);
        const double denom_psi = cpsi * cpsi + double(kappa) * double(kappa) * spsi * spsi;
        phi = std::atan2(double(kappa) * spsi, cpsi);
        const double j_phi = double(kappa) / std::max(denom_psi, 1e-18);

        const double cphi = std::cos(phi);
        const double sphi = std::sin(phi);
        const double s_phi2 = double(kappa) * double(kappa) * cphi * cphi + sphi * sphi;
        const double denom_u = std::max(1.0 - u2 + s_phi2 * u2, 1e-18);
        const double mu2 = (s_phi2 * u2) / denom_u;
        mu = clamp(float(std::sqrt(mu2)), 1e-6f, 1.0f);
        const double j_mu2 = (4.0 * double(ys) * double(ys) * double(ys) * s_phi2) /
                             (denom_u * denom_u);
        jac = j_mu2 * j_phi * inv_n;
      }

      const double cphi = std::cos(phi);
      const double sphi = std::sin(phi);
      const float sin_i = safe_sqrtf(1.0f - mu * mu);
      const float3 wi = make_float3(sin_i * float(cphi), sin_i * float(sphi), mu);

      const float yi = safe_sqrtf(precompute_mu_smith(wi, ax, ay));
      const int iy = clamp(int(yi * float(NY - 1) + 0.5f), 0, NY - 1);
      const int ip = collapse_phi ?
                         0 :
                         clamp(int(precompute_c_smith_minor_x(wi, ax, ay) * float(NP - 1) + 0.5f),
                               0,
                               NP - 1);
      const int a = ip * NY + iy;
      W[a] += jac;
      cnt[a]++;

      const float lambdaI = bsdf_aniso_lambda<MicrofacetType::GGX>(ax, ay, wi);
      const float3 H = microfacet_ggx_sample_vndf(wi, ax, ay, make_float2(rand.x, rand.y));
      const float cos_HI = dot(wi, H);
      if (cos_HI <= 0.0f) {
        continue;
      }
      const float3 wo = 2.0f * cos_HI * H - wi;
      if (wo.z <= 0.0f) {
        continue;
      }
      const float lambdaO = bsdf_aniso_lambda<MicrofacetType::GGX>(ax, ay, wo);
      const double w1 = double(1.0f + lambdaI) / double(1.0f + lambdaI + lambdaO);

      const float yo = safe_sqrtf(precompute_mu_smith(wo, ax, ay));
      const int jy = clamp(int(yo * float(NY - 1) + 0.5f), 0, NY - 1);
      const int jp = collapse_phi ?
                         0 :
                         clamp(int(precompute_c_smith_minor_x(wo, ax, ay) * float(NP - 1) + 0.5f),
                               0,
                               NP - 1);
      const int b = jp * NY + jy;
      S_raw[a * n_bins + b] += jac * w1;
    }

    /* Inverse-variance weighted symmetrization. */
    std::vector<double> inv_var(n_bins, 0.0);
    for (int a = 0; a < n_bins; a++) {
      inv_var[a] = (W[a] > 1e-24 && cnt[a] > 0) ? (double(cnt[a]) / W[a]) : 0.0;
    }
    std::vector<double> S_sym(n_bins * n_bins, 0.0);
    double total_S = 0.0;
    double total_W = 0.0;
    for (int a = 0; a < n_bins; a++) {
      total_W += W[a];
      S_sym[a * n_bins + a] = S_raw[a * n_bins + a];
      total_S += S_sym[a * n_bins + a];
      for (int b = a + 1; b < n_bins; b++) {
        const double denom = inv_var[a] + inv_var[b];
        const double val = (denom > 1e-30) ? (inv_var[a] * S_raw[a * n_bins + b] +
                                              inv_var[b] * S_raw[b * n_bins + a]) /
                                                 denom :
                                             0.0;
        S_sym[a * n_bins + b] = S_sym[b * n_bins + a] = val;
        total_S += 2.0 * val;
      }
    }

    res.table_Eavg[ik * NR + ir] = (total_W > 1e-18) ? saturatef(float(total_S / total_W)) : 1.0f;

    std::vector<double> E, m;
    solve_sinkhorn_system(n_bins, W, S_sym, E, m);

    for (int ip = 0; ip < NP; ip++) {
      const int src_p = collapse_phi ? 0 : ip;
      for (int iy = 0; iy < NY; iy++) {
        const int src = src_p * NY + iy;
        const size_t idx = (((size_t(ip) * NK + ik) * NY) + iy) * NR + ir;
        res.table_E[idx] = saturatef(float(E[src]));
        res.table_m[idx] = max(0.0f, float(m[src]));
      }
    }
  });

  return res;
}

/** \} */

inline float ior_parametrization(const float z)
{
  /* This parametrization ensures that the entire [1..inf] range of IORs is covered
   * and that most precision is allocated to the common areas (1-2). */
  return ior_from_F0(sqr(sqr(z)));
}

inline float mu_parametrization(const float y)
{
  /* This parametrization increases the resolution at grazing angles, where the Fresnel
   * can have a significant influence on the directional albedo. */
  return y * y;
}

struct PrecomputeTerm {
  int samples;
  int nx, ny, nz;
  std::function<float(float, float, float, float3)> evaluation;
};

static bool cycles_precompute(std::string name)
{
  if (name == "ggx_m") {
    return precompute_ggx_m_table();
  }
  if (name == "ggx_aniso") {
    const AnisoPrecomputeResult res = compute_ggx_aniso_tables();
    print_cpp_table("ggx_aniso_m",
                    res.table_m,
                    GGX_ANISO_RES_ROUGH,
                    GGX_ANISO_RES_MU,
                    GGX_ANISO_RES_KAPPA * GGX_ANISO_RES_PHI);
    std::cout << std::endl;
    print_cpp_table("ggx_aniso_E",
                    res.table_E,
                    GGX_ANISO_RES_ROUGH,
                    GGX_ANISO_RES_MU,
                    GGX_ANISO_RES_KAPPA * GGX_ANISO_RES_PHI);
    std::cout << std::endl;
    print_cpp_table(
        "ggx_aniso_Eavg", res.table_Eavg, GGX_ANISO_RES_ROUGH, GGX_ANISO_RES_KAPPA, 1);
    return true;
  }

  std::map<string, PrecomputeTerm> precompute_terms;
  /* Overall albedo of the GGX microfacet BRDF, depending on cosI and roughness. */
  precompute_terms["ggx_E"] = {1 << 23,
                               GGX_E_RES_ROUGH,
                               GGX_E_RES_MU,
                               1,
                               [](const float rough, const float y, float, const float3 rand) {
                                 const float mu = mu_parametrization(y);
                                 return precompute_ggx_E(rough, mu, rand);
                               }};
  /* Overall albedo of the GGX microfacet BRDF, averaged over cosI */
  precompute_terms["ggx_Eavg"] = {1 << 26,
                                  GGX_E_RES_ROUGH,
                                  1,
                                  1,
                                  [](const float rough, const float mu, float, const float3 rand) {
                                    return 2.0f * mu * precompute_ggx_E(rough, mu, rand);
                                  }};
  /* Overall albedo of the GGX microfacet BSDF with dielectric Fresnel,
   * depending on cosI and roughness, for IOR>1. */
  precompute_terms["ggx_glass_E"] = {
      1 << 23,
      GGX_GLASS_E_RES_ROUGH,
      GGX_GLASS_E_RES_MU,
      GGX_GLASS_E_RES_IOR,
      [](const float rough, const float y, const float z, const float3 rand) {
        const float ior = ior_parametrization(z);
        const float mu = mu_parametrization(y);
        return precompute_ggx_glass_E(rough, mu, ior, rand);
      }};
  /* Overall albedo of the GGX microfacet BSDF with dielectric Fresnel,
   * averaged over cosI, for IOR>1. */
  precompute_terms["ggx_glass_Eavg"] = {
      1 << 26,
      GGX_GLASS_E_RES_ROUGH,
      1,
      GGX_GLASS_E_RES_IOR,
      [](const float rough, const float mu, const float z, const float3 rand) {
        const float ior = ior_parametrization(z);
        return 2.0f * mu * precompute_ggx_glass_E(rough, mu, ior, rand);
      }};
  /* Overall albedo of the GGX microfacet BSDF with dielectric Fresnel,
   * depending on cosI and roughness, for IOR<1. */
  precompute_terms["ggx_glass_inv_E"] = {
      1 << 23,
      GGX_GLASS_E_RES_ROUGH,
      GGX_GLASS_E_RES_MU,
      GGX_GLASS_E_RES_IOR,
      [](const float rough, const float y, const float z, const float3 rand) {
        const float ior = ior_parametrization(z);
        const float mu = mu_parametrization(y);
        return precompute_ggx_glass_E(rough, mu, 1.0f / ior, rand);
      }};
  /* Overall albedo of the GGX microfacet BSDF with dielectric Fresnel,
   * averaged over cosI, for IOR<1. */
  precompute_terms["ggx_glass_inv_Eavg"] = {
      1 << 26,
      GGX_GLASS_E_RES_ROUGH,
      1,
      GGX_GLASS_E_RES_IOR,
      [](const float rough, const float mu, const float z, const float3 rand) {
        const float ior = ior_parametrization(z);
        return 2.0f * mu * precompute_ggx_glass_E(rough, mu, 1.0f / ior, rand);
      }};

  /* Interpolation factor between F0 and F90 for the generalized Schlick Fresnel,
   * depending on cosI and roughness, for IOR>1, using dielectric Fresnel mode. */
  precompute_terms["ggx_gen_schlick_ior_s"] = {
      1 << 20,
      GGX_GEN_SCHLICK_IOR_S_RES_ROUGH,
      GGX_GEN_SCHLICK_IOR_S_RES_MU,
      GGX_GEN_SCHLICK_IOR_S_RES_IOR,
      [](const float rough, const float y, const float z, const float3 rand) {
        const float ior = ior_parametrization(z);
        const float mu = mu_parametrization(y);
        return precompute_ggx_gen_schlick_s(rough, mu, ior, -1.0f, rand);
      }};

  /* Interpolation factor between F0 and F90 for the generalized Schlick Fresnel,
   * depending on cosI and roughness, for IOR>1. */
  precompute_terms["ggx_gen_schlick_s"] = {
      1 << 20,
      GGX_GEN_SCHLICK_S_RES_ROUGH,
      GGX_GEN_SCHLICK_S_RES_MU,
      GGX_GEN_SCHLICK_S_RES_IOR,
      [](const float rough, const float y, const float z, const float3 rand) {
        /* Remap 0..1 to 0..inf, with 0.5 mapping to 5 (the default value). */
        const float exponent = 5.0f * ((1.0f - z) / z);
        const float mu = mu_parametrization(y);
        return precompute_ggx_gen_schlick_s(rough, mu, 1.0f, exponent, rand);
      }};

  if (!precompute_terms.contains(name)) {
    return false;
  }

  const PrecomputeTerm &term = precompute_terms[name];

  const int samples = term.samples;
  const int nz = term.nz;
  const int ny = term.ny;
  const int nx = term.nx;

  std::cout << "static const float table_" << name << "[" << nz * ny * nx << "] = {" << std::endl;
  for (int z = 0; z < nz; z++) {
    array<float> data(nx * ny);
    parallel_for(0, nx * ny, [&](int64_t i) {
      const int y = i / nx;
      const int x = i % nx;
      const uint seed = hash_uint2(x, y);
      double sum = 0.0;
      for (int sample = 0; sample < samples; sample++) {
        const float4 rand = sobol_burley_sample_4D(sample, 0, seed, 0xffffffff);

        const float rough = (nx == 1) ? 0.0f : clamp(float(x) / float(nx - 1), 1e-4f, 1.0f);
        /* We use 1e-2f as min for mu since to the y*y mu parametrization results in 1e-4f. */
        const float mu = (ny == 1) ? rand.w : clamp(float(y) / float(ny - 1), 1e-2f, 1.0f);
        const float ior = (nz == 1) ? 0.0f : clamp(float(z) / float(nz - 1), 1e-4f, 0.99f);

        float value = term.evaluation(rough, mu, ior, make_float3(rand));
        if (isnan(value)) {
          value = 0.0f;
        }
        sum += (double)value;
      }
      data[y * nx + x] = saturatef(float(sum / double(samples)));
    });

    /* Print data formatted as C++ array */
    for (int y = 0; y < ny; y++) {
      std::cout << "  ";
      for (int x = 0; x < nx; x++) {
        std::cout << std::to_string(data[y * nx + x]);
        if (x + 1 < nx) {
          /* Next number will follow in same line */
          std::cout << "f, ";
        }
        else if (y + 1 < ny || z + 1 < nz) {
          /* Next number will follow in next line */
          std::cout << "f,";
        }
        else {
          /* No next number */
          std::cout << "f";
        }
      }
      std::cout << std::endl;
    }
    /* If the array is three-dimensional, put an empty line between each slice. */
    if (ny > 1 && z + 1 < nz) {
      std::cout << std::endl;
    }
  }
  std::cout << "};" << std::endl;

  return true;
}

CCL_NAMESPACE_END

int main(const int argc, const char **argv)
{
  if (argc < 2) {
    return 1;
  }
  return ccl::cycles_precompute(argv[1]) ? 0 : 1;
}
