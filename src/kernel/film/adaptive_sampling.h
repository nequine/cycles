/* SPDX-FileCopyrightText: 2019-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/film/write.h"

CCL_NAMESPACE_BEGIN

/* Check whether the pixel has converged and should not be sampled anymore. */

ccl_device_forceinline bool film_need_sample_pixel(KernelGlobals kg,
                                                   ConstIntegratorState state,
                                                   ccl_global float *render_buffer)
{
  if (kernel_data.film.pass_adaptive_aux_buffer == PASS_UNUSED) {
    return true;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;
  return buffer[aux_w_offset] == 0.0f;
}

/* Convert exposure-scaled linear RGB into perceptual Oklab after smooth HDR
 * highlight compression `c / (1 + c)` and a dark-adaptation floor `c0 = 0.001`
 * to prevent infinite cube-root derivatives near zero. */
ccl_device_forceinline float3 film_adaptive_rgb_to_oklab(const float3 rgb)
{
  const float r = fmaxf(rgb.x, 0.0f);
  const float g = fmaxf(rgb.y, 0.0f);
  const float b = fmaxf(rgb.z, 0.0f);

  /* Smooth HDR rolloff into [0, 1): near-identity in shadows/midtones while
   * naturally tapering overexposed highlights so blown-out areas stop early. */
  const float tr = r / (1.0f + r);
  const float tg = g / (1.0f + g);
  const float tb = b / (1.0f + b);

  const float l = 0.4122214708f * tr + 0.5363325363f * tg + 0.0514459929f * tb;
  const float m = 0.2119034982f * tr + 0.6806995451f * tg + 0.1073969566f * tb;
  const float s = 0.0883024619f * tr + 0.2817188376f * tg + 0.6299787005f * tb;

  /* Dark-adaptation floor (~0.1% linear, ~3/255 sRGB): avoids cbrt's infinite
   * derivative at 0 so pitch-black shadow corners do not burn samples. Note
   * that the constant shift cancels when differencing two Oklab values. */
  const float c0 = 0.001f;
  const float l_ = powf(l + c0, 1.0f / 3.0f);
  const float m_ = powf(m + c0, 1.0f / 3.0f);
  const float s_ = powf(s + c0, 1.0f / 3.0f);

  return make_float3(0.2104542553f * l_ + 0.7936177850f * m_ - 0.0040720468f * s_,
                     1.9779984951f * l_ - 2.4285922050f * m_ + 0.4505937099f * s_,
                     0.0259040371f * l_ + 0.7827717662f * m_ - 0.8086757660f * s_);
}

/* Determines whether to continue sampling a given pixel or if it has sufficiently converged. */

ccl_device bool film_adaptive_sampling_convergence_check(KernelGlobals kg,
                                                         ccl_global float *render_buffer,
                                                         const int x,
                                                         const int y,
                                                         const float threshold,
                                                         const int reset,
                                                         const int offset,
                                                         const int stride)
{
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);
  kernel_assert(kernel_data.film.pass_sample_count != PASS_UNUSED);

  const int render_pixel_index = offset + x + y * stride;
  ccl_global float *buffer = render_buffer +
                             (uint64_t)render_pixel_index * kernel_data.film.pass_stride;

  const float4 A = kernel_read_pass_float4(buffer + kernel_data.film.pass_adaptive_aux_buffer);
  if (!reset && A.w != 0.0f) {
    /* If the pixel was considered converged, its state will not change in this kernel. Early
     * output before doing any math.
     *
     * TODO(sergey): On a GPU it might be better to keep thread alive for better coherency? */
    return true;
  }

  const float4 I = kernel_read_pass_float4(buffer + kernel_data.film.pass_combined);

  const float sample = __float_as_uint(buffer[kernel_data.film.pass_sample_count]);
  const float intensity_scale = kernel_data.film.exposure / sample;

  float error;
  if (kernel_data.integrator.use_perceptual_adaptive_sampling) {
    /* Albedo-demodulated perceptual Oklab stopping (P1.1).
     * Scaled by 5.0f to match Integrator::get_adaptive_sampling()'s threshold * 5.0f
     * convention so user adaptive_threshold directly corresponds to Oklab delta-E. */
    const float3 I_rgb = max(make_float3(I.x, I.y, I.z) * intensity_scale, zero_float3());
    const float3 A_rgb = max(make_float3(A.x, A.y, A.z) * intensity_scale, zero_float3());

    error = 5.0f * len(film_adaptive_rgb_to_oklab(I_rgb) - film_adaptive_rgb_to_oklab(A_rgb));

    if (kernel_data.film.pass_denoising_albedo != PASS_UNUSED) {
      const float3 albedo = max(
          kernel_read_pass_float3(buffer + kernel_data.film.pass_denoising_albedo) / sample,
          zero_float3());
      /* Scalar albedo scale protects saturated materials from per-channel blowups on
       * cross-channel specular reflections, while sqrt demodulation balances dark matte
       * illumination quality (for OIDN & tone-mapping) against deep pitch-black shadows. */
      const float albedo_luma = linear_rgb_to_gray(kg, albedo);
      const float albedo_scale = clamp(
          fmaxf(albedo_luma, 0.5f * reduce_max(albedo)), 0.02f, 1.0f);
      const float inv_denom = 1.0f / sqrtf(albedo_scale);
      const float demod_error = 5.0f *
                                len(film_adaptive_rgb_to_oklab(I_rgb * inv_denom) -
                                    film_adaptive_rgb_to_oklab(A_rgb * inv_denom));
      /* Taking max(beauty, demod) preserves full sensitivity on specular highlights over
       * dark diffuse albedos (where dividing by albedo would over-compress via c/(1+c)). */
      error = fmaxf(error, demod_error);
    }
  }
  else {
    /* Legacy linear RGB L1 stopping heuristic from section 2.1 of
     * "A hierarchical automatic stopping condition for Monte Carlo global illumination". */
    const float error_difference = (fabsf(I.x - A.x) + fabsf(I.y - A.y) + fabsf(I.z - A.z)) *
                                   intensity_scale;
    const float intensity = (I.x + I.y + I.z) * intensity_scale;

    float error_normalize;
    if (intensity < 1.0f) {
      error_normalize = sqrtf(intensity);
    }
    else {
      error_normalize = intensity;
    }

    /* A small epsilon is added to the divisor to prevent division by zero. */
    error = error_difference / (0.0001f + error_normalize);
  }

  const bool did_converge = (error < threshold);

  const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;
  buffer[aux_w_offset] = did_converge;

  return did_converge;
}

/* This is a simple box filter in two passes.
 * When a pixel demands more adaptive samples, let its neighboring pixels draw more samples too. */

ccl_device void film_adaptive_sampling_filter_x(KernelGlobals kg,
                                                ccl_global float *render_buffer,
                                                const int y,
                                                const int start_x,
                                                const int width,
                                                const int offset,
                                                const int stride)
{
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);

  bool prev = false;
  for (int x = start_x; x < start_x + width; ++x) {
    int index = offset + x + y * stride;
    ccl_global float *buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
    const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;

    if (buffer[aux_w_offset] == 0.0f) {
      if (x > start_x && !prev) {
        index = index - 1;
        buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
        buffer[aux_w_offset] = 0.0f;
      }
      prev = true;
    }
    else {
      if (prev) {
        buffer[aux_w_offset] = 0.0f;
      }
      prev = false;
    }
  }
}

ccl_device void film_adaptive_sampling_filter_y(KernelGlobals kg,
                                                ccl_global float *render_buffer,
                                                const int x,
                                                const int start_y,
                                                const int height,
                                                const int offset,
                                                const int stride)
{
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);

  bool prev = false;
  for (int y = start_y; y < start_y + height; ++y) {
    int index = offset + x + y * stride;
    ccl_global float *buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
    const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;

    if (buffer[aux_w_offset] == 0.0f) {
      if (y > start_y && !prev) {
        index = index - stride;
        buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
        buffer[aux_w_offset] = 0.0f;
      }
      prev = true;
    }
    else {
      if (prev) {
        buffer[aux_w_offset] = 0.0f;
      }
      prev = false;
    }
  }
}

CCL_NAMESPACE_END
