/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <algorithm>

#include "device/device.h"

#include "scene/background.h"
#include "scene/bake.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/stats.h"
#include "scene/tabulated_sobol.h"
#include "scene/volume.h"

#include "kernel/types.h"

#include "util/hash.h"
#include "util/log.h"
#include "util/task.h"
#include "util/time.h"

CCL_NAMESPACE_BEGIN

/* Halton sequence generator using only integer numbers.
 * See https://doi.org/10.1016/0010-4655(91)90064-R for details. */
static float halton(int &a, int &b, int base)
{
  int x = b - a;
  if (x == 1) {
    a = 1;
    b *= base;
  }
  else {
    int y = b / base;
    while (x <= y) {
      y /= base;
    }
    a = (1 + base) * y - x;
  }
  return static_cast<float>(a) / static_cast<float>(b);
}
float2 HaltonSequence::next()
{
  return make_float2(halton(a2, b2, 2) - 0.5f, halton(a3, b3, 3) - 0.5f);
}

NODE_DEFINE(Integrator)
{
  NodeType *type = NodeType::add("integrator", create);

  SOCKET_INT(min_bounce, "Min Bounce", 0);
  SOCKET_INT(max_bounce, "Max Bounce", 7);

  SOCKET_INT(max_diffuse_bounce, "Max Diffuse Bounce", 7);
  SOCKET_INT(max_glossy_bounce, "Max Glossy Bounce", 7);
  SOCKET_INT(max_transmission_bounce, "Max Transmission Bounce", 7);
  SOCKET_INT(max_volume_bounce, "Max Volume Bounce", 7);

  SOCKET_INT(transparent_min_bounce, "Transparent Min Bounce", 0);
  SOCKET_INT(transparent_max_bounce, "Transparent Max Bounce", 7);

  static NodeEnum direct_light_sampling_type_enum;
  direct_light_sampling_type_enum.insert("multiple_importance_sampling",
                                         DIRECT_LIGHT_SAMPLING_MIS);
  direct_light_sampling_type_enum.insert("forward_path_tracing", DIRECT_LIGHT_SAMPLING_FORWARD);
  direct_light_sampling_type_enum.insert("next_event_estimation", DIRECT_LIGHT_SAMPLING_NEE);
  SOCKET_ENUM(direct_light_sampling_type,
              "Direct Light Sampling Type",
              direct_light_sampling_type_enum,
              DIRECT_LIGHT_SAMPLING_MIS);

  SOCKET_INT(ao_bounces, "AO Bounces", 0);
  SOCKET_FLOAT(ao_factor, "AO Factor", 0.0f);
  SOCKET_FLOAT(ao_distance, "AO Distance", FLT_MAX);
  SOCKET_FLOAT(ao_additive_factor, "AO Additive Factor", 0.0f);

  SOCKET_BOOLEAN(volume_ray_marching, "Biased", false);
  SOCKET_INT(volume_max_steps, "Volume Max Steps", 1024);
  SOCKET_FLOAT(volume_step_rate, "Volume Step Rate", 1.0f);
  SOCKET_BOOLEAN(use_volume_decomposition_tracking, "Volume Decomposition Tracking", true);
  SOCKET_BOOLEAN(use_spectral_volume_majorants, "Spectral Volume Majorants", true);
  SOCKET_BOOLEAN(use_progressive_volume_majorants, "Progressive Volume Majorants", true);
  SOCKET_INT(subsurface_max_steps_per_pass, "Subsurface Max Steps Per GPU Pass", 24);
  SOCKET_INT(subsurface_step_cap_min_paths, "Subsurface Step Cap Min Paths", 2048);

  static NodeEnum guiding_distribution_enum;
  guiding_distribution_enum.insert("PARALLAX_AWARE_VMM", GUIDING_TYPE_PARALLAX_AWARE_VMM);
  guiding_distribution_enum.insert("DIRECTIONAL_QUAD_TREE", GUIDING_TYPE_DIRECTIONAL_QUAD_TREE);
  guiding_distribution_enum.insert("VMM", GUIDING_TYPE_VMM);

  static NodeEnum guiding_directional_sampling_type_enum;
  guiding_directional_sampling_type_enum.insert("MIS",
                                                GUIDING_DIRECTIONAL_SAMPLING_TYPE_PRODUCT_MIS);
  guiding_directional_sampling_type_enum.insert("RIS", GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS);
  guiding_directional_sampling_type_enum.insert("ROUGHNESS",
                                                GUIDING_DIRECTIONAL_SAMPLING_TYPE_ROUGHNESS);

  SOCKET_BOOLEAN(use_guiding, "Guiding", false);
  SOCKET_BOOLEAN(deterministic_guiding, "Deterministic Guiding", true);
  SOCKET_BOOLEAN(use_surface_guiding, "Surface Guiding", true);
  SOCKET_FLOAT(surface_guiding_probability, "Surface Guiding Probability", 0.5f);
  SOCKET_BOOLEAN(use_volume_guiding, "Volume Guiding", true);
  SOCKET_FLOAT(volume_guiding_probability, "Volume Guiding Probability", 0.5f);
  SOCKET_INT(guiding_training_samples, "Training Samples", 64);
  SOCKET_BOOLEAN(use_guiding_direct_light, "Guide Direct Light", true);
  SOCKET_BOOLEAN(use_guiding_mis_weights, "Use MIS Weights", true);
  SOCKET_ENUM(guiding_distribution_type,
              "Guiding Distribution Type",
              guiding_distribution_enum,
              GUIDING_TYPE_PARALLAX_AWARE_VMM);
  SOCKET_ENUM(guiding_directional_sampling_type,
              "Guiding Directional Sampling Type",
              guiding_directional_sampling_type_enum,
              GUIDING_DIRECTIONAL_SAMPLING_TYPE_RIS);
  SOCKET_FLOAT(guiding_roughness_threshold, "Guiding Roughness Threshold", 0.05f);
  SOCKET_FLOAT(guiding_auto_gate_kl, "Guiding Auto-Gate KL Threshold", 0.22f);
  SOCKET_BOOLEAN(use_guiding_adrrs, "Guiding ADRRS", true);

  SOCKET_BOOLEAN(caustics_reflective, "Reflective Caustics", true);
  SOCKET_BOOLEAN(caustics_refractive, "Refractive Caustics", true);
  SOCKET_FLOAT(filter_glossy, "Filter Glossy", 1.0f);
  SOCKET_BOOLEAN(use_consistent_path_regularization, "Consistent Path Regularization", true);
  SOCKET_FLOAT(path_regularization_gamma, "Path Regularization Gamma", 0.2f);

  SOCKET_BOOLEAN(use_direct_light, "Use Direct Light", true);
  SOCKET_BOOLEAN(use_indirect_light, "Use Indirect Light", true);
  SOCKET_BOOLEAN(use_diffuse, "Use Diffuse", true);
  SOCKET_BOOLEAN(use_glossy, "Use Glossy", true);
  SOCKET_BOOLEAN(use_transmission, "Use Transmission", true);
  SOCKET_BOOLEAN(use_emission, "Use Emission", true);

  SOCKET_INT(seed, "Seed", 0);

  SOCKET_FLOAT(sample_clamp_direct, "Sample Clamp Direct", 0.0f);
  SOCKET_FLOAT(sample_clamp_indirect, "Sample Clamp Indirect", 10.0f);
  SOCKET_BOOLEAN(motion_blur, "Motion Blur", false);

  SOCKET_INT(aa_samples, "AA Samples", 0);
  SOCKET_BOOLEAN(use_sample_subset, "Use Sample Subset", false);
  SOCKET_INT(sample_subset_offset, "Sample Subset Offset", 0);
  SOCKET_INT(sample_subset_length, "Sample Subset Length", MAX_SAMPLES);

  SOCKET_BOOLEAN(use_adaptive_sampling, "Use Adaptive Sampling", true);
  SOCKET_FLOAT(adaptive_threshold, "Adaptive Threshold", 0.01f);
  SOCKET_INT(adaptive_min_samples, "Adaptive Min Samples", 0);
  SOCKET_BOOLEAN(use_perceptual_adaptive_sampling, "Perceptual Adaptive Sampling", true);

  SOCKET_BOOLEAN(use_light_tree, "Use light tree to optimize many light sampling", true);
  SOCKET_FLOAT(light_sampling_threshold, "Light Sampling Threshold", 0.0f);

  static NodeEnum sampling_pattern_enum;
  sampling_pattern_enum.insert("sobol_burley", SAMPLING_PATTERN_SOBOL_BURLEY);
  sampling_pattern_enum.insert("tabulated_sobol", SAMPLING_PATTERN_TABULATED_SOBOL);
  sampling_pattern_enum.insert("blue_noise_pure", SAMPLING_PATTERN_BLUE_NOISE_PURE);
  sampling_pattern_enum.insert("blue_noise_round", SAMPLING_PATTERN_BLUE_NOISE_ROUND);
  sampling_pattern_enum.insert("blue_noise_first", SAMPLING_PATTERN_BLUE_NOISE_FIRST);
  SOCKET_ENUM(sampling_pattern,
              "Sampling Pattern",
              sampling_pattern_enum,
              SAMPLING_PATTERN_TABULATED_SOBOL);
  SOCKET_FLOAT(scrambling_distance, "Scrambling Distance", 1.0f);

  SOCKET_BOOLEAN(use_pixel_jitter, "Use Pixel Jitter", false);
  SOCKET_BOOLEAN(use_custom_pixel_jitter_sample, "Use custom pixel jitter sample value", false);
  SOCKET_FLOAT_ARRAY(
      custom_pixel_jitter_sample, "Custom pixel jitter sample overwrite value", array<float>());

  static NodeEnum denoiser_type_enum;
  denoiser_type_enum.insert("none", DENOISER_NONE);
  denoiser_type_enum.insert("optix", DENOISER_OPTIX);
  denoiser_type_enum.insert("openimagedenoise", DENOISER_OPENIMAGEDENOISE);
  denoiser_type_enum.insert("dlss", DENOISER_DLSS);

  static NodeEnum denoiser_prefilter_enum;
  denoiser_prefilter_enum.insert("none", DENOISER_PREFILTER_NONE);
  denoiser_prefilter_enum.insert("fast", DENOISER_PREFILTER_FAST);
  denoiser_prefilter_enum.insert("accurate", DENOISER_PREFILTER_ACCURATE);

  static NodeEnum denoiser_quality_enum;
  denoiser_quality_enum.insert("high", DENOISER_QUALITY_HIGH);
  denoiser_quality_enum.insert("balanced", DENOISER_QUALITY_BALANCED);
  denoiser_quality_enum.insert("fast", DENOISER_QUALITY_FAST);

  /* Default to accurate denoising with OpenImageDenoise. For interactive viewport
   * it's best use OptiX and disable the normal pass since it does not always have
   * the desired effect for that denoiser. */
  SOCKET_BOOLEAN(use_denoise, "Use Denoiser", false);
  SOCKET_ENUM(denoiser_type, "Denoiser Type", denoiser_type_enum, DENOISER_OPENIMAGEDENOISE);
  SOCKET_INT(denoise_start_sample, "Start Sample to Denoise", 0);
  SOCKET_INT(denoiser_passes, "Denoiser Passes", DENOISER_PASS_ALBEDO | DENOISER_PASS_NORMAL);
  SOCKET_ENUM(denoiser_prefilter,
              "Denoiser Prefilter",
              denoiser_prefilter_enum,
              DENOISER_PREFILTER_ACCURATE);
  SOCKET_BOOLEAN(denoise_use_gpu, "Denoise on GPU", true);
  SOCKET_ENUM(denoiser_quality, "Denoiser Quality", denoiser_quality_enum, DENOISER_QUALITY_HIGH);
  SOCKET_FLOAT(denoiser_upscale_factor, "Denoiser Upscale Factor", 1.0f);

  return type;
}

Integrator::Integrator() : Node(get_node_type()) {}

Integrator::~Integrator() = default;

void Integrator::device_update(Device *device, DeviceScene *dscene, Scene *scene)
{
  if (!is_modified()) {
    return;
  }

  const scoped_callback_timer timer([scene](double time) {
    if (scene->update_stats) {
      scene->update_stats->integrator.times.add_entry({"device_update", time});
    }
  });

  if (use_denoise && denoiser_type == DENOISER_DLSS) {
    use_pixel_jitter = true;
  }

  KernelIntegrator *kintegrator = &dscene->data.integrator;

  device_free(device, dscene);

  /* integrator parameters */

  /* Plus one so that a bounce of 0 indicates no global illumination, only direct illumination. */
  kintegrator->min_bounce = min_bounce + 1;
  kintegrator->max_bounce = max_bounce + 1;

  kintegrator->max_diffuse_bounce = max_diffuse_bounce + 1;
  kintegrator->max_glossy_bounce = max_glossy_bounce + 1;
  kintegrator->max_transmission_bounce = max_transmission_bounce + 1;
  kintegrator->max_volume_bounce = max_volume_bounce + 1;

  kintegrator->transparent_min_bounce = transparent_min_bounce + 1;

  /* Unlike other type of bounces, 0 transparent bounce means there is no transparent bounce in the
   * scene. */
  kintegrator->transparent_max_bounce = transparent_max_bounce;

  kintegrator->ao_bounces = (ao_factor != 0.0f) ? ao_bounces : 0;
  kintegrator->ao_bounces_distance = ao_distance;
  kintegrator->ao_bounces_factor = ao_factor;
  kintegrator->ao_additive_factor = ao_additive_factor;

  kintegrator->direct_light_sampling_type = direct_light_sampling_type;

  /* Transparent Shadows
   * We only need to enable transparent shadows, if we actually have
   * transparent shaders in the scene. Otherwise we can disable it
   * to improve performance a bit. */
  kintegrator->transparent_shadows = false;
  for (Shader *shader : scene->shaders) {
    if (shader->reference_count() == 0) {
      continue;
    }
    /* keep this in sync with SD_HAS_TRANSPARENT_SHADOW in shader.cpp */
    if ((shader->has_surface_transparent && shader->get_use_transparent_shadow()) ||
        shader->has_volume)
    {
      kintegrator->transparent_shadows = true;
      break;
    }
  }

  /* TODO(sergey): Treat Gaussian splats as semi-transparent objects. */
  /* It will allow accumulation of transparency in the intersect_shadows_all(). */

  kintegrator->volume_ray_marching = volume_ray_marching;
  kintegrator->volume_max_steps = volume_max_steps;
  kintegrator->use_volume_decomposition_tracking = use_volume_decomposition_tracking;
  kintegrator->use_spectral_volume_majorants = use_spectral_volume_majorants;
  kintegrator->use_progressive_volume_majorants = use_progressive_volume_majorants;
  kintegrator->subsurface_max_steps_per_pass = subsurface_max_steps_per_pass;
  kintegrator->subsurface_step_cap_min_paths = subsurface_step_cap_min_paths;

  kintegrator->caustics_reflective = caustics_reflective;
  kintegrator->caustics_refractive = caustics_refractive;
  kintegrator->filter_glossy = (filter_glossy == 0.0f) ? FLT_MAX : 1.0f / filter_glossy;
  kintegrator->differential_widen_scale = min(1.0f, filter_glossy);
  kintegrator->use_consistent_path_regularization = (use_consistent_path_regularization &&
                                                     filter_glossy > 0.0f);
  /* Roughness variance decays as (sample + 1)^(-2 * gamma), so linear roughness alpha_reg
   * decays as (sample + 1)^(-gamma) -> 0 as N -> infinity (asymptotically consistent). */
  const float clamped_gamma = clamp(path_regularization_gamma, 0.0f, 0.5f);
  kintegrator->path_regularization_decay_exp = -2.0f * clamped_gamma;

  kintegrator->filter_closures = 0;
  if (!use_direct_light) {
    kintegrator->filter_closures |= FILTER_CLOSURE_DIRECT_LIGHT;
  }
  if (!use_indirect_light) {
    kintegrator->min_bounce = 1;
    kintegrator->max_bounce = 1;
  }
  if (!use_diffuse) {
    kintegrator->filter_closures |= FILTER_CLOSURE_DIFFUSE;
  }
  if (!use_glossy) {
    kintegrator->filter_closures |= FILTER_CLOSURE_GLOSSY;
  }
  if (!use_transmission) {
    kintegrator->filter_closures |= FILTER_CLOSURE_TRANSMISSION;
  }
  if (!use_emission) {
    kintegrator->filter_closures |= FILTER_CLOSURE_EMISSION;
  }
  if (scene->bake_manager->get_baking()) {
    /* Baking does not need to trace through transparency, we only want to bake
     * the object itself. */
    kintegrator->filter_closures |= FILTER_CLOSURE_TRANSPARENT;
  }

  const GuidingParams guiding_params = get_guiding_params(device);
  kintegrator->use_guiding = guiding_params.use;
  kintegrator->train_guiding = kintegrator->use_guiding;
  kintegrator->use_surface_guiding = guiding_params.use_surface_guiding;
  kintegrator->use_volume_guiding = guiding_params.use_volume_guiding;
  kintegrator->use_guiding_adrrs = guiding_params.use && guiding_params.use_adrrs;
  {
    uint32_t rt_flags = GUIDING_RUNTIME_NONE;
    if (guiding_params.use) {
      if (guiding_params.use_surface_guiding) {
        rt_flags |= GUIDING_RUNTIME_SURFACE;
      }
      if (guiding_params.use_volume_guiding) {
        rt_flags |= GUIDING_RUNTIME_VOLUME;
      }
      rt_flags |= GUIDING_RUNTIME_VIS | GUIDING_RUNTIME_SSS;
      if (guiding_params.use_adrrs) {
        rt_flags |= GUIDING_RUNTIME_ADRRS;
      }
    }
    kintegrator->guiding_runtime_flags = (int)rt_flags;
  }
  kintegrator->surface_guiding_probability = surface_guiding_probability;
  kintegrator->volume_guiding_probability = volume_guiding_probability;
  kintegrator->use_guiding_direct_light = use_guiding_direct_light;
  kintegrator->use_guiding_mis_weights = use_guiding_mis_weights;
  kintegrator->guiding_distribution_type = guiding_params.type;
  kintegrator->guiding_directional_sampling_type = guiding_params.sampling_type;
  kintegrator->guiding_roughness_threshold = guiding_params.roughness_threshold;
  kintegrator->guiding_auto_gate_kl = max(0.0f, guiding_auto_gate_kl);
  kintegrator->guiding_training_samples = guiding_params.training_samples;
  kintegrator->use_perceptual_adaptive_sampling = use_perceptual_adaptive_sampling;

  /* Cross-platform 2-tier spatial-hash vMF guiding buffers & orbit-stable grid calibration. */
  if (kintegrator->use_guiding) {
    const uint32_t coarse_cap = 1u << 16u; /* 65,536 coarse cells (2MB + 4MB) */
    const uint32_t fine_cap = 1u << 18u;   /* 262,144 fine cells (32MB + 40MB) */

    /* Compute frustum-clamped finite scene bounds and percentile-trimmed subject bounds
     * (excluding giant backdrop meshes and flat outlier ground planes so 12m-16m studio floors
     * do not bloat subject spatial cells to 0.50m-0.71m). */
    const Transform cam_tfm = scene->camera->get_matrix();
    const float3 cam_pos = make_float3(cam_tfm.x.w, cam_tfm.y.w, cam_tfm.z.w);

    struct GuidingObjBound {
      BoundBox bounds;
      float area;
      bool is_flat;
    };
    vector<GuidingObjBound> finite_objs;
    vector<float> finite_areas;
    BoundBox geom_bbox = BoundBox::empty;
    float nearest_obj_dist = FLT_MAX;
    for (Object *ob : scene->objects) {
      if (!ob || !ob->get_geometry() || !ob->bounds.valid()) {
        continue;
      }
      const float3 ext = ob->bounds.size();
      float e0 = ext.x;
      float e1 = ext.y;
      float e2 = ext.z;
      if (e0 > e1) {
        std::swap(e0, e1);
      }
      if (e1 > e2) {
        std::swap(e1, e2);
      }
      if (e0 > e1) {
        std::swap(e0, e1);
      }
      const float max_ext = e2;
      /* Ignore extreme > 500m backdrops when estimating local working scale. */
      if (max_ext < 500.0f) {
        geom_bbox.grow(ob->bounds);
        const float footprint_area = e1 * e2;
        const bool is_flat = (max_ext > 1.0e-5f) && (e0 <= 0.05f * max_ext);
        finite_objs.push_back({ob->bounds, footprint_area, is_flat});
        finite_areas.push_back(footprint_area);
      }
      const float d = len(ob->bounds.center() - cam_pos);
      if (d > 1.0e-3f && d < nearest_obj_dist) {
        nearest_obj_dist = d;
      }
    }
    if (!geom_bbox.valid()) {
      for (Object *ob : scene->objects) {
        if (ob && ob->bounds.valid()) {
          geom_bbox.grow(ob->bounds);
        }
      }
    }

    BoundBox subject_bbox = BoundBox::empty;
    float nearest_subject_dist = FLT_MAX;
    if (finite_objs.size() >= 2) {
      std::sort(finite_areas.begin(), finite_areas.end());
      const float median_area = finite_areas[(finite_areas.size() - 1) / 2];
      const float outlier_area_thresh = 8.0f * max(median_area, 1.0e-4f);
      for (const GuidingObjBound &item : finite_objs) {
        if (item.is_flat && item.area > outlier_area_thresh) {
          continue;
        }
        subject_bbox.grow(item.bounds);
        const float d = len(item.bounds.center() - cam_pos);
        if (d > 1.0e-3f && d < nearest_subject_dist) {
          nearest_subject_dist = d;
        }
      }
    }
    if (!subject_bbox.valid()) {
      subject_bbox = geom_bbox;
      nearest_subject_dist = nearest_obj_dist;
    }

    const float ref_near = (nearest_subject_dist < 1.0e5f) ? nearest_subject_dist :
                                                             nearest_obj_dist;
    float ref_dist = (ref_near < 1.0e5f) ? ref_near : 5.0f;
    if (geom_bbox.valid()) {
      const float diag = len(geom_bbox.size());
      if (diag > 1.0e-3f) {
        ref_dist = clamp(ref_dist, diag * 0.1f, diag * 2.0f);
      }
    }
    ref_dist = max(ref_dist, 0.25f);

    /* Intersect geometry bounds with 16 * ref_dist camera-reach box. */
    const float reach = 16.0f * ref_dist;
    BoundBox reach_box(cam_pos - make_float3(reach, reach, reach),
                       cam_pos + make_float3(reach, reach, reach));
    BoundBox active_box = geom_bbox.valid() ? geom_bbox : reach_box;
    active_box.min = max(active_box.min, reach_box.min);
    active_box.max = min(active_box.max, reach_box.max);
    if (!active_box.valid()) {
      active_box = reach_box;
    }

    const float scene_diag = max(len(active_box.size()), 0.5f);
    const float subject_diag = subject_bbox.valid() ? max(len(subject_bbox.size()), 0.25f) :
                                                      scene_diag;
    const int full_w = max(scene->camera->get_full_width(), 64);
    const float fov = clamp(scene->camera->get_fov(), 0.1f, 2.5f);
    const float tan_half_fov = tanf(0.5f * fov);
    const float px_tan = (2.0f * tan_half_fov) / (float)full_w;
    /* Target ~24 pixels per fine cell at reference distance (48 px coarse cell before split). */
    const float lod_tan = clamp(24.0f * px_tan, 0.005f, 0.25f);

    float focus_dist = subject_bbox.valid() ? len(subject_bbox.center() - cam_pos) : ref_dist;
    if (focus_dist <= 1.0e-3f) {
      focus_dist = ref_dist;
    }
    if (scene->camera->get_aperturesize() > 0.0f && scene->camera->get_focaldistance() > 1.0e-3f) {
      focus_dist = scene->camera->get_focaldistance();
    }
    focus_dist = clamp(focus_dist, 0.1f, reach);
    const float focus_span =
        (scene->camera->get_camera_type() == CAMERA_ORTHOGRAPHIC) ?
            max(scene->camera->viewplane.right - scene->camera->viewplane.left, 0.5f) :
            (2.0f * focus_dist * tan_half_fov);

    const float target_cell = min(scene_diag / 32.0f,
                                  max(focus_span / 32.0f, subject_diag / 24.0f));
    const float raw_cell = clamp(target_cell, 0.02f, 4.0f);
    /* Snap base cell size to nearest power of two for stable spatial hashing. */
    const float base_cell = ldexpf(1.0f, (int)roundf(log2f(raw_cell)));

    bool reanchor = !guiding_grid_anchored_;
    if (guiding_grid_anchored_) {
      const float scale_ratio = base_cell / max(guiding_base_cell_anchor_, 1.0e-5f);
      if (scale_ratio > 4.0f || scale_ratio < 0.25f) {
        reanchor = true;
      }
    }
    if (reanchor) {
      guiding_grid_min_anchor_ = active_box.min - make_float3(base_cell * 4.0f);
      guiding_base_cell_anchor_ = base_cell;
      guiding_grid_anchored_ = true;
    }

    kintegrator->guiding_grid_min_cell = make_float4(guiding_grid_min_anchor_.x,
                                                     guiding_grid_min_anchor_.y,
                                                     guiding_grid_min_anchor_.z,
                                                     guiding_base_cell_anchor_);
    kintegrator->guiding_cam_pos_tan = make_float4(cam_pos.x, cam_pos.y, cam_pos.z, lod_tan);
    kintegrator->guiding_coarse_capacity = coarse_cap;
    kintegrator->guiding_fine_capacity = fine_cap;
    kintegrator->guiding_use_active_list = 1;

    const bool need_alloc = (dscene->guiding_coarse_read.size() != coarse_cap) ||
                            (dscene->guiding_cells_read.size() != fine_cap) ||
                            (dscene->guiding_vis_stats.size() != fine_cap) ||
                            (dscene->guiding_vis_read.size() != fine_cap) ||
                            (dscene->guiding_em_summary.size() != GUIDING_EM_SUMMARY_SIZE) ||
                            (dscene->guiding_active_coarse.size() != coarse_cap) ||
                            (dscene->guiding_active_fine.size() != fine_cap) ||
                            (dscene->guiding_active_counts.size() != 2) ||
                            (dscene->guiding_coarse_read.device_pointer == 0);
    if (need_alloc) {
      memset(dscene->guiding_coarse_read.alloc(coarse_cap),
             0,
             (size_t)coarse_cap * sizeof(GuidingCoarseCell));
      memset(dscene->guiding_coarse_write.alloc(coarse_cap),
             0,
             (size_t)coarse_cap * sizeof(GuidingCoarseStats));
      memset(dscene->guiding_cells_read.alloc(fine_cap),
             0,
             (size_t)fine_cap * sizeof(GuidingReadCell));
      memset(dscene->guiding_cells_write.alloc(fine_cap),
             0,
             (size_t)fine_cap * sizeof(GuidingWriteStats));
      memset(dscene->guiding_vis_stats.alloc(fine_cap),
             0,
             (size_t)fine_cap * sizeof(GuidingVisStats));
      memset(dscene->guiding_vis_read.alloc(fine_cap),
             0xFF,
             (size_t)fine_cap * sizeof(GuidingVisRead));
      memset(dscene->guiding_em_summary.alloc(GUIDING_EM_SUMMARY_SIZE),
             0,
             (size_t)GUIDING_EM_SUMMARY_SIZE * sizeof(uint));
      memset(dscene->guiding_active_coarse.alloc(coarse_cap), 0, (size_t)coarse_cap * sizeof(uint));
      memset(dscene->guiding_active_fine.alloc(fine_cap), 0, (size_t)fine_cap * sizeof(uint));
      memset(dscene->guiding_active_counts.alloc(2), 0, 2 * sizeof(uint));
      /* copy_to_device() binds MEM_GLOBAL pointers into KernelGlobals/KernelParams on all backends. */
      dscene->guiding_coarse_read.copy_to_device();
      dscene->guiding_coarse_write.copy_to_device();
      dscene->guiding_cells_read.copy_to_device();
      dscene->guiding_cells_write.copy_to_device();
      dscene->guiding_vis_stats.copy_to_device();
      dscene->guiding_vis_read.copy_to_device();
      dscene->guiding_em_summary.copy_to_device();
      dscene->guiding_active_coarse.copy_to_device();
      dscene->guiding_active_fine.copy_to_device();
      dscene->guiding_active_counts.copy_to_device();
      dscene->guiding_coarse_read.clear_modified();
      dscene->guiding_coarse_write.clear_modified();
      dscene->guiding_cells_read.clear_modified();
      dscene->guiding_cells_write.clear_modified();
      dscene->guiding_vis_stats.clear_modified();
      dscene->guiding_vis_read.clear_modified();
      dscene->guiding_em_summary.clear_modified();
      dscene->guiding_active_coarse.clear_modified();
      dscene->guiding_active_fine.clear_modified();
      dscene->guiding_active_counts.clear_modified();
    }
    else if (reanchor) {
      dscene->guiding_coarse_read.zero_to_device();
      dscene->guiding_coarse_write.zero_to_device();
      dscene->guiding_cells_read.zero_to_device();
      dscene->guiding_cells_write.zero_to_device();
      dscene->guiding_vis_stats.zero_to_device();
      dscene->guiding_vis_read.zero_to_device();
      dscene->guiding_em_summary.zero_to_device();
      dscene->guiding_active_counts.zero_to_device();
    }
  }
  else {
    kintegrator->guiding_grid_min_cell = zero_float4();
    kintegrator->guiding_cam_pos_tan = zero_float4();
    kintegrator->guiding_coarse_capacity = 0u;
    kintegrator->guiding_fine_capacity = 0u;
    kintegrator->guiding_use_active_list = 0;
    guiding_grid_anchored_ = false;
    dscene->guiding_coarse_read.free();
    dscene->guiding_coarse_write.free();
    dscene->guiding_cells_read.free();
    dscene->guiding_cells_write.free();
    dscene->guiding_vis_stats.free();
    dscene->guiding_vis_read.free();
    dscene->guiding_em_summary.free();
    dscene->guiding_active_coarse.free();
    dscene->guiding_active_fine.free();
    dscene->guiding_active_counts.free();
  }

  kintegrator->sample_clamp_direct = (sample_clamp_direct == 0.0f) ? FLT_MAX :
                                                                     sample_clamp_direct * 3.0f;
  kintegrator->sample_clamp_indirect = (sample_clamp_indirect == 0.0f) ?
                                           FLT_MAX :
                                           sample_clamp_indirect * 3.0f;

  const int clamped_aa_samples = min(aa_samples, MAX_SAMPLES);

  kintegrator->sampling_pattern = sampling_pattern;
  kintegrator->scrambling_distance = scrambling_distance;
  kintegrator->sobol_index_mask = reverse_integer_bits(next_power_of_two(clamped_aa_samples - 1) -
                                                       1);
  kintegrator->blue_noise_sequence_length = clamped_aa_samples;
  if (kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_ROUND) {
    if (!is_power_of_two(clamped_aa_samples)) {
      kintegrator->blue_noise_sequence_length = next_power_of_two(clamped_aa_samples);
    }
    kintegrator->sampling_pattern = SAMPLING_PATTERN_BLUE_NOISE_PURE;
  }
  if (kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_FIRST) {
    kintegrator->blue_noise_sequence_length -= 1;
  }

  /* Randomize the seed every frame when applying pixel jitter. */
  if (use_pixel_jitter) {
    if (use_custom_pixel_jitter_sample) {
      kintegrator->seed = hash_uint2(seed, pixel_jitter_frame);
    }
    else {
      kintegrator->seed = hash_uint3(seed, pixel_jitter_state.a2, pixel_jitter_state.a3);
    }
  }
  /* The blue-noise sampler needs a randomized seed to scramble properly, providing e.g. 0 won't
   * work properly. Therefore, hash the seed in those cases. */
  else if (kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_FIRST ||
           kintegrator->sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_PURE)
  {
    kintegrator->seed = hash_uint(seed);
  }
  else {
    kintegrator->seed = seed;
  }

  /* NOTE: The kintegrator->use_light_tree is assigned to the efficient value in the light manager,
   * and the synchronization code is expected to tag the light manager for update when the
   * `use_light_tree` is changed. */
  if (light_sampling_threshold > 0.0f && !kintegrator->use_light_tree) {
    kintegrator->light_inv_rr_threshold = scene->film->get_exposure() / light_sampling_threshold;
  }
  else {
    kintegrator->light_inv_rr_threshold = 0.0f;
  }

  /* Build pre-tabulated Sobol samples if needed. */
  const int sequence_size = clamp(
      next_power_of_two(clamped_aa_samples - 1), MIN_TAB_SOBOL_SAMPLES, MAX_TAB_SOBOL_SAMPLES);
  const int table_size = sequence_size * NUM_TAB_SOBOL_PATTERNS * NUM_TAB_SOBOL_DIMENSIONS;
  if (kintegrator->sampling_pattern == SAMPLING_PATTERN_TABULATED_SOBOL &&
      dscene->sample_pattern_lut.size() != table_size)
  {
    kintegrator->tabulated_sobol_sequence_size = sequence_size;

    if (dscene->sample_pattern_lut.size() != 0) {
      dscene->sample_pattern_lut.free();
    }
    float4 *directions = (float4 *)dscene->sample_pattern_lut.alloc(table_size);
    TaskPool pool;
    for (int j = 0; j < NUM_TAB_SOBOL_PATTERNS; ++j) {
      float4 *sequence = directions + j * sequence_size;
      pool.push([sequence, sequence_size, j] {
        tabulated_sobol_generate_4D(sequence, sequence_size, j);
      });
    }
    pool.wait_work();

    dscene->sample_pattern_lut.copy_to_device();
  }

  scene_has_shadow_catcher_ = scene->has_shadow_catcher();
  kintegrator->has_shadow_catcher = scene_has_shadow_catcher_;

  if (use_pixel_jitter) {
    if (use_custom_pixel_jitter_sample) {
      kintegrator->pixel_jitter = make_float2(custom_pixel_jitter_sample[0],
                                              custom_pixel_jitter_sample[1]);
      ++pixel_jitter_frame;
    }
    else {
      kintegrator->pixel_jitter = pixel_jitter_state.next();
    }
  }
  else {
    kintegrator->pixel_jitter = make_float2(FLT_MAX);
    pixel_jitter_state.reset();
  }

  dscene->sample_pattern_lut.clear_modified();
  clear_modified();
}

void Integrator::device_free(Device * /*unused*/, DeviceScene *dscene, bool force_free)
{
  dscene->sample_pattern_lut.free_if_need_realloc(force_free);
  dscene->guiding_coarse_read.free_if_need_realloc(force_free);
  dscene->guiding_coarse_write.free_if_need_realloc(force_free);
  dscene->guiding_cells_read.free_if_need_realloc(force_free);
  dscene->guiding_cells_write.free_if_need_realloc(force_free);
  dscene->guiding_vis_stats.free_if_need_realloc(force_free);
  dscene->guiding_vis_read.free_if_need_realloc(force_free);
  dscene->guiding_em_summary.free_if_need_realloc(force_free);
  dscene->guiding_active_coarse.free_if_need_realloc(force_free);
  dscene->guiding_active_fine.free_if_need_realloc(force_free);
  dscene->guiding_active_counts.free_if_need_realloc(force_free);
}

bool Integrator::is_modified() const
{
  return Node::is_modified() || shadow_catcher_needs_recalc_;
}

void Integrator::clear_modified()
{
  Node::clear_modified();
  shadow_catcher_needs_recalc_ = false;
}

void Integrator::tag_update(Scene *scene, const uint32_t flag)
{
  if (flag == UPDATE_ALL) {
    tag_modified();
  }

  if (flag & AO_PASS_MODIFIED) {
    /* tag only the ao_bounces socket as modified so we avoid updating sample_pattern_lut
     * unnecessarily */
    tag_ao_bounces_modified();
  }

  if (flag & OBJECT_MANAGER) {
    shadow_catcher_needs_recalc_ = true;
  }

  if (motion_blur_is_modified()) {
    scene->object_manager->tag_update(scene, ObjectManager::MOTION_BLUR_MODIFIED);
    scene->camera->tag_modified();
  }

  if (volume_ray_marching_is_modified()) {
    scene->volume_manager->tag_update_algorithm();
    scene->geometry_manager->tag_update(scene, GeometryManager::VOLUME_MODIFIED);
  }

  if (use_progressive_volume_majorants_is_modified()) {
    scene->volume_manager->tag_update_octree_mode();
  }
}

uint64_t Integrator::get_kernel_features() const
{
  uint64_t kernel_features = 0;

  if (ao_additive_factor != 0.0f) {
    kernel_features |= KERNEL_FEATURE_AO_ADDITIVE;
  }

  if (get_use_light_tree()) {
    kernel_features |= KERNEL_FEATURE_LIGHT_TREE;
  }

  return kernel_features;
}

AdaptiveSampling Integrator::get_adaptive_sampling() const
{
  AdaptiveSampling adaptive_sampling;

  adaptive_sampling.use = use_adaptive_sampling;

  /* Disable sample count pass with upscaling. */
  if (use_denoise && (denoiser_upscale_factor != 1.0f || denoiser_type == DENOISER_DLSS)) {
    adaptive_sampling.use = false;
  }

  if (!adaptive_sampling.use) {
    return adaptive_sampling;
  }

  const int clamped_aa_samples = min(aa_samples, MAX_SAMPLES);

  if (clamped_aa_samples > 0 && adaptive_threshold == 0.0f) {
    adaptive_sampling.threshold = max(0.001f, 1.0f / (float)aa_samples);
    LOG_INFO << "Adaptive sampling: automatic threshold = " << adaptive_sampling.threshold;
  }
  else {
    adaptive_sampling.threshold = adaptive_threshold;
  }

  if (use_sample_subset && clamped_aa_samples > 0) {
    const int subset_samples = max(
        min(sample_subset_offset + sample_subset_length, clamped_aa_samples) -
            sample_subset_offset,
        0);

    adaptive_sampling.threshold *= sqrtf((float)subset_samples / (float)clamped_aa_samples);
  }

  if (adaptive_sampling.threshold > 0 && adaptive_min_samples == 0) {
    /* Threshold 0.1 -> 32, 0.01 -> 64, 0.001 -> 128.
     * This is highly scene dependent, we make a guess that seemed to work well
     * in various test scenes. */
    const int min_samples = (int)ceilf(16.0f / powf(adaptive_sampling.threshold, 0.3f));
    adaptive_sampling.min_samples = max(4, min_samples);
    LOG_INFO << "Adaptive sampling: automatic min samples = " << adaptive_sampling.min_samples;
  }
  else {
    adaptive_sampling.min_samples = max(4, adaptive_min_samples);
  }

  /* Arbitrary factor that makes the threshold more similar to what is was before,
   * and gives arguably more intuitive values. */
  adaptive_sampling.threshold *= 5.0f;

  adaptive_sampling.adaptive_step = 16;

  DCHECK(is_power_of_two(adaptive_sampling.adaptive_step))
      << "Adaptive step must be a power of two for bitwise operations to work";

  return adaptive_sampling;
}

DenoiseParams Integrator::get_denoise_params() const
{
  DenoiseParams denoise_params;

  denoise_params.use = use_denoise;

  denoise_params.type = denoiser_type;

  denoise_params.use_gpu = denoise_use_gpu;

  denoise_params.start_sample = denoise_start_sample;

  denoise_params.passes = denoiser_passes;

  denoise_params.prefilter = denoiser_prefilter;
  denoise_params.quality = denoiser_quality;
  denoise_params.upscale_factor = denoiser_upscale_factor;

  if (scene_has_shadow_catcher_) {
    /* Disable upscaling with shadow catcher, since not all passes required for shadow catcher
     * compositing can be upscaled currently. */
    denoise_params.upscale_factor = 1.0f;
  }

  return denoise_params;
}

GuidingParams Integrator::get_guiding_params(const Device *device) const
{
  const bool use = use_guiding && device->info.has_guiding;

  GuidingParams guiding_params;
  guiding_params.use_surface_guiding = use && use_surface_guiding &&
                                       surface_guiding_probability > 0.0f;
  guiding_params.use_volume_guiding = use && use_volume_guiding &&
                                      volume_guiding_probability > 0.0f;
  guiding_params.use = guiding_params.use_surface_guiding || guiding_params.use_volume_guiding;
  guiding_params.use_adrrs = use && use_guiding_adrrs;
  guiding_params.type = guiding_distribution_type;
  guiding_params.training_samples = guiding_training_samples;
  guiding_params.deterministic = deterministic_guiding;
  guiding_params.sampling_type = guiding_directional_sampling_type;
  /* In Blender/Cycles, perceptual roughness r maps to GGX alpha = r^2, and
   * bsdf_get_specular_roughness_squared() returns alpha_x * alpha_y = r^4. */
  const float r2 = sqr(guiding_roughness_threshold);
  guiding_params.roughness_threshold = r2 * r2;
  return guiding_params;
}
CCL_NAMESPACE_END
