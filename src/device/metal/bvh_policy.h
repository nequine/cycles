/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstddef>

#include "bvh/params.h"

CCL_NAMESPACE_BEGIN

/* Standard MetalRT instance limit (2^24 = 16,777,216). Scenes whose total TLAS
 * instance count (unpacked objects + packed PointInstancer instances) exceeds
 * this threshold require MTLAccelerationStructureUsageExtendedLimits. */
static constexpr size_t kMetalRTStandardMaxInstances = (size_t(1) << 24);

struct MetalTLASBuildPolicy {
  bool extended_limits;
  bool refit;
  bool use_fast_trace;
  bool allow_refit_fast_build;
};

/* Compute safe MetalRT TLAS build flags and refit policy.
 *
 * Empirical measurements on Apple Silicon (Disney Moana Island, 49.2M packed
 * instances, PROBE2048 / metal_130k_probe_v2) showed that passing
 * MTLAccelerationStructureUsageRefit | MTLAccelerationStructureUsagePreferFastBuild
 * alongside MTLAccelerationStructureUsageExtendedLimits above 2^24 instances
 * drops 22.8% of meshes (MISS = 467 / 2048) or hangs the GPU driver, whereas
 * PreferFastIntersection | ExtendedLimits (without Refit | PreferFastBuild)
 * completed with MISS = 0 / 1024 (0.0%). */
inline MetalTLASBuildPolicy compute_metal_tlas_build_policy(size_t num_tlas_instances,
                                                            BVHType bvh_type,
                                                            bool support_refit_blas,
                                                            bool requested_refit,
                                                            bool device_extended_limits)
{
  const bool exceeds_standard_limits = (num_tlas_instances > kMetalRTStandardMaxInstances);
  const bool extended_limits = device_extended_limits || exceeds_standard_limits;
  const bool use_fast_trace = (bvh_type == BVH_TYPE_STATIC) || !support_refit_blas ||
                              exceeds_standard_limits;
  const bool allow_refit_fast_build = !use_fast_trace;
  const bool refit = requested_refit && allow_refit_fast_build;

  return MetalTLASBuildPolicy{
      extended_limits,
      refit,
      use_fast_trace,
      allow_refit_fast_build,
  };
}

CCL_NAMESPACE_END
