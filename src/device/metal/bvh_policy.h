/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <climits>
#include <cstddef>

#include "bvh/params.h"

CCL_NAMESPACE_BEGIN

/* Standard MetalRT instance limit (2^24 = 16,777,216). Scenes whose total TLAS
 * instance count (unpacked objects + packed PointInstancer instances) exceeds
 * this threshold require MTLAccelerationStructureUsageExtendedLimits. */
static constexpr size_t kMetalRTStandardMaxInstances = (size_t(1) << 24);

/* Per-dispatch intersection ray cap and concurrent path state cap under MetalRT
 * extended limits (> 2^24 instances or > 2^28 primitives) so individual Metal
 * command buffers stay well under macOS WindowServer's interactive GPU watchdog
 * and SoA memory stays compact. 262144 divides evenly by 65536 (sort partition
 * element size). */
static constexpr int kMetalRTExtendedLimitsMaxIntersectWorkSize = 4096;
static constexpr int kMetalRTExtendedLimitsMaxConcurrentStates = 262144;

struct MetalTLASBuildPolicy {
  bool extended_limits;
  bool refit;
  bool use_fast_trace;
  bool allow_refit_fast_build;
};

struct MetalBLASBuildPolicy {
  bool use_fast_trace;
  bool refit;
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

/* Compute safe MetalRT BLAS build flags and refit policy.
 *
 * Under extended limits (interactive > 2^24-instance scenes), building BLASes
 * with Refit | PreferFastBuild causes ~12x slower ray traversal compared to
 * compacted PreferFastIntersection BLASes. Force fast-trace BLASes and disable
 * refitting whenever extended limits are active so non-refittable BLASes are
 * never passed to refitAccelerationStructure:. */
inline MetalBLASBuildPolicy compute_metal_blas_build_policy(BVHType bvh_type,
                                                            bool support_refit_blas,
                                                            bool requested_refit,
                                                            bool extended_limits)
{
  const bool use_fast_trace = (bvh_type == BVH_TYPE_STATIC) || !support_refit_blas ||
                              extended_limits;
  const bool refit = requested_refit && !use_fast_trace;

  return MetalBLASBuildPolicy{
      use_fast_trace,
      refit,
  };
}

/* Compute maximum per-dispatch ray count for Metal intersection kernels.
 * An explicit positive env_override always takes precedence; otherwise
 * extended-limits scenes cap at kMetalRTExtendedLimitsMaxIntersectWorkSize and
 * standard scenes are uncapped (INT_MAX). */
inline int compute_metal_max_intersect_work_size(bool extended_limits, int env_override)
{
  if (env_override > 0) {
    return env_override;
  }
  return extended_limits ? kMetalRTExtendedLimitsMaxIntersectWorkSize : INT_MAX;
}

CCL_NAMESPACE_END
