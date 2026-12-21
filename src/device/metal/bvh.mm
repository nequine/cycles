/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_METAL

#  include <algorithm>
#  include <chrono>
#  include <cstring>
#  include <thread>
#  include <vector>

#  include "scene/hair.h"
#  include "scene/mesh.h"
#  include "scene/object.h"
#  include "scene/pointcloud.h"

#  include "util/log.h"
#  include "util/progress.h"
#  include "util/task.h"

#  include "device/device.h"
#  include "device/metal/bvh.h"
#  include "device/metal/bvh_policy.h"
#  include "device/metal/util.h"

CCL_NAMESPACE_BEGIN

#  define BVH_status(...) \
    { \
      string str = string_printf(__VA_ARGS__); \
      progress.set_substatus(str); \
      metal_printf("%s", str.c_str()); \
    }

// #  define BVH_THROTTLE_DIAGNOSTICS
#  ifdef BVH_THROTTLE_DIAGNOSTICS
#    define bvh_throttle_printf(...) printf("BVHMetalBuildThrottler::" __VA_ARGS__)
#  else
#    define bvh_throttle_printf(...)
#  endif

/* This flag didn't exist until Xcode 26.0, so we ensure that it is defined for
 * forward-compatibility.
 */
#  ifndef MAC_OS_VERSION_26_0
#    define MTLAccelerationStructureUsagePreferFastIntersection \
      MTLAccelerationStructureUsage(1 << 4)
#  endif

/* Limit the number of concurrent BVH builds so that we don't approach unsafe GPU working set
 * sizes. */
struct BVHMetalBuildThrottler {
  thread_mutex mutex;
  size_t wired_memory = 0;
  size_t safe_wired_limit = 0;
  int requests_in_flight = 0;

  BVHMetalBuildThrottler()
  {
    /* The default device will always be the one that supports MetalRT if the machine supports it.
     */
    id<MTLDevice> mtlDevice = MTLCreateSystemDefaultDevice();

    /* Set a conservative limit, but which will still only throttle in extreme cases. */
    safe_wired_limit = [mtlDevice recommendedMaxWorkingSetSize] / 4;
    bvh_throttle_printf("safe_wired_limit = %zu\n", safe_wired_limit);
  }

  /* Block until we're safely able to wire the requested resources. */
  void acquire(const size_t bytes_to_be_wired)
  {
    bool throttled = false;
    while (true) {
      {
        thread_scoped_lock lock(mutex);

        /* Always allow a BVH build to proceed if no other is in flight, otherwise
         * only proceed if we're within safe limits. */
        if (wired_memory == 0 || wired_memory + bytes_to_be_wired <= safe_wired_limit) {
          wired_memory += bytes_to_be_wired;
          requests_in_flight += 1;
          bvh_throttle_printf("acquire -- success (requests_in_flight = %d, wired_memory = %zu)\n",
                              requests_in_flight,
                              wired_memory);
          return;
        }

        if (!throttled) {
          bvh_throttle_printf(
              "acquire -- throttling (requests_in_flight = %d, wired_memory = %zu, "
              "bytes_to_be_wired = %zu)\n",
              requests_in_flight,
              wired_memory,
              bytes_to_be_wired);
        }
        throttled = true;
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }

  /* Notify of resources that have stopped being wired. */
  void release(const size_t bytes_just_unwired)
  {
    thread_scoped_lock lock(mutex);
    wired_memory -= bytes_just_unwired;
    requests_in_flight -= 1;
    bvh_throttle_printf("release (requests_in_flight = %d, wired_memory = %zu)\n",
                        requests_in_flight,
                        wired_memory);
  }

  /* Wait for all outstanding work to finish. */
  void wait_for_all()
  {
    while (true) {
      {
        thread_scoped_lock lock(mutex);
        if (wired_memory == 0) {
          return;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
} g_bvh_build_throttler;

/* macOS 15.2 and 15.3 has a bug in the dynamic BVH refitting which leads to missing geometry
 * during render. The issue is fixed in the macOS 15.4, until then disable refitting even for
 * the viewport.
 * Note that dynamic BVH is still used on the scene level to speed up updates of instances and
 * such. #132782. */
static string metal_command_buffer_error_description(id<MTLCommandBuffer> command_buffer)
{
  @autoreleasepool {
    if (command_buffer && command_buffer.error) {
      const char *desc = [[command_buffer.error localizedDescription] UTF8String];
      if (desc != nullptr) {
        return string(desc);
      }
    }
  }
  return string("unknown Metal error");
}

static bool support_refit_blas()
{
  if (@available(macos 15.4, *)) {
    return true;
  }
  if (@available(macos 15.2, *)) {
    return false;
  }
  return true;
}

BVHMetal::BVHMetal(const BVHParams &params_,
                   const vector<Geometry *> &geometry_,
                   const vector<Object *> &objects_,
                   Device *device)
    : BVH(params_, geometry_, objects_), device(device)
{
}

BVHMetal::~BVHMetal()
{
  clear_sss_group_TLASes();
  set_accel_struct(nil);
  if (null_BLAS) {
    [null_BLAS release];
  }
}

void BVHMetal::clear_sss_group_TLASes()
{
  for (id<MTLAccelerationStructure> &tlas : sss_group_tlas_array) {
    if (tlas) {
      [tlas release];
      tlas = nil;
    }
  }
  sss_group_tlas_array.clear();
}

API_AVAILABLE(macos(11.0))
void BVHMetal::set_accel_struct(id<MTLAccelerationStructure> new_accel_struct)
{
  if (accel_struct) {
    [accel_struct release];
    accel_struct = nil;
  }

  if (new_accel_struct) {
    accel_struct = new_accel_struct;
  }
}

bool BVHMetal::build_BLAS_mesh(Progress &progress,
                               id<MTLDevice> mtl_device,
                               id<MTLCommandQueue> queue,
                               Geometry *const geom,
                               bool refit)
{
  /* Build BLAS for triangle primitives */
  Mesh *const mesh = static_cast<Mesh *const>(geom);
  if (mesh->num_triangles() == 0) {
    return false;
  }

  const MetalBLASBuildPolicy blas_policy = compute_metal_blas_build_policy(
      static_cast<BVHType>(params.bvh_type), support_refit_blas(), refit, extended_limits);
  const bool use_fast_trace_bvh = blas_policy.use_fast_trace;
  refit = blas_policy.refit;

  const packed_float3 *verts = mesh->get_position();
  const array<int> &tris = mesh->get_triangles();
  const size_t num_verts = mesh->num_verts();
  const size_t num_indices = tris.size();

  size_t num_motion_steps = 1;
  const Attribute *attr_P = mesh->attributes.find(ATTR_STD_POSITION);
  if (motion_blur && mesh->get_use_motion_blur() && attr_P->has_motion()) {
    num_motion_steps = mesh->get_motion_steps();
  }

  /* Upload the mesh data to the GPU */
  id<MTLBuffer> posBuf = nil;
  id<MTLBuffer> indexBuf = [mtl_device newBufferWithBytes:tris.data()
                                                   length:num_indices * sizeof(tris.data()[0])
                                                  options:MTLResourceStorageModeShared];
  if (indexBuf == nil) {
    const string err_msg = string_printf(
        "System is out of GPU memory (Metal mesh BLAS index buffer allocation failed for %s)",
        geom->name.c_str());
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    return false;
  }

  if (num_motion_steps == 1) {
    posBuf = [mtl_device newBufferWithBytes:verts
                                     length:num_verts * sizeof(verts[0])
                                    options:MTLResourceStorageModeShared];
    if (posBuf == nil) {
      const string err_msg = string_printf(
          "System is out of GPU memory (Metal mesh BLAS vertex buffer allocation failed for %s)",
          geom->name.c_str());
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      [indexBuf release];
      return false;
    }
  }
  else {
    posBuf = [mtl_device newBufferWithLength:num_verts * num_motion_steps * sizeof(verts[0])
                                     options:MTLResourceStorageModeShared];
    if (posBuf == nil) {
      const string err_msg = string_printf(
          "System is out of GPU memory (Metal motion mesh BLAS vertex buffer allocation failed "
          "for %s)",
          geom->name.c_str());
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      [indexBuf release];
      return false;
    }
    packed_float3 *dest_data = (packed_float3 *)[posBuf contents];
    for (size_t step = 0; step < num_motion_steps; ++step) {
      const packed_float3 *verts = attr_P->data_at_time_step<packed_float3>(step,
                                                                            num_motion_steps);
      std::copy_n(verts, num_verts, dest_data + num_verts * step);
    }
  }

  /* Create an acceleration structure. */
  MTLAccelerationStructureGeometryDescriptor *geomDesc;
  if (num_motion_steps > 1) {
    std::vector<MTLMotionKeyframeData *> vertex_ptrs;
    vertex_ptrs.reserve(num_motion_steps);
    for (size_t step = 0; step < num_motion_steps; ++step) {
      MTLMotionKeyframeData *k = [MTLMotionKeyframeData data];
      k.buffer = posBuf;
      k.offset = num_verts * step * sizeof(packed_float3);
      vertex_ptrs.push_back(k);
    }

    MTLAccelerationStructureMotionTriangleGeometryDescriptor *geomDescMotion =
        [MTLAccelerationStructureMotionTriangleGeometryDescriptor descriptor];
    geomDescMotion.vertexBuffers = [NSArray arrayWithObjects:vertex_ptrs.data()
                                                       count:vertex_ptrs.size()];
    geomDescMotion.vertexStride = sizeof(verts[0]);
    geomDescMotion.indexBuffer = indexBuf;
    geomDescMotion.indexBufferOffset = 0;
    geomDescMotion.indexType = MTLIndexTypeUInt32;
    geomDescMotion.triangleCount = num_indices / 3;
    geomDescMotion.intersectionFunctionTableOffset = 0;
    geomDescMotion.opaque = true;

    geomDesc = geomDescMotion;

    BVH_status("Building motion mesh BLAS | %7d tris | %s | %7d motion keyframes",
               (int)mesh->num_triangles(),
               geom->name.c_str(),
               (int)num_motion_steps);
  }
  else {
    MTLAccelerationStructureTriangleGeometryDescriptor *geomDescNoMotion =
        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geomDescNoMotion.vertexBuffer = posBuf;
    geomDescNoMotion.vertexBufferOffset = 0;
    geomDescNoMotion.vertexStride = sizeof(verts[0]);
    geomDescNoMotion.indexBuffer = indexBuf;
    geomDescNoMotion.indexBufferOffset = 0;
    geomDescNoMotion.indexType = MTLIndexTypeUInt32;
    geomDescNoMotion.triangleCount = num_indices / 3;
    geomDescNoMotion.intersectionFunctionTableOffset = 0;
    geomDescNoMotion.opaque = true;

    geomDesc = geomDescNoMotion;

    BVH_status(
        "Building mesh BLAS | %7d tris | %s", (int)mesh->num_triangles(), geom->name.c_str());
  }

  /* Force a single any-hit call, so shadow record-all behavior works correctly */
  /* (Match optix behavior: unsigned int build_flags =
   * OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;) */
  geomDesc.allowDuplicateIntersectionFunctionInvocation = false;

  MTLPrimitiveAccelerationStructureDescriptor *accelDesc =
      [MTLPrimitiveAccelerationStructureDescriptor descriptor];
  accelDesc.geometryDescriptors = @[ geomDesc ];
  if (num_motion_steps > 1) {
    accelDesc.motionStartTime = 0.0f;
    accelDesc.motionEndTime = 1.0f;
    accelDesc.motionStartBorderMode = MTLMotionBorderModeClamp;
    accelDesc.motionEndBorderMode = MTLMotionBorderModeClamp;
    accelDesc.motionKeyframeCount = num_motion_steps;
  }
  if (extended_limits) {
    accelDesc.usage |= MTLAccelerationStructureUsageExtendedLimits;
  }

  if (!use_fast_trace_bvh) {
    accelDesc.usage |= (MTLAccelerationStructureUsageRefit |
                        MTLAccelerationStructureUsagePreferFastBuild);
  }
  else if (@available(macos 26.0, *)) {
    accelDesc.usage |= MTLAccelerationStructureUsagePreferFastIntersection;
  }

  MTLAccelerationStructureSizes accelSizes = [mtl_device
      accelerationStructureSizesWithDescriptor:accelDesc];

  /* Estimated size of resources that will be wired for the GPU accelerated build.
   * Acceleration-struct size is doubled to account for possible compaction step.
   * Acquire the throttler BEFORE allocating the acceleration structure and scratch buffer. */
  const size_t upload_bytes = posBuf.allocatedSize + indexBuf.allocatedSize;
  const size_t wired_size = accelSizes.accelerationStructureSize * 2 +
                            accelSizes.buildScratchBufferSize + upload_bytes;
  g_bvh_build_throttler.acquire(wired_size);

  id<MTLAccelerationStructure> accel_uncompressed = [mtl_device
      newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
  id<MTLBuffer> scratchBuf = (accelSizes.buildScratchBufferSize > 0) ?
                                 [mtl_device
                                     newBufferWithLength:accelSizes.buildScratchBufferSize
                                                 options:MTLResourceStorageModePrivate] :
                                 nil;
  id<MTLBuffer> sizeBuf = [mtl_device newBufferWithLength:8 options:MTLResourceStorageModeShared];
  if (accel_uncompressed == nil ||
      (accelSizes.buildScratchBufferSize > 0 && scratchBuf == nil) || sizeBuf == nil)
  {
    const string err_msg = string_printf(
        "System is out of GPU memory (Metal mesh BLAS allocation failed for %s)",
        geom->name.c_str());
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    if (accel_uncompressed) {
      [accel_uncompressed release];
    }
    if (scratchBuf) {
      [scratchBuf release];
    }
    if (sizeBuf) {
      [sizeBuf release];
    }
    [indexBuf release];
    [posBuf release];
    g_bvh_build_throttler.release(wired_size);
    return false;
  }

  id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
  id<MTLAccelerationStructureCommandEncoder> accelEnc =
      accelCommands ? [accelCommands accelerationStructureCommandEncoder] : nil;
  if (accelCommands == nil || accelEnc == nil) {
    const string err_msg = string_printf(
        "Failed to create Metal command encoder for mesh BLAS (%s)", geom->name.c_str());
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    [accel_uncompressed release];
    if (scratchBuf) {
      [scratchBuf release];
    }
    [sizeBuf release];
    [indexBuf release];
    [posBuf release];
    g_bvh_build_throttler.release(wired_size);
    return false;
  }

  if (refit) {
    [accelEnc refitAccelerationStructure:accel_struct
                              descriptor:accelDesc
                             destination:accel_uncompressed
                           scratchBuffer:scratchBuf
                     scratchBufferOffset:0];
  }
  else {
    [accelEnc buildAccelerationStructure:accel_uncompressed
                              descriptor:accelDesc
                           scratchBuffer:scratchBuf
                     scratchBufferOffset:0];
  }
  if (use_fast_trace_bvh) {
    [accelEnc writeCompactedAccelerationStructureSize:accel_uncompressed
                                             toBuffer:sizeBuf
                                               offset:0
                                         sizeDataType:MTLDataTypeULong];
  }
  [accelEnc endEncoding];

  [accelCommands addCompletedHandler:^(id<MTLCommandBuffer> command_buffer) {
    /* free temp resources */
    if (scratchBuf) {
      [scratchBuf release];
    }
    [indexBuf release];
    [posBuf release];

    if (command_buffer.status == MTLCommandBufferStatusError) {
      const string err_msg = string_printf(
          "Metal mesh BLAS build failed: %s",
          metal_command_buffer_error_description(command_buffer).c_str());
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      [accel_uncompressed release];
      [sizeBuf release];
      g_bvh_build_throttler.release(wired_size);
      return;
    }

    if (use_fast_trace_bvh) {
      /* Compact the accel structure */
      uint64_t compressed_size = *(uint64_t *)sizeBuf.contents;
      [sizeBuf release];

      dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
        @autoreleasepool {
          id<MTLAccelerationStructure> accel = [mtl_device
              newAccelerationStructureWithSize:compressed_size];
          id<MTLCommandBuffer> compCommands = [queue commandBuffer];
          id<MTLAccelerationStructureCommandEncoder> compEnc =
              compCommands ? [compCommands accelerationStructureCommandEncoder] : nil;
          if (accel == nil || compCommands == nil || compEnc == nil) {
            const string err_msg =
                "System is out of GPU memory (Metal mesh BLAS compaction allocation failed)";
            LOG_ERROR << err_msg;
            if (device) {
              device->set_error(err_msg);
            }
            if (compEnc) {
              [compEnc endEncoding];
            }
            if (accel) {
              [accel release];
            }
            [accel_uncompressed release];
            g_bvh_build_throttler.release(wired_size);
            return;
          }
          [compEnc copyAndCompactAccelerationStructure:accel_uncompressed
                               toAccelerationStructure:accel];
          [compEnc endEncoding];
          [compCommands addCompletedHandler:^(id<MTLCommandBuffer> comp_cmd_buf) {
            if (comp_cmd_buf.status == MTLCommandBufferStatusError) {
              const string err_msg = string_printf(
                  "Metal mesh BLAS compaction failed: %s",
                  metal_command_buffer_error_description(comp_cmd_buf).c_str());
              LOG_ERROR << err_msg;
              if (device) {
                device->set_error(err_msg);
              }
              [accel release];
            }
            else {
              set_accel_struct(accel);
            }
            [accel_uncompressed release];

            /* Signal that we've finished doing GPU acceleration struct build. */
            g_bvh_build_throttler.release(wired_size);
          }];
          [compCommands commit];
        }
      });
    }
    else {
      [sizeBuf release];
      /* set our acceleration structure to the uncompressed structure */
      set_accel_struct(accel_uncompressed);

      /* Signal that we've finished doing GPU acceleration struct build. */
      g_bvh_build_throttler.release(wired_size);
    }
  }];

  [accelCommands commit];

  return true;
}

bool BVHMetal::build_BLAS_hair(Progress &progress,
                               id<MTLDevice> mtl_device,
                               id<MTLCommandQueue> queue,
                               Geometry *const geom,
                               bool refit)
{
#  if defined(MAC_OS_VERSION_14_0)
  if (@available(macos 14.0, *)) {
    /* Build BLAS for hair curves */
    Hair *hair = static_cast<Hair *>(geom);
    if (hair->num_curves() == 0) {
      return false;
    }

    const MetalBLASBuildPolicy blas_policy = compute_metal_blas_build_policy(
        static_cast<BVHType>(params.bvh_type), support_refit_blas(), refit, extended_limits);
    const bool use_fast_trace_bvh = blas_policy.use_fast_trace;
    refit = blas_policy.refit;

    size_t num_motion_steps = 1;
    const Attribute *attr_P = hair->attributes.find(ATTR_STD_POSITION);
    const Attribute *attr_R = hair->attributes.find(ATTR_STD_RADIUS);
    if (motion_blur && hair->get_use_motion_blur() && attr_P->has_motion()) {
      num_motion_steps = hair->get_motion_steps();
    }

    id<MTLBuffer> cpBuffer = nil;
    id<MTLBuffer> radiusBuffer = nil;
    id<MTLBuffer> idxBuffer = nil;

    MTLAccelerationStructureGeometryDescriptor *geomDesc;
    if (num_motion_steps > 1) {
      MTLAccelerationStructureMotionCurveGeometryDescriptor *geomDescCrv =
          [MTLAccelerationStructureMotionCurveGeometryDescriptor descriptor];

      uint64_t numKeys = hair->num_keys();
      uint64_t numCurves = hair->num_curves();

      /* Gather the curve geometry. */
      std::vector<packed_float3> cpData;
      std::vector<int> idxData;
      std::vector<float> radiusData;
      cpData.reserve(numKeys);
      radiusData.reserve(numKeys);

      std::vector<int> step_offsets;
      for (size_t step = 0; step < num_motion_steps; ++step) {
        const packed_float3 *keys = attr_P->data_at_time_step<packed_float3>(step,
                                                                             num_motion_steps);
        const float *radii = attr_R->data_at_time_step<float>(step, num_motion_steps);

        step_offsets.push_back(cpData.size());

        for (int c = 0; c < numCurves; ++c) {
          const Hair::Curve curve = hair->get_curve(c);
          int segCount = curve.num_segments();
          int firstKey = curve.first_key;
          uint64_t idxBase = cpData.size();
          if (hair->curve_shape != CURVE_THICK_LINEAR) {
            cpData.push_back(keys[firstKey]);
            radiusData.push_back(radii[firstKey]);
          }
          for (int s = 0; s < segCount; ++s) {
            if (step == 0) {
              idxData.push_back(idxBase + s);
            }
            cpData.push_back(keys[firstKey + s]);
            radiusData.push_back(radii[firstKey + s]);
          }
          cpData.push_back(keys[firstKey + curve.num_keys - 1]);
          radiusData.push_back(radii[firstKey + curve.num_keys - 1]);
          if (hair->curve_shape != CURVE_THICK_LINEAR) {
            cpData.push_back(keys[firstKey + curve.num_keys - 1]);
            radiusData.push_back(radii[firstKey + curve.num_keys - 1]);
          }
        }
      }

      /* Allocate and populate MTLBuffers for geometry. */
      idxBuffer = [mtl_device newBufferWithBytes:idxData.data()
                                          length:idxData.size() * sizeof(int)
                                         options:MTLResourceStorageModeShared];

      cpBuffer = [mtl_device newBufferWithBytes:cpData.data()
                                         length:cpData.size() * sizeof(packed_float3)
                                        options:MTLResourceStorageModeShared];

      radiusBuffer = [mtl_device newBufferWithBytes:radiusData.data()
                                             length:radiusData.size() * sizeof(float)
                                            options:MTLResourceStorageModeShared];

      if (idxBuffer == nil || cpBuffer == nil || radiusBuffer == nil) {
        const string err_msg = string_printf(
            "System is out of GPU memory (Metal motion hair BLAS buffer allocation failed for %s)",
            geom->name.c_str());
        LOG_ERROR << err_msg;
        if (device) {
          device->set_error(err_msg);
        }
        if (idxBuffer) {
          [idxBuffer release];
        }
        if (cpBuffer) {
          [cpBuffer release];
        }
        if (radiusBuffer) {
          [radiusBuffer release];
        }
        return false;
      }

      std::vector<MTLMotionKeyframeData *> cp_ptrs;
      std::vector<MTLMotionKeyframeData *> radius_ptrs;
      cp_ptrs.reserve(num_motion_steps);
      radius_ptrs.reserve(num_motion_steps);

      for (size_t step = 0; step < num_motion_steps; ++step) {
        MTLMotionKeyframeData *k = [MTLMotionKeyframeData data];
        k.buffer = cpBuffer;
        k.offset = step_offsets[step] * sizeof(packed_float3);
        cp_ptrs.push_back(k);

        k = [MTLMotionKeyframeData data];
        k.buffer = radiusBuffer;
        k.offset = step_offsets[step] * sizeof(float);
        radius_ptrs.push_back(k);
      }

      geomDescCrv.controlPointBuffers = [NSArray arrayWithObjects:cp_ptrs.data()
                                                            count:cp_ptrs.size()];
      geomDescCrv.radiusBuffers = [NSArray arrayWithObjects:radius_ptrs.data()
                                                      count:radius_ptrs.size()];

      /* controlPointCount should specify the *per-step* control point count. */
      geomDescCrv.controlPointCount = cpData.size() / num_motion_steps;
      geomDescCrv.controlPointStride = sizeof(packed_float3);
      geomDescCrv.controlPointFormat = MTLAttributeFormatFloat3;
      geomDescCrv.radiusStride = sizeof(float);
      geomDescCrv.radiusFormat = MTLAttributeFormatFloat;
      geomDescCrv.segmentCount = idxData.size();
      geomDescCrv.segmentControlPointCount = (hair->curve_shape == CURVE_THICK_LINEAR) ? 2 : 4;
      geomDescCrv.curveType = (hair->curve_shape == CURVE_RIBBON) ? MTLCurveTypeFlat :
                                                                    MTLCurveTypeRound;
      if (hair->curve_shape == CURVE_THICK_LINEAR) {
        geomDescCrv.curveBasis = MTLCurveBasisLinear;
        geomDescCrv.curveEndCaps = MTLCurveEndCapsSphere;
      }
      else {
        geomDescCrv.curveBasis = MTLCurveBasisCatmullRom;
        geomDescCrv.curveEndCaps = MTLCurveEndCapsDisk;
      }
      geomDescCrv.indexType = MTLIndexTypeUInt32;
      geomDescCrv.indexBuffer = idxBuffer;
      geomDescCrv.intersectionFunctionTableOffset = 1;

      /* Force a single any-hit call, so shadow record-all behavior works correctly */
      /* (Match optix behavior: unsigned int build_flags =
       * OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;) */
      geomDescCrv.allowDuplicateIntersectionFunctionInvocation = false;
      geomDescCrv.opaque = true;
      geomDesc = geomDescCrv;
    }
    else {
      MTLAccelerationStructureCurveGeometryDescriptor *geomDescCrv =
          [MTLAccelerationStructureCurveGeometryDescriptor descriptor];

      uint64_t numKeys = hair->num_keys();
      uint64_t numCurves = hair->num_curves();
      const float *radiuses = hair->get_radius();

      /* Gather the curve geometry. */
      std::vector<packed_float3> cpData;
      std::vector<int> idxData;
      std::vector<float> radiusData;
      cpData.reserve(numKeys);
      radiusData.reserve(numKeys);
      const packed_float3 *keys = hair->get_position();
      for (int c = 0; c < numCurves; ++c) {
        const Hair::Curve curve = hair->get_curve(c);
        int segCount = curve.num_segments();
        int firstKey = curve.first_key;
        uint64_t idxBase = cpData.size();
        if (hair->curve_shape != CURVE_THICK_LINEAR) {
          cpData.push_back(keys[firstKey]);
          radiusData.push_back(radiuses[firstKey]);
        }
        for (int s = 0; s < segCount; ++s) {
          idxData.push_back(idxBase + s);
          cpData.push_back(keys[firstKey + s]);
          radiusData.push_back(radiuses[firstKey + s]);
        }
        cpData.push_back(keys[firstKey + curve.num_keys - 1]);
        radiusData.push_back(radiuses[firstKey + curve.num_keys - 1]);
        if (hair->curve_shape != CURVE_THICK_LINEAR) {
          cpData.push_back(keys[firstKey + curve.num_keys - 1]);
          radiusData.push_back(radiuses[firstKey + curve.num_keys - 1]);
        }
      }

      /* Allocate and populate MTLBuffers for geometry. */
      idxBuffer = [mtl_device newBufferWithBytes:idxData.data()
                                          length:idxData.size() * sizeof(int)
                                         options:MTLResourceStorageModeShared];

      cpBuffer = [mtl_device newBufferWithBytes:cpData.data()
                                         length:cpData.size() * sizeof(packed_float3)
                                        options:MTLResourceStorageModeShared];

      radiusBuffer = [mtl_device newBufferWithBytes:radiusData.data()
                                             length:radiusData.size() * sizeof(float)
                                            options:MTLResourceStorageModeShared];

      if (idxBuffer == nil || cpBuffer == nil || radiusBuffer == nil) {
        const string err_msg = string_printf(
            "System is out of GPU memory (Metal hair BLAS buffer allocation failed for %s)",
            geom->name.c_str());
        LOG_ERROR << err_msg;
        if (device) {
          device->set_error(err_msg);
        }
        if (idxBuffer) {
          [idxBuffer release];
        }
        if (cpBuffer) {
          [cpBuffer release];
        }
        if (radiusBuffer) {
          [radiusBuffer release];
        }
        return false;
      }

      geomDescCrv.controlPointBuffer = cpBuffer;
      geomDescCrv.radiusBuffer = radiusBuffer;
      geomDescCrv.controlPointCount = cpData.size();
      geomDescCrv.controlPointStride = sizeof(packed_float3);
      geomDescCrv.controlPointFormat = MTLAttributeFormatFloat3;
      geomDescCrv.controlPointBufferOffset = 0;
      geomDescCrv.segmentCount = idxData.size();
      geomDescCrv.segmentControlPointCount = (hair->curve_shape == CURVE_THICK_LINEAR) ? 2 : 4;
      geomDescCrv.curveType = (hair->curve_shape == CURVE_RIBBON) ? MTLCurveTypeFlat :
                                                                    MTLCurveTypeRound;
      if (hair->curve_shape == CURVE_THICK_LINEAR) {
        geomDescCrv.curveBasis = MTLCurveBasisLinear;
        geomDescCrv.curveEndCaps = MTLCurveEndCapsSphere;
      }
      else {
        geomDescCrv.curveBasis = MTLCurveBasisCatmullRom;
        geomDescCrv.curveEndCaps = MTLCurveEndCapsDisk;
      }
      geomDescCrv.indexType = MTLIndexTypeUInt32;
      geomDescCrv.indexBuffer = idxBuffer;
      geomDescCrv.intersectionFunctionTableOffset = 1;

      /* Force a single any-hit call, so shadow record-all behavior works correctly */
      /* (Match optix behavior: unsigned int build_flags =
       * OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;) */
      geomDescCrv.allowDuplicateIntersectionFunctionInvocation = false;
      geomDescCrv.opaque = true;
      geomDesc = geomDescCrv;
    }

    MTLPrimitiveAccelerationStructureDescriptor *accelDesc =
        [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    accelDesc.geometryDescriptors = @[ geomDesc ];

    if (num_motion_steps > 1) {
      accelDesc.motionStartTime = 0.0f;
      accelDesc.motionEndTime = 1.0f;
      accelDesc.motionStartBorderMode = MTLMotionBorderModeVanish;
      accelDesc.motionEndBorderMode = MTLMotionBorderModeVanish;
      accelDesc.motionKeyframeCount = num_motion_steps;

      BVH_status("Building motion hair BLAS | %7d curves | %s | %7d motion keyframes",
                 (int)hair->num_curves(),
                 geom->name.c_str(),
                 (int)num_motion_steps);
    }
    else {
      BVH_status(
          "Building hair BLAS | %7d curves | %s", (int)hair->num_curves(), geom->name.c_str());
    }

    if (extended_limits) {
      accelDesc.usage |= MTLAccelerationStructureUsageExtendedLimits;
    }

    if (!use_fast_trace_bvh) {
      accelDesc.usage |= (MTLAccelerationStructureUsageRefit |
                          MTLAccelerationStructureUsagePreferFastBuild);
    }
    else if (@available(macos 26.0, *)) {
      accelDesc.usage |= MTLAccelerationStructureUsagePreferFastIntersection;
    }

    MTLAccelerationStructureSizes accelSizes = [mtl_device
        accelerationStructureSizesWithDescriptor:accelDesc];

    /* Estimated size of resources that will be wired for the GPU accelerated build.
     * Acceleration-struct size is doubled to account for possible compaction step.
     * Acquire the throttler BEFORE allocating the acceleration structure and scratch buffer. */
    const size_t upload_bytes = cpBuffer.allocatedSize + radiusBuffer.allocatedSize +
                                idxBuffer.allocatedSize;
    const size_t wired_size = accelSizes.accelerationStructureSize * 2 +
                              accelSizes.buildScratchBufferSize + upload_bytes;
    g_bvh_build_throttler.acquire(wired_size);

    id<MTLAccelerationStructure> accel_uncompressed = [mtl_device
        newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
    id<MTLBuffer> scratchBuf = (accelSizes.buildScratchBufferSize > 0) ?
                                   [mtl_device
                                       newBufferWithLength:accelSizes.buildScratchBufferSize
                                                   options:MTLResourceStorageModePrivate] :
                                   nil;
    id<MTLBuffer> sizeBuf = [mtl_device newBufferWithLength:8
                                                    options:MTLResourceStorageModeShared];
    if (accel_uncompressed == nil ||
        (accelSizes.buildScratchBufferSize > 0 && scratchBuf == nil) || sizeBuf == nil)
    {
      const string err_msg = string_printf(
          "System is out of GPU memory (Metal hair BLAS allocation failed for %s)",
          geom->name.c_str());
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      if (accel_uncompressed) {
        [accel_uncompressed release];
      }
      if (scratchBuf) {
        [scratchBuf release];
      }
      if (sizeBuf) {
        [sizeBuf release];
      }
      [cpBuffer release];
      [radiusBuffer release];
      [idxBuffer release];
      g_bvh_build_throttler.release(wired_size);
      return false;
    }

    id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> accelEnc =
        accelCommands ? [accelCommands accelerationStructureCommandEncoder] : nil;
    if (accelCommands == nil || accelEnc == nil) {
      const string err_msg = string_printf(
          "Failed to create Metal command encoder for hair BLAS (%s)", geom->name.c_str());
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      [accel_uncompressed release];
      if (scratchBuf) {
        [scratchBuf release];
      }
      [sizeBuf release];
      [cpBuffer release];
      [radiusBuffer release];
      [idxBuffer release];
      g_bvh_build_throttler.release(wired_size);
      return false;
    }

    if (refit) {
      [accelEnc refitAccelerationStructure:accel_struct
                                descriptor:accelDesc
                               destination:accel_uncompressed
                             scratchBuffer:scratchBuf
                       scratchBufferOffset:0];
    }
    else {
      [accelEnc buildAccelerationStructure:accel_uncompressed
                                descriptor:accelDesc
                             scratchBuffer:scratchBuf
                       scratchBufferOffset:0];
    }
    if (use_fast_trace_bvh) {
      [accelEnc writeCompactedAccelerationStructureSize:accel_uncompressed
                                               toBuffer:sizeBuf
                                                 offset:0
                                           sizeDataType:MTLDataTypeULong];
    }
    [accelEnc endEncoding];

    [accelCommands addCompletedHandler:^(id<MTLCommandBuffer> command_buffer) {
      /* free temp resources */
      if (scratchBuf) {
        [scratchBuf release];
      }
      [cpBuffer release];
      [radiusBuffer release];
      [idxBuffer release];

      if (command_buffer.status == MTLCommandBufferStatusError) {
        const string err_msg = string_printf(
            "Metal hair BLAS build failed: %s",
            metal_command_buffer_error_description(command_buffer).c_str());
        LOG_ERROR << err_msg;
        if (device) {
          device->set_error(err_msg);
        }
        [accel_uncompressed release];
        [sizeBuf release];
        g_bvh_build_throttler.release(wired_size);
        return;
      }

      if (use_fast_trace_bvh) {
        uint64_t compressed_size = *(uint64_t *)sizeBuf.contents;
        [sizeBuf release];

        dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
          @autoreleasepool {
            id<MTLAccelerationStructure> accel = [mtl_device
                newAccelerationStructureWithSize:compressed_size];
            id<MTLCommandBuffer> compCommands = [queue commandBuffer];
            id<MTLAccelerationStructureCommandEncoder> compEnc =
                compCommands ? [compCommands accelerationStructureCommandEncoder] : nil;
            if (accel == nil || compCommands == nil || compEnc == nil) {
              const string err_msg =
                  "System is out of GPU memory (Metal hair BLAS compaction allocation failed)";
              LOG_ERROR << err_msg;
              if (device) {
                device->set_error(err_msg);
              }
              if (compEnc) {
                [compEnc endEncoding];
              }
              if (accel) {
                [accel release];
              }
              [accel_uncompressed release];
              g_bvh_build_throttler.release(wired_size);
              return;
            }
            [compEnc copyAndCompactAccelerationStructure:accel_uncompressed
                                 toAccelerationStructure:accel];
            [compEnc endEncoding];
            [compCommands addCompletedHandler:^(id<MTLCommandBuffer> comp_cmd_buf) {
              if (comp_cmd_buf.status == MTLCommandBufferStatusError) {
                const string err_msg = string_printf(
                    "Metal hair BLAS compaction failed: %s",
                    metal_command_buffer_error_description(comp_cmd_buf).c_str());
                LOG_ERROR << err_msg;
                if (device) {
                  device->set_error(err_msg);
                }
                [accel release];
              }
              else {
                set_accel_struct(accel);
              }
              [accel_uncompressed release];

              /* Signal that we've finished doing GPU acceleration struct build. */
              g_bvh_build_throttler.release(wired_size);
            }];
            [compCommands commit];
          }
        });
      }
      else {
        [sizeBuf release];
        /* set our acceleration structure to the uncompressed structure */
        set_accel_struct(accel_uncompressed);

        /* Signal that we've finished doing GPU acceleration struct build. */
        g_bvh_build_throttler.release(wired_size);
      }
    }];

    [accelCommands commit];

    return true;
  }
#  else  /* MAC_OS_VERSION_14_0 */
  (void)progress;
  (void)mtl_device;
  (void)queue;
  (void)geom;
  (void)(refit);
#  endif /* MAC_OS_VERSION_14_0 */
  return false;
}

bool BVHMetal::build_BLAS_pointcloud(Progress &progress,
                                     id<MTLDevice> mtl_device,
                                     id<MTLCommandQueue> queue,
                                     Geometry *const geom,
                                     bool refit)
{
  /* Build BLAS for point cloud */
  PointCloud *pointcloud = static_cast<PointCloud *>(geom);
  if (pointcloud->num_points() == 0) {
    return false;
  }

  const size_t num_points = pointcloud->num_points();

  const MetalBLASBuildPolicy blas_policy = compute_metal_blas_build_policy(
      static_cast<BVHType>(params.bvh_type), support_refit_blas(), refit, extended_limits);
  const bool use_fast_trace_bvh = blas_policy.use_fast_trace;
  refit = blas_policy.refit;

  size_t num_motion_steps = 1;
  Attribute *attr_P = pointcloud->attributes.find(ATTR_STD_POSITION);
  Attribute *attr_R = pointcloud->attributes.find(ATTR_STD_RADIUS);
  if (motion_blur && pointcloud->get_use_motion_blur() && attr_P->has_motion()) {
    num_motion_steps = pointcloud->get_motion_steps();
  }

  const size_t num_aabbs = num_motion_steps * num_points;

  /* Allocate a GPU buffer for the AABB data and populate it */
  id<MTLBuffer> aabbBuf = [mtl_device
      newBufferWithLength:num_aabbs * sizeof(MTLAxisAlignedBoundingBox)
                  options:MTLResourceStorageModeShared];
  if (aabbBuf == nil) {
    const string err_msg = string_printf(
        "System is out of GPU memory (Metal pointcloud BLAS AABB buffer allocation failed for %s)",
        geom->name.c_str());
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    return false;
  }
  MTLAxisAlignedBoundingBox *aabb_data = (MTLAxisAlignedBoundingBox *)[aabbBuf contents];

  /* Get AABBs for each motion step */
  for (size_t step = 0; step < num_motion_steps; ++step) {
    const packed_float3 *step_points = attr_P->data_at_time_step<packed_float3>(step,
                                                                                num_motion_steps);
    const float *step_radius = attr_R->data_at_time_step<float>(step, num_motion_steps);

    for (size_t j = 0; j < num_points; ++j) {
      const PointCloud::Point point = pointcloud->get_point(j);
      BoundBox bounds = BoundBox::empty;
      point.bounds_grow(step_points, step_radius, bounds);

      const size_t index = step * num_points + j;
      aabb_data[index].min = (MTLPackedFloat3 &)bounds.min;
      aabb_data[index].max = (MTLPackedFloat3 &)bounds.max;
    }
  }

  MTLAccelerationStructureGeometryDescriptor *geomDesc;
  if (num_motion_steps > 1) {
    std::vector<MTLMotionKeyframeData *> aabb_ptrs;
    aabb_ptrs.reserve(num_motion_steps);
    for (size_t step = 0; step < num_motion_steps; ++step) {
      MTLMotionKeyframeData *k = [MTLMotionKeyframeData data];
      k.buffer = aabbBuf;
      k.offset = step * num_points * sizeof(MTLAxisAlignedBoundingBox);
      aabb_ptrs.push_back(k);
    }

    MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor *geomDescMotion =
        [MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor descriptor];
    geomDescMotion.boundingBoxBuffers = [NSArray arrayWithObjects:aabb_ptrs.data()
                                                            count:aabb_ptrs.size()];
    geomDescMotion.boundingBoxCount = num_points;
    geomDescMotion.boundingBoxStride = sizeof(aabb_data[0]);
    geomDescMotion.intersectionFunctionTableOffset = 2;

    /* Force a single any-hit call, so shadow record-all behavior works correctly */
    /* (Match optix behavior: unsigned int build_flags =
     * OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;) */
    geomDescMotion.allowDuplicateIntersectionFunctionInvocation = false;
    geomDescMotion.opaque = true;
    geomDesc = geomDescMotion;
  }
  else {
    MTLAccelerationStructureBoundingBoxGeometryDescriptor *geomDescNoMotion =
        [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
    geomDescNoMotion.boundingBoxBuffer = aabbBuf;
    geomDescNoMotion.boundingBoxBufferOffset = 0;
    geomDescNoMotion.boundingBoxCount = int(num_aabbs);
    geomDescNoMotion.boundingBoxStride = sizeof(aabb_data[0]);
    geomDescNoMotion.intersectionFunctionTableOffset = 2;

    /* Force a single any-hit call, so shadow record-all behavior works correctly */
    /* (Match optix behavior: unsigned int build_flags =
     * OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;) */
    geomDescNoMotion.allowDuplicateIntersectionFunctionInvocation = false;
    geomDescNoMotion.opaque = true;
    geomDesc = geomDescNoMotion;
  }

  MTLPrimitiveAccelerationStructureDescriptor *accelDesc =
      [MTLPrimitiveAccelerationStructureDescriptor descriptor];
  accelDesc.geometryDescriptors = @[ geomDesc ];

  if (num_motion_steps > 1) {
    accelDesc.motionStartTime = 0.0f;
    accelDesc.motionEndTime = 1.0f;
    //      accelDesc.motionStartBorderMode = MTLMotionBorderModeVanish;
    //      accelDesc.motionEndBorderMode = MTLMotionBorderModeVanish;
    accelDesc.motionKeyframeCount = num_motion_steps;

    BVH_status("Building motion pointcloud BLAS | %7d points | %s | %7d motion keyframes",
               (int)pointcloud->num_points(),
               geom->name.c_str(),
               (int)num_motion_steps);
  }
  else {
    BVH_status("Building pointcloud BLAS | %7d points | %s",
               (int)pointcloud->num_points(),
               geom->name.c_str());
  }
  if (extended_limits) {
    accelDesc.usage |= MTLAccelerationStructureUsageExtendedLimits;
  }

  if (!use_fast_trace_bvh) {
    accelDesc.usage |= (MTLAccelerationStructureUsageRefit |
                        MTLAccelerationStructureUsagePreferFastBuild);
  }
  else if (@available(macos 26.0, *)) {
    accelDesc.usage |= MTLAccelerationStructureUsagePreferFastIntersection;
  }

  MTLAccelerationStructureSizes accelSizes = [mtl_device
      accelerationStructureSizesWithDescriptor:accelDesc];

  /* Estimated size of resources that will be wired for the GPU accelerated build.
   * Acceleration-struct size is doubled to account for possible compaction step.
   * Acquire the throttler BEFORE allocating the acceleration structure and scratch buffer. */
  const size_t upload_bytes = aabbBuf.allocatedSize;
  const size_t wired_size = accelSizes.accelerationStructureSize * 2 +
                            accelSizes.buildScratchBufferSize + upload_bytes;
  g_bvh_build_throttler.acquire(wired_size);

  id<MTLAccelerationStructure> accel_uncompressed = [mtl_device
      newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
  id<MTLBuffer> scratchBuf = (accelSizes.buildScratchBufferSize > 0) ?
                                 [mtl_device
                                     newBufferWithLength:accelSizes.buildScratchBufferSize
                                                 options:MTLResourceStorageModePrivate] :
                                 nil;
  id<MTLBuffer> sizeBuf = [mtl_device newBufferWithLength:8 options:MTLResourceStorageModeShared];
  if (accel_uncompressed == nil ||
      (accelSizes.buildScratchBufferSize > 0 && scratchBuf == nil) || sizeBuf == nil)
  {
    const string err_msg = string_printf(
        "System is out of GPU memory (Metal pointcloud BLAS allocation failed for %s)",
        geom->name.c_str());
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    if (accel_uncompressed) {
      [accel_uncompressed release];
    }
    if (scratchBuf) {
      [scratchBuf release];
    }
    if (sizeBuf) {
      [sizeBuf release];
    }
    [aabbBuf release];
    g_bvh_build_throttler.release(wired_size);
    return false;
  }

  id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
  id<MTLAccelerationStructureCommandEncoder> accelEnc =
      accelCommands ? [accelCommands accelerationStructureCommandEncoder] : nil;
  if (accelCommands == nil || accelEnc == nil) {
    const string err_msg = string_printf(
        "Failed to create Metal command encoder for pointcloud BLAS (%s)", geom->name.c_str());
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    [accel_uncompressed release];
    if (scratchBuf) {
      [scratchBuf release];
    }
    [sizeBuf release];
    [aabbBuf release];
    g_bvh_build_throttler.release(wired_size);
    return false;
  }

  if (refit) {
    [accelEnc refitAccelerationStructure:accel_struct
                              descriptor:accelDesc
                             destination:accel_uncompressed
                           scratchBuffer:scratchBuf
                     scratchBufferOffset:0];
  }
  else {
    [accelEnc buildAccelerationStructure:accel_uncompressed
                              descriptor:accelDesc
                           scratchBuffer:scratchBuf
                     scratchBufferOffset:0];
  }
  if (use_fast_trace_bvh) {
    [accelEnc writeCompactedAccelerationStructureSize:accel_uncompressed
                                             toBuffer:sizeBuf
                                               offset:0
                                         sizeDataType:MTLDataTypeULong];
  }
  [accelEnc endEncoding];

  [accelCommands addCompletedHandler:^(id<MTLCommandBuffer> command_buffer) {
    /* free temp resources */
    if (scratchBuf) {
      [scratchBuf release];
    }
    [aabbBuf release];

    if (command_buffer.status == MTLCommandBufferStatusError) {
      const string err_msg = string_printf(
          "Metal pointcloud BLAS build failed: %s",
          metal_command_buffer_error_description(command_buffer).c_str());
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      [accel_uncompressed release];
      [sizeBuf release];
      g_bvh_build_throttler.release(wired_size);
      return;
    }

    if (use_fast_trace_bvh) {
      /* Compact the accel structure */
      uint64_t compressed_size = *(uint64_t *)sizeBuf.contents;
      [sizeBuf release];

      dispatch_async(dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^{
        @autoreleasepool {
          id<MTLAccelerationStructure> accel = [mtl_device
              newAccelerationStructureWithSize:compressed_size];
          id<MTLCommandBuffer> compCommands = [queue commandBuffer];
          id<MTLAccelerationStructureCommandEncoder> compEnc =
              compCommands ? [compCommands accelerationStructureCommandEncoder] : nil;
          if (accel == nil || compCommands == nil || compEnc == nil) {
            const string err_msg =
                "System is out of GPU memory (Metal pointcloud BLAS compaction allocation failed)";
            LOG_ERROR << err_msg;
            if (device) {
              device->set_error(err_msg);
            }
            if (compEnc) {
              [compEnc endEncoding];
            }
            if (accel) {
              [accel release];
            }
            [accel_uncompressed release];
            g_bvh_build_throttler.release(wired_size);
            return;
          }
          [compEnc copyAndCompactAccelerationStructure:accel_uncompressed
                               toAccelerationStructure:accel];
          [compEnc endEncoding];
          [compCommands addCompletedHandler:^(id<MTLCommandBuffer> comp_cmd_buf) {
            if (comp_cmd_buf.status == MTLCommandBufferStatusError) {
              const string err_msg = string_printf(
                  "Metal pointcloud BLAS compaction failed: %s",
                  metal_command_buffer_error_description(comp_cmd_buf).c_str());
              LOG_ERROR << err_msg;
              if (device) {
                device->set_error(err_msg);
              }
              [accel release];
            }
            else {
              set_accel_struct(accel);
            }
            [accel_uncompressed release];

            /* Signal that we've finished doing GPU acceleration struct build. */
            g_bvh_build_throttler.release(wired_size);
          }];
          [compCommands commit];
        }
      });
    }
    else {
      [sizeBuf release];
      /* set our acceleration structure to the uncompressed structure */
      set_accel_struct(accel_uncompressed);

      /* Signal that we've finished doing GPU acceleration struct build. */
      g_bvh_build_throttler.release(wired_size);
    }
  }];

  [accelCommands commit];
  return true;
}

bool BVHMetal::build_BLAS(Progress &progress,
                          id<MTLDevice> mtl_device,
                          id<MTLCommandQueue> queue,
                          bool refit)
{
  assert(objects.size() == 1 && geometry.size() == 1);

  /* Build bottom level acceleration structures (BLAS) */
  Geometry *const geom = geometry[0];
  switch (geom->geometry_type) {
    case Geometry::VOLUME:
    case Geometry::MESH:
      return build_BLAS_mesh(progress, mtl_device, queue, geom, refit);
    case Geometry::HAIR:
      return build_BLAS_hair(progress, mtl_device, queue, geom, refit);
    case Geometry::POINTCLOUD:
      return build_BLAS_pointcloud(progress, mtl_device, queue, geom, refit);
    default:
      return false;
  }
  return false;
}

#  if defined(MAC_OS_VERSION_15_0)

/* Return MTLComponentTransform from a DecomposedTransform. */
static MTLComponentTransform decomposed_to_component_transform(const DecomposedTransform &src)
{
  MTLComponentTransform tfm;
  tfm.scale = MTLPackedFloat3Make(src.y.w, src.z.w, src.w.w);
  tfm.shear = MTLPackedFloat3Make(src.z.x, src.z.y, src.w.x);
  tfm.pivot = MTLPackedFloat3Make(0.0f, 0.0f, 0.0f);
  tfm.rotation = MTLPackedFloatQuaternionMake(src.x.x, src.x.y, src.x.z, src.x.w);
  tfm.translation = MTLPackedFloat3Make(src.y.x, src.y.y, src.y.z);
  return tfm;
}

/* Return unit MTLComponentTransform. */
static MTLComponentTransform component_transform_make_unit()
{
  MTLComponentTransform tfm;
  tfm.scale = MTLPackedFloat3Make(1.0f, 1.0f, 1.0f);
  tfm.shear = MTLPackedFloat3Make(0.0f, 0.0f, 0.0f);
  tfm.pivot = MTLPackedFloat3Make(0.0f, 0.0f, 0.0f);
  tfm.rotation = MTLPackedFloatQuaternionMake(0.0f, 0.0f, 0.0f, 1.0f);
  tfm.translation = MTLPackedFloat3Make(0.0f, 0.0f, 0.0f);
  return tfm;
}

#  endif

bool BVHMetal::build_TLAS(Progress &progress,
                          id<MTLDevice> mtl_device,
                          id<MTLCommandQueue> queue,
                          bool refit)
{
  /* Wait for all BLAS builds to finish. */
  g_bvh_build_throttler.wait_for_all();

  auto make_null_BLAS = [this](id<MTLDevice> mtl_device,
                               id<MTLCommandQueue> queue) -> id<MTLAccelerationStructure> {
    id<MTLBuffer> nullBuf = [mtl_device newBufferWithLength:sizeof(packed_float3)
                                                    options:MTLResourceStorageModeShared];

    /* Create an acceleration structure. */
    MTLAccelerationStructureTriangleGeometryDescriptor *geomDesc =
        [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
    geomDesc.vertexBuffer = nullBuf;
    geomDesc.vertexBufferOffset = 0;
    geomDesc.vertexStride = sizeof(packed_float3);
    geomDesc.indexBuffer = nullBuf;
    geomDesc.indexBufferOffset = 0;
    geomDesc.indexType = MTLIndexTypeUInt32;
    geomDesc.triangleCount = 0;
    geomDesc.intersectionFunctionTableOffset = 0;
    geomDesc.opaque = true;
    geomDesc.allowDuplicateIntersectionFunctionInvocation = false;

    MTLPrimitiveAccelerationStructureDescriptor *accelDesc =
        [MTLPrimitiveAccelerationStructureDescriptor descriptor];
    accelDesc.geometryDescriptors = @[ geomDesc ];
    if (extended_limits) {
      accelDesc.usage |= MTLAccelerationStructureUsageExtendedLimits;
    }

    MTLAccelerationStructureSizes accelSizes = [mtl_device
        accelerationStructureSizesWithDescriptor:accelDesc];
    id<MTLAccelerationStructure> accel_struct = [mtl_device
        newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
    id<MTLBuffer> scratchBuf = [mtl_device newBufferWithLength:accelSizes.buildScratchBufferSize
                                                       options:MTLResourceStorageModePrivate];
    id<MTLBuffer> sizeBuf = [mtl_device newBufferWithLength:8
                                                    options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> accelEnc =
        [accelCommands accelerationStructureCommandEncoder];
    [accelEnc buildAccelerationStructure:accel_struct
                              descriptor:accelDesc
                           scratchBuffer:scratchBuf
                     scratchBufferOffset:0];
    [accelEnc endEncoding];
    [accelCommands commit];
    [accelCommands waitUntilCompleted];

    /* free temp resources */
    [scratchBuf release];
    [nullBuf release];
    [sizeBuf release];

    return accel_struct;
  };

  uint32_t num_instances = 0;
  uint32_t num_packed_instances = 0;
  uint32_t num_motion_transforms = 0;
  uint32_t num_motion_instances = 0;
  for (Object *ob : objects) {
    num_instances++;
    num_packed_instances += (uint32_t)ob->instance_tfm.size();

    if (ob->use_motion()) {
      num_motion_transforms += max((size_t)1, ob->get_motion().size());
      num_motion_instances++;
    }
    else {
      num_motion_transforms++;
    }
  }

  const bool use_instance_motion = motion_blur && num_motion_instances;
  /* Atelier packed instances: emit N TLAS descriptors per packed prototype
   * starting at packed_tlas_offset == objects.size(). Motion blur is gated
   * off in hdCycles when packing, so packed instances always use the
   * non-motion UserID descriptor path. */
  const bool have_packed = (num_packed_instances > 0) && !use_instance_motion;
  const uint32_t packed_tlas_offset = num_instances;
  const uint32_t num_tlas_instances = num_instances + (have_packed ? num_packed_instances : 0);
  const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
      num_tlas_instances,
      static_cast<BVHType>(params.bvh_type),
      support_refit_blas(),
      refit && (num_tlas_instances == last_tlas_instance_count),
      extended_limits);
  refit = policy.refit;
  const bool use_fast_trace_bvh = policy.use_fast_trace;

  NSMutableArray *all_blas = [NSMutableArray array];
  unordered_map<const BVHMetal *, int> instance_mapping;

  /* Lambda function to build/retrieve the BLAS index mapping */
  auto get_blas_index = [&](const BVHMetal *blas) {
    auto it = instance_mapping.find(blas);
    if (it != instance_mapping.end()) {
      return it->second;
    }
    int blas_index = (int)[all_blas count];
    instance_mapping[blas] = blas_index;
    [all_blas addObject:(blas ? blas->accel_struct : null_BLAS)];
    return blas_index;
  };

  size_t instance_size;
  if (use_instance_motion) {
    instance_size = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
  }
  else {
    instance_size = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
  }

  /* Allocate a GPU buffer for the instance data and populate it */
  id<MTLBuffer> instanceBuf = nil;
  if (num_tlas_instances > 0) {
    instanceBuf = [mtl_device newBufferWithLength:(size_t)num_tlas_instances * instance_size
                                          options:MTLResourceStorageModeShared];
    if (instanceBuf == nil) {
      const string err_msg = string_printf(
          "System is out of GPU memory (Metal TLAS instance buffer allocation failed for %u "
          "instances)",
          num_tlas_instances);
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      return false;
    }
  }
  id<MTLBuffer> motion_transforms_buf = nil;
  MTLPackedFloat4x3 *matrix_motion_transforms = nullptr;
#  if defined(MAC_OS_VERSION_15_0)
  MTLComponentTransform *decomposed_motion_transforms = nullptr;
#  endif
  if (use_instance_motion && num_motion_transforms) {
#  if defined(MAC_OS_VERSION_15_0)
    if (use_pcmi) {
      if (@available(macos 15.0, *)) {
        motion_transforms_buf = [mtl_device
            newBufferWithLength:num_motion_transforms * sizeof(MTLComponentTransform)
                        options:MTLResourceStorageModeShared];
        if (motion_transforms_buf == nil) {
          const string err_msg = string_printf(
              "System is out of GPU memory (Metal TLAS motion transforms allocation failed for %u "
              "transforms)",
              num_motion_transforms);
          LOG_ERROR << err_msg;
          if (device) {
            device->set_error(err_msg);
          }
          if (instanceBuf) {
            [instanceBuf release];
          }
          return false;
        }
        decomposed_motion_transforms = (MTLComponentTransform *)motion_transforms_buf.contents;
      }
    }
    else
#  endif
    {
      motion_transforms_buf = [mtl_device
          newBufferWithLength:num_motion_transforms * sizeof(MTLPackedFloat4x3)
                      options:MTLResourceStorageModeShared];
      if (motion_transforms_buf == nil) {
        const string err_msg = string_printf(
            "System is out of GPU memory (Metal TLAS motion transforms allocation failed for %u "
            "transforms)",
            num_motion_transforms);
        LOG_ERROR << err_msg;
        if (device) {
          device->set_error(err_msg);
        }
        if (instanceBuf) {
          [instanceBuf release];
        }
        return false;
      }
      matrix_motion_transforms = (MTLPackedFloat4x3 *)motion_transforms_buf.contents;
    }
  }

  uint32_t instance_index = 0;
  uint32_t motion_transform_index = 0;

  blas_array.clear();
  blas_array.reserve(num_instances);

  for (Object *ob : objects) {
    /* Skip non-traceable objects */
    const Geometry *geom = ob->get_geometry();
    const BVHMetal *blas = static_cast<const BVHMetal *>(geom->bvh.get());
    if (!blas || !blas->accel_struct || !ob->is_traceable()) {
      /* Place a degenerate instance, to ensure [[instance_id]] equals ob->get_device_index()
       * in our intersection functions */
      blas = nullptr;

      /* Workaround for issue in macOS <= 14.1: Insert degenerate BLAS instead of zero-filling
       * the descriptor. */
      if (!null_BLAS) {
        null_BLAS = make_null_BLAS(mtl_device, queue);
      }
      blas_array.push_back(null_BLAS);
    }
    else {
      blas_array.push_back(blas->accel_struct);
    }

    uint32_t accel_struct_index = get_blas_index(blas);

    /* The MetalRT visibility mask can only contain 8 bits by default. */
    uint32_t mask = ob->visibility_for_tracing() & 0xFF;

    /* Have to have at least one bit in the mask, or else instance would always be culled. */
    if (0 == mask) {
      mask = 0xFF;
    }

    /* Set user instance ID to object index */
    uint32_t primitive_offset = 0;
    int currIndex = instance_index++;

    if (geom->is_hair()) {
      /* Build BLAS for curve primitives. */
      Hair *const hair = static_cast<Hair *const>(const_cast<Geometry *>(geom));
      primitive_offset = uint32_t(hair->curve_segment_offset);
    }
    else if (geom->is_mesh() || geom->is_volume()) {
      /* Build BLAS for triangle primitives. */
      Mesh *const mesh = static_cast<Mesh *const>(const_cast<Geometry *>(geom));
      primitive_offset = uint32_t(mesh->prim_offset);
    }
    else if (geom->is_pointcloud()) {
      /* Build BLAS for points primitives. */
      PointCloud *const pointcloud = static_cast<PointCloud *const>(const_cast<Geometry *>(geom));
      primitive_offset = uint32_t(pointcloud->prim_offset);
    }

    /* Bake into the appropriate descriptor */
    if (use_instance_motion) {
      MTLAccelerationStructureMotionInstanceDescriptor *instances =
          (MTLAccelerationStructureMotionInstanceDescriptor *)[instanceBuf contents];
      MTLAccelerationStructureMotionInstanceDescriptor &desc = instances[currIndex];

      desc.accelerationStructureIndex = accel_struct_index;
      desc.userID = primitive_offset;
      desc.mask = mask;
      desc.motionStartTime = 0.0f;
      desc.motionEndTime = 1.0f;
      desc.motionTransformsStartIndex = motion_transform_index;
      desc.motionStartBorderMode = MTLMotionBorderModeVanish;
      desc.motionEndBorderMode = MTLMotionBorderModeVanish;
      desc.intersectionFunctionTableOffset = 0;

      array<DecomposedTransform> decomp(ob->get_motion().size());
      transform_motion_decompose(decomp.data(), ob->get_motion().data(), ob->get_motion().size());

      int key_count = ob->get_motion().size();
      if (key_count) {
        desc.motionTransformsCount = key_count;

#  if defined(MAC_OS_VERSION_15_0)
        if (use_pcmi) {
          for (int i = 0; i < key_count; i++) {
            decomposed_motion_transforms[motion_transform_index++] =
                decomposed_to_component_transform(decomp[i]);
          }
        }
        else
#  endif
        {
          Transform *keys = ob->get_motion().data();
          for (int i = 0; i < key_count; i++) {
            float *t = (float *)&matrix_motion_transforms[motion_transform_index++];
            /* Transpose transform */
            const auto *src = (const float *)&keys[i];
            for (int i = 0; i < 12; i++) {
              t[i] = src[(i / 3) + 4 * (i % 3)];
            }
          }
        }
      }
      else {
        desc.motionTransformsCount = 1;

#  if defined(MAC_OS_VERSION_15_0)
        if (use_pcmi) {
          if (ob->get_geometry()->is_instanced()) {
            DecomposedTransform decomp;
            transform_motion_decompose(&decomp, &ob->get_tfm(), 1);
            decomposed_motion_transforms[motion_transform_index++] =
                decomposed_to_component_transform(decomp);
          }
          else {
            decomposed_motion_transforms[motion_transform_index++] =
                component_transform_make_unit();
          }
        }
        else
#  endif
        {
          float *t = (float *)&matrix_motion_transforms[motion_transform_index++];
          if (ob->get_geometry()->is_instanced()) {
            /* Transpose transform */
            const auto *src = (const float *)&ob->get_tfm();
            for (int i = 0; i < 12; i++) {
              t[i] = src[(i / 3) + 4 * (i % 3)];
            }
          }
          else {
            /* Clear transform to identity matrix */
            memset(t, 0, sizeof(float) * 12);
            t[0] = t[4] = t[8] = 1.0f;
          }
        }
      }
    }
    else {
      MTLAccelerationStructureUserIDInstanceDescriptor *instances =
          (MTLAccelerationStructureUserIDInstanceDescriptor *)[instanceBuf contents];
      MTLAccelerationStructureUserIDInstanceDescriptor &desc = instances[currIndex];

      if (have_packed && ob->is_packed()) {
        /* Prototype slot in [0..objects.size()-1] is a masked-out placeholder;
         * actual instances live at [packed_tlas_offset + ob->instance_offset ..]. */
        if (!null_BLAS) {
          null_BLAS = make_null_BLAS(mtl_device, queue);
        }
        desc.accelerationStructureIndex = get_blas_index(nullptr);
        desc.userID = 0;
        desc.mask = 0;
        desc.intersectionFunctionTableOffset = 0;
        desc.options = MTLAccelerationStructureInstanceOptionOpaque;
        float *t = (float *)&desc.transformationMatrix;
        memset(t, 0, sizeof(float) * 12);
        t[0] = t[4] = t[8] = 1.0f;
        continue;
      }

      desc.accelerationStructureIndex = accel_struct_index;
      desc.userID = primitive_offset;
      desc.mask = mask;
      desc.intersectionFunctionTableOffset = 0;
      desc.options = MTLAccelerationStructureInstanceOptionOpaque;

      float *t = (float *)&desc.transformationMatrix;
      if (ob->get_geometry()->is_instanced()) {
        /* Transpose transform */
        const auto *src = (const float *)&ob->get_tfm();
        for (int i = 0; i < 12; i++) {
          t[i] = src[(i / 3) + 4 * (i % 3)];
        }
      }
      else {
        /* Clear transform to identity matrix */
        memset(t, 0, sizeof(float) * 12);
        t[0] = t[4] = t[8] = 1.0f;
      }
    }
  }

  if (have_packed) {
    MTLAccelerationStructureUserIDInstanceDescriptor *instances =
        (MTLAccelerationStructureUserIDInstanceDescriptor *)[instanceBuf contents];
    for (uint32_t ob_index = 0; ob_index < (uint32_t)objects.size(); ++ob_index) {
      Object *ob = objects[ob_index];
      if (!ob->is_packed()) {
        continue;
      }

      const Geometry *geom = ob->get_geometry();
      const BVHMetal *blas = static_cast<const BVHMetal *>(geom->bvh.get());
      const bool traceable = blas && blas->accel_struct && ob->is_traceable();
      if (!traceable && !null_BLAS) {
        null_BLAS = make_null_BLAS(mtl_device, queue);
      }
      const uint32_t accel_struct_index = get_blas_index(traceable ? blas : nullptr);

      const uint32_t vis = ob->visibility_for_tracing();
      uint32_t mask = 0;
      if (traceable && vis != 0) {
        mask = vis & 0xFF;
        if (0 == mask) {
          mask = 0xFF;
        }
      }

      const size_t count = ob->instance_tfm.size();
      const uint32_t base_index = packed_tlas_offset + (uint32_t)ob->instance_offset;
      const Transform *tfms = ob->instance_tfm.data();

      auto fill_range = [&](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k) {
          MTLAccelerationStructureUserIDInstanceDescriptor &desc = instances[base_index + k];
          desc.accelerationStructureIndex = accel_struct_index;
          desc.userID = ob_index;
          desc.mask = mask;
          desc.intersectionFunctionTableOffset = 0;
          desc.options = MTLAccelerationStructureInstanceOptionOpaque;

          float *t = (float *)&desc.transformationMatrix;
          const auto *src = (const float *)&tfms[k];
          for (int c = 0; c < 12; c++) {
            t[c] = src[(c / 3) + 4 * (c % 3)];
          }
        }
      };

      if (count >= 4096) {
        parallel_for(blocked_range<size_t>(0, count, 4096),
                     [&](const blocked_range<size_t> &r) { fill_range(r.begin(), r.end()); });
      }
      else {
        fill_range(0, count);
      }
    }
  }

  if (use_instance_motion) {
    BVH_status(
        "Building motion TLAS      | %7d instances | %7d motion instances | %7d motion "
        "transforms",
        (int)num_instances,
        (int)num_motion_instances,
        (int)num_motion_transforms);
  }
  else if (have_packed) {
    BVH_status("Building TLAS      | %7d instances (%7d packed)",
               (int)num_tlas_instances,
               (int)num_packed_instances);
  }
  else {
    BVH_status("Building TLAS      | %7d instances", (int)num_instances);
  }

  MTLInstanceAccelerationStructureDescriptor *accelDesc =
      [MTLInstanceAccelerationStructureDescriptor descriptor];
  accelDesc.instanceCount = num_tlas_instances;
  accelDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
  accelDesc.instanceDescriptorBuffer = instanceBuf;
  accelDesc.instanceDescriptorBufferOffset = 0;
  accelDesc.instanceDescriptorStride = instance_size;
  accelDesc.instancedAccelerationStructures = all_blas;

  if (use_instance_motion) {
    accelDesc.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeMotion;
    accelDesc.motionTransformBuffer = motion_transforms_buf;
    accelDesc.motionTransformCount = num_motion_transforms;
#  if defined(MAC_OS_VERSION_15_0)
    if (@available(macos 15.0, *)) {
      accelDesc.motionTransformStride = 0;
      accelDesc.motionTransformType = use_pcmi ? MTLTransformTypeComponent :
                                                 MTLTransformTypePackedFloat4x3;
    }
#  endif
  }

  if (policy.extended_limits) {
    accelDesc.usage |= MTLAccelerationStructureUsageExtendedLimits;
  }
  if (policy.allow_refit_fast_build) {
    accelDesc.usage |= (MTLAccelerationStructureUsageRefit |
                        MTLAccelerationStructureUsagePreferFastBuild);
  }
  else if (@available(macos 26.0, *)) {
    if (policy.use_fast_trace) {
      accelDesc.usage |= MTLAccelerationStructureUsagePreferFastIntersection;
    }
  }

  MTLAccelerationStructureSizes accelSizes = [mtl_device
      accelerationStructureSizesWithDescriptor:accelDesc];
  id<MTLAccelerationStructure> accel = [mtl_device
      newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
  id<MTLBuffer> scratchBuf = (accelSizes.buildScratchBufferSize > 0) ?
                                 [mtl_device
                                     newBufferWithLength:accelSizes.buildScratchBufferSize
                                                 options:MTLResourceStorageModePrivate] :
                                 nil;
  if (accel == nil || (accelSizes.buildScratchBufferSize > 0 && scratchBuf == nil)) {
    const string err_msg = string_printf(
        "System is out of GPU memory (Metal TLAS allocation failed for %u instances)",
        num_tlas_instances);
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    if (accel) {
      [accel release];
    }
    if (scratchBuf) {
      [scratchBuf release];
    }
    if (motion_transforms_buf) {
      [motion_transforms_buf release];
    }
    if (instanceBuf) {
      [instanceBuf release];
    }
    return false;
  }

  id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
  id<MTLAccelerationStructureCommandEncoder> accelEnc =
      accelCommands ? [accelCommands accelerationStructureCommandEncoder] : nil;
  if (accelCommands == nil || accelEnc == nil) {
    const string err_msg = string_printf(
        "Failed to create Metal command encoder for TLAS (%u instances)", num_tlas_instances);
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    [accel release];
    if (scratchBuf) {
      [scratchBuf release];
    }
    if (motion_transforms_buf) {
      [motion_transforms_buf release];
    }
    if (instanceBuf) {
      [instanceBuf release];
    }
    return false;
  }

  if (refit) {
    [accelEnc refitAccelerationStructure:accel_struct
                              descriptor:accelDesc
                             destination:accel
                           scratchBuffer:scratchBuf
                     scratchBufferOffset:0];
  }
  else {
    [accelEnc buildAccelerationStructure:accel
                              descriptor:accelDesc
                           scratchBuffer:scratchBuf
                     scratchBufferOffset:0];
  }
  [accelEnc endEncoding];
  [accelCommands commit];
  [accelCommands waitUntilCompleted];

  if (motion_transforms_buf) {
    [motion_transforms_buf release];
  }
  if (instanceBuf) {
    [instanceBuf release];
  }
  if (scratchBuf) {
    [scratchBuf release];
  }

  if (accelCommands.status == MTLCommandBufferStatusError) {
    const string err_msg = string_printf(
        "Metal TLAS build failed (%u instances): %s",
        num_tlas_instances,
        metal_command_buffer_error_description(accelCommands).c_str());
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    [accel release];
    return false;
  }

  /* Cache top and bottom-level acceleration structs */
  set_accel_struct(accel);
  last_tlas_instance_count = num_tlas_instances;

  unique_blas_array.clear();
  unique_blas_array.reserve(all_blas.count);
  [all_blas enumerateObjectsUsingBlock:^(id<MTLAccelerationStructure> blas, NSUInteger, BOOL *) {
    unique_blas_array.push_back(blas);
  }];

  build_sss_group_TLASes(mtl_device, queue, use_instance_motion, use_fast_trace_bvh);

  return true;
}

void BVHMetal::build_sss_group_TLASes(id<MTLDevice> mtl_device,
                                      id<MTLCommandQueue> queue,
                                      const bool use_instance_motion,
                                      const bool use_fast_trace_bvh)
{
  clear_sss_group_TLASes();

  uint16_t max_group_index = 0;
  for (Object *ob : objects) {
    if (ob->sss_group_index > max_group_index && !ob->is_packed()) {
      max_group_index = ob->sss_group_index;
    }
  }
  if (max_group_index == 0) {
    return;
  }

  sss_group_tlas_array.resize(max_group_index, nil);

  for (uint16_t g = 1; g <= max_group_index; ++g) {
    vector<int> member_indices;
    uint32_t num_motion_transforms = 0;
    for (int ob_idx = 0; ob_idx < (int)objects.size(); ++ob_idx) {
      Object *ob = objects[ob_idx];
      if (ob->sss_group_index != g || ob->is_packed()) {
        continue;
      }
      const Geometry *geom = ob->get_geometry();
      if (!geom || !geom->is_mesh()) {
        continue;
      }
      if (use_instance_motion) {
        const BVHMetal *blas = static_cast<const BVHMetal *>(geom->bvh.get());
        if (!blas || !blas->accel_struct || !ob->is_traceable()) {
          continue;
        }
      }
      else {
        const Mesh *mesh = static_cast<const Mesh *>(geom);
        if (mesh->num_triangles() == 0 || mesh->num_verts() == 0) {
          continue;
        }
      }
      member_indices.push_back(ob_idx);
      if (ob->use_motion()) {
        num_motion_transforms += max((size_t)1, ob->get_motion().size());
      }
      else {
        num_motion_transforms++;
      }
    }

    if (member_indices.empty()) {
      continue;
    }

    if (!use_instance_motion) {
      /* Fast 1-level multi-geometry primitive acceleration structure (BLAS) per SSS group:
       * shares the exact same metalrt_blas_intersector_type & hardware BLAS traversal path as
       * ungrouped single-object SSS with zero 2-level TLAS overhead. Each member mesh gets
       * geometry_id == k, resolved via sss_group_geom_object[sss_group_geom_offset[g - 1] + k]. */
      NSMutableArray *geom_descs = [NSMutableArray arrayWithCapacity:member_indices.size()];
      vector<id<MTLBuffer>> temp_buffers;
      temp_buffers.reserve(member_indices.size() * 2);

      for (size_t k = 0; k < member_indices.size(); ++k) {
        const int ob_idx = member_indices[k];
        Object *ob = objects[ob_idx];
        const Mesh *mesh = static_cast<const Mesh *>(ob->get_geometry());
        const packed_float3 *verts = mesh->get_position();
        const array<int> &tris = mesh->get_triangles();
        const size_t num_verts = mesh->num_verts();
        const size_t num_indices = tris.size();

        id<MTLBuffer> posBuf = nil;
        if (ob->get_geometry()->is_instanced()) {
          posBuf = [mtl_device newBufferWithLength:num_verts * sizeof(packed_float3)
                                           options:MTLResourceStorageModeShared];
          packed_float3 *dst = (packed_float3 *)[posBuf contents];
          const Transform &tfm = ob->get_tfm();
          for (size_t v = 0; v < num_verts; ++v) {
            const float3 p = transform_point(&tfm, float3(verts[v]));
            dst[v] = packed_float3(p);
          }
        }
        else {
          posBuf = [mtl_device newBufferWithBytes:verts
                                           length:num_verts * sizeof(packed_float3)
                                          options:MTLResourceStorageModeShared];
        }
        id<MTLBuffer> indexBuf = [mtl_device newBufferWithBytes:tris.data()
                                                         length:num_indices * sizeof(int)
                                                        options:MTLResourceStorageModeShared];
        temp_buffers.push_back(posBuf);
        temp_buffers.push_back(indexBuf);

        MTLAccelerationStructureTriangleGeometryDescriptor *geomDesc =
            [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        geomDesc.vertexBuffer = posBuf;
        geomDesc.vertexBufferOffset = 0;
        geomDesc.vertexStride = sizeof(packed_float3);
        geomDesc.indexBuffer = indexBuf;
        geomDesc.indexBufferOffset = 0;
        geomDesc.indexType = MTLIndexTypeUInt32;
        geomDesc.triangleCount = num_indices / 3;
        geomDesc.intersectionFunctionTableOffset = 0;
        geomDesc.opaque = true;
        geomDesc.allowDuplicateIntersectionFunctionInvocation = false;
        [geom_descs addObject:geomDesc];
      }

      MTLPrimitiveAccelerationStructureDescriptor *accelDesc =
          [MTLPrimitiveAccelerationStructureDescriptor descriptor];
      accelDesc.geometryDescriptors = geom_descs;
      if (extended_limits) {
        accelDesc.usage |= MTLAccelerationStructureUsageExtendedLimits;
      }
      if (@available(macos 26.0, *)) {
        accelDesc.usage |= MTLAccelerationStructureUsagePreferFastIntersection;
      }

      MTLAccelerationStructureSizes accelSizes = [mtl_device
          accelerationStructureSizesWithDescriptor:accelDesc];
      id<MTLAccelerationStructure> group_uncomp = [mtl_device
          newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
      id<MTLBuffer> scratchBuf = [mtl_device newBufferWithLength:accelSizes.buildScratchBufferSize
                                                         options:MTLResourceStorageModePrivate];
      id<MTLBuffer> sizeBuf = [mtl_device newBufferWithLength:8
                                                      options:MTLResourceStorageModeShared];
      id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
      id<MTLAccelerationStructureCommandEncoder> accelEnc =
          [accelCommands accelerationStructureCommandEncoder];
      [accelEnc buildAccelerationStructure:group_uncomp
                                descriptor:accelDesc
                             scratchBuffer:scratchBuf
                       scratchBufferOffset:0];
      [accelEnc writeCompactedAccelerationStructureSize:group_uncomp
                                               toBuffer:sizeBuf
                                                 offset:0
                                           sizeDataType:MTLDataTypeULong];
      [accelEnc endEncoding];
      [accelCommands commit];
      [accelCommands waitUntilCompleted];

      const uint64_t comp_size = *(uint64_t *)sizeBuf.contents;
      id<MTLAccelerationStructure> group_blas_as = [mtl_device
          newAccelerationStructureWithSize:comp_size];
      id<MTLCommandBuffer> compCmds = [queue commandBuffer];
      id<MTLAccelerationStructureCommandEncoder> compEnc =
          [compCmds accelerationStructureCommandEncoder];
      [compEnc copyAndCompactAccelerationStructure:group_uncomp
                           toAccelerationStructure:group_blas_as];
      [compEnc endEncoding];
      [compCmds commit];
      [compCmds waitUntilCompleted];

      [group_uncomp release];
      [sizeBuf release];
      [scratchBuf release];
      for (id<MTLBuffer> buf : temp_buffers) {
        [buf release];
      }

      sss_group_tlas_array[g - 1] = group_blas_as;
      continue;
    }

    NSMutableArray *group_blas = [NSMutableArray array];
    unordered_map<const BVHMetal *, int> local_blas_map;
    auto get_local_blas_index = [&](const BVHMetal *blas) {
      auto it = local_blas_map.find(blas);
      if (it != local_blas_map.end()) {
        return it->second;
      }
      int idx = (int)[group_blas count];
      local_blas_map[blas] = idx;
      [group_blas addObject:blas->accel_struct];
      return idx;
    };

    const size_t instance_size = use_instance_motion ?
                                     sizeof(MTLAccelerationStructureMotionInstanceDescriptor) :
                                     sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
    id<MTLBuffer> instanceBuf = [mtl_device
        newBufferWithLength:member_indices.size() * instance_size
                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> motion_transforms_buf = nil;
    MTLPackedFloat4x3 *matrix_motion_transforms = nullptr;
#  if defined(MAC_OS_VERSION_15_0)
    MTLComponentTransform *decomposed_motion_transforms = nullptr;
#  endif
    if (use_instance_motion && num_motion_transforms) {
#  if defined(MAC_OS_VERSION_15_0)
      if (use_pcmi) {
        if (@available(macos 15.0, *)) {
          motion_transforms_buf = [mtl_device
              newBufferWithLength:num_motion_transforms * sizeof(MTLComponentTransform)
                          options:MTLResourceStorageModeShared];
          decomposed_motion_transforms = (MTLComponentTransform *)motion_transforms_buf.contents;
        }
      }
      else
#  endif
      {
        motion_transforms_buf = [mtl_device
            newBufferWithLength:num_motion_transforms * sizeof(MTLPackedFloat4x3)
                        options:MTLResourceStorageModeShared];
        matrix_motion_transforms = (MTLPackedFloat4x3 *)motion_transforms_buf.contents;
      }
    }

    uint32_t motion_transform_index = 0;
    for (size_t k = 0; k < member_indices.size(); ++k) {
      const int ob_idx = member_indices[k];
      Object *ob = objects[ob_idx];
      const BVHMetal *blas = static_cast<const BVHMetal *>(ob->get_geometry()->bvh.get());
      const uint32_t accel_struct_index = (uint32_t)get_local_blas_index(blas);

      if (use_instance_motion) {
        MTLAccelerationStructureMotionInstanceDescriptor *instances =
            (MTLAccelerationStructureMotionInstanceDescriptor *)[instanceBuf contents];
        MTLAccelerationStructureMotionInstanceDescriptor &desc = instances[k];
        desc.accelerationStructureIndex = accel_struct_index;
        /* Store Cycles object index in userID so hits resolve directly in 1 register. */
        desc.userID = uint32_t(ob_idx);
        desc.mask = 0xFF;
        desc.motionStartTime = 0.0f;
        desc.motionEndTime = 1.0f;
        desc.motionTransformsStartIndex = motion_transform_index;
        desc.motionStartBorderMode = MTLMotionBorderModeVanish;
        desc.motionEndBorderMode = MTLMotionBorderModeVanish;
        desc.intersectionFunctionTableOffset = 0;
        desc.options = MTLAccelerationStructureInstanceOptionOpaque;

        const int key_count = (int)ob->get_motion().size();
        if (key_count > 0) {
          desc.motionTransformsCount = key_count;
#  if defined(MAC_OS_VERSION_15_0)
          if (use_pcmi) {
            array<DecomposedTransform> decomp(key_count);
            transform_motion_decompose(decomp.data(), ob->get_motion().data(), key_count);
            for (int step = 0; step < key_count; ++step) {
              decomposed_motion_transforms[motion_transform_index++] =
                  decomposed_to_component_transform(decomp[step]);
            }
          }
          else
#  endif
          {
            const Transform *keys = ob->get_motion().data();
            for (int step = 0; step < key_count; ++step) {
              float *t = (float *)&matrix_motion_transforms[motion_transform_index++];
              const auto *src = (const float *)&keys[step];
              for (int c = 0; c < 12; ++c) {
                t[c] = src[(c / 3) + 4 * (c % 3)];
              }
            }
          }
        }
        else {
          desc.motionTransformsCount = 1;
#  if defined(MAC_OS_VERSION_15_0)
          if (use_pcmi) {
            if (ob->get_geometry()->is_instanced()) {
              DecomposedTransform decomp;
              transform_motion_decompose(&decomp, &ob->get_tfm(), 1);
              decomposed_motion_transforms[motion_transform_index++] =
                  decomposed_to_component_transform(decomp);
            }
            else {
              decomposed_motion_transforms[motion_transform_index++] =
                  component_transform_make_unit();
            }
          }
          else
#  endif
          {
            float *t = (float *)&matrix_motion_transforms[motion_transform_index++];
            if (ob->get_geometry()->is_instanced()) {
              const auto *src = (const float *)&ob->get_tfm();
              for (int c = 0; c < 12; ++c) {
                t[c] = src[(c / 3) + 4 * (c % 3)];
              }
            }
            else {
              memset(t, 0, sizeof(float) * 12);
              t[0] = t[4] = t[8] = 1.0f;
            }
          }
        }
      }
      else {
        MTLAccelerationStructureUserIDInstanceDescriptor *instances =
            (MTLAccelerationStructureUserIDInstanceDescriptor *)[instanceBuf contents];
        MTLAccelerationStructureUserIDInstanceDescriptor &desc = instances[k];
        desc.accelerationStructureIndex = accel_struct_index;
        /* Store Cycles object index in userID so hits resolve directly in 1 register. */
        desc.userID = uint32_t(ob_idx);
        desc.mask = 0xFF;
        desc.intersectionFunctionTableOffset = 0;
        desc.options = MTLAccelerationStructureInstanceOptionOpaque;

        float *t = (float *)&desc.transformationMatrix;
        if (ob->get_geometry()->is_instanced()) {
          const auto *src = (const float *)&ob->get_tfm();
          for (int c = 0; c < 12; ++c) {
            t[c] = src[(c / 3) + 4 * (c % 3)];
          }
        }
        else {
          memset(t, 0, sizeof(float) * 12);
          t[0] = t[4] = t[8] = 1.0f;
        }
      }
    }

    MTLInstanceAccelerationStructureDescriptor *accelDesc =
        [MTLInstanceAccelerationStructureDescriptor descriptor];
    accelDesc.instanceCount = member_indices.size();
    accelDesc.instanceDescriptorType = use_instance_motion ?
                                           MTLAccelerationStructureInstanceDescriptorTypeMotion :
                                           MTLAccelerationStructureInstanceDescriptorTypeUserID;
    accelDesc.instanceDescriptorBuffer = instanceBuf;
    accelDesc.instanceDescriptorBufferOffset = 0;
    accelDesc.instanceDescriptorStride = instance_size;
    accelDesc.instancedAccelerationStructures = group_blas;

    if (use_instance_motion) {
      accelDesc.motionTransformBuffer = motion_transforms_buf;
      accelDesc.motionTransformCount = num_motion_transforms;
#  if defined(MAC_OS_VERSION_15_0)
      if (@available(macos 15.0, *)) {
        accelDesc.motionTransformStride = 0;
        accelDesc.motionTransformType = use_pcmi ? MTLTransformTypeComponent :
                                                   MTLTransformTypePackedFloat4x3;
      }
#  endif
    }
    if (extended_limits) {
      accelDesc.usage |= MTLAccelerationStructureUsageExtendedLimits;
    }
    if (!use_fast_trace_bvh) {
      accelDesc.usage |= MTLAccelerationStructureUsagePreferFastBuild;
    }
    else if (@available(macos 26.0, *)) {
      accelDesc.usage |= MTLAccelerationStructureUsagePreferFastIntersection;
    }

    MTLAccelerationStructureSizes accelSizes = [mtl_device
        accelerationStructureSizesWithDescriptor:accelDesc];
    id<MTLAccelerationStructure> group_tlas = [mtl_device
        newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
    id<MTLBuffer> scratchBuf = [mtl_device newBufferWithLength:accelSizes.buildScratchBufferSize
                                                       options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> accelEnc =
        [accelCommands accelerationStructureCommandEncoder];
    [accelEnc buildAccelerationStructure:group_tlas
                              descriptor:accelDesc
                           scratchBuffer:scratchBuf
                     scratchBufferOffset:0];
    [accelEnc endEncoding];
    [accelCommands commit];
    [accelCommands waitUntilCompleted];

    if (motion_transforms_buf) {
      [motion_transforms_buf release];
    }
    [instanceBuf release];
    [scratchBuf release];

    sss_group_tlas_array[g - 1] = group_tlas;
  }
}

bool BVHMetal::build(Progress &progress,
                     id<MTLDevice> mtl_device,
                     id<MTLCommandQueue> queue,
                     bool refit)
{
  if (refit) {
    /* It isn't valid to refit a non-existent BVH, or one which wasn't constructed as dynamic.
     * In such cases, assert in development but try to recover in the wild. */
    if (params.bvh_type != BVH_TYPE_DYNAMIC) {
      assert(!"Can't refit static Metal BVH");
      refit = false;
    }
    else if (!accel_struct) {
      /* It is possible that the acceleration structure does not exist here: for example, when
       * new points were added to a previously empty geometry. */
      refit = false;
    }
  }

  if (!refit) {
    set_accel_struct(nil);
  }

  if (!support_refit_blas()) {
    refit = false;
  }

  @autoreleasepool {
    if (!params.top_level) {
      return build_BLAS(progress, mtl_device, queue, refit);
    }
    return build_TLAS(progress, mtl_device, queue, refit);
  }
}

CCL_NAMESPACE_END

#endif /* WITH_METAL */
