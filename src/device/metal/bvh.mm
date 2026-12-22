/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_METAL

#  include <algorithm>
#  include <atomic>
#  include <chrono>
#  include <cstring>
#  include <thread>
#  include <unordered_set>
#  include <vector>

#  include "scene/hair.h"
#  include "scene/instance_group.h"
#  include "scene/mesh.h"
#  include "scene/object.h"
#  include "scene/pointcloud.h"

#  include "util/log.h"
#  include "util/progress.h"
#  include "util/task.h"

#  include "device/device.h"
#  include "device/metal/bvh.h"
#  include "device/metal/bvh_policy.h"
#  include "device/metal/device_impl.h"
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

API_AVAILABLE(macos(11.0))
void BVHMetal::set_accel_struct_deferred(id<MTLAccelerationStructure> new_accel_struct)
{
  if (accel_struct) {
    if (device != nullptr) {
      static_cast<MetalDevice *>(device)->defer_release(accel_struct);
    }
    else {
      [accel_struct release];
    }
    accel_struct = nil;
  }

  if (new_accel_struct) {
    accel_struct = new_accel_struct;
  }
}

void BVHMetal::set_instance_plan(const CompiledInstancePlan *plan)
{
  instance_plan_ = plan;
}

void BVHMetal::set_instance_group(const CompiledInstanceGroup *group)
{
  instance_group_ = group;
  is_instance_group_ = (group != nullptr);
}

void BVHMetal::EntryTracking::reserve(const size_t n)
{
  ids.reserve(n);
  counts.reserve(n);
  motion_steps.reserve(n);
  child_as.reserve(n);
  is_group.reserve(n);
  is_attached.reserve(n);
  is_wrapper.reserve(n);
  visibility.reserve(n);
}

void BVHMetal::clear_instance_entry_tracking()
{
  entry_ids_.clear();
  entry_counts_.clear();
  entry_motion_steps_.clear();
  entry_child_as_.clear();
  entry_is_group_.clear();
  entry_is_attached_.clear();
  entry_is_wrapper_.clear();
  entry_visibility_.clear();
}

void BVHMetal::apply_entry_tracking(EntryTracking &&tracking)
{
  entry_ids_ = std::move(tracking.ids);
  entry_counts_ = std::move(tracking.counts);
  entry_motion_steps_ = std::move(tracking.motion_steps);
  entry_child_as_ = std::move(tracking.child_as);
  entry_is_group_ = std::move(tracking.is_group);
  entry_is_attached_ = std::move(tracking.is_attached);
  entry_is_wrapper_ = std::move(tracking.is_wrapper);
  entry_visibility_ = std::move(tracking.visibility);
}

API_AVAILABLE(macos(11.0))
const BVHMetal *BVHMetal::resolve_entry_bvh(const CompiledInstanceEntry &entry)
{
  if (entry.child == nullptr) {
    return nullptr;
  }
  if (entry.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) {
    const InstanceGroup *child_group = static_cast<const InstanceGroup *>(entry.child);
    if (!child_group->bvh) {
      return nullptr;
    }
    return static_cast<const BVHMetal *>(child_group->bvh.get());
  }
  const Object *leaf_ob = static_cast<const Object *>(entry.child);
  if (!leaf_ob->is_traceable()) {
    return nullptr;
  }
  const Geometry *geom = leaf_ob->get_geometry();
  if (!geom || !geom->bvh) {
    return nullptr;
  }
  if (geom->geometry_type != Geometry::MESH) {
    /* MetalRT InstanceGroup v1 supports Geometry::MESH leaves only; mask out
     * non-mesh leaves (hair, pointcloud, volume) and substitute null_BLAS. */
    static std::atomic<uint32_t> s_warned_geom_types{0u};
    const uint32_t type_bit = 1u << uint32_t(geom->geometry_type & 31);
    if ((s_warned_geom_types.fetch_or(type_bit, std::memory_order_relaxed) & type_bit) == 0u) {
      LOG_WARNING << "MetalRT InstanceGroup v1 supports Geometry::MESH leaves only; masking out "
                     "non-mesh leaf geometry '"
                  << geom->name << "' (entry_id=" << entry.entry_id
                  << ", geometry_type=" << int(geom->geometry_type) << ").";
    }
    return nullptr;
  }
  return static_cast<const BVHMetal *>(geom->bvh.get());
}

void BVHMetal::record_entry_tracking(EntryTracking &dst,
                                     const CompiledInstanceEntry &entry,
                                     const BVHMetal *child_bvh,
                                     const bool is_wrapper)
{
  const bool has_child_as = (child_bvh != nullptr && child_bvh->accel_struct != nil);
  const uint8_t is_group = (entry.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) ? 1 : 0;
  const uint16_t steps = (entry.num_motion_steps > 1) ? entry.num_motion_steps : uint16_t(1);
  const uint8_t is_attached = (entry.instance_count > 0 && entry.visibility != 0 && has_child_as) ?
                                  1 :
                                  0;

  dst.ids.push_back(entry.entry_id);
  dst.counts.push_back(entry.instance_count);
  dst.motion_steps.push_back(steps);
  dst.child_as.push_back(has_child_as ? (const void *)child_bvh->accel_struct : nullptr);
  dst.is_group.push_back(is_group);
  dst.is_attached.push_back(is_attached);
  dst.is_wrapper.push_back(is_wrapper ? 1 : 0);
  dst.visibility.push_back(entry.visibility);
}

bool BVHMetal::entry_matches_recorded(const CompiledInstanceEntry &entry,
                                      const size_t slot_index,
                                      const bool check_child_as,
                                      const bool check_visibility) const
{
  if (slot_index >= entry_ids_.size()) {
    return false;
  }
  const uint8_t is_group = (entry.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) ? 1 : 0;
  const uint16_t steps = (entry.num_motion_steps > 1) ? entry.num_motion_steps : uint16_t(1);
  const BVHMetal *child_bvh = resolve_entry_bvh(entry);
  const void *child_as = (child_bvh != nullptr && child_bvh->accel_struct != nil) ?
                             (const void *)child_bvh->accel_struct :
                             nullptr;
  const uint8_t should_attach = (entry.instance_count > 0 && entry.visibility != 0 &&
                                 child_as != nullptr) ?
                                    1 :
                                    0;
  if (entry_is_wrapper_[slot_index] != 0 || entry_ids_[slot_index] != entry.entry_id ||
      entry_counts_[slot_index] != entry.instance_count ||
      entry_motion_steps_[slot_index] != steps || entry_is_group_[slot_index] != is_group ||
      entry_is_attached_[slot_index] != should_attach)
  {
    return false;
  }
  if (check_visibility && entry_visibility_[slot_index] != entry.visibility) {
    return false;
  }
  if (check_child_as && entry_child_as_[slot_index] != child_as) {
    return false;
  }
  return true;
}

bool BVHMetal::group_attach_set_matches(const CompiledInstanceGroup &group) const
{
  if (entry_ids_.size() != group.entries.size()) {
    return false;
  }
  for (size_t i = 0; i < group.entries.size(); ++i) {
    if (!entry_matches_recorded(group.entries[i], i, true, true)) {
      return false;
    }
  }
  return true;
}

bool BVHMetal::entry_structure_matches(const CompiledInstanceGroup &group) const
{
  if (entry_ids_.size() != group.entries.size()) {
    return false;
  }
  for (size_t i = 0; i < group.entries.size(); ++i) {
    /* Check child AS handles because out-of-place refit/rebuild produces new
     * id<MTLAccelerationStructure> pointers that must trigger a parent rebuild. */
    if (!entry_matches_recorded(group.entries[i], i, true, false)) {
      return false;
    }
  }
  return true;
}

static vector<uint8_t> compute_referenced_as_child_groups(const CompiledInstancePlan &plan)
{
  const size_t num_groups = plan.groups.size();
  vector<uint8_t> is_referenced_as_child(num_groups, 0);
  for (const CompiledInstanceGroup &cg : plan.groups) {
    for (const CompiledInstanceEntry &ce : cg.entries) {
      if (ce.child_type == InstanceEntry::CHILD_INSTANCE_GROUP &&
          ce.compiled_child_group_index >= 0 &&
          size_t(ce.compiled_child_group_index) < num_groups)
      {
        is_referenced_as_child[ce.compiled_child_group_index] = 1;
      }
    }
  }
  return is_referenced_as_child;
}

bool BVHMetal::root_entry_structure_matches(const CompiledInstancePlan &plan) const
{
  const vector<uint8_t> is_referenced_as_child = compute_referenced_as_child_groups(plan);
  size_t slot_index = 0;
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const CompiledInstanceGroup &cg = plan.groups[gi];
    if (!cg.is_root_attached) {
      continue;
    }
    if (is_referenced_as_child[gi]) {
      const InstanceGroup *src_group = cg.source;
      const BVHMetal *group_bvh = (src_group && src_group->bvh) ?
                                      static_cast<const BVHMetal *>(src_group->bvh.get()) :
                                      nullptr;
      const void *child_as = (group_bvh != nullptr && group_bvh->accel_struct != nil) ?
                                 (const void *)group_bvh->accel_struct :
                                 nullptr;
      const uint8_t should_attach = (child_as != nullptr) ? 1u : 0u;
      if (slot_index >= entry_ids_.size() || entry_is_wrapper_[slot_index] == 0 ||
          entry_ids_[slot_index] != uint32_t(gi) || entry_counts_[slot_index] != 1u ||
          entry_is_attached_[slot_index] != should_attach ||
          entry_child_as_[slot_index] != child_as)
      {
        return false;
      }
      slot_index++;
    }
    else {
      for (const CompiledInstanceEntry &ce : cg.entries) {
        if (!entry_matches_recorded(ce, slot_index, true, false)) {
          return false;
        }
        slot_index++;
      }
    }
  }
  return slot_index == entry_ids_.size();
}

API_AVAILABLE(macos(11.0))
id<MTLAccelerationStructure> BVHMetal::make_null_BLAS(id<MTLDevice> mtl_device,
                                                      id<MTLCommandQueue> queue)
{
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
  id<MTLAccelerationStructure> null_as = [mtl_device
      newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
  id<MTLBuffer> scratchBuf = [mtl_device newBufferWithLength:accelSizes.buildScratchBufferSize
                                                     options:MTLResourceStorageModePrivate];
  id<MTLBuffer> sizeBuf = [mtl_device newBufferWithLength:8 options:MTLResourceStorageModeShared];
  id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
  id<MTLAccelerationStructureCommandEncoder> accelEnc =
      [accelCommands accelerationStructureCommandEncoder];
  [accelEnc buildAccelerationStructure:null_as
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

  return null_as;
}

API_AVAILABLE(macos(11.0))
id<MTLAccelerationStructure> BVHMetal::ensure_null_BLAS(id<MTLDevice> mtl_device,
                                                        id<MTLCommandQueue> queue)
{
  if (null_BLAS != nil && null_BLAS_extended_limits_ != extended_limits) {
    if (device != nullptr) {
      static_cast<MetalDevice *>(device)->defer_release(null_BLAS);
    }
    else {
      [null_BLAS release];
    }
    null_BLAS = nil;
  }
  if (null_BLAS == nil) {
    null_BLAS = make_null_BLAS(mtl_device, queue);
    null_BLAS_extended_limits_ = extended_limits;
  }
  return null_BLAS;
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

static void write_transposed_transform(float *dst, const Transform &tfm)
{
  const auto *src = (const float *)&tfm;
  for (int c = 0; c < 12; c++) {
    dst[c] = src[(c / 3) + 4 * (c % 3)];
  }
}

static void write_identity_matrix(float *dst)
{
  memset(dst, 0, sizeof(float) * 12);
  dst[0] = dst[4] = dst[8] = 1.0f;
}

static uint32_t compute_metal_instance_mask(const uint32_t visibility, const bool traceable)
{
  if (!traceable || visibility == 0u) {
    return 0u;
  }
  const uint32_t mask = visibility & 0xFFu;
  return (mask == 0u) ? 0xFFu : mask;
}

static Transform evaluate_static_entry_transform(const Transform *src_tfms,
                                                 const uint32_t src_steps)
{
  if (src_steps <= 1u) {
    return src_tfms[0];
  }
  /* When motion blur is disabled, Cycles sets ray->time = 0.5f and shading
   * evaluates transform_motion_array_interpolate() at 0.5f for motion-authored
   * InstanceGroup entries. Match that exact midpoint transform in static IASes. */
  array<DecomposedTransform> decomp(src_steps);
  transform_motion_decompose(decomp.data(), src_tfms, src_steps);
  Transform tfm;
  transform_motion_array_interpolate(&tfm, decomp.data(), int(src_steps), 0.5f);
  return tfm;
}

static void write_entry_instance_descriptors(
    const CompiledInstanceEntry &ce,
    const uint32_t user_id,
    const uint32_t accel_struct_index,
    const bool child_traceable,
    const bool use_instance_motion,
    const bool effective_pcmi,
    const uint32_t instance_base,
    const uint32_t motion_transform_base,
    id<MTLBuffer> instanceBuf,
    MTLPackedFloat4x3 *matrix_motion_transforms,
    void *decomposed_motion_transforms_ptr)
{
  const uint32_t count = ce.instance_count;
  if (count == 0) {
    return;
  }
  const uint32_t src_steps = (ce.num_motion_steps > 1) ? uint32_t(ce.num_motion_steps) : 1u;
  const bool has_per_inst_vis = !ce.instance_visibility.empty();

  auto fill_range = [&](size_t begin, size_t end) {
    if (use_instance_motion) {
      MTLAccelerationStructureMotionInstanceDescriptor *instances =
          (MTLAccelerationStructureMotionInstanceDescriptor *)[instanceBuf contents];
      for (size_t inst = begin; inst < end; ++inst) {
        const uint32_t vis = (has_per_inst_vis && inst < ce.instance_visibility.size()) ?
                                 ce.instance_visibility[inst] :
                                 ce.visibility;
        const uint32_t mask = compute_metal_instance_mask(vis, child_traceable);
        const uint32_t slot = motion_transform_base + uint32_t(inst) * src_steps;

        MTLAccelerationStructureMotionInstanceDescriptor &desc = instances[instance_base + inst];
        desc.accelerationStructureIndex = accel_struct_index;
        desc.userID = user_id;
        desc.mask = mask;
        desc.motionStartTime = 0.0f;
        desc.motionEndTime = 1.0f;
        desc.motionTransformsStartIndex = slot;
        desc.motionTransformsCount = src_steps;
        desc.motionStartBorderMode = MTLMotionBorderModeClamp;
        desc.motionEndBorderMode = MTLMotionBorderModeClamp;
        desc.intersectionFunctionTableOffset = 0;
        desc.options = MTLAccelerationStructureInstanceOptionOpaque;

        const Transform *src_tfms = ce.transforms.data() + inst * src_steps;
#  if defined(MAC_OS_VERSION_15_0)
        if (effective_pcmi) {
          if (@available(macos 15.0, *)) {
            MTLComponentTransform *dst_decomp =
                (MTLComponentTransform *)decomposed_motion_transforms_ptr;
            if (src_steps > 1) {
              array<DecomposedTransform> decomp(src_steps);
              transform_motion_decompose(decomp.data(), src_tfms, src_steps);
              for (uint32_t step = 0; step < src_steps; ++step) {
                dst_decomp[slot + step] = decomposed_to_component_transform(decomp[step]);
              }
            }
            else {
              DecomposedTransform decomp;
              transform_motion_decompose(&decomp, src_tfms, 1);
              dst_decomp[slot] = decomposed_to_component_transform(decomp);
            }
          }
        }
        else
#  endif
        {
          (void)decomposed_motion_transforms_ptr;
          for (uint32_t step = 0; step < src_steps; ++step) {
            write_transposed_transform((float *)&matrix_motion_transforms[slot + step],
                                       src_tfms[step]);
          }
        }
      }
    }
    else {
      MTLAccelerationStructureUserIDInstanceDescriptor *instances =
          (MTLAccelerationStructureUserIDInstanceDescriptor *)[instanceBuf contents];
      for (size_t inst = begin; inst < end; ++inst) {
        const uint32_t vis = (has_per_inst_vis && inst < ce.instance_visibility.size()) ?
                                 ce.instance_visibility[inst] :
                                 ce.visibility;
        const uint32_t mask = compute_metal_instance_mask(vis, child_traceable);

        MTLAccelerationStructureUserIDInstanceDescriptor &desc = instances[instance_base + inst];
        desc.accelerationStructureIndex = accel_struct_index;
        desc.userID = user_id;
        desc.mask = mask;
        desc.intersectionFunctionTableOffset = 0;
        desc.options = MTLAccelerationStructureInstanceOptionOpaque;
        const Transform *src_tfms = ce.transforms.data() + inst * src_steps;
        write_transposed_transform((float *)&desc.transformationMatrix,
                                   evaluate_static_entry_transform(src_tfms, src_steps));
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

bool BVHMetal::build_group(Progress &progress,
                           id<MTLDevice> mtl_device,
                           id<MTLCommandQueue> queue,
                           const CompiledInstanceGroup &group,
                           bool refit)
{
  /* Wait for all async leaf BLAS builds/compactions to finish before resolving
   * child_bvh->accel_struct handles for this sub-IAS (mirrors build_TLAS()). */
  g_bvh_build_throttler.wait_for_all();

  @autoreleasepool {
    instance_group_ = &group;
    is_instance_group_ = true;

    if (group.level_depth > MAX_INSTANCE_LEVELS) {
      const string err_msg = string_printf(
          "BVHMetal::build_group: CompiledInstanceGroup level_depth (%d) exceeds "
          "MAX_INSTANCE_LEVELS (%d)",
          int(group.level_depth),
          MAX_INSTANCE_LEVELS);
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      return false;
    }

    uint64_t total_instances_64 = 0;
    uint64_t total_motion_64 = 0;
    bool has_motion_entries = false;
    for (const CompiledInstanceEntry &ce : group.entries) {
      if (ce.entry_id > kMetalRTMultilevelEntryIDMask) {
        const string err_msg = string_printf(
            "BVHMetal::build_group: entry_id (%u) exceeds MetalRT userID 16-bit limit (%u)",
            ce.entry_id,
            kMetalRTMultilevelEntryIDMask);
        LOG_ERROR << err_msg;
        if (device) {
          device->set_error(err_msg);
        }
        return false;
      }
      const uint32_t src_steps = (ce.num_motion_steps > 1) ? uint32_t(ce.num_motion_steps) : 1u;
      if (ce.transforms.size() < size_t(ce.instance_count) * size_t(src_steps)) {
        const string err_msg = string_printf(
            "BVHMetal::build_group: entry %u transform count (%zu) smaller than expected (%zu)",
            ce.entry_id,
            ce.transforms.size(),
            size_t(ce.instance_count) * size_t(src_steps));
        LOG_ERROR << err_msg;
        if (device) {
          device->set_error(err_msg);
        }
        return false;
      }
      total_instances_64 += ce.instance_count;
      total_motion_64 += uint64_t(ce.instance_count) * uint64_t(src_steps);
      if (ce.num_motion_steps > 1 && ce.instance_count > 0) {
        has_motion_entries = true;
      }
    }

    if (total_instances_64 > UINT32_MAX || total_motion_64 > UINT32_MAX) {
      const string err_msg = "BVHMetal::build_group: instance or motion transform count overflow";
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      return false;
    }

    const uint32_t num_ias_instances = uint32_t(total_instances_64);
    const bool use_instance_motion = motion_blur && has_motion_entries;
    const uint32_t num_motion_transforms = use_instance_motion ? uint32_t(total_motion_64) : 0u;
    bool effective_pcmi = false;
#  if defined(MAC_OS_VERSION_15_0)
    if (@available(macos 15.0, *)) {
      effective_pcmi = use_pcmi;
    }
#  endif

    if (num_ias_instances == 0) {
      clear_instance_entry_tracking();
      root_entry_ias_bases.clear();
      unique_blas_array.clear();
      unique_ias_array.clear();
      set_accel_struct_deferred(nil);
      last_ias_instance_count = 0;
      last_ias_motion_count = 0;
      last_ias_use_motion = false;
      last_ias_use_pcmi = false;
      last_ias_extended_limits = extended_limits;
      return true;
    }

    const bool can_refit_match = refit && (accel_struct != nil) &&
                                 (num_ias_instances == last_ias_instance_count) &&
                                 (num_motion_transforms == last_ias_motion_count) &&
                                 (use_instance_motion == last_ias_use_motion) &&
                                 (effective_pcmi == last_ias_use_pcmi) &&
                                 (extended_limits == last_ias_extended_limits) &&
                                 entry_structure_matches(group);
    const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
        num_ias_instances,
        static_cast<BVHType>(params.bvh_type),
        support_refit_blas(),
        can_refit_match,
        extended_limits);
    refit = policy.refit;

    const size_t instance_size = use_instance_motion ?
                                     sizeof(MTLAccelerationStructureMotionInstanceDescriptor) :
                                     sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
    id<MTLBuffer> instanceBuf = [mtl_device
        newBufferWithLength:(size_t)num_ias_instances * instance_size
                    options:MTLResourceStorageModeShared];
    if (instanceBuf == nil) {
      const string err_msg = string_printf(
          "System is out of GPU memory (Metal sub-IAS instance buffer allocation failed for %u "
          "instances)",
          num_ias_instances);
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      return false;
    }

    id<MTLBuffer> motion_transforms_buf = nil;
    MTLPackedFloat4x3 *matrix_motion_transforms = nullptr;
    void *decomposed_motion_transforms_ptr = nullptr;
    if (use_instance_motion && num_motion_transforms > 0) {
#  if defined(MAC_OS_VERSION_15_0)
      if (effective_pcmi) {
        if (@available(macos 15.0, *)) {
          motion_transforms_buf = [mtl_device
              newBufferWithLength:(size_t)num_motion_transforms * sizeof(MTLComponentTransform)
                          options:MTLResourceStorageModeShared];
          if (motion_transforms_buf != nil) {
            decomposed_motion_transforms_ptr = motion_transforms_buf.contents;
          }
        }
      }
      else
#  endif
      {
        motion_transforms_buf = [mtl_device
            newBufferWithLength:(size_t)num_motion_transforms * sizeof(MTLPackedFloat4x3)
                        options:MTLResourceStorageModeShared];
        if (motion_transforms_buf != nil) {
          matrix_motion_transforms = (MTLPackedFloat4x3 *)motion_transforms_buf.contents;
        }
      }
      if (motion_transforms_buf == nil) {
        const string err_msg = string_printf(
            "System is out of GPU memory (Metal sub-IAS motion transform allocation failed for %u "
            "transforms)",
            num_motion_transforms);
        LOG_ERROR << err_msg;
        if (device) {
          device->set_error(err_msg);
        }
        [instanceBuf release];
        return false;
      }
    }

    NSMutableArray *all_children = [NSMutableArray array];
    unordered_map<const void *, int> child_mapping;
    vector<id<MTLAccelerationStructure>> collected_blas;
    vector<id<MTLAccelerationStructure>> collected_ias;
    unordered_set<const void *> seen_blas;
    unordered_set<const void *> seen_ias;

    auto add_unique_blas = [&](id<MTLAccelerationStructure> as) {
      if (as && seen_blas.insert((const void *)as).second) {
        collected_blas.push_back(as);
      }
    };
    auto add_unique_ias = [&](id<MTLAccelerationStructure> as) {
      if (as && seen_ias.insert((const void *)as).second) {
        collected_ias.push_back(as);
      }
    };
    auto get_child_index = [&](id<MTLAccelerationStructure> child_as) -> uint32_t {
      const void *key = (const void *)child_as;
      auto it = child_mapping.find(key);
      if (it != child_mapping.end()) {
        return uint32_t(it->second);
      }
      const int idx = (int)[all_children count];
      child_mapping[key] = idx;
      [all_children addObject:child_as];
      return uint32_t(idx);
    };

    EntryTracking new_tracking;
    new_tracking.reserve(group.entries.size());

    uint32_t instance_index = 0;
    uint32_t motion_transform_index = 0;
    for (const CompiledInstanceEntry &ce : group.entries) {
      const BVHMetal *child_bvh = resolve_entry_bvh(ce);
      record_entry_tracking(new_tracking, ce, child_bvh, false);

      if (ce.instance_count == 0) {
        continue;
      }

      const bool child_traceable = (child_bvh != nullptr && child_bvh->accel_struct != nil);
      id<MTLAccelerationStructure> target_as = nil;
      if (child_traceable) {
        target_as = child_bvh->accel_struct;
        if (ce.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) {
          add_unique_ias(child_bvh->accel_struct);
          for (id<MTLAccelerationStructure> sub_ias : child_bvh->unique_ias_array) {
            add_unique_ias(sub_ias);
          }
          for (id<MTLAccelerationStructure> sub_blas : child_bvh->unique_blas_array) {
            add_unique_blas(sub_blas);
          }
        }
        else {
          add_unique_blas(child_bvh->accel_struct);
        }
      }
      else {
        target_as = ensure_null_BLAS(mtl_device, queue);
        add_unique_blas(target_as);
      }

      const uint32_t accel_struct_index = get_child_index(target_as);
      const uint32_t user_id = encode_metal_multilevel_user_id(ce.entry_id);
      const uint32_t src_steps = (ce.num_motion_steps > 1) ? uint32_t(ce.num_motion_steps) : 1u;

      write_entry_instance_descriptors(ce,
                                       user_id,
                                       accel_struct_index,
                                       child_traceable,
                                       use_instance_motion,
                                       effective_pcmi,
                                       instance_index,
                                       motion_transform_index,
                                       instanceBuf,
                                       matrix_motion_transforms,
                                       decomposed_motion_transforms_ptr);
      instance_index += ce.instance_count;
      if (use_instance_motion) {
        motion_transform_index += ce.instance_count * src_steps;
      }
    }

    assert(instance_index == num_ias_instances);
    assert(!use_instance_motion || motion_transform_index == num_motion_transforms);

    if (use_instance_motion) {
      BVH_status(
          "Building motion sub-IAS   | %7u instances | %7u motion transforms | depth %d",
          num_ias_instances,
          num_motion_transforms,
          int(group.level_depth));
    }
    else {
      BVH_status("Building sub-IAS          | %7u instances | depth %d",
                 num_ias_instances,
                 int(group.level_depth));
    }

    MTLInstanceAccelerationStructureDescriptor *accelDesc =
        [MTLInstanceAccelerationStructureDescriptor descriptor];
    accelDesc.instanceCount = num_ias_instances;
    accelDesc.instanceDescriptorType = use_instance_motion ?
                                           MTLAccelerationStructureInstanceDescriptorTypeMotion :
                                           MTLAccelerationStructureInstanceDescriptorTypeUserID;
    accelDesc.instanceDescriptorBuffer = instanceBuf;
    accelDesc.instanceDescriptorBufferOffset = 0;
    accelDesc.instanceDescriptorStride = instance_size;
    accelDesc.instancedAccelerationStructures = all_children;

    if (use_instance_motion) {
      accelDesc.motionTransformBuffer = motion_transforms_buf;
      accelDesc.motionTransformCount = num_motion_transforms;
#  if defined(MAC_OS_VERSION_15_0)
      if (@available(macos 15.0, *)) {
        accelDesc.motionTransformStride = 0;
        accelDesc.motionTransformType = effective_pcmi ? MTLTransformTypeComponent :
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
    const size_t scratch_size = refit ? accelSizes.refitScratchBufferSize :
                                        accelSizes.buildScratchBufferSize;
    id<MTLAccelerationStructure> new_accel = [mtl_device
        newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
    id<MTLBuffer> scratchBuf = (scratch_size > 0) ?
                                   [mtl_device newBufferWithLength:scratch_size
                                                           options:MTLResourceStorageModePrivate] :
                                   nil;
    if (new_accel == nil || (scratch_size > 0 && scratchBuf == nil)) {
      const string err_msg = string_printf(
          "System is out of GPU memory (Metal sub-IAS allocation failed for %u instances)",
          num_ias_instances);
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      if (new_accel) {
        [new_accel release];
      }
      if (scratchBuf) {
        [scratchBuf release];
      }
      if (motion_transforms_buf) {
        [motion_transforms_buf release];
      }
      [instanceBuf release];
      return false;
    }

    id<MTLCommandBuffer> accelCommands = [queue commandBuffer];
    id<MTLAccelerationStructureCommandEncoder> accelEnc =
        accelCommands ? [accelCommands accelerationStructureCommandEncoder] : nil;
    if (accelCommands == nil || accelEnc == nil) {
      const string err_msg = string_printf(
          "Failed to create Metal command encoder for sub-IAS (%u instances)", num_ias_instances);
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      [new_accel release];
      if (scratchBuf) {
        [scratchBuf release];
      }
      if (motion_transforms_buf) {
        [motion_transforms_buf release];
      }
      [instanceBuf release];
      return false;
    }

    if (refit) {
      [accelEnc refitAccelerationStructure:accel_struct
                                descriptor:accelDesc
                               destination:new_accel
                             scratchBuffer:scratchBuf
                       scratchBufferOffset:0];
    }
    else {
      [accelEnc buildAccelerationStructure:new_accel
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
    [instanceBuf release];
    if (scratchBuf) {
      [scratchBuf release];
    }

    if (accelCommands.status == MTLCommandBufferStatusError) {
      const string err_msg = string_printf(
          "Metal sub-IAS %s failed (%u instances): %s",
          refit ? "refit" : "build",
          num_ias_instances,
          metal_command_buffer_error_description(accelCommands).c_str());
      LOG_ERROR << err_msg;
      if (device) {
        device->set_error(err_msg);
      }
      [new_accel release];
      return false;
    }

    /* Defer-release the replaced acceleration structure so in-flight command buffers
     * cannot observe a UAF after partial sub-IAS refit or rebuild. */
    set_accel_struct_deferred(new_accel);
    last_ias_instance_count = num_ias_instances;
    last_ias_motion_count = num_motion_transforms;
    last_ias_use_motion = use_instance_motion;
    last_ias_use_pcmi = effective_pcmi;
    last_ias_extended_limits = extended_limits;

    apply_entry_tracking(std::move(new_tracking));
    root_entry_ias_bases.clear();
    unique_blas_array = std::move(collected_blas);
    unique_ias_array = std::move(collected_ias);

    return true;
  }
}

bool BVHMetal::build_TLAS(Progress &progress,
                          id<MTLDevice> mtl_device,
                          id<MTLCommandQueue> queue,
                          bool refit)
{
  /* Wait for all BLAS builds to finish. */
  g_bvh_build_throttler.wait_for_all();

  const CompiledInstancePlan *active_plan = (instance_plan_ != nullptr &&
                                             instance_plan_->total_entry_count > 0 &&
                                             instance_plan_->max_depth <= MAX_INSTANCE_LEVELS) ?
                                                instance_plan_ :
                                                nullptr;
  const bool root_ml_structure_matches = (active_plan == nullptr) ||
                                         root_entry_structure_matches(*active_plan);
  vector<uint8_t> is_referenced_as_child;
  if (active_plan != nullptr) {
    is_referenced_as_child = compute_referenced_as_child_groups(*active_plan);
  }

  uint32_t num_instances = 0;
  uint32_t num_packed_instances = 0;
  uint32_t num_motion_transforms = 0;
  uint32_t num_motion_instances = 0;
  for (Object *ob : objects) {
    num_instances++;
    num_packed_instances += (uint32_t)ob->instance_tfm.size();
    if (!ob->attach_to_root) {
      /* Leaf prototypes referenced by InstanceGroups emit a masked-out null_BLAS
       * placeholder (1 identity transform in motion TLASes) so regular root
       * instance_id == ob->get_device_index() stays intact without double-attaching. */
      num_motion_transforms++;
      continue;
    }

    if (ob->use_motion()) {
      num_motion_transforms += max((size_t)1, ob->get_motion().size());
      num_motion_instances++;
    }
    else {
      num_motion_transforms++;
    }
  }

  uint64_t num_ml_root_instances_64 = 0;
  uint64_t num_ml_motion_transforms_64 = 0;
  if (active_plan != nullptr) {
    for (size_t gi = 0; gi < active_plan->groups.size(); ++gi) {
      const CompiledInstanceGroup &cg = active_plan->groups[gi];
      if (!cg.is_root_attached) {
        continue;
      }
      if (is_referenced_as_child[gi]) {
        /* Root-attached group also referenced as a child: wrap its sub-IAS as
         * a single identity instance so its entries keep local ias_instance_base == 0. */
        num_ml_root_instances_64 += 1;
        num_ml_motion_transforms_64 += 1;
      }
      else {
        for (const CompiledInstanceEntry &ce : cg.entries) {
          if (ce.entry_id > kMetalRTMultilevelEntryIDMask) {
            const string err_msg = string_printf(
                "BVHMetal::build_TLAS: entry_id (%u) exceeds MetalRT userID 16-bit limit (%u)",
                ce.entry_id,
                kMetalRTMultilevelEntryIDMask);
            LOG_ERROR << err_msg;
            if (device) {
              device->set_error(err_msg);
            }
            return false;
          }
          const uint32_t src_steps = (ce.num_motion_steps > 1) ? uint32_t(ce.num_motion_steps) :
                                                                 1u;
          if (ce.transforms.size() < size_t(ce.instance_count) * size_t(src_steps)) {
            const string err_msg = string_printf(
                "BVHMetal::build_TLAS: entry %u transform count (%zu) smaller than expected (%zu)",
                ce.entry_id,
                ce.transforms.size(),
                size_t(ce.instance_count) * size_t(src_steps));
            LOG_ERROR << err_msg;
            if (device) {
              device->set_error(err_msg);
            }
            return false;
          }
          num_ml_root_instances_64 += ce.instance_count;
          num_ml_motion_transforms_64 += uint64_t(ce.instance_count) * uint64_t(src_steps);
          if (ce.num_motion_steps > 1 && ce.instance_count > 0) {
            num_motion_instances++;
          }
        }
      }
    }
  }

  const bool use_instance_motion = motion_blur && num_motion_instances;
  /* Atelier packed instances: emit N TLAS descriptors per packed prototype
   * starting at packed_tlas_offset == objects.size(). Motion blur is gated
   * off in hdCycles when packing, so packed instances always use the
   * non-motion UserID descriptor path. */
  const bool have_packed = (num_packed_instances > 0) && !use_instance_motion;
  const uint32_t packed_tlas_offset = num_instances;
  const uint32_t root_ml_base = num_instances + (have_packed ? num_packed_instances : 0u);
  const uint64_t total_tlas_64 = uint64_t(root_ml_base) + num_ml_root_instances_64;
  const uint64_t total_motion_64 = uint64_t(num_motion_transforms) + num_ml_motion_transforms_64;
  if (total_tlas_64 > UINT32_MAX || total_motion_64 > UINT32_MAX) {
    const string err_msg = "BVHMetal::build_TLAS: instance or motion transform count overflow";
    LOG_ERROR << err_msg;
    if (device) {
      device->set_error(err_msg);
    }
    return false;
  }

  const uint32_t num_tlas_instances = uint32_t(total_tlas_64);
  num_motion_transforms = use_instance_motion ? uint32_t(total_motion_64) : 0u;
  bool effective_pcmi = false;
#  if defined(MAC_OS_VERSION_15_0)
  if (@available(macos 15.0, *)) {
    effective_pcmi = use_pcmi;
  }
#  endif

  const bool can_refit_match = refit && (accel_struct != nil) &&
                               (num_tlas_instances == last_tlas_instance_count) &&
                               (num_motion_transforms == last_ias_motion_count) &&
                               (use_instance_motion == last_ias_use_motion) &&
                               (effective_pcmi == last_ias_use_pcmi) &&
                               (extended_limits == last_ias_extended_limits) &&
                               root_ml_structure_matches;
  const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
      num_tlas_instances,
      static_cast<BVHType>(params.bvh_type),
      support_refit_blas(),
      can_refit_match,
      extended_limits);
  refit = policy.refit;
  const bool use_fast_trace_bvh = policy.use_fast_trace;

  NSMutableArray *all_blas = [NSMutableArray array];
  unordered_map<const void *, int> instance_mapping;
  vector<id<MTLAccelerationStructure>> collected_blas;
  vector<id<MTLAccelerationStructure>> collected_ias;
  unordered_set<const void *> seen_blas;
  unordered_set<const void *> seen_ias;

  auto add_unique_blas = [&](id<MTLAccelerationStructure> as) {
    if (as && seen_blas.insert((const void *)as).second) {
      collected_blas.push_back(as);
    }
  };
  auto add_unique_ias = [&](id<MTLAccelerationStructure> as) {
    if (as && seen_ias.insert((const void *)as).second) {
      collected_ias.push_back(as);
    }
  };

  /* Lambda function to build/retrieve the child acceleration structure index mapping */
  auto get_child_index = [&](id<MTLAccelerationStructure> child_as) {
    id<MTLAccelerationStructure> target = child_as ? child_as : null_BLAS;
    const void *key = (const void *)target;
    auto it = instance_mapping.find(key);
    if (it != instance_mapping.end()) {
      return it->second;
    }
    int blas_index = (int)[all_blas count];
    instance_mapping[key] = blas_index;
    [all_blas addObject:target];
    return blas_index;
  };
  auto get_blas_index = [&](const BVHMetal *blas) {
    return get_child_index((blas && blas->accel_struct) ? blas->accel_struct : nil);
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
  void *decomposed_motion_transforms_ptr = nullptr;
#  if defined(MAC_OS_VERSION_15_0)
  MTLComponentTransform *decomposed_motion_transforms = nullptr;
#  endif
  if (use_instance_motion && num_motion_transforms) {
#  if defined(MAC_OS_VERSION_15_0)
    if (effective_pcmi) {
      if (@available(macos 15.0, *)) {
        motion_transforms_buf = [mtl_device
            newBufferWithLength:(size_t)num_motion_transforms * sizeof(MTLComponentTransform)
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
        decomposed_motion_transforms_ptr = motion_transforms_buf.contents;
      }
    }
    else
#  endif
    {
      motion_transforms_buf = [mtl_device
          newBufferWithLength:(size_t)num_motion_transforms * sizeof(MTLPackedFloat4x3)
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

  auto write_identity_motion_transform = [&](const uint32_t slot) {
#  if defined(MAC_OS_VERSION_15_0)
    if (effective_pcmi) {
      if (@available(macos 15.0, *)) {
        decomposed_motion_transforms[slot] = component_transform_make_unit();
      }
    }
    else
#  endif
    {
      write_identity_matrix((float *)&matrix_motion_transforms[slot]);
    }
  };

  uint32_t instance_index = 0;
  uint32_t motion_transform_index = 0;

  EntryTracking new_tracking;
  vector<std::pair<uint32_t, uint32_t>> new_root_entry_ias_bases;
  vector<id<MTLAccelerationStructure>> new_blas_array;
  new_blas_array.reserve(num_instances);

  for (Object *ob : objects) {
    /* Skip non-traceable objects */
    const Geometry *geom = ob->get_geometry();
    const BVHMetal *blas = (geom && geom->bvh) ? static_cast<const BVHMetal *>(geom->bvh.get()) :
                                                 nullptr;
    if (!ob->attach_to_root) {
      /* Preserve blas_array[ob->index] for local intersection on leaf prototypes,
       * while emitting a masked-out null_BLAS placeholder in the root TLAS so the
       * prototype is never double-attached and regular root instance_ids remain aligned. */
      id<MTLAccelerationStructure> null_as = ensure_null_BLAS(mtl_device, queue);
      if (blas && blas->accel_struct) {
        new_blas_array.push_back(blas->accel_struct);
        add_unique_blas(blas->accel_struct);
      }
      else {
        new_blas_array.push_back(null_as);
      }
      add_unique_blas(null_as);
      const uint32_t accel_struct_index = (uint32_t)get_blas_index(nullptr);
      const int currIndex = instance_index++;
      if (use_instance_motion) {
        MTLAccelerationStructureMotionInstanceDescriptor *instances =
            (MTLAccelerationStructureMotionInstanceDescriptor *)[instanceBuf contents];
        MTLAccelerationStructureMotionInstanceDescriptor &desc = instances[currIndex];
        desc.accelerationStructureIndex = accel_struct_index;
        desc.userID = 0;
        desc.mask = 0;
        desc.motionStartTime = 0.0f;
        desc.motionEndTime = 1.0f;
        desc.motionTransformsStartIndex = motion_transform_index;
        desc.motionTransformsCount = 1;
        desc.motionStartBorderMode = MTLMotionBorderModeClamp;
        desc.motionEndBorderMode = MTLMotionBorderModeClamp;
        desc.intersectionFunctionTableOffset = 0;
        desc.options = MTLAccelerationStructureInstanceOptionOpaque;
        write_identity_motion_transform(motion_transform_index++);
      }
      else {
        MTLAccelerationStructureUserIDInstanceDescriptor *instances =
            (MTLAccelerationStructureUserIDInstanceDescriptor *)[instanceBuf contents];
        MTLAccelerationStructureUserIDInstanceDescriptor &desc = instances[currIndex];
        desc.accelerationStructureIndex = accel_struct_index;
        desc.userID = 0;
        desc.mask = 0;
        desc.intersectionFunctionTableOffset = 0;
        desc.options = MTLAccelerationStructureInstanceOptionOpaque;
        write_identity_matrix((float *)&desc.transformationMatrix);
      }
      continue;
    }

    if (!blas || !blas->accel_struct || !ob->is_traceable()) {
      /* Place a degenerate instance, to ensure [[instance_id]] equals ob->get_device_index()
       * in our intersection functions */
      blas = nullptr;

      /* Workaround for issue in macOS <= 14.1: Insert degenerate BLAS instead of zero-filling
       * the descriptor. */
      id<MTLAccelerationStructure> null_as = ensure_null_BLAS(mtl_device, queue);
      new_blas_array.push_back(null_as);
      add_unique_blas(null_as);
    }
    else {
      new_blas_array.push_back(blas->accel_struct);
      add_unique_blas(blas->accel_struct);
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
        if (effective_pcmi) {
          if (@available(macos 15.0, *)) {
            for (int i = 0; i < key_count; i++) {
              decomposed_motion_transforms[motion_transform_index++] =
                  decomposed_to_component_transform(decomp[i]);
            }
          }
        }
        else
#  endif
        {
          Transform *keys = ob->get_motion().data();
          for (int i = 0; i < key_count; i++) {
            float *t = (float *)&matrix_motion_transforms[motion_transform_index++];
            /* Transpose transform */
            write_transposed_transform(t, keys[i]);
          }
        }
      }
      else {
        desc.motionTransformsCount = 1;

#  if defined(MAC_OS_VERSION_15_0)
        if (effective_pcmi) {
          if (@available(macos 15.0, *)) {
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
        }
        else
#  endif
        {
          float *t = (float *)&matrix_motion_transforms[motion_transform_index++];
          if (ob->get_geometry()->is_instanced()) {
            /* Transpose transform */
            write_transposed_transform(t, ob->get_tfm());
          }
          else {
            /* Clear transform to identity matrix */
            write_identity_matrix(t);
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
        id<MTLAccelerationStructure> null_as = ensure_null_BLAS(mtl_device, queue);
        add_unique_blas(null_as);
        desc.accelerationStructureIndex = get_blas_index(nullptr);
        desc.userID = 0;
        desc.mask = 0;
        desc.intersectionFunctionTableOffset = 0;
        desc.options = MTLAccelerationStructureInstanceOptionOpaque;
        write_identity_matrix((float *)&desc.transformationMatrix);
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
        write_transposed_transform(t, ob->get_tfm());
      }
      else {
        /* Clear transform to identity matrix */
        write_identity_matrix(t);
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
      const BVHMetal *blas = (geom && geom->bvh) ?
                                 static_cast<const BVHMetal *>(geom->bvh.get()) :
                                 nullptr;
      const bool traceable = ob->attach_to_root && blas && blas->accel_struct && ob->is_traceable();
      id<MTLAccelerationStructure> null_as = traceable ? nil : ensure_null_BLAS(mtl_device, queue);
      add_unique_blas(traceable ? blas->accel_struct : null_as);
      const uint32_t accel_struct_index = get_blas_index(traceable ? blas : nullptr);

      const uint32_t vis = ob->visibility_for_tracing();
      const uint32_t mask = compute_metal_instance_mask(vis, traceable);

      const size_t count = ob->instance_tfm.size();
      const uint32_t base_index = packed_tlas_offset + (uint32_t)ob->instance_offset;
      assert(base_index + count <= root_ml_base);
      const Transform *tfms = ob->instance_tfm.data();

      auto fill_range = [&](size_t begin, size_t end) {
        for (size_t k = begin; k < end; ++k) {
          MTLAccelerationStructureUserIDInstanceDescriptor &desc = instances[base_index + k];
          desc.accelerationStructureIndex = accel_struct_index;
          desc.userID = ob_index;
          desc.mask = mask;
          desc.intersectionFunctionTableOffset = 0;
          desc.options = MTLAccelerationStructureInstanceOptionOpaque;
          write_transposed_transform((float *)&desc.transformationMatrix, tfms[k]);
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
    instance_index = root_ml_base;
  }

  if (active_plan != nullptr) {
    for (size_t gi = 0; gi < active_plan->groups.size(); ++gi) {
      const CompiledInstanceGroup &cg = active_plan->groups[gi];
      if (!cg.is_root_attached) {
        continue;
      }

      if (is_referenced_as_child[gi]) {
        const InstanceGroup *src_group = cg.source;
        const BVHMetal *group_bvh = (src_group && src_group->bvh) ?
                                        static_cast<const BVHMetal *>(src_group->bvh.get()) :
                                        nullptr;
        const bool group_traceable = (group_bvh != nullptr && group_bvh->accel_struct != nil);
        id<MTLAccelerationStructure> target_as = nil;
        if (group_traceable) {
          target_as = group_bvh->accel_struct;
          add_unique_ias(group_bvh->accel_struct);
          for (id<MTLAccelerationStructure> sub_ias : group_bvh->unique_ias_array) {
            add_unique_ias(sub_ias);
          }
          for (id<MTLAccelerationStructure> sub_blas : group_bvh->unique_blas_array) {
            add_unique_blas(sub_blas);
          }
        }
        else {
          target_as = ensure_null_BLAS(mtl_device, queue);
          add_unique_blas(target_as);
        }

        const uint32_t accel_struct_index = (uint32_t)get_child_index(target_as);
        const uint32_t wrapper_user_id = encode_metal_multilevel_wrapper_user_id();
        const uint32_t mask = group_traceable ? 0xFFu : 0u;
        const uint32_t currIndex = instance_index++;

        new_tracking.ids.push_back(uint32_t(gi));
        new_tracking.counts.push_back(1u);
        new_tracking.motion_steps.push_back(1u);
        new_tracking.child_as.push_back(group_traceable ? (const void *)group_bvh->accel_struct :
                                                          nullptr);
        new_tracking.is_group.push_back(1u);
        new_tracking.is_attached.push_back(group_traceable ? 1u : 0u);
        new_tracking.is_wrapper.push_back(1u);
        new_tracking.visibility.push_back(PATH_RAY_VISIBILITY_OBJECT_ALL);

        if (use_instance_motion) {
          MTLAccelerationStructureMotionInstanceDescriptor *instances =
              (MTLAccelerationStructureMotionInstanceDescriptor *)[instanceBuf contents];
          MTLAccelerationStructureMotionInstanceDescriptor &desc = instances[currIndex];
          desc.accelerationStructureIndex = accel_struct_index;
          desc.userID = wrapper_user_id;
          desc.mask = mask;
          desc.motionStartTime = 0.0f;
          desc.motionEndTime = 1.0f;
          desc.motionTransformsStartIndex = motion_transform_index;
          desc.motionTransformsCount = 1;
          desc.motionStartBorderMode = MTLMotionBorderModeClamp;
          desc.motionEndBorderMode = MTLMotionBorderModeClamp;
          desc.intersectionFunctionTableOffset = 0;
          desc.options = MTLAccelerationStructureInstanceOptionOpaque;
          write_identity_motion_transform(motion_transform_index++);
        }
        else {
          MTLAccelerationStructureUserIDInstanceDescriptor *instances =
              (MTLAccelerationStructureUserIDInstanceDescriptor *)[instanceBuf contents];
          MTLAccelerationStructureUserIDInstanceDescriptor &desc = instances[currIndex];
          desc.accelerationStructureIndex = accel_struct_index;
          desc.userID = wrapper_user_id;
          desc.mask = mask;
          desc.intersectionFunctionTableOffset = 0;
          desc.options = MTLAccelerationStructureInstanceOptionOpaque;
          write_identity_matrix((float *)&desc.transformationMatrix);
        }
        continue;
      }

      const uint32_t root_group_base = instance_index;
      for (const CompiledInstanceEntry &ce : cg.entries) {
        const BVHMetal *child_bvh = resolve_entry_bvh(ce);
        record_entry_tracking(new_tracking, ce, child_bvh, false);
        new_root_entry_ias_bases.push_back({ce.entry_id, root_group_base + ce.ias_instance_base});

        if (ce.instance_count == 0) {
          continue;
        }

        const bool child_traceable = (child_bvh != nullptr && child_bvh->accel_struct != nil);
        id<MTLAccelerationStructure> target_as = nil;
        if (child_traceable) {
          target_as = child_bvh->accel_struct;
          if (ce.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) {
            add_unique_ias(child_bvh->accel_struct);
            for (id<MTLAccelerationStructure> sub_ias : child_bvh->unique_ias_array) {
              add_unique_ias(sub_ias);
            }
            for (id<MTLAccelerationStructure> sub_blas : child_bvh->unique_blas_array) {
              add_unique_blas(sub_blas);
            }
          }
          else {
            add_unique_blas(child_bvh->accel_struct);
          }
        }
        else {
          target_as = ensure_null_BLAS(mtl_device, queue);
          add_unique_blas(target_as);
        }

        const uint32_t accel_struct_index = (uint32_t)get_child_index(target_as);
        const uint32_t user_id = encode_metal_multilevel_user_id(ce.entry_id);
        const uint32_t src_steps = (ce.num_motion_steps > 1) ? uint32_t(ce.num_motion_steps) : 1u;

        assert(instance_index == root_group_base + ce.ias_instance_base);
        write_entry_instance_descriptors(ce,
                                         user_id,
                                         accel_struct_index,
                                         child_traceable,
                                         use_instance_motion,
                                         effective_pcmi,
                                         instance_index,
                                         motion_transform_index,
                                         instanceBuf,
                                         matrix_motion_transforms,
                                         decomposed_motion_transforms_ptr);
        instance_index += ce.instance_count;
        if (use_instance_motion) {
          motion_transform_index += ce.instance_count * src_steps;
        }
      }
    }
  }

  assert(instance_index == num_tlas_instances);
  assert(!use_instance_motion || motion_transform_index == num_motion_transforms);

  if (use_instance_motion) {
    BVH_status(
        "Building motion TLAS      | %7d instances | %7d motion instances | %7d motion "
        "transforms",
        (int)num_tlas_instances,
        (int)num_motion_instances,
        (int)num_motion_transforms);
  }
  else if (have_packed) {
    BVH_status("Building TLAS      | %7d instances (%7d packed)",
               (int)num_tlas_instances,
               (int)num_packed_instances);
  }
  else {
    BVH_status("Building TLAS      | %7d instances", (int)num_tlas_instances);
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
      accelDesc.motionTransformType = effective_pcmi ? MTLTransformTypeComponent :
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
  const size_t scratch_size = refit ? accelSizes.refitScratchBufferSize :
                                      accelSizes.buildScratchBufferSize;
  id<MTLAccelerationStructure> accel = [mtl_device
      newAccelerationStructureWithSize:accelSizes.accelerationStructureSize];
  id<MTLBuffer> scratchBuf = (scratch_size > 0) ?
                                 [mtl_device newBufferWithLength:scratch_size
                                                         options:MTLResourceStorageModePrivate] :
                                 nil;
  if (accel == nil || (scratch_size > 0 && scratchBuf == nil)) {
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
  set_accel_struct_deferred(accel);
  last_tlas_instance_count = num_tlas_instances;
  last_ias_instance_count = num_tlas_instances;
  last_ias_motion_count = num_motion_transforms;
  last_ias_use_motion = use_instance_motion;
  last_ias_use_pcmi = effective_pcmi;
  last_ias_extended_limits = extended_limits;

  apply_entry_tracking(std::move(new_tracking));
  root_entry_ias_bases = std::move(new_root_entry_ias_bases);
  blas_array = std::move(new_blas_array);
  unique_blas_array = std::move(collected_blas);
  unique_ias_array = std::move(collected_ias);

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
