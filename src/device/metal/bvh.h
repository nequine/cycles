/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_METAL

#  include "bvh/bvh.h"
#  include "bvh/params.h"
#  include "device/memory.h"

#  include <Metal/Metal.h>

#  include <utility>

CCL_NAMESPACE_BEGIN

struct CompiledInstanceEntry;
struct CompiledInstanceGroup;
struct CompiledInstancePlan;

class BVHMetal : public BVH {
 public:
  API_AVAILABLE(macos(11.0))
  id<MTLAccelerationStructure> accel_struct = nil;

  API_AVAILABLE(macos(11.0))
  id<MTLAccelerationStructure> null_BLAS = nil;

  API_AVAILABLE(macos(11.0))
  vector<id<MTLAccelerationStructure>> blas_array;

  API_AVAILABLE(macos(11.0))
  vector<id<MTLAccelerationStructure>> unique_blas_array;

  /* Deduplicated nested sub-IAS acceleration structures reachable from this BVH. */
  API_AVAILABLE(macos(11.0))
  vector<id<MTLAccelerationStructure>> unique_ias_array;

  /* Compact per-SSS-group Mini-TLASes referencing existing member BLASes (P2.4). */
  API_AVAILABLE(macos(11.0))
  vector<id<MTLAccelerationStructure>> sss_group_tlas_array;

  Device *device = nullptr;

  bool motion_blur = false;

  /* Per-component Motion Interpolation in macOS 15. */
  bool use_pcmi = false;

  bool extended_limits = false;

  /* Atelier packed instances: track previous TLAS instance count so refit
   * falls back to a full rebuild whenever packed instance counts change. */
  uint32_t last_tlas_instance_count = 0;

  /* Multi-level IAS tracking so refit falls back to a full rebuild whenever
   * instance counts, motion transform counts, or descriptor modes change. */
  uint32_t last_ias_instance_count = 0;
  uint32_t last_ias_motion_count = 0;
  bool last_ias_use_motion = false;
  bool last_ias_use_pcmi = false;
  bool last_ias_extended_limits = false;

  /* Mapping of (entry_id, actual_root_ias_instance_base) emitted by build_TLAS()
   * for root-only InstanceGroup entries so GeometryManager::device_update_bvh()
   * updates DeviceScene::instance_entries to match hardware instance_id. */
  vector<std::pair<uint32_t, uint32_t>> root_entry_ias_bases;

  void set_instance_plan(const CompiledInstancePlan *plan);
  void set_instance_group(const CompiledInstanceGroup *group);
  bool is_instance_group() const
  {
    return is_instance_group_;
  }
  const CompiledInstanceGroup *instance_group() const
  {
    return instance_group_;
  }
  bool group_attach_set_matches(const CompiledInstanceGroup &group) const;
  bool entry_structure_matches(const CompiledInstanceGroup &group) const;
  bool root_entry_structure_matches(const CompiledInstancePlan &plan) const;

  bool build(Progress &progress, id<MTLDevice> device, id<MTLCommandQueue> queue, bool refit);
  bool build_group(Progress &progress,
                   id<MTLDevice> device,
                   id<MTLCommandQueue> queue,
                   const CompiledInstanceGroup &group,
                   bool refit);

  BVHMetal(const BVHParams &params,
           const vector<Geometry *> &geometry,
           const vector<Object *> &objects,
           Device *device);
  ~BVHMetal() override;

  bool build_BLAS(Progress &progress, id<MTLDevice> device, id<MTLCommandQueue> queue, bool refit);
  bool build_BLAS_mesh(Progress &progress,
                       id<MTLDevice> device,
                       id<MTLCommandQueue> queue,
                       Geometry *const geom,
                       bool refit);
  bool build_BLAS_hair(Progress &progress,
                       id<MTLDevice> device,
                       id<MTLCommandQueue> queue,
                       Geometry *const geom,
                       bool refit);
  bool build_BLAS_pointcloud(Progress &progress,
                             id<MTLDevice> device,
                             id<MTLCommandQueue> queue,
                             Geometry *const geom,
                             bool refit);
  bool build_TLAS(Progress &progress, id<MTLDevice> device, id<MTLCommandQueue> queue, bool refit);
  void build_sss_group_TLASes(id<MTLDevice> device,
                              id<MTLCommandQueue> queue,
                              bool use_instance_motion,
                              bool use_fast_trace_bvh);
  void clear_sss_group_TLASes();

  API_AVAILABLE(macos(11.0))
  void set_accel_struct(id<MTLAccelerationStructure> new_accel_struct);
  API_AVAILABLE(macos(11.0))
  void set_accel_struct_deferred(id<MTLAccelerationStructure> new_accel_struct);

 private:
  bool is_instance_group_ = false;
  bool null_BLAS_extended_limits_ = false;
  const CompiledInstancePlan *instance_plan_ = nullptr;
  const CompiledInstanceGroup *instance_group_ = nullptr;

  vector<uint32_t> entry_ids_;
  vector<uint32_t> entry_counts_;
  vector<uint16_t> entry_motion_steps_;
  vector<const void *> entry_child_as_;
  vector<uint8_t> entry_is_group_;
  vector<uint8_t> entry_is_attached_;
  vector<uint8_t> entry_is_wrapper_;
  vector<uint32_t> entry_visibility_;

  struct EntryTracking {
    vector<uint32_t> ids;
    vector<uint32_t> counts;
    vector<uint16_t> motion_steps;
    vector<const void *> child_as;
    vector<uint8_t> is_group;
    vector<uint8_t> is_attached;
    vector<uint8_t> is_wrapper;
    vector<uint32_t> visibility;

    void reserve(size_t n);
  };

  void clear_instance_entry_tracking();
  void apply_entry_tracking(EntryTracking &&tracking);
  API_AVAILABLE(macos(11.0))
  id<MTLAccelerationStructure> make_null_BLAS(id<MTLDevice> mtl_device, id<MTLCommandQueue> queue);
  API_AVAILABLE(macos(11.0))
  id<MTLAccelerationStructure> ensure_null_BLAS(id<MTLDevice> mtl_device,
                                                id<MTLCommandQueue> queue);
  API_AVAILABLE(macos(11.0))
  static const BVHMetal *resolve_entry_bvh(const CompiledInstanceEntry &entry);
  bool entry_matches_recorded(const CompiledInstanceEntry &entry,
                              size_t slot_index,
                              bool check_child_as,
                              bool check_visibility) const;
  static void record_entry_tracking(EntryTracking &dst,
                                    const CompiledInstanceEntry &entry,
                                    const BVHMetal *child_bvh,
                                    bool is_wrapper = false);
};

CCL_NAMESPACE_END

#endif /* WITH_METAL */
