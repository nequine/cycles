/* SPDX-FileCopyrightText: 2018-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* This class implements a ray accelerator for Cycles using Intel's Embree library.
 * It supports triangles, curves, object and deformation blur and instancing.
 *
 * Since Embree allows object to be either curves or triangles but not both, Cycles object IDs are
 * mapped to Embree IDs by multiplying by two and adding one for curves.
 *
 * This implementation shares RTCDevices between Cycles instances. Eventually each instance should
 * get a separate RTCDevice to correctly keep track of memory usage.
 *
 * Vertex and index buffers are duplicated between Cycles device arrays and Embree. These could be
 * merged, which would require changes to intersection refinement, shader setup, mesh light
 * sampling and a few other places in Cycles where direct access to vertex data is required.
 */

#ifdef WITH_EMBREE

#  include <cstdlib>

#  include <embree4/rtcore_geometry.h>

#  include "bvh/embree.h"

#  include "kernel/device/cpu/globals.h"

#  include "scene/hair.h"
#  include "scene/instance_group.h"
#  include "scene/mesh.h"
#  include "scene/object.h"
#  include "scene/pointcloud.h"

#  include "util/log.h"
#  include "util/progress.h"
#  include "util/stats.h"
#  include "util/tbb.h"

CCL_NAMESPACE_BEGIN

static_assert(Object::MAX_MOTION_STEPS <= RTC_MAX_TIME_STEP_COUNT,
              "Object and Embree max motion steps inconsistent");
static_assert(Object::MAX_MOTION_STEPS == Geometry::MAX_MOTION_STEPS,
              "Object and Geometry max motion steps inconsistent");

static size_t unaccounted_mem = 0;

static bool rtc_memory_monitor_func(void *userPtr, const ssize_t bytes, const bool /*unused*/)
{
  Stats *stats = (Stats *)userPtr;
  if (stats) {
    if (bytes > 0) {
      stats->mem_alloc(bytes);
    }
    else {
      stats->mem_free(-bytes);
    }
  }
  else {
    /* A stats pointer may not yet be available. Keep track of the memory usage for later. */
    if (bytes >= 0) {
      atomic_add_and_fetch_z(&unaccounted_mem, bytes);
    }
    else {
      atomic_sub_and_fetch_z(&unaccounted_mem, -bytes);
    }
  }
  return true;
}

static void rtc_error_func(void * /*unused*/, enum RTCError /*unused*/, const char *str)
{
  LOG_WARNING << str;
}

static double progress_start_time = 0.0;

static bool rtc_progress_func(void *user_ptr, const double n)
{
  Progress *progress = (Progress *)user_ptr;

  if (time_dt() - progress_start_time < 0.25) {
    return true;
  }

  const string msg = string_printf("Building BVH %.0f%%", n * 100.0);
  progress->set_substatus(msg);
  progress_start_time = time_dt();

  return !progress->get_cancel();
}

BVHEmbree::BVHEmbree(const BVHParams &params_,
                     const vector<Geometry *> &geometry_,
                     const vector<Object *> &objects_)
    : BVH(params_, geometry_, objects_),
      scene(nullptr),
      rtc_device(nullptr),
      rtc_device_is_sycl(false),
      build_quality(RTC_BUILD_QUALITY_REFIT)
{
  SIMD_SET_FLUSH_TO_ZERO;
}

BVHEmbree::~BVHEmbree()
{
  free_sss_group_scenes();
  if (scene) {
    rtcReleaseScene(scene);
  }
}

void BVHEmbree::free_sss_group_scenes()
{
  for (RTCScene gscene : sss_group_scenes) {
    if (gscene) {
      rtcReleaseScene(gscene);
    }
  }
  sss_group_scenes.clear();
  sss_group_traversables.clear();
}

/* Atelier patch: the single cull predicate. build skips an object it returns
 * false for, and attach_set_matches compares the current verdict against the
 * one build recorded — so the two can never drift apart. */
bool BVHEmbree::object_is_attachable(const Object *ob, bool top_level)
{
  if (!top_level) {
    return true;
  }
  return ob->attach_to_root && ob->is_traceable() && ob->visibility_for_tracing() != 0;
}

void BVHEmbree::set_instance_plan(const CompiledInstancePlan *plan)
{
  instance_plan_ = plan;
}

void BVHEmbree::set_instance_group(const CompiledInstanceGroup *group)
{
  instance_group_ = group;
  is_instance_group_ = (group != nullptr);
}

bool BVHEmbree::has_multilevel_lookup() const
{
  return ml_lookup_ != nullptr && ml_lookup_->root_slot_count > 0;
}

const EmbreeMultilevelLookup &BVHEmbree::multilevel_lookup() const
{
  assert(ml_lookup_ != nullptr);
  return *ml_lookup_;
}

void BVHEmbree::clear_instance_entry_tracking()
{
  root_entry_geom_id_base_ = 0;
  entry_geom_ids_.clear();
  entry_ids_.clear();
  entry_counts_.clear();
  entry_motion_steps_.clear();
  entry_child_scenes_.clear();
  entry_is_group_.clear();
  entry_is_attached_.clear();
  entry_visibility_.clear();
  ml_slot_entry_ids_.clear();
  ml_entry_child_slot_base_.clear();
  ml_entry_child_slot_count_.clear();
  ml_entry_leaf_object_.clear();
  ml_entry_is_array_.clear();
  ml_object_blas_traversables_.clear();
  ml_lookup_.reset();
}

RTCScene BVHEmbree::resolve_entry_child_scene(const CompiledInstanceEntry &entry)
{
  if (entry.child == nullptr) {
    return nullptr;
  }
  if (entry.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) {
    const InstanceGroup *child_group = static_cast<const InstanceGroup *>(entry.child);
    if (!child_group->bvh) {
      return nullptr;
    }
    return static_cast<const BVHEmbree *>(child_group->bvh.get())->scene;
  }
  const Object *leaf_ob = static_cast<const Object *>(entry.child);
  const Geometry *geom = leaf_ob->get_geometry();
  if (!geom || !geom->bvh) {
    return nullptr;
  }
  return static_cast<const BVHEmbree *>(geom->bvh.get())->scene;
}

uint16_t BVHEmbree::effective_entry_motion_steps(const CompiledInstanceEntry &entry)
{
  const uint16_t raw = (entry.num_motion_steps > 1) ? entry.num_motion_steps : uint16_t(1);
  return uint16_t(min(size_t(raw), size_t(RTC_MAX_TIME_STEP_COUNT)));
}

bool BVHEmbree::entry_matches_recorded(const CompiledInstanceEntry &entry,
                                       const size_t slot_index,
                                       const bool check_child_scene,
                                       const bool check_visibility) const
{
  if (slot_index >= entry_geom_ids_.size()) {
    return false;
  }
  const uint8_t is_group = (entry.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) ? 1 : 0;
  const size_t src_steps = max<size_t>(1, size_t(entry.num_motion_steps));
  const uint16_t steps = effective_entry_motion_steps(entry);
  const RTCScene child_scene = resolve_entry_child_scene(entry);
  const uint8_t should_attach = (entry.instance_count > 0 && entry.visibility != 0 &&
                                 child_scene != nullptr) ?
                                    1 :
                                    0;
  if (entry_ids_[slot_index] != entry.entry_id ||
      entry_counts_[slot_index] != entry.instance_count ||
      entry_motion_steps_[slot_index] != steps || entry_is_group_[slot_index] != is_group ||
      entry_is_attached_[slot_index] != should_attach)
  {
    return false;
  }
  if (check_visibility && entry_visibility_[slot_index] != entry.visibility) {
    return false;
  }
  if (check_child_scene && entry_child_scenes_[slot_index] != child_scene) {
    return false;
  }
  return true;
}

bool BVHEmbree::group_attach_set_matches(const CompiledInstanceGroup &group) const
{
  if (entry_geom_ids_.size() != group.entries.size()) {
    return false;
  }
  for (size_t i = 0; i < group.entries.size(); ++i) {
    if (!entry_matches_recorded(group.entries[i], i, true, true)) {
      return false;
    }
  }
  return true;
}

bool BVHEmbree::entry_structure_matches(const CompiledInstanceGroup &group) const
{
  if (entry_geom_ids_.size() != group.entries.size()) {
    return false;
  }
  for (size_t i = 0; i < group.entries.size(); ++i) {
    if (!entry_matches_recorded(group.entries[i], i, false, false)) {
      return false;
    }
  }
  return true;
}

bool BVHEmbree::root_entry_structure_matches(const CompiledInstancePlan &plan) const
{
  if (root_entry_geom_id_base_ != uint32_t(objects.size() * 2)) {
    return false;
  }
  size_t slot = 0;
  for (const CompiledInstanceGroup &cg : plan.groups) {
    if (!cg.is_root_attached) {
      continue;
    }
    for (const CompiledInstanceEntry &ce : cg.entries) {
      if (!entry_matches_recorded(ce, slot, false, false)) {
        return false;
      }
      slot++;
    }
  }
  return slot == entry_geom_ids_.size();
}

void BVHEmbree::rebuild_multilevel_lookup(const CompiledInstancePlan &plan)
{
  ml_slot_entry_ids_.clear();
  ml_entry_child_slot_base_.assign(plan.total_entry_count, 0xFFFFFFFFu);
  ml_entry_child_slot_count_.assign(plan.total_entry_count, 0u);
  ml_entry_leaf_object_.assign(plan.total_entry_count, OBJECT_NONE);
  ml_entry_is_array_.assign(plan.total_entry_count, 0u);

  /* First reserve the root entry slot range [0 .. root_slot_count - 1]. */
  uint32_t root_slot_count = 0;
  for (const CompiledInstanceGroup &cg : plan.groups) {
    if (!cg.is_root_attached) {
      continue;
    }
    for (const CompiledInstanceEntry &ce : cg.entries) {
      ml_slot_entry_ids_.push_back(ce.entry_id);
      root_slot_count++;
    }
  }

  /* Append one contiguous slot slice per compiled group so any shared DAG child
   * group maps its dense local_slot (geomID >> 1) to its global entry_id in O(1). */
  vector<uint32_t> group_slot_base(plan.groups.size(), 0xFFFFFFFFu);
  vector<uint32_t> group_slot_count(plan.groups.size(), 0u);
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const CompiledInstanceGroup &cg = plan.groups[gi];
    group_slot_base[gi] = uint32_t(ml_slot_entry_ids_.size());
    group_slot_count[gi] = uint32_t(cg.entries.size());
    for (const CompiledInstanceEntry &ce : cg.entries) {
      ml_slot_entry_ids_.push_back(ce.entry_id);
    }
  }

  for (const CompiledInstanceGroup &cg : plan.groups) {
    for (const CompiledInstanceEntry &ce : cg.entries) {
      if (ce.entry_id >= plan.total_entry_count) {
        continue;
      }
      ml_entry_is_array_[ce.entry_id] = (ce.instance_count > 1) ? 1u : 0u;
      if (ce.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) {
        const int child_gi = ce.compiled_child_group_index;
        if (child_gi >= 0 && size_t(child_gi) < plan.groups.size()) {
          ml_entry_child_slot_base_[ce.entry_id] = group_slot_base[child_gi];
          ml_entry_child_slot_count_[ce.entry_id] = group_slot_count[child_gi];
        }
      }
      else if (ce.child != nullptr) {
        ml_entry_leaf_object_[ce.entry_id] = static_cast<const Object *>(ce.child)->index;
      }
    }
  }

  ml_object_blas_traversables_.assign(objects.size(), nullptr);
  for (size_t i = 0; i < objects.size(); ++i) {
    const Object *ob = objects[i];
    if (!ob || ob->attach_to_root || !ob->get_geometry() || !ob->get_geometry()->bvh) {
      continue;
    }
    const RTCScene blas_scene = static_cast<const BVHEmbree *>(ob->get_geometry()->bvh.get())->scene;
    if (!blas_scene) {
      continue;
    }
    const size_t ob_idx = (ob->index >= 0 && size_t(ob->index) < ml_object_blas_traversables_.size()) ?
                              size_t(ob->index) :
                              i;
#  if RTC_VERSION >= 40400
    ml_object_blas_traversables_[ob_idx] = (const void *)rtcGetSceneTraversable(blas_scene);
#  else
    ml_object_blas_traversables_[ob_idx] = (const void *)blas_scene;
#  endif
  }

  if (!ml_lookup_) {
    ml_lookup_ = make_unique<EmbreeMultilevelLookup>();
  }
  ml_lookup_->root_geom_id_base = root_entry_geom_id_base_;
  ml_lookup_->root_slot_count = root_slot_count;
  ml_lookup_->slot_entry_ids = ml_slot_entry_ids_.empty() ? nullptr : ml_slot_entry_ids_.data();
  ml_lookup_->slot_entry_count = uint32_t(ml_slot_entry_ids_.size());
  ml_lookup_->entry_child_slot_base = ml_entry_child_slot_base_.empty() ?
                                          nullptr :
                                          ml_entry_child_slot_base_.data();
  ml_lookup_->entry_child_slot_count = ml_entry_child_slot_count_.empty() ?
                                           nullptr :
                                           ml_entry_child_slot_count_.data();
  ml_lookup_->entry_leaf_object = ml_entry_leaf_object_.empty() ? nullptr :
                                                                  ml_entry_leaf_object_.data();
  ml_lookup_->entry_is_array = ml_entry_is_array_.empty() ? nullptr : ml_entry_is_array_.data();
  ml_lookup_->entry_count = plan.total_entry_count;
  ml_lookup_->object_blas_traversables = ml_object_blas_traversables_.empty() ?
                                             nullptr :
                                             ml_object_blas_traversables_.data();
  ml_lookup_->object_blas_scene_count = uint32_t(ml_object_blas_traversables_.size());
}

bool BVHEmbree::objects_attach_set_matches(const vector<Object *> &objects) const
{
  if (!params.top_level) {
    return true;
  }
  if (attachable_.size() != objects.size() || sss_group_indices_.size() != objects.size() ||
      packed_instance_counts_.size() != objects.size())
  {
    return false;
  }
  for (size_t i = 0; i < objects.size(); i++) {
    if (attachable_[i] != (object_is_attachable(objects[i], true) ? 1 : 0)) {
      return false;
    }
    if (sss_group_indices_[i] != objects[i]->sss_group_index) {
      return false;
    }
    if (attachable_[i]) {
      const size_t packed_count = (objects[i]->get_geometry() &&
                                   objects[i]->get_geometry()->is_instanced() &&
                                   objects[i]->is_packed()) ?
                                      objects[i]->instance_tfm.size() :
                                      0;
      if (packed_count != packed_instance_counts_[i]) {
        return false;
      }
    }
  }
  return true;
}

bool BVHEmbree::attach_set_matches(const vector<Object *> &objects) const
{
  if (!params.top_level) {
    return true;
  }
  if (!objects_attach_set_matches(objects)) {
    return false;
  }
  if (instance_plan_ != nullptr && instance_plan_->total_entry_count > 0) {
    if (root_entry_geom_id_base_ != uint32_t(objects.size() * 2)) {
      return false;
    }
    size_t slot = 0;
    for (const CompiledInstanceGroup &cg : instance_plan_->groups) {
      if (!cg.is_root_attached) {
        continue;
      }
      for (const CompiledInstanceEntry &ce : cg.entries) {
        if (!entry_matches_recorded(ce, slot, true, true)) {
          return false;
        }
        slot++;
      }
    }
    if (slot != entry_geom_ids_.size()) {
      return false;
    }
  }
  else if (!entry_geom_ids_.empty()) {
    return false;
  }
  return true;
}

void BVHEmbree::build(Progress &progress,
                      Stats *stats,
                      RTCDevice rtc_device_,
                      const bool rtc_device_is_sycl_)
{
  rtc_device = rtc_device_;
  rtc_device_is_sycl = rtc_device_is_sycl_;
  stats_ = stats;
  assert(rtc_device);

  rtcSetDeviceErrorFunction(rtc_device, rtc_error_func, nullptr);
  rtcSetDeviceMemoryMonitorFunction(rtc_device, rtc_memory_monitor_func, stats);

  progress.set_substatus("Building BVH");

  build_count_++;
  is_instance_group_ = false;
  clear_instance_entry_tracking();

  free_sss_group_scenes();
  if (scene) {
    rtcReleaseScene(scene);
    scene = nullptr;
  }

  /* Atelier patch (0044): static SAH BVH8 for mesh/curve/point BLASes.
   * In Embree 4, RTC_SCENE_FLAG_DYNAMIC + RTC_SCENE_FLAG_COMPACT forces
   * 4-wide LBVH (BVH4) on mesh BLASes even on 8-wide SIMD (NEON2X / AVX2).
   * Building non-top-level BLASes as static non-compact (SAH BVH8 on 8-wide
   * hosts, automatic BVH4 fallback on SSE) speeds up CPU ray tracing by
   * ~10-12% on ALab and ~24% on Disney Island simple mode with ~6-7% RSS
   * overhead and zero init-time regression. Top-level scenes stay dynamic
   * for fast camera/object transform refits, and any BLAS that later
   * deforms is promoted back to dynamic in BVHEmbree::refit().
   * Kill-switches: CYCLES_EMBREE_BLAS_STATIC=0, CYCLES_EMBREE_BLAS_COMPACT=1. */
  bool dynamic = params.bvh_type == BVH_TYPE_DYNAMIC;
  bool compact = params.use_compact_structure;

  if (!params.top_level && !blas_has_deformed_) {
    const char *static_env = std::getenv("CYCLES_EMBREE_BLAS_STATIC");
    const bool use_static_blas = !(static_env && static_env[0] == '0' && static_env[1] == '\0');
    if (use_static_blas) {
      dynamic = false;
    }
    const char *compact_env = std::getenv("CYCLES_EMBREE_BLAS_COMPACT");
    const bool use_compact_blas = (compact_env && compact_env[0] == '1' && compact_env[1] == '\0');
    if (!use_compact_blas) {
      compact = false;
    }
  }
  scene_is_dynamic_ = dynamic;

  scene = rtcNewScene(rtc_device);
  const RTCSceneFlags scene_flags = (dynamic ? RTC_SCENE_FLAG_DYNAMIC : RTC_SCENE_FLAG_NONE) |
                                    (compact ? RTC_SCENE_FLAG_COMPACT : RTC_SCENE_FLAG_NONE) |
                                    RTC_SCENE_FLAG_ROBUST |
                                    RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS;
  rtcSetSceneFlags(scene, scene_flags);
  build_quality = dynamic ? RTC_BUILD_QUALITY_LOW :
                            (params.use_spatial_split ? RTC_BUILD_QUALITY_HIGH :
                                                        RTC_BUILD_QUALITY_MEDIUM);
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
  /* Atelier patch (0041): in Embree 4, RTC_SCENE_FLAG_DYNAMIC +
   * RTC_BUILD_QUALITY_LOW selects BVHNBuilderTwoLevel, which builds one
   * separate BVH8 per RTC_GEOMETRY_TYPE_INSTANCE_ARRAY prototype and puts
   * only their root AABBs in the top-level tree. When hundreds/thousands of
   * packed prototypes overlap in world space (e.g. Disney Island vegetation
   * and ground cover), grazing rays descend every overlapping prototype BVH8
   * in O(P) time (99.2% of CPU time in beachCam profiles; 66x slower at
   * 1,000 prototypes). Using RTC_BUILD_QUALITY_MEDIUM on top-level scenes
   * carrying packed instance arrays builds one unified SAH BVH8 across all
   * instances in O(log N) traversal time and slightly less memory, while
   * keeping RTC_SCENE_FLAG_DYNAMIC so BVHEmbree::refit remains valid.
   * Non-packed scenes keep DYNAMIC + LOW for fast ~2ms refits.
   * Env kill-switch: CYCLES_EMBREE_PACKED_MEDIUM=0 restores LOW for A/B. */
  if (dynamic && params.top_level) {
    const char *env = std::getenv("CYCLES_EMBREE_PACKED_MEDIUM");
    const bool allow_medium = !(env && (env[0] == '0' && env[1] == '\0'));
    if (allow_medium) {
      for (const Object *ob : objects) {
        if (ob->is_packed() && object_is_attachable(ob, params.top_level)) {
          build_quality = RTC_BUILD_QUALITY_MEDIUM;
          break;
        }
      }
      if (build_quality != RTC_BUILD_QUALITY_MEDIUM && instance_plan_ != nullptr) {
        for (const CompiledInstanceGroup &cg : instance_plan_->groups) {
          if (!cg.is_root_attached) {
            continue;
          }
          for (const CompiledInstanceEntry &ce : cg.entries) {
            if (ce.instance_count > 1 && ce.visibility != 0) {
              build_quality = RTC_BUILD_QUALITY_MEDIUM;
              break;
            }
          }
          if (build_quality == RTC_BUILD_QUALITY_MEDIUM) {
            break;
          }
        }
      }
    }
  }
#endif
  if (build_quality == RTC_BUILD_QUALITY_HIGH && rtc_device_is_sycl) {
    /* To work around a known issue in the Intel GPU driver regarding the High
     * quality BVH build option, we reduce it to Medium. There is no impact on
     * render quality from this change. There is a small expected performance
     * impact on intersection speed and BVH building speed, but this is
     * unavoidable at the moment - using High quality leads to crashes, so we
     * have no choice. This workaround can be removed once the fix appears in
     * public drivers and we raise the minimum oneAPI backend driver version
     * accordingly. */
    /* This workaround is applied only to GPU, per Sergey. See #158123. */
    LOG_INFO
        << "Due to a known issue in Intel GPU drivers, overriding RTC_BUILD_QUALITY_HIGH to "
           "RTC_BUILD_QUALITY_MEDIUM to prevent crashes. This workaround will be removed only "
           "in a future Blender release.";
    build_quality = RTC_BUILD_QUALITY_MEDIUM;
  }
  rtcSetSceneBuildQuality(scene, build_quality);

  /* Atelier patch: record the attach decisions this build makes, so refit
   * touches only slots that exist and attach_set_matches can tell whether
   * the set has changed since. */
  attachable_.assign(objects.size(), 0);
  attached_.assign(objects.size(), 0);
  sss_group_indices_.assign(objects.size(), 0);
  packed_instance_counts_.assign(objects.size(), 0);

  int i = 0;
  for (Object *ob : objects) {
    if (params.top_level) {
      /* Atelier patch (0011): an object fully hidden by per-object
       * visibility (Object::visibility == 0, e.g. an hdCycles
       * session-visibility toggle) must be culled at build time.
       * rtcSetGeometryMask(0) does not cull the instance in Embree 4.4
       * when filter functions are enabled through the arguments
       * (rtcSetGeometryEnableFilterFunctionFromArguments), so rays keep
       * hitting the object and the render silently ignores the visibility
       * change. Skipping it here matches BVH2, which culls by object_flag
       * at traversal time. */
      if (!object_is_attachable(ob, params.top_level)) {
        ++i;
        continue;
      }
      attachable_[i] = 1;
      if (!ob->get_geometry()->is_instanced()) {
        add_object(ob, i);
      }
      else if (ob->is_packed()) {
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
        add_instance_array(ob, i);
#else
        add_instance(ob, i);
#endif
      }
      else {
        add_instance(ob, i);
      }
    }
    else {
      add_object(ob, i);
    }
    ++i;
    if (progress.get_cancel()) {
      return;
    }
  }

  if (params.top_level && instance_plan_ != nullptr && instance_plan_->total_entry_count > 0) {
    if (instance_plan_->max_depth > RTC_MAX_INSTANCE_LEVEL_COUNT) {
      LOG_ERROR << "BVHEmbree::build: CompiledInstancePlan max_depth ("
                << int(instance_plan_->max_depth) << ") exceeds RTC_MAX_INSTANCE_LEVEL_COUNT ("
                << RTC_MAX_INSTANCE_LEVEL_COUNT << "); skipping InstanceGroup attachment.";
    }
    else {
      root_entry_geom_id_base_ = uint32_t(objects.size() * 2);
      uint32_t local_slot = 0;
      for (const CompiledInstanceGroup &cg : instance_plan_->groups) {
        if (!cg.is_root_attached) {
          continue;
        }
        for (const CompiledInstanceEntry &ce : cg.entries) {
          const uint32_t geom_id = root_entry_geom_id_base_ + local_slot * 2;
          add_instance_entry(ce, local_slot, geom_id, scene, resolve_entry_child_scene(ce));
          local_slot++;
          if (progress.get_cancel()) {
            return;
          }
        }
      }
      rebuild_multilevel_lookup(*instance_plan_);
    }
  }

  if (progress.get_cancel()) {
    return;
  }

  rtcSetSceneProgressMonitorFunction(scene, rtc_progress_func, &progress);
  rtcCommitScene(scene);

  if (params.top_level) {
    for (size_t idx = 0; idx < objects.size(); ++idx) {
      sss_group_indices_[idx] = objects[idx]->sss_group_index;
    }
    build_sss_group_scenes(dynamic, compact);
  }
}

void BVHEmbree::build_sss_group_scenes(const bool dynamic, const bool compact)
{
  free_sss_group_scenes();

  uint16_t max_group_index = 0;
  for (size_t idx = 0; idx < objects.size(); ++idx) {
    if (attachable_[idx] && objects[idx]->sss_group_index > max_group_index) {
      max_group_index = objects[idx]->sss_group_index;
    }
  }
  if (max_group_index == 0) {
    return;
  }

  const RTCSceneFlags group_flags = (dynamic ? RTC_SCENE_FLAG_DYNAMIC : RTC_SCENE_FLAG_NONE) |
                                    (compact ? RTC_SCENE_FLAG_COMPACT : RTC_SCENE_FLAG_NONE) |
                                    RTC_SCENE_FLAG_ROBUST |
                                    RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS;
  const RTCBuildQuality group_quality = dynamic ? RTC_BUILD_QUALITY_LOW : RTC_BUILD_QUALITY_MEDIUM;

  sss_group_scenes.resize(max_group_index, nullptr);
  sss_group_traversables.resize(max_group_index, nullptr);

  for (uint16_t g = 1; g <= max_group_index; ++g) {
    RTCScene gscene = rtcNewScene(rtc_device);
    rtcSetSceneFlags(gscene, group_flags);
    rtcSetSceneBuildQuality(gscene, group_quality);

    for (size_t idx = 0; idx < objects.size(); ++idx) {
      Object *ob = objects[idx];
      if (!attachable_[idx] || ob->sss_group_index != g || ob->is_packed()) {
        continue;
      }
      Geometry *geom = ob->get_geometry();
      if (!geom || !geom->is_mesh()) {
        continue;
      }
      if (!geom->is_instanced()) {
        Mesh *mesh = static_cast<Mesh *>(geom);
        if (mesh->num_triangles() > 0) {
          add_triangles(ob, mesh, (int)idx, gscene);
        }
      }
      else if (geom->bvh) {
        add_instance(ob, (int)idx, gscene);
      }
    }

    rtcCommitScene(gscene);
    sss_group_scenes[g - 1] = gscene;
#  if RTC_VERSION >= 40400
    sss_group_traversables[g - 1] = rtcGetSceneTraversable(gscene);
#  else
    sss_group_traversables[g - 1] = gscene;
#  endif
  }
}

const char *BVHEmbree::get_error_string(RTCError error_code)
{
#  if RTC_VERSION >= 40303
  return rtcGetErrorString(error_code);
#  else
  switch (error_code) {
    case RTC_ERROR_NONE:
      return "no error";
    case RTC_ERROR_UNKNOWN:
      return "unknown error";
    case RTC_ERROR_INVALID_ARGUMENT:
      return "invalid argument error";
    case RTC_ERROR_INVALID_OPERATION:
      return "invalid operation error";
    case RTC_ERROR_OUT_OF_MEMORY:
      return "out of memory error";
    case RTC_ERROR_UNSUPPORTED_CPU:
      return "unsupported cpu error";
    case RTC_ERROR_CANCELLED:
      return "cancelled";
    default:
      /* We should never end here unless enum for RTC errors would change. */
      return "unknown error";
  }
#  endif
}

#  if defined(WITH_EMBREE_GPU) && RTC_VERSION >= 40302
/* offload_scenes_to_gpu() uses rtcGetDeviceError() which also resets Embree error status,
 * we propagate its value so it doesn't get lost. */
RTCError BVHEmbree::offload_scenes_to_gpu(const vector<RTCScene> &scenes)
{
  /* Having BVH on GPU is more performance-critical than texture data.
   * In order to ensure good performance even when running out of GPU
   * memory, we force BVH to migrate to GPU before allocating other textures
   * that may not fit. */
  for (const RTCScene &embree_scene : scenes) {
    RTCSceneFlags scene_flags = rtcGetSceneFlags(embree_scene);
    scene_flags = scene_flags | RTC_SCENE_FLAG_PREFETCH_USM_SHARED_ON_GPU;
    rtcSetSceneFlags(embree_scene, scene_flags);
    rtcCommitScene(embree_scene);
    /* In case of any errors from Embree, we should stop
     * the execution and propagate the error. */
    RTCError error_code = rtcGetDeviceError(rtc_device);
    if (error_code != RTC_ERROR_NONE) {
      return error_code;
    }
  }
  return RTC_ERROR_NONE;
}
#  endif

void BVHEmbree::add_object(Object *ob, const int i)
{
  Geometry *geom = ob->get_geometry();

  if (geom->is_mesh() || geom->is_volume()) {
    Mesh *mesh = static_cast<Mesh *>(geom);
    if (mesh->num_triangles() > 0) {
      add_triangles(ob, mesh, i);
    }
  }
  else if (geom->is_hair()) {
    Hair *hair = static_cast<Hair *>(geom);
    if (hair->is_traceable()) {
      add_curves(ob, hair, i);
    }
  }
  else if (geom->is_pointcloud()) {
    PointCloud *pointcloud = static_cast<PointCloud *>(geom);
    if (pointcloud->num_points() > 0) {
      if (pointcloud->primitive_type() & PRIMITIVE_POINT) {
        add_points(ob, pointcloud, i);
      }
      else {
        add_gsplats(ob, pointcloud, i);
      }
    }
  }
}

void BVHEmbree::add_instance(Object *ob, const int i, RTCScene target_scene)
{
  BVHEmbree *instance_bvh = static_cast<BVHEmbree *>(ob->get_geometry()->bvh.get());
  assert(instance_bvh != nullptr);

  const size_t num_object_motion_steps = ob->use_motion() ? ob->get_motion().size() : 1;
  const size_t num_motion_steps = min(num_object_motion_steps, (size_t)RTC_MAX_TIME_STEP_COUNT);
  assert(num_object_motion_steps <= RTC_MAX_TIME_STEP_COUNT);

  RTCGeometry geom_id = rtcNewGeometry(rtc_device, RTC_GEOMETRY_TYPE_INSTANCE);
  rtcSetGeometryInstancedScene(geom_id, instance_bvh->scene);
  rtcSetGeometryTimeStepCount(geom_id, num_motion_steps);

  if (ob->use_motion()) {
    array<DecomposedTransform> decomp(ob->get_motion().size());
    transform_motion_decompose(decomp.data(), ob->get_motion().data(), ob->get_motion().size());
    for (size_t step = 0; step < num_motion_steps; ++step) {
      RTCQuaternionDecomposition rtc_decomp;
      rtcInitQuaternionDecomposition(&rtc_decomp);
      rtcQuaternionDecompositionSetQuaternion(
          &rtc_decomp, decomp[step].x.w, decomp[step].x.x, decomp[step].x.y, decomp[step].x.z);
      rtcQuaternionDecompositionSetScale(
          &rtc_decomp, decomp[step].y.w, decomp[step].z.w, decomp[step].w.w);
      rtcQuaternionDecompositionSetTranslation(
          &rtc_decomp, decomp[step].y.x, decomp[step].y.y, decomp[step].y.z);
      rtcQuaternionDecompositionSetSkew(
          &rtc_decomp, decomp[step].z.x, decomp[step].z.y, decomp[step].w.x);
      rtcSetGeometryTransformQuaternion(geom_id, step, &rtc_decomp);
    }
  }
  else {
    rtcSetGeometryTransform(
        geom_id, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, (const float *)&ob->get_tfm());
  }

  rtcSetGeometryUserData(geom_id,
#  if RTC_VERSION >= 40400
                         (void *)rtcGetSceneTraversable(instance_bvh->scene)
#  else
                         (void *)instance_bvh->scene
#  endif
  );

  rtcSetGeometryMask(geom_id, ob->visibility_for_tracing());
  rtcSetGeometryEnableFilterFunctionFromArguments(geom_id, true);

  rtcCommitGeometry(geom_id);
  RTCScene dst_scene = target_scene ? target_scene : scene;
  rtcAttachGeometryByID(dst_scene, geom_id, i * 2);
  if (!target_scene) {
    attached_[i] = 1;
  }
  rtcReleaseGeometry(geom_id);
}

#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
/* Atelier packed instances: one instance-array geometry carries all of a
 * prototype object's N instances (docs/cycles-instancing.md). The transform
 * buffer is allocated and owned by Embree (rtcSetNewGeometryBuffer) and
 * filled from Object::instance_tfm: Embree keeps everything it reads alive
 * under its deferred scene release, and the app crashing on a mid-render
 * pipeline teardown (HdCyclesGeometry::Finalize deleting the prototype
 * object while render workers were still inside the instance-array
 * traversal) proved that a zero-copy shared buffer — freed with the Object
 * — is the one thing outside that guarantee. The geometry id still
 * occupies the prototype's i*2 slot, so kernel_embree_get_hit_object
 * resolves the prototype object index exactly like a regular instance, and
 * the kernel reads the hit's instPrimID for the per-instance identity. */
void BVHEmbree::add_instance_array(Object *ob, const int i)
{
  BVHEmbree *instance_bvh = static_cast<BVHEmbree *>(ob->get_geometry()->bvh.get());
  assert(instance_bvh != nullptr);
  assert(ob->is_packed());

  RTCGeometry geom_id = rtcNewGeometry(rtc_device, RTC_GEOMETRY_TYPE_INSTANCE_ARRAY);
  rtcSetGeometryBuildQuality(geom_id, build_quality);
  rtcSetGeometryInstancedScene(geom_id, instance_bvh->scene);

  /* ccl::Transform is float4 x/y/z/w with the 3x4 matrix in the first three
   * rows — the first 48 bytes are exactly FLOAT3X4_ROW_MAJOR. */
  const size_t num_instances = ob->instance_tfm.size();
  void *const transforms = rtcSetNewGeometryBuffer(geom_id,
                                                   RTC_BUFFER_TYPE_TRANSFORM,
                                                   0,
                                                   RTC_FORMAT_FLOAT3X4_ROW_MAJOR,
                                                   3 * 4 * sizeof(float),
                                                   num_instances);
  if (transforms) {
    /* Atelier patch: tens of millions of instances — parallelize the copy. */
    char *const dst = static_cast<char *>(transforms);
    const Transform *const src = ob->instance_tfm.data();
    parallel_for(blocked_range<size_t>(0, num_instances, 65536),
                 [&](const blocked_range<size_t> &r) {
                   for (size_t inst = r.begin(); inst != r.end(); inst++) {
                     memcpy(dst + inst * 3 * 4 * sizeof(float),
                            &src[inst],
                            3 * 4 * sizeof(float));
                   }
                 });
  }

#  if RTC_VERSION >= 40400
  rtcSetGeometryUserData(geom_id,
                         (void *)rtcGetSceneTraversable(instance_bvh->scene));
#  else
  rtcSetGeometryUserData(geom_id, (void *)instance_bvh->scene);
#  endif

  rtcSetGeometryMask(geom_id, ob->visibility_for_tracing());
  rtcSetGeometryEnableFilterFunctionFromArguments(geom_id, true);

  rtcCommitGeometry(geom_id);
  rtcAttachGeometryByID(scene, geom_id, i * 2);
  attached_[i] = 1;
  packed_instance_counts_[i] = num_instances;
  rtcReleaseGeometry(geom_id);
}
#endif

static void write_instance_quaternion_steps(RTCGeometry geom_id,
                                            const Transform *transforms,
                                            const size_t num_motion_steps)
{
  array<DecomposedTransform> decomp(num_motion_steps);
  transform_motion_decompose(decomp.data(), transforms, num_motion_steps);
  for (size_t step = 0; step < num_motion_steps; ++step) {
    RTCQuaternionDecomposition rtc_decomp;
    rtcInitQuaternionDecomposition(&rtc_decomp);
    rtcQuaternionDecompositionSetQuaternion(
        &rtc_decomp, decomp[step].x.w, decomp[step].x.x, decomp[step].x.y, decomp[step].x.z);
    rtcQuaternionDecompositionSetScale(
        &rtc_decomp, decomp[step].y.w, decomp[step].z.w, decomp[step].w.w);
    rtcQuaternionDecompositionSetTranslation(
        &rtc_decomp, decomp[step].y.x, decomp[step].y.y, decomp[step].y.z);
    rtcQuaternionDecompositionSetSkew(
        &rtc_decomp, decomp[step].z.x, decomp[step].z.y, decomp[step].w.x);
    rtcSetGeometryTransformQuaternion(geom_id, step, &rtc_decomp);
  }
}

static void copy_instance_array_step_slice(char *const dst,
                                           const Transform *const src,
                                           const size_t num_instances,
                                           const size_t num_motion_steps,
                                           const size_t step)
{
  parallel_for(blocked_range<size_t>(0, num_instances, 65536),
               [&](const blocked_range<size_t> &r) {
                 for (size_t inst = r.begin(); inst != r.end(); ++inst) {
                   memcpy(dst + inst * 3 * 4 * sizeof(float),
                          &src[inst * num_motion_steps + step],
                          3 * 4 * sizeof(float));
                 }
               });
}

void BVHEmbree::add_instance_entry(const CompiledInstanceEntry &entry,
                                   const uint32_t local_slot,
                                   const uint32_t geom_id,
                                   RTCScene target_scene,
                                   RTCScene child_scene)
{
  (void)local_slot;
  const size_t src_steps = max<size_t>(1, size_t(entry.num_motion_steps));
  const uint16_t steps = effective_entry_motion_steps(entry);
  const uint8_t is_group = (entry.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) ? 1 : 0;
  const bool should_attach = (entry.instance_count > 0 && entry.visibility != 0 &&
                              child_scene != nullptr);

  entry_ids_.push_back(entry.entry_id);
  entry_counts_.push_back(entry.instance_count);
  entry_motion_steps_.push_back(steps);
  entry_child_scenes_.push_back(child_scene);
  entry_is_group_.push_back(is_group);
  entry_visibility_.push_back(entry.visibility);

  if (!should_attach) {
    entry_geom_ids_.push_back(RTC_INVALID_GEOMETRY_ID);
    entry_is_attached_.push_back(0);
    return;
  }

  const size_t num_instances = size_t(entry.instance_count);
  const size_t expected_transforms = num_instances * src_steps;
  assert(entry.transforms.size() >= expected_transforms);
  if (entry.transforms.size() < expected_transforms) {
    entry_geom_ids_.push_back(RTC_INVALID_GEOMETRY_ID);
    entry_is_attached_.push_back(0);
    return;
  }

  RTCGeometry geom = nullptr;
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
  if (num_instances > 1) {
    geom = rtcNewGeometry(rtc_device, RTC_GEOMETRY_TYPE_INSTANCE_ARRAY);
    rtcSetGeometryBuildQuality(geom, build_quality);
    rtcSetGeometryInstancedScene(geom, child_scene);
    rtcSetGeometryTimeStepCount(geom, steps);

    const Transform *const src = entry.transforms.data();
    for (size_t t = 0; t < size_t(steps); ++t) {
      void *const transforms = rtcSetNewGeometryBuffer(geom,
                                                       RTC_BUFFER_TYPE_TRANSFORM,
                                                       (unsigned int)t,
                                                       RTC_FORMAT_FLOAT3X4_ROW_MAJOR,
                                                       3 * 4 * sizeof(float),
                                                       num_instances);
      if (transforms) {
        copy_instance_array_step_slice(
            static_cast<char *>(transforms), src, num_instances, src_steps, t);
      }
    }
  }
  else
#endif
  {
    geom = rtcNewGeometry(rtc_device, RTC_GEOMETRY_TYPE_INSTANCE);
    rtcSetGeometryInstancedScene(geom, child_scene);
    rtcSetGeometryTimeStepCount(geom, steps);
    if (steps > 1) {
      write_instance_quaternion_steps(geom, entry.transforms.data(), size_t(steps));
    }
    else {
      rtcSetGeometryTransform(
          geom, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, (const float *)&entry.transforms[0]);
    }
  }

  rtcSetGeometryUserData(geom,
#  if RTC_VERSION >= 40400
                         (void *)rtcGetSceneTraversable(child_scene)
#  else
                         (void *)child_scene
#  endif
  );
  rtcSetGeometryMask(geom, entry.visibility);
  rtcSetGeometryEnableFilterFunctionFromArguments(geom, true);

  rtcCommitGeometry(geom);
  rtcAttachGeometryByID(target_scene, geom, geom_id);
  rtcReleaseGeometry(geom);

  entry_geom_ids_.push_back(geom_id);
  entry_is_attached_.push_back(1);
}

void BVHEmbree::update_instance_entry(const CompiledInstanceEntry &entry,
                                      const size_t slot_index,
                                      RTCScene target_scene,
                                      RTCScene child_scene)
{
  if (slot_index >= entry_geom_ids_.size() || !entry_is_attached_[slot_index] ||
      entry_geom_ids_[slot_index] == RTC_INVALID_GEOMETRY_ID)
  {
    return;
  }

  const size_t src_steps = max<size_t>(1, size_t(entry.num_motion_steps));
  const uint16_t steps = effective_entry_motion_steps(entry);
  const uint8_t is_group = (entry.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) ? 1 : 0;
  if (entry_counts_[slot_index] != entry.instance_count ||
      entry_motion_steps_[slot_index] != steps || entry_is_group_[slot_index] != is_group)
  {
    LOG_WARNING << "BVHEmbree::update_instance_entry: entry mismatch at slot " << slot_index
                << " (built count=" << entry_counts_[slot_index]
                << " steps=" << entry_motion_steps_[slot_index]
                << ", current count=" << entry.instance_count << " steps=" << steps
                << "); skipping update.";
    return;
  }

  const size_t num_instances = size_t(entry.instance_count);
  const size_t expected_transforms = num_instances * src_steps;
  assert(entry.transforms.size() >= expected_transforms);
  if (entry.transforms.size() < expected_transforms) {
    return;
  }

  RTCGeometry geom = rtcGetGeometry(target_scene, entry_geom_ids_[slot_index]);
  if (!geom) {
    return;
  }

  if (child_scene != nullptr && child_scene != entry_child_scenes_[slot_index]) {
    rtcSetGeometryInstancedScene(geom, child_scene);
    rtcSetGeometryUserData(geom,
#  if RTC_VERSION >= 40400
                           (void *)rtcGetSceneTraversable(child_scene)
#  else
                           (void *)child_scene
#  endif
    );
    entry_child_scenes_[slot_index] = child_scene;
  }

  if (entry_visibility_[slot_index] != entry.visibility) {
    rtcSetGeometryMask(geom, entry.visibility);
    entry_visibility_[slot_index] = entry.visibility;
  }

#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
  if (num_instances > 1) {
    const Transform *const src = entry.transforms.data();
    for (size_t t = 0; t < size_t(steps); ++t) {
      void *const transforms = rtcGetGeometryBufferData(
          geom, RTC_BUFFER_TYPE_TRANSFORM, (unsigned int)t);
      if (transforms) {
        copy_instance_array_step_slice(
            static_cast<char *>(transforms), src, num_instances, src_steps, t);
        rtcUpdateGeometryBuffer(geom, RTC_BUFFER_TYPE_TRANSFORM, (unsigned int)t);
      }
    }
  }
  else
#endif
  {
    if (steps > 1) {
      write_instance_quaternion_steps(geom, entry.transforms.data(), size_t(steps));
    }
    else {
      rtcSetGeometryTransform(
          geom, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, (const float *)&entry.transforms[0]);
    }
  }

  rtcCommitGeometry(geom);
}

void BVHEmbree::build_group(Progress &progress,
                            Stats *stats,
                            RTCDevice rtc_device_,
                            const CompiledInstanceGroup &group,
                            const bool rtc_device_is_sycl_)
{
  rtc_device = rtc_device_;
  rtc_device_is_sycl = rtc_device_is_sycl_;
  stats_ = stats;
  assert(rtc_device);

  rtcSetDeviceErrorFunction(rtc_device, rtc_error_func, nullptr);
  rtcSetDeviceMemoryMonitorFunction(rtc_device, rtc_memory_monitor_func, stats);

  progress.set_substatus("Building InstanceGroup BVH");

  build_count_++;
  is_instance_group_ = true;
  instance_group_ = &group;
  clear_instance_entry_tracking();

  free_sss_group_scenes();
  if (scene) {
    rtcReleaseScene(scene);
    scene = nullptr;
  }

  const bool dynamic = (params.bvh_type == BVH_TYPE_DYNAMIC);
  const bool compact = params.use_compact_structure;
  scene_is_dynamic_ = dynamic;

  build_quality = dynamic ? RTC_BUILD_QUALITY_LOW :
                            (params.use_spatial_split ? RTC_BUILD_QUALITY_HIGH :
                                                        RTC_BUILD_QUALITY_MEDIUM);
#if defined(RTC_GEOMETRY_INSTANCE_ARRAY)
  /* Preserve Atelier patch 0041 for sub-IASes carrying packed instance arrays. */
  if (dynamic) {
    const char *env = std::getenv("CYCLES_EMBREE_PACKED_MEDIUM");
    const bool allow_medium = !(env && (env[0] == '0' && env[1] == '\0'));
    if (allow_medium) {
      for (const CompiledInstanceEntry &ce : group.entries) {
        if (ce.instance_count > 1 && ce.visibility != 0) {
          build_quality = RTC_BUILD_QUALITY_MEDIUM;
          break;
        }
      }
    }
  }
#endif
  if (build_quality == RTC_BUILD_QUALITY_HIGH && rtc_device_is_sycl) {
    build_quality = RTC_BUILD_QUALITY_MEDIUM;
  }

  scene = rtcNewScene(rtc_device);
  const RTCSceneFlags scene_flags = (dynamic ? RTC_SCENE_FLAG_DYNAMIC : RTC_SCENE_FLAG_NONE) |
                                    (compact ? RTC_SCENE_FLAG_COMPACT : RTC_SCENE_FLAG_NONE) |
                                    RTC_SCENE_FLAG_ROBUST |
                                    RTC_SCENE_FLAG_FILTER_FUNCTION_IN_ARGUMENTS;
  rtcSetSceneFlags(scene, scene_flags);
  rtcSetSceneBuildQuality(scene, build_quality);

  root_entry_geom_id_base_ = 0;
  entry_geom_ids_.reserve(group.entries.size());
  entry_ids_.reserve(group.entries.size());
  entry_counts_.reserve(group.entries.size());
  entry_motion_steps_.reserve(group.entries.size());
  entry_child_scenes_.reserve(group.entries.size());
  entry_is_group_.reserve(group.entries.size());
  entry_is_attached_.reserve(group.entries.size());
  entry_visibility_.reserve(group.entries.size());

  if (group.level_depth > RTC_MAX_INSTANCE_LEVEL_COUNT) {
    LOG_ERROR << "BVHEmbree::build_group: CompiledInstanceGroup level_depth ("
              << int(group.level_depth) << ") exceeds RTC_MAX_INSTANCE_LEVEL_COUNT ("
              << RTC_MAX_INSTANCE_LEVEL_COUNT << "); committing empty scene.";
    rtcCommitScene(scene);
    return;
  }

  for (size_t i = 0; i < group.entries.size(); ++i) {
    const CompiledInstanceEntry &ce = group.entries[i];
    add_instance_entry(
        ce, uint32_t(i), uint32_t(i * 2), scene, resolve_entry_child_scene(ce));
    if (progress.get_cancel()) {
      return;
    }
  }

  rtcCommitScene(scene);
}

void BVHEmbree::refit_group(Progress &progress, const CompiledInstanceGroup &group)
{
  if (!scene_is_dynamic_ || !scene) {
    build_group(progress, stats_, rtc_device, group, rtc_device_is_sycl);
    return;
  }

  progress.set_substatus("Refitting InstanceGroup BVH nodes");
  refit_count_++;
  instance_group_ = &group;

  if (entry_geom_ids_.size() != group.entries.size()) {
    return;
  }

  for (size_t i = 0; i < group.entries.size(); ++i) {
    const CompiledInstanceEntry &ce = group.entries[i];
    update_instance_entry(ce, i, scene, resolve_entry_child_scene(ce));
  }

  rtcCommitScene(scene);
}

void BVHEmbree::add_triangles(const Object *ob,
                              const Mesh *mesh,
                              const int i,
                              RTCScene target_scene)
{
  const Attribute *attr_P = nullptr;
  size_t num_motion_steps = 1;
  if (mesh->has_motion_blur()) {
    attr_P = mesh->attributes.find(ATTR_STD_POSITION);
    if (attr_P->has_motion()) {
      num_motion_steps = mesh->get_motion_steps();
    }
  }

  assert(num_motion_steps <= RTC_MAX_TIME_STEP_COUNT);
  num_motion_steps = min(num_motion_steps, (size_t)RTC_MAX_TIME_STEP_COUNT);

  const size_t num_triangles = mesh->num_triangles();

  RTCGeometry geom_id = rtcNewGeometry(rtc_device, RTC_GEOMETRY_TYPE_TRIANGLE);
  rtcSetGeometryBuildQuality(geom_id, build_quality);
  rtcSetGeometryTimeStepCount(geom_id, num_motion_steps);

  const int *triangles = mesh->get_triangles().data();
  if (!rtc_device_is_sycl) {
    rtcSetSharedGeometryBuffer(geom_id,
                               RTC_BUFFER_TYPE_INDEX,
                               0,
                               RTC_FORMAT_UINT3,
                               triangles,
                               0,
                               sizeof(int) * 3,
                               num_triangles);
  }
  else {
    /* NOTE(sirgienko): If the Embree device is a SYCL device, then Embree execution will
     * happen on GPU, and we cannot use standard host pointers at this point. So instead
     * of making a shared geometry buffer - a new Embree buffer will be created and data
     * will be copied. */
    int *triangles_buffer = nullptr;
#  if RTC_VERSION >= 40400
    rtcSetNewGeometryBufferHostDevice(
#  else
    triangles_buffer = (int *)rtcSetNewGeometryBuffer(
#  endif
        geom_id,
        RTC_BUFFER_TYPE_INDEX,
        0,
        RTC_FORMAT_UINT3,
        sizeof(int) * 3,
        num_triangles
#  if RTC_VERSION >= 40400
        ,
        (void **)(&triangles_buffer),
        nullptr
#  endif
    );
    assert(triangles_buffer);
    if (triangles_buffer) {
      static_assert(sizeof(int) == sizeof(uint));
      std::memcpy(triangles_buffer, triangles, sizeof(int) * 3 * (num_triangles));
    }
  }
  set_tri_vertex_buffer(geom_id, mesh, false);

  rtcSetGeometryMask(geom_id, ob->visibility_for_tracing());
  rtcSetGeometryEnableFilterFunctionFromArguments(geom_id, true);

  rtcCommitGeometry(geom_id);
  RTCScene dst_scene = target_scene ? target_scene : scene;
  rtcAttachGeometryByID(dst_scene, geom_id, i * 2);
  if (!target_scene) {
    attached_[i] = 1;
  }
  rtcReleaseGeometry(geom_id);
}

void BVHEmbree::set_tri_vertex_buffer(RTCGeometry geom_id, const Mesh *mesh, const bool update)
{
  const Attribute *attr_P = mesh->attributes.find(ATTR_STD_POSITION);
  size_t num_motion_steps = 1;
  if (mesh->has_motion_blur() && attr_P->has_motion()) {
    num_motion_steps = mesh->get_motion_steps();
    if (num_motion_steps > RTC_MAX_TIME_STEP_COUNT) {
      assert(0);
      num_motion_steps = RTC_MAX_TIME_STEP_COUNT;
    }
  }
  const size_t num_verts = mesh->num_verts();

  for (int t = 0; t < num_motion_steps; ++t) {
    const packed_float3 *verts = attr_P->data_at_time_step<packed_float3>(t, num_motion_steps);

    if (update) {
      rtcUpdateGeometryBuffer(geom_id, RTC_BUFFER_TYPE_VERTEX, t);
    }
    else {
      if (!rtc_device_is_sycl) {
        rtcSetSharedGeometryBuffer(geom_id,
                                   RTC_BUFFER_TYPE_VERTEX,
                                   t,
                                   RTC_FORMAT_FLOAT3,
                                   verts,
                                   0,
                                   sizeof(packed_float3),
                                   num_verts);
      }
      else {
        /* NOTE(sirgienko): If the Embree device is a SYCL device, then Embree execution will
         * happen on GPU, and we cannot use standard host pointers at this point. So instead
         * of making a shared geometry buffer - a new Embree buffer will be created and data
         * will be copied. */
        /* As float3 is packed on GPU side, we map it to packed_float3. */
        /* There is no need for additional padding in rtcSetNewGeometryBuffer since Embree 3.6:
         * "Fixed automatic vertex buffer padding when using rtcSetNewGeometry API function". */
        packed_float3 *verts_buffer = nullptr;
#  if RTC_VERSION >= 40400
        rtcSetNewGeometryBufferHostDevice(
#  else
        verts_buffer = (packed_float3 *)rtcSetNewGeometryBuffer(
#  endif
            geom_id,
            RTC_BUFFER_TYPE_VERTEX,
            t,
            RTC_FORMAT_FLOAT3,
            sizeof(packed_float3),
            num_verts
#  if RTC_VERSION >= 40400
            ,
            (void **)(&verts_buffer),
            nullptr
#  endif
        );
        assert(verts_buffer);
        if (verts_buffer) {
          for (size_t i = (size_t)0; i < num_verts; ++i) {
            verts_buffer[i].x = verts[i].x;
            verts_buffer[i].y = verts[i].y;
            verts_buffer[i].z = verts[i].z;
          }
        }
      }
    }
  }
}

/**
 * Packs the hair motion curve data control variables (CVs) into float4s as [x y z radius]
 */
template<typename T>
void pack_motion_verts(const size_t num_curves,
                       const Hair *hair,
                       const T *verts,
                       const float *curve_radius,
                       float4 *rtc_verts,
                       CurveShapeType curve_shape)
{
  for (size_t j = 0; j < num_curves; ++j) {
    const Hair::Curve c = hair->get_curve(j);
    int fk = c.first_key;

    if (curve_shape == CURVE_THICK_LINEAR) {
      for (int k = 0; k < c.num_keys; ++k, ++fk) {
        rtc_verts[k].x = verts[fk].x;
        rtc_verts[k].y = verts[fk].y;
        rtc_verts[k].z = verts[fk].z;
        rtc_verts[k].w = curve_radius[fk];
      }
      rtc_verts += c.num_keys;
    }
    else {
      for (int k = 1; k < c.num_keys + 1; ++k, ++fk) {
        rtc_verts[k].x = verts[fk].x;
        rtc_verts[k].y = verts[fk].y;
        rtc_verts[k].z = verts[fk].z;
        rtc_verts[k].w = curve_radius[fk];
      }
      /* Duplicate Embree's Catmull-Rom spline CVs at the start and end of each curve. */
      rtc_verts[0] = rtc_verts[1];
      rtc_verts[c.num_keys + 1] = rtc_verts[c.num_keys];
      rtc_verts += c.num_keys + 2;
    }
  }
}

void BVHEmbree::set_curve_vertex_buffer(RTCGeometry geom_id, const Hair *hair, const bool update)
{
  const Attribute *attr_P = hair->attributes.find(ATTR_STD_POSITION);
  const Attribute *attr_R = hair->attributes.find(ATTR_STD_RADIUS);
  size_t num_motion_steps = 1;
  if (hair->has_motion_blur() && attr_P->has_motion()) {
    num_motion_steps = hair->get_motion_steps();
  }

  const size_t num_curves = hair->num_curves();
  size_t num_keys = 0;
  for (size_t j = 0; j < num_curves; ++j) {
    const Hair::Curve c = hair->get_curve(j);
    num_keys += c.num_keys;
  }

  /* Catmull-Rom splines need extra CVs at the beginning and end of each curve. */
  size_t num_keys_embree = num_keys;
  num_keys_embree += num_curves * 2;

  /* Copy the CV data to Embree */
  for (int t = 0; t < num_motion_steps; ++t) {
    float4 *rtc_verts = nullptr;
    if (update) {
      rtc_verts = (float4 *)rtcGetGeometryBufferData(geom_id, RTC_BUFFER_TYPE_VERTEX, t);
    }
    else {
#  if RTC_VERSION >= 40400
      rtcSetNewGeometryBufferHostDevice(
#  else
      rtc_verts = (float4 *)rtcSetNewGeometryBuffer(
#  endif
          geom_id,
          RTC_BUFFER_TYPE_VERTEX,
          t,
          RTC_FORMAT_FLOAT4,
          sizeof(float) * 4,
          num_keys_embree
#  if RTC_VERSION >= 40400
          ,
          (void **)(&rtc_verts),
          nullptr
#  endif
      );
    }

    assert(rtc_verts);
    if (rtc_verts) {
      const size_t num_curves = hair->num_curves();
      pack_motion_verts<packed_float3>(
          num_curves,
          hair,
          attr_P->data_at_time_step<packed_float3>(t, num_motion_steps),
          attr_R->data_at_time_step<float>(t, num_motion_steps),
          rtc_verts,
          hair->curve_shape);
    }

    if (update) {
      rtcUpdateGeometryBuffer(geom_id, RTC_BUFFER_TYPE_VERTEX, t);
    }
  }
}

void BVHEmbree::set_point_vertex_buffer(RTCGeometry geom_id,
                                        const PointCloud *pointcloud,
                                        const bool update)
{
  const Attribute *attr_P = pointcloud->attributes.find(ATTR_STD_POSITION);
  const Attribute *attr_R = pointcloud->attributes.find(ATTR_STD_RADIUS);
  size_t num_motion_steps = 1;
  if (pointcloud->has_motion_blur() && attr_P->has_motion()) {
    num_motion_steps = pointcloud->get_motion_steps();
  }

  const size_t num_points = pointcloud->num_points();

  /* Copy the point data to Embree. */
  for (int t = 0; t < num_motion_steps; ++t) {

    float4 *rtc_verts = nullptr;
    if (update) {
      rtc_verts = (float4 *)rtcGetGeometryBufferData(geom_id, RTC_BUFFER_TYPE_VERTEX, t);
    }
    else {
#  if RTC_VERSION >= 40400
      rtcSetNewGeometryBufferHostDevice(
#  else
      rtc_verts = (float4 *)rtcSetNewGeometryBuffer(
#  endif
          geom_id,
          RTC_BUFFER_TYPE_VERTEX,
          t,
          RTC_FORMAT_FLOAT4,
          sizeof(float) * 4,
          num_points
#  if RTC_VERSION >= 40400
          ,
          (void **)(&rtc_verts),
          nullptr
#  endif
      );
    }

    assert(rtc_verts);
    if (rtc_verts) {
      const packed_float3 *verts = attr_P->data_at_time_step<packed_float3>(t, num_motion_steps);
      const float *radius = attr_R->data_at_time_step<float>(t, num_motion_steps);
      for (size_t j = 0; j < num_points; ++j) {
        rtc_verts[j] = make_float4(float3(verts[j]), radius[j]);
      }
    }

    if (update) {
      rtcUpdateGeometryBuffer(geom_id, RTC_BUFFER_TYPE_VERTEX, t);
    }
  }
}

void BVHEmbree::add_points(const Object *ob, const PointCloud *pointcloud, const int i)
{
  assert(pointcloud->primitive_type() & PRIMITIVE_POINT);

  size_t num_motion_steps = 1;
  if (pointcloud->has_motion_blur()) {
    const Attribute *attr_P = pointcloud->attributes.find(ATTR_STD_POSITION);
    if (attr_P->has_motion()) {
      num_motion_steps = pointcloud->get_motion_steps();
    }
  }

  const enum RTCGeometryType type = RTC_GEOMETRY_TYPE_SPHERE_POINT;

  RTCGeometry geom_id = rtcNewGeometry(rtc_device, type);

  rtcSetGeometryBuildQuality(geom_id, build_quality);
  rtcSetGeometryTimeStepCount(geom_id, num_motion_steps);

  set_point_vertex_buffer(geom_id, pointcloud, false);

  rtcSetGeometryMask(geom_id, ob->visibility_for_tracing());
  rtcSetGeometryEnableFilterFunctionFromArguments(geom_id, true);

  rtcCommitGeometry(geom_id);
  rtcAttachGeometryByID(scene, geom_id, i * 2);
  attached_[i] = 1;
  rtcReleaseGeometry(geom_id);
}

static void gsplat_bounds_func(const RTCBoundsFunctionArguments *args)
{
  const auto *pointcloud = reinterpret_cast<const PointCloud *>(args->geometryUserPtr);

  /* TODO(sergey): Somehow avoid attribute lookup on every gsplat. */
  const Attribute *attr_P = pointcloud->attributes.find(ATTR_STD_POSITION);
  const Attribute *attr_R = pointcloud->attributes.find(ATTR_STD_RADIUS);

  size_t num_motion_steps = 1;
  if (pointcloud->has_motion_blur()) {
    if (attr_P->has_motion()) {
      num_motion_steps = pointcloud->get_motion_steps();
    }
  }

  const packed_float3 point = attr_P->data_at_time_step<packed_float3>(
      args->timeStep, num_motion_steps)[args->primID];
  const float radius = attr_R->data_at_time_step<float>(args->timeStep,
                                                        num_motion_steps)[args->primID];

  RTCBounds *bounds_o = args->bounds_o;
  bounds_o->lower_x = point.x - radius;
  bounds_o->lower_y = point.y - radius;
  bounds_o->lower_z = point.z - radius;
  bounds_o->upper_x = point.x + radius;
  bounds_o->upper_y = point.y + radius;
  bounds_o->upper_z = point.z + radius;
}

void BVHEmbree::add_gsplats(const Object *ob, const PointCloud *pointcloud, const int i)
{
  assert(pointcloud->primitive_type() & PRIMITIVE_GSPLAT);

  size_t num_motion_steps = 1;
  if (pointcloud->has_motion_blur()) {
    const Attribute *attr_P = pointcloud->attributes.find(ATTR_STD_POSITION);
    if (attr_P->has_motion()) {
      num_motion_steps = pointcloud->get_motion_steps();
    }
  }

  RTCGeometry geom_id = rtcNewGeometry(rtc_device, RTC_GEOMETRY_TYPE_USER);

  rtcSetGeometryBuildQuality(geom_id, build_quality);

  rtcSetGeometryUserData(geom_id, const_cast<PointCloud *>(pointcloud));
  rtcSetGeometryMask(geom_id, ob->visibility_for_tracing());

  rtcSetGeometryUserPrimitiveCount(geom_id, pointcloud->num_points());
  rtcSetGeometryTimeStepCount(geom_id, num_motion_steps);
  rtcSetGeometryBoundsFunction(geom_id, gsplat_bounds_func, nullptr);

  rtcCommitGeometry(geom_id);
  rtcAttachGeometryByID(scene, geom_id, i * 2);
  rtcReleaseGeometry(geom_id);
}

void BVHEmbree::add_curves(const Object *ob, const Hair *hair, const int i)
{
  const Attribute *attr_P = hair->attributes.find(ATTR_STD_POSITION);
  size_t num_motion_steps = 1;
  if (hair->has_motion_blur() && attr_P->has_motion()) {
    num_motion_steps = hair->get_motion_steps();
  }

  assert(num_motion_steps <= RTC_MAX_TIME_STEP_COUNT);
  num_motion_steps = min(num_motion_steps, (size_t)RTC_MAX_TIME_STEP_COUNT);

  const size_t num_curves = hair->num_curves();
  size_t num_segments = 0;
  for (size_t j = 0; j < num_curves; ++j) {
    const Hair::Curve c = hair->get_curve(j);
    assert(c.num_segments() > 0);
    num_segments += c.num_segments();
  }

  const enum RTCGeometryType type = (hair->curve_shape == CURVE_THICK_LINEAR ?
                                         RTC_GEOMETRY_TYPE_ROUND_LINEAR_CURVE :
                                     hair->curve_shape == CURVE_RIBBON ?
                                         RTC_GEOMETRY_TYPE_FLAT_CATMULL_ROM_CURVE :
                                         RTC_GEOMETRY_TYPE_ROUND_CATMULL_ROM_CURVE);

  RTCGeometry geom_id = rtcNewGeometry(rtc_device, type);
  rtcSetGeometryTessellationRate(geom_id, params.curve_subdivisions + 1);
  unsigned *rtc_indices = nullptr;
#  if RTC_VERSION >= 40400
  rtcSetNewGeometryBufferHostDevice(
#  else
  rtc_indices = (unsigned *)rtcSetNewGeometryBuffer(
#  endif
      geom_id,
      RTC_BUFFER_TYPE_INDEX,
      0,
      RTC_FORMAT_UINT,
      sizeof(int),
      num_segments
#  if RTC_VERSION >= 40400
      ,
      (void **)(&rtc_indices),
      nullptr
#  endif
  );

  size_t rtc_index = 0;
  for (size_t j = 0; j < num_curves; ++j) {
    const Hair::Curve c = hair->get_curve(j);
    for (size_t k = 0; k < c.num_segments(); ++k) {
      rtc_indices[rtc_index] = c.first_key + k;
      if (hair->curve_shape != CURVE_THICK_LINEAR) {
        /* Room for extra CVs at Catmull-Rom splines. */
        rtc_indices[rtc_index] += j * 2;
      }

      ++rtc_index;
    }
  }

  rtcSetGeometryBuildQuality(geom_id, build_quality);
  rtcSetGeometryTimeStepCount(geom_id, num_motion_steps);

  set_curve_vertex_buffer(geom_id, hair, false);

  rtcSetGeometryMask(geom_id, ob->visibility_for_tracing());
  rtcSetGeometryEnableFilterFunctionFromArguments(geom_id, true);

  rtcCommitGeometry(geom_id);
  rtcAttachGeometryByID(scene, geom_id, i * 2 + 1);
  attached_[i] = 1;
  rtcReleaseGeometry(geom_id);
}

void BVHEmbree::refit(Progress &progress)
{
  if (!scene_is_dynamic_) {
    /* First deformation on a static BLAS (patch 0044): promote to dynamic
     * and rebuild cleanly so Embree never refits a static scene, and
     * subsequent animation frames refit in place. */
    blas_has_deformed_ = true;
    build(progress, stats_, rtc_device, rtc_device_is_sycl);
    return;
  }

  progress.set_substatus("Refitting BVH nodes");
  refit_count_++;

  /* Atelier patch: refit may only touch slots build actually attached.
   * Re-testing the object here cannot work: the cull predicate is evaluated
   * against the state at build time, and an object that was untraceable then
   * (zero-size bounds) is traceable now — which is precisely the update that
   * asks for a refit. attached_ is the record of what exists; a slot that is
   * not in it has no geometry to update. */
  if (attached_.size() != objects.size() ||
      (params.top_level && packed_instance_counts_.size() != objects.size()))
  {
    return;
  }

  /* Update all vertex buffers, then tell Embree to rebuild/-fit the BVHs. */
  unsigned geom_id = 0;
  for (size_t i = 0; i < objects.size(); i++) {
    Object *ob = objects[i];
    if (!attached_[i]) {
      geom_id += 2;
      continue;
    }
    /* Atelier patch: at the top level, instanced objects carry their
     * transform on the instance (or instance-array) geometry — a
     * transform-only refit updates those in place instead of rebuilding
     * the whole scene over every instance (docs/cycles-instancing.md §7). */
    if (params.top_level && ob->get_geometry()->is_instanced() && !ob->use_motion()) {
      RTCGeometry geom = rtcGetGeometry(scene, geom_id);
      if (geom) {
        if (ob->is_packed()) {
          const size_t num_instances = ob->instance_tfm.size();
          if (packed_instance_counts_[i] != num_instances) {
            /* Refit cannot resize an Embree RTC_GEOMETRY_TYPE_INSTANCE_ARRAY
             * transform buffer in place. Callers must gate refit on
             * attach_set_matches() and rebuild when packed count changes. */
            LOG_WARNING << "BVHEmbree::refit: packed instance count mismatch at slot " << i
                        << " (built " << packed_instance_counts_[i] << ", current "
                        << num_instances << "); skipping transform copy.";
            geom_id += 2;
            continue;
          }
          void *const transforms = rtcGetGeometryBufferData(
              geom, RTC_BUFFER_TYPE_TRANSFORM, 0);
          if (transforms) {
            char *const dst = static_cast<char *>(transforms);
            const Transform *const src = ob->instance_tfm.data();
            parallel_for(blocked_range<size_t>(0, num_instances, 65536),
                         [&](const blocked_range<size_t> &r) {
                           for (size_t inst = r.begin(); inst != r.end(); inst++) {
                             memcpy(dst + inst * 3 * 4 * sizeof(float),
                                    &src[inst],
                                    3 * 4 * sizeof(float));
                           }
                         });
          }
        }
        else {
          if (packed_instance_counts_[i] != 0) {
            LOG_WARNING << "BVHEmbree::refit: object slot " << i
                        << " transitioned from packed (" << packed_instance_counts_[i]
                        << ") to unpacked; skipping transform update.";
            geom_id += 2;
            continue;
          }
          rtcSetGeometryTransform(
              geom, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, (const float *)&ob->get_tfm());
        }
        rtcCommitGeometry(geom);
      }
    }
    else if (!params.top_level || !ob->get_geometry()->is_instanced()) {
      Geometry *geom = ob->get_geometry();

      if (geom->is_mesh() || geom->is_volume()) {
        Mesh *mesh = static_cast<Mesh *>(geom);
        if (mesh->num_triangles() > 0) {
          RTCGeometry geom = rtcGetGeometry(scene, geom_id);
          set_tri_vertex_buffer(geom, mesh, true);
          rtcCommitGeometry(geom);
        }
      }
      else if (geom->is_hair()) {
        Hair *hair = static_cast<Hair *>(geom);
        if (hair->is_traceable()) {
          RTCGeometry geom = rtcGetGeometry(scene, geom_id + 1);
          set_curve_vertex_buffer(geom, hair, true);
          rtcCommitGeometry(geom);
        }
      }
      else if (geom->is_pointcloud()) {
        const PointCloud *pointcloud = static_cast<const PointCloud *>(geom);
        if (pointcloud->num_points() > 0) {
          RTCGeometry geom = rtcGetGeometry(scene, geom_id);
          if (pointcloud->primitive_type() & PRIMITIVE_POINT) {
            set_point_vertex_buffer(geom, pointcloud, true);
          }
          else {
            assert(pointcloud->primitive_type() & PRIMITIVE_GSPLAT);
            rtcSetGeometryUserData(geom, const_cast<PointCloud *>(pointcloud));
            rtcSetGeometryUserPrimitiveCount(geom, pointcloud->num_points());
            rtcSetGeometryBoundsFunction(geom, gsplat_bounds_func, nullptr);
          }
          rtcCommitGeometry(geom);
        }
      }
    }
    geom_id += 2;
  }

  if (params.top_level && instance_plan_ != nullptr && instance_plan_->total_entry_count > 0 &&
      root_entry_structure_matches(*instance_plan_))
  {
    size_t slot = 0;
    for (const CompiledInstanceGroup &cg : instance_plan_->groups) {
      if (!cg.is_root_attached) {
        continue;
      }
      for (const CompiledInstanceEntry &ce : cg.entries) {
        update_instance_entry(ce, slot, scene, resolve_entry_child_scene(ce));
        slot++;
      }
    }
    rebuild_multilevel_lookup(*instance_plan_);
  }

  rtcCommitScene(scene);

  if (params.top_level && !sss_group_scenes.empty()) {
    for (size_t g = 0; g < sss_group_scenes.size(); ++g) {
      RTCScene gscene = sss_group_scenes[g];
      if (!gscene) {
        continue;
      }
      for (size_t i = 0; i < objects.size(); ++i) {
        Object *ob = objects[i];
        if (!attached_[i] || ob->sss_group_index != uint16_t(g + 1) || ob->is_packed()) {
          continue;
        }
        RTCGeometry geom = rtcGetGeometry(gscene, (unsigned)(i * 2));
        if (!geom) {
          continue;
        }
        if (ob->get_geometry()->is_instanced() && !ob->use_motion()) {
          rtcSetGeometryTransform(
              geom, 0, RTC_FORMAT_FLOAT3X4_ROW_MAJOR, (const float *)&ob->get_tfm());
          rtcCommitGeometry(geom);
        }
        else if (!ob->get_geometry()->is_instanced() && ob->get_geometry()->is_mesh()) {
          set_tri_vertex_buffer(geom, static_cast<const Mesh *>(ob->get_geometry()), true);
          rtcCommitGeometry(geom);
        }
      }
      rtcCommitScene(gscene);
#  if RTC_VERSION >= 40400
      sss_group_traversables[g] = rtcGetSceneTraversable(gscene);
#  else
      sss_group_traversables[g] = gscene;
#  endif
    }
  }
}

CCL_NAMESPACE_END

#endif /* WITH_EMBREE */
