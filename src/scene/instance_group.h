/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "graph/node.h"
#include "kernel/types.h"
#include "scene/attribute.h"

#include "util/array.h"
#include "util/boundbox.h"
#include "util/transform.h"
#include "util/types.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class BVH;
class InstanceGroup;
class Scene;
class Shader;

static constexpr int MAX_INSTANCE_LEVELS = 4;

enum InstanceGroupUpdateFlags : uint32_t {
  INSTANCE_GROUP_UPDATE_NONE = 0u,
  TRANSFORMS_MODIFIED = (1u << 0),
  TOPOLOGY_MODIFIED = (1u << 1),
  ATTRIBUTES_MODIFIED = (1u << 2),
  OVERRIDES_MODIFIED = (1u << 3),
  INSTANCE_GROUP_UPDATE_ALL = TRANSFORMS_MODIFIED | TOPOLOGY_MODIFIED | ATTRIBUTES_MODIFIED |
                              OVERRIDES_MODIFIED,
};

struct InstanceEntry {
  enum ChildType : uint8_t {
    CHILD_OBJECT = 0,         /* References a leaf Object* (whose Geometry owns a BLAS). */
    CHILD_INSTANCE_GROUP = 1, /* References a child InstanceGroup* (which owns a sub-IAS). */
  };

  ChildType child_type = CHILD_OBJECT;
  Node *child = nullptr; /* Object* or InstanceGroup* */

  /* Transforms:
   * - Static: 1 transform (single instance) or N transforms (packed instance array).
   * - Motion: num_motion_steps > 1 -> flat array of (count * num_motion_steps) Transforms,
   *           stored instance-major: [inst * num_motion_steps + step], uniformly spaced
   *           across the scene shutter interval [shutter_open, shutter_close]. */
  array<Transform> transforms;
  uint16_t num_motion_steps = 1;

  /* Optional per-entry or per-instance material overrides (nullptr = inherit / no override): */
  Shader *group_shader_override = nullptr;
  array<Shader *> instance_shader_overrides; /* size 0 or N */
  uint8_t shader_override_strength = 0;      /* 0 = weakerThanDescendants,
                                              * 1 = strongerThanDescendants */

  /* Visibility & picking: */
  uint visibility = PATH_RAY_VISIBILITY_ALL;
  array<uint> instance_visibility; /* size 0 or N (optional per-instance mask) */
  int pass_id = 0;                 /* 0 = inherit from child/leaf */

  /* Per-level light / shadow linking overrides: */
  uint receiver_light_set = 0;
  uint blocker_shadow_set = 0;
  bool has_receiver_light_set_override = false;
  bool has_blocker_shadow_set_override = false;

  /* Per-level USD primvars (AttributeSet with ATTR_ELEMENT_OBJECT for constant
   * group primvars and ATTR_ELEMENT_INSTANCE_ARRAY for length-N per-instance primvars). */
  AttributeSet attributes{nullptr, ATTR_PRIM_GEOMETRY};

  InstanceEntry() = default;
  InstanceEntry(InstanceEntry &&) = default;
  InstanceEntry(const InstanceEntry &) = delete;
  InstanceEntry &operator=(const InstanceEntry &) = delete;
  InstanceEntry &operator=(InstanceEntry &&) = delete;

  uint16_t effective_motion_steps() const
  {
    return (num_motion_steps > 1) ? num_motion_steps : uint16_t(1);
  }

  size_t instance_count() const
  {
    return transforms.size() / size_t(effective_motion_steps());
  }

  uint effective_visibility(const size_t index) const
  {
    return (index < instance_visibility.size()) ? (visibility & instance_visibility[index]) :
                                                  visibility;
  }

  Shader *effective_shader_override(const size_t index) const
  {
    if (index < instance_shader_overrides.size() && instance_shader_overrides[index] != nullptr) {
      return instance_shader_overrides[index];
    }
    return group_shader_override;
  }
};

class InstanceGroup : public Node {
 public:
  NODE_DECLARE

  vector<InstanceEntry> entries;
  unique_ptr<BVH> bvh; /* Backend-specific sub-IAS (Embree RTCScene, BVHMetal, OptiX, HIPRT). */
  BoundBox bounds = BoundBox::empty; /* Computed bottom-up from children. */
  int index = -1;                    /* Assigned during device update. */
  uint8_t depth = 0;                 /* Max nesting depth below this group (0 = leaves only). */
  bool is_root_attached = false;

  /* Granular dirty tracking for partial viewport refits. */
  uint32_t update_flags = INSTANCE_GROUP_UPDATE_NONE;

  InstanceGroup();
  ~InstanceGroup() override;

  void tag_update(Scene *scene, uint32_t flags);
};

struct InstanceCompilePolicy {
  int max_depth = MAX_INSTANCE_LEVELS;
  size_t min_fanout = 1;
  size_t min_parent_uses = 1;
  bool enable_multilevel = true;
};

struct CompiledInstanceEntry {
  /* Deterministic global index across CompiledInstancePlan (0, 1, 2, ...).
   * Maps 1:1 to DeviceScene::instance_entries[] (KernelInstanceEntry). */
  uint32_t entry_id = 0;

  /* Starting instance descriptor index inside the owning CompiledInstanceGroup's IAS. */
  uint32_t ias_instance_base = 0;

  InstanceEntry::ChildType child_type = InstanceEntry::CHILD_OBJECT;
  Node *child = nullptr; /* Object* (CHILD_OBJECT) or InstanceGroup* (CHILD_INSTANCE_GROUP). */
  int compiled_child_group_index = -1; /* Index into CompiledInstancePlan::groups. */

  /* Provenance back to authored DAG node/entry for attributes and dirty-flag mapping:
   * - source_group / source_entry_index identify the leaf-most authored InstanceEntry
   *   (the direct entry when is_flattened == false, or the innermost CHILD_OBJECT entry
   *   when is_flattened == true).
   * - source_instance_indices maps compiled instance i (0..instance_count-1) back to
   *   its original instance index in source_group->entries[source_entry_index]. Empty
   *   when the mapping is uncompacted 1:1 identity (i -> i); populated with length
   *   instance_count whenever visibility compaction or flattening makes it non-identity.
   * - source_groups is the unique deterministic list of all authored InstanceGroup*
   *   nodes whose entries/transforms contributed to this entry (including the owning
   *   parent group and any flattened intermediates), so dirty-flag checks never miss
   *   mutations to flattened intermediate groups. */
  const InstanceGroup *source_group = nullptr;
  int source_entry_index = -1;
  bool is_flattened = false;
  array<uint32_t> source_instance_indices; /* size 0 (identity) or instance_count */
  vector<const InstanceGroup *> source_groups;

  /* Compacted active transforms (instance-major: [inst * num_motion_steps + step]). */
  array<Transform> transforms;
  uint16_t num_motion_steps = 1;
  uint32_t instance_count = 0;

  /* Material overrides (nullptr = inherit / no override). */
  Shader *group_shader_override = nullptr;
  array<Shader *> instance_shader_overrides; /* size 0 or instance_count */
  uint8_t shader_override_strength = 0;

  /* Effective visibility (instance_visibility empty if all active instances match visibility). */
  uint visibility = PATH_RAY_VISIBILITY_ALL;
  array<uint> instance_visibility; /* size 0 or instance_count */
  int pass_id = 0;

  /* Light / shadow linking overrides. */
  uint receiver_light_set = 0;
  uint blocker_shadow_set = 0;
  bool has_receiver_light_set_override = false;
  bool has_blocker_shadow_set_override = false;

  CompiledInstanceEntry() = default;
  CompiledInstanceEntry(CompiledInstanceEntry &&) = default;
  CompiledInstanceEntry &operator=(CompiledInstanceEntry &&other) noexcept
  {
    if (this != &other) {
      entry_id = other.entry_id;
      ias_instance_base = other.ias_instance_base;
      child_type = other.child_type;
      child = other.child;
      compiled_child_group_index = other.compiled_child_group_index;
      source_group = other.source_group;
      source_entry_index = other.source_entry_index;
      is_flattened = other.is_flattened;
      source_instance_indices.steal_data(other.source_instance_indices);
      source_groups = std::move(other.source_groups);
      transforms.steal_data(other.transforms);
      num_motion_steps = other.num_motion_steps;
      instance_count = other.instance_count;
      group_shader_override = other.group_shader_override;
      instance_shader_overrides.steal_data(other.instance_shader_overrides);
      shader_override_strength = other.shader_override_strength;
      visibility = other.visibility;
      instance_visibility.steal_data(other.instance_visibility);
      pass_id = other.pass_id;
      receiver_light_set = other.receiver_light_set;
      blocker_shadow_set = other.blocker_shadow_set;
      has_receiver_light_set_override = other.has_receiver_light_set_override;
      has_blocker_shadow_set_override = other.has_blocker_shadow_set_override;
    }
    return *this;
  }
  CompiledInstanceEntry(const CompiledInstanceEntry &) = delete;
  CompiledInstanceEntry &operator=(const CompiledInstanceEntry &) = delete;

  uint32_t source_instance_index(const uint32_t i) const
  {
    return (i < source_instance_indices.size()) ? source_instance_indices[i] : i;
  }
};

struct CompiledInstanceGroup {
  InstanceGroup *source = nullptr;
  int group_index = -1;
  uint8_t level_depth = 0; /* 0 = empty, 1 = leaves only, 2 = group of leaves-only, ... */
  bool is_root_attached = false;
  BoundBox bounds = BoundBox::empty;

  /* Unique deterministic list of all authored InstanceGroup* nodes whose entries
   * contributed to this compiled group (always starts with `source`, plus any
   * flattened intermediate or leaf-most groups). */
  vector<const InstanceGroup *> source_groups;

  vector<CompiledInstanceEntry> entries;
  uint32_t total_ias_instances = 0;
  size_t active_leaf_instances = 0;
  bool has_motion = false;
  bool has_overrides = false;
};

struct CompiledInstancePlan {
  vector<InstanceGroup *> topo_order;
  vector<CompiledInstanceGroup> groups;
  uint32_t total_entry_count = 0;
  uint8_t max_depth = 0;
  bool has_multilevel = false;
  bool has_multilevel_motion = false;
  bool has_overrides = false;
  bool has_shadow_linking_overrides = false;
};

/* Non-destructive DAG validator & compiler:
 * - Validates acyclicity via DFS (returns false and clears out_plan on cycle).
 * - Orders nested groups leaves-first in out_plan.topo_order / out_plan.groups.
 * - Tail-flattens excess depth beyond policy.max_depth (clamped to [1, MAX_INSTANCE_LEVELS]).
 * - Applies the hybrid nest-vs-flatten policy without mutating authored InstanceGroups.
 * - Computes bottom-up BoundBoxes and assigns deterministic sequential entry_id and
 *   ias_instance_base values. */
bool compile_instance_groups(const vector<InstanceGroup *> &authored_groups,
                             const InstanceCompilePolicy &policy,
                             CompiledInstancePlan &out_plan);

CCL_NAMESPACE_END
