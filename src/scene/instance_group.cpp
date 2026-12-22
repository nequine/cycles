/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "scene/instance_group.h"

#include "bvh/bvh.h"
#include "scene/camera.h"
#include "scene/geometry.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"

#include "util/algorithm.h"
#include "util/map.h"
#include "util/set.h"

#include <functional>
#include <limits>

CCL_NAMESPACE_BEGIN

NODE_DEFINE(InstanceGroup)
{
  NodeType *type = NodeType::add("instance_group", create);
  return type;
}

InstanceGroup::InstanceGroup() : Node(get_node_type()) {}

InstanceGroup::~InstanceGroup()
{
  dereference_all_used_nodes();
}

void InstanceGroup::tag_update(Scene *scene, const uint32_t flags)
{
  update_flags |= flags;
  if (!scene) {
    return;
  }

  uint32_t obj_flags = ObjectManager::UPDATE_NONE;
  if (flags & TRANSFORMS_MODIFIED) {
    obj_flags |= ObjectManager::TRANSFORM_MODIFIED;
  }
  if (flags & (TOPOLOGY_MODIFIED | ATTRIBUTES_MODIFIED | OVERRIDES_MODIFIED)) {
    obj_flags |= ObjectManager::OBJECT_MODIFIED;
  }
  if (flags & TOPOLOGY_MODIFIED) {
    obj_flags |= ObjectManager::VISIBILITY_MODIFIED;
  }

  if (scene->object_manager) {
    scene->object_manager->tag_update(scene, obj_flags);
  }
  if ((flags & OVERRIDES_MODIFIED) && scene->shader_manager) {
    scene->shader_manager->tag_update(scene, ShaderManager::SHADER_MODIFIED);
  }
  if (scene->camera) {
    scene->camera->need_flags_update = true;
  }
}

namespace {

size_t saturating_add(const size_t a, const size_t b)
{
  const size_t max_val = std::numeric_limits<size_t>::max();
  return (a > max_val - b) ? max_val : (a + b);
}

size_t saturating_mul(const size_t a, const size_t b)
{
  if (a == 0 || b == 0) {
    return 0;
  }
  const size_t max_val = std::numeric_limits<size_t>::max();
  return (a > max_val / b) ? max_val : (a * b);
}

bool dfs_topo_visit(InstanceGroup *group,
                    unordered_map<const InstanceGroup *, uint8_t> &visit_state,
                    vector<InstanceGroup *> &post_order)
{
  const auto it = visit_state.find(group);
  if (it != visit_state.end()) {
    return it->second == 2;
  }

  visit_state[group] = 1;
  for (const InstanceEntry &entry : group->entries) {
    if (entry.child_type == InstanceEntry::CHILD_INSTANCE_GROUP && entry.child != nullptr) {
      InstanceGroup *child = static_cast<InstanceGroup *>(entry.child);
      if (!dfs_topo_visit(child, visit_state, post_order)) {
        return false;
      }
    }
  }

  visit_state[group] = 2;
  post_order.push_back(group);
  return true;
}

BoundBox object_local_bounds(const Object *ob)
{
  if (!ob) {
    return BoundBox::empty;
  }
  if (ob->bounds.valid()) {
    return ob->bounds;
  }
  const Geometry *geom = ob->get_geometry();
  if (!geom || !geom->bounds.valid()) {
    return BoundBox::empty;
  }
  if (geom->transform_applied) {
    return geom->bounds;
  }
  return geom->bounds.transformed(&ob->get_tfm());
}

void grow_bounds_with_transforms(BoundBox &dst,
                                 const BoundBox &child_bounds,
                                 const array<Transform> &transforms)
{
  if (!child_bounds.valid()) {
    return;
  }
  for (size_t i = 0; i < transforms.size(); ++i) {
    dst.grow(child_bounds.transformed(&transforms[i]));
  }
}

void compose_instance_transforms(const Transform *parent_tfms,
                                 const uint16_t parent_steps_in,
                                 const Transform *child_tfms,
                                 const uint16_t child_steps_in,
                                 vector<Transform> &out_tfms,
                                 uint16_t &out_steps)
{
  const uint16_t p_steps = (parent_steps_in > 1) ? parent_steps_in : uint16_t(1);
  const uint16_t c_steps = (child_steps_in > 1) ? child_steps_in : uint16_t(1);

  if (p_steps == 1 && c_steps == 1) {
    out_steps = 1;
    out_tfms.resize(1);
    out_tfms[0] = parent_tfms[0] * child_tfms[0];
    return;
  }

  if (p_steps == c_steps) {
    out_steps = p_steps;
    out_tfms.resize(out_steps);
    for (uint16_t s = 0; s < out_steps; ++s) {
      out_tfms[s] = parent_tfms[s] * child_tfms[s];
    }
    return;
  }

  if (p_steps == 1) {
    out_steps = c_steps;
    out_tfms.resize(out_steps);
    for (uint16_t s = 0; s < out_steps; ++s) {
      out_tfms[s] = parent_tfms[0] * child_tfms[s];
    }
    return;
  }

  if (c_steps == 1) {
    out_steps = p_steps;
    out_tfms.resize(out_steps);
    for (uint16_t s = 0; s < out_steps; ++s) {
      out_tfms[s] = parent_tfms[s] * child_tfms[0];
    }
    return;
  }

  /* Mixed motion step counts (> 1 and unequal): resample both uniformly onto max(p, c) steps. */
  out_steps = max(p_steps, c_steps);
  out_tfms.resize(out_steps);

  vector<DecomposedTransform> p_decomp(p_steps);
  vector<DecomposedTransform> c_decomp(c_steps);
  transform_motion_decompose(p_decomp.data(), parent_tfms, p_steps);
  transform_motion_decompose(c_decomp.data(), child_tfms, c_steps);

  const float inv_denom = 1.0f / float(out_steps - 1);
  for (uint16_t s = 0; s < out_steps; ++s) {
    const float t = float(s) * inv_denom;
    Transform p_t;
    Transform c_t;
    transform_motion_array_interpolate(&p_t, p_decomp.data(), p_steps, t);
    transform_motion_array_interpolate(&c_t, c_decomp.data(), c_steps, t);
    out_tfms[s] = p_t * c_t;
  }
}

struct OverrideState {
  uint visibility = PATH_RAY_VISIBILITY_ALL;
  Shader *shader_override = nullptr;
  uint8_t shader_override_strength = 0;
  int pass_id = 0;
  uint receiver_light_set = 0;
  uint blocker_shadow_set = 0;
  bool has_receiver_light_set_override = false;
  bool has_blocker_shadow_set_override = false;
};

OverrideState merge_override_state(const OverrideState &parent,
                                   const InstanceEntry &child_entry,
                                   const size_t child_inst_idx)
{
  OverrideState out;
  out.visibility = parent.visibility & child_entry.effective_visibility(child_inst_idx);

  /* USD UsdShade precedence: outermost strong wins; otherwise innermost weak wins. */
  const Shader *parent_shader = parent.shader_override;
  Shader *child_shader = child_entry.effective_shader_override(child_inst_idx);
  const uint8_t child_strength = child_entry.shader_override_strength;

  if (parent_shader != nullptr && parent.shader_override_strength == 1) {
    out.shader_override = parent.shader_override;
    out.shader_override_strength = 1;
  }
  else if (child_shader != nullptr && child_strength == 1) {
    out.shader_override = child_shader;
    out.shader_override_strength = 1;
  }
  else if (child_shader != nullptr) {
    out.shader_override = child_shader;
    out.shader_override_strength = 0;
  }
  else if (parent_shader != nullptr) {
    out.shader_override = parent.shader_override;
    out.shader_override_strength = 0;
  }

  /* Innermost non-zero pass_id and innermost light/shadow linking overrides win. */
  out.pass_id = (child_entry.pass_id != 0) ? child_entry.pass_id : parent.pass_id;

  if (child_entry.has_receiver_light_set_override) {
    out.receiver_light_set = child_entry.receiver_light_set;
    out.has_receiver_light_set_override = true;
  }
  else {
    out.receiver_light_set = parent.receiver_light_set;
    out.has_receiver_light_set_override = parent.has_receiver_light_set_override;
  }

  if (child_entry.has_blocker_shadow_set_override) {
    out.blocker_shadow_set = child_entry.blocker_shadow_set;
    out.has_blocker_shadow_set_override = true;
  }
  else {
    out.blocker_shadow_set = parent.blocker_shadow_set;
    out.has_blocker_shadow_set_override = parent.has_blocker_shadow_set_override;
  }

  return out;
}

struct FlattenedBatchKey {
  Object *leaf = nullptr;
  const InstanceGroup *source_group = nullptr;
  int source_entry_index = -1;
  uint16_t num_motion_steps = 1;
  uint8_t shader_override_strength = 0;
  int pass_id = 0;
  uint receiver_light_set = 0;
  uint blocker_shadow_set = 0;
  bool has_receiver_light_set_override = false;
  bool has_blocker_shadow_set_override = false;

  bool operator==(const FlattenedBatchKey &o) const
  {
    return leaf == o.leaf && source_group == o.source_group &&
           source_entry_index == o.source_entry_index && num_motion_steps == o.num_motion_steps &&
           shader_override_strength == o.shader_override_strength && pass_id == o.pass_id &&
           receiver_light_set == o.receiver_light_set &&
           blocker_shadow_set == o.blocker_shadow_set &&
           has_receiver_light_set_override == o.has_receiver_light_set_override &&
           has_blocker_shadow_set_override == o.has_blocker_shadow_set_override;
  }
};

struct FlattenedBatchKeyHash {
  size_t operator()(const FlattenedBatchKey &k) const
  {
    size_t h = std::hash<const void *>{}(k.leaf);
    h ^= std::hash<const void *>{}(k.source_group) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int>{}(k.source_entry_index) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint16_t>{}(k.num_motion_steps) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint8_t>{}(k.shader_override_strength) + 0x9e3779b97f4a7c15ULL + (h << 6) +
         (h >> 2);
    h ^= std::hash<int>{}(k.pass_id) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint>{}(k.receiver_light_set) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<uint>{}(k.blocker_shadow_set) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    const uint flags = (k.has_receiver_light_set_override ? 1u : 0u) |
                       (k.has_blocker_shadow_set_override ? 2u : 0u);
    h ^= std::hash<uint>{}(flags) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

void append_unique_group(vector<const InstanceGroup *> &dst, const InstanceGroup *group)
{
  if (!group) {
    return;
  }
  for (const InstanceGroup *existing : dst) {
    if (existing == group) {
      return;
    }
  }
  dst.push_back(group);
}

void assign_source_instance_indices(CompiledInstanceEntry &ce,
                                    const vector<uint32_t> &indices,
                                    const size_t authored_instance_count)
{
  bool is_identity = (indices.size() == authored_instance_count);
  if (is_identity) {
    for (size_t i = 0; i < indices.size(); ++i) {
      if (indices[i] != uint32_t(i)) {
        is_identity = false;
        break;
      }
    }
  }
  if (is_identity) {
    ce.source_instance_indices.clear();
    return;
  }
  ce.source_instance_indices.resize(indices.size());
  for (size_t i = 0; i < indices.size(); ++i) {
    ce.source_instance_indices[i] = indices[i];
  }
}

struct FlattenedBatch {
  FlattenedBatchKey key;
  vector<Transform> transforms;
  vector<uint> visibilities;
  vector<Shader *> shader_overrides;
  vector<uint32_t> source_instance_indices;
  vector<const InstanceGroup *> source_groups;
};

void flatten_group_subtree(const InstanceGroup *group,
                           const Transform *parent_tfms,
                           const uint16_t parent_steps,
                           const OverrideState &parent_overrides,
                           const vector<const InstanceGroup *> &ancestor_groups,
                           vector<FlattenedBatch> &batches,
                           unordered_map<FlattenedBatchKey, size_t, FlattenedBatchKeyHash> &lookup)
{
  vector<const InstanceGroup *> current_groups = ancestor_groups;
  append_unique_group(current_groups, group);

  for (size_t ei = 0; ei < group->entries.size(); ++ei) {
    const InstanceEntry &entry = group->entries[ei];
    if (entry.child == nullptr) {
      continue;
    }

    const uint16_t entry_steps = entry.effective_motion_steps();
    const size_t count = entry.instance_count();
    vector<Transform> composed_tfms;
    uint16_t composed_steps = 1;

    for (size_t i = 0; i < count; ++i) {
      const OverrideState merged = merge_override_state(parent_overrides, entry, i);
      if (merged.visibility == PATH_RAY_VISIBILITY_NONE) {
        continue;
      }

      const Transform *child_tfm_ptr = &entry.transforms[i * size_t(entry_steps)];
      compose_instance_transforms(
          parent_tfms, parent_steps, child_tfm_ptr, entry_steps, composed_tfms, composed_steps);

      if (entry.child_type == InstanceEntry::CHILD_OBJECT) {
        FlattenedBatchKey key;
        key.leaf = static_cast<Object *>(entry.child);
        key.source_group = group;
        key.source_entry_index = int(ei);
        key.num_motion_steps = composed_steps;
        key.shader_override_strength = merged.shader_override_strength;
        key.pass_id = merged.pass_id;
        key.receiver_light_set = merged.receiver_light_set;
        key.blocker_shadow_set = merged.blocker_shadow_set;
        key.has_receiver_light_set_override = merged.has_receiver_light_set_override;
        key.has_blocker_shadow_set_override = merged.has_blocker_shadow_set_override;

        size_t batch_idx = 0;
        const auto it = lookup.find(key);
        if (it == lookup.end()) {
          batch_idx = batches.size();
          lookup.emplace(key, batch_idx);
          FlattenedBatch batch;
          batch.key = key;
          batches.push_back(std::move(batch));
        }
        else {
          batch_idx = it->second;
        }

        FlattenedBatch &batch = batches[batch_idx];
        batch.transforms.insert(
            batch.transforms.end(), composed_tfms.begin(), composed_tfms.end());
        batch.visibilities.push_back(merged.visibility);
        batch.shader_overrides.push_back(merged.shader_override);
        batch.source_instance_indices.push_back(uint32_t(i));
        for (const InstanceGroup *sg : current_groups) {
          append_unique_group(batch.source_groups, sg);
        }
      }
      else {
        const InstanceGroup *child_group = static_cast<const InstanceGroup *>(entry.child);
        flatten_group_subtree(child_group,
                              composed_tfms.data(),
                              composed_steps,
                              merged,
                              current_groups,
                              batches,
                              lookup);
      }
    }
  }
}

void assign_visibility_array(CompiledInstanceEntry &ce, const vector<uint> &visibilities)
{
  if (visibilities.empty()) {
    return;
  }
  const uint first = visibilities[0];
  bool uniform = true;
  uint combined = 0;
  for (const uint v : visibilities) {
    if (v != first) {
      uniform = false;
    }
    combined |= v;
  }
  if (uniform) {
    ce.visibility = first;
  }
  else {
    ce.visibility = combined;
    ce.instance_visibility.resize(visibilities.size());
    for (size_t i = 0; i < visibilities.size(); ++i) {
      ce.instance_visibility[i] = visibilities[i];
    }
  }
}

void assign_shader_override_array(CompiledInstanceEntry &ce,
                                  const vector<Shader *> &shader_overrides)
{
  if (shader_overrides.empty()) {
    return;
  }
  Shader *first = shader_overrides[0];
  bool uniform = true;
  for (Shader *s : shader_overrides) {
    if (s != first) {
      uniform = false;
      break;
    }
  }
  if (uniform) {
    ce.group_shader_override = first;
  }
  else {
    ce.group_shader_override = nullptr;
    ce.instance_shader_overrides.resize(shader_overrides.size());
    for (size_t i = 0; i < shader_overrides.size(); ++i) {
      ce.instance_shader_overrides[i] = shader_overrides[i];
    }
  }
}

void finalize_compacted_entry(const InstanceGroup *source_group,
                              const int source_entry_index,
                              const InstanceEntry &entry,
                              const vector<size_t> &active_indices,
                              CompiledInstanceEntry &ce)
{
  const uint16_t steps = entry.effective_motion_steps();
  const size_t active_count = active_indices.size();

  ce.child_type = entry.child_type;
  ce.child = entry.child;
  ce.source_group = source_group;
  ce.source_entry_index = source_entry_index;
  ce.is_flattened = false;
  ce.source_groups.clear();
  append_unique_group(ce.source_groups, source_group);
  ce.num_motion_steps = steps;
  ce.instance_count = uint32_t(active_count);
  ce.shader_override_strength = entry.shader_override_strength;
  ce.pass_id = entry.pass_id;
  ce.receiver_light_set = entry.receiver_light_set;
  ce.blocker_shadow_set = entry.blocker_shadow_set;
  ce.has_receiver_light_set_override = entry.has_receiver_light_set_override;
  ce.has_blocker_shadow_set_override = entry.has_blocker_shadow_set_override;

  ce.transforms.resize(active_count * size_t(steps));
  vector<uint> visibilities;
  vector<Shader *> shader_overrides;
  vector<uint32_t> source_indices;
  visibilities.reserve(active_count);
  shader_overrides.reserve(active_count);
  source_indices.reserve(active_count);

  for (size_t dst = 0; dst < active_count; ++dst) {
    const size_t src = active_indices[dst];
    for (uint16_t s = 0; s < steps; ++s) {
      ce.transforms[dst * size_t(steps) + s] = entry.transforms[src * size_t(steps) + s];
    }
    visibilities.push_back(entry.effective_visibility(src));
    shader_overrides.push_back(entry.effective_shader_override(src));
    source_indices.push_back(uint32_t(src));
  }

  assign_source_instance_indices(ce, source_indices, entry.instance_count());
  assign_visibility_array(ce, visibilities);
  assign_shader_override_array(ce, shader_overrides);
}

size_t count_active_instances(const InstanceEntry &entry)
{
  if (entry.child == nullptr) {
    return 0;
  }
  const size_t count = entry.instance_count();
  size_t active = 0;
  for (size_t i = 0; i < count; ++i) {
    if (entry.effective_visibility(i) != PATH_RAY_VISIBILITY_NONE) {
      ++active;
    }
  }
  return active;
}

}  // namespace

bool compile_instance_groups(const vector<InstanceGroup *> &authored_groups,
                             const InstanceCompilePolicy &policy,
                             CompiledInstancePlan &out_plan)
{
  out_plan = CompiledInstancePlan{};
  if (authored_groups.empty()) {
    return true;
  }

  /* Step 1: Cycle detection & leaves-first topological sort. */
  unordered_map<const InstanceGroup *, uint8_t> visit_state;
  vector<InstanceGroup *> post_order;
  post_order.reserve(authored_groups.size());

  for (InstanceGroup *group : authored_groups) {
    if (group == nullptr) {
      continue;
    }
    if (!dfs_topo_visit(group, visit_state, post_order)) {
      out_plan = CompiledInstancePlan{};
      return false;
    }
  }

  if (post_order.empty()) {
    return true;
  }

  /* Step 2: Bottom-up authored leaf counts & parent instance usage counts. */
  unordered_map<const InstanceGroup *, size_t> authored_leaf_count;
  unordered_map<const InstanceGroup *, size_t> parent_instance_uses;
  unordered_set<const InstanceGroup *> referenced_as_child;

  for (const InstanceGroup *group : post_order) {
    size_t leaf_total = 0;
    for (const InstanceEntry &entry : group->entries) {
      if (entry.child == nullptr) {
        continue;
      }
      const size_t active = count_active_instances(entry);
      if (entry.child_type == InstanceEntry::CHILD_OBJECT) {
        leaf_total = saturating_add(leaf_total, active);
      }
      else {
        const InstanceGroup *child = static_cast<const InstanceGroup *>(entry.child);
        referenced_as_child.insert(child);
        parent_instance_uses[child] = saturating_add(parent_instance_uses[child], active);
        const auto child_it = authored_leaf_count.find(child);
        const size_t child_leaves = (child_it != authored_leaf_count.end()) ? child_it->second : 0;
        leaf_total = saturating_add(leaf_total, saturating_mul(active, child_leaves));
      }
    }
    authored_leaf_count[group] = leaf_total;
  }

  /* Step 3: Top-down nest-vs-flatten & max nesting level assignment. */
  const int max_depth = clamp(policy.max_depth, 1, MAX_INSTANCE_LEVELS);
  unordered_set<const InstanceGroup *> keep_nested;
  unordered_map<const InstanceGroup *, int> max_nesting_level;

  for (const InstanceGroup *group : post_order) {
    if (group->is_root_attached || referenced_as_child.find(group) == referenced_as_child.end()) {
      keep_nested.insert(group);
      max_nesting_level[group] = 0;
    }
  }

  for (size_t ri = post_order.size(); ri-- > 0;) {
    const InstanceGroup *group = post_order[ri];
    if (keep_nested.find(group) == keep_nested.end()) {
      continue;
    }

    const int parent_level = max_nesting_level[group];
    if (!policy.enable_multilevel || parent_level >= max_depth - 1) {
      continue;
    }

    for (const InstanceEntry &entry : group->entries) {
      if (entry.child_type != InstanceEntry::CHILD_INSTANCE_GROUP || entry.child == nullptr) {
        continue;
      }
      if (count_active_instances(entry) == 0) {
        continue;
      }
      const InstanceGroup *child = static_cast<const InstanceGroup *>(entry.child);
      const size_t child_leaves = authored_leaf_count[child];
      const size_t child_uses = parent_instance_uses[child];
      const bool nest_child = (child_leaves > 0) && (child_leaves >= policy.min_fanout) &&
                              (child_uses >= policy.min_parent_uses);
      if (nest_child) {
        keep_nested.insert(child);
        const auto lvl_it = max_nesting_level.find(child);
        const int next_level = parent_level + 1;
        if (lvl_it == max_nesting_level.end() || next_level > lvl_it->second) {
          max_nesting_level[child] = next_level;
        }
      }
    }
  }

  /* Step 4: Compile kept groups bottom-up (leaves-first topological order). */
  unordered_map<const InstanceGroup *, int> compiled_group_index;
  out_plan.topo_order.reserve(keep_nested.size());
  out_plan.groups.reserve(keep_nested.size());

  for (InstanceGroup *group : post_order) {
    if (keep_nested.find(group) == keep_nested.end()) {
      continue;
    }

    CompiledInstanceGroup cg;
    cg.source = group;
    cg.group_index = int(out_plan.groups.size());
    cg.is_root_attached = group->is_root_attached ||
                          (referenced_as_child.find(group) == referenced_as_child.end());
    cg.bounds = BoundBox::empty;
    append_unique_group(cg.source_groups, group);

    const int group_level = max_nesting_level[group];
    const bool allow_nested_children = policy.enable_multilevel && (group_level < max_depth - 1);

    for (size_t ei = 0; ei < group->entries.size(); ++ei) {
      const InstanceEntry &entry = group->entries[ei];
      if (entry.child == nullptr) {
        continue;
      }

      const size_t count = entry.instance_count();
      vector<size_t> active_indices;
      active_indices.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        if (entry.effective_visibility(i) != PATH_RAY_VISIBILITY_NONE) {
          active_indices.push_back(i);
        }
      }
      if (active_indices.empty()) {
        continue;
      }

      if (entry.child_type == InstanceEntry::CHILD_OBJECT) {
        CompiledInstanceEntry ce;
        finalize_compacted_entry(group, int(ei), entry, active_indices, ce);
        const BoundBox child_bounds = object_local_bounds(static_cast<Object *>(entry.child));
        grow_bounds_with_transforms(cg.bounds, child_bounds, ce.transforms);
        cg.active_leaf_instances = saturating_add(cg.active_leaf_instances,
                                                  size_t(ce.instance_count));
        cg.level_depth = max(cg.level_depth, uint8_t(1));
        cg.entries.push_back(std::move(ce));
      }
      else {
        const InstanceGroup *child_group = static_cast<const InstanceGroup *>(entry.child);
        const bool keep_child_nested = allow_nested_children &&
                                       (keep_nested.find(child_group) != keep_nested.end());

        if (keep_child_nested) {
          const int child_idx = compiled_group_index[child_group];
          const CompiledInstanceGroup &child_cg = out_plan.groups[child_idx];
          if (child_cg.entries.empty()) {
            continue;
          }

          CompiledInstanceEntry ce;
          finalize_compacted_entry(group, int(ei), entry, active_indices, ce);
          ce.compiled_child_group_index = child_idx;
          grow_bounds_with_transforms(cg.bounds, child_cg.bounds, ce.transforms);
          cg.active_leaf_instances = saturating_add(
              cg.active_leaf_instances,
              saturating_mul(size_t(ce.instance_count), child_cg.active_leaf_instances));
          cg.level_depth = max(cg.level_depth, uint8_t(child_cg.level_depth + 1));
          cg.entries.push_back(std::move(ce));
        }
        else {
          /* Non-destructive tail / policy flattening into this compiled group. */
          vector<FlattenedBatch> batches;
          unordered_map<FlattenedBatchKey, size_t, FlattenedBatchKeyHash> lookup;
          const vector<const InstanceGroup *> root_ancestors = {group};
          const uint16_t steps = entry.effective_motion_steps();

          for (const size_t src : active_indices) {
            OverrideState root_overrides;
            root_overrides.visibility = entry.effective_visibility(src);
            root_overrides.shader_override = entry.effective_shader_override(src);
            root_overrides.shader_override_strength = entry.shader_override_strength;
            root_overrides.pass_id = entry.pass_id;
            root_overrides.receiver_light_set = entry.receiver_light_set;
            root_overrides.blocker_shadow_set = entry.blocker_shadow_set;
            root_overrides.has_receiver_light_set_override = entry.has_receiver_light_set_override;
            root_overrides.has_blocker_shadow_set_override = entry.has_blocker_shadow_set_override;

            flatten_group_subtree(child_group,
                                  &entry.transforms[src * size_t(steps)],
                                  steps,
                                  root_overrides,
                                  root_ancestors,
                                  batches,
                                  lookup);
          }

          for (FlattenedBatch &batch : batches) {
            const size_t batch_count = batch.visibilities.size();
            if (batch_count == 0) {
              continue;
            }

            CompiledInstanceEntry ce;
            ce.child_type = InstanceEntry::CHILD_OBJECT;
            ce.child = batch.key.leaf;
            ce.source_group = batch.key.source_group;
            ce.source_entry_index = batch.key.source_entry_index;
            ce.is_flattened = true;
            ce.source_groups = std::move(batch.source_groups);
            const size_t authored_count =
                batch.key.source_group->entries[batch.key.source_entry_index].instance_count();
            assign_source_instance_indices(ce, batch.source_instance_indices, authored_count);
            ce.num_motion_steps = batch.key.num_motion_steps;
            ce.instance_count = uint32_t(batch_count);
            ce.shader_override_strength = batch.key.shader_override_strength;
            ce.pass_id = batch.key.pass_id;
            ce.receiver_light_set = batch.key.receiver_light_set;
            ce.blocker_shadow_set = batch.key.blocker_shadow_set;
            ce.has_receiver_light_set_override = batch.key.has_receiver_light_set_override;
            ce.has_blocker_shadow_set_override = batch.key.has_blocker_shadow_set_override;

            ce.transforms.resize(batch.transforms.size());
            for (size_t ti = 0; ti < batch.transforms.size(); ++ti) {
              ce.transforms[ti] = batch.transforms[ti];
            }
            assign_visibility_array(ce, batch.visibilities);
            assign_shader_override_array(ce, batch.shader_overrides);

            for (const InstanceGroup *sg : ce.source_groups) {
              append_unique_group(cg.source_groups, sg);
            }

            const BoundBox leaf_bounds = object_local_bounds(batch.key.leaf);
            grow_bounds_with_transforms(cg.bounds, leaf_bounds, ce.transforms);
            cg.active_leaf_instances = saturating_add(cg.active_leaf_instances, batch_count);
            cg.level_depth = max(cg.level_depth, uint8_t(1));
            cg.entries.push_back(std::move(ce));
          }
        }
      }
    }

    compiled_group_index[group] = cg.group_index;
    out_plan.topo_order.push_back(group);
    out_plan.groups.push_back(std::move(cg));
  }

  /* Step 5: Assign deterministic sequential entry_id & ias_instance_base and plan flags. */
  uint32_t next_entry_id = 0;
  for (CompiledInstanceGroup &cg : out_plan.groups) {
    uint32_t ias_base = 0;
    for (CompiledInstanceEntry &ce : cg.entries) {
      ce.entry_id = next_entry_id++;
      ce.ias_instance_base = ias_base;
      ias_base += ce.instance_count;
      if (ce.num_motion_steps > 1) {
        cg.has_motion = true;
      }
      if (ce.group_shader_override != nullptr || !ce.instance_shader_overrides.empty() ||
          ce.pass_id != 0 || ce.has_receiver_light_set_override ||
          ce.has_blocker_shadow_set_override)
      {
        cg.has_overrides = true;
      }
      if (ce.has_blocker_shadow_set_override) {
        out_plan.has_shadow_linking_overrides = true;
      }
    }
    cg.total_ias_instances = ias_base;
    out_plan.max_depth = max(out_plan.max_depth, cg.level_depth);
    out_plan.has_multilevel_motion |= cg.has_motion;
    out_plan.has_overrides |= cg.has_overrides;
  }
  out_plan.total_entry_count = next_entry_id;
  out_plan.has_multilevel = (out_plan.max_depth > 1);

  return true;
}

CCL_NAMESPACE_END
