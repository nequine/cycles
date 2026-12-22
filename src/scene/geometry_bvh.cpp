/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "bvh/bvh.h"
#include "bvh/bvh2.h"
#ifdef WITH_EMBREE
#  include "bvh/embree.h"
#endif
#ifdef WITH_METAL
#  include "bvh/metal.h"
#endif
#include "bvh/params.h"

#include "device/device.h"

#include "scene/attribute.h"
#include "scene/camera.h"
#include "scene/geometry.h"
#include "scene/instance_group.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_nodes.h"

#include "util/log.h"
#include "util/progress.h"

CCL_NAMESPACE_BEGIN

void Geometry::compute_bvh(Device *device,
                           DeviceScene *dscene,
                           SceneParams *params,
                           Progress *progress,
                           const size_t n,
                           const size_t total)
{
  if (progress->get_cancel()) {
    return;
  }

  compute_bounds();

  const BVHLayout bvh_layout = BVHParams::best_bvh_layout(
      params->bvh_layout, device->get_bvh_layout_mask(dscene->data.kernel_features));
  if (need_build_bvh(bvh_layout)) {
    string msg = "Updating Geometry BVH ";
    if (name.empty()) {
      msg += string_printf("%u/%u", (uint)(n + 1), (uint)total);
    }
    else {
      msg += string_printf("%s %u/%u", name.c_str(), (uint)(n + 1), (uint)total);
    }

    Object object;

    /* Ensure all visibility bits are set at the geometry level BVH. In
     * the object level BVH is where actual visibility is tested. */
    object.set_is_shadow_catcher(true);
    object.set_visibility(PATH_RAY_VISIBILITY_OBJECT_ALL);

    object.set_geometry(this);

    vector<Geometry *> geometry;
    geometry.push_back(this);
    vector<Object *> objects;
    objects.push_back(&object);

    if (bvh && !need_update_rebuild && params->bvh_type == BVH_TYPE_DYNAMIC) {
      progress->set_status(msg, "Refitting BVH");

      bvh->replace_geometry(geometry, objects);

      device->build_bvh(bvh.get(), *progress, true);
    }
    else {
      progress->set_status(msg, "Building BVH");

      BVHParams bparams;
      bparams.use_spatial_split = params->use_bvh_spatial_split;
      bparams.use_compact_structure = params->use_bvh_compact_structure;
      bparams.bvh_layout = bvh_layout;
      bparams.use_unaligned_nodes = dscene->data.bvh.have_curves &&
                                    params->use_bvh_unaligned_nodes;
      bparams.num_motion_triangle_steps = params->num_bvh_time_steps;
      bparams.num_motion_curve_steps = params->num_bvh_time_steps;
      bparams.num_motion_point_steps = params->num_bvh_time_steps;
      bparams.bvh_type = params->bvh_type;
      bparams.curve_subdivisions = params->curve_subdivisions();

      bvh = BVH::create(bparams, geometry, objects, device);
      MEM_GUARDED_CALL(progress, device->build_bvh, bvh.get(), *progress, false);
    }
  }

  need_update_rebuild = false;
  need_update_bvh_for_offset = false;
}

void GeometryManager::device_update_bvh(Device *device,
                                        DeviceScene *dscene,
                                        Scene *scene,
                                        Progress &progress)
{
  /* bvh build */
  progress.set_status("Updating Scene BVH", "Building");

  BVHParams bparams;
  bparams.top_level = true;
  bparams.bvh_layout = BVHParams::best_bvh_layout(
      scene->params.bvh_layout, device->get_bvh_layout_mask(dscene->data.kernel_features));
  bparams.use_spatial_split = scene->params.use_bvh_spatial_split;
  bparams.use_unaligned_nodes = dscene->data.bvh.have_curves &&
                                scene->params.use_bvh_unaligned_nodes;
  bparams.num_motion_triangle_steps = scene->params.num_bvh_time_steps;
  bparams.num_motion_curve_steps = scene->params.num_bvh_time_steps;
  bparams.num_motion_point_steps = scene->params.num_bvh_time_steps;
  bparams.bvh_type = scene->params.bvh_type;
  bparams.curve_subdivisions = scene->params.curve_subdivisions();

  LOG_INFO << "Using " << bvh_layout_name(bparams.bvh_layout) << " layout.";

  bool multilevel_root_dirty = false;
  bool has_multilevel_plan = false;
#if defined(WITH_EMBREE) || defined(WITH_METAL)
  const CompiledInstancePlan *instance_plan = nullptr;
  int max_multilevel_depth = 0;
  bool is_multilevel_backend = false;
#  ifdef WITH_EMBREE
  if (bparams.bvh_layout == BVH_LAYOUT_EMBREE) {
    is_multilevel_backend = true;
    max_multilevel_depth = int(RTC_MAX_INSTANCE_LEVEL_COUNT);
  }
#  endif
#  ifdef WITH_METAL
  if (bparams.bvh_layout == BVH_LAYOUT_METAL) {
    is_multilevel_backend = true;
    max_multilevel_depth = MAX_INSTANCE_LEVELS;
  }
#  endif

  if (is_multilevel_backend && !scene->instance_groups.empty()) {
    scene->object_manager->ensure_compiled_instance_plan(scene);
    const CompiledInstancePlan &plan = scene->object_manager->compiled_instance_plan();
    if (plan.total_entry_count > 0 && plan.max_depth <= max_multilevel_depth) {
      has_multilevel_plan = true;
      instance_plan = &plan;

      const size_t num_groups = plan.groups.size();
      vector<uint8_t> group_dirty(num_groups, 0);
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

      BVHParams group_bparams = bparams;
      group_bparams.top_level = false;

      /* Bottom-up topological build / partial refit for InstanceGroup sub-IASes. */
      for (size_t gi = 0; gi < num_groups; ++gi) {
        const CompiledInstanceGroup &cg = plan.groups[gi];
        InstanceGroup *group = cg.source;
        if (!group) {
          continue;
        }

        bool dirty = false;
        bool own_topo_modified = (group->update_flags & TOPOLOGY_MODIFIED) != 0;
        for (const InstanceGroup *src : cg.source_groups) {
          if (src && src->update_flags != INSTANCE_GROUP_UPDATE_NONE) {
            dirty = true;
            if (src != group && (src->update_flags & TOPOLOGY_MODIFIED) != 0) {
              own_topo_modified = true;
            }
          }
        }
        for (const CompiledInstanceEntry &ce : cg.entries) {
          if (ce.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) {
            const int child_gi = ce.compiled_child_group_index;
            if (child_gi >= 0 && size_t(child_gi) < num_groups && group_dirty[child_gi]) {
              dirty = true;
            }
          }
          else if (ce.child_type == InstanceEntry::CHILD_OBJECT && ce.child != nullptr) {
            const Object *leaf_ob = static_cast<const Object *>(ce.child);
            const Geometry *leaf_geom = leaf_ob->get_geometry();
            if (leaf_geom && (leaf_geom->is_modified() || leaf_geom->need_update_bvh_for_offset)) {
              dirty = true;
            }
          }
        }

        if (cg.is_root_attached && !is_referenced_as_child[gi]) {
          /* Root-only groups are attached directly into the root TLAS below; skip
           * building a duplicate standalone sub-IAS. */
          group->bvh.reset();
          if (dirty) {
            group_dirty[gi] = 1;
            multilevel_root_dirty = true;
          }
          continue;
        }

#  ifdef WITH_EMBREE
        if (bparams.bvh_layout == BVH_LAYOUT_EMBREE) {
          BVHEmbree *group_bvh = static_cast<BVHEmbree *>(group->bvh.get());
          if (!dirty && group_bvh != nullptr && group_bvh->group_attach_set_matches(cg)) {
            continue;
          }

          if (group_bvh == nullptr) {
            group->bvh = BVH::create(group_bparams, scene->geometry, scene->objects, device);
            group_bvh = static_cast<BVHEmbree *>(group->bvh.get());
          }
          group_bvh->set_instance_group(&cg);

          const bool group_can_refit = (group_bvh->scene != nullptr) && !own_topo_modified &&
                                       scene->params.bvh_type == BVH_TYPE_DYNAMIC &&
                                       group_bvh->entry_structure_matches(cg);
          device->build_bvh(group_bvh, progress, group_can_refit);
          if (device->have_error()) {
            return;
          }
        }
#  endif
#  ifdef WITH_METAL
        if (bparams.bvh_layout == BVH_LAYOUT_METAL) {
          BVH *group_bvh = group->bvh.get();
          if (!dirty && group_bvh != nullptr && bvh_metal_group_attach_set_matches(group_bvh, cg))
          {
            continue;
          }

          if (group_bvh == nullptr) {
            group->bvh = BVH::create(group_bparams, scene->geometry, scene->objects, device);
            group_bvh = group->bvh.get();
          }
          bvh_metal_set_instance_group(group_bvh, &cg);

          const bool group_can_refit = bvh_metal_has_accel_struct(group_bvh) &&
                                       !own_topo_modified &&
                                       scene->params.bvh_type == BVH_TYPE_DYNAMIC &&
                                       bvh_metal_entry_structure_matches(group_bvh, cg);
          device->build_bvh(group_bvh, progress, group_can_refit);
          if (device->have_error()) {
            return;
          }
        }
#  endif
        group_dirty[gi] = 1;
        if (cg.is_root_attached) {
          multilevel_root_dirty = true;
        }
        if (progress.get_cancel()) {
          return;
        }
      }

      for (InstanceGroup *group : scene->instance_groups) {
        if (group) {
          group->update_flags = INSTANCE_GROUP_UPDATE_NONE;
        }
      }
    }
    else if (plan.total_entry_count > 0) {
      LOG_ERROR << "GeometryManager::device_update_bvh: CompiledInstancePlan max_depth ("
                << int(plan.max_depth) << ") exceeds max supported instance level count ("
                << max_multilevel_depth << "); skipping multi-level BVH attachment.";
    }
  }
#endif

  /* Atelier patch: Embree can also refit the top-level scene — but only for
   * transform-only updates. Visibility changes require a rebuild here
   * (fully-hidden objects are culled at build time, patch 0011 — they are
   * not attached), added/removed objects change the geometry set, and
   * motion-blurred instance transforms would need per-step updates.
   * OptiX/Metal keep their existing conditions untouched. */
  const bool objects_changed = (update_flags & (GEOMETRY_ADDED | GEOMETRY_REMOVED)) != 0;
  const bool embree_can_refit = !objects_changed && (update_flags & VISIBILITY_MODIFIED) == 0 &&
                                scene->need_motion() == Scene::MOTION_NONE;

  BVH *bvh = scene->bvh.get();
  if (bvh == nullptr) {
    scene->bvh = BVH::create(bparams, scene->geometry, scene->objects, device);
    bvh = scene->bvh.get();
  }

  bool refit = false;
  bool handled_refit = false;
#ifdef WITH_EMBREE
  if (bparams.bvh_layout == BVH_LAYOUT_EMBREE) {
    handled_refit = true;
    BVHEmbree *bvh_embree = static_cast<BVHEmbree *>(bvh);
    bvh_embree->set_instance_plan(has_multilevel_plan ? instance_plan : nullptr);
    if (has_multilevel_plan && instance_plan != nullptr) {
      const bool can_refit_root_ml = scene->params.bvh_type == BVH_TYPE_DYNAMIC &&
                                     !objects_changed &&
                                     (update_flags & VISIBILITY_MODIFIED) == 0 &&
                                     scene->need_motion() == Scene::MOTION_NONE &&
                                     bvh_embree->scene != nullptr &&
                                     bvh_embree->objects_attach_set_matches(scene->objects) &&
                                     bvh_embree->root_entry_structure_matches(*instance_plan);
      refit = can_refit_root_ml &&
              (bvh_embree->attach_set_matches(scene->objects) || multilevel_root_dirty);
    }
    else {
      const bool can_refit = scene->params.bvh_type == BVH_TYPE_DYNAMIC && embree_can_refit;
      refit = can_refit && bvh->attach_set_matches(scene->objects);
    }
  }
#endif
#ifdef WITH_METAL
  if (!handled_refit && bparams.bvh_layout == BVH_LAYOUT_METAL) {
    handled_refit = true;
    bvh_metal_set_instance_plan(bvh, has_multilevel_plan ? instance_plan : nullptr);
    if (has_multilevel_plan && instance_plan != nullptr) {
      const bool can_refit_root_ml = scene->params.bvh_type == BVH_TYPE_DYNAMIC &&
                                     !objects_changed &&
                                     (update_flags & VISIBILITY_MODIFIED) == 0 &&
                                     bvh_metal_has_accel_struct(bvh) &&
                                     bvh_metal_root_entry_structure_matches(bvh, *instance_plan);
      refit = can_refit_root_ml && bvh->attach_set_matches(scene->objects);
    }
    else {
      const bool can_refit = scene->params.bvh_type == BVH_TYPE_DYNAMIC;
      refit = can_refit && bvh->attach_set_matches(scene->objects);
    }
  }
#endif
  if (!handled_refit) {
    const bool can_refit = scene->params.bvh_type == BVH_TYPE_DYNAMIC &&
                           (bparams.bvh_layout == BVHLayout::BVH_LAYOUT_OPTIX ||
                            bparams.bvh_layout == BVHLayout::BVH_LAYOUT_METAL);
    refit = can_refit && bvh->attach_set_matches(scene->objects);
  }
  device->build_bvh(bvh, progress, refit);

  if (progress.get_cancel()) {
    return;
  }

  const bool has_bvh2_layout = (bparams.bvh_layout == BVH_LAYOUT_BVH2);

  PackedBVH pack;
  if (has_bvh2_layout) {
    pack = std::move(static_cast<BVH2 *>(bvh)->pack);
  }
  else {
    pack.root_index = -1;
  }

  /* copy to device */
  progress.set_status("Updating Scene BVH", "Copying BVH to device");

  /* When using BVH2, we always have to copy/update the data as its layout is dependent on the
   * BVH's leaf nodes which may be different when the objects or vertices move. */

  if (pack.nodes.size()) {
    dscene->bvh_nodes.steal_data(pack.nodes);
    dscene->bvh_nodes.copy_to_device();
  }
  if (pack.leaf_nodes.size()) {
    dscene->bvh_leaf_nodes.steal_data(pack.leaf_nodes);
    dscene->bvh_leaf_nodes.copy_to_device();
  }
  if (pack.object_node.size()) {
    dscene->object_node.steal_data(pack.object_node);
    dscene->object_node.copy_to_device();
  }
  if (pack.prim_type.size()) {
    dscene->prim_type.steal_data(pack.prim_type);
    dscene->prim_type.copy_to_device();
  }
  if (pack.prim_visibility.size()) {
    dscene->prim_visibility.steal_data(pack.prim_visibility);
    dscene->prim_visibility.copy_to_device();
  }
  if (pack.prim_index.size()) {
    dscene->prim_index.steal_data(pack.prim_index);
    dscene->prim_index.copy_to_device();
  }
  if (pack.prim_object.size()) {
    dscene->prim_object.steal_data(pack.prim_object);
    dscene->prim_object.copy_to_device();
  }
  if (pack.prim_time.size()) {
    dscene->prim_time.steal_data(pack.prim_time);
    dscene->prim_time.copy_to_device();
  }

  dscene->data.bvh.root = pack.root_index;
  dscene->data.bvh.use_bvh_steps = (scene->params.num_bvh_time_steps != 0);
  dscene->data.bvh.curve_subdivisions = scene->params.curve_subdivisions();

#ifdef WITH_EMBREE
  /* The scene handle is set in 'CPUDevice::const_copy_to' and 'OptiXDevice::const_copy_to' */
  dscene->data.device_bvh = nullptr;
  dscene->data.sss_group_bvhs = nullptr;
#else
  dscene->data.device_bvh = 0;
  dscene->data.sss_group_bvhs = 0;
#endif
  dscene->data.num_sss_group_bvhs = 0;
}

#ifdef WITH_METAL
void sync_metal_root_instance_entry_bases(DeviceScene *dscene,
                                          const BVH *bvh,
                                          const CompiledInstancePlan &plan)
{
  if (dscene == nullptr || bvh == nullptr || dscene->instance_entries.size() == 0 ||
      plan.total_entry_count == 0 || plan.max_depth > MAX_INSTANCE_LEVELS)
  {
    return;
  }

  /* Sync root-only InstanceGroup entry offsets to their actual hardware
   * descriptor bases in the MetalRT root TLAS, and keep non-root entries at
   * their group-local ias_instance_base. */
  const vector<std::pair<uint32_t, uint32_t>> &root_bases = bvh_metal_root_entry_ias_bases(bvh);
  KernelInstanceEntry *kentries = dscene->instance_entries.data();
  const size_t num_kentries = dscene->instance_entries.size();
  vector<uint32_t> desired_bases(num_kentries, 0);
  vector<uint8_t> has_desired_base(num_kentries, 0);
  for (const CompiledInstanceGroup &cg : plan.groups) {
    for (const CompiledInstanceEntry &ce : cg.entries) {
      if (ce.entry_id < num_kentries) {
        desired_bases[ce.entry_id] = ce.ias_instance_base;
        has_desired_base[ce.entry_id] = 1;
      }
    }
  }
  for (const auto &entry_base : root_bases) {
    if (entry_base.first < num_kentries) {
      desired_bases[entry_base.first] = entry_base.second;
      has_desired_base[entry_base.first] = 1;
    }
  }
  bool patched = false;
  for (size_t id = 0; id < num_kentries; ++id) {
    if (has_desired_base[id] && kentries[id].ias_instance_base != desired_bases[id]) {
      kentries[id].ias_instance_base = desired_bases[id];
      patched = true;
    }
  }
  if (patched) {
    dscene->instance_entries.copy_to_device();
    dscene->instance_entries.clear_modified();
  }
}
#endif

CCL_NAMESPACE_END
