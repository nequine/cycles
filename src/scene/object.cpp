/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "scene/object.h"

#ifdef WITH_EMBREE
#  include <embree4/rtcore_config.h>
#endif

#include "device/device.h"
#include "kernel/types.h"
#include "scene/camera.h"
#include "scene/curves.h"
#include "scene/hair.h"
#include "scene/instance_group.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/particles.h"
#include "scene/pointcloud.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/stats.h"
#include "scene/volume.h"

#include "util/half.h"

#include "util/hash.h"
#include "util/log.h"
#include "util/map.h"
#include "util/murmurhash.h"
#include "util/progress.h"
#include "util/set.h"
#include "util/tbb.h"
#include "util/vector.h"

#include "kernel/geom/attribute.h"

#include <atomic>
#include <cstdlib>
#include <cstring>

CCL_NAMESPACE_BEGIN

/* Global state of object transform update. */

struct UpdateObjectTransformState {
  /* Global state used by device_update_object_transform().
   * Common for both threaded and non-threaded update.
   */

  /* Type of the motion required by the scene settings. */
  Scene::MotionType need_motion;

  /* Mapping from particle system to a index in packed particle array.
   * Only used for read.
   */
  map<ParticleSystem *, int> particle_offset;

  /* Motion offsets for each object. */
  array<uint> motion_offset;

  /* Packed object arrays. Those will be filled in. */
  uint *object_flag;
  uint *object_visibility;
  KernelObject *objects;
  Transform *object_motion_pass;
  DecomposedTransform *object_motion;

  /* Flags which will be synchronized to Integrator. Written concurrently from
   * `parallel_for` in `device_update_transforms`. */
  std::atomic<bool> have_motion{false};
  std::atomic<bool> have_curves{false};
  std::atomic<bool> have_points{false};
  std::atomic<bool> have_volumes{false};

  /* Atelier packed instances: whether any object carried per-instance
   * transforms this update (docs/cycles-instancing.md). */
  bool have_packed_instances;

  /* ** Scheduling queue. ** */
  Scene *scene;

  /* First unused object index in the queue. */
  int queue_start_object;
};

/* Object */

NODE_DEFINE(Object)
{
  NodeType *type = NodeType::add("object", create);

  SOCKET_NODE(geometry, "Geometry", Geometry::get_node_base_type());
  SOCKET_TRANSFORM(tfm, "Transform", transform_identity());
  SOCKET_UINT(visibility, "Visibility", PATH_RAY_VISIBILITY_OBJECT_ALL);
  SOCKET_COLOR(color, "Color", zero_float3());
  SOCKET_FLOAT(alpha, "Alpha", 0.0f);
  SOCKET_UINT(random_id, "Random ID", 0);
  SOCKET_INT(pass_id, "Pass ID", 0);
  SOCKET_BOOLEAN(use_holdout, "Use Holdout", false);
  SOCKET_BOOLEAN(hide_on_missing_motion, "Hide on Missing Motion", false);
  SOCKET_POINT(dupli_generated, "Dupli Generated", zero_float3());
  SOCKET_POINT2(dupli_uv, "Dupli UV", zero_float2());
  SOCKET_TRANSFORM_ARRAY(motion, "Motion", array<Transform>());
  SOCKET_FLOAT(shadow_terminator_shading_offset, "Shadow Terminator Shading Offset", 0.0f);
  SOCKET_FLOAT(shadow_terminator_geometry_offset, "Shadow Terminator Geometry Offset", 0.1f);
  SOCKET_STRING(asset_name, "Asset Name", ustring());

  SOCKET_BOOLEAN(is_shadow_catcher, "Shadow Catcher", false);

  SOCKET_BOOLEAN(is_caustics_caster, "Cast Shadow Caustics", false);
  SOCKET_BOOLEAN(is_caustics_receiver, "Receive Shadow Caustics", false);

  SOCKET_BOOLEAN(is_bake_target, "Bake Target", false);

  SOCKET_NODE(particle_system, "Particle System", ParticleSystem::get_node_type());
  SOCKET_INT(particle_index, "Particle Index", 0);

  SOCKET_FLOAT(ao_distance, "AO Distance", 0.0f);

  SOCKET_STRING(lightgroup, "Light Group", ustring());
  SOCKET_UINT(receiver_light_set, "Light Set Index", 0);
  SOCKET_UINT64(light_set_membership, "Light Set Membership", LIGHT_LINK_MASK_ALL);
  SOCKET_UINT(blocker_shadow_set, "Shadow Set Index", 0);
  SOCKET_UINT64(shadow_set_membership, "Shadow Set Membership", LIGHT_LINK_MASK_ALL);

  SOCKET_INT(sss_group_id, "SSS Group ID", 0);
  SOCKET_INT(sss_priority, "SSS Priority", 0);

  return type;
}

Object::Object() : Node(get_node_type())
{
  particle_system = nullptr;
  particle_index = 0;
  attr_map_offset = 0;
  bounds = BoundBox::empty;
  intersects_volume = false;
  sss_group_index = 0;
}

Object::~Object() = default;

void Object::update_motion(const Scene::MotionType need_motion)
{
  if (!use_motion()) {
    return;
  }

  bool have_motion = false;

  for (size_t i = 0; i < motion.size(); i++) {
    if (motion[i] == transform_empty()) {
      /* Motion passes enabled for interactive denoising should not cause
       * objects in the current frame to become hidden. */
      if (hide_on_missing_motion && need_motion != Scene::MOTION_PASS_INTERACTIVE) {
        /* Hide objects that have no valid previous or next
         * transform, for example particle that stop existing. It
         * would be better to handle this in the kernel and make
         * objects invisible outside certain motion steps. */
        tfm = transform_empty();
        motion.clear();
        return;
      }

      if (have_motion && i == (motion.size() - 1)) {
        /* Remove last motion when it is not actually set. */
        motion.resize(motion.size() - 1);
        return;
      }

      /* Otherwise just copy center motion. */
      motion[i] = tfm;
    }

    /* Test if any of the transforms are actually different. */
    have_motion = have_motion || motion[i] != tfm;
  }

  /* Clear motion array if there is no actual motion. */
  if (!have_motion) {
    motion.clear();
  }
}

void Object::compute_bounds(bool motion_blur)
{
  const BoundBox mbounds = geometry->bounds;

  if (motion_blur && use_motion()) {
    array<DecomposedTransform> decomp(motion.size());
    transform_motion_decompose(decomp.data(), motion.data(), motion.size());

    bounds = BoundBox::empty;

    /* TODO: this is really terrible. according to PBRT there is a better
     * way to find this iteratively, but did not find implementation yet
     * or try to implement myself */
    for (float t = 0.0f; t < 1.0f; t += (1.0f / 128.0f)) {
      Transform ttfm;

      transform_motion_array_interpolate(&ttfm, decomp.data(), motion.size(), t);
      bounds.grow(mbounds.transformed(&ttfm));
    }
  }
  else {
    /* No motion blur case. */
    if (geometry->transform_applied) {
      bounds = mbounds;
    }
    else {
      bounds = mbounds.transformed(&tfm);
    }
  }

  /* Atelier packed instances: the prototype object stands for N instances;
   * its bounds must cover all of them (the light tree and camera culling
   * rely on object bounds). Embree derives its own per-instance bounds from
   * the shared transform buffer, so this is only for the Cycles side. */
  if (is_packed()) {
    bounds = BoundBox::empty;
    for (const Transform &itfm : instance_tfm) {
      bounds.grow(mbounds.transformed(&itfm));
    }
  }
}

void Object::apply_transform(bool apply_to_motion)
{
  if (!geometry || tfm == transform_identity()) {
    return;
  }

  geometry->apply_transform(tfm, apply_to_motion);

  /* we keep normals pointing in same direction on negative scale, notify
   * geometry about this in it (re)calculates normals */
  if (transform_negative_scale(tfm)) {
    geometry->transform_negative_scaled = true;
  }

  if (bounds.valid()) {
    geometry->compute_bounds();
    compute_bounds(false);
  }

  /* tfm is not reset to identity, all code that uses it needs to check the
   * transform_applied boolean */
}

void Object::tag_update(Scene *scene)
{
  uint32_t flag = ObjectManager::UPDATE_NONE;

  if (is_modified()) {
    flag |= ObjectManager::OBJECT_MODIFIED;

    if (use_holdout_is_modified()) {
      flag |= ObjectManager::HOLDOUT_MODIFIED;
    }

    if (is_shadow_catcher_is_modified()) {
      scene->tag_shadow_catcher_modified();
      flag |= ObjectManager::VISIBILITY_MODIFIED;
    }
  }

  if (geometry) {
    if (tfm_is_modified() || motion_is_modified()) {
      flag |= ObjectManager::TRANSFORM_MODIFIED;
      if (geometry->has_volume) {
        scene->volume_manager->tag_update({this}, flag);
      }
    }

    if (visibility_is_modified() || sss_group_id_is_modified()) {
      flag |= ObjectManager::VISIBILITY_MODIFIED;
    }

    for (Node *node : geometry->get_used_shaders()) {
      Shader *shader = static_cast<Shader *>(node);
      if (shader->emission_sampling != EMISSION_SAMPLING_NONE) {
        scene->light_manager->tag_update(scene, LightManager::EMISSIVE_MESH_MODIFIED);
      }
    }
  }

  scene->camera->need_flags_update = true;
  scene->object_manager->tag_update(scene, flag);
}

bool Object::use_motion() const
{
  return (motion.size() > 1);
}

float Object::motion_time(const int step) const
{
  return (use_motion()) ? 2.0f * step / (motion.size() - 1) - 1.0f : 0.0f;
}

int Object::motion_step(const float time) const
{
  if (use_motion()) {
    for (size_t step = 0; step < motion.size(); step++) {
      if (time == motion_time(step)) {
        return step;
      }
    }
  }

  return -1;
}

bool Object::is_traceable() const
{
  /* Not supported for lights yet. */
  if (geometry->is_light()) {
    return false;
  }
  /* Mesh itself can be empty,can skip all such objects. */
  if (!bounds.valid() || bounds.size() == zero_float3()) {
    return false;
  }
  /* TODO(sergey): Check for mesh vertices/curves. visibility flags. */
  return true;
}

uint Object::visibility_for_tracing() const
{
  assert((visibility & ~uint(PATH_RAY_VISIBILITY_OBJECT_ALL)) == 0);
  return SHADOW_CATCHER_OBJECT_VISIBILITY(is_shadow_catcher, visibility);
}

float Object::compute_volume_step_size(Progress &progress) const
{
  if (geometry->is_light()) {
    /* World volume. */
    assert(static_cast<const Light *>(geometry)->is_background_light());
    for (const Node *node : geometry->get_used_shaders()) {
      const Shader *shader = static_cast<const Shader *>(node);
      if (shader->has_volume) {
        return shader->get_volume_step_rate();
      }
    }
    assert(false);
    return FLT_MAX;
  }

  if (!geometry->is_mesh() && !geometry->is_volume()) {
    return FLT_MAX;
  }

  Mesh *mesh = static_cast<Mesh *>(geometry);

  if (!mesh->has_volume) {
    return FLT_MAX;
  }

  /* Compute step rate from shaders. */
  float step_rate = FLT_MAX;

  for (Node *node : mesh->get_used_shaders()) {
    Shader *shader = static_cast<Shader *>(node);
    if (shader->has_volume) {
      if (shader->has_volume_spatial_varying || shader->has_volume_attribute_dependency) {
        step_rate = fminf(shader->get_volume_step_rate(), step_rate);
      }
    }
  }

  if (step_rate == FLT_MAX) {
    return FLT_MAX;
  }

  /* Compute step size from voxel grids. */
  float step_size = FLT_MAX;

  if (geometry->is_volume()) {
    Volume *volume = static_cast<Volume *>(geometry);

    for (Attribute &attr : volume->attributes.attributes) {
      if (attr.element == ATTR_ELEMENT_VOXEL) {
        ImageHandle &handle = attr.data_voxel_for_write();
        const ImageMetaData &metadata = handle.metadata(progress);
        if (metadata.nanovdb_byte_size == 0) {
          continue;
        }

        /* User specified step size. */
        float voxel_step_size = volume->get_step_size();

        if (voxel_step_size == 0.0f) {
          /* Auto detect step size.
           * Step size is transformed from voxel to world space. */
          Transform voxel_tfm = tfm;
          if (metadata.use_transform_3d) {
            voxel_tfm = tfm * transform_inverse(metadata.transform_3d);
          }
          voxel_step_size = reduce_min(fabs(transform_direction(&voxel_tfm, one_float3())));
        }
        else if (volume->get_object_space()) {
          /* User specified step size in object space. */
          const float3 size = make_float3(voxel_step_size, voxel_step_size, voxel_step_size);
          voxel_step_size = reduce_min(fabs(transform_direction(&tfm, size)));
        }

        if (voxel_step_size > 0.0f) {
          step_size = fminf(voxel_step_size, step_size);
        }
      }
    }
  }

  if (step_size == FLT_MAX) {
    /* Fall back to 1/10th of bounds for procedural volumes. */
    assert(bounds.valid());
    step_size = 0.1f * average(bounds.size());
  }

  step_size *= step_rate;

  return step_size;
}

int Object::get_device_index() const
{
  return index;
}

bool Object::usable_as_light() const
{
  Geometry *geom = get_geometry();
  if (!geom->is_mesh() && !geom->is_volume()) {
    return false;
  }
  /* Atelier packed instances: a packed prototype object stands for N
   * instances; treating it as one light would be wrong, and hdCycles
   * never packs emissive geometry (docs/cycles-instancing.md). */
  if (is_packed()) {
    return false;
  }
  /* Skip non-traceable objects. */
  if (!is_traceable()) {
    return false;
  }
  /* Skip if we are not visible for BSDFs. */
  if (!(get_visibility() & (PATH_RAY_VISIBILITY_DIFFUSE | PATH_RAY_VISIBILITY_GLOSSY |
                            PATH_RAY_VISIBILITY_TRANSMIT | PATH_RAY_VISIBILITY_VOLUME_SCATTER)))
  {
    return false;
  }
  /* Skip if we have no emission shaders. */
  /* TODO(sergey): Ideally we want to avoid such duplicated loop, since it'll
   * iterate all geometry shaders twice (when counting and when calculating
   * triangle area.
   */
  for (Node *node : geom->get_used_shaders()) {
    Shader *shader = static_cast<Shader *>(node);
    if (shader->emission_sampling != EMISSION_SAMPLING_NONE) {
      return true;
    }
  }
  return false;
}

bool Object::has_light_linking() const
{
  if (get_receiver_light_set()) {
    return true;
  }

  if (get_light_set_membership() != LIGHT_LINK_MASK_ALL) {
    return true;
  }

  return false;
}

bool Object::has_shadow_linking() const
{
  if (get_blocker_shadow_set()) {
    return true;
  }

  if (get_shadow_set_membership() != LIGHT_LINK_MASK_ALL) {
    return true;
  }

  return false;
}

void Object::adjust_volume_tfm(Transform &tfm)
{
  if (geometry) {
    if (geometry->is_volume()) {
      /* Slightly offset vertex coordinates to avoid overlapping faces with other volumes or
       * meshes. The proper solution would be to improve intersection in the kernel to support
       * robust handling of multiple overlapping faces or use an all-hit intersection similar to
       * shadows. */
      const uint name_hash = hash_string(name.c_str());
      const float3 offset = transform_direction(&tfm,
                                                make_float3(hash_uint2_to_float(name_hash, 0),
                                                            hash_uint2_to_float(name_hash, 1),
                                                            hash_uint2_to_float(name_hash, 2)) *
                                                    0.001f);
      transform_translate(tfm, offset);
    }
  }
}

void Object::set_tfm(Transform tfm)
{
  adjust_volume_tfm(tfm);
  const SocketType *socket = get_tfm_socket();
  set(*socket, tfm);
}

bool Object::tfm_equals(Transform tfm)
{
  adjust_volume_tfm(tfm);
  return tfm == get_tfm();
}

void Object::set_motion_tfm(Transform tfm, const int step_index)
{
  adjust_volume_tfm(tfm);
  array<Transform> motion = get_motion();
  motion[step_index] = tfm;
  set_motion(motion);
}

/* Object Manager */

ObjectManager::ObjectManager()
{
  update_flags = UPDATE_ALL;
  need_flags_update = true;
}

ObjectManager::~ObjectManager() = default;

void ObjectManager::update_interactive_motion(Scene *scene)
{
  std::atomic<bool> update{false};

  parallel_for(blocked_range<size_t>(0, scene->objects.size(), 32),
               [&](const blocked_range<size_t> &r) {
                 for (size_t i = r.begin(); i != r.end(); i++) {
                   Object *ob = scene->objects[i];

                   const bool use_motion = ob->use_motion();

                   array<Transform> motion = ob->get_motion();
                   if (motion.empty()) {
                     /* Can always store current matrix in motion array with a single element,
                      * since that still causes 'use_motion()' to return false. */
                     motion.resize(1);
                   }
                   motion[0] = ob->tfm;

                   /* Trigger another update if there was motion compared to previous frame, so
                    * that last movement does not stick around. */
                   ob->set_motion(motion);

                   if (use_motion && ob->motion_is_modified()) {
                     update.store(true, std::memory_order_relaxed);
                   }
                 }
               });

  if (update.load(std::memory_order_relaxed)) {
    tag_update(scene, TRANSFORM_MODIFIED);
  }
}

static float object_volume_density(const Transform &tfm, Geometry *geom)
{
  if (geom->is_volume()) {
    /* Volume density automatically adjust to object scale. */
    if (static_cast<Volume *>(geom)->get_object_space()) {
      const float3 unit = normalize(one_float3());
      return 1.0f / len(transform_direction(&tfm, unit));
    }
  }

  return 1.0f;
}

static int object_num_motion_verts(Geometry *geom)
{
  return (geom->is_mesh() || geom->is_volume()) ? static_cast<Mesh *>(geom)->num_verts() :
         geom->is_hair()                        ? static_cast<Hair *>(geom)->num_keys() :
         geom->is_pointcloud()                  ? static_cast<PointCloud *>(geom)->num_points() :
                                                  0;
}

void ObjectManager::device_update_object_transform(UpdateObjectTransformState *state,
                                                   Object *ob,
                                                   bool update_all,
                                                   const Scene *scene)
{
  KernelObject &kobject = state->objects[ob->index];
  Transform *object_motion_pass = state->object_motion_pass;

  Geometry *geom = ob->geometry;
  uint flag = 0;

  /* Compute transformations. */
  const Transform tfm = ob->tfm;
  const Transform itfm = transform_inverse(tfm);

  const float3 color = ob->color;
  const float pass_id = ob->pass_id;
  const float random_number = (float)ob->random_id * (1.0f / (float)0xFFFFFFFF);
  int particle_index = 0;
  if (ob->particle_system) {
    const auto it = state->particle_offset.find(ob->particle_system);
    particle_index = ob->particle_index + ((it != state->particle_offset.end()) ? it->second : 0);
  }

  kobject.tfm = tfm;
  kobject.itfm = itfm;
  /* Atelier packed instances: per-instance transform arrays offset
   * (docs/cycles-instancing.md). The object-level tfm above is the
   * prototype's identity transform. */
  kobject.instance_offset = (uint)ob->instance_offset;
  kobject.color[0] = color.x;
  kobject.color[1] = color.y;
  kobject.color[2] = color.z;
  kobject.alpha = ob->alpha;
  kobject.pass_id = pass_id;
  kobject.random_number = random_number;
  kobject.particle_index = particle_index;
  kobject.motion_offset = 0;
  kobject.position_offset = ATTR_STD_NOT_FOUND;
  kobject.ao_distance = ob->ao_distance;
  kobject.receiver_light_set = ob->receiver_light_set >= LIGHT_LINK_SET_MAX ?
                                   0 :
                                   ob->receiver_light_set;
  kobject.light_set_membership = ob->light_set_membership;
  kobject.blocker_shadow_set = ob->blocker_shadow_set >= LIGHT_LINK_SET_MAX ?
                                   0 :
                                   ob->blocker_shadow_set;
  kobject.shadow_set_membership = ob->shadow_set_membership;

  if (geom->get_use_motion_blur()) {
    state->have_motion.store(true, std::memory_order_relaxed);
  }

  if (transform_negative_scale(tfm)) {
    flag |= SD_OBJECT_NEGATIVE_SCALE;
  }

  if (geom->is_hair()) {
    const Attribute *attr_P = geom->attributes.find(ATTR_STD_POSITION);
    if (attr_P->has_motion()) {
      flag |= SD_OBJECT_HAS_VERTEX_MOTION;
    }
  }
  else if (geom->is_pointcloud()) {
    const PointCloud *pointcloud = static_cast<PointCloud *>(geom);
    if (pointcloud->primitive_type() & PRIMITIVE_GSPLAT) {
      /* NOTE: scale, rotation, and radiance base attributes are required.
       * The value here does not really matter as it'll be overwritten by a proper offset. Keep the
       * initialization to allow catching logical errors with asserts. */
      kobject.gsplat.scale_offset_and_flag = ATTR_STD_NOT_FOUND;
      kobject.gsplat.rotation_offset_and_flag = ATTR_STD_NOT_FOUND;
      kobject.gsplat.radiance_base_offset_and_flag = ATTR_STD_NOT_FOUND;

      kobject.gsplat.radiance_spherical_harmonics_rest_offset = ATTR_STD_NOT_FOUND;
    }
    const Attribute *attr_P = geom->attributes.find(ATTR_STD_POSITION);
    if (attr_P->has_motion()) {
      flag |= SD_OBJECT_HAS_VERTEX_MOTION;
    }
  }
  else if (geom->is_volume()) {
    Volume *volume = static_cast<Volume *>(geom);
    if (volume->attributes.find(ATTR_STD_VOLUME_VELOCITY) && volume->get_velocity_scale() != 0.0f)
    {
      flag |= SD_OBJECT_HAS_VOLUME_MOTION;
      kobject.mesh_volume.volume_velocity_scale = volume->get_velocity_scale();
    }
  }
  else if (geom->is_mesh()) {
    Mesh *mesh = static_cast<Mesh *>(geom);
    const Attribute *attr_P = mesh->attributes.find(ATTR_STD_POSITION);
    const Attribute *subd_attr_P = (mesh->get_subdivision_type() != Mesh::SUBDIVISION_NONE) ?
                                       mesh->subd_attributes.find(ATTR_STD_POSITION) :
                                       nullptr;
    if (attr_P->has_motion() || (subd_attr_P && subd_attr_P->has_motion())) {
      flag |= SD_OBJECT_HAS_VERTEX_MOTION;
    }
    else if (mesh->attributes.find(ATTR_STD_CORNER_NORMAL)) {
      flag |= SD_OBJECT_HAS_CORNER_NORMALS;
    }
  }

  if (state->need_motion == Scene::MOTION_PASS ||
      state->need_motion == Scene::MOTION_PASS_INTERACTIVE)
  {
    /* Clear motion array if there is no actual motion. */
    ob->update_motion(state->need_motion);

    /* Compute motion transforms. */
    Transform tfm_pre;
    Transform tfm_post;
    if (ob->use_motion()) {
      tfm_pre = ob->motion[0];
      tfm_post = ob->motion[ob->motion.size() - 1];
    }
    else {
      tfm_pre = tfm;
      tfm_post = tfm;
    }

    /* Motion transformations, is world/object space depending if mesh
     * comes with deformed position in object space, or if we transform
     * the shading point in world space. */
    if (!(flag & SD_OBJECT_HAS_VERTEX_MOTION)) {
      if (ob->use_motion()) {
        tfm_pre = tfm_pre * itfm;
        tfm_post = tfm_post * itfm;
      }
      else {
        /* Use identity to avoid numerical inaccuracy of tfm * transform_inverse(tfm). */
        tfm_pre = transform_identity();
        tfm_post = transform_identity();
      }
    }

    const int motion_pass_offset = ob->index * OBJECT_MOTION_PASS_SIZE;
    object_motion_pass[motion_pass_offset + 0] = tfm_pre;
    object_motion_pass[motion_pass_offset + 1] = tfm_post;
  }
  else if (state->need_motion == Scene::MOTION_BLUR) {
    if (ob->use_motion()) {
      kobject.motion_offset = state->motion_offset[ob->index];

      /* Decompose transforms for interpolation. */
      if (ob->tfm_is_modified() || ob->motion_is_modified() || update_all) {
        DecomposedTransform *decomp = state->object_motion + kobject.motion_offset;
        transform_motion_decompose(decomp, ob->motion.data(), ob->motion.size());
      }

      flag |= SD_OBJECT_MOTION;
      state->have_motion.store(true, std::memory_order_relaxed);
    }
  }

  /* Dupli object coords and motion info. */
  kobject.dupli_generated[0] = ob->dupli_generated[0];
  kobject.dupli_generated[1] = ob->dupli_generated[1];
  kobject.dupli_generated[2] = ob->dupli_generated[2];
  kobject.dupli_uv[0] = ob->dupli_uv[0];
  kobject.dupli_uv[1] = ob->dupli_uv[1];
  kobject.num_geom_steps = geom->get_motion_steps();
  kobject.num_tfm_steps = ob->motion.size();
  kobject.numverts = object_num_motion_verts(geom);
  if (geom->is_mesh() || geom->is_volume()) {
    kobject.mesh_volume.volume_density = object_volume_density(tfm, geom);
    kobject.mesh_volume.num_prims = static_cast<Mesh *>(geom)->num_triangles();
    kobject.mesh_volume.normal_offset = ATTR_STD_NOT_FOUND;
  }
  kobject.attribute_map_offset = 0;

  if (ob->asset_name_is_modified() || update_all) {
    const uint32_t hash_name = util_murmur_hash3(ob->name.c_str(), ob->name.length(), 0);
    const uint32_t hash_asset = util_murmur_hash3(
        ob->asset_name.c_str(), ob->asset_name.length(), 0);
    kobject.cryptomatte_object = util_hash_to_float(hash_name);
    kobject.cryptomatte_asset = util_hash_to_float(hash_asset);
  }

  kobject.shadow_terminator_shading_offset = 1.0f /
                                             (1.0f - 0.5f * ob->shadow_terminator_shading_offset);
  kobject.shadow_terminator_geometry_offset = ob->shadow_terminator_geometry_offset;

  kobject.visibility = ob->visibility_for_tracing();
  kobject.primitive_type = geom->primitive_type();

  /* Object shadow caustics flag */
  if (ob->is_caustics_caster) {
    flag |= SD_OBJECT_CAUSTICS_CASTER;
  }
  if (ob->is_caustics_receiver) {
    flag |= SD_OBJECT_CAUSTICS_RECEIVER;
  }

  /* Object flag. */
  if (ob->use_holdout) {
    flag |= SD_OBJECT_HOLDOUT_MASK;
  }
  if (!ob->has_explicit_material_binding) {
    flag |= SD_OBJECT_DEFAULT_SURFACE;
  }
  /* Atelier packed instances (docs/cycles-instancing.md). */
  if (ob->is_packed()) {
    flag |= SD_OBJECT_PACKED_INSTANCES;
  }
  state->object_flag[ob->index] = flag;

  /* Have curves. */
  if (geom->is_hair()) {
    state->have_curves.store(true, std::memory_order_relaxed);
  }
  if (geom->is_pointcloud()) {
    state->have_points.store(true, std::memory_order_relaxed);
  }
  if (geom->is_volume()) {
    state->have_volumes.store(true, std::memory_order_relaxed);
  }

  /* Light group. */
  auto it = scene->lightgroups.find(ob->lightgroup);
  if (it != scene->lightgroups.end()) {
    kobject.lightgroup = it->second;
  }
  else {
    kobject.lightgroup = LIGHTGROUP_NONE;
  }
}

void ObjectManager::device_update_prim_offsets(Device * /*device*/,
                                               DeviceScene *dscene,
                                               Scene *scene)
{
  /* Currently only OptiX and BVH2 do not require object_prim_offset (unless light trees are used).
   * While it is possible to save some computation time here and device memory, the logic for it
   * becomes tricky and fragile. */
#if 0
  if (!scene->integrator->get_use_light_tree()) {
    const BVHLayoutMask layout_mask = device->get_bvh_layout_mask(dscene->data.kernel_features);
    if (layout_mask != BVH_LAYOUT_METAL && layout_mask != BVH_LAYOUT_MULTI_METAL &&
        layout_mask != BVH_LAYOUT_MULTI_METAL_EMBREE && layout_mask != BVH_LAYOUT_HIPRT &&
        layout_mask != BVH_LAYOUT_MULTI_HIPRT && layout_mask != BVH_LAYOUT_MULTI_HIPRT_EMBREE)
    {
      return;
    }
  }
#endif

  /* On MetalRT, primitive / curve segment offsets can't be baked at BVH build time. Intersection
   * handlers need to apply the offset manually. */
  uint *object_prim_offset = dscene->object_prim_offset.alloc(scene->objects.size());
  for (Object *ob : scene->objects) {
    uint32_t prim_offset = 0;
    if (Geometry *const geom = ob->geometry) {
      if (geom->is_hair()) {
        prim_offset = ((Hair *)geom)->curve_segment_offset;
      }
      else {
        prim_offset = geom->prim_offset;
      }
    }
    const uint obj_index = ob->get_device_index();
    object_prim_offset[obj_index] = prim_offset;
  }

  dscene->object_prim_offset.copy_to_device();
  dscene->object_prim_offset.clear_modified();
}

static size_t count_packed_instances(Scene *scene)
{
  size_t num_instances = 0;
  for (Object *ob : scene->objects) {
    ob->instance_offset = num_instances;
    num_instances += ob->instance_tfm.size();
  }
  return num_instances;
}

static void fill_packed_instance_transforms(DeviceScene *dscene, const Scene *scene)
{
  Transform *instance_tfm_data = dscene->instance_tfm.data();
  Transform *instance_itfm_data = dscene->instance_itfm.data();
  for (const Object *ob : scene->objects) {
    const size_t count = ob->instance_tfm.size();
    if (count == 0) {
      continue;
    }
    memcpy(instance_tfm_data + ob->instance_offset,
           ob->instance_tfm.data(),
           count * sizeof(Transform));
    /* Atelier patch: inverting millions of per-instance transforms is
     * pure math over disjoint slots — parallelize. */
    parallel_for(blocked_range<size_t>(0, count, 65536), [&](const blocked_range<size_t> &r) {
      for (size_t i = r.begin(); i != r.end(); i++) {
        instance_itfm_data[ob->instance_offset + i] = transform_inverse(ob->instance_tfm[i]);
      }
    });
  }
}

static size_t count_multilevel_static_instances(const CompiledInstancePlan &plan)
{
  size_t count = 0;
  for (const CompiledInstanceGroup &cg : plan.groups) {
    for (const CompiledInstanceEntry &ce : cg.entries) {
      if (ce.num_motion_steps <= 1) {
        count += size_t(ce.instance_count);
      }
    }
  }
  return count;
}

void ObjectManager::device_update_transforms(DeviceScene *dscene, Scene *scene, Progress &progress)
{
  ensure_compiled_instance_plan(scene);

  UpdateObjectTransformState state;
  state.need_motion = scene->need_motion();
  state.have_motion.store(false, std::memory_order_relaxed);
  state.have_curves.store(false, std::memory_order_relaxed);
  state.have_points.store(false, std::memory_order_relaxed);
  state.have_volumes.store(false, std::memory_order_relaxed);
  state.scene = scene;
  state.queue_start_object = 0;

  state.objects = dscene->objects.alloc(scene->objects.size());
  state.object_flag = dscene->object_flag.alloc(scene->objects.size());
  state.object_motion = nullptr;
  state.object_motion_pass = nullptr;

  if (state.need_motion == Scene::MOTION_PASS ||
      state.need_motion == Scene::MOTION_PASS_INTERACTIVE)
  {
    state.object_motion_pass = dscene->object_motion_pass.alloc(OBJECT_MOTION_PASS_SIZE *
                                                                scene->objects.size());
  }
  else if (state.need_motion == Scene::MOTION_BLUR) {
    /* Set object offsets into global object motion array. */
    uint *motion_offsets = state.motion_offset.resize(scene->objects.size());
    uint motion_offset = 0;

    for (Object *ob : scene->objects) {
      *motion_offsets = motion_offset;
      motion_offsets++;

      /* Clear motion array if there is no actual motion. */
      ob->update_motion(state.need_motion);
      motion_offset += ob->motion.size();
    }

    state.object_motion = dscene->object_motion.alloc(motion_offset);
  }

  /* Particle system device offsets
   * 0 is dummy particle, index starts at 1.
   */
  int numparticles = 1;
  for (ParticleSystem *psys : scene->particle_systems) {
    state.particle_offset[psys] = numparticles;
    numparticles += psys->particles.size();
  }

  /* Atelier packed instances: assign per-object offsets into the flat
   * per-instance transform arrays and fill them (docs/cycles-instancing.md).
   * Reserve trailing capacity for multi-level static transforms so
   * device_update_instance_groups() appends without overwriting [0, num_packed). */
  const size_t num_packed = count_packed_instances(scene);
  const size_t num_multilevel_static = count_multilevel_static_instances(
      compiled_instance_plan());
  {
    const size_t total_static = num_packed + num_multilevel_static;
    if (total_static > 0) {
      dscene->instance_tfm.alloc(total_static);
      dscene->instance_itfm.alloc(total_static);
      if (num_packed > 0) {
        fill_packed_instance_transforms(dscene, scene);
      }
    }
    state.have_packed_instances = (num_packed > 0);
  }

  /* as all the arrays are the same size, checking only dscene.objects is sufficient */
  const bool update_all = dscene->objects.need_realloc();

  /* Parallel object update, with grain size to avoid too much threading overhead
   * for individual objects. */
  static const int OBJECTS_PER_TASK = 32;
  parallel_for(blocked_range<size_t>(0, scene->objects.size(), OBJECTS_PER_TASK),
               [&](const blocked_range<size_t> &r) {
                 for (size_t i = r.begin(); i != r.end(); i++) {
                   Object *ob = state.scene->objects[i];
                   device_update_object_transform(&state, ob, update_all, scene);
                 }
               });

  if (progress.get_cancel()) {
    return;
  }

  dscene->objects.copy_to_device_if_modified();
  if (state.have_packed_instances && num_multilevel_static == 0) {
    dscene->instance_tfm.copy_to_device();
    dscene->instance_itfm.copy_to_device();
  }
  if (state.need_motion == Scene::MOTION_PASS ||
      state.need_motion == Scene::MOTION_PASS_INTERACTIVE)
  {
    dscene->object_motion_pass.copy_to_device();
  }
  else if (state.need_motion == Scene::MOTION_BLUR) {
    dscene->object_motion.copy_to_device();
  }

  dscene->data.bvh.have_motion = state.have_motion.load(std::memory_order_relaxed);
  dscene->data.bvh.have_curves = state.have_curves.load(std::memory_order_relaxed);
  dscene->data.bvh.have_points = state.have_points.load(std::memory_order_relaxed);
  dscene->data.bvh.have_volumes = state.have_volumes.load(std::memory_order_relaxed);
  dscene->data.packed_tlas_offset = state.have_packed_instances ? (uint)scene->objects.size() : 0u;

  dscene->objects.clear_modified();
  dscene->object_motion_pass.clear_modified();
  dscene->object_motion.clear_modified();
}

void ObjectManager::device_update(Device *device,
                                  DeviceScene *dscene,
                                  Scene *scene,
                                  Progress &progress)
{
  if (!need_update()) {
    return;
  }

  if (update_flags & (OBJECT_ADDED | OBJECT_REMOVED)) {
    dscene->objects.tag_realloc();
    dscene->object_motion_pass.tag_realloc();
    dscene->object_motion.tag_realloc();
    dscene->object_flag.tag_realloc();
    dscene->object_sss_proxy.tag_realloc();
    dscene->shader_sss_proxy.tag_realloc();
    dscene->sss_group_geom_offset.tag_realloc();
    dscene->sss_group_geom_object.tag_realloc();
    dscene->instance_tfm.tag_realloc();
    dscene->instance_itfm.tag_realloc();
    dscene->instance_entries.tag_realloc();
    dscene->instance_motion.tag_realloc();
    dscene->instance_motion_pass.tag_realloc();
    dscene->instance_shader_overrides.tag_realloc();
    dscene->volume_step_size.tag_realloc();

    /* If objects are added to the scene or deleted, the object indices might change, so we need to
     * update the root indices of the volume octrees. */
    scene->volume_manager->tag_update_indices();
  }

  if (update_flags & HOLDOUT_MODIFIED) {
    dscene->object_flag.tag_modified();
  }

  if (update_flags & PARTICLE_MODIFIED) {
    dscene->objects.tag_modified();
  }

  LOG_INFO << "Total " << scene->objects.size() << " objects.";

  device_free(device, dscene, false);

  if (scene->objects.empty()) {
    dscene->data.bvh.have_multilevel_shadow_linking = 0;
    dscene->data.bvh.max_instance_depth = 0;
    dscene->data.kernel_features &= ~KERNEL_FEATURE_MULTILEVEL_INSTANCING;
    return;
  }

  {
    /* Assign object IDs. */
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->object.times.add_entry({"device_update (assign index)", time});
      }
    });

    int bg_env_index = OBJECT_NONE;
    int bg_fallback_index = OBJECT_NONE;
    const Object *bg_env_object = nullptr;
    const Object *bg_fallback_object = nullptr;
    auto is_better_bg_name = [](const Object *candidate, const Object *current) -> bool {
      if (!current) {
        return true;
      }
      if (candidate->name == current->name) {
        return false;
      }
      const char *ca = candidate->name.c_str();
      const char *cb = current->name.c_str();
      return std::strcmp(ca ? ca : "", cb ? cb : "") < 0;
    };

    int index = 0;
    for (Object *object : scene->objects) {
      object->index = index++;

      /* this is a bit too broad, however a bigger refactor might be needed to properly separate
       * update each type of data (transform, flags, etc.) */
      if (object->is_modified()) {
        dscene->objects.tag_modified();
        dscene->object_motion_pass.tag_modified();
        dscene->object_motion.tag_modified();
        dscene->object_flag.tag_modified();
        dscene->volume_step_size.tag_modified();
      }

      /* Update world object index. Prefer enabled env domes (light_set_membership != 0) over
       * camera-only domes (light_set_membership == 0), matching HdCyclesSession and LightManager. */
      if (!object->get_geometry()->is_light()) {
        continue;
      }

      const Light *light = static_cast<const Light *>(object->get_geometry());
      /* Use !is_zero(strength) (matching Light::has_contribution() and HdCyclesSession) rather
       * than get_is_enabled(), because LightManager::test_enabled_lights() clears is_enabled on
       * active solid-color domes after frame 1 when no background MIS map is needed. */
      if (light->is_background_light() && !is_zero(light->get_strength())) {
        if (object->get_light_set_membership() != 0) {
          if (is_better_bg_name(object, bg_env_object)) {
            bg_env_object = object;
            bg_env_index = object->index;
          }
        }
        else if (is_better_bg_name(object, bg_fallback_object)) {
          bg_fallback_object = object;
          bg_fallback_index = object->index;
        }
      }
    }
    const int bg_index = (bg_env_index != OBJECT_NONE) ? bg_env_index : bg_fallback_index;
    if (bg_index != OBJECT_NONE) {
      dscene->data.background.object_index = bg_index;
    }
  }

  {
    /* set object transform matrices, before applying static transforms */
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->object.times.add_entry(
            {"device_update (copy objects to device)", time});
      }
    });

    progress.set_status("Updating Objects", "Copying Transformations to device");
    device_update_transforms(dscene, scene, progress);
    device_update_subsurface_proxies(dscene, scene);
    device_update_instance_groups(device, dscene, scene, progress);
  }

  for (Object *object : scene->objects) {
    object->clear_modified();
  }
}

namespace {

struct BakedSubsurfaceProxyInfo {
  bool is_translucent = false;
  bool is_opaque = false;
  bool van_de_hulst = true;
  float3 albedo = make_float3(0.5f, 0.5f, 0.5f);
  float3 radius = make_float3(1e-3f, 1e-3f, 1e-3f);
  float anisotropy = 0.0f;
};

static float eval_sss_proxy_float(const ShaderInput *in, const float fallback, int depth = 0)
{
  if (!in || !in->link || depth > 8) {
    return fallback;
  }
  ShaderNode *src = in->link->parent;
  if (!src) {
    return fallback;
  }
  if (src->type == ValueNode::get_node_type()) {
    return static_cast<ValueNode *>(src)->get_value();
  }
  if (src->type == ColorNode::get_node_type()) {
    return average(static_cast<ColorNode *>(src)->get_value());
  }
  return fallback;
}

static float3 eval_sss_proxy_float3(const ShaderInput *in, const float3 fallback, int depth = 0)
{
  if (!in || !in->link || depth > 8) {
    return fallback;
  }
  ShaderNode *src = in->link->parent;
  if (!src) {
    return fallback;
  }
  if (src->type == ColorNode::get_node_type()) {
    return static_cast<ColorNode *>(src)->get_value();
  }
  if (src->type == ValueNode::get_node_type()) {
    const float v = static_cast<ValueNode *>(src)->get_value();
    return make_float3(v, v, v);
  }
  if (src->type == CombineXYZNode::get_node_type()) {
    CombineXYZNode *c = static_cast<CombineXYZNode *>(src);
    return make_float3(eval_sss_proxy_float(c->input("X"), c->get_x(), depth + 1),
                       eval_sss_proxy_float(c->input("Y"), c->get_y(), depth + 1),
                       eval_sss_proxy_float(c->input("Z"), c->get_z(), depth + 1));
  }
  if (src->type == MixColorNode::get_node_type()) {
    MixColorNode *m = static_cast<MixColorNode *>(src);
    if (m->get_blend_type() == NODE_MIX_BLEND) {
      const float fac = clamp(
          eval_sss_proxy_float(m->input("Factor"), m->get_fac(), depth + 1), 0.0f, 1.0f);
      const float3 a = eval_sss_proxy_float3(m->input("A"), m->get_a(), depth + 1);
      const float3 b = eval_sss_proxy_float3(m->input("B"), m->get_b(), depth + 1);
      return mix(a, b, fac);
    }
  }
  return fallback;
}

static bool extract_sss_proxy_from_node(ShaderNode *node,
                                        BakedSubsurfaceProxyInfo &info,
                                        int depth = 0)
{
  if (!node || depth > 16) {
    return false;
  }

  if (node->type == PrincipledBsdfNode::get_node_type()) {
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(node);
    const ShaderInput *sss_w_in = p->input("Subsurface Weight");
    const float sss_w = eval_sss_proxy_float(sss_w_in, p->get_subsurface_weight());
    const bool has_sss = (sss_w > 0.0f) ||
                         (sss_w_in && sss_w_in->link &&
                          sss_w_in->link->parent->type != ValueNode::get_node_type());
    const float3 base_color = saturate(
        eval_sss_proxy_float3(p->input("Base Color"), p->get_base_color()));
    if (has_sss) {
      info.is_translucent = true;
      info.is_opaque = false;
      info.van_de_hulst = (p->get_subsurface_method() == CLOSURE_BSSRDF_RANDOM_WALK_ID);
      info.albedo = base_color;
      const float3 rad = eval_sss_proxy_float3(p->input("Subsurface Radius"),
                                               p->get_subsurface_radius());
      const float scale = eval_sss_proxy_float(p->input("Subsurface Scale"),
                                               p->get_subsurface_scale());
      info.radius = max(rad * scale, make_float3(1e-5f, 1e-5f, 1e-5f));
      info.anisotropy = clamp(
          eval_sss_proxy_float(p->input("Subsurface Anisotropy"), p->get_subsurface_anisotropy()),
          -0.99f,
          0.99f);
      return true;
    }
    info.is_translucent = false;
    info.is_opaque = true;
    info.albedo = base_color;
    return true;
  }

  if (node->type == OpenPBRBsdfNode::get_node_type()) {
    OpenPBRBsdfNode *p = static_cast<OpenPBRBsdfNode *>(node);
    const ShaderInput *sss_w_in = p->input("Subsurface Weight");
    const float sss_w = eval_sss_proxy_float(sss_w_in, p->get_subsurface_weight());
    const bool has_sss = (sss_w > 0.0f) ||
                         (sss_w_in && sss_w_in->link &&
                          sss_w_in->link->parent->type != ValueNode::get_node_type());
    const float base_weight = clamp(
        eval_sss_proxy_float(p->input("Base Weight"), p->get_base_weight()), 0.0f, 1.0f);
    const float3 base_color = saturate(eval_sss_proxy_float3(p->input("Base Color"),
                                                             p->get_base_color())) *
                              base_weight;
    const float3 subsurface_color = saturate(
        eval_sss_proxy_float3(p->input("Subsurface Color"), p->get_subsurface_color()));

    if (has_sss) {
      const ShaderInput *thin_wall_in = p->input("Geometry Thin Walled");
      const bool thin_wall = thin_wall_in && !thin_wall_in->link && p->get_geometry_thin_walled();
      if (thin_wall) {
        /* Thin-wall OpenPBR uses surface lobes, not a cross-object BSSRDF proxy. */
        info.is_translucent = false;
        info.is_opaque = true;
        info.albedo = subsurface_color;
        return true;
      }

      info.is_translucent = true;
      info.is_opaque = false;
      info.van_de_hulst = true;
      info.albedo = subsurface_color;
      const float radius = eval_sss_proxy_float(p->input("Subsurface Radius"),
                                                p->get_subsurface_radius());
      const float3 radius_scale = saturate(eval_sss_proxy_float3(
          p->input("Subsurface Radius Scale"), p->get_subsurface_radius_scale()));
      info.radius = max(make_float3(radius) * radius_scale, make_float3(1e-5f, 1e-5f, 1e-5f));
      info.anisotropy = clamp(eval_sss_proxy_float(p->input("Subsurface Scatter Anisotropy"),
                                                   p->get_subsurface_scatter_anisotropy()),
                              -0.99f,
                              0.99f);
      return true;
    }

    info.is_translucent = false;
    info.is_opaque = true;
    info.albedo = base_color;
    return true;
  }

  if (node->type == SubsurfaceScatteringNode::get_node_type()) {
    SubsurfaceScatteringNode *s = static_cast<SubsurfaceScatteringNode *>(node);
    info.is_translucent = true;
    info.is_opaque = false;
    info.van_de_hulst = (s->get_method() == CLOSURE_BSSRDF_RANDOM_WALK_ID);
    info.albedo = saturate(eval_sss_proxy_float3(s->input("Color"), s->get_color()));
    const float3 rad = eval_sss_proxy_float3(s->input("Radius"), s->get_radius());
    const float scale = eval_sss_proxy_float(s->input("Scale"), s->get_scale());
    info.radius = max(rad * scale, make_float3(1e-5f, 1e-5f, 1e-5f));
    info.anisotropy = clamp(eval_sss_proxy_float(s->input("Anisotropy"),
                                                 s->get_subsurface_anisotropy()),
                            -0.99f,
                            0.99f);
    return true;
  }

  if (node->type == HoldoutNode::get_node_type()) {
    info.is_translucent = false;
    info.is_opaque = true;
    info.albedo = zero_float3();
    return true;
  }

  if (node->type == DiffuseBsdfNode::get_node_type() ||
      node->type == GlossyBsdfNode::get_node_type())
  {
    BsdfNode *b = static_cast<BsdfNode *>(node);
    info.is_translucent = false;
    info.is_opaque = true;
    info.albedo = saturate(eval_sss_proxy_float3(b->input("Color"), b->get_color()));
    return true;
  }

  if (node->type == MixClosureNode::get_node_type()) {
    MixClosureNode *m = static_cast<MixClosureNode *>(node);
    ShaderInput *c1 = m->input("Closure1");
    ShaderInput *c2 = m->input("Closure2");
    BakedSubsurfaceProxyInfo i1, i2;
    const bool ok1 = c1 && c1->link && extract_sss_proxy_from_node(c1->link->parent, i1, depth + 1);
    const bool ok2 = c2 && c2->link && extract_sss_proxy_from_node(c2->link->parent, i2, depth + 1);
    if (ok1 && i1.is_translucent) {
      info = i1;
      return true;
    }
    if (ok2 && i2.is_translucent) {
      info = i2;
      return true;
    }
    if (ok1 && ok2) {
      const float fac = clamp(m->get_fac(), 0.0f, 1.0f);
      info.is_opaque = true;
      info.albedo = mix(i1.albedo, i2.albedo, fac);
      return true;
    }
    if (ok1) {
      info = i1;
      return true;
    }
    if (ok2) {
      info = i2;
      return true;
    }
    return false;
  }

  if (node->type == AddClosureNode::get_node_type()) {
    AddClosureNode *a = static_cast<AddClosureNode *>(node);
    ShaderInput *c1 = a->input("Closure1");
    ShaderInput *c2 = a->input("Closure2");
    BakedSubsurfaceProxyInfo i1, i2;
    const bool ok1 = c1 && c1->link && extract_sss_proxy_from_node(c1->link->parent, i1, depth + 1);
    const bool ok2 = c2 && c2->link && extract_sss_proxy_from_node(c2->link->parent, i2, depth + 1);
    if (ok1 && i1.is_translucent) {
      info = i1;
      return true;
    }
    if (ok2 && i2.is_translucent) {
      info = i2;
      return true;
    }
    if (ok1) {
      info = i1;
      return true;
    }
    if (ok2) {
      info = i2;
      return true;
    }
    return false;
  }

  /* Generic BSDF fallback: try reading Color socket if present. */
  if (ShaderInput *color_in = node->input("Color")) {
    info.is_translucent = false;
    info.is_opaque = true;
    info.albedo = saturate(node->get_float3(color_in->socket_type));
    return true;
  }

  return false;
}

static void bake_sss_remap_chiang(
    const float albedo, const float d, const float g, float &sigma_t, float &alpha)
{
  const float g2 = g * g;
  const float g3 = g2 * g;
  const float g4 = g3 * g;
  const float g5 = g4 * g;
  const float g6 = g5 * g;
  const float g7 = g6 * g;

  const float A = 1.8260523782f + -1.28451056436f * g + -1.79904629312f * g2 +
                  9.19393289202f * g3 + -22.8215585862f * g4 + 32.0234874259f * g5 +
                  -23.6264803333f * g6 + 7.21067002658f * g7;
  const float B = 4.98511194385f +
                  0.127355959438f *
                      expf(31.1491581433f * g + -201.847017512f * g2 + 841.576016723f * g3 +
                           -2018.09288505f * g4 + 2731.71560286f * g5 + -1935.41424244f * g6 +
                           559.009054474f * g7);
  const float C = 1.09686102424f + -0.394704063468f * g + 1.05258115941f * g2 +
                  -8.83963712726f * g3 + 28.8643230661f * g4 + -46.8802913581f * g5 +
                  38.5402837518f * g6 + -12.7181042538f * g7;
  const float D = 0.496310210422f + 0.360146581622f * g + -2.15139309747f * g2 +
                  17.8896899217f * g3 + -55.2984010333f * g4 + 82.065982243f * g5 +
                  -58.5106008578f * g6 + 15.8478295021f * g7;
  const float E = 4.23190299701f +
                  0.00310603949088f *
                      expf(76.7316253952f * g + -594.356773233f * g2 + 2448.8834203f * g3 +
                           -5576.68528998f * g4 + 7116.60171912f * g5 + -4763.54467887f * g6 +
                           1303.5318055f * g7);
  const float F = 2.40602999408f + -2.51814844609f * g + 9.18494908356f * g2 +
                  -79.2191708682f * g3 + 259.082868209f * g4 + -403.613804597f * g5 +
                  302.85712436f * g6 + -87.4370473567f * g7;

  const float blend = powf(albedo, 0.25f);
  alpha = (1.0f - blend) * A * powf(atanf(B * albedo), C) +
          blend * D * powf(atanf(E * albedo), F);
  alpha = clamp(alpha, 0.0f, 0.999999f);
  const float sigma_t_prime = 1.0f / fmaxf(d, 1e-16f);
  sigma_t = sigma_t_prime / (1.0f - g);
}

static void bake_sss_remap_vdh(
    const float3 color, const float3 radius, const float g, float3 &sigma_t, float3 &alpha)
{
  auto remap_c = [g](const float c) -> float {
    const float s = 4.20863f * c - sqrtf(9.59217f + 41.6808f * c + 17.7126f * c * c) + 4.09712f;
    const float s_sq = s * s;
    const float denom = 1.0f - g * s_sq;
    return clamp((denom != 0.0f) ? ((1.0f - s_sq) / denom) : 0.0f, 0.0f, 0.999999f);
  };
  alpha = make_float3(remap_c(color.x), remap_c(color.y), remap_c(color.z));
  sigma_t = make_float3(1.0f / fmaxf(radius.x, 1e-16f),
                        1.0f / fmaxf(radius.y, 1e-16f),
                        1.0f / fmaxf(radius.z, 1e-16f));
}

static KernelSubsurfaceProxy make_default_subsurface_proxy()
{
  KernelSubsurfaceProxy proxy{};
  proxy.group_index = 0;
  proxy.priority = 0;
  proxy.sigma_t = float3_to_packed_half3(make_float3(10.0f, 10.0f, 10.0f));
  proxy.c0 = 128;
  proxy.c1 = 128;
  proxy.c2 = 128;
  proxy.anisotropy = 0;
  proxy.flags = SUBSURFACE_PROXY_OPAQUE;
  return proxy;
}

static KernelSubsurfaceProxy bake_shader_subsurface_proxy(const Shader *shader)
{
  KernelSubsurfaceProxy proxy = make_default_subsurface_proxy();
  if (!shader || !shader->graph || !shader->graph->output()) {
    return proxy;
  }

  ShaderInput *surf = shader->graph->output()->input("Surface");
  BakedSubsurfaceProxyInfo info;
  if (surf && surf->link && extract_sss_proxy_from_node(surf->link->parent, info)) {
    if (info.is_translucent) {
      proxy.flags = SUBSURFACE_PROXY_TRANSLUCENT |
                    (info.van_de_hulst ? SUBSURFACE_PROXY_VAN_DE_HULST : 0);
      float3 sigma_t, alpha;
      const bool use_vdh = info.van_de_hulst || (info.anisotropy < 0.0f);
      if (use_vdh) {
        bake_sss_remap_vdh(info.albedo, info.radius, info.anisotropy, sigma_t, alpha);
      }
      else {
        bake_sss_remap_chiang(info.albedo.x, info.radius.x, info.anisotropy, sigma_t.x, alpha.x);
        bake_sss_remap_chiang(info.albedo.y, info.radius.y, info.anisotropy, sigma_t.y, alpha.y);
        bake_sss_remap_chiang(info.albedo.z, info.radius.z, info.anisotropy, sigma_t.z, alpha.z);
      }
      sigma_t = clamp(
          sigma_t, make_float3(1e-4f, 1e-4f, 1e-4f), make_float3(65504.0f, 65504.0f, 65504.0f));
      alpha = clamp(
          alpha, make_float3(1e-4f, 1e-4f, 1e-4f), make_float3(0.999999f, 0.999999f, 0.999999f));
      proxy.sigma_t = float3_to_packed_half3(sigma_t);
      /* Nonlinear sqrt(1 - alpha) quantization preserves ~1.5e-5 precision near alpha -> 1. */
      proxy.c0 = uint8_t(clamp(int(std::lround(sqrtf(1.0f - alpha.x) * 255.0f)), 0, 255));
      proxy.c1 = uint8_t(clamp(int(std::lround(sqrtf(1.0f - alpha.y) * 255.0f)), 0, 255));
      proxy.c2 = uint8_t(clamp(int(std::lround(sqrtf(1.0f - alpha.z) * 255.0f)), 0, 255));
      proxy.anisotropy = int8_t(clamp(int(std::lround(info.anisotropy * 127.0f)), -127, 127));
    }
    else {
      proxy.flags = SUBSURFACE_PROXY_OPAQUE;
      proxy.c0 = uint8_t(clamp(int(std::lround(info.albedo.x * 255.0f)), 0, 255));
      proxy.c1 = uint8_t(clamp(int(std::lround(info.albedo.y * 255.0f)), 0, 255));
      proxy.c2 = uint8_t(clamp(int(std::lround(info.albedo.z * 255.0f)), 0, 255));
    }
  }
  return proxy;
}

static KernelSubsurfaceProxy bake_object_subsurface_proxy(
    const Object *ob,
    const KernelSubsurfaceProxy *shader_proxies,
    const size_t num_shader_proxies)
{
  KernelSubsurfaceProxy proxy = make_default_subsurface_proxy();
  Geometry *geom = ob->get_geometry();
  if (ob->sss_group_index != 0 && geom) {
    /* Prefer the first translucent shader on multi-material meshes as the per-object fallback
     * (per-triangle hits resolve the exact face shader directly via shader_sss_proxy). */
    const KernelSubsurfaceProxy *first_valid = nullptr;
    const KernelSubsurfaceProxy *first_translucent = nullptr;
    for (Node *node : geom->get_used_shaders()) {
      if (!node) {
        continue;
      }
      const Shader *sh = static_cast<const Shader *>(node);
      if (sh->id >= 0 && size_t(sh->id) < num_shader_proxies) {
        const KernelSubsurfaceProxy *sp = &shader_proxies[sh->id];
        if (!first_valid) {
          first_valid = sp;
        }
        if ((sp->flags & SUBSURFACE_PROXY_TRANSLUCENT) != 0) {
          first_translucent = sp;
          break;
        }
      }
    }
    if (first_translucent) {
      proxy = *first_translucent;
    }
    else if (first_valid) {
      proxy = *first_valid;
    }
  }
  proxy.group_index = ob->sss_group_index;
  proxy.priority = int16_t(clamp(ob->get_sss_priority(), -32768, 32767));
  return proxy;
}

}  // namespace

void ObjectManager::device_update_subsurface_proxies(DeviceScene *dscene, Scene *scene)
{
  /* Count traceable non-packed mesh members per positive sss_group_id. */
  auto object_is_sss_group_mesh = [](const Object *ob) -> bool {
    if (ob->sss_group_id <= 0 || ob->is_packed() || !ob->geometry || !ob->geometry->is_mesh() ||
        ob->visibility_for_tracing() == 0)
    {
      return false;
    }
    const Mesh *mesh = static_cast<const Mesh *>(ob->geometry);
    /* Accept both triangle meshes and subdivision meshes (tessellated later in
     * GeometryManager::device_update before BVH / group-BLAS builds run). */
    return (mesh->num_triangles() > 0) || (mesh->get_num_subd_faces() > 0);
  };

  map<int, int> group_member_counts;
  for (Object *ob : scene->objects) {
    ob->sss_group_index = 0;
    if (object_is_sss_group_mesh(ob)) {
      group_member_counts[ob->sss_group_id]++;
    }
  }

  /* Assign contiguous 1-based group indices only for groups with >= 2 members.
   * Singleton groups keep group_index == 0 (zero-overhead single-BLAS fast path). */
  map<int, uint16_t> group_id_to_index;
  uint16_t next_group_index = 1;
  for (const auto &kv : group_member_counts) {
    if (kv.second >= 2 && next_group_index < 65535) {
      group_id_to_index[kv.first] = next_group_index++;
    }
  }

  const int num_groups = int(next_group_index) - 1;
  dscene->data.bvh.have_sss_groups = (num_groups > 0) ? 1 : 0;

  if (num_groups == 0) {
    dscene->object_sss_proxy.free();
    dscene->shader_sss_proxy.free();
    dscene->sss_group_geom_offset.free();
    dscene->sss_group_geom_object.free();
    return;
  }

  for (Object *ob : scene->objects) {
    if (object_is_sss_group_mesh(ob)) {
      auto it = group_id_to_index.find(ob->sss_group_id);
      if (it != group_id_to_index.end()) {
        ob->sss_group_index = it->second;
      }
    }
  }

  /* Build geometry_id -> object_id lookup table for 1-level multi-geometry MetalRT group BLASes
   * (exact scene->objects iteration order per group). */
  vector<int> group_offsets(num_groups, 0);
  vector<int> group_objects;
  for (int g = 1; g <= num_groups; ++g) {
    group_offsets[g - 1] = (int)group_objects.size();
    for (Object *ob : scene->objects) {
      if (ob->sss_group_index == uint16_t(g)) {
        group_objects.push_back(ob->index);
      }
    }
  }

  int *offsets_dev = dscene->sss_group_geom_offset.alloc(group_offsets.size());
  memcpy(offsets_dev, group_offsets.data(), group_offsets.size() * sizeof(int));
  dscene->sss_group_geom_offset.copy_to_device();
  dscene->sss_group_geom_offset.clear_modified();

  int *objects_dev = dscene->sss_group_geom_object.alloc(group_objects.size());
  memcpy(objects_dev, group_objects.data(), group_objects.size() * sizeof(int));
  dscene->sss_group_geom_object.copy_to_device();
  dscene->sss_group_geom_object.clear_modified();

  size_t num_shader_proxies = scene->shaders.size();
  for (const Shader *sh : scene->shaders) {
    if (sh && sh->id >= 0 && size_t(sh->id + 1) > num_shader_proxies) {
      num_shader_proxies = size_t(sh->id + 1);
    }
  }
  if (num_shader_proxies == 0) {
    num_shader_proxies = 1;
  }
  KernelSubsurfaceProxy *shader_proxies = dscene->shader_sss_proxy.alloc(num_shader_proxies);
  for (size_t i = 0; i < num_shader_proxies; ++i) {
    shader_proxies[i] = make_default_subsurface_proxy();
  }
  for (const Shader *sh : scene->shaders) {
    if (sh && sh->id >= 0 && size_t(sh->id) < num_shader_proxies) {
      shader_proxies[sh->id] = bake_shader_subsurface_proxy(sh);
    }
  }
  dscene->shader_sss_proxy.copy_to_device();
  dscene->shader_sss_proxy.clear_modified();

  KernelSubsurfaceProxy *proxies = dscene->object_sss_proxy.alloc(scene->objects.size());
  for (Object *ob : scene->objects) {
    proxies[ob->index] = bake_object_subsurface_proxy(ob, shader_proxies, num_shader_proxies);
  }
  dscene->object_sss_proxy.copy_to_device();
  dscene->object_sss_proxy.clear_modified();
}

bool ObjectManager::ensure_compiled_instance_plan(Scene *scene)
{
  if (!compiled_instance_plan_) {
    compiled_instance_plan_ = make_unique<CompiledInstancePlan>();
  }
  if (instance_plan_valid_) {
    return instance_plan_ok_;
  }

  if (scene->instance_groups.empty()) {
    *compiled_instance_plan_ = CompiledInstancePlan();
    instance_plan_valid_ = true;
    instance_plan_ok_ = true;
    return true;
  }

  vector<InstanceGroup *> authored;
  authored.reserve(scene->instance_groups.size());
  for (InstanceGroup *group : scene->instance_groups) {
    if (group != nullptr) {
      authored.push_back(group);
    }
  }

  InstanceCompilePolicy policy;
  if (const char *env_max_depth = std::getenv("HD_CYCLES_MULTILEVEL_MAX_DEPTH")) {
    const int parsed = std::atoi(env_max_depth);
    if (parsed >= 1) {
      policy.max_depth = min(policy.max_depth, min(parsed, MAX_INSTANCE_LEVELS));
    }
  }
#ifdef WITH_EMBREE
  const BVHLayout resolved_layout = (scene->device != nullptr) ?
                                        BVHParams::best_bvh_layout(
                                            scene->params.bvh_layout,
                                            scene->device->get_bvh_layout_mask(0)) :
                                        scene->params.bvh_layout;
  if (resolved_layout == BVH_LAYOUT_EMBREE) {
    policy.max_depth = min(policy.max_depth, int(RTC_MAX_INSTANCE_LEVEL_COUNT));
  }
#endif
  const bool ok = compile_instance_groups(authored, policy, *compiled_instance_plan_);
  if (!ok) {
    LOG_ERROR << "Failed to compile InstanceGroup DAG (cycle detected); disabling multi-level "
                 "instancing.";
    *compiled_instance_plan_ = CompiledInstancePlan();
  }
  instance_plan_valid_ = true;
  instance_plan_ok_ = ok;
  return ok;
}

const CompiledInstancePlan &ObjectManager::compiled_instance_plan() const
{
  if (!compiled_instance_plan_) {
    static const CompiledInstancePlan kEmptyPlan;
    return kEmptyPlan;
  }
  return *compiled_instance_plan_;
}

void ObjectManager::device_update_instance_groups(Device * /*device*/,
                                                  DeviceScene *dscene,
                                                  Scene *scene,
                                                  Progress &progress)
{
  ensure_compiled_instance_plan(scene);
  const CompiledInstancePlan &plan = compiled_instance_plan();
  const size_t num_packed = count_packed_instances(scene);

  if (plan.total_entry_count == 0) {
    dscene->instance_entries.free();
    dscene->instance_motion.free();
    dscene->instance_motion_pass.free();
    dscene->instance_shader_overrides.free();
    if (num_packed == 0) {
      dscene->instance_tfm.free();
      dscene->instance_itfm.free();
    }
    dscene->data.bvh.have_multilevel_shadow_linking = 0;
    dscene->data.bvh.max_instance_depth = 0;
    dscene->data.kernel_features &= ~KERNEL_FEATURE_MULTILEVEL_INSTANCING;
    return;
  }

  const Scene::MotionType need_motion = scene->need_motion();
  const bool want_motion_pass = (need_motion == Scene::MOTION_PASS ||
                                 need_motion == Scene::MOTION_PASS_INTERACTIVE);

  const size_t num_multilevel_static = count_multilevel_static_instances(plan);
  const size_t total_static = num_packed + num_multilevel_static;
  size_t num_motion_transforms = 0;
  size_t num_motion_pass_transforms = 0;
  size_t num_shader_override_slots = 0;
  bool any_entry_has_attributes = false;

  for (const CompiledInstanceGroup &cg : plan.groups) {
    for (const CompiledInstanceEntry &ce : cg.entries) {
      if (ce.num_motion_steps > 1) {
        num_motion_transforms += size_t(ce.instance_count) * size_t(ce.num_motion_steps);
        if (want_motion_pass) {
          num_motion_pass_transforms += size_t(ce.instance_count) * OBJECT_MOTION_PASS_SIZE;
        }
      }
      for (const Shader *sh : ce.instance_shader_overrides) {
        if (sh != nullptr) {
          num_shader_override_slots += size_t(ce.instance_count);
          break;
        }
      }
      if (!any_entry_has_attributes && ce.source_group != nullptr && ce.source_entry_index >= 0 &&
          size_t(ce.source_entry_index) < ce.source_group->entries.size() &&
          !ce.source_group->entries[ce.source_entry_index].attributes.attributes.empty())
      {
        any_entry_has_attributes = true;
      }
    }
  }

  if (total_static > 0) {
    if (dscene->instance_tfm.size() != total_static) {
      dscene->instance_tfm.alloc(total_static);
      dscene->instance_itfm.alloc(total_static);
      if (num_packed > 0) {
        fill_packed_instance_transforms(dscene, scene);
      }
    }
  }
  else {
    dscene->instance_tfm.free();
    dscene->instance_itfm.free();
  }

  KernelInstanceEntry *kentries = dscene->instance_entries.alloc(plan.total_entry_count);
  DecomposedTransform *motion_data = (num_motion_transforms > 0) ?
                                         dscene->instance_motion.alloc(num_motion_transforms) :
                                         nullptr;
  if (num_motion_transforms == 0) {
    dscene->instance_motion.free();
  }

  Transform *motion_pass_data = (num_motion_pass_transforms > 0) ?
                                    dscene->instance_motion_pass.alloc(
                                        num_motion_pass_transforms) :
                                    nullptr;
  if (num_motion_pass_transforms == 0) {
    dscene->instance_motion_pass.free();
  }

  int *shader_overrides_data = (num_shader_override_slots > 0) ?
                                   dscene->instance_shader_overrides.alloc(
                                       num_shader_override_slots) :
                                   nullptr;
  if (num_shader_override_slots == 0) {
    dscene->instance_shader_overrides.free();
  }

  Transform *static_tfm_data = (total_static > 0) ? dscene->instance_tfm.data() : nullptr;
  Transform *static_itfm_data = (total_static > 0) ? dscene->instance_itfm.data() : nullptr;

  size_t static_cursor = num_packed;
  size_t motion_cursor = 0;
  size_t motion_pass_cursor = 0;
  size_t shader_override_cursor = 0;
  bool have_multilevel_shadow_linking = false;

  for (const CompiledInstanceGroup &cg : plan.groups) {
    if (progress.get_cancel()) {
      return;
    }
    for (const CompiledInstanceEntry &ce : cg.entries) {
      assert(ce.entry_id < plan.total_entry_count);
      KernelInstanceEntry &kentry = kentries[ce.entry_id];
      kentry = {};
      kentry.attribute_map_offset = uint(ATTR_STD_NOT_FOUND);
      kentry.motion_pass_offset = 0xFFFFFFFFu;
      kentry.shader_override_index = -1;
      kentry.num_motion_steps = (ce.num_motion_steps > 1) ? ce.num_motion_steps : uint16_t(1);
      kentry.instance_count = ce.instance_count;
      kentry.ias_instance_base = ce.ias_instance_base;
      kentry.leaf_object_index = (ce.child_type == InstanceEntry::CHILD_OBJECT &&
                                  ce.child != nullptr) ?
                                     static_cast<const Object *>(ce.child)->index :
                                     OBJECT_NONE;

      if (ce.num_motion_steps > 1) {
        const size_t steps = size_t(ce.num_motion_steps);
        const size_t count = size_t(ce.instance_count);
        assert(ce.transforms.size() == count * steps);
        kentry.tfm_offset = uint(motion_cursor);

        parallel_for(blocked_range<size_t>(0, count, 4096), [&](const blocked_range<size_t> &r) {
          for (size_t inst = r.begin(); inst != r.end(); ++inst) {
            transform_motion_decompose(motion_data + motion_cursor + inst * steps,
                                       ce.transforms.data() + inst * steps,
                                       steps);
          }
        });
        motion_cursor += count * steps;

        if (want_motion_pass) {
          kentry.motion_pass_offset = uint(motion_pass_cursor);
          for (size_t inst = 0; inst < count; ++inst) {
            const Transform *src = ce.transforms.data() + inst * steps;
            Transform *dst = motion_pass_data + motion_pass_cursor +
                             inst * OBJECT_MOTION_PASS_SIZE;
            dst[0] = src[0];
            dst[1] = src[steps - 1];
          }
          motion_pass_cursor += count * OBJECT_MOTION_PASS_SIZE;
        }
      }
      else {
        const size_t count = size_t(ce.instance_count);
        assert(ce.transforms.size() == count);
        kentry.tfm_offset = uint(static_cursor);
        if (count > 0) {
          memcpy(static_tfm_data + static_cursor, ce.transforms.data(), count * sizeof(Transform));
          parallel_for(blocked_range<size_t>(0, count, 65536),
                       [&](const blocked_range<size_t> &r) {
                         for (size_t i = r.begin(); i != r.end(); ++i) {
                           static_itfm_data[static_cursor + i] = transform_inverse(
                               ce.transforms[i]);
                         }
                       });
        }
        static_cursor += count;
      }

      bool has_per_instance_shader = false;
      for (const Shader *sh : ce.instance_shader_overrides) {
        if (sh != nullptr) {
          has_per_instance_shader = true;
          break;
        }
      }
      if (has_per_instance_shader) {
        kentry.shader_override_index = -2;
        kentry.shader_override_offset = uint(shader_override_cursor);
        for (size_t i = 0; i < size_t(ce.instance_count); ++i) {
          const Shader *sh = (i < ce.instance_shader_overrides.size() &&
                              ce.instance_shader_overrides[i] != nullptr) ?
                                 ce.instance_shader_overrides[i] :
                                 ce.group_shader_override;
          shader_overrides_data[shader_override_cursor + i] = (sh != nullptr) ? int(sh->id) : -1;
        }
        shader_override_cursor += size_t(ce.instance_count);
      }
      else if (ce.group_shader_override != nullptr) {
        kentry.shader_override_index = int(ce.group_shader_override->id);
        kentry.shader_override_offset = 0;
      }

      if (ce.shader_override_strength != 0 && kentry.shader_override_index != -1) {
        kentry.flags |= INSTANCE_ENTRY_STRONGER_SHADER;
      }
      if (ce.pass_id != 0) {
        kentry.flags |= INSTANCE_ENTRY_OVERRIDE_PASS_ID;
        kentry.pass_id = ce.pass_id;
      }
      if (ce.has_receiver_light_set_override) {
        kentry.flags |= INSTANCE_ENTRY_OVERRIDE_LIGHT_SET;
        kentry.receiver_light_set = (ce.receiver_light_set >= LIGHT_LINK_SET_MAX) ?
                                        0u :
                                        ce.receiver_light_set;
      }
      if (ce.has_blocker_shadow_set_override) {
        kentry.flags |= INSTANCE_ENTRY_OVERRIDE_SHADOW_SET;
        kentry.blocker_shadow_set = (ce.blocker_shadow_set >= LIGHT_LINK_SET_MAX) ?
                                        0u :
                                        ce.blocker_shadow_set;
        have_multilevel_shadow_linking = true;
      }
    }
  }

  assert(static_cursor == total_static);
  assert(motion_cursor == num_motion_transforms);
  assert(motion_pass_cursor == num_motion_pass_transforms);
  assert(shader_override_cursor == num_shader_override_slots);

  if (any_entry_has_attributes) {
    /* GeometryManager::device_update_attributes() writes per-entry attribute maps
     * and updates KernelInstanceEntry::attribute_map_offset. */
    dscene->attributes_map.tag_realloc();
  }

  dscene->instance_entries.copy_to_device();
  dscene->instance_entries.clear_modified();
  if (total_static > 0) {
    dscene->instance_tfm.copy_to_device();
    dscene->instance_tfm.clear_modified();
    dscene->instance_itfm.copy_to_device();
    dscene->instance_itfm.clear_modified();
  }
  if (num_motion_transforms > 0) {
    dscene->instance_motion.copy_to_device();
    dscene->instance_motion.clear_modified();
  }
  if (num_motion_pass_transforms > 0) {
    dscene->instance_motion_pass.copy_to_device();
    dscene->instance_motion_pass.clear_modified();
  }
  if (num_shader_override_slots > 0) {
    dscene->instance_shader_overrides.copy_to_device();
    dscene->instance_shader_overrides.clear_modified();
  }

  dscene->data.bvh.have_multilevel_shadow_linking = have_multilevel_shadow_linking ? 1 : 0;
  dscene->data.bvh.max_instance_depth = int(plan.max_depth);
  dscene->data.kernel_features |= KERNEL_FEATURE_MULTILEVEL_INSTANCING;
  if (plan.has_multilevel_motion && need_motion == Scene::MOTION_BLUR) {
    dscene->data.bvh.have_motion = 1;
  }
}

void ObjectManager::device_update_flags(Device * /*unused*/,
                                        DeviceScene *dscene,
                                        Scene *scene,
                                        Progress & /*progress*/,
                                        bool bounds_valid)
{
  if (!need_update() && !need_flags_update) {
    return;
  }

  const scoped_callback_timer timer([scene](double time) {
    if (scene->update_stats) {
      scene->update_stats->object.times.add_entry({"device_update_flags", time});
    }
  });

  if (bounds_valid) {
    /* Object flags and calculations related to volume depend on proper bounds calculated, which
     * might not be available yet when object flags are updated for displacement or hair
     * transparency calculation. In this case do not clear the need_flags_update, so that these
     * values which depend on bounds are re-calculated when the device_update process comes back
     * here from the "Updating Objects Flags" stage. */
    update_flags = UPDATE_NONE;
    need_flags_update = false;
  }

  if (scene->objects.empty()) {
    return;
  }

  /* Object info flag. */
  uint *object_flag = dscene->object_flag.data();

  /* Object volume intersection. */
  vector<Object *> volume_objects;
  bool has_volume_objects = false;
  for (Object *object : scene->objects) {
    if (object->geometry->has_volume) {
      /* If the bounds are not valid it is not always possible to calculate the volume step, and
       * the step size is not needed for the displacement. So, delay calculation of the volume
       * step size until the final bounds are known. */
      if (bounds_valid) {
        volume_objects.push_back(object);
      }
      has_volume_objects = true;
    }
  }

  for (Object *object : scene->objects) {
    if (object->geometry->has_volume) {
      object_flag[object->index] |= SD_OBJECT_HAS_VOLUME;
      object_flag[object->index] &= ~SD_OBJECT_HAS_VOLUME_ATTRIBUTES;

      for (const Attribute &attr : object->geometry->attributes.attributes) {
        if (attr.element == ATTR_ELEMENT_VOXEL) {
          object_flag[object->index] |= SD_OBJECT_HAS_VOLUME_ATTRIBUTES;
        }
      }
    }
    else {
      object_flag[object->index] &= ~(SD_OBJECT_HAS_VOLUME | SD_OBJECT_HAS_VOLUME_ATTRIBUTES);
    }

    if (object->is_shadow_catcher) {
      object_flag[object->index] |= SD_OBJECT_SHADOW_CATCHER;
    }
    else {
      object_flag[object->index] &= ~SD_OBJECT_SHADOW_CATCHER;
    }

    /* Corner normals might get removed by subdivision and displacement. */
    if (object->geometry->attributes.find(ATTR_STD_CORNER_NORMAL)) {
      object_flag[object->index] |= SD_OBJECT_HAS_CORNER_NORMALS;
    }
    else {
      object_flag[object->index] &= ~SD_OBJECT_HAS_CORNER_NORMALS;
    }

    if (bounds_valid) {
      object->intersects_volume = false;
      for (Object *volume_object : volume_objects) {
        if (object == volume_object) {
          continue;
        }
        if (object->bounds.intersects(volume_object->bounds)) {
          object_flag[object->index] |= SD_OBJECT_INTERSECTS_VOLUME;
          object->intersects_volume = true;
          break;
        }
      }
    }
    else if (has_volume_objects) {
      /* Not really valid, but can't make more reliable in the case
       * of bounds not being up to date.
       */
      object_flag[object->index] |= SD_OBJECT_INTERSECTS_VOLUME;
    }
  }

  /* Copy object flag. */
  dscene->object_flag.copy_to_device();
  dscene->object_flag.clear_modified();
}

/* NOTE: Only use for attributes that are guaranteed to exist.
 * Otherwise it is not possible to encode offset and motion flag. */
static bool update_gsplat_std_point_attribute_offset_and_flag(const DeviceScene &dscene,
                                                              const PointCloud &pointcloud,
                                                              const size_t attr_map_offset,
                                                              const AttributeStandard std,
                                                              int &kobject_offset_and_flag)
{
  const Attribute *attribute = pointcloud.attributes.find(std);
  const int offset =
      find_attribute(dscene.attributes_map.data(), attr_map_offset, PRIMITIVE_GSPLAT, std).offset;

  /* The function is only working correctly for attributes that are required.
   * Also check that the most significant bit is not set, as it will be lost during encoding. */
  assert(offset != ATTR_STD_NOT_FOUND);
  assert((uint(offset) >> 31U) == 0);

  const int offset_and_flag = (offset << 1) | (attribute ? attribute->has_motion() : 0);

  if (kobject_offset_and_flag == offset_and_flag) {
    return false;
  }
  kobject_offset_and_flag = offset_and_flag;
  return true;
}

static bool update_gsplat_std_point_attribute_offset(const DeviceScene &dscene,
                                                     const size_t attr_map_offset,
                                                     const AttributeStandard std,
                                                     int &kobject_offset)
{
  const int offset =
      find_attribute(dscene.attributes_map.data(), attr_map_offset, PRIMITIVE_GSPLAT, std).offset;
  if (kobject_offset == offset) {
    return false;
  }
  kobject_offset = offset;
  return true;
}

void ObjectManager::device_update_geom_offsets(Device * /*unused*/,
                                               DeviceScene *dscene,
                                               Scene *scene)
{
  if (dscene->objects.size() == 0) {
    return;
  }

  KernelObject *kobjects = dscene->objects.data();

  bool update = false;

  for (Object *object : scene->objects) {
    Geometry *geom = object->geometry;

    KernelObject &kobject = kobjects[object->index];

    /* An object attribute map cannot have a zero offset because mesh maps come first. */
    size_t attr_map_offset = object->attr_map_offset;
    if (attr_map_offset == 0) {
      attr_map_offset = geom->attr_map_offset;
    }

    if (kobject.attribute_map_offset != attr_map_offset) {
      kobject.attribute_map_offset = attr_map_offset;
      update = true;
    }

    /* Cached attribute offsets for quick lookup. */
    int position_offset = ATTR_STD_NOT_FOUND;
    if (geom->is_mesh() || geom->is_volume()) {
      int normal_offset = ATTR_STD_NOT_FOUND;
      position_offset = find_attribute(dscene->attributes_map.data(),
                                       attr_map_offset,
                                       PRIMITIVE_TRIANGLE,
                                       ATTR_STD_POSITION)
                            .offset;

      normal_offset = find_attribute(dscene->attributes_map.data(),
                                     attr_map_offset,
                                     PRIMITIVE_TRIANGLE,
                                     ATTR_STD_CORNER_NORMAL)
                          .offset;
      if (normal_offset == ATTR_STD_NOT_FOUND) {
        normal_offset = find_attribute(dscene->attributes_map.data(),
                                       attr_map_offset,
                                       PRIMITIVE_TRIANGLE,
                                       ATTR_STD_VERTEX_NORMAL)
                            .offset;
      }
      assert(position_offset != ATTR_STD_NOT_FOUND ||
             static_cast<Mesh *>(geom)->num_triangles() == 0);
      assert(normal_offset != ATTR_STD_NOT_FOUND ||
             static_cast<Mesh *>(geom)->num_triangles() == 0);
      if (kobject.mesh_volume.normal_offset != normal_offset) {
        kobject.mesh_volume.normal_offset = normal_offset;
        update = true;
      }
    }
    else if (geom->is_hair()) {
      position_offset = find_attribute(dscene->attributes_map.data(),
                                       attr_map_offset,
                                       PRIMITIVE_CURVE_THICK,
                                       ATTR_STD_POSITION)
                            .offset;
      assert(position_offset != ATTR_STD_NOT_FOUND || static_cast<Hair *>(geom)->num_keys() == 0);
    }
    else if (geom->is_pointcloud()) {
      const PointCloud *pointcloud = static_cast<const PointCloud *>(geom);
      position_offset = find_attribute(dscene->attributes_map.data(),
                                       attr_map_offset,
                                       PRIMITIVE_POINT,
                                       ATTR_STD_POSITION)
                            .offset;
      assert(position_offset != ATTR_STD_NOT_FOUND || pointcloud->num_points() == 0);
      if (pointcloud->primitive_type() & PRIMITIVE_GSPLAT) {
        update |= update_gsplat_std_point_attribute_offset_and_flag(
            *dscene,
            *pointcloud,
            attr_map_offset,
            ATTR_STD_GSPLAT_RADIANCE_BASE,
            kobject.gsplat.radiance_base_offset_and_flag);
        update |= update_gsplat_std_point_attribute_offset_and_flag(
            *dscene,
            *pointcloud,
            attr_map_offset,
            ATTR_STD_GSPLAT_SCALE,
            kobject.gsplat.scale_offset_and_flag);
        update |= update_gsplat_std_point_attribute_offset_and_flag(
            *dscene,
            *pointcloud,
            attr_map_offset,
            ATTR_STD_GSPLAT_ROTATION,
            kobject.gsplat.rotation_offset_and_flag);

        update |= update_gsplat_std_point_attribute_offset(
            *dscene,
            attr_map_offset,
            ATTR_STD_GSPLAT_RADIANCE_SPHERICAL_HARMONICS_REST,
            kobject.gsplat.radiance_spherical_harmonics_rest_offset);
      }
    }
    if (kobject.position_offset != position_offset) {
      kobject.position_offset = position_offset;
      update = true;
    }

    const int numverts = object_num_motion_verts(geom);
    if (kobject.numverts != numverts) {
      kobject.numverts = numverts;
      update = true;
    }
  }

  if (update) {
    dscene->objects.copy_to_device();
  }
}

void ObjectManager::device_free(Device * /*unused*/, DeviceScene *dscene, bool force_free)
{
  dscene->objects.free_if_need_realloc(force_free);
  dscene->object_motion_pass.free_if_need_realloc(force_free);
  dscene->object_motion.free_if_need_realloc(force_free);
  dscene->object_flag.free_if_need_realloc(force_free);
  dscene->object_prim_offset.free_if_need_realloc(force_free);
  dscene->object_sss_proxy.free_if_need_realloc(force_free);
  dscene->shader_sss_proxy.free_if_need_realloc(force_free);
  dscene->sss_group_geom_offset.free_if_need_realloc(force_free);
  dscene->sss_group_geom_object.free_if_need_realloc(force_free);
  dscene->instance_tfm.free_if_need_realloc(force_free);
  dscene->instance_itfm.free_if_need_realloc(force_free);
  dscene->instance_entries.free_if_need_realloc(force_free);
  dscene->instance_motion.free_if_need_realloc(force_free);
  dscene->instance_motion_pass.free_if_need_realloc(force_free);
  dscene->instance_shader_overrides.free_if_need_realloc(force_free);
  if (force_free) {
    compiled_instance_plan_.reset();
    instance_plan_valid_ = false;
    instance_plan_ok_ = true;
  }
}

void ObjectManager::apply_static_transforms(DeviceScene *dscene, Scene *scene, Progress &progress)
{
  /* todo: normals and displacement should be done before applying transform! */
  /* todo: create objects/geometry in right order! */

  /* counter geometry users */
  map<Geometry *, int> geometry_users;
  const Scene::MotionType need_motion = scene->need_motion();
  const bool motion_blur = need_motion == Scene::MOTION_BLUR;
  const bool apply_to_motion = need_motion != Scene::MOTION_PASS &&
                               need_motion != Scene::MOTION_PASS_INTERACTIVE;
  int i = 0;

  for (Object *object : scene->objects) {
    const map<Geometry *, int>::iterator it = geometry_users.find(object->geometry);

    if (it == geometry_users.end()) {
      geometry_users[object->geometry] = 1;
    }
    else {
      it->second++;
    }
  }

  if (progress.get_cancel()) {
    return;
  }

  uint *object_flag = dscene->object_flag.data();

  /* apply transforms for objects with single user geometry */
  for (Object *object : scene->objects) {
    /* Annoying feedback loop here: we can't use is_instanced() because
     * it'll use uninitialized transform_applied flag.
     *
     * Could be solved by moving reference counter to Geometry.
     */
    Geometry *geom = object->geometry;
    bool apply = (geometry_users[geom] == 1) && !geom->has_surface_bssrdf &&
                 !geom->has_true_displacement();

    /* Atelier packed instances: the prototype object's per-instance
     * transforms are applied at ray time by the Embree instance array, so
     * the geometry must stay in local space (transform_applied stays
     * false, keeping is_instanced() true — docs/cycles-instancing.md). */
    apply = apply && !object->is_packed();

    if (geom->is_mesh()) {
      Mesh *mesh = static_cast<Mesh *>(geom);
      apply = apply && mesh->get_subdivision_type() == Mesh::SUBDIVISION_NONE;
    }
    else if (geom->is_hair() || geom->is_pointcloud()) {
      /* Can't apply non-uniform scale to curves and points, this can't be
       * represented by control points and radius alone. */
      float scale;
      apply = apply && transform_uniform_scale(object->tfm, scale);
    }

    /* Applying transform on Gaussian splats is not trivial as in general case it requires
     * non-trivial math for rotating spherical harmonics. */
    if (geom->is_pointcloud()) {
      const PointCloud *pointcloud = static_cast<const PointCloud *>(geom);
      apply = apply && ((pointcloud->primitive_type() & PRIMITIVE_GSPLAT) == 0);
    }

    if (apply) {
      if (!(motion_blur && object->use_motion())) {
        if (!geom->transform_applied) {
          object->apply_transform(apply_to_motion);
          geom->transform_applied = true;

          if (progress.get_cancel()) {
            return;
          }
        }

        object_flag[i] |= SD_OBJECT_TRANSFORM_APPLIED;
      }
    }

    i++;
  }
}

void ObjectManager::tag_update(Scene *scene, const uint32_t flag)
{
  update_flags |= flag;
  if (flag != GEOMETRY_MANAGER) {
    instance_plan_valid_ = false;
  }

  /* avoid infinite loops if the geometry manager tagged us for an update */
  if ((flag & GEOMETRY_MANAGER) == 0) {
    uint32_t geometry_flag = GeometryManager::OBJECT_MANAGER;

    /* Also notify in case added or removed objects were instances, as no Geometry might have been
     * added or removed, but the BVH still needs to updated. */
    if ((flag & (OBJECT_ADDED | OBJECT_REMOVED)) != 0) {
      geometry_flag |= (GeometryManager::GEOMETRY_ADDED | GeometryManager::GEOMETRY_REMOVED);
    }

    if ((flag & TRANSFORM_MODIFIED) != 0) {
      geometry_flag |= GeometryManager::TRANSFORM_MODIFIED;
    }

    if ((flag & VISIBILITY_MODIFIED) != 0) {
      geometry_flag |= GeometryManager::VISIBILITY_MODIFIED;
    }

    scene->geometry_manager->tag_update(scene, geometry_flag);
  }

  scene->light_manager->tag_update(scene, LightManager::OBJECT_MANAGER);

  /* Integrator's shadow catcher settings depends on object visibility settings. */
  if (flag & (OBJECT_ADDED | OBJECT_REMOVED | OBJECT_MODIFIED)) {
    scene->integrator->tag_update(scene, Integrator::OBJECT_MANAGER);
  }
}

bool ObjectManager::need_update() const
{
  return update_flags != UPDATE_NONE;
}

string ObjectManager::get_cryptomatte_objects(Scene *scene)
{
  string manifest = "{";

  unordered_set<ustring> objects;
  for (Object *object : scene->objects) {
    if (objects.contains(object->name)) {
      continue;
    }
    objects.insert(object->name);
    const uint32_t hash_name = util_murmur_hash3(object->name.c_str(), object->name.length(), 0);
    manifest += string_printf("\"%s\":\"%08x\",", object->name.c_str(), hash_name);
  }
  manifest[manifest.size() - 1] = '}';
  return manifest;
}

string ObjectManager::get_cryptomatte_assets(Scene *scene)
{
  string manifest = "{";
  unordered_set<ustring> assets;
  for (Object *ob : scene->objects) {
    if (assets.contains(ob->asset_name)) {
      continue;
    }
    assets.insert(ob->asset_name);
    const uint32_t hash_asset = util_murmur_hash3(
        ob->asset_name.c_str(), ob->asset_name.length(), 0);
    manifest += string_printf("\"%s\":\"%08x\",", ob->asset_name.c_str(), hash_asset);
  }
  manifest[manifest.size() - 1] = '}';
  return manifest;
}

CCL_NAMESPACE_END
