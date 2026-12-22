/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "bvh/bvh.h"

#include "device/device.h"

#include "scene/attribute.h"
#include "scene/camera.h"
#include "scene/geometry.h"
#include "scene/hair.h"
#include "scene/instance_group.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pointcloud.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_nodes.h"

#include "util/map.h"
#include "util/progress.h"
#include "util/set.h"

#include <functional>

CCL_NAMESPACE_BEGIN

bool Geometry::need_attribute(const Scene *scene, AttributeStandard std)
{
  if (std == ATTR_STD_NONE) {
    return false;
  }

  if (scene->need_global_attribute(std)) {
    return true;
  }

  for (Node *node : used_shaders) {
    Shader *shader = static_cast<Shader *>(node);
    if (shader->attributes.find(std)) {
      return true;
    }
  }

  return false;
}

bool Geometry::need_attribute(Scene *scene, ustring name)
{
  if (name.empty()) {
    return false;
  }

  for (const Shader *shader : scene->shaders) {
    if (shader->global_attributes.find(name)) {
      return true;
    }
  }

  for (Node *node : used_shaders) {
    Shader *shader = static_cast<Shader *>(node);
    if (shader->attributes.find(name)) {
      return true;
    }
  }

  return false;
}

AttributeRequestSet Geometry::needed_attributes()
{
  AttributeRequestSet result;

  for (Node *node : used_shaders) {
    Shader *shader = static_cast<Shader *>(node);
    result.add(shader->attributes);
  }

  return result;
}

bool Geometry::has_voxel_attributes() const
{
  for (const Attribute &attr : attributes.attributes) {
    if (attr.element & ATTR_ELEMENT_VOXEL) {
      return true;
    }
  }

  return false;
}

/* Generate a normal attribute map entry from an attribute descriptor. */
static void emit_attribute_map_entry(AttributeMap *attr_map,
                                     const size_t index,
                                     const uint64_t id,
                                     const TypeDesc type,
                                     const AttributeDescriptor &desc)
{
  attr_map[index].id = id;
  attr_map[index].element = desc.element;
  attr_map[index].offset = as_uint(desc.offset);

  if (type == TypeFloat) {
    attr_map[index].type = NODE_ATTR_FLOAT;
  }
  else if (type == TypeMatrix) {
    attr_map[index].type = NODE_ATTR_MATRIX;
  }
  else if (type == TypeFloat2) {
    attr_map[index].type = NODE_ATTR_FLOAT2;
  }
  else if (type == TypeFloat4) {
    attr_map[index].type = NODE_ATTR_FLOAT4;
  }
  else if (type == TypeRGBA) {
    attr_map[index].type = NODE_ATTR_RGBA;
  }
  else if (type == TypeQuaternion) {
    attr_map[index].type = NODE_ATTR_QUATERNION;
  }
  else if (type == TypePackedSphericalHarmonicsRest) {
    attr_map[index].type = NODE_ATTR_SPHERICAL_HARMONICS_REST;
  }
  else {
    attr_map[index].type = NODE_ATTR_FLOAT3;
  }
}

/* Generate an attribute map end marker, optionally including a link to another map.
 * Links are used to connect object attribute maps to mesh attribute maps. */
static void emit_attribute_map_terminator(AttributeMap *attr_map,
                                          const size_t index,
                                          const bool chain,
                                          const uint chain_link)
{
  for (int j = 0; j < ATTR_PRIM_TYPES; j++) {
    attr_map[index + j].id = ATTR_STD_NONE;
    attr_map[index + j].element = chain;                     /* link is valid flag */
    attr_map[index + j].offset = chain ? chain_link + j : 0; /* link to the correct sub-entry */
    attr_map[index + j].type = 0;
  }
}

/* Generate all necessary attribute map entries from the attribute request. */
static void emit_attribute_mapping(AttributeMap *attr_map,
                                   const size_t index,
                                   const uint64_t id,
                                   AttributeRequest &req)
{
  emit_attribute_map_entry(attr_map, index, id, req.type, req.desc);
}

struct InstanceEntryAttributePack {
  uint32_t entry_id = 0;
  const CompiledInstanceEntry *entry = nullptr;
  vector<const Attribute *> attrs;
  vector<TypeDesc> types;
  vector<AttributeDescriptor> descs;
  size_t attr_map_offset = size_t(ATTR_STD_NOT_FOUND);
};

static size_t instance_attr_per_step(const Attribute &attr, const CompiledInstanceEntry &entry)
{
  if (attr.element == ATTR_ELEMENT_OBJECT) {
    return 1;
  }
  if (attr.element == ATTR_ELEMENT_INSTANCE_ARRAY) {
    return size_t(entry.instance_count);
  }
  return 0;
}

static bool instance_attr_is_packable(const Attribute &attr, const CompiledInstanceEntry &entry)
{
  return (attr.element == ATTR_ELEMENT_OBJECT || attr.element == ATTR_ELEMENT_INSTANCE_ARRAY) &&
         attr.center.data != nullptr && attr.size > 0 && instance_attr_per_step(attr, entry) > 0;
}

static void update_instance_entry_attr_map_offsets(
    DeviceScene *dscene, const vector<InstanceEntryAttributePack> &instance_packs)
{
  if (dscene->instance_entries.size() == 0) {
    return;
  }
  KernelInstanceEntry *kentries = dscene->instance_entries.data();
  const size_t count = dscene->instance_entries.size();
  vector<uint> expected_offsets(count, uint(ATTR_STD_NOT_FOUND));
  for (const InstanceEntryAttributePack &pack : instance_packs) {
    if (pack.entry_id < count && pack.attr_map_offset != size_t(ATTR_STD_NOT_FOUND)) {
      expected_offsets[pack.entry_id] = uint(pack.attr_map_offset);
    }
  }
  bool changed = false;
  for (size_t i = 0; i < count; ++i) {
    if (kentries[i].attribute_map_offset != expected_offsets[i]) {
      kentries[i].attribute_map_offset = expected_offsets[i];
      changed = true;
    }
  }
  if (changed) {
    dscene->instance_entries.copy_to_device();
    dscene->instance_entries.clear_modified();
  }
}

static void update_svm_attributes_with_instances(
    DeviceScene *dscene,
    Scene *scene,
    vector<AttributeRequestSet> &geom_attributes,
    vector<AttributeRequestSet> &object_attributes,
    vector<size_t> &object_attr_map_offsets,
    vector<InstanceEntryAttributePack> &instance_packs);

void GeometryManager::update_svm_attributes(Device * /*unused*/,
                                            DeviceScene *dscene,
                                            Scene *scene,
                                            vector<AttributeRequestSet> &geom_attributes,
                                            vector<AttributeRequestSet> &object_attributes)
{
  vector<size_t> object_attr_map_offsets;
  vector<InstanceEntryAttributePack> instance_packs;
  update_svm_attributes_with_instances(
      dscene, scene, geom_attributes, object_attributes, object_attr_map_offsets, instance_packs);
  for (size_t i = 0; i < scene->objects.size() && i < object_attr_map_offsets.size(); i++) {
    scene->objects[i]->attr_map_offset = object_attr_map_offsets[i];
  }
}

static void update_svm_attributes_with_instances(
    DeviceScene *dscene,
    Scene *scene,
    vector<AttributeRequestSet> &geom_attributes,
    vector<AttributeRequestSet> &object_attributes,
    vector<size_t> &object_attr_map_offsets,
    vector<InstanceEntryAttributePack> &instance_packs)
{
  /* for SVM, the attributes_map table is used to lookup the offset of an
   * attribute, based on a unique shader attribute id. */
  const bool use_osl = scene->shader_manager->use_osl();

  /* compute array stride */
  size_t attr_map_size = 0;

  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];
    geom->attr_map_offset = attr_map_size;

    size_t attr_count = 0;
    if (use_osl) {
      for (const AttributeRequest &req : geom_attributes[i].requests) {
        if (req.std != ATTR_STD_NONE &&
            scene->shader_manager->get_attribute_id(req.std) != (uint64_t)req.std)
        {
          attr_count += 2;
        }
        else {
          attr_count += 1;
        }
      }
    }
    else {
      attr_count = geom_attributes[i].size();
    }

    attr_map_size += (attr_count + 1) * ATTR_PRIM_TYPES;
  }

  object_attr_map_offsets.assign(scene->objects.size(), 0);
  for (size_t i = 0; i < scene->objects.size(); i++) {
    /* only allocate a table for the object if it actually has attributes */
    if (object_attributes[i].size() == 0) {
      object_attr_map_offsets[i] = 0;
    }
    else {
      object_attr_map_offsets[i] = attr_map_size;
      attr_map_size += (object_attributes[i].size() + 1) * ATTR_PRIM_TYPES;
    }
  }

  for (InstanceEntryAttributePack &pack : instance_packs) {
    if (pack.attrs.empty()) {
      pack.attr_map_offset = size_t(ATTR_STD_NOT_FOUND);
      continue;
    }
    pack.attr_map_offset = attr_map_size;
    size_t attr_count = 0;
    for (const Attribute *attr : pack.attrs) {
      if (use_osl && attr->std != ATTR_STD_NONE &&
          scene->shader_manager->get_attribute_id(attr->std) != uint64_t(attr->std))
      {
        attr_count += 2;
      }
      else {
        attr_count += 1;
      }
    }
    attr_map_size += (attr_count + 1) * ATTR_PRIM_TYPES;
  }

  if (attr_map_size == 0) {
    update_instance_entry_attr_map_offsets(dscene, instance_packs);
    return;
  }

  bool instance_offsets_changed = false;
  if (dscene->instance_entries.size() > 0 && !instance_packs.empty()) {
    const KernelInstanceEntry *kentries = dscene->instance_entries.data();
    const size_t count = dscene->instance_entries.size();
    for (const InstanceEntryAttributePack &pack : instance_packs) {
      if (pack.entry_id < count &&
          kentries[pack.entry_id].attribute_map_offset != uint(pack.attr_map_offset))
      {
        instance_offsets_changed = true;
        break;
      }
    }
  }

  if ((attr_map_size == dscene->attributes_map.size()) && !dscene->attributes_map.need_realloc() &&
      !instance_offsets_changed)
  {
    return;
  }

  /* create attribute map */
  AttributeMap *attr_map = dscene->attributes_map.alloc(attr_map_size);
  memset(attr_map, 0, dscene->attributes_map.size() * sizeof(*attr_map));

  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];
    AttributeRequestSet &attributes = geom_attributes[i];

    /* set geometry attributes */
    size_t index = geom->attr_map_offset;

    for (AttributeRequest &req : attributes.requests) {
      uint64_t id;
      if (req.std == ATTR_STD_NONE) {
        id = scene->shader_manager->get_attribute_id(req.name);
      }
      else {
        id = scene->shader_manager->get_attribute_id(req.std);
      }

      emit_attribute_mapping(attr_map, index, id, req);
      index += ATTR_PRIM_TYPES;

      if (use_osl) {
        /* Some standard attributes are explicitly referenced via their standard ID, so add those
         * again in case they were added under a different attribute ID. */
        if (req.std != ATTR_STD_NONE && id != (uint64_t)req.std) {
          emit_attribute_mapping(attr_map, index, (uint64_t)req.std, req);
          index += ATTR_PRIM_TYPES;
        }
      }
    }

    emit_attribute_map_terminator(attr_map, index, false, 0);
  }

  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];
    AttributeRequestSet &attributes = object_attributes[i];

    /* set object attributes */
    if (attributes.size() > 0) {
      size_t index = object_attr_map_offsets[i];

      for (AttributeRequest &req : attributes.requests) {
        uint64_t id;
        if (req.std == ATTR_STD_NONE) {
          id = scene->shader_manager->get_attribute_id(req.name);
        }
        else {
          id = scene->shader_manager->get_attribute_id(req.std);
        }

        emit_attribute_mapping(attr_map, index, id, req);
        index += ATTR_PRIM_TYPES;
      }

      emit_attribute_map_terminator(attr_map, index, true, object->get_geometry()->attr_map_offset);
    }
  }

  for (const InstanceEntryAttributePack &pack : instance_packs) {
    if (pack.attrs.empty()) {
      continue;
    }
    size_t index = pack.attr_map_offset;
    for (size_t a = 0; a < pack.attrs.size(); ++a) {
      const Attribute *attr = pack.attrs[a];
      const uint64_t id = (attr->std == ATTR_STD_NONE) ?
                              scene->shader_manager->get_attribute_id(attr->name) :
                              scene->shader_manager->get_attribute_id(attr->std);
      emit_attribute_map_entry(attr_map, index, id, pack.types[a], pack.descs[a]);
      index += ATTR_PRIM_TYPES;
      if (use_osl && attr->std != ATTR_STD_NONE && id != uint64_t(attr->std)) {
        emit_attribute_map_entry(attr_map, index, uint64_t(attr->std), pack.types[a], pack.descs[a]);
        index += ATTR_PRIM_TYPES;
      }
    }
    /* Instance entry maps do not chain directly so lookup can walk ancestor levels first. */
    emit_attribute_map_terminator(attr_map, index, false, 0);
  }

  /* copy to device */
  dscene->attributes_map.copy_to_device();
  update_instance_entry_attr_map_offsets(dscene, instance_packs);
}

template<typename T> struct AttributeTableEntry {
  device_vector<T> &data;
  size_t offset;
  size_t size;

  void reserve(const size_t attr_size)
  {
    size += attr_size;
  }

  /* Templated on U since we'll want to assign float3 values to a packed_float3 device_vector. */
  template<typename U> size_t add(const U *attr_data, const size_t attr_size, const bool modified)
  {
    assert(data.size() >= offset + attr_size);
    size_t start_offset = offset;
    if (modified) {
      for (size_t k = 0; k < attr_size; k++) {
        data[offset + k] = attr_data[k];
      }
      data.tag_modified();
    }
    offset += attr_size;
    return start_offset;
  }

  void alloc()
  {
    data.alloc(size);
  }
};

class AttributeTableBuilder {
 public:
  AttributeTableBuilder(DeviceScene *dscene)
      : attr_float{dscene->attributes_float, 0, 0},
        attr_float2{dscene->attributes_float2, 0, 0},
        attr_float3{dscene->attributes_float3, 0, 0},
        attr_float4{dscene->attributes_float4, 0, 0},
        attr_uchar4{dscene->attributes_uchar4, 0, 0},
        attr_normal{dscene->attributes_normal, 0, 0},
        attr_quaternion{dscene->attributes_quaternion, 0, 0},
        attr_spherical_harmonics_rest{dscene->attributes_spherical_harmonics_rest, 0, 0},
        tri_verts{dscene->tri_verts, 0, 0},
        curve_keys{dscene->curve_keys, 0, 0},
        points{dscene->points, 0, 0}
  {
  }

  AttributeTableEntry<float> attr_float;
  AttributeTableEntry<float2> attr_float2;
  AttributeTableEntry<packed_float3> attr_float3;
  AttributeTableEntry<float4> attr_float4;
  AttributeTableEntry<uchar4> attr_uchar4;
  AttributeTableEntry<packed_normal> attr_normal;
  AttributeTableEntry<Quaternion> attr_quaternion;
  AttributeTableEntry<PackedSphericalHarmonicsRest> attr_spherical_harmonics_rest;

  /* Positions in dedicated arrays, gives better BVH2 performance. */
  AttributeTableEntry<packed_float3> tri_verts;
  AttributeTableEntry<float4> curve_keys;
  AttributeTableEntry<float4> points;

  void add(Geometry *geom,
           Attribute *mattr,
           AttributePrimitive prim,
           TypeDesc &type,
           AttributeDescriptor &desc)
  {
    if (mattr == nullptr) {
      /* attribute not found */
      desc.element = ATTR_ELEMENT_NONE;
      desc.offset = 0;
      return;
    }

    /* For hair and pointcloud, pack combined position + radius as float4. */
    if (mattr->std == ATTR_STD_POSITION && (geom->is_hair() || geom->is_pointcloud())) {
      add_position_radius(geom, mattr, type, desc);
      return;
    }
    if (mattr->std == ATTR_STD_RADIUS && (geom->is_hair() || geom->is_pointcloud())) {
      desc.element = ATTR_ELEMENT_NONE;
      desc.offset = 0;
      return;
    }

    /* Store element and type. */
    desc.element = mattr->element;
    type = mattr->type;

    /* Store attribute data in arrays, including possible motion steps. */
    const size_t per_step = (mattr->element == ATTR_ELEMENT_INSTANCE_ARRAY) ?
                                size_t(mattr->size) :
                                Attribute::element_size(geom, mattr->element, prim);
    const int num_motion = mattr->motion.size();

    const AttributeElement &element = desc.element;
    int &offset = desc.offset;

    if (mattr->element & ATTR_ELEMENT_VOXEL) {
      /* store slot in offset value */
      const ImageHandle &handle = mattr->data_voxel();
      offset = handle.kernel_id();
    }
    else if (mattr->element & ATTR_ELEMENT_IS_BYTE) {
      offset = attr_uchar4.add(mattr->data<uchar4>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_uchar4.add(mattr->data<uchar4>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->element & ATTR_ELEMENT_IS_NORMAL) {
      offset = attr_normal.add(mattr->data<packed_normal>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_normal.add(mattr->data<packed_normal>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypeFloat) {
      offset = attr_float.add(mattr->data<float>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_float.add(mattr->data<float>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypeFloat2) {
      offset = attr_float2.add(mattr->data<float2>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_float2.add(mattr->data<float2>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypeMatrix) {
      offset = attr_float4.add(
          (const float4 *)mattr->data<Transform>(), per_step * 3, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_float4.add(
            (const float4 *)mattr->data<Transform>(step), per_step * 3, mattr->modified);
      }
    }
    else if (mattr->type == TypeQuaternion) {
      offset = attr_quaternion.add(mattr->data<Quaternion>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_quaternion.add(mattr->data<Quaternion>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypePackedSphericalHarmonicsRest) {
      offset = attr_spherical_harmonics_rest.add(
          mattr->data<PackedSphericalHarmonicsRest>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_spherical_harmonics_rest.add(
            mattr->data<PackedSphericalHarmonicsRest>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypeFloat4 || mattr->type == TypeRGBA) {
      offset = attr_float4.add(mattr->data<float4>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_float4.add(mattr->data<float4>(step), per_step, mattr->modified);
      }
    }
    else {
      AttributeTableEntry<packed_float3> &table = (mattr->std == ATTR_STD_POSITION) ? tri_verts :
                                                                                      attr_float3;
      offset = table.add(mattr->data<packed_float3>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        table.add(mattr->data<packed_float3>(step), per_step, mattr->modified);
      }
    }

    /* Primitive index is global, not per object, so we sneak a correction
     * for that in here. Vertex index is per object. */
    if (geom == nullptr) {
      /* Instance entry attributes have no backing Geometry primitive offset. */
    }
    else if (geom->is_mesh() || geom->is_volume()) {
      Mesh *mesh = static_cast<Mesh *>(geom);
      if (element & ATTR_ELEMENT_FACE) {
        offset -= mesh->prim_offset;
      }
      else if (element & ATTR_ELEMENT_CORNER) {
        offset -= 3 * mesh->prim_offset;
      }
    }
    else if (geom->is_hair()) {
      Hair *hair = static_cast<Hair *>(geom);
      if (element & ATTR_ELEMENT_CURVE) {
        offset -= hair->prim_offset;
      }
    }
    else if (geom->is_pointcloud()) {
      if (element & ATTR_ELEMENT_VERTEX) {
        offset -= geom->prim_offset;
      }
    }
  }

  void reserve(Geometry *geom, Attribute *mattr, AttributePrimitive prim)
  {
    if (mattr == nullptr) {
      return;
    }

    /* Must match the number of steps written by add(), which is derived from
     * the attribute's own stored motion steps rather than geom->get_motion_steps(). */
    const int steps = mattr->num_motion_steps();
    const size_t per_step = (mattr->element == ATTR_ELEMENT_INSTANCE_ARRAY) ?
                                size_t(mattr->size) :
                                Attribute::element_size(geom, mattr->element, prim);
    const size_t size = per_step * steps;

    if (mattr->element & ATTR_ELEMENT_VOXEL) {
      /* pass */
    }
    else if (mattr->element & ATTR_ELEMENT_IS_BYTE) {
      attr_uchar4.reserve(size);
    }
    else if (mattr->element & ATTR_ELEMENT_IS_NORMAL) {
      attr_normal.reserve(size);
    }
    else if (mattr->type == TypeFloat) {
      attr_float.reserve(size);
    }
    else if (mattr->type == TypeFloat2) {
      attr_float2.reserve(size);
    }
    else if (mattr->type == TypeMatrix) {
      attr_float4.reserve(size * 3);
    }
    else if (mattr->type == TypeFloat4 || mattr->type == TypeRGBA) {
      attr_float4.reserve(size);
    }
    else if (mattr->type == TypeQuaternion) {
      attr_quaternion.reserve(size);
    }
    else if (mattr->type == TypePackedSphericalHarmonicsRest) {
      attr_spherical_harmonics_rest.reserve(size);
    }
    else {
      AttributeTableEntry<packed_float3> &table = (mattr->std == ATTR_STD_POSITION) ? tri_verts :
                                                                                      attr_float3;
      table.reserve(size);
    }
  }

  void reserve_instance_attr(const Attribute &attr, const size_t per_step)
  {
    const size_t size = per_step * size_t(attr.num_motion_steps());
    if (attr.element & ATTR_ELEMENT_IS_BYTE) {
      attr_uchar4.reserve(size);
    }
    else if (attr.element & ATTR_ELEMENT_IS_NORMAL) {
      attr_normal.reserve(size);
    }
    else if (attr.type == TypeFloat) {
      attr_float.reserve(size);
    }
    else if (attr.type == TypeFloat2) {
      attr_float2.reserve(size);
    }
    else if (attr.type == TypeMatrix) {
      attr_float4.reserve(size * 3);
    }
    else if (attr.type == TypeFloat4 || attr.type == TypeRGBA) {
      attr_float4.reserve(size);
    }
    else if (attr.type == TypeQuaternion) {
      attr_quaternion.reserve(size);
    }
    else if (attr.type == TypePackedSphericalHarmonicsRest) {
      attr_spherical_harmonics_rest.reserve(size);
    }
    else {
      attr_float3.reserve(size);
    }
  }

  void add_instance_attr(const Attribute &src_attr,
                         const CompiledInstanceEntry &entry,
                         TypeDesc &type,
                         AttributeDescriptor &desc)
  {
    const size_t per_step = instance_attr_per_step(src_attr, entry);
    if (per_step == 0 || src_attr.center.data == nullptr || src_attr.size <= 0) {
      desc.element = ATTR_ELEMENT_NONE;
      desc.offset = int(ATTR_STD_NOT_FOUND);
      return;
    }

    desc.element = src_attr.element;
    type = src_attr.type;

    const int num_motion = int(src_attr.motion.size());
    const size_t elem_bytes = src_attr.data_sizeof();
    const bool needs_remap = (src_attr.element == ATTR_ELEMENT_INSTANCE_ARRAY) &&
                             (!entry.source_instance_indices.empty() ||
                              size_t(src_attr.size) < per_step);
    bool any_null_motion = false;
    for (int step = 1; step <= num_motion; ++step) {
      if (src_attr.data(step) == nullptr) {
        any_null_motion = true;
        break;
      }
    }
    vector<char> scratch;
    if (needs_remap || any_null_motion) {
      scratch.resize(per_step * elem_bytes);
    }

    auto step_ptr = [&](const int step) -> const void * {
      const void *src = src_attr.data(step);
      if (src == nullptr) {
        memset(scratch.data(), 0, per_step * elem_bytes);
        return scratch.data();
      }
      if (!needs_remap) {
        return src;
      }
      const char *src_bytes = static_cast<const char *>(src);
      char *dst_bytes = scratch.data();
      for (size_t i = 0; i < per_step; ++i) {
        const uint32_t src_idx = entry.source_instance_index(uint32_t(i));
        if (size_t(src_idx) < size_t(src_attr.size)) {
          memcpy(dst_bytes + i * elem_bytes, src_bytes + size_t(src_idx) * elem_bytes, elem_bytes);
        }
        else {
          memset(dst_bytes + i * elem_bytes, 0, elem_bytes);
        }
      }
      return dst_bytes;
    };

    int &offset = desc.offset;
    if (src_attr.element & ATTR_ELEMENT_IS_BYTE) {
      offset = int(attr_uchar4.add(static_cast<const uchar4 *>(step_ptr(0)), per_step, true));
      for (int step = 1; step <= num_motion; ++step) {
        attr_uchar4.add(static_cast<const uchar4 *>(step_ptr(step)), per_step, true);
      }
    }
    else if (src_attr.element & ATTR_ELEMENT_IS_NORMAL) {
      offset = int(
          attr_normal.add(static_cast<const packed_normal *>(step_ptr(0)), per_step, true));
      for (int step = 1; step <= num_motion; ++step) {
        attr_normal.add(static_cast<const packed_normal *>(step_ptr(step)), per_step, true);
      }
    }
    else if (src_attr.type == TypeFloat) {
      offset = int(attr_float.add(static_cast<const float *>(step_ptr(0)), per_step, true));
      for (int step = 1; step <= num_motion; ++step) {
        attr_float.add(static_cast<const float *>(step_ptr(step)), per_step, true);
      }
    }
    else if (src_attr.type == TypeFloat2) {
      offset = int(attr_float2.add(static_cast<const float2 *>(step_ptr(0)), per_step, true));
      for (int step = 1; step <= num_motion; ++step) {
        attr_float2.add(static_cast<const float2 *>(step_ptr(step)), per_step, true);
      }
    }
    else if (src_attr.type == TypeMatrix) {
      offset = int(attr_float4.add(static_cast<const float4 *>(step_ptr(0)), per_step * 3, true));
      for (int step = 1; step <= num_motion; ++step) {
        attr_float4.add(static_cast<const float4 *>(step_ptr(step)), per_step * 3, true);
      }
    }
    else if (src_attr.type == TypeQuaternion) {
      offset = int(
          attr_quaternion.add(static_cast<const Quaternion *>(step_ptr(0)), per_step, true));
      for (int step = 1; step <= num_motion; ++step) {
        attr_quaternion.add(static_cast<const Quaternion *>(step_ptr(step)), per_step, true);
      }
    }
    else if (src_attr.type == TypePackedSphericalHarmonicsRest) {
      offset = int(attr_spherical_harmonics_rest.add(
          static_cast<const PackedSphericalHarmonicsRest *>(step_ptr(0)), per_step, true));
      for (int step = 1; step <= num_motion; ++step) {
        attr_spherical_harmonics_rest.add(
            static_cast<const PackedSphericalHarmonicsRest *>(step_ptr(step)), per_step, true);
      }
    }
    else if (src_attr.type == TypeFloat4 || src_attr.type == TypeRGBA) {
      offset = int(attr_float4.add(static_cast<const float4 *>(step_ptr(0)), per_step, true));
      for (int step = 1; step <= num_motion; ++step) {
        attr_float4.add(static_cast<const float4 *>(step_ptr(step)), per_step, true);
      }
    }
    else {
      offset = int(
          attr_float3.add(static_cast<const packed_float3 *>(step_ptr(0)), per_step, true));
      for (int step = 1; step <= num_motion; ++step) {
        attr_float3.add(static_cast<const packed_float3 *>(step_ptr(step)), per_step, true);
      }
    }
  }

  /* Pack combined position + radius for hair and point cloud. */
  void add_position_radius(Geometry *geom,
                           Attribute *attr_P,
                           TypeDesc &type,
                           AttributeDescriptor &desc)
  {
    Attribute *attr_R = geom->attributes.find(ATTR_STD_RADIUS);
    const size_t base_size = attr_P->size;
    const int steps = attr_P->has_motion() ? geom->get_motion_steps() : 1;
    const size_t total_size = base_size * steps;

    vector<float4> combined(total_size);
    for (int step = 0; step < steps; step++) {
      const packed_float3 *P = attr_P->data<packed_float3>(step);
      const float *R = attr_R->data<float>(step);
      const size_t dst_offset = size_t(step) * base_size;
      for (size_t i = 0; i < base_size; i++) {
        combined[dst_offset + i] = make_float4(P[i], R[i]);
      }
    }

    desc.element = attr_P->element;
    type = TypeFloat4;

    int &offset = desc.offset;
    const bool modified = attr_P->modified || attr_R->modified;
    AttributeTableEntry<float4> &table = geom->is_hair() ? curve_keys : points;
    offset = table.add(combined.data(), total_size, modified);

    /* Pointcloud uses global primitive index. */
    if (geom->is_pointcloud()) {
      offset -= geom->prim_offset;
    }
  }

  void reserve_position_radius(Geometry *geom, Attribute *attr_P)
  {
    const int steps = attr_P->has_motion() ? geom->get_motion_steps() : 1;
    const size_t total_size = attr_P->size * steps;
    AttributeTableEntry<float4> &table = geom->is_hair() ? curve_keys : points;
    table.reserve(total_size);
  }

  void alloc()
  {
    attr_float.alloc();
    attr_float2.alloc();
    attr_float3.alloc();
    attr_float4.alloc();
    attr_uchar4.alloc();
    attr_normal.alloc();
    attr_quaternion.alloc();
    attr_spherical_harmonics_rest.alloc();
    tri_verts.alloc();
    curve_keys.alloc();
    points.alloc();
  }

  void copy_to_device_if_modified()
  {
    attr_float.data.copy_to_device_if_modified();
    attr_float2.data.copy_to_device_if_modified();
    attr_float3.data.copy_to_device_if_modified();
    attr_float4.data.copy_to_device_if_modified();
    attr_uchar4.data.copy_to_device_if_modified();
    attr_normal.data.copy_to_device_if_modified();
    attr_quaternion.data.copy_to_device_if_modified();
    attr_spherical_harmonics_rest.data.copy_to_device_if_modified();
    tri_verts.data.copy_to_device_if_modified();
    curve_keys.data.copy_to_device_if_modified();
    points.data.copy_to_device_if_modified();
  }
};

void GeometryManager::device_update_attributes(Device *device,
                                               DeviceScene *dscene,
                                               Scene *scene,
                                               Progress &progress)
{
  progress.set_status("Updating Mesh", "Computing attributes");

  /* gather per mesh requested attributes. as meshes may have multiple
   * shaders assigned, this merges the requested attributes that have
   * been set per shader by the shader manager */
  vector<AttributeRequestSet> geom_attributes(scene->geometry.size());
  AttributeRequestSet global_attributes;
  scene->need_global_attributes(global_attributes);

  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];

    geom->index = i;
    geom_attributes[i].add(global_attributes);

    for (Node *node : geom->get_used_shaders()) {
      Shader *shader = static_cast<Shader *>(node);
      geom_attributes[i].add(shader->attributes);
    }

    for (const Attribute &attr : geom->attributes.attributes) {
      switch (attr.std) {
        case ATTR_STD_POSITION:
        case ATTR_STD_VERTEX_NORMAL:
        case ATTR_STD_CORNER_NORMAL:
        case ATTR_STD_SHADOW_TRANSPARENCY:
          geom_attributes[i].add(attr.std);
          break;
        default:
          break;
      }
      if (geom->is_pointcloud() &&
          static_cast<PointCloud *>(geom)->get_render_as() == PointCloud::RENDER_AS_GSPLATS)
      {
        switch (attr.std) {
          case ATTR_STD_GSPLAT_RADIANCE_BASE:
          case ATTR_STD_GSPLAT_RADIANCE_SPHERICAL_HARMONICS_REST:
          case ATTR_STD_GSPLAT_SCALE:
          case ATTR_STD_GSPLAT_ROTATION:
            geom_attributes[i].add(attr.std);
            break;
          default:
            break;
        }
      }
    }
  }

  /* Propagate AttributeRequestSets from InstanceGroup override shaders onto
   * every reachable leaf Geometry so override-required UVs/primvars are
   * included in device attribute maps even when the prototype's own shader
   * does not request them. */
  if (!scene->instance_groups.empty()) {
    unordered_map<const InstanceGroup *, vector<Geometry *>> group_geoms;
    std::function<const vector<Geometry *> &(const InstanceGroup *,
                                             unordered_set<const InstanceGroup *> &)>
        collect_group_geoms = [&](const InstanceGroup *group,
                                  unordered_set<const InstanceGroup *> &visiting)
        -> const vector<Geometry *> & {
      auto cached = group_geoms.find(group);
      if (cached != group_geoms.end()) {
        return cached->second;
      }
      vector<Geometry *> &out = group_geoms[group];
      if (!group || !visiting.insert(group).second) {
        return out;
      }
      unordered_set<Geometry *> unique_geoms;
      for (const InstanceEntry &entry : group->entries) {
        if (!entry.child) {
          continue;
        }
        if (entry.child_type == InstanceEntry::CHILD_OBJECT) {
          Geometry *geom = static_cast<const Object *>(entry.child)->get_geometry();
          if (geom) {
            unique_geoms.insert(geom);
          }
        }
        else {
          const InstanceGroup *child_group = static_cast<const InstanceGroup *>(entry.child);
          const vector<Geometry *> &child_geoms = collect_group_geoms(child_group, visiting);
          unique_geoms.insert(child_geoms.begin(), child_geoms.end());
        }
      }
      visiting.erase(group);
      out.assign(unique_geoms.begin(), unique_geoms.end());
      return out;
    };

    for (const InstanceGroup *group : scene->instance_groups) {
      if (!group) {
        continue;
      }
      for (const InstanceEntry &entry : group->entries) {
        if (!entry.child) {
          continue;
        }
        vector<const Shader *> overrides;
        if (entry.group_shader_override != nullptr) {
          overrides.push_back(entry.group_shader_override);
        }
        for (const Shader *sh : entry.instance_shader_overrides) {
          if (sh != nullptr) {
            overrides.push_back(sh);
          }
        }
        if (overrides.empty()) {
          continue;
        }

        auto apply_to_geom = [&](Geometry *geom) {
          if (!geom || geom->index < 0 || size_t(geom->index) >= geom_attributes.size()) {
            return;
          }
          for (const Shader *sh : overrides) {
            geom_attributes[geom->index].add(sh->attributes);
          }
        };

        if (entry.child_type == InstanceEntry::CHILD_OBJECT) {
          apply_to_geom(static_cast<const Object *>(entry.child)->get_geometry());
        }
        else {
          unordered_set<const InstanceGroup *> visiting;
          visiting.insert(group);
          const vector<Geometry *> &geoms = collect_group_geoms(
              static_cast<const InstanceGroup *>(entry.child), visiting);
          for (Geometry *geom : geoms) {
            apply_to_geom(geom);
          }
        }
      }
    }
  }

  /* convert object attributes to use the same data structures as geometry ones */
  vector<AttributeRequestSet> object_attributes(scene->objects.size());
  vector<AttributeSet> object_attribute_values;

  object_attribute_values.reserve(scene->objects.size());

  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];
    Geometry *geom = object->geometry;
    const size_t geom_idx = geom->index;

    assert(geom_idx < scene->geometry.size() && scene->geometry[geom_idx] == geom);

    object_attribute_values.push_back(AttributeSet(geom, ATTR_PRIM_GEOMETRY));

    AttributeRequestSet &geom_requests = geom_attributes[geom_idx];
    AttributeRequestSet &attributes = object_attributes[i];
    AttributeSet &values = object_attribute_values[i];

    for (size_t j = 0; j < object->attributes.size(); j++) {
      const ParamValue &param = object->attributes[j];

      /* add attributes that are requested and not already handled by the mesh */
      if (geom_requests.find(param.name()) && !geom->attributes.find(param.name())) {
        attributes.add(param.name());

        Attribute *attr = values.add(param.name(), param.type(), ATTR_ELEMENT_OBJECT);
        assert(param.nvalues() == attr->size);
        memcpy(attr->data_for_write(), param.data(), param.datasize());
      }
    }
  }

  /* mesh attribute are stored in a single array per data type. here we fill
   * those arrays, and set the offset and element type to create attribute
   * maps next */

  /* Pre-allocate attributes to avoid arrays re-allocation which would
   * take 2x of overall attribute memory usage.
   */
  AttributeTableBuilder builder(dscene);

  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];
    AttributeRequestSet &attributes = geom_attributes[i];
    unordered_set<const Attribute *> reserved;
    for (AttributeRequest &req : attributes.requests) {
      Attribute *attr = geom->attributes.find(req);
      if (attr && !reserved.insert(attr).second) {
        /* Store attribute requested in different ways once. */
        continue;
      }
      if (attr && (geom->is_hair() || geom->is_pointcloud())) {
        /* Special cases for packed position + radius. */
        if (attr->std == ATTR_STD_POSITION) {
          builder.reserve_position_radius(geom, attr);
          continue;
        }
        if (attr->std == ATTR_STD_RADIUS) {
          continue;
        }
      }
      builder.reserve(geom, attr, ATTR_PRIM_GEOMETRY);
    }
  }

  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];

    for (Attribute &attr : object_attribute_values[i].attributes) {
      builder.reserve(object->geometry, &attr, ATTR_PRIM_GEOMETRY);
    }
  }

  /* Collect and reserve multi-level InstanceEntry primvars (repacked through
   * source_instance_index() for compacted/flattened entries). */
  vector<InstanceEntryAttributePack> instance_packs;
  const CompiledInstancePlan &instance_plan = scene->object_manager->compiled_instance_plan();
  for (const CompiledInstanceGroup &cg : instance_plan.groups) {
    for (const CompiledInstanceEntry &ce : cg.entries) {
      if (ce.source_group == nullptr || ce.source_entry_index < 0 ||
          size_t(ce.source_entry_index) >= ce.source_group->entries.size())
      {
        continue;
      }
      const InstanceEntry &src_entry = ce.source_group->entries[ce.source_entry_index];
      if (src_entry.attributes.attributes.empty()) {
        continue;
      }
      InstanceEntryAttributePack pack;
      pack.entry_id = ce.entry_id;
      pack.entry = &ce;
      for (const Attribute &attr : src_entry.attributes.attributes) {
        if (!instance_attr_is_packable(attr, ce)) {
          continue;
        }
        pack.attrs.push_back(&attr);
        builder.reserve_instance_attr(attr, instance_attr_per_step(attr, ce));
      }
      if (!pack.attrs.empty()) {
        pack.types.resize(pack.attrs.size());
        pack.descs.resize(pack.attrs.size());
        instance_packs.push_back(std::move(pack));
      }
    }
  }

  builder.alloc();

  /* The order of those flags needs to match that of AttrKernelDataType. */
  const bool attributes_need_realloc[int(AttrKernelDataType::NUM)] = {
      dscene->attributes_float.need_realloc(),
      dscene->attributes_float2.need_realloc(),
      dscene->attributes_float3.need_realloc(),
      dscene->attributes_float4.need_realloc(),
      dscene->attributes_uchar4.need_realloc(),
      dscene->attributes_normal.need_realloc(),
      dscene->attributes_quaternion.need_realloc(),
      dscene->attributes_spherical_harmonics_rest.need_realloc(),
  };

  /* Fill in attributes. */
  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];
    AttributeRequestSet &attributes = geom_attributes[i];

    unordered_map<const Attribute *, const AttributeRequest *> added;

    for (AttributeRequest &req : attributes.requests) {
      Attribute *attr = geom->attributes.find(req);

      if (attr) {
        const auto it = added.find(attr);
        if (it != added.end()) {
          /* Store attribute requested in different ways once. */
          req.type = it->second->type;
          req.desc = it->second->desc;
          continue;
        }
        added[attr] = &req;

        /* force a copy if we need to reallocate all the data */
        attr->modified |= attributes_need_realloc[int(Attribute::kernel_type(*attr))];
      }

      builder.add(geom, attr, ATTR_PRIM_GEOMETRY, req.type, req.desc);

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];
    AttributeRequestSet &attributes = object_attributes[i];
    AttributeSet &values = object_attribute_values[i];

    unordered_map<const Attribute *, const AttributeRequest *> added;

    for (AttributeRequest &req : attributes.requests) {
      Attribute *attr = values.find(req);

      if (attr) {
        const auto it = added.find(attr);
        if (it != added.end()) {
          /* Store attribute requested in different ways once. */
          req.type = it->second->type;
          req.desc = it->second->desc;
          continue;
        }
        added[attr] = &req;

        attr->modified |= attributes_need_realloc[int(Attribute::kernel_type(*attr))];
      }

      builder.add(object->geometry, attr, ATTR_PRIM_GEOMETRY, req.type, req.desc);

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  for (InstanceEntryAttributePack &pack : instance_packs) {
    for (size_t a = 0; a < pack.attrs.size(); ++a) {
      builder.add_instance_attr(*pack.attrs[a], *pack.entry, pack.types[a], pack.descs[a]);
    }
    if (progress.get_cancel()) {
      return;
    }
  }

  /* create attribute lookup maps */
  if (scene->shader_manager->use_osl()) {
    update_osl_globals(device, scene);
  }

  vector<size_t> object_attr_map_offsets;
  update_svm_attributes_with_instances(
      dscene, scene, geom_attributes, object_attributes, object_attr_map_offsets, instance_packs);
  for (size_t i = 0; i < scene->objects.size() && i < object_attr_map_offsets.size(); i++) {
    scene->objects[i]->attr_map_offset = object_attr_map_offsets[i];
  }

  if (progress.get_cancel()) {
    return;
  }

  /* copy to device */
  progress.set_status("Updating Mesh", "Copying Attributes to device");

  builder.copy_to_device_if_modified();

  if (progress.get_cancel()) {
    return;
  }

  /* After mesh attributes and patch tables have been copied to device memory,
   * we need to update offsets in the objects. */
  scene->object_manager->device_update_geom_offsets(device, dscene, scene);
}

CCL_NAMESPACE_END
