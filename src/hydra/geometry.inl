/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/geometry.h"
#include "hydra/instancer.h"
#include "hydra/material.h"
#include "hydra/session.h"
#include "hydra/util.h"
#include "scene/geometry.h"
#include "scene/hair.h"
#include "scene/instance_group.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pointcloud.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/volume.h"
#include "session/session.h"
#include "util/hash.h"
#include "util/tbb.h"

#include <pxr/base/tf/getenv.h>
#include <pxr/base/vt/value.h>
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <unordered_map>

#include <pxr/imaging/hd/dataSource.h>
#include <pxr/imaging/hd/materialBindingSchema.h>
#include <pxr/imaging/hd/materialBindingsSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/xformSchema.h>

HDCYCLES_NAMESPACE_OPEN_SCOPE

extern Transform convert_transform(const GfMatrix4d &matrix);

/* Atelier packed instances (docs/cycles-instancing.md): the env kill-switch
 * HD_CYCLES_PACK_INSTANCES=0 restores the per-object instance path for
 * A/B comparison. */
inline bool instance_packing_enabled()
{
  static const bool enabled = []() {
    const std::string env = TfGetenv("HD_CYCLES_PACK_INSTANCES", "1");
    return !(env == "0" || env == "false");
  }();
  return enabled;
}

/* Inspect a Shader's compiled emission flag AND its ShaderGraph directly so
 * emissive prototypes and emissive overrides are detected during Hydra sync,
 * before Shader::estimate_emission() runs during device_update(). */
inline bool shader_output_may_emit(const ShaderOutput *output, const int depth = 0)
{
  if (!output || !output->parent || depth > 32) {
    return false;
  }
  ShaderNode *node = output->parent;
  if (node->type == EmissionNode::get_node_type() ||
      node->type == BackgroundNode::get_node_type() ||
      node->type == PrincipledBsdfNode::get_node_type())
  {
    const bool isPrincipled = (node->type == PrincipledBsdfNode::get_node_type());
    const ShaderInput *colorIn = node->input(isPrincipled ? "Emission Color" : "Color");
    const ShaderInput *strengthIn = node->input(isPrincipled ? "Emission Strength" : "Strength");
    const bool hasColor = colorIn && (colorIn->link != nullptr ||
                                      !is_zero(node->get_float3(colorIn->socket_type)));
    const bool hasStrength = strengthIn && (strengthIn->link != nullptr ||
                                            node->get_float(strengthIn->socket_type) != 0.0f);
    return hasColor && hasStrength;
  }
  if (node->type == AddClosureNode::get_node_type()) {
    const ShaderInput *c1 = node->input("Closure1");
    const ShaderInput *c2 = node->input("Closure2");
    return (c1 && shader_output_may_emit(c1->link, depth + 1)) ||
           (c2 && shader_output_may_emit(c2->link, depth + 1));
  }
  if (node->type == MixClosureNode::get_node_type()) {
    const ShaderInput *facIn = node->input("Fac");
    const ShaderInput *c1 = node->input("Closure1");
    const ShaderInput *c2 = node->input("Closure2");
    if (facIn && facIn->link == nullptr) {
      const float fac = node->get_float(facIn->socket_type);
      if (fac <= 0.0f) {
        return c1 && shader_output_may_emit(c1->link, depth + 1);
      }
      if (fac >= 1.0f) {
        return c2 && shader_output_may_emit(c2->link, depth + 1);
      }
    }
    return (c1 && shader_output_may_emit(c1->link, depth + 1)) ||
           (c2 && shader_output_may_emit(c2->link, depth + 1));
  }
  if (node->has_surface_emission()) {
    return true;
  }
  if (output->type() == SocketType::CLOSURE) {
    for (const ShaderInput *in : node->inputs) {
      if (in->type() == SocketType::CLOSURE && in->link &&
          shader_output_may_emit(in->link, depth + 1))
      {
        return true;
      }
    }
  }
  return false;
}

inline bool shader_is_emissive(const Shader *shader)
{
  if (!shader) {
    return false;
  }
  if (shader->emission_sampling != EMISSION_SAMPLING_NONE) {
    return true;
  }
  if (!shader->graph) {
    return false;
  }
  const OutputNode *out = shader->graph->output();
  if (!out) {
    return false;
  }
  const ShaderInput *surf = const_cast<OutputNode *>(out)->input("Surface");
  return surf && shader_output_may_emit(surf->link);
}

/* Device & geometry capability gate for InstanceGroup multi-level instancing
 * (spec §5.1). MetalRT v1 gates InstanceGroup to Geometry::MESH only; Embree,
 * OptiX, HIPRT, and oneAPI allow MESH, HAIR, and POINTCLOUD. Volumes and BVH2
 * devices fall back to flattened per-object instances. */
inline bool device_supports_multilevel(const Device *device, const Geometry *geom)
{
  if (!device || !geom) {
    return false;
  }
  if (geom->geometry_type == Geometry::VOLUME) {
    return false;
  }
  const DeviceType devType = device->info.type;
  const BVHLayoutMask bvhMask = device->get_bvh_layout_mask(0);
#if defined(WITH_EMBREE)
  if (devType == DEVICE_CPU && (bvhMask & BVH_LAYOUT_EMBREE) != 0) {
    return true;
  }
#endif
#if defined(WITH_METAL)
  if (devType == DEVICE_METAL && (bvhMask & BVH_LAYOUT_METAL) != 0) {
    return (geom->geometry_type == Geometry::MESH);
  }
#endif
#if defined(WITH_OPTIX)
  if (devType == DEVICE_OPTIX && (bvhMask & BVH_LAYOUT_OPTIX) != 0) {
    return true;
  }
#endif
#if defined(WITH_HIPRT)
  if (devType == DEVICE_HIP && (bvhMask & BVH_LAYOUT_HIPRT) != 0) {
    return true;
  }
#endif
#if defined(WITH_ONEAPI)
  if (devType == DEVICE_ONEAPI && (bvhMask & BVH_LAYOUT_EMBREE) != 0) {
    return true;
  }
#endif
  return false;
}

template<typename CyclesBase>
inline CyclesBase *clone_geometry_with_override_shader(Scene *scene,
                                                       const CyclesBase *src,
                                                       Shader *overrideShader,
                                                       const ustring &cloneName)
{
  if (!scene || !src || !overrideShader) {
    return nullptr;
  }
  CyclesBase *dst = scene->create_node<CyclesBase>();
  dst->name = cloneName;
  dst->set_motion_steps(src->get_motion_steps());
  dst->set_use_motion_blur(src->get_use_motion_blur());

  auto copy_attributes = [dst](const AttributeSet &srcAttrs, AttributeSet &dstAttrs) {
    for (const Attribute &a : srcAttrs.attributes) {
      Attribute *da = nullptr;
      if (a.std == ATTR_STD_POSITION || a.std == ATTR_STD_RADIUS) {
        da = dstAttrs.find(a.std);
      }
      if (!da) {
        da = dstAttrs.add(a.name, a.type, a.element);
        da->std = a.std;
      }
      da->flags = a.flags;
      da->resize(a.size);
      const size_t bytes = a.data_sizeof() * a.size;
      if (bytes > 0 && a.data(0)) {
        if (void *dst_data = da->data_for_write(0)) {
          std::memcpy(dst_data, a.data(0), bytes);
        }
      }
      if (a.has_motion()) {
        da->add_motion(dst);
        const int steps = std::min(a.num_motion_steps(), da->num_motion_steps());
        for (int s = 1; s < steps; ++s) {
          if (bytes > 0 && a.data(s)) {
            if (void *dst_step = da->data_for_write(s)) {
              std::memcpy(dst_step, a.data(s), bytes);
            }
          }
        }
      }
    }
  };

  /* Node::set() takes ownership of array arguments (emptying the source), so
   * always copy into a temporary before calling set_* on the clone. */
  if constexpr (std::is_same_v<CyclesBase, Mesh>) {
    dst->set_subdivision_type(src->get_subdivision_type());
    dst->resize_mesh(int(src->num_verts()), int(src->num_triangles()));
    array<int> tris = const_cast<Mesh *>(src)->get_triangles();
    array<int> shaders = const_cast<Mesh *>(src)->get_shader();
    array<bool> smooth = const_cast<Mesh *>(src)->get_smooth();
    dst->set_triangles(tris);
    dst->set_shader(shaders);
    dst->set_smooth(smooth);
    copy_attributes(src->attributes, dst->attributes);
    if (src->num_verts() > 0) {
      dst->tag_position_modified();
    }
    dst->tag_triangles_modified();
    dst->tag_shader_modified();
    dst->tag_smooth_modified();
  }
  else if constexpr (std::is_same_v<CyclesBase, Hair>) {
    dst->resize_curves(int(src->num_curves()), int(src->num_keys()));
    array<int> firstKey = const_cast<Hair *>(src)->get_curve_first_key();
    array<int> curveShader = const_cast<Hair *>(src)->get_curve_shader();
    dst->set_curve_first_key(firstKey);
    dst->set_curve_shader(curveShader);
    dst->curve_shape = src->curve_shape;
    copy_attributes(src->attributes, dst->attributes);
    dst->tag_position_modified();
    dst->tag_radius_modified();
    dst->tag_curve_first_key_modified();
    dst->tag_curve_shader_modified();
  }
  else if constexpr (std::is_same_v<CyclesBase, PointCloud>) {
    dst->resize(int(src->num_points()));
    array<int> shaders = const_cast<PointCloud *>(src)->get_shader();
    dst->set_shader(shaders);
    copy_attributes(src->attributes, dst->attributes);
    dst->tag_position_modified();
    dst->tag_radius_modified();
    dst->tag_shader_modified();
  }
  else {
    scene->delete_node(dst);
    return nullptr;
  }

  array<Node *> used(1);
  used[0] = overrideShader;
  overrideShader->tag_used(scene);
  dst->set_used_shaders(used);
  dst->tag_update(scene, true);
  return dst;
}

inline void set_object_param_float3(Object *instance, const ustring &name, const GfVec3f &v)
{
  const packed_float3 val(make_float3(v[0], v[1], v[2]));
  for (ParamValue &param : instance->attributes) {
    if (param.name() == name) {
      param = ParamValue(name, TypeVector, 1, &val);
      return;
    }
  }
  instance->attributes.emplace_back(name, TypeVector, 1, &val);
}

template<typename Base, typename CyclesBase>
HdCyclesGeometry<Base, CyclesBase>::HdCyclesGeometry(const SdfPath &rprimId)
    : Base(rprimId), _geomTransform(1.0)
{
}

template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::_InitRepr(const TfToken &reprToken,
                                                   HdDirtyBits *dirtyBits)
{
  TF_UNUSED(reprToken);
  TF_UNUSED(dirtyBits);
}

template<typename Base, typename CyclesBase>
HdDirtyBits HdCyclesGeometry<Base, CyclesBase>::GetInitialDirtyBitsMask() const
{
  return HdChangeTracker::DirtyPrimID | HdChangeTracker::DirtyTransform |
         HdChangeTracker::DirtyMaterialId | HdChangeTracker::DirtyVisibility |
         HdChangeTracker::DirtyInstancer;
}

template<typename Base, typename CyclesBase>
HdDirtyBits HdCyclesGeometry<Base, CyclesBase>::_PropagateDirtyBits(HdDirtyBits bits) const
{
  return bits;
}

template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::Sync(HdSceneDelegate *sceneDelegate,
                                              HdRenderParam *renderParam,
                                              HdDirtyBits *dirtyBits,
                                              const TfToken &reprToken)
{
  TF_UNUSED(reprToken);

  if (*dirtyBits == HdChangeTracker::Clean) {
    return;
  }

  auto *const hdSession = static_cast<HdCyclesSession *>(renderParam);
  const HdCyclesSession::ShutterConfig shutter = hdSession->GetShutterConfig();
  const bool motionChanged = (_lastMotionRevision != shutter.revision);

  if (!_motionRegistered && !std::is_same_v<CyclesBase, Volume>) {
    hdSession->RegisterMotionRprim(this, &sceneDelegate->GetRenderIndex(), Base::GetId());
    _motionRegistered = true;
  }

  Base::_UpdateInstancer(sceneDelegate, dirtyBits);
  HdInstancer::_SyncInstancerAndParents(sceneDelegate->GetRenderIndex(), Base::GetInstancerId());
  Base::_UpdateVisibility(sceneDelegate, dirtyBits);

  /* Atelier patch 0037 — transform-only fast path. Skip when attached to an
   * InstanceGroup, when motion blur is active, or when motion settings changed
   * so InstanceGroup leaf transforms and motion arrays stay synchronized. */
  if (_geom && !_attachedGroup && !motionChanged && !shutter.motionBlur &&
      *dirtyBits == HdChangeTracker::DirtyTransform &&
      !HdChangeTracker::IsInstancerDirty(*dirtyBits, Base::GetId()))
  {
    const SdfPath &id = Base::GetId();
    const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
    if (auto matrixDs = HdXformSchema::GetFromParent(prim.dataSource).GetMatrix()) {
      _geomTransform = matrixDs->GetTypedValue(0.0f);
    }
    else {
      _geomTransform = GfMatrix4d(1.0);
    }
    const float metersPerUnit = hdSession->GetStageMetersPerUnit();
    const Transform tfm = transform_scale(make_float3(metersPerUnit)) *
                          convert_transform(_geomTransform);
    if (_instances.size() == 1) {
      _instances[0]->set_tfm(tfm);
      array<Transform> emptyMotion;
      _instances[0]->set_motion(emptyMotion);
      {
        const SceneLock lock(renderParam);
        _instances[0]->tag_update(lock.scene);
      }
      *dirtyBits = HdChangeTracker::Clean;
      return;
    }
  }

  /* ---- Gather (W6, docs/performance-plan.md): every scene-index read, unlocked. ---- */

  const SdfPath &id = Base::GetId();
  const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
  const HdContainerDataSourceHandle &primDs = prim.dataSource;

  const HdCyclesMaterial *material = nullptr;
  const bool dirtyMaterial = (*dirtyBits & HdChangeTracker::DirtyMaterialId) != 0;
  if (dirtyMaterial) {
    SdfPath materialId;
    /* Purpose here matches #HdCyclesDelegate::GetMaterialBindingPurpose. */
    if (auto pathDs =
            HdMaterialBindingsSchema::GetFromParent(primDs).GetMaterialBinding().GetPath())
    {
      materialId = pathDs->GetTypedValue(0.0f);
    }
    Base::SetMaterialId(materialId);

    material = static_cast<const HdCyclesMaterial *>(
        sceneDelegate->GetRenderIndex().GetSprim(HdPrimTypeTokens->material,
                                                 Base::GetMaterialId()));
  }

  /* Contract 1: cycles:materialOverrides::hasExplicitBinding on leaf Rprims. */
  if (primDs) {
    const HdContainerDataSourceHandle matOvDs =
        HdContainerDataSource::Cast(primDs->Get(TfToken("cycles:materialOverrides")));
    if (const auto ds = HdSampledDataSource::Cast(
            matOvDs ? matOvDs->Get(TfToken("hasExplicitBinding")) : nullptr))
    {
      const VtValue val = ds->GetValue(0.0f);
      if (val.IsHolding<bool>()) {
        _hasExplicitMaterialBinding = val.UncheckedGet<bool>();
      }
      else {
        _hasExplicitMaterialBinding = !Base::GetMaterialId().IsEmpty();
      }
    }
    else {
      _hasExplicitMaterialBinding = !Base::GetMaterialId().IsEmpty();
    }
  }
  else {
    _hasExplicitMaterialBinding = !Base::GetMaterialId().IsEmpty();
  }

  /* Contract 2: sample leaf _geomTransform uniformly across shutter when motion_blur is on. */
  const bool sampleLeafMotion = shutter.motionBlur && (shutter.shutterClose > shutter.shutterOpen) &&
                                (shutter.motionSteps > 1);
  if (HdChangeTracker::IsTransformDirty(*dirtyBits, id) || motionChanged ||
      _geomTransformSamples.empty())
  {
    _geomTransform = GfMatrix4d(1.0);
    _geomTransformSamples.clear();
    if (auto matrixDs = HdXformSchema::GetFromParent(primDs).GetMatrix()) {
      _geomTransform = matrixDs->GetTypedValue(0.0f);
      if (sampleLeafMotion) {
        SampleUniformShutter<GfMatrix4d>(matrixDs,
                                         shutter.shutterOpen,
                                         shutter.shutterClose,
                                         shutter.motionSteps,
                                         _geomTransformSamples);
      }
      else {
        _geomTransformSamples.push_back(_geomTransform);
      }
    }
    else {
      _geomTransformSamples.push_back(GfMatrix4d(1.0));
    }
  }

  const bool needInstanceSync = HdChangeTracker::IsTransformDirty(*dirtyBits, id) ||
                                HdChangeTracker::IsInstancerDirty(*dirtyBits, id) ||
                                motionChanged || dirtyMaterial;
  bool all_masked = false;
  HdCyclesInstancer *instancer = nullptr;
  HdCyclesInstancer::EntryBuildData multilevelEntryData;
  HdCyclesInstancer::FlattenedInstanceData flatData;
  bool useMultilevelCandidate = false;

  if (needInstanceSync) {
    instancer = static_cast<HdCyclesInstancer *>(
        sceneDelegate->GetRenderIndex().GetInstancer(Base::GetInstancerId()));
    if (instancer) {
      const bool mlEnabled = MultilevelInstancesEnabled();
      if (mlEnabled && !std::is_same_v<CyclesBase, Volume>) {
        useMultilevelCandidate = true;
        instancer->BuildEntryDataUnlocked(
            id, _geomTransformSamples, hdSession, multilevelEntryData);
        all_masked = multilevelEntryData.allMasked;
      }
      if (!mlEnabled || std::is_same_v<CyclesBase, Volume>) {
        instancer->ComputeFlattenedInstanceData(id, _geomTransformSamples, shutter, flatData);
        all_masked = flatData.allMasked;
      }
    }
    else {
      flatData.instanceCount = 1;
      flatData.numMotionSteps = (_geomTransformSamples.size() > 1) ?
                                    static_cast<uint16_t>(_geomTransformSamples.size()) :
                                    uint16_t(1);
      flatData.transforms.resize(flatData.numMotionSteps);
      for (uint16_t s = 0; s < flatData.numMotionSteps; ++s) {
        flatData.transforms[s] = convert_transform(
            (_geomTransformSamples.size() > 1) ? _geomTransformSamples[s] : _geomTransform);
      }
    }
  }

  /* Per-type reads (mesh topology/points/normals/primvars, unlocked). */
  Gather(sceneDelegate, *dirtyBits);

  /* Atelier patch: receiver/blocker set ids from cycles:lightLinking. */
  bool have_light_linking = false;
  int receiver_light_set = 0;
  int blocker_shadow_set = 0;
  if (prim.dataSource) {
    const HdContainerDataSourceHandle linkingDs =
        HdContainerDataSource::Cast(prim.dataSource->Get(TfToken("cycles:lightLinking")));
    if (linkingDs) {
      have_light_linking = true;
      if (const HdSampledDataSourceHandle ds =
              HdSampledDataSource::Cast(linkingDs->Get(TfToken("receiverLightSet"))))
      {
        const VtValue value = ds->GetValue(0.0f);
        if (value.IsHolding<int>()) {
          receiver_light_set = value.UncheckedGet<int>();
        }
      }
      if (const HdSampledDataSourceHandle ds =
              HdSampledDataSource::Cast(linkingDs->Get(TfToken("blockerShadowSet"))))
      {
        const VtValue value = ds->GetValue(0.0f);
        if (value.IsHolding<int>()) {
          blocker_shadow_set = value.UncheckedGet<int>();
        }
      }
    }
  }

  /* Nested SSS group membership and priority (P2.4). */
  int sss_group_id = 0;
  int sss_priority = 0;
  bool have_sss_group_attrs = false;
  if (prim.dataSource) {
    auto extract_int = [](const VtValue &value, int &out) -> bool {
      if (value.IsHolding<int>()) {
        out = value.UncheckedGet<int>();
        return true;
      }
      if (value.IsHolding<VtIntArray>()) {
        const VtIntArray &arr = value.UncheckedGet<VtIntArray>();
        if (!arr.empty()) {
          out = arr[0];
          return true;
        }
      }
      return false;
    };

    const HdPrimvarsSchema primvars = HdPrimvarsSchema::GetFromParent(prim.dataSource);
    if (primvars) {
      const VtValue gid_val = ReadPrimvar(primvars, TfToken("cycles:sss_group_id"));
      if (extract_int(gid_val, sss_group_id)) {
        have_sss_group_attrs = true;
      }
      const VtValue prio_val = ReadPrimvar(primvars, TfToken("cycles:sss_priority"));
      if (extract_int(prio_val, sss_priority)) {
        have_sss_group_attrs = true;
      }
    }
    if (const HdContainerDataSourceHandle sssDs =
            HdContainerDataSource::Cast(prim.dataSource->Get(TfToken("cycles:sss"))))
    {
      if (const HdSampledDataSourceHandle ds =
              HdSampledDataSource::Cast(sssDs->Get(TfToken("groupId"))))
      {
        if (extract_int(ds->GetValue(0.0f), sss_group_id)) {
          have_sss_group_attrs = true;
        }
      }
      if (const HdSampledDataSourceHandle ds =
              HdSampledDataSource::Cast(sssDs->Get(TfToken("priority"))))
      {
        if (extract_int(ds->GetValue(0.0f), sss_priority)) {
          have_sss_group_attrs = true;
        }
      }
    }
  }

  const int passId = HdCyclesPassIdFromPath(id);
  const ustring geomName(Base::GetId().GetString());
  const uint geomRandomId = hash_string(geomName.c_str());

  bool useMultilevel = false;
  bool pack = false;
  bool instances_dirty = false;
  bool linking_changed = false;
  bool fallbackNeedsShaderClone = false;
  std::vector<Shader *> fallbackResolvedShaders;

  /* Determine whether a multilevel candidate must actually fall back (emissive /
   * device / BVH2 / MetalRT non-mesh). If so, compute flattened data outside SceneLock. */
  if (useMultilevelCandidate) {
    std::vector<HdCyclesInstancer::FlattenedMaterialOverride> ancestorOverrides;
    instancer->CollectAncestorOverrideMaterials(id, ancestorOverrides);

    bool supported = false;
    {
      const SceneLock lock(renderParam);
      InitializeLocked(renderParam, geomName, geomRandomId);
      if (dirtyMaterial) {
        array<Node *> usedShaders(1);
        if (material && material->GetCyclesShader()) {
          usedShaders[0] = material->GetCyclesShader();
        }
        else if (_geom->geometry_type == Geometry::VOLUME) {
          usedShaders[0] = lock.scene->default_volume;
        }
        else {
          usedShaders[0] = lock.scene->default_surface;
        }
        for (Node *shader : usedShaders) {
          static_cast<Shader *>(shader)->tag_used(lock.scene);
        }
        _geom->set_used_shaders(usedShaders);
        hdSession->TrackMaterialBinding(_geom, Base::GetMaterialId());
      }
      PopulateShadersLocked(sceneDelegate, *dirtyBits, lock.scene);

      const Device *device = hdSession->session->device.get();
      supported = device_supports_multilevel(device, _geom) &&
                  (lock.scene->params.bvh_layout != BVH_LAYOUT_BVH2);
      if (supported) {
        for (const Node *shaderNode : _geom->get_used_shaders()) {
          if (shader_is_emissive(static_cast<const Shader *>(shaderNode))) {
            supported = false;
            break;
          }
        }
      }
      if (supported) {
        for (const auto &ov : ancestorOverrides) {
          if ((ov.strength == 1 || !_hasExplicitMaterialBinding) && ov.material &&
              shader_is_emissive(ov.material->GetCyclesShader()))
          {
            supported = false;
            break;
          }
        }
      }
    }
    if (!supported) {
      instancer->ComputeFlattenedInstanceData(id, _geomTransformSamples, shutter, flatData);
      all_masked = flatData.allMasked;
    }
    else {
      useMultilevel = true;
    }
  }

  // Phase 1: scene-graph structure under the scene mutex.
  {
    const SceneLock lock(renderParam);

    InitializeLocked(renderParam, geomName, geomRandomId);

    if (!useMultilevelCandidate) {
      if (dirtyMaterial) {
        array<Node *> usedShaders(1);
        if (material && material->GetCyclesShader()) {
          usedShaders[0] = material->GetCyclesShader();
        }
        else if (_geom->geometry_type == Geometry::VOLUME) {
          usedShaders[0] = lock.scene->default_volume;
        }
        else {
          usedShaders[0] = lock.scene->default_surface;
        }

        for (Node *shader : usedShaders) {
          static_cast<Shader *>(shader)->tag_used(lock.scene);
        }

        _geom->set_used_shaders(usedShaders);
        hdSession->TrackMaterialBinding(_geom, Base::GetMaterialId());
      }
      PopulateShadersLocked(sceneDelegate, *dirtyBits, lock.scene);
    }

    if (needInstanceSync) {
      /* Clear any old fallback override clones before re-evaluating instances. */
      for (Geometry *cloneGeom : _fallbackOverrideGeoms) {
        hdSession->DeleteNode(cloneGeom);
      }
      _fallbackOverrideGeoms.clear();
      hdSession->UntrackGeometryOverrideShaders(_geom);

      if (useMultilevel) {
        /* If re-parented to a different instancer, unregister from the old one first. */
        if (_attachedGroup && !_attachedInstancerId.IsEmpty() &&
            _attachedInstancerId != Base::GetInstancerId())
        {
          if (auto *oldInst = static_cast<HdCyclesInstancer *>(
                  sceneDelegate->GetRenderIndex().GetInstancer(_attachedInstancerId)))
          {
            oldInst->UnregisterChildLocked(hdSession, lock.scene, id, _instances[0]);
          }
          _attachedGroup = nullptr;
          _attachedInstancerId = SdfPath();
        }

        for (size_t i = 1; i < _instances.size(); ++i) {
          hdSession->DeleteNode(_instances[i]);
        }
        _instances.resize(1);

        Object *leafObj = _instances[0];
        if (leafObj->is_packed()) {
          leafObj->instance_tfm.clear();
          leafObj->tag_modified();
        }
        leafObj->set_geometry(_geom);
        leafObj->attach_to_root = false;
        leafObj->has_explicit_material_binding = _hasExplicitMaterialBinding;
        leafObj->set_tfm(transform_identity());
        array<Transform> emptyMotion;
        leafObj->set_motion(emptyMotion);
        leafObj->attributes.front() = ParamValue(HdAovTokens->instanceId.GetString(), +0.0f);

        bool structOrOverrideChanged = false;
        _attachedGroup = instancer->CommitChildEntryLocked(hdSession,
                                                           lock.scene,
                                                           id,
                                                           InstanceEntry::CHILD_OBJECT,
                                                           leafObj,
                                                           _geomTransformSamples,
                                                           multilevelEntryData,
                                                           &structOrOverrideChanged);
        _attachedInstancerId = Base::GetInstancerId();
        if (structOrOverrideChanged) {
          hdSession->MarkGlobalAttributesDirty();
        }
        instances_dirty = true;
      }
      else {
        /* Flattened fallback (or un-instanced Rprim). */
        if (_attachedGroup) {
          if (!_attachedInstancerId.IsEmpty()) {
            if (auto *oldInst = static_cast<HdCyclesInstancer *>(
                    sceneDelegate->GetRenderIndex().GetInstancer(_attachedInstancerId)))
            {
              oldInst->UnregisterChildLocked(hdSession, lock.scene, id, _instances[0]);
            }
          }
          _attachedGroup = nullptr;
          _attachedInstancerId = SdfPath();
        }

        const size_t newSize = (flatData.instanceCount > 0) ? flatData.instanceCount : 1u;

        /* Single-level packed instance path stays active only when no overrides,
         * primvars, linking overrides, or motion blur require per-object state. */
        pack = (instancer != nullptr) && (newSize > 1) && instance_packing_enabled() &&
               !flatData.hasAnyOverrideOrPrimvar && (flatData.numMotionSteps <= 1) &&
               (lock.scene->need_motion() == Scene::MOTION_NONE);
        if (pack) {
          const Device *device = hdSession->session->device.get();
          const DeviceType devType = device->info.type;
          bool deviceSupportsPacked = false;
#if defined(WITH_EMBREE)
          if (devType == DEVICE_CPU) {
            deviceSupportsPacked = true;
          }
#endif
#if defined(WITH_METAL)
          if (devType == DEVICE_METAL &&
              (device->get_bvh_layout_mask(0) & BVH_LAYOUT_METAL) != 0)
          {
            deviceSupportsPacked = true;
          }
#endif
          pack = deviceSupportsPacked && (_geom->geometry_type == Geometry::MESH);
        }
        if (pack) {
          for (const Node *shaderNode : _geom->get_used_shaders()) {
            if (shader_is_emissive(static_cast<const Shader *>(shaderNode))) {
              pack = false;
              break;
            }
          }
        }

        if (pack) {
          for (size_t i = 1; i < _instances.size(); ++i) {
            hdSession->DeleteNode(_instances[i]);
          }
          _instances.resize(1);
          _instances[0]->attach_to_root = true;
          _instances[0]->has_explicit_material_binding = _hasExplicitMaterialBinding;
          _instances[0]->set_geometry(_geom);
          _instances[0]->attributes.front() = ParamValue(HdAovTokens->instanceId.GetString(),
                                                         +0.0f);
        }
        else {
          const size_t oldSize = _instances.size();
          if (oldSize > 0 && _instances[0]->is_packed()) {
            _instances[0]->instance_tfm.clear();
            _instances[0]->tag_modified();
          }
          for (size_t i = newSize; i < oldSize; ++i) {
            hdSession->DeleteNode(_instances[i]);
          }
          _instances.resize(newSize);
          for (size_t i = oldSize; i < newSize; ++i) {
            _instances[i] = lock.scene->create_node<Object>();
            InitializeInstance(static_cast<int>(i), geomRandomId);
          }
          for (Object *ob : _instances) {
            ob->attach_to_root = true;
            ob->has_explicit_material_binding = _hasExplicitMaterialBinding;
            ob->set_geometry(_geom);
          }
          if (newSize > oldSize) {
            hdSession->MarkSceneOrderDirty();
          }

          /* Resolve per-instance material overrides for flattened parity. */
          if (instancer && !flatData.materialOverrides.empty() && !all_masked) {
            Shader *baseShader = _geom->get_used_shaders().empty() ?
                                     lock.scene->default_surface :
                                     static_cast<Shader *>(_geom->get_used_shaders()[0]);
            fallbackResolvedShaders.resize(newSize, baseShader);
            for (size_t i = 0; i < newSize && i < flatData.materialOverrides.size(); ++i) {
              const auto &ov = flatData.materialOverrides[i];
              Shader *ovShader = ov.material ? ov.material->GetCyclesShader() : nullptr;
              if (!ovShader) {
                continue;
              }
              if (ov.strength == 1 || !_hasExplicitMaterialBinding) {
                fallbackResolvedShaders[i] = ovShader;
                ovShader->tag_used(lock.scene);
              }
            }
            bool uniform = true;
            for (size_t i = 1; i < newSize; ++i) {
              if (fallbackResolvedShaders[i] != fallbackResolvedShaders[0]) {
                uniform = false;
                break;
              }
            }
            if (uniform) {
              if (fallbackResolvedShaders[0] != baseShader) {
                Shader *uniformShader = fallbackResolvedShaders[0];
                array<Node *> used = _geom->get_used_shaders();
                if (used.empty()) {
                  used.push_back_slow(uniformShader);
                }
                else {
                  used[0] = uniformShader;
                }
                _geom->set_used_shaders(used);
                hdSession->MarkGlobalAttributesDirty();
              }
            }
            else {
              fallbackNeedsShaderClone = true;
              std::vector<const Shader *> overrideShaders;
              overrideShaders.reserve(newSize);
              for (Shader *sh : fallbackResolvedShaders) {
                if (sh && sh != baseShader) {
                  overrideShaders.push_back(sh);
                }
              }
              hdSession->TrackGeometryOverrideShaders(_geom, overrideShaders);
              hdSession->MarkGlobalAttributesDirty();
            }
          }
        }
        instances_dirty = true;
      }
    }

    /* Ensure the thread-safe global attribute snapshot reflects any shader,
     * override, pass, or integrator changes before Phase-2 Populate(). */
    hdSession->EnsureGlobalAttributesLocked(lock.scene);
  }  // Phase 1: scene mutex released here.

  // Phase 2: per-prim data writes, unlocked.
  if (instances_dirty && !useMultilevel) {
    if (pack) {
      Object *prototype = _instances[0];
      prototype->instance_tfm.resize(flatData.instanceCount);
      Transform *const packedTfm = prototype->instance_tfm.data();
      const Transform *const srcTfms = flatData.transforms.data();
      const size_t numTfms = flatData.instanceCount;
      parallel_for(blocked_range<size_t>(0, numTfms, 4096),
                   [&](const blocked_range<size_t> &r) {
                     for (size_t i = r.begin(); i != r.end(); i++) {
                       packedTfm[i] = srcTfms[i];
                     }
                   });
      prototype->set_tfm(transform_identity());
      array<Transform> emptyMotion;
      prototype->set_motion(emptyMotion);
      prototype->tag_modified();
    }
    else {
      const uint16_t steps = (flatData.numMotionSteps > 1) ? flatData.numMotionSteps : uint16_t(1);
      const size_t count = (flatData.instanceCount > 0) ? flatData.instanceCount : 1u;
      for (size_t i = 0; i < count; ++i) {
        Object *const instance = _instances[i];
        if (all_masked || flatData.transforms.empty()) {
          instance->set_tfm(transform_identity());
          array<Transform> emptyMotion;
          instance->set_motion(emptyMotion);
        }
        else if (steps > 1) {
          array<Transform> motionArr(steps);
          for (uint16_t s = 0; s < steps; ++s) {
            motionArr[s] = flatData.transforms[i * size_t(steps) + s];
          }
          instance->set_tfm(motionArr[steps / 2]);
          instance->set_motion(motionArr);
        }
        else {
          instance->set_tfm(flatData.transforms[i]);
          array<Transform> emptyMotion;
          instance->set_motion(emptyMotion);
        }

        instance->attributes.front() = ParamValue(HdAovTokens->instanceId.GetString(),
                                                  instancer ? static_cast<float>(i) : -1.0f);

        if (instancer && i < flatData.displayColors.size()) {
          set_object_param_float3(instance, ustring("displayColor"), flatData.displayColors[i]);
        }
      }
    }
  }

  for (Object *instance : _instances) {
    instance->set_visibility(Base::IsVisible() ? PATH_RAY_VISIBILITY_ALL : 0);
  }
  for (Object *instance : _instances) {
    instance->set_pass_id(passId);
  }

  if (have_light_linking) {
    const uint set = static_cast<uint>(receiver_light_set);
    for (Object *instance : _instances) {
      if (instance->get_receiver_light_set() != set) {
        instance->set_receiver_light_set(set);
        linking_changed = true;
      }
    }
    const uint bset = static_cast<uint>(blocker_shadow_set);
    for (Object *instance : _instances) {
      if (instance->get_blocker_shadow_set() != bset) {
        instance->set_blocker_shadow_set(bset);
        linking_changed = true;
      }
    }
  }

  /* Apply ancestor instancer light/shadow linking overrides in flattened fallback mode. */
  if (!useMultilevel && instancer && !all_masked) {
    for (size_t i = 0; i < _instances.size(); ++i) {
      if (i < flatData.hasReceiverLightSet.size() && flatData.hasReceiverLightSet[i]) {
        const uint set = static_cast<uint>(std::max(0, flatData.receiverLightSet[i]));
        if (_instances[i]->get_receiver_light_set() != set) {
          _instances[i]->set_receiver_light_set(set);
          linking_changed = true;
        }
      }
      if (i < flatData.hasBlockerShadowSet.size() && flatData.hasBlockerShadowSet[i]) {
        const uint bset = static_cast<uint>(std::max(0, flatData.blockerShadowSet[i]));
        if (_instances[i]->get_blocker_shadow_set() != bset) {
          _instances[i]->set_blocker_shadow_set(bset);
          linking_changed = true;
        }
      }
    }
  }

  if (have_sss_group_attrs) {
    for (Object *instance : _instances) {
      if (instance->get_sss_group_id() != sss_group_id) {
        instance->set_sss_group_id(sss_group_id);
      }
      if (instance->get_sss_priority() != sss_priority) {
        instance->set_sss_priority(sss_priority);
      }
    }
  }

  if (HdChangeTracker::IsVisibilityDirty(*dirtyBits, id)) {
    for (Object *instance : _instances) {
      instance->set_visibility(Base::IsVisible() ? PATH_RAY_VISIBILITY_OBJECT_ALL : 0);
    }
  }

  if (all_masked) {
    for (Object *instance : _instances) {
      instance->set_visibility(0);
    }
  }

  bool rebuild = false;
  Populate(sceneDelegate, hdSession, *dirtyBits, rebuild);

  // Phase 3: manager notifications and flattened per-instance override geometry clones.
  {
    const SceneLock lock(renderParam);

    PopulatePostLocked(lock.scene);

    if (fallbackNeedsShaderClone && !fallbackResolvedShaders.empty()) {
      Shader *baseShader = _geom->get_used_shaders().empty() ?
                               lock.scene->default_surface :
                               static_cast<Shader *>(_geom->get_used_shaders()[0]);
      std::unordered_map<Shader *, Geometry *> shaderToGeom;
      shaderToGeom[baseShader] = _geom;
      size_t cloneIdx = 0;
      for (size_t i = 0; i < _instances.size() && i < fallbackResolvedShaders.size(); ++i) {
        Shader *targetShader = fallbackResolvedShaders[i];
        auto it = shaderToGeom.find(targetShader);
        if (it == shaderToGeom.end()) {
          const ustring cloneName(id.GetString() + "__ov_" + std::to_string(cloneIdx++));
          CyclesBase *clone = clone_geometry_with_override_shader(
              lock.scene, _geom, targetShader, cloneName);
          if (clone) {
            _fallbackOverrideGeoms.push_back(clone);
            shaderToGeom[targetShader] = clone;
            it = shaderToGeom.find(targetShader);
          }
          else {
            it = shaderToGeom.find(baseShader);
          }
        }
        if (it != shaderToGeom.end()) {
          _instances[i]->set_geometry(it->second);
        }
      }
      hdSession->MarkSceneOrderDirty();
    }

    if (linking_changed) {
      lock.scene->light_manager->tag_update(lock.scene, LightManager::UPDATE_ALL);
    }

    if (_geom->is_modified() || rebuild) {
      _geom->tag_update(lock.scene, rebuild);
    }

    for (Object *instance : _instances) {
      instance->tag_update(lock.scene);
    }
  }

  _lastMotionRevision = shutter.revision;
  *dirtyBits = HdChangeTracker::Clean;
}

template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::Finalize(HdRenderParam *renderParam)
{
  auto *const session = static_cast<HdCyclesSession *>(renderParam);
  if (_motionRegistered) {
    session->UnregisterMotionRprim(this);
    _motionRegistered = false;
  }

  if (!_geom && _instances.empty() && _fallbackOverrideGeoms.empty()) {
    return;
  }

  const bool keep_nodes = session->keep_nodes;

  if (_geom) {
    session->UntrackMaterialBinding(_geom);
    session->UntrackGeometryOverrideShaders(_geom);
  }

  if (!keep_nodes) {
    set<Geometry *> geometry;
    if (_geom) {
      geometry.insert(_geom);
    }
    for (Geometry *cloneGeom : _fallbackOverrideGeoms) {
      geometry.insert(cloneGeom);
    }
    session->DeferRemove(set<Object *>(_instances.begin(), _instances.end()),
                         std::move(geometry));
  }
  _fallbackOverrideGeoms.clear();
  _fallbackOverrideGeoms.shrink_to_fit();
  _instances.clear();
  _instances.shrink_to_fit();
  _geom = nullptr;
  _attachedGroup = nullptr;
  _attachedInstancerId = SdfPath();
}

template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::InitializeLocked(HdRenderParam *renderParam,
                                                           const ustring &name,
                                                           uint randomId)
{
  if (_geom) {
    return;
  }

  auto *const session = static_cast<HdCyclesSession *>(renderParam);
  Scene *const scene = session->session->scene.get();

  _geom = scene->create_node<CyclesBase>();
  _geom->name = name;

  _instances.push_back(scene->create_node<Object>());
  InitializeInstance(0, randomId);
  session->MarkSceneOrderDirty();
}

template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::InitializeInstance(int index, uint randomId)
{
  Object *instance = _instances[index];
  instance->name = _geom->name;
  instance->set_geometry(_geom);

  // Value is set in Sync()
  instance->attributes.emplace_back(HdAovTokens->instanceId.GetString(), -1.0f);

  instance->set_color(make_float3(_displayColor[0], _displayColor[1], _displayColor[2]));
  instance->set_random_id(hash_uint2(randomId, index));
  instance->set_visibility(Base::IsVisible() ? PATH_RAY_VISIBILITY_OBJECT_ALL : 0);
  instance->set_pass_id(Base::GetPrimId() + 1);
}

template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::SetDisplayColor(const GfVec3f &color)
{
  _displayColor = color;
  for (Object *instance : _instances) {
    instance->set_color(make_float3(color[0], color[1], color[2]));
  }
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
