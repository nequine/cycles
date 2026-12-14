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
#include "scene/light.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/volume.h"
#include "session/session.h"
#include "util/hash.h"
#include "util/tbb.h"

#include <pxr/base/tf/getenv.h>
#include <pxr/base/vt/value.h>
#include <type_traits>

#include <pxr/imaging/hd/dataSource.h>
#include <pxr/imaging/hd/materialBindingSchema.h>
#include <pxr/imaging/hd/materialBindingsSchema.h>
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

  Initialize(renderParam);

  Base::_UpdateInstancer(sceneDelegate, dirtyBits);
  HdInstancer::_SyncInstancerAndParents(sceneDelegate->GetRenderIndex(), Base::GetInstancerId());
  Base::_UpdateVisibility(sceneDelegate, dirtyBits);

  const SceneLock lock(renderParam);

  const SdfPath &id = Base::GetId();
  const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
  const HdContainerDataSourceHandle &primDs = prim.dataSource;

  if (*dirtyBits & HdChangeTracker::DirtyMaterialId) {
    SdfPath materialId;
    /* Purpose here matches #HdCyclesDelegate::GetMaterialBindingPurpose. */
    if (auto pathDs =
            HdMaterialBindingsSchema::GetFromParent(primDs).GetMaterialBinding().GetPath())
    {
      materialId = pathDs->GetTypedValue(0.0f);
    }
    Base::SetMaterialId(materialId);

    const auto *const material = static_cast<const HdCyclesMaterial *>(
        sceneDelegate->GetRenderIndex().GetSprim(HdPrimTypeTokens->material,
                                                 Base::GetMaterialId()));

    array<Node *> usedShaders(1);
    if (material && material->GetCyclesShader()) {
      usedShaders[0] = material->GetCyclesShader();
    }
    else if constexpr (std::is_same_v<CyclesBase, Volume>) {
      /* Volumes need a shader with a volume closure. */
      usedShaders[0] = lock.scene->default_volume;
    }
    else {
      usedShaders[0] = lock.scene->default_surface;
    }

    for (Node *shader : usedShaders) {
      static_cast<Shader *>(shader)->tag_used(lock.scene);
    }

    _geom->set_used_shaders(usedShaders);
  }

  if (HdChangeTracker::IsTransformDirty(*dirtyBits, id)) {
    _geomTransform = GfMatrix4d(1.0);
    if (auto matrixDs = HdXformSchema::GetFromParent(primDs).GetMatrix()) {
      _geomTransform = matrixDs->GetTypedValue(0.0f);
    }
  }

  /* Atelier patch (see below): true when this sync found the instancer's
   * mask empty — every instance of the prototype hidden. */
  bool all_masked = false;

  if (HdChangeTracker::IsTransformDirty(*dirtyBits, id) ||
      HdChangeTracker::IsInstancerDirty(*dirtyBits, id))
  {
    auto *const instancer = static_cast<HdCyclesInstancer *>(
        sceneDelegate->GetRenderIndex().GetInstancer(Base::GetInstancerId()));

    VtMatrix4dArray transforms;
    if (instancer) {
      transforms = instancer->ComputeInstanceTransforms(id);
    }
    else {
      // Default to a single instance with an identity transform
      transforms.push_back(GfMatrix4d(1.0));
    }

    /* Atelier patch: an instancer's topology mask can legitimately hide
     * every instance of a prototype at once (per-instance session
     * visibility; a group toggle covers a whole aggregated instancer),
     * which leaves ComputeInstanceTransforms empty. hdCycles has no
     * zero-instance state: the resize below used to delete every object,
     * _instances[0] included, and the next Sync dereferenced
     * _instances[0] on an empty vector and crashed. Keep one stand-in
     * object at an identity transform and zero its visibility after the
     * visibility pass below instead. */
    all_masked = instancer && transforms.empty();
    if (transforms.empty()) {
      transforms.push_back(GfMatrix4d(1.0));
    }

    // Make sure the first object attribute is the instanceId
    assert(_instances[0]->attributes.size() >= 1 &&
           _instances[0]->attributes.front().name() == HdAovTokens->instanceId.GetString());

    _instances[0]->attributes.front() = ParamValue(HdAovTokens->instanceId.GetString(),
                                                   instancer ? +0.0f : -1.0f);

    // Atelier packed instances (docs/cycles-instancing.md): when enabled and
    // the session runs CPU/Embree, the prim's instances live as a transform
    // array on the prototype object and are ingested by Cycles as one Embree
    // instance array — instead of one ccl::Object (scene-graph node, device
    // record, attr map entry) per instance, which does not scale to the
    // millions-of-instances scenes a PointInstancer carries. Gates fall
    // back to per-object instances: non-mesh geometry, motion blur, emissive
    // shaders (lights would collapse to one prototype light), and the env
    // kill-switch HD_CYCLES_PACK_INSTANCES=0.
    bool pack = (transforms.size() > 1) && instance_packing_enabled();
#if defined(WITH_EMBREE)
    // Only the Embree CPU backend understands packed instances; other
    // devices and BVH2 keep the per-object path (docs/cycles-instancing.md).
    if (pack) {
      const HdCyclesSession *session =
          static_cast<HdCyclesSession *>(renderParam);
      pack = (session->session->device->info.type == DEVICE_CPU) &&
             lock.scene->need_motion() == Scene::MOTION_NONE;
    }
#else
    pack = false;
#endif
    if (pack) {
      for (const Node *shaderNode : _geom->get_used_shaders()) {
        if (static_cast<const Shader *>(shaderNode)->emission_sampling !=
            EMISSION_SAMPLING_NONE)
        {
          pack = false;
          break;
        }
      }
    }
    if (pack && _geom->geometry_type != Geometry::MESH) {
      pack = false;
    }
    if (pack) {
      Object *prototype = _instances[0];
      // Shrink back to the prototype object and drop any per-object
      // instances from the unpacked path.
      for (size_t i = 1; i < _instances.size(); ++i) {
        static_cast<HdCyclesSession *>(renderParam)->DeleteNode(_instances[i]);
      }
      _instances.resize(1);

      prototype->instance_tfm.resize(transforms.size());
      const GfMatrix4d &geomTransform = _geomTransform;
      Transform *const packedTfm = prototype->instance_tfm.data();
      const GfMatrix4d *const transformsData = transforms.cdata();
      const size_t numTfms = transforms.size();
      /* Atelier patch: pure math over disjoint slots, up to tens of
       * millions of instances — parallelize the compose. */
      parallel_for(blocked_range<size_t>(0, numTfms, 4096),
                   [&](const blocked_range<size_t> &r) {
                     for (size_t i = r.begin(); i != r.end(); i++) {
                       packedTfm[i] = convert_transform(geomTransform * transformsData[i]);
                     }
                   });
      // The prototype's own transform no longer places anything; per-hit
      // transforms come from the packed array.
      prototype->set_tfm(transform_identity());
      // instance_tfm is a plain member, invisible to the socket-based
      // modified tracking — tag explicitly so the object manager and the
      // BVH rebuild see the change.
      prototype->tag_modified();
    }
    else {
      const size_t oldSize = _instances.size();
      const size_t newSize = transforms.size();

      // Resize instance list
      for (size_t i = newSize; i < oldSize; ++i) {
        static_cast<HdCyclesSession *>(renderParam)->DeleteNode(_instances[i]);
      }
      _instances.resize(newSize);
      for (size_t i = oldSize; i < newSize; ++i) {
        _instances[i] = lock.scene->create_node<Object>();
        InitializeInstance(static_cast<int>(i));
      }

      // Update transforms and instance IDs of all instances
      for (size_t i = 0; i < transforms.size(); ++i) {
        Object *const instance = _instances[i];
        instance->set_tfm(convert_transform(_geomTransform * transforms[i]));

        // The first object attribute is the instanceId, see InitializeInstance()
        instance->attributes.front() = ParamValue(HdAovTokens->instanceId.GetString(),
                                                  instancer ? static_cast<float>(i) : -1.0f);
      }
    }
  }

  /* Atelier patch: a stand-in kept across an all-masked sync (empty
   * instancer mask — every instance hidden) carries visibility 0; the
   * mask coming back non-empty must restore it, and freshly created
   * instances need the prim's visibility — the IsVisibilityDirty pass
   * below does not run when only the mask changed. Covers both the
   * packed and the per-object instance paths. */
  for (Object *instance : _instances) {
    instance->set_visibility(Base::IsVisible() ? PATH_RAY_VISIBILITY_ALL : 0);
  }

  // Stable pass id for every instance object of this prim: a hash of the
  // prim path (HdCyclesPassIdFromPath). Unconditional on purpose — the
  // primId dirty bit never arrives through the scene-index flow, and the
  // primId AOV (selection outline, exact picking) depends on the value.
  // Every instance of an instanced prim carries the prim's id: a
  // path-level selection — the only granularity a USD session has —
  // outlines all of the prim's instances; per-instance ids stay possible
  // later, each instance being its own Cycles Object with its own
  // pass_id.
  {
    const int passId = HdCyclesPassIdFromPath(id);
    for (Object *instance : _instances) {
      instance->set_pass_id(passId);
    }
  }

  /* Atelier patch: receiver/blocker set ids from cycles:lightLinking
   * (UsdLux light/shadow linking, resolved by the Atelier viewport into
   * Cycles set ids — receivers with identical linking share one). */
  {
    const HdContainerDataSourceHandle linkingDs =
        HdContainerDataSource::Cast(
            prim.dataSource->Get(TfToken("cycles:lightLinking")));
    if (linkingDs) {
      bool linking_changed = false;
      if (const HdSampledDataSourceHandle ds = HdSampledDataSource::Cast(
              linkingDs->Get(TfToken("receiverLightSet"))))
      {
        const VtValue value = ds->GetValue(0.0f);
        if (value.IsHolding<int>()) {
          const uint set = static_cast<uint>(value.UncheckedGet<int>());
          for (Object *instance : _instances) {
            if (instance->get_receiver_light_set() != set) {
              instance->set_receiver_light_set(set);
              linking_changed = true;
            }
          }
        }
      }
      if (const HdSampledDataSourceHandle ds = HdSampledDataSource::Cast(
              linkingDs->Get(TfToken("blockerShadowSet"))))
      {
        const VtValue value = ds->GetValue(0.0f);
        if (value.IsHolding<int>()) {
          const uint set = static_cast<uint>(value.UncheckedGet<int>());
          for (Object *instance : _instances) {
            if (instance->get_blocker_shadow_set() != set) {
              instance->set_blocker_shadow_set(set);
              linking_changed = true;
            }
          }
        }
      }
      if (linking_changed) {
        /* The light tree stores receiver/blocker set memberships, so
         * linking changes are a light-manager update; the object tags
         * below carry the kernel object data. */
        lock.scene->light_manager->tag_update(lock.scene,
                                               LightManager::UPDATE_ALL);
      }
    }
  }

  if (HdChangeTracker::IsVisibilityDirty(*dirtyBits, id)) {
    for (Object *instance : _instances) {
      instance->set_visibility(Base::IsVisible() ? PATH_RAY_VISIBILITY_OBJECT_ALL : 0);
    }
  }

  /* Atelier patch: the all-masked stand-in renders nothing even though
   * its prim is visible — the mask, not the prim, hides it. Runs after the
   * visibility pass above so the order cannot matter. */
  if (all_masked) {
    for (Object *instance : _instances) {
      instance->set_visibility(0);
    }
  }

  // Must happen after material ID update, so that attribute decisions can be made
  // based on it (e.g. check whether an attribute is actually needed)
  bool rebuild = false;
  Populate(sceneDelegate, *dirtyBits, rebuild);

  if (_geom->is_modified() || rebuild) {
    _geom->tag_update(lock.scene, rebuild);
  }

  for (Object *instance : _instances) {
    instance->tag_update(lock.scene);
  }

  *dirtyBits = HdChangeTracker::Clean;
}

template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::Finalize(HdRenderParam *renderParam)
{
  if (!_geom && _instances.empty()) {
    return;
  }

  const SceneLock lock(renderParam);
  const bool keep_nodes = static_cast<const HdCyclesSession *>(renderParam)->keep_nodes;

  if (!keep_nodes) {
    HdCyclesSession *const session = static_cast<HdCyclesSession *>(renderParam);
    for (Object *instance : _instances) {
      session->DeleteNode(instance);
    }
    session->DeleteNode(_geom);
  }
  _instances.clear();
  _instances.shrink_to_fit();

  _geom = nullptr;
}

template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::Initialize(HdRenderParam *renderParam)
{
  if (_geom) {
    return;
  }

  const SceneLock lock(renderParam);

  // Create geometry
  _geom = lock.scene->create_node<CyclesBase>();
  _geom->name = Base::GetId().GetString();

  // Create default instance
  _instances.push_back(lock.scene->create_node<Object>());
  InitializeInstance(0);
}

template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::InitializeInstance(int index)
{
  Object *instance = _instances[index];
  instance->set_geometry(_geom);

  // Value is set in Sync()
  instance->attributes.emplace_back(HdAovTokens->instanceId.GetString(), -1.0f);

  instance->set_color(make_float3(_displayColor[0], _displayColor[1], _displayColor[2]));
  instance->set_random_id(hash_uint2(hash_string(_geom->name.c_str()), index));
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
