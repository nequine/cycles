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

  Base::_UpdateInstancer(sceneDelegate, dirtyBits);
  HdInstancer::_SyncInstancerAndParents(sceneDelegate->GetRenderIndex(), Base::GetInstancerId());
  Base::_UpdateVisibility(sceneDelegate, dirtyBits);

  /* Atelier patch 0037 — transform-only fast path. A parent xform change
   * (the viewport's live drag preview on a container) marks every
   * descendant's world transform dirty; the full Sync below then
   * re-composes each descendant's whole container TWICE (the GetPrim here
   * and Gather's own GetPrim), runs the locked structure phase and
   * Populate, for a matrix-only change — measured ~1 s per move on a
   * 2.7k-prim scene (docs/viewport-interactivity.md, the heavy floor's
   * L6). When the prim is already initialized and the ONLY dirty bit is
   * transform (no instancer — instance transforms need the instancer
   * chain, 0019/0021's contracts, so those take the full path), read the
   * xform, set the objects' transforms, tag under one short lock — done.
   * The pass id (a static path hash), visibility, linking and material
   * are untouched by a pure transform change, so skipping their passes is
   * exact, not approximate. */
  if (_geom && *dirtyBits == HdChangeTracker::DirtyTransform
      && !HdChangeTracker::IsInstancerDirty(*dirtyBits, Base::GetId())) {
    const SdfPath &id = Base::GetId();
    const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
    if (auto matrixDs = HdXformSchema::GetFromParent(prim.dataSource).GetMatrix()) {
      _geomTransform = matrixDs->GetTypedValue(0.0f);
    }
    else {
      _geomTransform = GfMatrix4d(1.0);
    }
    const float metersPerUnit =
        static_cast<HdCyclesSession *>(renderParam)->GetStageMetersPerUnit();
    const Transform tfm = transform_scale(make_float3(metersPerUnit)) *
                          convert_transform(_geomTransform);
    // No instancer on this path: exactly one object (created by
    // InitializeLocked); guard anyway and fall through to the full path
    // if the invariant ever breaks.
    if (_instances.size() == 1) {
      _instances[0]->set_tfm(tfm);
      {
        const SceneLock lock(renderParam);
        _instances[0]->tag_update(lock.scene);
      }
      *dirtyBits = HdChangeTracker::Clean;
      return;
    }
  }

  /* ---- Gather (W6, docs/performance-plan.md): every scene-index read,
   * unlocked. USD runs per-prim Sync across its worker pool; these reads
   * used to sit under the scene mutex, serializing the whole sync —
   * measured 16 workers with ~76-94% of each blocked on the mutex. Only
   * the Cycles-state writes in the commit section below take the lock,
   * so the reads (the implicit-to-mesh resolution included) parallelize.
   * ---- */

  const SdfPath &id = Base::GetId();
  const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
  const HdContainerDataSourceHandle &primDs = prim.dataSource;

  const HdCyclesMaterial *material = nullptr;
  if (*dirtyBits & HdChangeTracker::DirtyMaterialId) {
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

  if (HdChangeTracker::IsTransformDirty(*dirtyBits, id)) {
    _geomTransform = GfMatrix4d(1.0);
    if (auto matrixDs = HdXformSchema::GetFromParent(primDs).GetMatrix()) {
      _geomTransform = matrixDs->GetTypedValue(0.0f);
    }
  }

  /* Atelier patch (see below): true when this sync found the instancer's
   * mask empty — every instance of the prototype hidden. */
  bool all_masked = false;

  HdCyclesInstancer *instancer = nullptr;
  VtMatrix4dArray transforms;
  if (HdChangeTracker::IsTransformDirty(*dirtyBits, id) ||
      HdChangeTracker::IsInstancerDirty(*dirtyBits, id))
  {
    instancer = static_cast<HdCyclesInstancer *>(
        sceneDelegate->GetRenderIndex().GetInstancer(Base::GetInstancerId()));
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
  }

  /* Per-type reads (mesh topology/points/normals/primvars, the
   * implicit-to-mesh resolution included). */
  Gather(sceneDelegate, *dirtyBits);

  /* Atelier patch: receiver/blocker set ids from cycles:lightLinking
   * (UsdLux light/shadow linking, resolved by the Atelier viewport into
   * Cycles set ids — receivers with identical linking share one). The
   * values are read here, applied under the lock below. */
  bool have_light_linking = false;
  int receiver_light_set = 0;
  int blocker_shadow_set = 0;
  if (prim.dataSource) {
    const HdContainerDataSourceHandle linkingDs =
        HdContainerDataSource::Cast(
            prim.dataSource->Get(TfToken("cycles:lightLinking")));
    if (linkingDs) {
      have_light_linking = true;
      if (const HdSampledDataSourceHandle ds = HdSampledDataSource::Cast(
              linkingDs->Get(TfToken("receiverLightSet"))))
      {
        const VtValue value = ds->GetValue(0.0f);
        if (value.IsHolding<int>()) {
          receiver_light_set = value.UncheckedGet<int>();
        }
      }
      if (const HdSampledDataSourceHandle ds = HdSampledDataSource::Cast(
              linkingDs->Get(TfToken("blockerShadowSet"))))
      {
        const VtValue value = ds->GetValue(0.0f);
        if (value.IsHolding<int>()) {
          blocker_shadow_set = value.UncheckedGet<int>();
        }
      }
    }
  }

  /* Nested SSS group membership and priority (P2.4): read constant primvars
   * primvars:cycles:sss_group_id / primvars:cycles:sss_priority (or cycles:sss container). */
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

  // Stable pass id for every instance object of this prim (see below).
  const int passId = HdCyclesPassIdFromPath(id);

  /* Node-creation inputs, precomputed unlocked: the SdfPath string build
   * and ustring interning, plus the random-id hash, used to sit inside
   * the scene lock (Initialize), which made node creation the sync's
   * main serializer (W6, measured). */
  const ustring geomName(Base::GetId().GetString());
  const uint geomRandomId = hash_string(geomName.c_str());

  /* ---- Commit, three phases (W6 follow-up, docs/performance-plan.md).
   * USD syncs prims in parallel, but the whole commit used to sit under
   * the scene mutex, so the writes themselves serialized: on the island
   * ~80% of a sync worker's samples were blocked on the mutex while the
   * lock holder walked Populate* — per-mesh data writes. The writes
   * split by what they touch: scene-graph structure and manager
   * notifications are shared scene state (phases 1 and 3, locked); the
   * per-geometry data writes (topology, points, normals, primvars) and
   * the per-object writes (transforms, visibility, pass ids, linking
   * sets) touch only this prim's nodes, which no other worker can
   * reach (phase 2, unlocked, parallel across workers). The device
   * update reads the result only at CommitResources, which runs after
   * the whole sync phase under its own scene lock. ---- */

  bool pack = false;
  bool instances_dirty = false;
  bool linking_changed = false;

  // Phase 1: scene-graph structure under the scene mutex.
  {
    const SceneLock lock(renderParam);

    // Create the geometry + default instance on first sync (inside the one
    // lock acquisition this prim takes).
    InitializeLocked(renderParam, geomName, geomRandomId);

  if (*dirtyBits & HdChangeTracker::DirtyMaterialId) {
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
    static_cast<HdCyclesSession *>(renderParam)
        ->TrackMaterialBinding(_geom, Base::GetMaterialId());
  }

  PopulateShadersLocked(sceneDelegate, *dirtyBits, lock.scene);

  /* Ensure the thread-safe global attribute snapshot reflects any shader, pass,
   * or integrator changes before Phase-2 workers run Populate() unlocked. */
  static_cast<HdCyclesSession *>(renderParam)->EnsureGlobalAttributesLocked(lock.scene);

  if (HdChangeTracker::IsTransformDirty(*dirtyBits, id) ||
      HdChangeTracker::IsInstancerDirty(*dirtyBits, id))
  {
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
    pack = (transforms.size() > 1) && instance_packing_enabled();
    // Embree CPU and MetalRT GPU backends understand packed instances; other
    // devices and BVH2 keep the per-object path (docs/cycles-instancing.md).
    if (pack) {
      const HdCyclesSession *session =
          static_cast<HdCyclesSession *>(renderParam);
      const Device *device = session->session->device.get();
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
      pack = deviceSupportsPacked &&
             lock.scene->need_motion() == Scene::MOTION_NONE;
    }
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
      // Shrink back to the prototype object and drop any per-object
      // instances from the unpacked path.
      for (size_t i = 1; i < _instances.size(); ++i) {
        static_cast<HdCyclesSession *>(renderParam)->DeleteNode(_instances[i]);
      }
      _instances.resize(1);
    }
    else {
      const size_t oldSize = _instances.size();
      const size_t newSize = transforms.size();

      /* Atelier patch: leaving the packed path. A previous sync may have
       * packed this prim's instances onto the prototype object
       * (instance_tfm, the >1-instance CPU/Embree fast path above). The
       * array is a plain member invisible to socket-based modified
       * tracking, so it survives this sync untouched and the device keeps
       * drawing the stale packed instances alongside whatever per-object
       * state follows - an instancer edit that drops a prim to a single
       * instance (or disables packing: motion blur, an emissive shader)
       * left the old instances on screen forever. Clear it so the
       * per-object instances below are the only instance source, and tag
       * the object so the device update sees the change. */
      if (oldSize > 0 && _instances[0]->is_packed()) {
        _instances[0]->instance_tfm.clear();
        _instances[0]->tag_modified();
      }

      // Resize instance list
      for (size_t i = newSize; i < oldSize; ++i) {
        static_cast<HdCyclesSession *>(renderParam)->DeleteNode(_instances[i]);
      }
      _instances.resize(newSize);
      for (size_t i = oldSize; i < newSize; ++i) {
        _instances[i] = lock.scene->create_node<Object>();
        InitializeInstance(static_cast<int>(i), geomRandomId);
      }
      if (newSize > oldSize) {
        static_cast<HdCyclesSession *>(renderParam)->MarkSceneOrderDirty();
      }
    }
    instances_dirty = true;
  }
  }  // Phase 1: scene mutex released here.

  // Phase 2: per-prim data writes, unlocked — parallel across USD's sync
  // workers. Everything below touches only this prim's geometry and
  // instance objects.
  if (instances_dirty) {
    if (pack) {
      Object *prototype = _instances[0];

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
    for (Object *instance : _instances) {
      instance->set_pass_id(passId);
    }
  }

  /* Atelier patch: receiver/blocker set ids from cycles:lightLinking —
   * the values were gathered above. The per-object writes are phase-2
   * data (this prim's instances only); the light-manager update they
   * imply is a phase-3 notification below. */
  if (have_light_linking) {
    {
      const uint set = static_cast<uint>(receiver_light_set);
      for (Object *instance : _instances) {
        if (instance->get_receiver_light_set() != set) {
          instance->set_receiver_light_set(set);
          linking_changed = true;
        }
      }
    }
    {
      const uint set = static_cast<uint>(blocker_shadow_set);
      for (Object *instance : _instances) {
        if (instance->get_blocker_shadow_set() != set) {
          instance->set_blocker_shadow_set(set);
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
  Populate(sceneDelegate, static_cast<HdCyclesSession *>(renderParam), *dirtyBits, rebuild);

  // Phase 3: manager notifications under the scene mutex — the light
  // tree update a linking change implies, and the geometry/object
  // modified tags the device update reads at CommitResources.
  {
    const SceneLock lock(renderParam);

    PopulatePostLocked(lock.scene);

    if (linking_changed) {
      /* The light tree stores receiver/blocker set memberships, so
       * linking changes are a light-manager update; the object tags
       * below carry the kernel object data. */
      lock.scene->light_manager->tag_update(lock.scene,
                                             LightManager::UPDATE_ALL);
    }

    if (_geom->is_modified() || rebuild) {
      _geom->tag_update(lock.scene, rebuild);
    }

    for (Object *instance : _instances) {
      instance->tag_update(lock.scene);
    }
  }

  *dirtyBits = HdChangeTracker::Clean;
}


template<typename Base, typename CyclesBase>
void HdCyclesGeometry<Base, CyclesBase>::Finalize(HdRenderParam *renderParam)
{
  if (!_geom && _instances.empty()) {
    return;
  }

  /* W6 (docs/performance-plan.md): park the nodes on the session instead
   * of deleting them here. Hydra removes prims one at a time on one
   * thread, and the immediate delete is a scene-lock plus a linear
   * erase_in_set scan per prim — O(N^2) across a big removal (86 s at
   * 300k prims). The deferred queue deletes the whole batch under one
   * lock at the next CommitResources (the commit boundary the removal
   * would have been rendered at), and a session being destroyed never
   * flushes — its Cycles session frees the scene wholesale. Both sets
   * land in the same flush, so the objects-before-geometry ordering the
   * immediate path needed no longer applies. */
  auto *const session = static_cast<HdCyclesSession *>(renderParam);
  const bool keep_nodes = session->keep_nodes;

  if (_geom) {
    session->UntrackMaterialBinding(_geom);
  }

  if (!keep_nodes) {
    set<Geometry *> geometry;
    if (_geom) {
      geometry.insert(_geom);
    }
    session->DeferRemove(set<Object *>(_instances.begin(), _instances.end()),
                         std::move(geometry));
  }
  _instances.clear();
  _instances.shrink_to_fit();
  _geom = nullptr;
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

  // Create geometry
  _geom = scene->create_node<CyclesBase>();
  _geom->name = name;

  // Create default instance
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
