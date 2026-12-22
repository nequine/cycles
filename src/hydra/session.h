/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"
#include "util/param.h"
#include "util/set.h"
#include "util/thread.h"

#include <pxr/imaging/hd/renderDelegate.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE
class HdRenderIndex;
class HdRprim;
PXR_NAMESPACE_CLOSE_SCOPE

HDCYCLES_NAMESPACE_OPEN_SCOPE

class HdCyclesInstancer;

struct SceneLock {
  SceneLock(const PXR_NS::HdRenderParam *renderParam);
  ~SceneLock();

  CCL_NS::Scene *scene;

 private:
  CCL_NS::thread_scoped_lock sceneLock;
};

class HdCyclesSession final : public PXR_NS::HdRenderParam {
 public:
  HdCyclesSession(CCL_NS::Session *session_, const bool keep_nodes);
  HdCyclesSession(const CCL_NS::SessionParams &params);
  ~HdCyclesSession() override;

  /* Queue node for deletion on the next UpdateScene(). Must be called with the scene locked. */
  void DeleteNode(CCL_NS::Object *node);
  void DeleteNode(CCL_NS::Geometry *node);
  void DeleteNode(CCL_NS::Shader *node);

  void UpdateScene();

  /* Deferred node removal (W6, docs/performance-plan.md): Hydra removes
   * prims one at a time and each Finalize used to delete its nodes
   * immediately under the scene mutex — but Scene::delete_nodes'
   * erase_in_set is a linear scan, so a big removal is O(N^2) (86 s at
   * 300k prims, measured 2026-10-01). Finalize parks the nodes here
   * instead; FlushRemovedNodes() (CommitResources, scene lock already
   * held) deletes the whole batch in one scan per vector. A session that
   * is destroyed never flushes — the Cycles session frees the scene
   * wholesale, so a viewport close pays nothing per prim. The flush runs
   * at the same commit boundary the removal would have been rendered at,
   * so no frame ever shows a prim the stage no longer has. */
  void DeferRemove(std::set<CCL_NS::Object *> &&objects,
                   std::set<CCL_NS::Geometry *> &&geometry);
  void DeferRemove(std::set<CCL_NS::InstanceGroup *> &&instanceGroups);
  void FlushRemovedNodes();
  bool HasPendingRemovedNodes() const;

  void TrackInstanceGroupOwner(CCL_NS::InstanceGroup *group, HdCyclesInstancer *owner);
  void UntrackInstanceGroupOwner(CCL_NS::InstanceGroup *group);

  struct ShutterConfig {
    bool motionBlur = false;
    float shutterOpen = -0.25f;
    float shutterClose = 0.25f;
    int motionSteps = 3;
    uint64_t revision = 0;

    bool operator==(const ShutterConfig &o) const
    {
      return motionBlur == o.motionBlur && shutterOpen == o.shutterOpen &&
             shutterClose == o.shutterClose && motionSteps == o.motionSteps;
    }
  };

  ShutterConfig GetShutterConfig() const;
  bool SetMotionBlur(bool enabled);
  bool SetShutterOpen(float shutterOpen);
  bool SetShutterClose(float shutterClose);
  bool SetMotionSteps(int motionSteps);

  void RegisterInstancer(HdCyclesInstancer *instancer);
  void UnregisterInstancer(HdCyclesInstancer *instancer);
  void RegisterMotionRprim(PXR_NS::HdRprim *rprim,
                           PXR_NS::HdRenderIndex *renderIndex,
                           const PXR_NS::SdfPath &id);
  void UnregisterMotionRprim(PXR_NS::HdRprim *rprim);
  void DirtyMotionDependents();

  /* Atelier patch 0053: content-hashed shader deduplication across
   * HdCyclesMaterial prims, plus material-to-geometry binding tracking so
   * live edits on a shared material detach and rebind only its own
   * geometries. SharedShader* and RebindMaterialGeometries require
   * SceneLock to be held by the caller. */
  CCL_NS::Shader *AcquireSharedShader(const std::string &digest);
  void RegisterSharedShader(const std::string &digest, CCL_NS::Shader *shader);
  bool ReleaseSharedShader(const std::string &digest, CCL_NS::Shader *shader);
  size_t SharedShaderRefCount(const std::string &digest) const;

  void TrackMaterialBinding(CCL_NS::Geometry *geom, const PXR_NS::SdfPath &materialId);
  void UntrackMaterialBinding(CCL_NS::Geometry *geom);
  void TrackMaterialBinding(CCL_NS::InstanceGroup *group,
                            const std::vector<PXR_NS::SdfPath> &materialIds);
  void UntrackMaterialBinding(CCL_NS::InstanceGroup *group);
  void TrackGeometryOverrideShaders(const CCL_NS::Geometry *geom,
                                    const std::vector<const CCL_NS::Shader *> &shaders);
  void UntrackGeometryOverrideShaders(const CCL_NS::Geometry *geom);
  void NotifyMaterialModified(const PXR_NS::SdfPath &materialId);
  void RebindMaterialGeometries(const PXR_NS::SdfPath &materialId,
                                CCL_NS::Shader *oldShader,
                                CCL_NS::Shader *newShader);

  void MarkLightsDirty()
  {
    _lightsDirty.store(true, std::memory_order_release);
  }

  bool AreLightsDirty() const
  {
    return _lightsDirty.load(std::memory_order_acquire);
  }

  void MarkSceneOrderDirty()
  {
    _sceneOrderDirty.store(true, std::memory_order_release);
  }

  bool IsSceneOrderDirty() const
  {
    return _sceneOrderDirty.load(std::memory_order_acquire);
  }

  bool HasPendingDeletedNodes() const
  {
    return _hasDeletedNodes.load(std::memory_order_acquire);
  }

  void CanonicalizeSceneOrder();

  /* Thread-safe global attribute snapshot for Phase-2 unlocked Rprim Populate().
   * Refreshed under SceneLock whenever shaders, passes, or motion settings change
   * so Phase-2 workers never walk scene->shaders unlocked. */
  void MarkGlobalAttributesDirty()
  {
    _globalAttrsDirty.store(true, std::memory_order_release);
  }

  bool AreGlobalAttributesDirty() const
  {
    return _globalAttrsDirty.load(std::memory_order_acquire);
  }

  /* Must be called with SceneLock held. Rebuilds the snapshot unconditionally. */
  void RefreshGlobalAttributesLocked(const CCL_NS::Scene *scene);

  /* Phase-1 SceneLock fast path: rebuilds when explicitly marked dirty or when
   * ShaderManager::attributes_revision() advanced since the last snapshot. */
  void EnsureGlobalAttributesLocked(const CCL_NS::Scene *scene);

  /* Thread-safe query for Phase-2 Populate(). Reads global and per-shader attribute
   * sets exclusively from the immutable snapshot without walking scene->shaders,
   * dereferencing shader->attributes, or taking Scene::mutex. */
  bool NeedAttributeForGeometry(const CCL_NS::Geometry *geom,
                                CCL_NS::AttributeStandard std) const;
  bool NeedAttributeForGeometry(const CCL_NS::Geometry *geom,
                                CCL_NS::ustring name) const;

  void IncrementTileWriteSerial()
  {
    _tileWriteSerial.fetch_add(1, std::memory_order_release);
  }

  int GetTileWriteSerial() const
  {
    return _tileWriteSerial.load(std::memory_order_acquire);
  }

  double GetStageMetersPerUnit() const
  {
    return _stageMetersPerUnit;
  }

  void SetStageMetersPerUnit(const double stageMetersPerUnit)
  {
    _stageMetersPerUnit = stageMetersPerUnit;
  }

  PXR_NS::TfToken GetStageUpAxis() const {
    return _stageUpAxis;
  }

  void SetStageUpAxis(const PXR_NS::TfToken stageUpAxis)
  {
    _stageUpAxis = stageUpAxis;
  }

  PXR_NS::HdRenderPassAovBinding GetDisplayAovBinding() const
  {
    std::lock_guard<std::mutex> lock(_aovMutex);
    return _displayAovBinding;
  }

  void SetDisplayAovBinding(const PXR_NS::HdRenderPassAovBinding &aovBinding)
  {
    std::lock_guard<std::mutex> lock(_aovMutex);
    _displayAovBinding = aovBinding;
  }

  /* Returns a copy: the output driver iterates the bindings on the
   * Cycles render thread (tile writes) while the main thread assigns
   * the vector in SyncAovBindings on AOV resync - a reference would let
   * the render thread walk a reallocated vector. The copy is a handful
   * of small structs, per tile update. */
  PXR_NS::HdRenderPassAovBindingVector GetAovBindings() const
  {
    std::lock_guard<std::mutex> lock(_aovMutex);
    return _aovBindings;
  }

  void SyncAovBindings(const PXR_NS::HdRenderPassAovBindingVector &aovBindings);

  void RemoveAovBinding(PXR_NS::HdRenderBuffer *renderBuffer);

  bool HasAovBinding(const PXR_NS::TfToken &aovName) const;

  CCL_NS::Session *session;
  bool keep_nodes;

 private:
  const bool _ownCyclesSession;
  double _stageMetersPerUnit = 0.01;
  PXR_NS::TfToken _stageUpAxis = PXR_NS::TfToken("Y");
  PXR_NS::HdRenderPassAovBindingVector _aovBindings;
  PXR_NS::HdRenderPassAovBinding _displayAovBinding;
  CCL_NS::set<CCL_NS::Object *> _deletedObjects;
  CCL_NS::set<CCL_NS::Geometry *> _deletedGeometry;
  CCL_NS::set<CCL_NS::Shader *> _deletedShaders;

  void FlushDeletedNodes();

  mutable std::mutex _removedMutex;
  std::set<CCL_NS::InstanceGroup *> _removedInstanceGroups;
  std::set<CCL_NS::Object *> _removedObjects;
  std::set<CCL_NS::Geometry *> _removedGeometry;

  mutable std::mutex _instanceGroupOwnersMutex;
  std::unordered_map<CCL_NS::InstanceGroup *, HdCyclesInstancer *> _instanceGroupOwners;

  mutable std::mutex _shutterMutex;
  ShutterConfig _shutterConfig;

  struct MotionRprimEntry {
    PXR_NS::HdRenderIndex *renderIndex = nullptr;
    PXR_NS::SdfPath id;
  };
  mutable std::mutex _motionRegistryMutex;
  std::unordered_set<HdCyclesInstancer *> _activeInstancers;
  std::unordered_map<PXR_NS::HdRprim *, MotionRprimEntry> _activeMotionRprims;

  struct SharedShaderEntry {
    CCL_NS::Shader *shader = nullptr;
    size_t refCount = 0;
  };
  std::unordered_map<std::string, SharedShaderEntry> _sharedShaders;

  mutable std::mutex _materialBindingsMutex;
  std::unordered_map<PXR_NS::SdfPath, std::unordered_set<CCL_NS::Geometry *>, PXR_NS::SdfPath::Hash>
      _materialGeometries;
  std::unordered_map<CCL_NS::Geometry *, PXR_NS::SdfPath> _geometryMaterial;
  std::unordered_map<PXR_NS::SdfPath,
                     std::unordered_set<CCL_NS::InstanceGroup *>,
                     PXR_NS::SdfPath::Hash>
      _materialInstanceGroups;
  std::unordered_map<CCL_NS::InstanceGroup *, std::vector<PXR_NS::SdfPath>> _instanceGroupMaterials;
  std::unordered_map<const CCL_NS::Geometry *, std::vector<const CCL_NS::Shader *>>
      _geometryOverrideShaders;
  std::atomic<bool> _lightsDirty{true};
  std::atomic<bool> _sceneOrderDirty{false};
  std::atomic<bool> _hasDeletedNodes{false};
  std::atomic<int> _tileWriteSerial{0};
  CCL_NS::Shader *_combinedBackgroundShader = nullptr;

  /* Guards _aovBindings and _displayAovBinding, which the render thread
   * reads (output driver tile writes, display driver) and the main
   * thread mutates (SyncAovBindings on AOV resync, RemoveAovBinding in
   * HdCyclesRenderBuffer::Finalize). */
  mutable std::mutex _aovMutex;

  struct GlobalAttrSnapshot;
  mutable std::mutex _globalAttrsMutex;
  std::shared_ptr<const GlobalAttrSnapshot> _globalAttrSnapshot;
  std::atomic<bool> _globalAttrsDirty{true};
  std::atomic<uint64_t> _lastShaderAttrsRevision{0};
};

HDCYCLES_NAMESPACE_CLOSE_SCOPE
