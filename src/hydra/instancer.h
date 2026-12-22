/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"
#include "hydra/session.h"
#include "scene/instance_group.h"
#include "util/param.h"
#include "util/transform.h"

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/enums.h>
#include <pxr/imaging/hd/instancer.h>
#include <pxr/usd/sdf/path.h>

#include <cstdint>
#include <mutex>
#include <vector>

HDCYCLES_NAMESPACE_OPEN_SCOPE

class HdCyclesMaterial;

class HdCyclesInstancer final : public PXR_NS::HdInstancer {
 public:
  struct RawPrimvar {
    CCL_NS::ustring name;
    PXR_NS::HdInterpolation interpolation = PXR_NS::HdInterpolationConstant;
    PXR_NS::VtValue value;

    bool operator==(const RawPrimvar &o) const
    {
      return name == o.name && interpolation == o.interpolation && value == o.value;
    }
  };

  struct EntryBuildData {
    struct PrimvarData {
      CCL_NS::ustring name;
      CCL_NS::AttributeElement elem = CCL_NS::ATTR_ELEMENT_OBJECT;
      PXR_NS::VtValue value;
    };

    std::vector<CCL_NS::Transform> transforms;
    uint16_t numMotionSteps = 1;
    size_t instanceCount = 0;
    bool allMasked = false;

    const HdCyclesMaterial *groupMaterial = nullptr;
    std::vector<const HdCyclesMaterial *> instanceMaterials;
    std::vector<PXR_NS::SdfPath> boundMaterialPaths;
    uint8_t shaderOverrideStrength = 0;

    bool hasReceiverLightSet = false;
    int receiverLightSet = 0;
    bool hasBlockerShadowSet = false;
    int blockerShadowSet = 0;

    std::vector<PrimvarData> primvars;
  };

  struct FlattenedMaterialOverride {
    const HdCyclesMaterial *material = nullptr;
    uint8_t strength = 0;
  };

  struct FlattenedInstanceData {
    std::vector<CCL_NS::Transform> transforms; /* instance-major: [inst * numMotionSteps + s] */
    uint16_t numMotionSteps = 1;
    size_t instanceCount = 0;
    bool allMasked = false;

    std::vector<FlattenedMaterialOverride> materialOverrides; /* size 0 or instanceCount */
    std::vector<PXR_NS::GfVec3f> displayColors;               /* size 0 or instanceCount */
    std::vector<bool> hasReceiverLightSet;                    /* size 0 or instanceCount */
    std::vector<int> receiverLightSet;                        /* size 0 or instanceCount */
    std::vector<bool> hasBlockerShadowSet;                    /* size 0 or instanceCount */
    std::vector<int> blockerShadowSet;                        /* size 0 or instanceCount */
    bool hasAnyOverrideOrPrimvar = false;
  };

  HdCyclesInstancer(PXR_NS::HdSceneDelegate *delegate,
                    const PXR_NS::SdfPath &instancerId,
                    HdCyclesSession *session = nullptr);
  ~HdCyclesInstancer() override;

  void Sync(PXR_NS::HdSceneDelegate *sceneDelegate,
            PXR_NS::HdRenderParam *renderParam,
            PXR_NS::HdDirtyBits *dirtyBits) override;

  PXR_NS::VtMatrix4dArray ComputeInstanceTransforms(const PXR_NS::SdfPath &prototypeId);

  /* Compose flattened per-instance transforms, motion samples, material
   * overrides, displayColor primvars, and light/shadow linking across the
   * entire ancestor instancer chain (used by flattened fallback mode). */
  void ComputeFlattenedInstanceData(const PXR_NS::SdfPath &prototypeId,
                                    const std::vector<PXR_NS::GfMatrix4d> &leafTransforms,
                                    const HdCyclesSession::ShutterConfig &shutter,
                                    FlattenedInstanceData &outData);

  /* Build local InstanceEntry data unlocked (snapshots _stateLock briefly,
   * runs TBB compose outside all locks). Must NOT be called with SceneLock held. */
  void BuildEntryDataUnlocked(const PXR_NS::SdfPath &protoId,
                              const std::vector<PXR_NS::GfMatrix4d> &leafTransforms,
                              const HdCyclesSession *session,
                              EntryBuildData &outData);

  /* Collect material overrides from this instancer and all ancestors without
   * computing instance transforms (used by the emissive fallback gate). */
  void CollectAncestorOverrideMaterials(const PXR_NS::SdfPath &protoId,
                                        std::vector<FlattenedMaterialOverride> &outOverrides);

  /* Commit a direct child entry (leaf Object or child InstanceGroup) into this
   * instancer's InstanceGroup. Caller MUST hold SceneLock and MUST NOT hold _stateLock. */
  CCL_NS::InstanceGroup *CommitChildEntryLocked(HdCyclesSession *session,
                                                CCL_NS::Scene *scene,
                                                const PXR_NS::SdfPath &protoId,
                                                CCL_NS::InstanceEntry::ChildType childType,
                                                CCL_NS::Node *childNode,
                                                const std::vector<PXR_NS::GfMatrix4d> &leafTransforms,
                                                const EntryBuildData &entryData,
                                                bool *outStructuralOrOverrideChange = nullptr);

  /* Unregister a direct child entry from this instancer's InstanceGroup.
   * Caller MUST hold SceneLock. */
  void UnregisterChildLocked(HdCyclesSession *session,
                             CCL_NS::Scene *scene,
                             const PXR_NS::SdfPath &protoId,
                             CCL_NS::Node *childNode);

  /* Called by HdCyclesSession::FlushRemovedNodes() under SceneLock before
   * deleting a child Object or InstanceGroup. */
  void RemoveStaleEntryLocked(CCL_NS::Node *deletedChild);

  CCL_NS::InstanceGroup *GetInstanceGroup() const
  {
    return _instanceGroup;
  }

 private:
  struct StateSnapshot {
    PXR_NS::VtVec3fArray translate;
    PXR_NS::VtVec4fArray rotate;
    PXR_NS::VtVec3fArray scale;
    PXR_NS::VtMatrix4dArray instanceTransform;

    std::vector<PXR_NS::VtVec3fArray> translateSamples;
    std::vector<PXR_NS::VtVec4fArray> rotateSamples;
    std::vector<PXR_NS::VtVec3fArray> scaleSamples;
    std::vector<PXR_NS::VtMatrix4dArray> instanceTransformSamples;
    std::vector<PXR_NS::GfMatrix4d> xformSamples;
    uint16_t localMotionSteps = 1;

    std::vector<RawPrimvar> extraPrimvars;

    PXR_NS::SdfPath groupMaterial;
    uint8_t groupStrength = 0;
    PXR_NS::VtArray<PXR_NS::SdfPath> perInstanceMaterials;
    uint8_t perInstanceStrength = 0;
    bool hasPerInstanceStrength = false;
    bool hasMaterialOverrides = false;

    bool hasReceiverLightSet = false;
    int receiverLightSet = 0;
    bool hasBlockerShadowSet = false;
    int blockerShadowSet = 0;

    PXR_NS::SdfPath parentId;

    PXR_NS::VtArray<PXR_NS::SdfPath> topologyPrototypes;
    std::vector<PXR_NS::VtIntArray> topologyInstanceIndices;
    PXR_NS::VtBoolArray topologyMask;
  };

  struct RegisteredEntryMeta {
    PXR_NS::SdfPath protoId;
    CCL_NS::InstanceEntry::ChildType childType = CCL_NS::InstanceEntry::CHILD_OBJECT;
    CCL_NS::Node *child = nullptr;
    std::vector<PXR_NS::GfMatrix4d> leafTransforms;
  };

  void GatherAndSwapState(PXR_NS::HdSceneDelegate *sceneDelegate,
                          const HdCyclesSession::ShutterConfig &shutter,
                          bool readXform,
                          bool readPrimvars,
                          bool readTopology,
                          bool &outAnyChanged,
                          PXR_NS::SdfPath &outParentId);

  void SyncInstanceGroup(PXR_NS::HdSceneDelegate *sceneDelegate,
                         HdCyclesSession *session,
                         const PXR_NS::SdfPath &parentId);

  void EnsureInstanceGroupLocked(HdCyclesSession *session, CCL_NS::Scene *scene);

  StateSnapshot SnapshotState();

  void ComputeLocalTransformsForProto(const PXR_NS::SdfPath &protoId,
                                      const StateSnapshot &snap,
                                      const std::vector<PXR_NS::GfMatrix4d> &leafTransforms,
                                      std::vector<PXR_NS::GfMatrix4d> &outGfTransforms,
                                      PXR_NS::VtIntArray &outIndices,
                                      uint16_t &outSteps,
                                      bool &outAllMasked) const;

  void ComputeFlattenedRecursive(const PXR_NS::SdfPath &prototypeId,
                                 const HdCyclesSession::ShutterConfig &shutter,
                                 std::vector<PXR_NS::GfMatrix4d> &outTransforms,
                                 uint16_t &outSteps,
                                 size_t &outCount,
                                 bool &outAllMasked,
                                 std::vector<FlattenedMaterialOverride> &outMatOverrides,
                                 std::vector<PXR_NS::GfVec3f> &outDisplayColors,
                                 std::vector<bool> &outHasReceiver,
                                 std::vector<int> &outReceiver,
                                 std::vector<bool> &outHasBlocker,
                                 std::vector<int> &outBlocker,
                                 bool &outHasAnyOverrideOrPrimvar);

  HdCyclesSession *_session = nullptr;

  /* Atelier patch: Sync runs unlocked on USD's parallel rprim workers
   * (W6 gather/commit split), so several prototypes of this instancer
   * can enter ComputeInstanceTransforms / BuildEntryDataUnlocked at once
   * while Sync may still be writing on another thread. _stateLock ONLY
   * protects swapping/snapshotting _state; it is NEVER held across
   * GetPrim, TBB parallel_for, or SceneLock. */
  std::mutex _stateLock;
  StateSnapshot _state;
  bool _initialized = false;
  uint64_t _lastMotionRevision = 0;

  /* Guarded exclusively by SceneLock (never accessed while holding _stateLock). */
  CCL_NS::InstanceGroup *_instanceGroup = nullptr;
  std::vector<RegisteredEntryMeta> _entryMeta;
  std::vector<PXR_NS::SdfPath> _trackedMaterialPaths;
  PXR_NS::SdfPath _registeredParentId;
};

HDCYCLES_NAMESPACE_CLOSE_SCOPE
