/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/instancer.h"
#include "hydra/material.h"
#include "hydra/util.h"
#include "scene/light.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "util/tbb.h"

#include <pxr/base/gf/quatd.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/quath.h>
#include <pxr/imaging/hd/instancedBySchema.h>
#include <pxr/imaging/hd/instancerTopologySchema.h>
#include <pxr/imaging/hd/materialBindingSchema.h>
#include <pxr/imaging/hd/materialBindingsSchema.h>
#include <pxr/imaging/hd/primvarSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/xformSchema.h>

#include <algorithm>
#include <cstring>
#include <set>
#include <unordered_set>

HDCYCLES_NAMESPACE_OPEN_SCOPE

extern Transform convert_transform(const GfMatrix4d &matrix);

namespace {

struct ResolvedOverridePolicy {
  bool usePerInstance = false;
  uint8_t effectiveStrength = 0;
};

/* An InstanceEntry carries a single shader_override_strength flag shared across all
 * instance slots. When both groupMaterial and non-empty perInstanceMaterials are set
 * with differing strengths, stronger (1) wins so multi-level and flattened paths match:
 * - groupStrength == 1, perInstanceStrength == 0: the strong group override applies to
 *   all slots at strength 1 (weak per-instance overrides neither replace nor weaken it).
 * - groupStrength == 0, perInstanceStrength == 1: the entry resolves at strength 1 so
 *   strong per-instance overrides stay strong and empty slots inheriting groupMaterial
 *   match identically on both paths. */
ResolvedOverridePolicy resolve_override_policy(const bool hasGroupMat,
                                               const uint8_t groupStrength,
                                               const bool anyPerInstanceMat,
                                               const bool hasPerInstanceStrength,
                                               const uint8_t perInstanceStrength)
{
  const uint8_t perInstStrength = hasPerInstanceStrength ? perInstanceStrength : groupStrength;
  const bool groupBeatsWeakPerInstance = hasGroupMat && anyPerInstanceMat &&
                                         (groupStrength > perInstStrength);
  ResolvedOverridePolicy policy;
  policy.usePerInstance = anyPerInstanceMat && !groupBeatsWeakPerInstance;
  if (hasGroupMat && anyPerInstanceMat) {
    policy.effectiveStrength = std::max(groupStrength, perInstStrength);
  }
  else if (anyPerInstanceMat) {
    policy.effectiveStrength = perInstStrength;
  }
  else {
    policy.effectiveStrength = groupStrength;
  }
  return policy;
}

bool convert_rotation_value(const VtValue &v, VtVec4fArray &out)
{
  out.clear();
  if (v.IsHolding<VtVec4fArray>()) {
    out = v.UncheckedGet<VtVec4fArray>();
    return true;
  }
  if (v.IsHolding<VtQuatfArray>()) {
    const VtQuatfArray &src = v.UncheckedGet<VtQuatfArray>();
    out.reserve(src.size());
    for (const GfQuatf &q : src) {
      const GfVec3f &im = q.GetImaginary();
      out.push_back(GfVec4f(q.GetReal(), im[0], im[1], im[2]));
    }
    return true;
  }
  if (v.IsHolding<VtQuathArray>()) {
    const VtQuathArray &src = v.UncheckedGet<VtQuathArray>();
    out.reserve(src.size());
    for (const GfQuath &q : src) {
      const GfVec3h &im = q.GetImaginary();
      out.push_back(GfVec4f(q.GetReal(), im[0], im[1], im[2]));
    }
    return true;
  }
  return false;
}

template<typename T>
VtArray<T> gather_array_by_indices(const VtArray<T> &src, const VtIntArray &indices)
{
  bool isIdentity = (indices.size() == src.size());
  if (isIdentity) {
    for (size_t i = 0; i < indices.size(); ++i) {
      if (indices[i] != static_cast<int>(i)) {
        isIdentity = false;
        break;
      }
    }
  }
  if (isIdentity) {
    return src;
  }
  VtArray<T> dst(indices.size());
  const int *const idxData = indices.cdata();
  const T *const srcData = src.cdata();
  const size_t srcSize = src.size();
  for (size_t i = 0; i < indices.size(); ++i) {
    const int idx = idxData[i];
    if (idx >= 0 && static_cast<size_t>(idx) < srcSize) {
      dst[i] = srcData[idx];
    }
    else {
      dst[i] = T(0);
    }
  }
  return dst;
}

VtValue gather_instance_primvar_value(const VtValue &value, const VtIntArray &indices)
{
  if (value.IsHolding<VtFloatArray>()) {
    return VtValue(gather_array_by_indices(value.UncheckedGet<VtFloatArray>(), indices));
  }
  if (value.IsHolding<VtVec2fArray>()) {
    return VtValue(gather_array_by_indices(value.UncheckedGet<VtVec2fArray>(), indices));
  }
  if (value.IsHolding<VtVec3fArray>()) {
    return VtValue(gather_array_by_indices(value.UncheckedGet<VtVec3fArray>(), indices));
  }
  if (value.IsHolding<VtVec4fArray>()) {
    return VtValue(gather_array_by_indices(value.UncheckedGet<VtVec4fArray>(), indices));
  }
  return VtValue();
}

bool read_display_color_for_indices(const std::vector<HdCyclesInstancer::RawPrimvar> &primvars,
                                    const VtIntArray &indices,
                                    std::vector<GfVec3f> &outColors)
{
  static const ustring kDisplayColor("displayColor");
  for (const auto &pv : primvars) {
    if (pv.name != kDisplayColor) {
      continue;
    }
    if (pv.interpolation == HdInterpolationInstance && pv.value.IsHolding<VtVec3fArray>()) {
      const VtVec3fArray &src = pv.value.UncheckedGet<VtVec3fArray>();
      outColors.resize(indices.size());
      for (size_t i = 0; i < indices.size(); ++i) {
        const int idx = indices[i];
        outColors[i] = (idx >= 0 && static_cast<size_t>(idx) < src.size()) ? src[idx] :
                                                                             GfVec3f(0.0f);
      }
      return true;
    }
    if (pv.interpolation == HdInterpolationConstant) {
      GfVec3f c(0.0f);
      if (pv.value.IsHolding<GfVec3f>()) {
        c = pv.value.UncheckedGet<GfVec3f>();
      }
      else if (pv.value.IsHolding<VtVec3fArray>() && !pv.value.UncheckedGet<VtVec3fArray>().empty())
      {
        c = pv.value.UncheckedGet<VtVec3fArray>()[0];
      }
      else {
        continue;
      }
      outColors.assign(indices.size(), c);
      return true;
    }
  }
  return false;
}

bool attributes_equal(const AttributeSet &a, const AttributeSet &b)
{
  if (a.attributes.size() != b.attributes.size()) {
    return false;
  }
  auto itA = a.attributes.begin();
  auto itB = b.attributes.begin();
  for (; itA != a.attributes.end(); ++itA, ++itB) {
    if (itA->name != itB->name || itA->type != itB->type || itA->element != itB->element ||
        itA->std != itB->std || itA->size != itB->size)
    {
      return false;
    }
    const size_t bytes = itA->data_sizeof() * itA->size;
    if (bytes > 0) {
      const void *pa = itA->data();
      const void *pb = itB->data();
      if (!pa || !pb || std::memcmp(pa, pb, bytes) != 0) {
        return false;
      }
    }
  }
  return true;
}

bool transforms_equal(const array<Transform> &a, const Transform *b, const size_t count)
{
  if (a.size() != count) {
    return false;
  }
  if (count == 0) {
    return true;
  }
  return std::memcmp(a.data(), b, count * sizeof(Transform)) == 0;
}

GfMatrix4d sample_matrix_at_step(const std::vector<GfMatrix4d> &samples, const size_t step)
{
  if (samples.empty()) {
    return GfMatrix4d(1.0);
  }
  return (samples.size() > 1 && step < samples.size()) ? samples[step] : samples[0];
}

template<typename T>
const VtArray<T> &sample_array_at_step(const std::vector<VtArray<T>> &samples,
                                       const VtArray<T> &fallback,
                                       const size_t step)
{
  if (samples.empty()) {
    return fallback;
  }
  return (samples.size() > 1 && step < samples.size()) ? samples[step] : samples[0];
}

void erase_instance_entry(vector<InstanceEntry> &entries, const size_t removeIdx)
{
  if (removeIdx >= entries.size()) {
    return;
  }
  vector<InstanceEntry> kept;
  kept.reserve(entries.size() - 1);
  for (size_t i = 0; i < entries.size(); ++i) {
    if (i != removeIdx) {
      kept.push_back(std::move(entries[i]));
    }
  }
  entries.swap(kept);
}

SdfPath resolve_parent_path(const HdInstancer *instancer, const HdContainerDataSourceHandle &primDs)
{
  HdInstancedBySchema instancedBy = HdInstancedBySchema::GetFromParent(primDs);
  if (auto pathsDs = instancedBy.GetPaths()) {
    const VtArray<SdfPath> parentPaths = pathsDs->GetTypedValue(0.0f);
    if (!parentPaths.empty()) {
      return parentPaths.front();
    }
  }
  return instancer->GetParentId();
}

}  // namespace

HdCyclesInstancer::HdCyclesInstancer(HdSceneDelegate *delegate,
                                     const SdfPath &instancerId,
                                     HdCyclesSession *session)
    : HdInstancer(delegate, instancerId), _session(session)
{
  if (_session) {
    _session->RegisterInstancer(this);
  }
}

HdCyclesInstancer::~HdCyclesInstancer()
{
  if (_session) {
    _session->UnregisterInstancer(this);
    if (_instanceGroup) {
      _session->UntrackInstanceGroupOwner(_instanceGroup);
      _session->UntrackMaterialBinding(_instanceGroup);
      if (!_session->keep_nodes) {
        std::set<InstanceGroup *> groups;
        groups.insert(_instanceGroup);
        _session->DeferRemove(std::move(groups));
      }
      _instanceGroup = nullptr;
    }
  }
}

void HdCyclesInstancer::Sync(HdSceneDelegate *sceneDelegate,
                             HdRenderParam *renderParam,
                             HdDirtyBits *dirtyBits)
{
  if (!_session && renderParam) {
    _session = static_cast<HdCyclesSession *>(renderParam);
    _session->RegisterInstancer(this);
  }

  _UpdateInstancer(sceneDelegate, dirtyBits);

  const SdfPath &id = GetId();
  const HdCyclesSession::ShutterConfig shutter = _session ?
                                                     _session->GetShutterConfig() :
                                                     HdCyclesSession::ShutterConfig();
  const bool motionChanged = (_lastMotionRevision != shutter.revision);
  const bool isClean = (*dirtyBits == HdChangeTracker::Clean);
  const bool firstInit = !_initialized;
  const bool dirtyXform = HdChangeTracker::IsTransformDirty(*dirtyBits, id);
  const bool dirtyPrimvar = HdChangeTracker::IsAnyPrimvarDirty(*dirtyBits, id);
  const bool dirtyTopology = HdChangeTracker::IsInstanceIndexDirty(*dirtyBits, id);
  const bool dirtyAny = firstInit || motionChanged || !isClean;

  if (!dirtyAny) {
    return;
  }

  bool anyChanged = false;
  SdfPath parentId;
  GatherAndSwapState(sceneDelegate,
                     shutter,
                     firstInit || motionChanged || dirtyXform,
                     firstInit || motionChanged || dirtyPrimvar,
                     firstInit || motionChanged || dirtyTopology,
                     anyChanged,
                     parentId);

  if (dirtyPrimvar || dirtyTopology || firstInit) {
    sceneDelegate->GetRenderIndex().GetChangeTracker().MarkInstancerClean(id);
  }

  if (MultilevelInstancesEnabled() && _session) {
    if (firstInit || anyChanged || _instanceGroup == nullptr || _registeredParentId != parentId) {
      SyncInstanceGroup(sceneDelegate, _session, parentId);
    }
  }
}

void HdCyclesInstancer::GatherAndSwapState(HdSceneDelegate *sceneDelegate,
                                           const HdCyclesSession::ShutterConfig &shutter,
                                           bool readXform,
                                           bool readPrimvars,
                                           bool readTopology,
                                           bool &outAnyChanged,
                                           SdfPath &outParentId)
{
  const SdfPath &id = GetId();
  const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
  const HdContainerDataSourceHandle &primDs = prim.dataSource;

  /* Read into fresh locals unlocked (W6) so removed primvars do not leave
   * stale state behind and scene-index reads stay outside _stateLock. */
  StateSnapshot next;
  {
    std::lock_guard<std::mutex> lock(_stateLock);
    next = _state;
  }

  const bool sampleMotion = shutter.motionBlur && (shutter.shutterClose > shutter.shutterOpen) &&
                            (shutter.motionSteps > 1);

  if (readXform) {
    next.xformSamples.clear();
    if (auto matrixDs = HdXformSchema::GetFromParent(primDs).GetMatrix()) {
      if (sampleMotion) {
        SampleUniformShutter<GfMatrix4d>(
            matrixDs, shutter.shutterOpen, shutter.shutterClose, shutter.motionSteps, next.xformSamples);
      }
      else {
        next.xformSamples.push_back(matrixDs->GetTypedValue(0.0f));
      }
    }
    else {
      next.xformSamples.push_back(GfMatrix4d(1.0));
    }
  }

  if (readPrimvars) {
    next.translate.clear();
    next.rotate.clear();
    next.scale.clear();
    next.instanceTransform.clear();
    next.translateSamples.clear();
    next.rotateSamples.clear();
    next.scaleSamples.clear();
    next.instanceTransformSamples.clear();
    next.extraPrimvars.clear();

    const HdPrimvarsSchema primvars = HdPrimvarsSchema::GetFromParent(primDs);
    if (primvars) {
      auto read_typed_array = [&](const TfToken &name, auto &outStatic, auto &outSamples) {
        using ArrT = std::remove_reference_t<decltype(outStatic)>;
        if (HdPrimvarSchema pv = primvars.GetPrimvar(name)) {
          if (auto valueDs = pv.GetPrimvarValue()) {
            if (sampleMotion) {
              if (auto typed = HdTypedSampledDataSource<ArrT>::Cast(valueDs)) {
                SampleUniformShutter<ArrT>(
                    typed, shutter.shutterOpen, shutter.shutterClose, shutter.motionSteps, outSamples);
                if (!outSamples.empty()) {
                  outStatic = outSamples[0];
                }
                return;
              }
              std::vector<VtValue> vals;
              SampleUniformShutterValue(
                  valueDs, shutter.shutterOpen, shutter.shutterClose, shutter.motionSteps, vals);
              for (const VtValue &v : vals) {
                if (v.IsHolding<ArrT>()) {
                  outSamples.push_back(v.UncheckedGet<ArrT>());
                }
              }
              if (!outSamples.empty()) {
                outStatic = outSamples[0];
              }
              return;
            }
            const VtValue v = valueDs->GetValue(0.0f);
            if (v.IsHolding<ArrT>()) {
              outStatic = v.UncheckedGet<ArrT>();
            }
          }
        }
      };

      read_typed_array(
          HdInstancerTokens->instanceTranslations, next.translate, next.translateSamples);
      read_typed_array(HdInstancerTokens->instanceScales, next.scale, next.scaleSamples);
      read_typed_array(
          HdInstancerTokens->instanceTransforms, next.instanceTransform, next.instanceTransformSamples);

      if (HdPrimvarSchema pv = primvars.GetPrimvar(HdInstancerTokens->instanceRotations)) {
        if (auto valueDs = pv.GetPrimvarValue()) {
          if (sampleMotion) {
            std::vector<VtValue> vals;
            SampleUniformShutterValue(
                valueDs, shutter.shutterOpen, shutter.shutterClose, shutter.motionSteps, vals);
            for (const VtValue &v : vals) {
              VtVec4fArray rot;
              if (convert_rotation_value(v, rot)) {
                next.rotateSamples.push_back(std::move(rot));
              }
            }
            if (!next.rotateSamples.empty()) {
              next.rotate = next.rotateSamples[0];
            }
          }
          else {
            convert_rotation_value(valueDs->GetValue(0.0f), next.rotate);
          }
        }
      }

      /* Gather non-transform instance and constant primvars (e.g. displayColor). */
      for (const TfToken &pvName : primvars.GetPrimvarNames()) {
        if (pvName == HdInstancerTokens->instanceTranslations ||
            pvName == HdInstancerTokens->instanceRotations ||
            pvName == HdInstancerTokens->instanceScales ||
            pvName == HdInstancerTokens->instanceTransforms)
        {
          continue;
        }
        const HdInterpolation interp = ReadPrimvarInterpolation(primvars, pvName);
        if (interp != HdInterpolationInstance && interp != HdInterpolationConstant) {
          continue;
        }
        const VtValue val = ReadPrimvar(primvars, pvName);
        if (val.IsEmpty()) {
          continue;
        }
        RawPrimvar raw;
        raw.name = ustring(pvName.GetString());
        raw.interpolation = interp;
        raw.value = val;
        next.extraPrimvars.push_back(std::move(raw));
      }
      std::sort(next.extraPrimvars.begin(),
                next.extraPrimvars.end(),
                [](const RawPrimvar &a, const RawPrimvar &b) {
                  return std::strcmp(a.name.c_str(), b.name.c_str()) < 0;
                });
    }
  }

  if (readTopology) {
    next.topologyPrototypes.clear();
    next.topologyInstanceIndices.clear();
    next.topologyMask.clear();
    if (const HdInstancerTopologySchema topology = HdInstancerTopologySchema::GetFromParent(primDs))
    {
      if (auto protosDs = topology.GetPrototypes()) {
        next.topologyPrototypes = protosDs->GetTypedValue(0.0f);
      }
      if (auto indicesDs = topology.GetInstanceIndices()) {
        const size_t n = indicesDs.GetNumElements();
        next.topologyInstanceIndices.resize(n);
        for (size_t i = 0; i < n; ++i) {
          if (auto elemDs = indicesDs.GetElement(i)) {
            next.topologyInstanceIndices[i] = elemDs->GetTypedValue(0.0f);
          }
        }
      }
      if (auto maskDs = topology.GetMask()) {
        next.topologyMask = maskDs->GetTypedValue(0.0f);
      }
    }
  }

  /* Compute local motion step count across xform + transform primvar tracks. */
  uint16_t localSteps = 1;
  if (sampleMotion) {
    if (next.xformSamples.size() > 1 || next.translateSamples.size() > 1 ||
        next.rotateSamples.size() > 1 || next.scaleSamples.size() > 1 ||
        next.instanceTransformSamples.size() > 1)
    {
      localSteps = static_cast<uint16_t>(shutter.motionSteps);
    }
  }
  next.localMotionSteps = localSteps;

  /* Contract 1: cycles:materialOverrides (with HdMaterialBindingsSchema fallback). */
  next.groupMaterial = SdfPath();
  next.groupStrength = 0;
  next.perInstanceMaterials.clear();
  next.perInstanceStrength = 0;
  next.hasPerInstanceStrength = false;
  next.hasMaterialOverrides = false;
  if (primDs) {
    const HdContainerDataSourceHandle matOvDs =
        HdContainerDataSource::Cast(primDs->Get(TfToken("cycles:materialOverrides")));
    if (matOvDs) {
      next.hasMaterialOverrides = true;
      next.groupMaterial = GetTypedValue<SdfPath>(matOvDs, TfToken("groupMaterial"), SdfPath());
      next.groupStrength =
          (GetTypedValue<int>(matOvDs, TfToken("groupStrength"), 0) != 0) ? 1 : 0;
      next.perInstanceMaterials = GetTypedValue<VtArray<SdfPath>>(
          matOvDs, TfToken("perInstanceMaterials"), VtArray<SdfPath>());
      if (const auto ds = HdSampledDataSource::Cast(matOvDs->Get(TfToken("perInstanceStrength")))) {
        const VtValue v = ds->GetValue(0.0f);
        if (v.IsHolding<int>()) {
          next.perInstanceStrength = (v.UncheckedGet<int>() != 0) ? 1 : 0;
          next.hasPerInstanceStrength = true;
        }
      }
    }
    else if (auto pathDs =
                 HdMaterialBindingsSchema::GetFromParent(primDs).GetMaterialBinding().GetPath())
    {
      const SdfPath bindingPath = pathDs->GetTypedValue(0.0f);
      if (!bindingPath.IsEmpty()) {
        next.groupMaterial = bindingPath;
        next.groupStrength = 0; /* weakerThanDescendants fallback */
      }
    }
  }

  /* Contract 3: cycles:lightLinking on HdInstancer. */
  next.hasReceiverLightSet = false;
  next.receiverLightSet = 0;
  next.hasBlockerShadowSet = false;
  next.blockerShadowSet = 0;
  if (primDs) {
    const HdContainerDataSourceHandle linkingDs =
        HdContainerDataSource::Cast(primDs->Get(TfToken("cycles:lightLinking")));
    if (linkingDs) {
      if (const auto ds = HdSampledDataSource::Cast(linkingDs->Get(TfToken("receiverLightSet")))) {
        const VtValue v = ds->GetValue(0.0f);
        if (v.IsHolding<int>()) {
          next.receiverLightSet = v.UncheckedGet<int>();
          next.hasReceiverLightSet = true;
        }
      }
      if (const auto ds = HdSampledDataSource::Cast(linkingDs->Get(TfToken("blockerShadowSet")))) {
        const VtValue v = ds->GetValue(0.0f);
        if (v.IsHolding<int>()) {
          next.blockerShadowSet = v.UncheckedGet<int>();
          next.hasBlockerShadowSet = true;
        }
      }
    }
  }

  next.parentId = resolve_parent_path(this, primDs);
  outParentId = next.parentId;

  /* Atomic swap under _stateLock; compare against previous snapshot to detect
   * exact changes (so an untouched child instancer keeps update_flags == 0). */
  {
    std::lock_guard<std::mutex> lock(_stateLock);
    const bool changed = !_initialized || _lastMotionRevision != shutter.revision ||
                         _state.localMotionSteps != next.localMotionSteps ||
                         _state.xformSamples != next.xformSamples ||
                         _state.translate != next.translate || _state.rotate != next.rotate ||
                         _state.scale != next.scale ||
                         _state.instanceTransform != next.instanceTransform ||
                         _state.translateSamples != next.translateSamples ||
                         _state.rotateSamples != next.rotateSamples ||
                         _state.scaleSamples != next.scaleSamples ||
                         _state.instanceTransformSamples != next.instanceTransformSamples ||
                         _state.extraPrimvars != next.extraPrimvars ||
                         _state.groupMaterial != next.groupMaterial ||
                         _state.groupStrength != next.groupStrength ||
                         _state.perInstanceMaterials != next.perInstanceMaterials ||
                         _state.perInstanceStrength != next.perInstanceStrength ||
                         _state.hasPerInstanceStrength != next.hasPerInstanceStrength ||
                         _state.hasMaterialOverrides != next.hasMaterialOverrides ||
                         _state.hasReceiverLightSet != next.hasReceiverLightSet ||
                         _state.receiverLightSet != next.receiverLightSet ||
                         _state.hasBlockerShadowSet != next.hasBlockerShadowSet ||
                         _state.blockerShadowSet != next.blockerShadowSet ||
                         _state.parentId != next.parentId ||
                         _state.topologyPrototypes != next.topologyPrototypes ||
                         _state.topologyInstanceIndices != next.topologyInstanceIndices ||
                         _state.topologyMask != next.topologyMask;
    outAnyChanged = changed;
    _state = std::move(next);
    _initialized = true;
    _lastMotionRevision = shutter.revision;
  }
}

HdCyclesInstancer::StateSnapshot HdCyclesInstancer::SnapshotState()
{
  std::lock_guard<std::mutex> lock(_stateLock);
  return _state;
}

void HdCyclesInstancer::ComputeLocalTransformsForProto(const SdfPath &protoId,
                                                       const StateSnapshot &snap,
                                                       const std::vector<GfMatrix4d> &leafTransforms,
                                                       std::vector<GfMatrix4d> &outGfTransforms,
                                                       VtIntArray &outIndices,
                                                       uint16_t &outSteps,
                                                       bool &outAllMasked) const
{
  HdSceneDelegate *const sceneDelegate = GetDelegate();
  const SdfPath &id = GetId();
  const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
  const HdInstancerTopologySchema topology = HdInstancerTopologySchema::GetFromParent(
      prim.dataSource);
  outIndices = topology ? topology.ComputeInstanceIndicesForProto(protoId) : VtIntArray();
  const size_t instanceCount = outIndices.size();
  outAllMasked = (instanceCount == 0);

  if (instanceCount == 0) {
    outGfTransforms.clear();
    outSteps = 1;
    return;
  }

  const uint16_t localSteps = (snap.localMotionSteps > 1) ? snap.localMotionSteps : uint16_t(1);
  const uint16_t leafSteps = (leafTransforms.size() > 1) ?
                                 static_cast<uint16_t>(leafTransforms.size()) :
                                 uint16_t(1);
  outSteps = std::max(localSteps, leafSteps);

  outGfTransforms.resize(instanceCount * size_t(outSteps));
  const int *const indices = outIndices.cdata();

  /* Parallel per-instance compose (W6: unlocked, operates on local snapshots). */
  parallel_for(blocked_range<size_t>(0, instanceCount, 4096),
               [&](const blocked_range<size_t> &r) {
                 for (size_t i = r.begin(); i != r.end(); ++i) {
                   const int rawIdx = indices[i];
                   for (uint16_t s = 0; s < outSteps; ++s) {
                     GfMatrix4d transform = sample_matrix_at_step(snap.xformSamples, s);

                     const VtVec3fArray &translate = sample_array_at_step(
                         snap.translateSamples, snap.translate, s);
                     if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < translate.size()) {
                       GfMatrix4d translateMat(1.0);
                       translateMat.SetTranslate(translate[rawIdx]);
                       transform = translateMat * transform;
                     }

                     const VtVec4fArray &rotate = sample_array_at_step(
                         snap.rotateSamples, snap.rotate, s);
                     if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < rotate.size()) {
                       GfMatrix4d rotateMat(1.0);
                       const GfVec4f &quat = rotate[rawIdx];
                       rotateMat.SetRotate(GfQuatd(quat[0], quat[1], quat[2], quat[3]));
                       transform = rotateMat * transform;
                     }

                     const VtVec3fArray &scale = sample_array_at_step(
                         snap.scaleSamples, snap.scale, s);
                     if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < scale.size()) {
                       GfMatrix4d scaleMat(1.0);
                       scaleMat.SetScale(scale[rawIdx]);
                       transform = scaleMat * transform;
                     }

                     const VtMatrix4dArray &instTfm = sample_array_at_step(
                         snap.instanceTransformSamples, snap.instanceTransform, s);
                     if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < instTfm.size()) {
                       transform = instTfm[rawIdx] * transform;
                     }

                     if (!leafTransforms.empty()) {
                       const GfMatrix4d leafMat = sample_matrix_at_step(leafTransforms, s);
                       transform = leafMat * transform;
                     }

                     outGfTransforms[i * size_t(outSteps) + s] = transform;
                   }
                 }
               });
}

void HdCyclesInstancer::BuildEntryDataUnlocked(const SdfPath &protoId,
                                                 const std::vector<GfMatrix4d> &leafTransforms,
                                                 const HdCyclesSession *session,
                                                 EntryBuildData &outData)
{
  outData = EntryBuildData{};
  const StateSnapshot snap = SnapshotState();

  std::vector<GfMatrix4d> gfTransforms;
  VtIntArray indices;
  ComputeLocalTransformsForProto(
      protoId, snap, leafTransforms, gfTransforms, indices, outData.numMotionSteps, outData.allMasked);

  outData.instanceCount = indices.size();
  outData.transforms.resize(gfTransforms.size());
  parallel_for(blocked_range<size_t>(0, gfTransforms.size(), 4096),
               [&](const blocked_range<size_t> &r) {
                 for (size_t i = r.begin(); i != r.end(); ++i) {
                   outData.transforms[i] = convert_transform(gfTransforms[i]);
                 }
               });

  /* Resolve material override Sprims unlocked (Shader* itself is read under SceneLock). */
  HdRenderIndex &ri = GetDelegate()->GetRenderIndex();
  if (!snap.groupMaterial.IsEmpty()) {
    outData.groupMaterial = static_cast<const HdCyclesMaterial *>(
        ri.GetSprim(HdPrimTypeTokens->material, snap.groupMaterial));
    outData.boundMaterialPaths.push_back(snap.groupMaterial);
  }
  bool anyPerInstanceMat = false;
  if (!snap.perInstanceMaterials.empty() && outData.instanceCount > 0) {
    for (size_t i = 0; i < outData.instanceCount; ++i) {
      const int rawIdx = indices[i];
      if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < snap.perInstanceMaterials.size() &&
          !snap.perInstanceMaterials[rawIdx].IsEmpty())
      {
        anyPerInstanceMat = true;
        break;
      }
    }
  }
  const ResolvedOverridePolicy overridePolicy = resolve_override_policy(
      !snap.groupMaterial.IsEmpty(),
      snap.groupStrength,
      anyPerInstanceMat,
      snap.hasPerInstanceStrength,
      snap.perInstanceStrength);
  if (overridePolicy.usePerInstance) {
    outData.instanceMaterials.assign(outData.instanceCount, nullptr);
    for (size_t i = 0; i < outData.instanceCount; ++i) {
      const int rawIdx = indices[i];
      if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < snap.perInstanceMaterials.size()) {
        const SdfPath &matPath = snap.perInstanceMaterials[rawIdx];
        if (!matPath.IsEmpty()) {
          outData.instanceMaterials[i] = static_cast<const HdCyclesMaterial *>(
              ri.GetSprim(HdPrimTypeTokens->material, matPath));
          if (std::find(outData.boundMaterialPaths.begin(),
                        outData.boundMaterialPaths.end(),
                        matPath) == outData.boundMaterialPaths.end())
          {
            outData.boundMaterialPaths.push_back(matPath);
          }
        }
      }
    }
  }
  outData.shaderOverrideStrength = overridePolicy.effectiveStrength;

  outData.hasReceiverLightSet = snap.hasReceiverLightSet;
  outData.receiverLightSet = snap.receiverLightSet;
  outData.hasBlockerShadowSet = snap.hasBlockerShadowSet;
  outData.blockerShadowSet = snap.blockerShadowSet;

  /* Prepare per-instance (ATTR_ELEMENT_INSTANCE_ARRAY) and constant primvars. */
  if (outData.instanceCount > 0) {
    for (const RawPrimvar &pv : snap.extraPrimvars) {
      EntryBuildData::PrimvarData dst;
      dst.name = pv.name;
      if (pv.interpolation == HdInterpolationInstance) {
        dst.elem = ATTR_ELEMENT_INSTANCE_ARRAY;
        dst.value = gather_instance_primvar_value(pv.value, indices);
      }
      else {
        dst.elem = ATTR_ELEMENT_OBJECT;
        dst.value = pv.value;
      }
      if (!dst.value.IsEmpty()) {
        outData.primvars.push_back(std::move(dst));
      }
    }

    if (session && session->HasAovBinding(HdAovTokens->instanceId)) {
      VtFloatArray instIds(outData.instanceCount);
      for (size_t i = 0; i < outData.instanceCount; ++i) {
        instIds[i] = static_cast<float>(i);
      }
      EntryBuildData::PrimvarData dst;
      dst.name = ustring(HdAovTokens->instanceId.GetString());
      dst.elem = ATTR_ELEMENT_INSTANCE_ARRAY;
      dst.value = VtValue(std::move(instIds));
      outData.primvars.push_back(std::move(dst));
    }
  }
}

void HdCyclesInstancer::EnsureInstanceGroupLocked(HdCyclesSession *session, Scene *scene)
{
  if (_instanceGroup) {
    return;
  }
  _instanceGroup = scene->create_node<InstanceGroup>();
  _instanceGroup->name = ustring(GetId().GetString());
  _instanceGroup->is_root_attached = true;
  session->TrackInstanceGroupOwner(_instanceGroup, this);
  session->MarkSceneOrderDirty();
}

InstanceGroup *HdCyclesInstancer::CommitChildEntryLocked(
    HdCyclesSession *session,
    Scene *scene,
    const SdfPath &protoId,
    InstanceEntry::ChildType childType,
    Node *childNode,
    const std::vector<GfMatrix4d> &leafTransforms,
    const EntryBuildData &entryData,
    bool *outStructuralOrOverrideChange)
{
  EnsureInstanceGroupLocked(session, scene);

  size_t entryIdx = _entryMeta.size();
  bool isNew = true;
  for (size_t i = 0; i < _entryMeta.size(); ++i) {
    if (_entryMeta[i].protoId == protoId) {
      entryIdx = i;
      isNew = false;
      break;
    }
  }
  if (isNew) {
    RegisteredEntryMeta meta;
    meta.protoId = protoId;
    meta.childType = childType;
    meta.child = childNode;
    meta.leafTransforms = leafTransforms;
    _entryMeta.push_back(std::move(meta));
    _instanceGroup->entries.emplace_back();
  }
  else {
    _entryMeta[entryIdx].childType = childType;
    _entryMeta[entryIdx].child = childNode;
    _entryMeta[entryIdx].leafTransforms = leafTransforms;
  }

  InstanceEntry &entry = _instanceGroup->entries[entryIdx];
  uint32_t flags = INSTANCE_GROUP_UPDATE_NONE;
  bool linkingChanged = false;
  bool overridesChanged = false;
  bool topoChanged = isNew;

  if (entry.child_type != childType || entry.child != childNode) {
    entry.child_type = childType;
    entry.child = childNode;
    topoChanged = true;
  }

  const size_t prevCount = entry.instance_count();
  const uint16_t prevSteps = entry.effective_motion_steps();
  const uint16_t nextSteps = (entryData.numMotionSteps > 1) ? entryData.numMotionSteps :
                                                              uint16_t(1);
  if (prevCount != entryData.instanceCount || prevSteps != nextSteps) {
    topoChanged = true;
  }

  const uint nextVis = entryData.allMasked ? PATH_RAY_VISIBILITY_NONE : PATH_RAY_VISIBILITY_ALL;
  if (entry.visibility != nextVis || !entry.instance_visibility.empty()) {
    entry.visibility = nextVis;
    entry.instance_visibility.clear();
    topoChanged = true;
  }

  if (!transforms_equal(entry.transforms, entryData.transforms.data(), entryData.transforms.size()) ||
      entry.num_motion_steps != nextSteps)
  {
    entry.transforms.resize(entryData.transforms.size());
    if (!entryData.transforms.empty()) {
      std::memcpy(entry.transforms.data(),
                  entryData.transforms.data(),
                  entryData.transforms.size() * sizeof(Transform));
    }
    entry.num_motion_steps = nextSteps;
    flags |= TRANSFORMS_MODIFIED;
  }

  /* Material overrides (Contract 1). */
  Shader *nextGroupShader = entryData.groupMaterial ? entryData.groupMaterial->GetCyclesShader() :
                                                      nullptr;
  if (nextGroupShader) {
    nextGroupShader->tag_used(scene);
  }
  array<Shader *> nextInstanceShaders;
  if (!entryData.instanceMaterials.empty()) {
    nextInstanceShaders.resize(entryData.instanceMaterials.size());
    for (size_t i = 0; i < entryData.instanceMaterials.size(); ++i) {
      Shader *sh = entryData.instanceMaterials[i] ?
                       entryData.instanceMaterials[i]->GetCyclesShader() :
                       nullptr;
      if (sh) {
        sh->tag_used(scene);
      }
      nextInstanceShaders[i] = sh;
    }
  }
  if (entry.group_shader_override != nextGroupShader ||
      entry.shader_override_strength != entryData.shaderOverrideStrength ||
      entry.instance_shader_overrides.size() != nextInstanceShaders.size())
  {
    overridesChanged = true;
  }
  else {
    for (size_t i = 0; i < nextInstanceShaders.size(); ++i) {
      if (entry.instance_shader_overrides[i] != nextInstanceShaders[i]) {
        overridesChanged = true;
        break;
      }
    }
  }
  if (overridesChanged) {
    entry.group_shader_override = nextGroupShader;
    entry.instance_shader_overrides.steal_data(nextInstanceShaders);
    entry.shader_override_strength = entryData.shaderOverrideStrength;
    flags |= OVERRIDES_MODIFIED;
  }

  /* Light/shadow linking overrides (Contract 3). */
  const uint nextRecv = entryData.hasReceiverLightSet ?
                            static_cast<uint>(std::max(0, entryData.receiverLightSet)) :
                            0u;
  const uint nextBlock = entryData.hasBlockerShadowSet ?
                             static_cast<uint>(std::max(0, entryData.blockerShadowSet)) :
                             0u;
  if (entry.has_receiver_light_set_override != entryData.hasReceiverLightSet ||
      entry.receiver_light_set != nextRecv ||
      entry.has_blocker_shadow_set_override != entryData.hasBlockerShadowSet ||
      entry.blocker_shadow_set != nextBlock)
  {
    entry.has_receiver_light_set_override = entryData.hasReceiverLightSet;
    entry.receiver_light_set = nextRecv;
    entry.has_blocker_shadow_set_override = entryData.hasBlockerShadowSet;
    entry.blocker_shadow_set = nextBlock;
    linkingChanged = true;
    flags |= OVERRIDES_MODIFIED;
  }

  /* Per-instance & constant primvars (ATTR_ELEMENT_INSTANCE_ARRAY / ATTR_ELEMENT_OBJECT). */
  AttributeSet nextAttrs(nullptr, ATTR_PRIM_GEOMETRY);
  for (const EntryBuildData::PrimvarData &pv : entryData.primvars) {
    ApplyPrimvars(nextAttrs, pv.name, pv.value, pv.elem, ATTR_STD_NONE);
  }
  if (!attributes_equal(entry.attributes, nextAttrs)) {
    entry.attributes.clear(true);
    for (const EntryBuildData::PrimvarData &pv : entryData.primvars) {
      ApplyPrimvars(entry.attributes, pv.name, pv.value, pv.elem, ATTR_STD_NONE);
    }
    flags |= ATTRIBUTES_MODIFIED;
  }

  if (topoChanged) {
    flags |= TOPOLOGY_MODIFIED;
  }

  if (flags != INSTANCE_GROUP_UPDATE_NONE) {
    _instanceGroup->tag_update(scene, flags);
  }
  if (linkingChanged) {
    scene->light_manager->tag_update(scene, LightManager::UPDATE_ALL);
  }

  /* Track bound materials without acquiring _stateLock under SceneLock. */
  if (!entryData.boundMaterialPaths.empty() || !_trackedMaterialPaths.empty()) {
    std::vector<SdfPath> merged = _trackedMaterialPaths;
    bool changed = false;
    for (const SdfPath &p : entryData.boundMaterialPaths) {
      if (std::find(merged.begin(), merged.end(), p) == merged.end()) {
        merged.push_back(p);
        changed = true;
      }
    }
    if (changed || entryData.boundMaterialPaths.empty()) {
      /* Replace tracked paths cleanly from entryData when empty only if no other entry tracks them;
       * keeping the union avoids dropping another entry's material binding. */
      if (changed) {
        _trackedMaterialPaths = std::move(merged);
        session->TrackMaterialBinding(_instanceGroup, _trackedMaterialPaths);
      }
    }
  }

  if (topoChanged || overridesChanged) {
    session->MarkGlobalAttributesDirty();
  }
  if (outStructuralOrOverrideChange) {
    *outStructuralOrOverrideChange = (topoChanged || overridesChanged);
  }
  return _instanceGroup;
}

void HdCyclesInstancer::UnregisterChildLocked(HdCyclesSession *session,
                                              Scene *scene,
                                              const SdfPath &protoId,
                                              Node *childNode)
{
  if (!_instanceGroup) {
    return;
  }
  bool removed = false;
  for (size_t i = _entryMeta.size(); i-- > 0;) {
    if (_entryMeta[i].protoId == protoId || (childNode && _entryMeta[i].child == childNode)) {
      _entryMeta.erase(_entryMeta.begin() + static_cast<ptrdiff_t>(i));
      if (i < _instanceGroup->entries.size()) {
        erase_instance_entry(_instanceGroup->entries, i);
      }
      removed = true;
    }
  }
  if (removed) {
    _instanceGroup->tag_update(scene, TOPOLOGY_MODIFIED);
    session->MarkGlobalAttributesDirty();
  }
}

void HdCyclesInstancer::RemoveStaleEntryLocked(Node *deletedChild)
{
  if (!_instanceGroup || !deletedChild) {
    return;
  }
  for (size_t i = _instanceGroup->entries.size(); i-- > 0;) {
    if (_instanceGroup->entries[i].child == deletedChild) {
      erase_instance_entry(_instanceGroup->entries, i);
      if (i < _entryMeta.size()) {
        _entryMeta.erase(_entryMeta.begin() + static_cast<ptrdiff_t>(i));
      }
    }
  }
}

void HdCyclesInstancer::SyncInstanceGroup(HdSceneDelegate *sceneDelegate,
                                          HdCyclesSession *session,
                                          const SdfPath &parentId)
{
  const SdfPath &id = GetId();
  const bool hasParent = !parentId.IsEmpty() && parentId != id;

  /* 1. Ensure own InstanceGroup exists and snapshot registered children under SceneLock. */
  std::vector<RegisteredEntryMeta> children;
  SdfPath oldParentId;
  InstanceGroup *selfGroup = nullptr;
  {
    const SceneLock lock(session);
    EnsureInstanceGroupLocked(session, lock.scene);
    selfGroup = _instanceGroup;
    oldParentId = _registeredParentId;
    if (selfGroup->is_root_attached != !hasParent) {
      selfGroup->is_root_attached = !hasParent;
      selfGroup->tag_update(lock.scene, TOPOLOGY_MODIFIED);
    }
    children = _entryMeta;
  }

  /* 2. Resolve parent instancer (and build parent entry data) UNLOCKED. */
  HdCyclesInstancer *parentInstancer = nullptr;
  EntryBuildData parentEntryData;
  if (hasParent) {
    if (parentId != GetParentId()) {
      HdInstancer::_SyncInstancerAndParents(sceneDelegate->GetRenderIndex(), parentId);
    }
    parentInstancer = static_cast<HdCyclesInstancer *>(
        sceneDelegate->GetRenderIndex().GetInstancer(parentId));
    if (parentInstancer) {
      const std::vector<GfMatrix4d> identityLeaf = {GfMatrix4d(1.0)};
      parentInstancer->BuildEntryDataUnlocked(id, identityLeaf, session, parentEntryData);
    }
  }

  /* 3. Build & commit child entries while guarding against concurrent W6
   *    unregistration or leafTransform updates between snapshot and commit. */
  constexpr int kMaxCommitRetries = 4;
  std::vector<RegisteredEntryMeta> pendingChildren = std::move(children);
  std::vector<EntryBuildData> pendingEntryData;

  for (int attempt = 0; attempt <= kMaxCommitRetries; ++attempt) {
    pendingEntryData.resize(pendingChildren.size());
    for (size_t i = 0; i < pendingChildren.size(); ++i) {
      BuildEntryDataUnlocked(pendingChildren[i].protoId,
                             pendingChildren[i].leafTransforms,
                             session,
                             pendingEntryData[i]);
    }

    std::vector<RegisteredEntryMeta> staleChildren;
    {
      const SceneLock lock(session);
      for (size_t i = 0; i < pendingChildren.size(); ++i) {
        const RegisteredEntryMeta &snapMeta = pendingChildren[i];
        const RegisteredEntryMeta *curMeta = nullptr;
        for (const RegisteredEntryMeta &m : _entryMeta) {
          if (m.protoId == snapMeta.protoId) {
            curMeta = &m;
            break;
          }
        }
        /* Child was unregistered or re-parented while unlocked: do not re-attach. */
        if (!curMeta) {
          continue;
        }
        /* Child registration or leafTransforms updated concurrently while unlocked:
         * preserve the newer state and rebuild this entry unlocked on the next pass. */
        if (curMeta->child != snapMeta.child || curMeta->childType != snapMeta.childType ||
            curMeta->leafTransforms != snapMeta.leafTransforms)
        {
          staleChildren.push_back(*curMeta);
          continue;
        }
        CommitChildEntryLocked(session,
                               lock.scene,
                               snapMeta.protoId,
                               snapMeta.childType,
                               snapMeta.child,
                               snapMeta.leafTransforms,
                               pendingEntryData[i]);
      }

      if (attempt == 0) {
        if (!oldParentId.IsEmpty() && oldParentId != parentId) {
          if (auto *oldParent = static_cast<HdCyclesInstancer *>(
                  sceneDelegate->GetRenderIndex().GetInstancer(oldParentId)))
          {
            oldParent->UnregisterChildLocked(session, lock.scene, id, selfGroup);
          }
          _registeredParentId = SdfPath();
        }
        if (parentInstancer) {
          const std::vector<GfMatrix4d> identityLeaf = {GfMatrix4d(1.0)};
          parentInstancer->CommitChildEntryLocked(session,
                                                  lock.scene,
                                                  id,
                                                  InstanceEntry::CHILD_INSTANCE_GROUP,
                                                  selfGroup,
                                                  identityLeaf,
                                                  parentEntryData);
          _registeredParentId = parentId;
          if (selfGroup->is_root_attached) {
            selfGroup->is_root_attached = false;
            selfGroup->tag_update(lock.scene, TOPOLOGY_MODIFIED);
          }
        }
        else {
          _registeredParentId = SdfPath();
          if (!selfGroup->is_root_attached) {
            selfGroup->is_root_attached = true;
            selfGroup->tag_update(lock.scene, TOPOLOGY_MODIFIED);
          }
        }
      }
    }

    if (staleChildren.empty()) {
      break;
    }
    pendingChildren = std::move(staleChildren);
  }

  /* 5. Update tracked material paths cleanly (snapshot unlocked, commit under SceneLock). */
  const StateSnapshot snap = SnapshotState();
  std::vector<SdfPath> matPaths;
  if (!snap.groupMaterial.IsEmpty()) {
    matPaths.push_back(snap.groupMaterial);
  }
  for (const SdfPath &p : snap.perInstanceMaterials) {
    if (!p.IsEmpty() && std::find(matPaths.begin(), matPaths.end(), p) == matPaths.end()) {
      matPaths.push_back(p);
    }
  }
  {
    const SceneLock lock(session);
    if (matPaths != _trackedMaterialPaths) {
      _trackedMaterialPaths = std::move(matPaths);
      session->TrackMaterialBinding(_instanceGroup, _trackedMaterialPaths);
    }
  }
}

VtMatrix4dArray HdCyclesInstancer::ComputeInstanceTransforms(const SdfPath &prototypeId)
{
  const StateSnapshot snap = SnapshotState();
  std::vector<GfMatrix4d> localGf;
  VtIntArray indices;
  uint16_t localSteps = 1;
  bool allMasked = false;
  ComputeLocalTransformsForProto(
      prototypeId, snap, {}, localGf, indices, localSteps, allMasked);

  VtMatrix4dArray transforms(indices.size());
  for (size_t i = 0; i < indices.size(); ++i) {
    transforms[i] = localGf[i * size_t(localSteps)];
  }

  const SdfPath &id = GetId();
  const SdfPath parentId = snap.parentId.IsEmpty() ?
                               resolve_parent_path(this, GetPrim(GetDelegate(), id).dataSource) :
                               snap.parentId;

  if (!parentId.IsEmpty() && parentId != id) {
    if (parentId != GetParentId()) {
      HdInstancer::_SyncInstancerAndParents(GetDelegate()->GetRenderIndex(), parentId);
    }
    auto *const parentInstancer = static_cast<HdCyclesInstancer *>(
        GetDelegate()->GetRenderIndex().GetInstancer(parentId));
    if (parentInstancer) {
      const VtMatrix4dArray parentTransforms = parentInstancer->ComputeInstanceTransforms(id);
      const size_t parentCount = parentTransforms.size();
      const size_t localCount = transforms.size();
      VtMatrix4dArray resultTransforms(parentCount * localCount);
      parallel_for(blocked_range<size_t>(0, parentCount * localCount, 4096),
                   [&](const blocked_range<size_t> &r) {
                     for (size_t i = r.begin(); i != r.end(); ++i) {
                       resultTransforms[i] =
                           transforms[i % localCount] * parentTransforms[i / localCount];
                     }
                   });
      return resultTransforms;
    }
  }

  return transforms;
}

void HdCyclesInstancer::ComputeFlattenedRecursive(
    const SdfPath &prototypeId,
    const HdCyclesSession::ShutterConfig &shutter,
    std::vector<GfMatrix4d> &outTransforms,
    uint16_t &outSteps,
    size_t &outCount,
    bool &outAllMasked,
    std::vector<FlattenedMaterialOverride> &outMatOverrides,
    std::vector<GfVec3f> &outDisplayColors,
    std::vector<bool> &outHasReceiver,
    std::vector<int> &outReceiver,
    std::vector<bool> &outHasBlocker,
    std::vector<int> &outBlocker,
    bool &outHasAnyOverrideOrPrimvar)
{
  const StateSnapshot snap = SnapshotState();
  std::vector<GfMatrix4d> localGf;
  VtIntArray indices;
  uint16_t localSteps = 1;
  bool localAllMasked = false;
  ComputeLocalTransformsForProto(
      prototypeId, snap, {}, localGf, indices, localSteps, localAllMasked);

  if (localAllMasked) {
    outTransforms.clear();
    outSteps = 1;
    outCount = 0;
    outAllMasked = true;
    outMatOverrides.clear();
    outDisplayColors.clear();
    outHasReceiver.clear();
    outReceiver.clear();
    outHasBlocker.clear();
    outBlocker.clear();
    outHasAnyOverrideOrPrimvar = false;
    return;
  }

  const size_t localCount = indices.size();
  HdRenderIndex &ri = GetDelegate()->GetRenderIndex();

  bool anyPerInstanceMat = false;
  if (!snap.perInstanceMaterials.empty() && localCount > 0) {
    for (size_t i = 0; i < localCount; ++i) {
      const int rawIdx = indices[i];
      if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < snap.perInstanceMaterials.size() &&
          !snap.perInstanceMaterials[rawIdx].IsEmpty())
      {
        anyPerInstanceMat = true;
        break;
      }
    }
  }
  const bool hasGroupMat = !snap.groupMaterial.IsEmpty();
  const ResolvedOverridePolicy overridePolicy = resolve_override_policy(
      hasGroupMat,
      snap.groupStrength,
      anyPerInstanceMat,
      snap.hasPerInstanceStrength,
      snap.perInstanceStrength);

  std::vector<FlattenedMaterialOverride> localMats(localCount);
  bool anyLocalMat = false;
  for (size_t i = 0; i < localCount; ++i) {
    const int rawIdx = indices[i];
    SdfPath matPath = snap.groupMaterial;
    uint8_t strength = hasGroupMat ? overridePolicy.effectiveStrength : uint8_t(0);
    if (overridePolicy.usePerInstance && rawIdx >= 0 &&
        static_cast<size_t>(rawIdx) < snap.perInstanceMaterials.size() &&
        !snap.perInstanceMaterials[rawIdx].IsEmpty())
    {
      matPath = snap.perInstanceMaterials[rawIdx];
      strength = overridePolicy.effectiveStrength;
    }
    if (!matPath.IsEmpty()) {
      localMats[i].material = static_cast<const HdCyclesMaterial *>(
          ri.GetSprim(HdPrimTypeTokens->material, matPath));
      localMats[i].strength = strength;
      if (localMats[i].material != nullptr) {
        anyLocalMat = true;
      }
    }
  }

  std::vector<GfVec3f> localDisplayColors;
  const bool hasLocalDisplayColor = read_display_color_for_indices(
      snap.extraPrimvars, indices, localDisplayColors);

  const bool localHasOverride = anyLocalMat || hasLocalDisplayColor || snap.hasReceiverLightSet ||
                                snap.hasBlockerShadowSet;

  const SdfPath &id = GetId();
  const SdfPath parentId = snap.parentId.IsEmpty() ?
                               resolve_parent_path(this, GetPrim(GetDelegate(), id).dataSource) :
                               snap.parentId;

  if (!parentId.IsEmpty() && parentId != id) {
    if (parentId != GetParentId()) {
      HdInstancer::_SyncInstancerAndParents(ri, parentId);
    }
    auto *const parentInstancer = static_cast<HdCyclesInstancer *>(ri.GetInstancer(parentId));
    if (parentInstancer) {
      std::vector<GfMatrix4d> pTfms;
      uint16_t pSteps = 1;
      size_t pCount = 0;
      bool pAllMasked = false;
      std::vector<FlattenedMaterialOverride> pMats;
      std::vector<GfVec3f> pColors;
      std::vector<bool> pHasRecv, pHasBlock;
      std::vector<int> pRecv, pBlock;
      bool pHasAny = false;
      parentInstancer->ComputeFlattenedRecursive(id,
                                                 shutter,
                                                 pTfms,
                                                 pSteps,
                                                 pCount,
                                                 pAllMasked,
                                                 pMats,
                                                 pColors,
                                                 pHasRecv,
                                                 pRecv,
                                                 pHasBlock,
                                                 pBlock,
                                                 pHasAny);
      if (pAllMasked || pCount == 0) {
        outTransforms.clear();
        outSteps = 1;
        outCount = 0;
        outAllMasked = true;
        outHasAnyOverrideOrPrimvar = pHasAny || localHasOverride;
        return;
      }

      const size_t total = pCount * localCount;
      const uint16_t mergedSteps = std::max(pSteps, localSteps);
      outTransforms.resize(total * size_t(mergedSteps));
      parallel_for(blocked_range<size_t>(0, total, 4096), [&](const blocked_range<size_t> &r) {
        for (size_t idx = r.begin(); idx != r.end(); ++idx) {
          const size_t pi = idx / localCount;
          const size_t li = idx % localCount;
          for (uint16_t s = 0; s < mergedSteps; ++s) {
            const size_t ps = (pSteps > 1) ? s : 0;
            const size_t ls = (localSteps > 1) ? s : 0;
            outTransforms[idx * size_t(mergedSteps) + s] =
                localGf[li * size_t(localSteps) + ls] * pTfms[pi * size_t(pSteps) + ps];
          }
        }
      });

      outSteps = mergedSteps;
      outCount = total;
      outAllMasked = false;
      outHasAnyOverrideOrPrimvar = pHasAny || localHasOverride;

      /* Merge material overrides (USD precedence: outermost strong wins; else innermost weak). */
      outMatOverrides.resize(total);
      outDisplayColors.clear();
      if (hasLocalDisplayColor || !pColors.empty()) {
        outDisplayColors.resize(total, GfVec3f(0.0f));
      }
      outHasReceiver.assign(total, false);
      outReceiver.assign(total, 0);
      outHasBlocker.assign(total, false);
      outBlocker.assign(total, 0);

      for (size_t pi = 0; pi < pCount; ++pi) {
        for (size_t li = 0; li < localCount; ++li) {
          const size_t dst = pi * localCount + li;
          const FlattenedMaterialOverride &pm = pMats[pi];
          const FlattenedMaterialOverride &lm = localMats[li];
          if (pm.material && pm.strength == 1) {
            outMatOverrides[dst] = pm;
          }
          else if (lm.material && lm.strength == 1) {
            outMatOverrides[dst] = lm;
          }
          else if (lm.material) {
            outMatOverrides[dst] = lm;
          }
          else if (pm.material) {
            outMatOverrides[dst] = pm;
          }

          if (!outDisplayColors.empty()) {
            outDisplayColors[dst] = hasLocalDisplayColor ? localDisplayColors[li] : pColors[pi];
          }

          if (snap.hasReceiverLightSet) {
            outHasReceiver[dst] = true;
            outReceiver[dst] = snap.receiverLightSet;
          }
          else if (pHasRecv[pi]) {
            outHasReceiver[dst] = true;
            outReceiver[dst] = pRecv[pi];
          }

          if (snap.hasBlockerShadowSet) {
            outHasBlocker[dst] = true;
            outBlocker[dst] = snap.blockerShadowSet;
          }
          else if (pHasBlock[pi]) {
            outHasBlocker[dst] = true;
            outBlocker[dst] = pBlock[pi];
          }
        }
      }
      return;
    }
  }

  outTransforms = std::move(localGf);
  outSteps = localSteps;
  outCount = localCount;
  outAllMasked = false;
  outMatOverrides = std::move(localMats);
  outDisplayColors = std::move(localDisplayColors);
  outHasReceiver.assign(localCount, snap.hasReceiverLightSet);
  outReceiver.assign(localCount, snap.receiverLightSet);
  outHasBlocker.assign(localCount, snap.hasBlockerShadowSet);
  outBlocker.assign(localCount, snap.blockerShadowSet);
  outHasAnyOverrideOrPrimvar = localHasOverride;
}

void HdCyclesInstancer::CollectAncestorOverrideMaterials(
    const SdfPath &protoId, std::vector<FlattenedMaterialOverride> &outOverrides)
{
  std::unordered_set<SdfPath, SdfPath::Hash> visited;
  HdCyclesInstancer *cur = this;
  SdfPath curProto = protoId;
  while (cur && visited.insert(cur->GetId()).second) {
    const StateSnapshot snap = cur->SnapshotState();
    const HdSceneIndexPrim prim = GetPrim(cur->GetDelegate(), cur->GetId());
    const HdInstancerTopologySchema topology = HdInstancerTopologySchema::GetFromParent(
        prim.dataSource);
    const VtIntArray indices = topology ? topology.ComputeInstanceIndicesForProto(curProto) :
                                          VtIntArray();
    HdRenderIndex &ri = cur->GetDelegate()->GetRenderIndex();
    auto push_unique = [&](const SdfPath &matPath, const uint8_t strength) {
      if (matPath.IsEmpty()) {
        return;
      }
      const auto *mat = static_cast<const HdCyclesMaterial *>(
          ri.GetSprim(HdPrimTypeTokens->material, matPath));
      if (!mat) {
        return;
      }
      for (const FlattenedMaterialOverride &existing : outOverrides) {
        if (existing.material == mat && existing.strength == strength) {
          return;
        }
      }
      outOverrides.push_back(FlattenedMaterialOverride{mat, strength});
    };

    bool anyPerInstanceMat = false;
    if (!snap.perInstanceMaterials.empty() && !indices.empty()) {
      for (const int rawIdx : indices) {
        if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < snap.perInstanceMaterials.size() &&
            !snap.perInstanceMaterials[rawIdx].IsEmpty())
        {
          anyPerInstanceMat = true;
          break;
        }
      }
    }
    const ResolvedOverridePolicy overridePolicy = resolve_override_policy(
        !snap.groupMaterial.IsEmpty(),
        snap.groupStrength,
        anyPerInstanceMat,
        snap.hasPerInstanceStrength,
        snap.perInstanceStrength);
    push_unique(snap.groupMaterial, overridePolicy.effectiveStrength);
    if (overridePolicy.usePerInstance) {
      for (const int rawIdx : indices) {
        if (rawIdx >= 0 && static_cast<size_t>(rawIdx) < snap.perInstanceMaterials.size()) {
          push_unique(snap.perInstanceMaterials[rawIdx], overridePolicy.effectiveStrength);
        }
      }
    }

    const SdfPath parentId = snap.parentId.IsEmpty() ?
                                 resolve_parent_path(cur, prim.dataSource) :
                                 snap.parentId;
    if (parentId.IsEmpty() || parentId == cur->GetId()) {
      break;
    }
    curProto = cur->GetId();
    cur = static_cast<HdCyclesInstancer *>(ri.GetInstancer(parentId));
  }
}

void HdCyclesInstancer::ComputeFlattenedInstanceData(const SdfPath &prototypeId,
                                                     const std::vector<GfMatrix4d> &leafTransforms,
                                                     const HdCyclesSession::ShutterConfig &shutter,
                                                     FlattenedInstanceData &outData)
{
  outData = FlattenedInstanceData{};
  std::vector<GfMatrix4d> gfTransforms;
  ComputeFlattenedRecursive(prototypeId,
                            shutter,
                            gfTransforms,
                            outData.numMotionSteps,
                            outData.instanceCount,
                            outData.allMasked,
                            outData.materialOverrides,
                            outData.displayColors,
                            outData.hasReceiverLightSet,
                            outData.receiverLightSet,
                            outData.hasBlockerShadowSet,
                            outData.blockerShadowSet,
                            outData.hasAnyOverrideOrPrimvar);
  if (outData.allMasked || outData.instanceCount == 0) {
    return;
  }

  const uint16_t instSteps = (outData.numMotionSteps > 1) ? outData.numMotionSteps : uint16_t(1);
  const uint16_t leafSteps = (leafTransforms.size() > 1) ?
                                 static_cast<uint16_t>(leafTransforms.size()) :
                                 uint16_t(1);
  const uint16_t finalSteps = std::max(instSteps, leafSteps);
  outData.numMotionSteps = finalSteps;
  outData.transforms.resize(outData.instanceCount * size_t(finalSteps));

  parallel_for(blocked_range<size_t>(0, outData.instanceCount, 4096),
               [&](const blocked_range<size_t> &r) {
                 for (size_t i = r.begin(); i != r.end(); ++i) {
                   for (uint16_t s = 0; s < finalSteps; ++s) {
                     const size_t is = (instSteps > 1) ? s : 0;
                     GfMatrix4d m = gfTransforms[i * size_t(instSteps) + is];
                     if (!leafTransforms.empty()) {
                       m = sample_matrix_at_step(leafTransforms, s) * m;
                     }
                     outData.transforms[i * size_t(finalSteps) + s] = convert_transform(m);
                   }
                 }
               });
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
