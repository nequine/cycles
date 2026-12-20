/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/instancer.h"
#include "hydra/util.h"

#include "util/tbb.h"

#include <pxr/base/gf/quatd.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/quath.h>
#include <pxr/imaging/hd/instancedBySchema.h>
#include <pxr/imaging/hd/instancerTopologySchema.h>
#include <pxr/imaging/hd/primvarSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/xformSchema.h>

HDCYCLES_NAMESPACE_OPEN_SCOPE

HdCyclesInstancer::HdCyclesInstancer(HdSceneDelegate *delegate, const SdfPath &instancerId)
    : HdInstancer(delegate, instancerId)
{
}

HdCyclesInstancer::~HdCyclesInstancer() = default;

void HdCyclesInstancer::Sync(HdSceneDelegate *sceneDelegate,
                             HdRenderParam * /*renderParam*/,
                             HdDirtyBits *dirtyBits)
{
  _UpdateInstancer(sceneDelegate, dirtyBits);

  if (HdChangeTracker::IsAnyPrimvarDirty(*dirtyBits, GetId())) {
    SyncPrimvars();
  }
}

void HdCyclesInstancer::SyncPrimvars()
{
  HdSceneDelegate *const sceneDelegate = GetDelegate();
  const SdfPath &id = GetId();
  const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
  HdPrimvarsSchema primvars = HdPrimvarsSchema::GetFromParent(prim.dataSource);

  auto read_array_primvar = [&](const TfToken &name, auto &out) {
    using T = std::remove_reference_t<decltype(out)>;
    if (HdPrimvarSchema pv = primvars.GetPrimvar(name)) {
      if (auto valueDs = pv.GetPrimvarValue()) {
        const VtValue v = valueDs->GetValue(0.0f);
        if (v.IsHolding<T>()) {
          out = v.UncheckedGet<T>();
        }
      }
    }
  };

  /* Read into fresh local arrays unlocked so removed primvars do not leave
   * stale state behind and scene-index reads stay out of _stateLock. */
  VtVec3fArray translate;
  VtVec4fArray rotate;
  VtVec3fArray scale;
  VtMatrix4dArray instanceTransform;

  read_array_primvar(HdInstancerTokens->instanceTranslations, translate);
  read_array_primvar(HdInstancerTokens->instanceScales, scale);
  read_array_primvar(HdInstancerTokens->instanceTransforms, instanceTransform);

  /* Accept different array types for quaternions. */
  if (HdPrimvarSchema pv = primvars.GetPrimvar(HdInstancerTokens->instanceRotations)) {
    if (auto valueDs = pv.GetPrimvarValue()) {
      const VtValue v = valueDs->GetValue(0.0f);
      if (v.IsHolding<VtVec4fArray>()) {
        rotate = v.UncheckedGet<VtVec4fArray>();
      }
      else if (v.IsHolding<VtQuatfArray>()) {
        const VtQuatfArray &src = v.UncheckedGet<VtQuatfArray>();
        rotate.reserve(src.size());
        for (const GfQuatf &q : src) {
          const GfVec3f &im = q.GetImaginary();
          rotate.push_back(GfVec4f(q.GetReal(), im[0], im[1], im[2]));
        }
      }
      else if (v.IsHolding<VtQuathArray>()) {
        const VtQuathArray &src = v.UncheckedGet<VtQuathArray>();
        rotate.reserve(src.size());
        for (const GfQuath &q : src) {
          const GfVec3h &im = q.GetImaginary();
          rotate.push_back(GfVec4f(q.GetReal(), im[0], im[1], im[2]));
        }
      }
    }
  }

  /* Atelier patch: hold _stateLock for the atomic swap — unlocked rprim
   * workers may be inside ComputeInstanceTransforms right now. */
  {
    std::lock_guard<std::mutex> lock(_stateLock);
    _translate = std::move(translate);
    _rotate = std::move(rotate);
    _scale = std::move(scale);
    _instanceTransform = std::move(instanceTransform);
  }

  sceneDelegate->GetRenderIndex().GetChangeTracker().MarkInstancerClean(id);
}

VtMatrix4dArray HdCyclesInstancer::ComputeInstanceTransforms(const SdfPath &prototypeId)
{
  HdSceneDelegate *const sceneDelegate = GetDelegate();
  const SdfPath &id = GetId();
  const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);

  HdInstancerTopologySchema topology = HdInstancerTopologySchema::GetFromParent(prim.dataSource);
  const VtIntArray instanceIndices = topology ?
                                         topology.ComputeInstanceIndicesForProto(prototypeId) :
                                         VtIntArray();

  GfMatrix4d instanceTransform(1.0);
  if (auto matrixDs = HdXformSchema::GetFromParent(prim.dataSource).GetMatrix()) {
    instanceTransform = matrixDs->GetTypedValue(0.0f);
  }

  VtMatrix4dArray transforms;

  /* Atelier patch: the member arrays are shared across every prototype
   * sync of this instancer, all running unlocked on USD's parallel
   * workers (W6). Snapshot them under _stateLock (VtArray assignment
   * is a refcounted alias - no copy, and a later SyncPrimvars write
   * replaces the member's storage rather than mutating it, so the
   * snapshot stays valid), then compose UNLOCKED: the compose is a tbb
   * parallel_for, and waiting on it while holding _stateLock deadlocks.
   * The wait lets TBB work-stealing run another prototype's rprim sync
   * on this same thread, which re-enters ComputeInstanceTransforms and
   * tries to take the mutex it already holds - every other worker ends
   * up blocked on the same mutex (the island's shared instancers hang
   * the whole sync; caught in a live sample, threads parked in
   * __psynch_mutexwait under ComputeInstanceTransforms).
   * instanceIndices and the xform are locals, safe to read unlocked. */
  /* The snapshots are read through const references below: the
   * non-const operator[] detaches (allocate + copy) on every element
   * access from inside the parallel compose - concurrently, across
   * workers. */
  VtVec3fArray translateSnapshot;
  VtVec4fArray rotateSnapshot;
  VtVec3fArray scaleSnapshot;
  VtMatrix4dArray instanceTransformsSnapshot;
  {
    std::lock_guard<std::mutex> lock(_stateLock);
    translateSnapshot = _translate;
    rotateSnapshot = _rotate;
    scaleSnapshot = _scale;
    instanceTransformsSnapshot = _instanceTransform;
  }
  const VtVec3fArray &translate = translateSnapshot;
  const VtVec4fArray &rotate = rotateSnapshot;
  const VtVec3fArray &scale = scaleSnapshot;
  const VtMatrix4dArray &instanceTransforms = instanceTransformsSnapshot;

  transforms.resize(instanceIndices.size());

  const int *const indices = instanceIndices.cdata();
  const GfMatrix4d &xform = instanceTransform;

    /* Atelier patch: the per-instance compose is pure math over disjoint
     * array slots — millions of instances on production point instancers —
     * and it used to run serially on the render thread. Parallelize. */
    parallel_for(blocked_range<size_t>(0, instanceIndices.size(), 4096),
                 [&](const blocked_range<size_t> &r) {
                   for (size_t i = r.begin(); i != r.end(); i++) {
                     const int index = indices[i];
                     /* Gf uses row vectors: apply per-instance transforms before the instancer. */
                     GfMatrix4d transform = xform;

                     if (index < translate.size()) {
                       GfMatrix4d translateMat(1);
                       translateMat.SetTranslate(translate[index]);
                       transform = translateMat * transform;
                     }

                     if (index < rotate.size()) {
                       GfMatrix4d rotateMat(1);
                       const GfVec4f &quat = rotate[index];
                       rotateMat.SetRotate(GfQuatd(quat[0], quat[1], quat[2], quat[3]));
                       transform = rotateMat * transform;
                     }

                     if (index < scale.size()) {
                       GfMatrix4d scaleMat(1);
                       scaleMat.SetScale(scale[index]);
                       transform = scaleMat * transform;
                     }

                     if (index < instanceTransforms.size()) {
                       transform = instanceTransforms[index] * transform;
                     }

                     transforms[i] = transform;
                   }
                 });

  /* Recurse into the parent instancer. */
  VtMatrix4dArray resultTransforms;

  HdInstancedBySchema instancedBy = HdInstancedBySchema::GetFromParent(prim.dataSource);
  SdfPath parentId;
  if (auto pathsDs = instancedBy.GetPaths()) {
    const VtArray<SdfPath> parentPaths = pathsDs->GetTypedValue(0.0f);
    if (!parentPaths.empty()) {
      parentId = parentPaths.front();
    }
  }
  if (parentId.IsEmpty()) {
    parentId = GetParentId();
  }

  if (!parentId.IsEmpty() && parentId != id) {
    /* A parent instancer discovered via HdInstancedBySchema may not have been
     * synced yet when GetParentId() was empty or pointed elsewhere. */
    if (parentId != GetParentId()) {
      HdInstancer::_SyncInstancerAndParents(sceneDelegate->GetRenderIndex(), parentId);
    }
    auto *const parentInstancer = static_cast<HdCyclesInstancer *>(
        sceneDelegate->GetRenderIndex().GetInstancer(parentId));
    if (parentInstancer) {
      const VtMatrix4dArray parentTransforms = parentInstancer->ComputeInstanceTransforms(id);
      const size_t parentCount = parentTransforms.size();
      const size_t localCount = transforms.size();
      resultTransforms.resize(parentCount * localCount);
      /* Nested instancing flattens by multiplication; also pure math over
       * disjoint slots (Atelier patch: parallelize). */
      parallel_for(blocked_range<size_t>(0, parentCount * localCount, 4096),
                   [&](const blocked_range<size_t> &r) {
                     for (size_t i = r.begin(); i != r.end(); i++) {
                       resultTransforms[i] =
                           transforms[i % localCount] * parentTransforms[i / localCount];
                     }
                   });
      return resultTransforms;
    }
  }

  return transforms;
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
