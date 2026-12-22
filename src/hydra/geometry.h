/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"
#include "util/param.h"

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/imaging/hd/rprim.h>
#include <pxr/usd/sdf/path.h>

#include <cstdint>
#include <string>
#include <vector>

HDCYCLES_NAMESPACE_OPEN_SCOPE

// Stable, Hydra-independent pass id for a prim: FNV-1a of the prim path,
// reduced to 24 bits (the id travels through a float pass in the kernel;
// above 2^24 it would round) and offset by one so 0 stays "no id". The
// interactive viewport computes the same value from a selected prim's path
// and outlines the prim through the primId AOV — Hydra's internal prim
// ids would force a lookup instead.
inline int HdCyclesPassIdFromPath(const PXR_NS::SdfPath &path)
{
  const std::string text = path.GetText();
  uint32_t hash = 2166136261u;
  for (char c : text) {
    hash ^= uint8_t(c);
    hash *= 16777619u;
  }
  return int((hash & 0x7FFFFFu) + 1u);
}

template<typename Base, typename CyclesBase> class HdCyclesGeometry : public Base {
 public:
  HdCyclesGeometry(const PXR_NS::SdfPath &rprimId);

  void Sync(PXR_NS::HdSceneDelegate *sceneDelegate,
            PXR_NS::HdRenderParam *renderParam,
            PXR_NS::HdDirtyBits *dirtyBits,
            const PXR_NS::TfToken &reprToken) override;

  PXR_NS::HdDirtyBits GetInitialDirtyBitsMask() const override;

  void Finalize(PXR_NS::HdRenderParam *renderParam) override;

 protected:
  void _InitRepr(const PXR_NS::TfToken &reprToken, PXR_NS::HdDirtyBits *dirtyBits) override;

  PXR_NS::HdDirtyBits _PropagateDirtyBits(PXR_NS::HdDirtyBits bits) const override;

  /* W6 gather/commit split (docs/performance-plan.md): USD runs per-prim
   * Sync in parallel over its worker pool; the scene-index reads that
   * used to run under the scene mutex run here instead (no lock), and
   * Populate — the commit — keeps the Cycles-state writes under the
   * mutex the Sync caller holds. Default: nothing to gather. */
  virtual void Gather(PXR_NS::HdSceneDelegate *sceneDelegate,
                      PXR_NS::HdDirtyBits dirtyBits)
  {
    (void) sceneDelegate;
    (void) dirtyBits;
  }

  /* Phase-1 hook (under SceneLock, after InitializeLocked and DirtyMaterialId,
   * before instance packing checks): update geometry shader bindings (e.g.
   * geomSubsets) safely under SceneLock so Shader::ref_count is never mutated
   * unlocked. */
  virtual void PopulateShadersLocked(PXR_NS::HdSceneDelegate *sceneDelegate,
                                     PXR_NS::HdDirtyBits dirtyBits,
                                     CCL_NS::Scene *scene)
  {
    (void) sceneDelegate;
    (void) dirtyBits;
    (void) scene;
  }

  virtual void Populate(PXR_NS::HdSceneDelegate *sceneDelegate,
                        HdCyclesSession *session,
                        PXR_NS::HdDirtyBits dirtyBits,
                        bool &rebuild) = 0;

  /* Phase-3 hook (under SceneLock, before geometry/object tag_update): run
   * post-populate work that touches shared Scene state (e.g. volume grid
   * merging via image_manager, attribute-only tangent update + tag_update). */
  virtual void PopulatePostLocked(CCL_NS::Scene *scene)
  {
    (void) scene;
  }

  void SetDisplayColor(const PXR_NS::GfVec3f &color);

  CyclesBase *_geom = nullptr;
  std::vector<CCL_NS::Object *> _instances;

 private:
  /* W6: node creation runs inside the caller's scene lock (Sync's commit
   * section) — the string interning and the id hash are gathered
   * unlocked and passed in, so the critical section is only the node
   * creation itself. */
  void InitializeLocked(PXR_NS::HdRenderParam *renderParam,
                        const ustring &name,
                        uint randomId);

  void InitializeInstance(const int index, const uint randomId);

  PXR_NS::GfMatrix4d _geomTransform;
  std::vector<PXR_NS::GfMatrix4d> _geomTransformSamples;
  uint64_t _lastMotionRevision = 0;
  bool _hasExplicitMaterialBinding = true;
  bool _motionRegistered = false;
  PXR_NS::SdfPath _attachedInstancerId;
  CCL_NS::InstanceGroup *_attachedGroup = nullptr;
  std::vector<CCL_NS::Geometry *> _fallbackOverrideGeoms;
  PXR_NS::GfVec3f _displayColor = PXR_NS::GfVec3f(0.8f);
};

HDCYCLES_NAMESPACE_CLOSE_SCOPE
