/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"

#include <pxr/base/gf/vec3f.h>
#include <pxr/imaging/hd/rprim.h>

#include <cstdint>
#include <string>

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

  virtual void Populate(PXR_NS::HdSceneDelegate *sceneDelegate,
                        PXR_NS::HdDirtyBits dirtyBits,
                        bool &rebuild) = 0;

  void SetDisplayColor(const PXR_NS::GfVec3f &color);

  CyclesBase *_geom = nullptr;
  std::vector<CCL_NS::Object *> _instances;

 private:
  void Initialize(PXR_NS::HdRenderParam *renderParam);

  void InitializeInstance(const int index);

  PXR_NS::GfMatrix4d _geomTransform;
  PXR_NS::GfVec3f _displayColor = PXR_NS::GfVec3f(0.8f);
};

HDCYCLES_NAMESPACE_CLOSE_SCOPE
