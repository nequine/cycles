/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"

#include <pxr/imaging/hd/renderPass.h>

HDCYCLES_NAMESPACE_OPEN_SCOPE

/* Atelier patch 0036: which reset path a render pass took, counted since
 * process start. The camera-only path is invisible in the output — a
 * converged frame lands either way — so the gate that pins it counts the
 * resets instead of looking at the image. Before the gate was fixed the
 * camera-only count stayed at zero for every camera move, which is what
 * makes this able to fail. */
void GetResetCounts(unsigned int &camera_only, unsigned int &full);

class HdCyclesRenderPass final : public PXR_NS::HdRenderPass {
 public:
  HdCyclesRenderPass(PXR_NS::HdRenderIndex *index,
                     const PXR_NS::HdRprimCollection &collection,
                     HdCyclesSession *renderParam);
  ~HdCyclesRenderPass() override;

  bool IsConverged() const override;

 private:
  void ResetConverged();

  void _Execute(const PXR_NS::HdRenderPassStateSharedPtr &renderPassState,
                const PXR_NS::TfTokenVector &renderTags) override;

  void _MarkCollectionDirty() override;

  HdCyclesSession *_renderParam;
  unsigned int _lastSettingsVersion = 0;
};

HDCYCLES_NAMESPACE_CLOSE_SCOPE
