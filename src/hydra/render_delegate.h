/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"

#include <pxr/base/vt/dictionary.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hgi/hgi.h>

#include <atomic>

HDCYCLES_NAMESPACE_OPEN_SCOPE

// clang-format off
/* stageMetersPerUnit and stageUpAxis are not part of the USD standard and are set by 
 * Cycles standalone app when loading USD files. */
#define HD_CYCLES_RENDER_SETTINGS_TOKENS \
    (stageMetersPerUnit) \
    (stageUpAxis) \
    ((device, "cycles:device")) \
    ((threads, "cycles:threads")) \
    ((interactive, "cycles:interactive")) \
    ((navigating, "cycles:navigating")) \
    ((timeLimit, "cycles:time_limit")) \
    ((samples, "cycles:samples")) \
    ((sampleOffset, "cycles:sample_offset")) \
    ((useTextureCache, "cycles:use_texture_cache")) \
    ((autoTextureCache, "cycles:auto_texture_cache")) \
    ((textureCachePath, "cycles:texture_cache_path")) \
    ((textureLimit, "cycles:texture_limit")) \
    ((motionBlur, "cycles:motion_blur")) \
    ((shutterOpen, "cycles:shutter_open")) \
    ((shutterClose, "cycles:shutter_close")) \
    ((motionSteps, "cycles:motion_steps"))
// clang-format on

TF_DECLARE_PUBLIC_TOKENS(HdCyclesRenderSettingsTokens, HD_CYCLES_RENDER_SETTINGS_TOKENS);

class HdCyclesDelegate final : public PXR_NS::HdRenderDelegate {
 public:
  HdCyclesDelegate(const PXR_NS::HdRenderSettingsMap &settingsMap,
                   CCL_NS::Session *session_ = nullptr,
                   const bool keep_nodes = false);
  ~HdCyclesDelegate() override;

  void SetDrivers(const PXR_NS::HdDriverVector &drivers) override;

  bool IsDisplaySupported() const;

  PXR_NS::Hgi *GetHgi() const
  {
    return _hgi;
  }

  const PXR_NS::TfTokenVector &GetSupportedRprimTypes() const override;
  const PXR_NS::TfTokenVector &GetSupportedSprimTypes() const override;
  const PXR_NS::TfTokenVector &GetSupportedBprimTypes() const override;

  PXR_NS::HdRenderParam *GetRenderParam() const override;

  PXR_NS::HdResourceRegistrySharedPtr GetResourceRegistry() const override;

  PXR_NS::HdRenderSettingDescriptorList GetRenderSettingDescriptors() const override;

  bool IsPauseSupported() const override;

  bool IsPaused() const override;

  bool Pause() override;
  bool Resume() override;

  bool IsStopSupported() const override;
  bool IsStopped() const override;
  bool Stop(bool blocking = true) override;
  bool Restart() override;

  PXR_NS::HdRenderPassSharedPtr CreateRenderPass(
      PXR_NS::HdRenderIndex *index, const PXR_NS::HdRprimCollection &collection) override;

  PXR_NS::HdInstancer *CreateInstancer(PXR_NS::HdSceneDelegate *delegate,
                                       const PXR_NS::SdfPath &id) override;
  void DestroyInstancer(PXR_NS::HdInstancer *instancer) override;

  PXR_NS::HdRprim *CreateRprim(const PXR_NS::TfToken &typeId,
                               const PXR_NS::SdfPath &rprimId) override;
  void DestroyRprim(PXR_NS::HdRprim *rPrim) override;

  PXR_NS::HdSprim *CreateSprim(const PXR_NS::TfToken &typeId,
                               const PXR_NS::SdfPath &sprimId) override;
  PXR_NS::HdSprim *CreateFallbackSprim(const PXR_NS::TfToken &typeId) override;
  void DestroySprim(PXR_NS::HdSprim *sPrim) override;

  PXR_NS::HdBprim *CreateBprim(const PXR_NS::TfToken &typeId,
                               const PXR_NS::SdfPath &bprimId) override;
  PXR_NS::HdBprim *CreateFallbackBprim(const PXR_NS::TfToken &typeId) override;
  void DestroyBprim(PXR_NS::HdBprim *bPrim) override;

  void CommitResources(PXR_NS::HdChangeTracker *tracker) override;

  PXR_NS::TfToken GetMaterialBindingPurpose() const override;

  PXR_NS::TfTokenVector GetMaterialRenderContexts() const override;

  PXR_NS::VtDictionary GetRenderStats() const override;

  PXR_NS::HdAovDescriptor GetDefaultAovDescriptor(const PXR_NS::TfToken &name) const override;

  void SetRenderSetting(const PXR_NS::TfToken &key, const PXR_NS::VtValue &value) override;

  PXR_NS::VtValue GetRenderSetting(const PXR_NS::TfToken &key) const override;

  // Bumped by every SetRenderSetting that changes what the render should
  // look like (the sample budget, the sample offset, an integrator
  // socket). The render pass compares it against the version it last
  // reset for: a change means the accumulation must restart, and — patch
  // 0036 — it also disqualifies the camera-only reset path, because a
  // settings change is not a camera move. Atomic because the settings
  // arrive on the render thread (the renderSettings observer in Update())
  // and the pass reads it on the render-pass thread.
  unsigned int GetRenderSettingsVersion() const
  {
    return _settingsVersion.load(std::memory_order_relaxed);
  }

  // Hydra 2.0: renderer controls published as a renderSettings prim in the
  // scene index (namespaced cycles:* settings; e.g. an interactive viewport
  // prim that never lives on the USD stage). SetTerminalSceneIndex registers
  // an observer on the terminal scene index; Update() (start of SyncAll)
  // resolves the active render settings prim and applies changed settings
  // through the existing SetRenderSetting path.
  void SetTerminalSceneIndex(
      const PXR_NS::HdSceneIndexBaseRefPtr &terminalSceneIndex) override;

  void Update() override;

  PXR_NS::TfTokenVector GetRenderSettingsNamespaces() const override;

 private:
  class _RenderSettingsObserver;

  PXR_NS::Hgi *_hgi = nullptr;
  std::unique_ptr<HdCyclesSession> _renderParam;
  bool _paused = false;
  bool _stopped = false;
  bool _navigating = false;

  PXR_NS::HdSceneIndexBaseRefPtr _terminalSceneIndex;
  std::unique_ptr<_RenderSettingsObserver> _renderSettingsObserver;
  PXR_NS::VtDictionary _appliedRenderSettings;
  std::atomic<bool> _renderSettingsDirty{false};
  std::atomic<unsigned int> _settingsVersion{0};
};

HDCYCLES_NAMESPACE_CLOSE_SCOPE
