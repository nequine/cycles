/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/render_pass.h"
#include "hydra/camera.h"
#include "hydra/output_driver.h"
#include "hydra/render_buffer.h"
#include "hydra/render_delegate.h"
#include "hydra/session.h"

#ifdef WITH_HYDRA_DISPLAY_DRIVER
#  include "hydra/display_driver.h"
#endif

#include "scene/camera.h"
#include "scene/integrator.h"
#include "scene/scene.h"

#include "session/session.h"

#include <pxr/imaging/hd/renderPassState.h>

#include <atomic>

HDCYCLES_NAMESPACE_OPEN_SCOPE

namespace {

/* The two reset paths, counted (patch 0036's gate). Relaxed ordering: the
 * counters are read for attribution, never to order anything. */
std::atomic<unsigned int> g_camera_only_resets{0};
std::atomic<unsigned int> g_full_resets{0};

bool HasFatalSessionError(const Session *session)
{
  return session &&
         (session->progress.get_error() || (session->device && session->device->have_error()));
}

}  // namespace

void GetResetCounts(unsigned int &camera_only, unsigned int &full)
{
  camera_only = g_camera_only_resets.load(std::memory_order_relaxed);
  full = g_full_resets.load(std::memory_order_relaxed);
}

HdCyclesRenderPass::HdCyclesRenderPass(HdRenderIndex *index,
                                       const HdRprimCollection &collection,
                                       HdCyclesSession *renderParam)
    : HdRenderPass(index, collection), _renderParam(renderParam)
{
  Session *const session = _renderParam->session;
  // Reset cancel state so session thread can continue rendering
  session->progress.reset();

  session->set_output_driver(make_unique<HdCyclesOutputDriver>(renderParam));

  const auto *const renderDelegate = static_cast<const HdCyclesDelegate *>(
      GetRenderIndex()->GetRenderDelegate());
  if (renderDelegate->IsDisplaySupported()) {
#ifdef WITH_HYDRA_DISPLAY_DRIVER
    session->set_display_driver(
        make_unique<HdCyclesDisplayDriver>(renderParam, renderDelegate->GetHgi()));
#endif
  }
}

HdCyclesRenderPass::~HdCyclesRenderPass()
{
  Session *const session = _renderParam->session;
  session->cancel(true);
}

bool HdCyclesRenderPass::IsConverged() const
{
  if (HasFatalSessionError(_renderParam->session)) {
    return true;
  }

  for (const HdRenderPassAovBinding &aovBinding : _renderParam->GetAovBindings()) {
    if (aovBinding.renderBuffer && !aovBinding.renderBuffer->IsConverged()) {
      return false;
    }
  }

  return true;
}

void HdCyclesRenderPass::ResetConverged()
{
  for (const HdRenderPassAovBinding &aovBinding : _renderParam->GetAovBindings()) {
    if (auto *const renderBuffer = static_cast<HdCyclesRenderBuffer *>(aovBinding.renderBuffer)) {
      renderBuffer->SetConverged(false);
    }
  }
}

void HdCyclesRenderPass::_Execute(const HdRenderPassStateSharedPtr &renderPassState,
                                  const TfTokenVector & /*renderTags*/)
{
  Scene *const scene = _renderParam->session->scene.get();
  Session *const session = _renderParam->session;

  if (HasFatalSessionError(session)) {
    for (const HdRenderPassAovBinding &aovBinding : _renderParam->GetAovBindings()) {
      if (auto *const renderBuffer =
              static_cast<HdCyclesRenderBuffer *>(aovBinding.renderBuffer))
      {
        renderBuffer->SetConverged(true);
      }
    }
    if (renderPassState) {
      for (const HdRenderPassAovBinding &aovBinding : renderPassState->GetAovBindings()) {
        if (auto *const renderBuffer =
                dynamic_cast<HdCyclesRenderBuffer *>(aovBinding.renderBuffer))
        {
          renderBuffer->SetConverged(true);
        }
      }
    }
    return;
  }

  if (session->progress.get_cancel()) {
    return;  // Something went wrong and cannot continue without recreating the session
  }

  /* Avoid acquiring scene->mutex during Scene::device_update()'s load_kernels()
   * unlock window, which would otherwise look like an idle scene and fire a
   * spurious session->reset(). */
  if (scene->is_loading_kernels()) {
    session->draw();
    return;
  }

  if (scene->mutex.try_lock()) {
    if (scene->is_loading_kernels()) {
      scene->mutex.unlock();
      session->draw();
      return;
    }
    auto *const renderDelegate = static_cast<HdCyclesDelegate *>(
        GetRenderIndex()->GetRenderDelegate());

    const unsigned int settingsVersion = renderDelegate->GetRenderSettingsVersion();

    // Update requested AOV bindings
    const HdRenderPassAovBindingVector &aovBindings = renderPassState->GetAovBindings();
    if (_renderParam->GetAovBindings() != aovBindings ||
        // Need to resync passes when denoising is enabled or disabled to update the pass mode
        (settingsVersion != _lastSettingsVersion && scene->integrator->use_denoise_is_modified()))
    {
      _renderParam->SyncAovBindings(aovBindings);

      if (renderDelegate->IsDisplaySupported()) {
        // Update display pass to the first requested color AOV
        const HdRenderPassAovBinding displayAovBinding = !aovBindings.empty() ?
                                                             aovBindings.front() :
                                                             HdRenderPassAovBinding();
        if (displayAovBinding.aovName == HdAovTokens->color && displayAovBinding.renderBuffer) {
          _renderParam->SetDisplayAovBinding(displayAovBinding);
        }
        else {
          _renderParam->SetDisplayAovBinding(HdRenderPassAovBinding());
        }
      }
    }

    // Update camera dimensions to the viewport size
    CameraUtilFraming framing = renderPassState->GetFraming();
    if (!framing.IsValid()) {
      const GfVec4f vp = renderPassState->GetViewport();
      framing = CameraUtilFraming(GfRect2i(GfVec2i(0), int(vp[2]), int(vp[3])));
    }

    const bool size_changed =
        scene->camera->get_full_width() != framing.dataWindow.GetWidth() ||
        scene->camera->get_full_height() != framing.dataWindow.GetHeight();
    scene->camera->set_full_width(framing.dataWindow.GetWidth());
    scene->camera->set_full_height(framing.dataWindow.GetHeight());

    if (const auto *const camera = static_cast<const HdCyclesCamera *>(
            renderPassState->GetCamera()))
    {
      camera->ApplyCameraSettings(_renderParam, scene->camera);
    }
    else {
      HdCyclesCamera::ApplyCameraSettings(_renderParam,
                                          renderPassState->GetWorldToViewMatrix(),
                                          renderPassState->GetProjectionMatrix(),
                                          renderPassState->GetClipPlanes(),
                                          scene->camera);
    }

    // Reset session if the session, scene, camera or AOV bindings changed.
    // Atelier patch 0036: a camera-only move (nothing else in the scene
    // modified, the settings version steady) pays the cheap path: the
    // accumulation restart with the SAME params and buffers, minus
    // Scene::reset()'s UPDATE_ALL tag storm and the device_update walk
    // it triggers (the walk beside a scene nothing dirtied is the
    // navigation floor, docs/viewport-interactivity.md finding 3). The
    // gate is Scene::need_camera_only_reset(): every manager plus the
    // film unmodified, the camera modified — the camera alone is the
    // cause, and the cheap path is exactly right. The light manager is
    // the one exclusion: the viewport light rides the camera, so a
    // navigation dirties it by design, and its own tag_update already
    // schedules the device update. Motion blur (an integrator
    // modification) lands inside need_data_update(), so it keeps the
    // full path. No real work hides behind the camera-only gate: it is
    // need_reset()'s definition split, not a new rule.
    //
    // The gate must NOT be spelled `!need_update() && camera->is_modified()`:
    // need_update() is need_reset() || film->is_modified(), and need_reset()
    // defaults check_camera to true, so need_update() is true exactly when
    // the camera is modified — that spelling is unsatisfiable. It shipped
    // that way and the cheap path was dead code from the day it landed:
    // every camera move paid the full walk (measured 2026-11-19 on the
    // island: a camera publish re-synced 17,376 shaders / 120,320 objects
    // / 119,419 meshes and rebuilt the EMBREE layout and the light tree,
    // then the next sample took 33.5 s against 2.7-5.7 s before the move).
    // The kernel camera
    // (ApplyCameraSettings authored it above, under the scene lock)
    // reaches the device through the session thread's scene update —
    // the Scene::update_camera_resolution route (the in-tree precedent
    // for a camera-only device push), the render-pass thread never
    // touches dscene.
    const bool camera_only = !size_changed &&
                             scene->need_camera_only_reset() &&
                             settingsVersion == _lastSettingsVersion;
    if (camera_only) {
      g_camera_only_resets.fetch_add(1, std::memory_order_relaxed);
      // The frames after this publish restart accumulation; a buffer
      // left "converged" stops the Hydra client from drawing the
      // refinement.
      ResetConverged();
      // The camera's socket flags (matrix, viewplane, ...) are already
      // dirty (ApplyCameraSettings, above). Tag the flags
      // (need_flags_update) so the session thread's scene update runs
      // the device_update_volume pass (the is_inside_volume flag —
      // camera rays into a volume) — the camera-only device push,
      // Scene::update_camera_resolution is the in-tree precedent; the
      // render-pass thread never touches dscene.
      scene->camera->tag_modified();
      session->reset_camera();
    }
    else if (scene->need_reset() || settingsVersion != _lastSettingsVersion || size_changed) {
      g_full_resets.fetch_add(1, std::memory_order_relaxed);
      _lastSettingsVersion = settingsVersion;

      // Reset convergence state of all render buffers
      ResetConverged();
      if (scene->camera->is_modified()) {
        scene->camera->tag_modified();
      }

      BufferParams buffer_params;
      buffer_params.full_x = static_cast<int>(framing.displayWindow.GetMin()[0]);
      buffer_params.full_y = static_cast<int>(framing.displayWindow.GetMin()[1]);
      buffer_params.full_width = static_cast<int>(framing.displayWindow.GetSize()[0]);
      buffer_params.full_height = static_cast<int>(framing.displayWindow.GetSize()[1]);

      buffer_params.window_x = framing.dataWindow.GetMinX() - buffer_params.full_x;
      buffer_params.window_y = framing.dataWindow.GetMinY() - buffer_params.full_y;
      buffer_params.window_width = framing.dataWindow.GetWidth();
      buffer_params.window_height = framing.dataWindow.GetHeight();

      buffer_params.width = buffer_params.window_width;
      buffer_params.height = buffer_params.window_height;

      session->reset(session->params, buffer_params);
    }

    scene->mutex.unlock();

    // Start Cycles render thread if not already running
    session->start();
  }

  session->draw();
}

void HdCyclesRenderPass::_MarkCollectionDirty() {}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
