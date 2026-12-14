/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/output_driver.h"
#include "hydra/render_buffer.h"
#include "hydra/session.h"

#include "session/buffers.h"
#include "session/session.h"

HDCYCLES_NAMESPACE_OPEN_SCOPE

HdCyclesOutputDriver::HdCyclesOutputDriver(HdCyclesSession *renderParam)
    : _renderParam(renderParam)
{
}

void HdCyclesOutputDriver::write_render_tile(const Tile &tile)
{
  update_render_tile(tile);

  // Update convergence state of all render buffers
  for (const HdRenderPassAovBinding &aovBinding : _renderParam->GetAovBindings()) {
    if (auto *const renderBuffer = static_cast<HdCyclesRenderBuffer *>(aovBinding.renderBuffer)) {
      renderBuffer->SetConverged(true);
    }
  }
}

bool HdCyclesOutputDriver::update_render_tile(const Tile &tile)
{
  std::vector<float> pixels;

  // The tile's declared rect (offset, size) is the Session tile manager's
  // window: full-resolution space, matching the AOV buffers. The pixels the
  // pass accessors write, however, follow the render scheduler's
  // resolution divider — the effective buffer params (a fraction of the
  // tile during navigation and the first frames after a reset). Fetching
  // with tile.size (upstream behavior, and patch 0007's divider guess)
  // lays a divided image out with full-res strides: half-width scanlines
  // pair up per row and the frame lands in one corner of the buffer —
  // visible as stray sub-windows at the bottom of the viewport. Instead,
  // fetch at the divided size and upscale into the tile's buffer rect
  // (Atelier patch 0010; the display driver does the equivalent via the
  // same effective params in PathTrace::update_display).
  const CCL_NS::BufferParams &effective =
      _renderParam->session->get_effective_buffer_params();
  const int srcW = effective.window_width > 0 ? effective.window_width : tile.size.x;
  const int srcH = effective.window_height > 0 ? effective.window_height : tile.size.y;
  const bool divided = srcW != tile.size.x || srcH != tile.size.y;

  for (const HdRenderPassAovBinding &aovBinding : _renderParam->GetAovBindings()) {
    if (auto *const renderBuffer = static_cast<HdCyclesRenderBuffer *>(aovBinding.renderBuffer)) {
      if (aovBinding == _renderParam->GetDisplayAovBinding() && renderBuffer->IsResourceUsed()) {
        continue;  // Display AOV binding is already updated by Cycles display driver
      }

      const HdFormat format = renderBuffer->GetFormat();
      if (format == HdFormatInvalid) {
        continue;  // Skip invalid AOV bindings
      }

      const size_t channels = HdGetComponentCount(format);
      // Avoid extra copy by mapping render buffer directly when dimensions/format match the tile
      if (!divided && tile.offset.x == 0 && tile.offset.y == 0
          && tile.size.x == renderBuffer->GetWidth()
          && tile.size.y == renderBuffer->GetHeight()
          && (format >= HdFormatFloat32 && format <= HdFormatFloat32Vec4))
      {
        float *const data = static_cast<float *>(renderBuffer->Map());
        TF_VERIFY(tile.get_pass_pixels(aovBinding.aovName.GetString(), channels, data));
        renderBuffer->Unmap();
      }
      else {
        // Divided frames carry srcW*srcH pixels; a full-res tile the same
        // count its rect describes.
        pixels.resize(channels * size_t(srcW) * srcH);
        if (tile.get_pass_pixels(aovBinding.aovName.GetString(), channels, pixels.data())) {
          if (divided) {
            // Upscale into the tile's full-res rect in the buffer: the
            // divided image spans exactly (offset, size) in buffer space.
            renderBuffer->Map();
            renderBuffer->WriteScaledPixels(
                pixels.data(),
                GfVec2i(srcW, srcH),
                GfVec2i(tile.offset.x, tile.offset.y),
                GfVec2i(tile.size.x, tile.size.y),
                static_cast<int>(channels));
            renderBuffer->Unmap();
          }
          else {
            const bool isId = aovBinding.aovName == HdAovTokens->primId ||
                              aovBinding.aovName == HdAovTokens->elementId ||
                              aovBinding.aovName == HdAovTokens->instanceId;
            renderBuffer->Map();
            renderBuffer->WritePixels(pixels.data(),
                                      GfVec2i(tile.offset.x, tile.offset.y),
                                      GfVec2i(tile.size.x, tile.size.y),
                                      static_cast<int>(channels),
                                      isId);
            renderBuffer->Unmap();
          }
        }
        else {
          // Do not warn on missing elementId, which is a standard AOV but is not implemented
          if (aovBinding.aovName != HdAovTokens->elementId) {
            TF_RUNTIME_ERROR("Could not find pass for AOV '%s'", aovBinding.aovName.GetText());
          }
        }
      }
    }
  }

  _renderParam->IncrementTileWriteSerial();
  return true;
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
