/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"

#include <pxr/imaging/hd/renderBuffer.h>

#include <mutex>

HDCYCLES_NAMESPACE_OPEN_SCOPE

class HdCyclesRenderBuffer final : public PXR_NS::HdRenderBuffer {
 public:
  HdCyclesRenderBuffer(const PXR_NS::SdfPath &bprimId);
  ~HdCyclesRenderBuffer() override;

  void Finalize(PXR_NS::HdRenderParam *renderParam) override;

  bool Allocate(const PXR_NS::GfVec3i &dimensions,
                PXR_NS::HdFormat format,
                bool multiSampled) override;

  unsigned int GetWidth() const override
  {
    return _width;
  }

  unsigned int GetHeight() const override
  {
    return _height;
  }

  unsigned int GetDepth() const override
  {
    return 1u;
  }

  PXR_NS::HdFormat GetFormat() const override
  {
    return _format;
  }

  bool IsMultiSampled() const override
  {
    return false;
  }

  void *Map() override;

  void Unmap() override;

  bool IsMapped() const override;

  void Resolve() override;

  bool IsConverged() const override;

  void SetConverged(bool converged);

  bool IsResourceUsed() const;

  PXR_NS::VtValue GetResource(bool multiSampled = false) const override;

  void SetResource(const PXR_NS::VtValue &resource);

  void WritePixels(const float *pixels,
                   const PXR_NS::GfVec2i &offset,
                   const PXR_NS::GfVec2i &dims,
                   const int channels,
                   bool isId = false);

  // Write a source rect bilinear-upscaled at a destination offset (both
  // given in their own coordinate spaces; the destination is clipped to
  // the buffer). Used by the output driver when the render scheduler's
  // resolution divider delivers the film at a fraction of the buffer
  // size: the film is buffer/k, so a film-space tile (offset, size)
  // maps to the buffer-space rect (offset*k, size*k). A partial tile at
  // a nonzero film offset would otherwise land 1:1 at its divided-space
  // offset - a mispositioned strip. Float32 formats upscale bilinearly;
  // Int32 (id AOVs) nearest-neighbor (interpolating ids is meaningless).
  void WriteScaledPixels(const float *pixels,
                         const PXR_NS::GfVec2i &srcDims,
                         const PXR_NS::GfVec2i &dstOffset,
                         const PXR_NS::GfVec2i &dstDims,
                         const int srcChannels);

 private:
  void _Deallocate() override;

  /* The render buffer is written by the Cycles render thread (output
   * driver tile updates, each bracketed by Map()/Unmap()) and resized
   * or freed by the Hydra main thread (Allocate/_Deallocate on AOV
   * resync - a viewport resolution change re-allocates every AOV).
   * Without a lock the main thread can free _data while the render
   * thread writes through the pointer Map() returned (EXC_BAD_ACCESS in
   * WriteScaledPixels, see crash reports 2026-10-02-1758*). Recursive,
   * because update_render_tile nests Map() (its own) around
   * WriteScaledPixels'/WritePixels' internal Map() - every Map() locks
   * and every Unmap() unlocks, so the outermost Unmap releases the
   * storage only after the whole tile write has finished. */
  mutable std::recursive_mutex _dataMutex;

  unsigned int _width = 0u;
  unsigned int _height = 0u;
  PXR_NS::HdFormat _format = PXR_NS::HdFormatInvalid;
  size_t _dataSize = 0;

  std::vector<uint8_t> _data;
  PXR_NS::VtValue _resource;
  mutable std::atomic_bool _resourceUsed = false;

  std::atomic_int _mapped = 0;
  std::atomic_bool _converged = false;
};

HDCYCLES_NAMESPACE_CLOSE_SCOPE
