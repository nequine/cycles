/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/render_buffer.h"
#include "hydra/session.h"
#include "util/half.h"

#include <pxr/base/gf/vec3i.h>
#include <pxr/base/gf/vec4f.h>

HDCYCLES_NAMESPACE_OPEN_SCOPE

HdCyclesRenderBuffer::HdCyclesRenderBuffer(const SdfPath &bprimId) : HdRenderBuffer(bprimId) {}

HdCyclesRenderBuffer::~HdCyclesRenderBuffer() = default;

void HdCyclesRenderBuffer::Finalize(HdRenderParam *renderParam)
{
  // Remove this render buffer from AOV bindings
  // This ensures that 'OutputDriver' does not attempt to write to it anymore
  static_cast<HdCyclesSession *>(renderParam)->RemoveAovBinding(this);

  HdRenderBuffer::Finalize(renderParam);
}

bool HdCyclesRenderBuffer::Allocate(const GfVec3i &dimensions,
                                    HdFormat format,
                                    bool /*multiSampled*/)
{
  std::lock_guard<std::recursive_mutex> lock(_dataMutex);

  if (dimensions[2] != 1) {
    TF_RUNTIME_ERROR("HdCyclesRenderBuffer::Allocate called with dimensions that are not 2D.");
    return false;
  }

  const unsigned int newWidth = dimensions[0];
  const unsigned int newHeight = dimensions[1];
  const size_t newSize = size_t(newWidth) * newHeight * HdDataSizeOfFormat(format);
  if (_width == newWidth && _height == newHeight && _format == format && _dataSize == newSize) {
    return true;
  }

  if (IsMapped()) {
    TF_RUNTIME_ERROR("HdCyclesRenderBuffer::Allocate called while buffer is mapped.");
    return false;
  }

  _width = newWidth;
  _height = newHeight;
  _format = format;
  _dataSize = newSize;
  _data.assign(_dataSize, 0);
  _resourceUsed = false;

  return true;
}

void HdCyclesRenderBuffer::_Deallocate()
{
  std::lock_guard<std::recursive_mutex> lock(_dataMutex);

  _width = 0u;
  _height = 0u;
  _format = HdFormatInvalid;

  _data.clear();
  _data.shrink_to_fit();
  _dataSize = 0;

  _resource = VtValue();
}

void *HdCyclesRenderBuffer::Map()
{
  // Mapping is not implemented when a resource is set
  if (!_resource.IsEmpty()) {
    return nullptr;
  }

  // Paired with Unmap()'s unlock: the storage stays locked (recursively
  // for nested Map()s) until the outermost Unmap, so Allocate/_Deallocate
  // on the main thread cannot free or resize _data mid-write.
  _dataMutex.lock();

  if (_data.size() != _dataSize) {
    _data.resize(_dataSize);
  }

  ++_mapped;

  return _data.data();
}

void HdCyclesRenderBuffer::Unmap()
{
  --_mapped;

  _dataMutex.unlock();
}

bool HdCyclesRenderBuffer::IsMapped() const
{
  return _mapped != 0;
}

void HdCyclesRenderBuffer::Resolve() {}

bool HdCyclesRenderBuffer::IsConverged() const
{
  return _converged;
}

void HdCyclesRenderBuffer::SetConverged(bool converged)
{
  _converged = converged;
}

bool HdCyclesRenderBuffer::IsResourceUsed() const
{
  return _resourceUsed;
}

VtValue HdCyclesRenderBuffer::GetResource(bool multiSampled) const
{
  TF_UNUSED(multiSampled);

  _resourceUsed = true;

  return _resource;
}

void HdCyclesRenderBuffer::SetResource(const VtValue &resource)
{
  _resource = resource;
}

namespace {

struct SimpleConversion {
  static float convert(const float value)
  {
    return value;
  }
};
struct IdConversion {
  static int32_t convert(const float value)
  {
    return static_cast<int32_t>(value) - 1;
  }
};
struct UInt8Conversion {
  static uint8_t convert(const float value)
  {
    return static_cast<uint8_t>(value * 255.f);
  }
};
struct SInt8Conversion {
  static int8_t convert(const float value)
  {
    return static_cast<int8_t>(value * 127.f);
  }
};
struct HalfConversion {
  static half convert(const float value)
  {
    return float_to_half_image(value);
  }
};

template<typename SrcT, typename DstT, typename Convertor = SimpleConversion>
void writePixels(const SrcT *srcPtr,
                 const GfVec2i &srcSize,
                 const int srcChannelCount,
                 DstT *dstPtr,
                 const GfVec2i &dstSize,
                 const int dstChannelCount,
                 const Convertor &convertor = {})
{
  const auto writeSize = GfVec2i(GfMin(srcSize[0], dstSize[0]), GfMin(srcSize[1], dstSize[1]));
  const auto writeChannelCount = GfMin(srcChannelCount, dstChannelCount);

  for (int y = 0; y < writeSize[1]; ++y) {
    for (int x = 0; x < writeSize[0]; ++x) {
      for (int c = 0; c < writeChannelCount; ++c) {
        dstPtr[x * dstChannelCount + c] = convertor.convert(srcPtr[x * srcChannelCount + c]);
      }
    }
    srcPtr += srcSize[0] * srcChannelCount;
    dstPtr += dstSize[0] * dstChannelCount;
  }
}

}  // namespace

void HdCyclesRenderBuffer::WritePixels(const float *srcPixels,
                                       const PXR_NS::GfVec2i &srcOffset,
                                       const GfVec2i &srcDims,
                                       const int srcChannels,
                                       bool isId)
{
  uint8_t *dstPixels = _data.data();

  const size_t formatSize = HdDataSizeOfFormat(_format);
  dstPixels += srcOffset[1] * (formatSize * _width) + srcOffset[0] * formatSize;

  switch (_format) {
    case HdFormatUNorm8:
    case HdFormatUNorm8Vec2:
    case HdFormatUNorm8Vec3:
    case HdFormatUNorm8Vec4:
      writePixels(srcPixels,
                  srcDims,
                  srcChannels,
                  dstPixels,
                  GfVec2i(_width, _height),
                  1 + (_format - HdFormatUNorm8),
                  UInt8Conversion());
      break;

    case HdFormatSNorm8:
    case HdFormatSNorm8Vec2:
    case HdFormatSNorm8Vec3:
    case HdFormatSNorm8Vec4:
      writePixels(srcPixels,
                  srcDims,
                  srcChannels,
                  dstPixels,
                  GfVec2i(_width, _height),
                  1 + (_format - HdFormatSNorm8),
                  SInt8Conversion());
      break;

    case HdFormatFloat16:
    case HdFormatFloat16Vec2:
    case HdFormatFloat16Vec3:
    case HdFormatFloat16Vec4:
      writePixels(srcPixels,
                  srcDims,
                  srcChannels,
                  reinterpret_cast<half *>(dstPixels),
                  GfVec2i(_width, _height),
                  1 + (_format - HdFormatFloat16),
                  HalfConversion());
      break;

    case HdFormatFloat32:
    case HdFormatFloat32Vec2:
    case HdFormatFloat32Vec3:
    case HdFormatFloat32Vec4:
      writePixels(srcPixels,
                  srcDims,
                  srcChannels,
                  reinterpret_cast<float *>(dstPixels),
                  GfVec2i(_width, _height),
                  1 + (_format - HdFormatFloat32));
      break;

    case HdFormatInt32:
      // Special case for ID AOVs (see 'HdCyclesMesh::Sync')
      if (isId) {
        writePixels(srcPixels,
                    srcDims,
                    srcChannels,
                    reinterpret_cast<int *>(dstPixels),
                    GfVec2i(_width, _height),
                    1,
                    IdConversion());
      }
      else {
        writePixels(srcPixels,
                    srcDims,
                    srcChannels,
                    reinterpret_cast<int *>(dstPixels),
                    GfVec2i(_width, _height),
                    1);
      }
      break;
    case HdFormatInt32Vec2:
    case HdFormatInt32Vec3:
    case HdFormatInt32Vec4:
      writePixels(srcPixels,
                  srcDims,
                  srcChannels,
                  reinterpret_cast<int *>(dstPixels),
                  GfVec2i(_width, _height),
                  1 + (_format - HdFormatInt32));
      break;

    default:
      TF_RUNTIME_ERROR("HdCyclesRenderBuffer::WritePixels called with unsupported format.");
      break;
  }
}

void HdCyclesRenderBuffer::WriteScaledPixels(const float *srcPixels,
                                             const GfVec2i &srcDims,
                                             const GfVec2i &dstOffset,
                                             const GfVec2i &dstDims,
                                             const int srcChannels)
{
  if (srcDims[0] <= 0 || srcDims[1] <= 0 || dstDims[0] <= 0
      || dstDims[1] <= 0) {
    return;
  }

  // Destination rect clipped to the buffer (a k-scaled film-space rect
  // can overrun by rounding at the film edge). The source is tile-local
  // data: (0,0)-(srcDims).
  const int dstX0 = std::max(0, dstOffset[0]);
  const int dstY0 = std::max(0, dstOffset[1]);
  const int dstX1 = std::min(int(_width), dstOffset[0] + dstDims[0]);
  const int dstY1 = std::min(int(_height), dstOffset[1] + dstDims[1]);
  if (dstX0 >= dstX1 || dstY0 >= dstY1) {
    return;
  }

  const float scaleX = static_cast<float>(srcDims[0])
      / static_cast<float>(dstDims[0]);
  const float scaleY = static_cast<float>(srcDims[1])
      / static_cast<float>(dstDims[1]);

  if (_format == HdFormatInt32) {
    // ID AOVs (primId): nearest-neighbor — interpolating ids is
    // meaningless; each destination pixel takes its nearest source id.
    // The -1 matches IdConversion (the buffer stores pass_id - 1, the
    // Hydra primId convention the 1:1 path applies).
    int *const dstPixels = static_cast<int *>(Map());
    for (int y = dstY0; y < dstY1; ++y) {
      const int sy = std::min(
          srcDims[1] - 1, static_cast<int>(
              static_cast<float>(y - dstOffset[1]) * scaleY));
      for (int x = dstX0; x < dstX1; ++x) {
        const int sx = std::min(
            srcDims[0] - 1, static_cast<int>(
                static_cast<float>(x - dstOffset[0]) * scaleX));
        dstPixels[size_t(y) * _width + x] =
            static_cast<int>(srcPixels[size_t(sy) * srcDims[0] + sx]) - 1;
      }
    }
    Unmap();
    return;
  }

  if (_format < HdFormatFloat32 || _format > HdFormatFloat32Vec4) {
    // Only the float formats the AOV pipeline allocates; anything else is
    // left to the caller's plain WritePixels path.
    return;
  }

  const int dstChannels = 1 + (_format - HdFormatFloat32);
  const int channels = std::min(srcChannels, dstChannels);
  float *const dstPixels = static_cast<float *>(Map());

  for (int y = dstY0; y < dstY1; ++y) {
    const float v = (static_cast<float>(y - dstOffset[1]) + 0.5f) * scaleY
        - 0.5f;
    const int y0 = std::max(0, static_cast<int>(std::floor(v)));
    const int y1 = std::min(srcDims[1] - 1, y0 + 1);
    const float ty = std::min(1.0f, std::max(0.0f, v - static_cast<float>(y0)));
    for (int x = dstX0; x < dstX1; ++x) {
      const float u = (static_cast<float>(x - dstOffset[0]) + 0.5f) * scaleX
          - 0.5f;
      const int x0 = std::max(0, static_cast<int>(std::floor(u)));
      const int x1 = std::min(srcDims[0] - 1, x0 + 1);
      const float tx = std::min(1.0f, std::max(0.0f, u - static_cast<float>(x0)));
      // At the source's right edge x1 clamps to x0 and the "next" sample is
      // the same pixel: advancing unconditionally (patch 0010) read one row
      // past the end of the source buffer at (srcW-1, srcH-1) - a SIGSEGV
      // whenever the caller's pixels allocation ends page-exact (large
      // allocations, mmap'd), and a garbage sample otherwise. The advance
      // follows the clamp instead; when x1 == x0 the interpolation
      // collapses to the base sample regardless of tx.
      const int xAdvance = (x1 - x0) * srcChannels;
      const float *srcRow0 =
          srcPixels + (size_t(y0) * srcDims[0] + x0) * srcChannels;
      const float *srcRow1 =
          srcPixels + (size_t(y1) * srcDims[0] + x0) * srcChannels;
      const float *srcNext0 = srcRow0 + xAdvance;
      const float *srcNext1 = srcRow1 + xAdvance;
      float *const dst = dstPixels + (size_t(y) * _width + x) * dstChannels;
      for (int c = 0; c < channels; ++c) {
        const float a = srcRow0[c] + (srcNext0[c] - srcRow0[c]) * tx;
        const float b = srcRow1[c] + (srcNext1[c] - srcRow1[c]) * tx;
        dst[c] = a + (b - a) * ty;
      }
    }
  }
  Unmap();
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
