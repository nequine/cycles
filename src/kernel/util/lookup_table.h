/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

/* Interpolated lookup table access */

ccl_device float lookup_table_read(KernelGlobals kg, float x, const int offset, const int size)
{
  x = saturatef(x) * (size - 1);

  const int index = min(float_to_int(x), size - 1);
  const int nindex = min(index + 1, size - 1);
  const float t = x - index;

  const float data0 = kernel_data_fetch(lookup_table, index + offset);
  if (t == 0.0f) {
    return data0;
  }

  const float data1 = kernel_data_fetch(lookup_table, nindex + offset);
  return (1.0f - t) * data0 + t * data1;
}

ccl_device float lookup_table_read_2D(
    KernelGlobals kg, const float x, float y, const int offset, const int xsize, const int ysize)
{
  y = saturatef(y) * (ysize - 1);

  const int index = min(float_to_int(y), ysize - 1);
  const int nindex = min(index + 1, ysize - 1);
  const float t = y - index;

  const float data0 = lookup_table_read(kg, x, offset + xsize * index, xsize);
  if (t == 0.0f) {
    return data0;
  }

  const float data1 = lookup_table_read(kg, x, offset + xsize * nindex, xsize);
  return (1.0f - t) * data0 + t * data1;
}

ccl_device float lookup_table_read_3D(KernelGlobals kg,
                                      const float x,
                                      float y,
                                      float z,
                                      const int offset,
                                      const int xsize,
                                      const int ysize,
                                      const int zsize)
{
  z = saturatef(z) * (zsize - 1);

  const int index = min(float_to_int(z), zsize - 1);
  const int nindex = min(index + 1, zsize - 1);
  const float t = z - index;

  const float data0 = lookup_table_read_2D(kg, x, y, offset + xsize * ysize * index, xsize, ysize);
  if (t == 0.0f) {
    return data0;
  }

  const float data1 = lookup_table_read_2D(
      kg, x, y, offset + xsize * ysize * nindex, xsize, ysize);
  return (1.0f - t) * data0 + t * data1;
}

ccl_device float lookup_table_read_4D(KernelGlobals kg,
                                      float x,
                                      float y,
                                      float z,
                                      float w,
                                      const int offset,
                                      const int xsize,
                                      const int ysize,
                                      const int zsize,
                                      const int wsize)
{
  x = saturatef(x) * (xsize - 1);
  y = saturatef(y) * (ysize - 1);
  z = saturatef(z) * (zsize - 1);
  w = saturatef(w) * (wsize - 1);

  const int ix0 = min(float_to_int(x), xsize - 1);
  const int ix1 = min(ix0 + 1, xsize - 1);
  const float tx = x - ix0;

  const int iy0 = min(float_to_int(y), ysize - 1);
  const int iy1 = min(iy0 + 1, ysize - 1);
  const float ty = y - iy0;

  const int iz0 = min(float_to_int(z), zsize - 1);
  const int iz1 = min(iz0 + 1, zsize - 1);
  const float tz = z - iz0;

  const int iw0 = min(float_to_int(w), wsize - 1);
  const int iw1 = min(iw0 + 1, wsize - 1);
  const float tw = w - iw0;

  const int stride_y = xsize;
  const int stride_z = xsize * ysize;
  const int stride_w = stride_z * zsize;

  float sum = 0.0f;
#ifdef __KERNEL_METAL__
#  pragma clang loop unroll(disable)
#endif
  for (int i = 0; i < 8; i++) {
    const int dw = (i >> 2) & 1;
    const int dz = (i >> 1) & 1;
    const int dy = i & 1;
    const float weight = (dw ? tw : (1.0f - tw)) * (dz ? tz : (1.0f - tz)) *
                         (dy ? ty : (1.0f - ty));
    const int base = offset + (dw ? iw1 : iw0) * stride_w + (dz ? iz1 : iz0) * stride_z +
                     (dy ? iy1 : iy0) * stride_y;
    const float v0 = kernel_data_fetch(lookup_table, base + ix0);
    const float v1 = kernel_data_fetch(lookup_table, base + ix1);
    sum += weight * ((1.0f - tx) * v0 + tx * v1);
  }
  return sum;
}

CCL_NAMESPACE_END
