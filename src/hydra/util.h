/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"
#include "scene/attribute.h"

#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/dataSource.h>
#include <pxr/imaging/hd/enums.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/timeSampleArray.h>
#include <pxr/imaging/hd/types.h>

#include <cstdlib>
#include <cstring>

PXR_NAMESPACE_OPEN_SCOPE
class HdSceneDelegate;
class SdfPath;
class TfToken;
PXR_NAMESPACE_CLOSE_SCOPE

HDCYCLES_NAMESPACE_OPEN_SCOPE

/* Prim data source from the scene index, or empty if none is reachable. */
PXR_NS::HdSceneIndexPrim GetPrim(PXR_NS::HdSceneDelegate *delegate, const PXR_NS::SdfPath &id);

/* Typed child data source, or null if missing or of a different type. */
template<typename T>
typename PXR_NS::HdTypedSampledDataSource<T>::Handle GetTypedDataSource(
    const PXR_NS::HdContainerDataSourceHandle &container, const PXR_NS::TfToken &name)
{
  if (!container) {
    return nullptr;
  }
  return PXR_NS::HdTypedSampledDataSource<T>::Cast(container->Get(name));
}

/* Typed value at shutter offset 0, or `fallback` if missing or of a different type. */
template<typename T>
T GetTypedValue(const PXR_NS::HdContainerDataSourceHandle &container,
                const PXR_NS::TfToken &name,
                const T &fallback = T())
{
  if (!container) {
    return fallback;
  }
  const auto base = container->Get(name);
  if (const auto typed = PXR_NS::HdTypedSampledDataSource<T>::Cast(base)) {
    return typed->GetTypedValue(0.0f);
  }
  if (const auto sampled = PXR_NS::HdSampledDataSource::Cast(base)) {
    PXR_NS::VtValue v = sampled->GetValue(0.0f);
    if (v.IsHolding<T>()) {
      return v.UncheckedGet<T>();
    }
  }
  return fallback;
}

/* Sample a typed data source over the shutter into `out`. */
template<typename T, unsigned int Capacity>
void SampleTyped(const typename PXR_NS::HdTypedSampledDataSource<T>::Handle &ds,
                 float shutterOpen,
                 float shutterClose,
                 PXR_NS::HdTimeSampleArray<T, Capacity> *out)
{
  if (!ds) {
    out->Resize(0);
    return;
  }
  std::vector<float> times;
  const bool hasSamples = ds->GetContributingSampleTimesForInterval(
      shutterOpen, shutterClose, &times);
  if (!hasSamples || times.empty()) {
    out->Resize(1);
    out->times[0] = 0.0f;
    out->values[0] = ds->GetTypedValue(0.0f);
    return;
  }
  out->Resize(times.size());
  for (size_t i = 0; i < times.size(); ++i) {
    out->times[i] = times[i];
    out->values[i] = ds->GetTypedValue(times[i]);
  }
}

/* Uniformly resample a typed data source across [shutterOpen, shutterClose]
 * at `motionSteps` evenly spaced times. Returns true if the track is
 * time-varying (emitting `motionSteps` samples); returns false if missing,
 * disabled, or constant across the shutter (emitting a single sample at 0). */
template<typename T>
bool SampleUniformShutter(const typename PXR_NS::HdTypedSampledDataSource<T>::Handle &ds,
                          const float shutterOpen,
                          const float shutterClose,
                          const int motionSteps,
                          std::vector<T> &out)
{
  out.clear();
  if (!ds) {
    return false;
  }
  if (motionSteps <= 1 || shutterClose <= shutterOpen) {
    out.push_back(ds->GetTypedValue(0.0f));
    return false;
  }
  std::vector<float> times;
  const bool hasSamples = ds->GetContributingSampleTimesForInterval(
      shutterOpen, shutterClose, &times);
  if (!hasSamples || times.size() <= 1) {
    out.push_back(ds->GetTypedValue(0.0f));
    return false;
  }
  out.resize(static_cast<size_t>(motionSteps));
  const float invDenom = 1.0f / static_cast<float>(motionSteps - 1);
  bool anyDiff = false;
  for (int s = 0; s < motionSteps; ++s) {
    const float u = static_cast<float>(s) * invDenom;
    const float t = shutterOpen + (shutterClose - shutterOpen) * u;
    out[static_cast<size_t>(s)] = ds->GetTypedValue(t);
    if (s > 0 && out[static_cast<size_t>(s)] != out[0]) {
      anyDiff = true;
    }
  }
  if (!anyDiff) {
    T first = std::move(out[0]);
    out.clear();
    out.push_back(std::move(first));
    return false;
  }
  return true;
}

/* Untyped variant of SampleUniformShutter() for primvars whose value type may
 * vary (such as instanceRotations holding vec4f[], quatf[], or quath[]). */
inline bool SampleUniformShutterValue(const PXR_NS::HdSampledDataSourceHandle &ds,
                                      const float shutterOpen,
                                      const float shutterClose,
                                      const int motionSteps,
                                      std::vector<PXR_NS::VtValue> &out)
{
  out.clear();
  if (!ds) {
    return false;
  }
  if (motionSteps <= 1 || shutterClose <= shutterOpen) {
    out.push_back(ds->GetValue(0.0f));
    return false;
  }
  std::vector<float> times;
  const bool hasSamples = ds->GetContributingSampleTimesForInterval(
      shutterOpen, shutterClose, &times);
  if (!hasSamples || times.size() <= 1) {
    out.push_back(ds->GetValue(0.0f));
    return false;
  }
  out.resize(static_cast<size_t>(motionSteps));
  const float invDenom = 1.0f / static_cast<float>(motionSteps - 1);
  bool anyDiff = false;
  for (int s = 0; s < motionSteps; ++s) {
    const float u = static_cast<float>(s) * invDenom;
    const float t = shutterOpen + (shutterClose - shutterOpen) * u;
    out[static_cast<size_t>(s)] = ds->GetValue(t);
    if (s > 0 && out[static_cast<size_t>(s)] != out[0]) {
      anyDiff = true;
    }
  }
  if (!anyDiff) {
    PXR_NS::VtValue first = std::move(out[0]);
    out.clear();
    out.push_back(std::move(first));
    return false;
  }
  return true;
}

/* Read a primvar's value at shutter offset 0. */
PXR_NS::VtValue ReadPrimvar(const PXR_NS::HdPrimvarsSchema &primvars, const PXR_NS::TfToken &name);

/* Read a primvar's interpolation. */
PXR_NS::HdInterpolation ReadPrimvarInterpolation(const PXR_NS::HdPrimvarsSchema &primvars,
                                                 const PXR_NS::TfToken &name);

/* Read a primvar's role token. */
PXR_NS::TfToken ReadPrimvarRole(const PXR_NS::HdPrimvarsSchema &primvars,
                                const PXR_NS::TfToken &name);

/* Enumerate primvar names whose interpolation matches. */
PXR_NS::TfTokenVector PrimvarNamesAtInterpolation(const PXR_NS::HdPrimvarsSchema &primvars,
                                                  PXR_NS::HdInterpolation interpolation);

/* Convert a Hydra primvar value to a Cycles attribute. */
void ApplyPrimvars(CCL_NS::AttributeSet &attributes,
                   const CCL_NS::ustring &name,
                   PXR_NS::VtValue value,
                   CCL_NS::AttributeElement elem,
                   CCL_NS::AttributeStandard std);

/* Kill-switch env var HD_CYCLES_MULTILEVEL_INSTANCES (default enabled).
 * Read dynamically so tests can toggle between =1 and =0 in one process. */
inline bool MultilevelInstancesEnabled()
{
  const char *env = std::getenv("HD_CYCLES_MULTILEVEL_INSTANCES");
  if (!env || env[0] == '\0') {
    return true;
  }
  return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0);
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
