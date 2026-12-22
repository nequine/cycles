/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/render_delegate.h"
#include "hydra/camera.h"
#include "hydra/curves.h"
#include "hydra/field.h"
#include "hydra/instancer.h"
#include "hydra/light.h"
#include "hydra/material.h"
#include "hydra/mesh.h"
#include "hydra/node_util.h"
#include "hydra/pointcloud.h"
#include "hydra/render_buffer.h"
#include "hydra/render_pass.h"
#include "hydra/session.h"
#include "hydra/volume.h"
#include "scene/camera.h"
#include "scene/image.h"
#include "scene/integrator.h"
#include "scene/scene.h"
#include "session/session.h"
#include "util/task.h"

#include <cstdlib>

#include <pxr/base/tf/getenv.h>
#include <pxr/imaging/hd/renderSettingsSchema.h>
#include <pxr/imaging/hd/sceneGlobalsSchema.h>
#include <pxr/imaging/hd/sceneIndexObserver.h>
#include <pxr/imaging/hd/utils.h>
#include <pxr/imaging/hgi/tokens.h>

HDCYCLES_NAMESPACE_OPEN_SCOPE

TF_DEFINE_PUBLIC_TOKENS(HdCyclesRenderSettingsTokens, HD_CYCLES_RENDER_SETTINGS_TOKENS);

// clang-format off
TF_DEFINE_PRIVATE_TOKENS(_tokens,
    (cycles)
    (openvdbAsset)
);
// clang-format on

namespace {

const TfTokenVector kSupportedRPrimTypes = {
    HdPrimTypeTokens->basisCurves,
    HdPrimTypeTokens->mesh,
    HdPrimTypeTokens->points,
#ifdef WITH_OPENVDB
    HdPrimTypeTokens->volume,
#endif
};

const TfTokenVector kSupportedSPrimTypes = {
    HdPrimTypeTokens->camera,
    HdPrimTypeTokens->material,
    HdPrimTypeTokens->cylinderLight,
    HdPrimTypeTokens->diskLight,
    HdPrimTypeTokens->distantLight,
    HdPrimTypeTokens->domeLight,
    HdPrimTypeTokens->rectLight,
    HdPrimTypeTokens->sphereLight,
};

const TfTokenVector kSupportedBPrimTypes = {
    HdPrimTypeTokens->renderBuffer,
#ifdef WITH_OPENVDB
    _tokens->openvdbAsset,
#endif
};

SessionParams GetSessionParams(const HdRenderSettingsMap &settings)
{
  SessionParams params;
  params.threads = 0;
  const std::string backgroundEnv = TfGetenv("CYCLES_BACKGROUND");
  params.background = !backgroundEnv.empty() && backgroundEnv != "0" && backgroundEnv != "false";
  /* Tiles are written to disk and merged at the end, which this session does not
   * handle (and interactive viewport requires full-frame updates only). */
  params.use_auto_tile = false;

  HdRenderSettingsMap::const_iterator it;

  // Pull all setting that contribute to device creation first
  it = settings.find(HdCyclesRenderSettingsTokens->threads);
  if (it != settings.end()) {
    params.threads = VtValue::Cast<int>(it->second).GetWithDefault(params.threads);
  }

  // The viewport shares the machine with the GUI thread, and Cycles' workers
  // run at the same priority as everything else (Cycles sets no thread
  // priority anywhere). One worker per hardware thread leaves no core for the
  // interface: the pane's own paints stretch from ~1 ms to 20-80 ms while a
  // render is live (measured, docs/viewport-interactivity.md fix 41). Leave a
  // fifth of the machine for the GUI. CYCLES_THREADS overrides; 0 keeps
  // upstream's every-hardware-thread default.
  if (params.threads <= 0) {
    const std::string threadsEnv = TfGetenv("CYCLES_THREADS");
    if (!threadsEnv.empty()) {
      params.threads = atoi(threadsEnv.c_str());
    }
    else {
      const int hardware = TaskScheduler::max_concurrency();
      const int workers = (hardware * 4) / 5;
      params.threads = workers > 0 ? workers : 1;
    }
  }

  // Interactive viewport mode: enable the adaptive resolution divider, so a
  // reset (camera move, setting change) shows a low-resolution frame first
  // and refines to full resolution while idle. Chosen via the
  // "cycles:interactive" render setting at delegate creation, or the
  // CYCLES_INTERACTIVE environment (like CYCLES_DEVICE).
  it = settings.find(HdCyclesRenderSettingsTokens->interactive);
  if (it != settings.end()) {
    params.use_resolution_divider = VtValue::Cast<bool>(it->second).GetWithDefault(false);
  }
  else {
    const std::string interactiveEnv = TfGetenv("CYCLES_INTERACTIVE");
    params.use_resolution_divider = !interactiveEnv.empty() &&
                                    interactiveEnv != "0" &&
                                    interactiveEnv != "false";
  }

  // Get the Cycles device from settings or environment, falling back to CPU
  std::string deviceType = Device::string_from_type(DEVICE_CPU);
  it = settings.find(HdCyclesRenderSettingsTokens->device);
  if (it != settings.end()) {
    deviceType = VtValue::Cast<std::string>(it->second).GetWithDefault(deviceType);
  }
  else {
    const std::string deviceTypeEnv = TfGetenv("CYCLES_DEVICE");
    if (!deviceTypeEnv.empty()) {
      deviceType = deviceTypeEnv;
    }
  }

  // Move to all uppercase for Device::type_from_string
  std::transform(deviceType.begin(), deviceType.end(), deviceType.begin(), ::toupper);

  vector<DeviceInfo> devices;
  for (const DeviceInfo &info :
       Device::available_devices(DEVICE_MASK(Device::type_from_string(deviceType.c_str()))))
  {
    if (info.meets_driver_requirement) {
      devices.push_back(info);
    }
  }
  if (devices.empty()) {
    devices = Device::available_devices(DEVICE_MASK_CPU);
    if (!devices.empty()) {
      params.device = devices.front();
    }
  }
  else {
    params.device = Device::get_multi_device(devices, params.threads, params.background);
  }

  /* Set same device for denoising for now. */
  params.denoise_device = params.device;

  return params;
}

}  // namespace

// Observes the terminal scene index for the active render settings prim, so
// clients can publish renderer controls as renderSettings prim data (Hydra
// 2.0 scene data) instead of imperative SetRenderSetting calls - e.g. an
// interactive viewport prim that never lives on the USD stage. Only a
// "settings may have changed" flag is recorded here; the values are read
// and applied in Update(), on the render thread.
class HdCyclesDelegate::_RenderSettingsObserver final : public HdSceneIndexObserver {
 public:
  explicit _RenderSettingsObserver(std::atomic<bool> *dirty) : _dirty(dirty) {}

  void PrimsAdded(const HdSceneIndexBase & /*sender*/,
                  const AddedPrimEntries &entries) override
  {
    for (const AddedPrimEntry &entry : entries) {
      if (entry.primType == HdPrimTypeTokens->renderSettings) {
        _dirty->store(true);
        return;
      }
    }
  }

  void PrimsRemoved(const HdSceneIndexBase & /*sender*/,
                    const RemovedPrimEntries & /*entries*/) override
  {
    // The active render settings prim may be gone; re-evaluate on next Update().
    _dirty->store(true);
  }

  void PrimsDirtied(const HdSceneIndexBase & /*sender*/,
                    const DirtiedPrimEntries &entries) override
  {
    // Locators are hierarchical: the schema-root locator overlaps any
    // renderSettings child (namespacedSettings, active, ...), so a single
    // intersection covers both schema-root and per-child dirty notices.
    static const HdDataSourceLocator renderSettingsLocator(
        HdRenderSettingsSchema::GetSchemaToken());
    static const HdDataSourceLocator activeRenderSettingsLocator =
        HdSceneGlobalsSchema::GetActiveRenderSettingsPrimLocator();

    for (const DirtiedPrimEntry &entry : entries) {
      if (entry.dirtyLocators.Intersects(renderSettingsLocator) ||
          entry.dirtyLocators.Intersects(activeRenderSettingsLocator))
      {
        _dirty->store(true);
        return;
      }
    }
  }

  void PrimsRenamed(const HdSceneIndexBase & /*sender*/,
                    const RenamedPrimEntries & /*entries*/) override
  {
  }

 private:
  std::atomic<bool> *_dirty;
};

HdCyclesDelegate::HdCyclesDelegate(const HdRenderSettingsMap &settingsMap,
                                   Session *session_,
                                   const bool keep_nodes)
    : HdRenderDelegate()
{
  _renderParam = session_ ? std::make_unique<HdCyclesSession>(session_, keep_nodes) :
                            std::make_unique<HdCyclesSession>(GetSessionParams(settingsMap));

  for (const auto &setting : settingsMap) {
    // Skip over the settings known to be used for initialization only
    if (setting.first == HdCyclesRenderSettingsTokens->device ||
        setting.first == HdCyclesRenderSettingsTokens->threads ||
        setting.first == HdCyclesRenderSettingsTokens->interactive)
    {
      continue;
    }

    SetRenderSetting(setting.first, setting.second);
  }
}

HdCyclesDelegate::~HdCyclesDelegate()
{
  if (_terminalSceneIndex && _renderSettingsObserver) {
    _terminalSceneIndex->RemoveObserver(TfCreateWeakPtr(_renderSettingsObserver.get()));
  }
}

void HdCyclesDelegate::SetDrivers(const HdDriverVector &drivers)
{
  for (HdDriver *hdDriver : drivers) {
    if (hdDriver->name == HgiTokens->renderDriver && hdDriver->driver.IsHolding<Hgi *>()) {
      _hgi = hdDriver->driver.UncheckedGet<Hgi *>();
      break;
    }
  }
}

bool HdCyclesDelegate::IsDisplaySupported() const
{
#if defined(_WIN32) && defined(WITH_HYDRA_DISPLAY_DRIVER)
  return _hgi && _hgi->GetAPIName() == HgiTokens->OpenGL;
#else
  return false;
#endif
}

const TfTokenVector &HdCyclesDelegate::GetSupportedRprimTypes() const
{
  return kSupportedRPrimTypes;
}

const TfTokenVector &HdCyclesDelegate::GetSupportedSprimTypes() const
{
  return kSupportedSPrimTypes;
}

const TfTokenVector &HdCyclesDelegate::GetSupportedBprimTypes() const
{
  return kSupportedBPrimTypes;
}

HdRenderParam *HdCyclesDelegate::GetRenderParam() const
{
  return _renderParam.get();
}

HdResourceRegistrySharedPtr HdCyclesDelegate::GetResourceRegistry() const
{
  return HdResourceRegistrySharedPtr();
}

bool HdCyclesDelegate::IsPauseSupported() const
{
  return true;
}

bool HdCyclesDelegate::IsPaused() const
{
  return _paused;
}

bool HdCyclesDelegate::Pause()
{
  _renderParam->session->set_pause(true);
  _paused = true;
  return true;
}

bool HdCyclesDelegate::Resume()
{
  _renderParam->session->set_pause(false);
  _paused = false;
  return true;
}

bool HdCyclesDelegate::IsStopSupported() const
{
  return true;
}

bool HdCyclesDelegate::IsStopped() const
{
  return _stopped;
}

bool HdCyclesDelegate::Stop(bool /*blocking*/)
{
  // Cancel the render thread, keeping the render buffers and the scene
  // intact. The last written image remains available for reading, and
  // rendering continues where it was stopped when Restart() is called.
  _renderParam->session->cancel(/*quick=*/true);

  // Cycles flushes a canceled tile through write_render_tile, which marks the
  // render buffers converged; a stopped render is not finished, so clear the
  // flag again to keep Hydra clients pumping until a real completion.
  for (const HdRenderPassAovBinding &aovBinding : _renderParam->GetAovBindings()) {
    if (auto *const renderBuffer =
            static_cast<HdCyclesRenderBuffer *>(aovBinding.renderBuffer))
    {
      renderBuffer->SetConverged(false);
    }
  }

  _stopped = true;
  return true;
}

bool HdCyclesDelegate::Restart()
{
  // Clear the cancel state set by Stop(), so the render pass can run and
  // the session thread can resume path tracing. Samples accumulated
  // before Stop() are preserved.
  _renderParam->session->progress.reset();
  _renderParam->session->start();
  _stopped = false;
  return true;
}

HdRenderPassSharedPtr HdCyclesDelegate::CreateRenderPass(HdRenderIndex *index,
                                                         const HdRprimCollection &collection)
{
  return HdRenderPassSharedPtr(new HdCyclesRenderPass(index, collection, _renderParam.get()));
}

HdInstancer *HdCyclesDelegate::CreateInstancer(HdSceneDelegate *delegate,
                                               const SdfPath &instancerId)
{
  return new HdCyclesInstancer(delegate, instancerId, _renderParam.get());
}

void HdCyclesDelegate::DestroyInstancer(HdInstancer *instancer)
{
  delete instancer;
}

HdRprim *HdCyclesDelegate::CreateRprim(const TfToken &typeId, const SdfPath &rprimId)
{
  if (typeId == HdPrimTypeTokens->mesh) {
    return new HdCyclesMesh(rprimId);
  }
  if (typeId == HdPrimTypeTokens->basisCurves) {
    return new HdCyclesCurves(rprimId);
  }
  if (typeId == HdPrimTypeTokens->points) {
    return new HdCyclesPoints(rprimId);
  }
#ifdef WITH_OPENVDB
  if (typeId == HdPrimTypeTokens->volume) {
    return new HdCyclesVolume(rprimId);
  }
#endif

  TF_CODING_ERROR("Unknown Rprim type %s", typeId.GetText());
  return nullptr;
}

void HdCyclesDelegate::DestroyRprim(HdRprim *rPrim)
{
  delete rPrim;
}

HdSprim *HdCyclesDelegate::CreateSprim(const TfToken &typeId, const SdfPath &sprimId)
{
  if (typeId == HdPrimTypeTokens->camera) {
    return new HdCyclesCamera(sprimId);
  }
  if (typeId == HdPrimTypeTokens->material) {
    return new HdCyclesMaterial(sprimId);
  }
  if (typeId == HdPrimTypeTokens->cylinderLight || typeId == HdPrimTypeTokens->diskLight ||
      typeId == HdPrimTypeTokens->distantLight || typeId == HdPrimTypeTokens->domeLight ||
      typeId == HdPrimTypeTokens->rectLight || typeId == HdPrimTypeTokens->sphereLight)
  {
    return new HdCyclesLight(sprimId, typeId);
  }

  TF_CODING_ERROR("Unknown Sprim type %s", typeId.GetText());
  return nullptr;
}

HdSprim *HdCyclesDelegate::CreateFallbackSprim(const TfToken &typeId)
{
  return CreateSprim(typeId, SdfPath::EmptyPath());
}

void HdCyclesDelegate::DestroySprim(HdSprim *sPrim)
{
  delete sPrim;
}

HdBprim *HdCyclesDelegate::CreateBprim(const TfToken &typeId, const SdfPath &bprimId)
{
  if (typeId == HdPrimTypeTokens->renderBuffer) {
    return new HdCyclesRenderBuffer(bprimId);
  }
#ifdef WITH_OPENVDB
  if (typeId == _tokens->openvdbAsset) {
    return new HdCyclesField(bprimId, typeId);
  }
#endif

  TF_CODING_ERROR("Unknown Bprim type %s", typeId.GetText());
  return nullptr;
}

HdBprim *HdCyclesDelegate::CreateFallbackBprim(const TfToken &typeId)
{
  return CreateBprim(typeId, SdfPath::EmptyPath());
}

void HdCyclesDelegate::DestroyBprim(HdBprim *bPrim)
{
  delete bPrim;
}

void HdCyclesDelegate::CommitResources(HdChangeTracker *tracker)
{
  TF_UNUSED(tracker);

  if (!_renderParam->HasPendingRemovedNodes() &&
      !_renderParam->HasPendingDeletedNodes() &&
      !_renderParam->IsSceneOrderDirty() &&
      !_renderParam->AreLightsDirty())
  {
    return;
  }

  const SceneLock lock(_renderParam.get());

  // W6: deferred node removal flushed here (session.h) — one batched
  // delete under this lock, at the commit boundary the removal would
  // have been rendered at anyway.
  _renderParam->FlushRemovedNodes();

  _renderParam->UpdateScene();
}

TfToken HdCyclesDelegate::GetMaterialBindingPurpose() const
{
  return HdTokens->full;
}

TfTokenVector HdCyclesDelegate::GetMaterialRenderContexts() const
{
  return {_tokens->cycles};
}

VtDictionary HdCyclesDelegate::GetRenderStats() const
{
  const Stats &stats = _renderParam->session->stats;
  const Progress &progress = _renderParam->session->progress;

  double totalTime;
  double renderTime;
  progress.get_time(totalTime, renderTime);
  const double fractionDone = progress.get_progress();

  std::string status;
  std::string substatus;
  progress.get_status(status, substatus);
  if (!substatus.empty()) {
    status += " | " + substatus;
  }

  // Atelier patch 0036: the reset-path attribution. A camera move that
  // takes the cheap path bumps atelierCameraOnlyResets and leaves
  // atelierFullResets alone; the full path does the opposite. The image
  // cannot tell the two apart, so the gate reads these.
  unsigned int cameraOnlyResets = 0;
  unsigned int fullResets = 0;
  GetResetCounts(cameraOnlyResets, fullResets);

  return {{"rendererName", VtValue("Cycles")},
          {"rendererVersion", VtValue(GfVec3i(0, 0, 0))},
          {"percentDone", VtValue(floor_to_int(fractionDone * 100))},
          {"fractionDone", VtValue(fractionDone)},
          {"loadClockTime", VtValue(totalTime - renderTime)},
          {"peakMemory", VtValue(stats.mem_peak)},
          {"totalClockTime", VtValue(totalTime)},
          {"totalMemory", VtValue(stats.mem_used)},
          {"atelierCameraOnlyResets", VtValue(static_cast<int>(cameraOnlyResets))},
          {"atelierFullResets", VtValue(static_cast<int>(fullResets))},
          {"atelierTileWrites", VtValue(_renderParam->GetTileWriteSerial())},
          {"renderProgressAnnotation", VtValue(status)}};
}

HdAovDescriptor HdCyclesDelegate::GetDefaultAovDescriptor(const TfToken &name) const
{
  if (name == HdAovTokens->color) {
    HdFormat colorFormat = HdFormatFloat32Vec4;
    if (IsDisplaySupported()) {
      // Can use Cycles 'DisplayDriver' in OpenGL, but it only supports 'half4' format
      colorFormat = HdFormatFloat16Vec4;
    }

    return HdAovDescriptor(colorFormat, false, VtValue(GfVec4f(0.0f)));
  }
  if (name == HdAovTokens->depth) {
    return HdAovDescriptor(HdFormatFloat32, false, VtValue(1.0f));
  }
  if (name == HdAovTokens->normal) {
    return HdAovDescriptor(HdFormatFloat32Vec3, false, VtValue(GfVec3f(0.0f)));
  }
  if (name == HdAovTokens->primId || name == HdAovTokens->instanceId) {
    return HdAovDescriptor(HdFormatInt32, false, VtValue(-1));
  }
  if (name == TfToken("sampleCount")) {
    return HdAovDescriptor(HdFormatFloat32, false, VtValue(0.0f));
  }
  if (name == TfToken("denoisingAlbedo")) {
    return HdAovDescriptor(HdFormatFloat32Vec3, false, VtValue(GfVec3f(0.0f)));
  }

  return HdAovDescriptor();
}

HdRenderSettingDescriptorList HdCyclesDelegate::GetRenderSettingDescriptors() const
{
  Scene *const scene = _renderParam->session->scene.get();

  HdRenderSettingDescriptorList descriptors;

  descriptors.push_back({
      "Time Limit",
      HdCyclesRenderSettingsTokens->timeLimit,
      VtValue(0.0),
  });
  descriptors.push_back({
      "Sample Count",
      HdCyclesRenderSettingsTokens->samples,
      VtValue(1024),
  });
  descriptors.push_back({
      "Sample Offset",
      HdCyclesRenderSettingsTokens->sampleOffset,
      VtValue(0),
  });
  descriptors.push_back({
      "Interactive Viewport",
      HdCyclesRenderSettingsTokens->interactive,
      VtValue(false),
  });
  descriptors.push_back({
      "Navigating",
      HdCyclesRenderSettingsTokens->navigating,
      VtValue(false),
  });
  descriptors.push_back({
      "Use Texture Cache",
      HdCyclesRenderSettingsTokens->useTextureCache,
      VtValue(scene->params.use_texture_cache),
  });
  descriptors.push_back({
      "Auto Texture Cache",
      HdCyclesRenderSettingsTokens->autoTextureCache,
      VtValue(scene->params.auto_texture_cache),
  });
  descriptors.push_back({
      "Texture Cache Path",
      HdCyclesRenderSettingsTokens->textureCachePath,
      VtValue(scene->params.texture_cache_path),
  });
  descriptors.push_back({
      "Texture Size Limit",
      HdCyclesRenderSettingsTokens->textureLimit,
      VtValue(scene->params.texture_limit),
  });
  const HdCyclesSession::ShutterConfig shutterCfg = _renderParam->GetShutterConfig();
  descriptors.push_back({
      "Motion Blur",
      HdCyclesRenderSettingsTokens->motionBlur,
      VtValue(shutterCfg.motionBlur),
  });
  descriptors.push_back({
      "Shutter Open",
      HdCyclesRenderSettingsTokens->shutterOpen,
      VtValue(shutterCfg.shutterOpen),
  });
  descriptors.push_back({
      "Shutter Close",
      HdCyclesRenderSettingsTokens->shutterClose,
      VtValue(shutterCfg.shutterClose),
  });
  descriptors.push_back({
      "Motion Steps",
      HdCyclesRenderSettingsTokens->motionSteps,
      VtValue(shutterCfg.motionSteps),
  });

  for (const SocketType &socket : scene->integrator->type->inputs) {
    descriptors.push_back({socket.ui_name.string(),
                           TfToken("cycles:integrator:" + socket.name.string()),
                           GetNodeValue(scene->integrator, socket)});
  }

  return descriptors;
}

void HdCyclesDelegate::SetRenderSetting(const PXR_NS::TfToken &key, const PXR_NS::VtValue &value)
{
  Scene *const scene = _renderParam->session->scene.get();
  Session *const session = _renderParam->session;

  if (key == HdCyclesRenderSettingsTokens->stageMetersPerUnit) {
    _renderParam->SetStageMetersPerUnit(
        VtValue::Cast<double>(value).GetWithDefault(_renderParam->GetStageMetersPerUnit()));
  }
  else if (key == HdCyclesRenderSettingsTokens->stageUpAxis) {
    _renderParam->SetStageUpAxis(
      VtValue::Cast<TfToken>(value).GetWithDefault(_renderParam->GetStageUpAxis()));
  }
  else if (key == HdCyclesRenderSettingsTokens->timeLimit) {
    session->set_time_limit(
        VtValue::Cast<double>(value).GetWithDefault(session->params.time_limit));
  }
  else if (key == HdCyclesRenderSettingsTokens->samples) {
    static const int max_samples = Integrator::MAX_SAMPLES;
    int samples = VtValue::Cast<int>(value).GetWithDefault(session->params.samples);
    samples = std::min(std::max(1, samples), max_samples);
    session->set_samples(samples);
    // A new sample budget must restart convergence tracking: without a
    // settings-version bump the render buffers stay marked converged and
    // Hydra clients stop drawing while Cycles refines in the background.
    ++_settingsVersion;
  }
  else if (key == HdCyclesRenderSettingsTokens->sampleOffset) {
    session->params.sample_subset_offset = VtValue::Cast<int>(value).GetWithDefault(
        session->params.sample_subset_offset);
    session->params.sample_subset_length = Integrator::MAX_SAMPLES;
    session->params.use_sample_subset = session->params.sample_subset_offset > 0;
    ++_settingsVersion;
  }
  else if (key == HdCyclesRenderSettingsTokens->navigating) {
    // Transient viewport state, not a persistent render setting: tells the
    // session the user is navigating, so background work (image cache
    // eviction) does not thrash while the camera is in motion.
    _navigating = VtValue::Cast<bool>(value).GetWithDefault(false);
    session->set_navigating(_navigating);
  }
  else if (key == HdCyclesRenderSettingsTokens->useTextureCache) {
    const bool next = VtValue::Cast<bool>(value).GetWithDefault(scene->params.use_texture_cache);
    const SceneLock lock(_renderParam.get());
    scene->params.use_texture_cache = next;
    if (scene->image_manager->set_texture_cache_params(scene->params.use_texture_cache,
                                                       scene->params.auto_texture_cache,
                                                       scene->params.texture_cache_path))
    {
      scene->shader_manager->tag_update(scene, ShaderManager::UPDATE_ALL);
      ++_settingsVersion;
    }
  }
  else if (key == HdCyclesRenderSettingsTokens->autoTextureCache) {
    const bool next = VtValue::Cast<bool>(value).GetWithDefault(scene->params.auto_texture_cache);
    const SceneLock lock(_renderParam.get());
    scene->params.auto_texture_cache = next;
    if (scene->image_manager->set_texture_cache_params(scene->params.use_texture_cache,
                                                       scene->params.auto_texture_cache,
                                                       scene->params.texture_cache_path))
    {
      scene->shader_manager->tag_update(scene, ShaderManager::UPDATE_ALL);
      ++_settingsVersion;
    }
  }
  else if (key == HdCyclesRenderSettingsTokens->textureCachePath) {
    std::string next = scene->params.texture_cache_path;
    if (value.IsHolding<std::string>()) {
      next = value.UncheckedGet<std::string>();
    }
    else if (value.IsHolding<TfToken>()) {
      next = value.UncheckedGet<TfToken>().GetString();
    }
    const SceneLock lock(_renderParam.get());
    scene->params.texture_cache_path = next;
    if (scene->image_manager->set_texture_cache_params(scene->params.use_texture_cache,
                                                       scene->params.auto_texture_cache,
                                                       scene->params.texture_cache_path))
    {
      scene->shader_manager->tag_update(scene, ShaderManager::UPDATE_ALL);
      ++_settingsVersion;
    }
  }
  else if (key == HdCyclesRenderSettingsTokens->textureLimit) {
    const int next = std::max(
        0, VtValue::Cast<int>(value).GetWithDefault(scene->params.texture_limit));
    const SceneLock lock(_renderParam.get());
    if (scene->params.texture_limit != next) {
      scene->params.texture_limit = next;
      scene->image_manager->tag_reload_all();
      ++_settingsVersion;
    }
  }
  else if (key == HdCyclesRenderSettingsTokens->motionBlur) {
    const HdCyclesSession::ShutterConfig prev = _renderParam->GetShutterConfig();
    const bool next = VtValue::Cast<bool>(value).GetWithDefault(prev.motionBlur);
    if (_renderParam->SetMotionBlur(next)) {
      {
        const SceneLock lock(_renderParam.get());
        scene->integrator->set_motion_blur(next);
        scene->integrator->tag_update(scene, Integrator::UPDATE_ALL);
        _renderParam->MarkGlobalAttributesDirty();
      }
      _renderParam->DirtyMotionDependents();
      ++_settingsVersion;
    }
  }
  else if (key == HdCyclesRenderSettingsTokens->shutterOpen) {
    const HdCyclesSession::ShutterConfig prev = _renderParam->GetShutterConfig();
    const float next = VtValue::Cast<float>(value).GetWithDefault(prev.shutterOpen);
    if (_renderParam->SetShutterOpen(next)) {
      const HdCyclesSession::ShutterConfig cur = _renderParam->GetShutterConfig();
      {
        const SceneLock lock(_renderParam.get());
        if (cur.shutterClose > cur.shutterOpen) {
          scene->camera->set_shuttertime(cur.shutterClose - cur.shutterOpen);
          scene->camera->tag_modified();
        }
        _renderParam->MarkGlobalAttributesDirty();
      }
      _renderParam->DirtyMotionDependents();
      ++_settingsVersion;
    }
  }
  else if (key == HdCyclesRenderSettingsTokens->shutterClose) {
    const HdCyclesSession::ShutterConfig prev = _renderParam->GetShutterConfig();
    const float next = VtValue::Cast<float>(value).GetWithDefault(prev.shutterClose);
    if (_renderParam->SetShutterClose(next)) {
      const HdCyclesSession::ShutterConfig cur = _renderParam->GetShutterConfig();
      {
        const SceneLock lock(_renderParam.get());
        if (cur.shutterClose > cur.shutterOpen) {
          scene->camera->set_shuttertime(cur.shutterClose - cur.shutterOpen);
          scene->camera->tag_modified();
        }
        _renderParam->MarkGlobalAttributesDirty();
      }
      _renderParam->DirtyMotionDependents();
      ++_settingsVersion;
    }
  }
  else if (key == HdCyclesRenderSettingsTokens->motionSteps) {
    const HdCyclesSession::ShutterConfig prev = _renderParam->GetShutterConfig();
    const int next = VtValue::Cast<int>(value).GetWithDefault(prev.motionSteps);
    if (_renderParam->SetMotionSteps(next)) {
      {
        const SceneLock lock(_renderParam.get());
        _renderParam->MarkGlobalAttributesDirty();
      }
      _renderParam->DirtyMotionDependents();
      ++_settingsVersion;
    }
  }
  else {
    const std::string &keyString = key.GetString();
    if (keyString.rfind("cycles:integrator:", 0) == 0) {
      const ustring socketName(keyString, sizeof("cycles:integrator:") - 1);
      if (const SocketType *socket = scene->integrator->type->find_input(socketName)) {
        const SceneLock lock(_renderParam.get());
        SetNodeValue(scene->integrator, *socket, value);
        _renderParam->MarkGlobalAttributesDirty();
        ++_settingsVersion;
      }
    }
  }
}

VtValue HdCyclesDelegate::GetRenderSetting(const TfToken &key) const
{
  Scene *const scene = _renderParam->session->scene.get();
  Session *const session = _renderParam->session;

  if (key == HdCyclesRenderSettingsTokens->stageMetersPerUnit) {
    return VtValue(_renderParam->GetStageMetersPerUnit());
  }
  if (key == HdCyclesRenderSettingsTokens->stageUpAxis) {
    return VtValue(_renderParam->GetStageUpAxis());
  }
  if (key == HdCyclesRenderSettingsTokens->device) {
    return VtValue(TfToken(Device::string_from_type(session->params.device.type)));
  }
  if (key == HdCyclesRenderSettingsTokens->threads) {
    return VtValue(session->params.threads);
  }
  if (key == HdCyclesRenderSettingsTokens->timeLimit) {
    return VtValue(session->params.time_limit);
  }
  if (key == HdCyclesRenderSettingsTokens->samples) {
    return VtValue(session->params.samples);
  }
  if (key == HdCyclesRenderSettingsTokens->sampleOffset) {
    return VtValue((session->params.use_sample_subset) ? session->params.sample_subset_offset : 0);
  }
  if (key == HdCyclesRenderSettingsTokens->interactive) {
    return VtValue(session->params.use_resolution_divider);
  }
  if (key == HdCyclesRenderSettingsTokens->navigating) {
    return VtValue(_navigating);
  }
  if (key == HdCyclesRenderSettingsTokens->useTextureCache) {
    return VtValue(scene->params.use_texture_cache);
  }
  if (key == HdCyclesRenderSettingsTokens->autoTextureCache) {
    return VtValue(scene->params.auto_texture_cache);
  }
  if (key == HdCyclesRenderSettingsTokens->textureCachePath) {
    return VtValue(scene->params.texture_cache_path);
  }
  if (key == HdCyclesRenderSettingsTokens->textureLimit) {
    return VtValue(scene->params.texture_limit);
  }
  if (key == HdCyclesRenderSettingsTokens->motionBlur) {
    return VtValue(_renderParam->GetShutterConfig().motionBlur);
  }
  if (key == HdCyclesRenderSettingsTokens->shutterOpen) {
    return VtValue(_renderParam->GetShutterConfig().shutterOpen);
  }
  if (key == HdCyclesRenderSettingsTokens->shutterClose) {
    return VtValue(_renderParam->GetShutterConfig().shutterClose);
  }
  if (key == HdCyclesRenderSettingsTokens->motionSteps) {
    return VtValue(_renderParam->GetShutterConfig().motionSteps);
  }

  const std::string &keyString = key.GetString();
  if (keyString.rfind("cycles:integrator:", 0) == 0) {
    const ustring socketName(keyString, sizeof("cycles:integrator:") - 1);
    if (const SocketType *socket = scene->integrator->type->find_input(socketName)) {
      return GetNodeValue(scene->integrator, *socket);
    }
  }

  return VtValue();
}

TfTokenVector HdCyclesDelegate::GetRenderSettingsNamespaces() const
{
  return {TfToken("cycles:")};
}

void HdCyclesDelegate::SetTerminalSceneIndex(const HdSceneIndexBaseRefPtr &terminalSceneIndex)
{
  if (_terminalSceneIndex) {
    if (_renderSettingsObserver) {
      _terminalSceneIndex->RemoveObserver(TfCreateWeakPtr(_renderSettingsObserver.get()));
    }
    _terminalSceneIndex = nullptr;
  }

  _terminalSceneIndex = terminalSceneIndex;

  if (_terminalSceneIndex) {
    if (!_renderSettingsObserver) {
      _renderSettingsObserver = std::make_unique<_RenderSettingsObserver>(&_renderSettingsDirty);
    }
    // Pick up the render settings prim (if any) at the first Update().
    _renderSettingsDirty.store(true);
    _terminalSceneIndex->AddObserver(TfCreateWeakPtr(_renderSettingsObserver.get()));
  }
}

void HdCyclesDelegate::Update()
{
  if (!_renderSettingsDirty.exchange(false)) {
    return;
  }

  if (!_terminalSceneIndex) {
    return;
  }

  // Resolve the active render settings prim through the scene globals, the
  // standard Hydra 2.0 indirection (HdsiSceneGlobalsSceneIndex publishes the
  // path; the app decides which prim is active - e.g. its interactive
  // viewport prim over a stage-authored UsdRenderSettings prim).
  SdfPath renderSettingsPath;
  if (!HdUtils::HasActiveRenderSettingsPrim(_terminalSceneIndex, &renderSettingsPath)) {
    return;
  }

  const HdSceneIndexPrim prim = _terminalSceneIndex->GetPrim(renderSettingsPath);
  if (!prim.dataSource) {
    return;
  }

  const HdRenderSettingsSchema settingsSchema =
      HdRenderSettingsSchema::GetFromParent(prim.dataSource);
  const HdContainerDataSourceHandle namespacedSettings =
      settingsSchema.GetNamespacedSettings().GetContainer();
  if (!namespacedSettings) {
    return;
  }

  for (const TfToken &name : namespacedSettings->GetNames()) {
    // Only settings in the cycles namespace, and only runtime-changeable
    // ones: device, threads and interactive are baked into SessionParams
    // at delegate creation and cannot be changed afterwards.
    const std::string &nameString = name.GetString();
    if (nameString.rfind("cycles:", 0) != 0 ||
        name == HdCyclesRenderSettingsTokens->device ||
        name == HdCyclesRenderSettingsTokens->threads ||
        name == HdCyclesRenderSettingsTokens->interactive)
    {
      continue;
    }

    const HdSampledDataSourceHandle setting =
        HdSampledDataSource::Cast(namespacedSettings->Get(name));
    if (!setting) {
      continue;
    }

    const VtValue value = setting->GetValue(0);
    if (value.IsEmpty()) {
      continue;
    }

    // Apply only actual changes: Update() runs on every flagged sync, and
    // SetRenderSetting can restart the render (e.g. a new sample budget).
    const auto it = _appliedRenderSettings.find(name);
    if (it != _appliedRenderSettings.end() && it->second == value) {
      continue;
    }

    _appliedRenderSettings[name] = value;
    SetRenderSetting(name, value);
  }
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
