/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef CYCLES_HYDRA_MULTILEVEL_STANDALONE_MAIN
#  include <cmath>
#  include <cstdio>
#  include <cstdlib>
#  include <cstring>
#  include <iostream>
#  include <memory>
#  include <sstream>
#  include <string>
#  include <thread>
#  include <vector>
#else
#  include <thread>
#  include <gtest/gtest.h>
#endif

#include "bvh/bvh.h"
#ifdef WITH_EMBREE
#  include <embree4/rtcore_config.h>
#endif
#include "device/device.h"
#include "scene/attribute.h"
#include "scene/shader.h"
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/geometry.h"
#include "scene/instance_group.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "session/buffers.h"
#include "session/output_driver.h"
#include "session/session.h"
#include "util/progress.h"
#include "util/transform.h"

#ifdef CYCLES_HAS_HYDRA_SESSION
#  include "hydra/instancer.h"
#  include "hydra/material.h"
#  include "hydra/render_delegate.h"
#  include "hydra/session.h"
#  include "hydra/util.h"

#  include <pxr/base/gf/matrix4d.h>
#  include <pxr/base/gf/vec2f.h>
#  include <pxr/base/gf/vec3f.h>
#  include <pxr/base/gf/vec3i.h>
#  include <pxr/base/gf/vec4f.h>
#  include <pxr/base/vt/array.h>
#  include <pxr/imaging/hd/basisCurvesSchema.h>
#  include <pxr/imaging/hd/basisCurvesTopologySchema.h>
#  include <pxr/imaging/hd/cameraSchema.h>
#  include <pxr/imaging/hd/instancedBySchema.h>
#  include <pxr/imaging/hd/instancerTopologySchema.h>
#  include <pxr/imaging/hd/legacyTaskFactory.h>
#  include <pxr/imaging/hd/legacyTaskSchema.h>
#  include <pxr/imaging/hd/lightSchema.h>
#  include <pxr/imaging/hd/materialBindingSchema.h>
#  include <pxr/imaging/hd/materialBindingsSchema.h>
#  include <pxr/imaging/hd/materialConnectionSchema.h>
#  include <pxr/imaging/hd/materialNetworkSchema.h>
#  include <pxr/imaging/hd/materialNodeParameterSchema.h>
#  include <pxr/imaging/hd/materialNodeSchema.h>
#  include <pxr/imaging/hd/materialSchema.h>
#  include <pxr/imaging/hd/meshSchema.h>
#  include <pxr/imaging/hd/meshTopologySchema.h>
#  include <pxr/imaging/hd/primvarSchema.h>
#  include <pxr/imaging/hd/primvarsSchema.h>
#  include <pxr/imaging/hd/renderIndex.h>
#  include <pxr/imaging/hd/retainedDataSource.h>
#  include <pxr/imaging/hd/retainedSceneIndex.h>
#  include <pxr/imaging/hd/rprimCollection.h>
#  include <pxr/imaging/hd/task.h>
#  include <pxr/imaging/hd/tokens.h>
#  include <pxr/imaging/hd/xformSchema.h>
#  include <pxr/imaging/pxOsd/tokens.h>
#endif

#ifdef CYCLES_HYDRA_MULTILEVEL_STANDALONE_MAIN
namespace {

struct StandaloneTestEntry {
  const char *suite;
  const char *name;
  void (*fn)();
};

inline std::vector<StandaloneTestEntry> &standalone_tests()
{
  static std::vector<StandaloneTestEntry> tests;
  return tests;
}

inline int &standalone_failures()
{
  static int failures = 0;
  return failures;
}

struct StandaloneTestRegistrar {
  StandaloneTestRegistrar(const char *suite, const char *name, void (*fn)())
  {
    standalone_tests().push_back({suite, name, fn});
  }
};

struct StandaloneAssertStream {
  bool failed;
  std::ostringstream oss;

  StandaloneAssertStream(bool failed, const char *file, int line, const char *expr)
      : failed(failed)
  {
    if (failed) {
      oss << "FAIL " << file << ":" << line << ": " << expr;
    }
  }

  ~StandaloneAssertStream()
  {
    if (failed) {
      std::cerr << oss.str() << "\n";
      standalone_failures()++;
    }
  }

  template<typename T> StandaloneAssertStream &operator<<(const T &val)
  {
    if (failed) {
      oss << val;
    }
    return *this;
  }
};

}  // namespace

#  define TEST(suite, name) \
    static void test_##suite##_##name(); \
    static StandaloneTestRegistrar reg_##suite##_##name( \
        #suite, #name, &test_##suite##_##name); \
    static void test_##suite##_##name()

#  define EXPECT_TRUE(cond) StandaloneAssertStream(!(cond), __FILE__, __LINE__, #cond)
#  define EXPECT_FALSE(cond) StandaloneAssertStream((cond), __FILE__, __LINE__, "!(" #cond ")")
#  define EXPECT_EQ(a, b) StandaloneAssertStream(!((a) == (b)), __FILE__, __LINE__, #a " == " #b)
#  define EXPECT_NE(a, b) StandaloneAssertStream(!((a) != (b)), __FILE__, __LINE__, #a " != " #b)
#  define EXPECT_LT(a, b) StandaloneAssertStream(!((a) < (b)), __FILE__, __LINE__, #a " < " #b)
#  define EXPECT_LE(a, b) StandaloneAssertStream(!((a) <= (b)), __FILE__, __LINE__, #a " <= " #b)
#  define EXPECT_GT(a, b) StandaloneAssertStream(!((a) > (b)), __FILE__, __LINE__, #a " > " #b)
#  define EXPECT_NEAR(a, b, tol) \
    StandaloneAssertStream( \
        !(std::fabs(double(a) - double(b)) <= double(tol)), __FILE__, __LINE__, #a " ~= " #b)
#endif

CCL_NAMESPACE_BEGIN

#ifdef CYCLES_HAS_HYDRA_SESSION

namespace {

using namespace PXR_NS;

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char *name, const char *value) : _name(name)
  {
    const char *prev = std::getenv(name);
    if (prev) {
      _hadPrev = true;
      _prev = prev;
    }
#  ifdef _WIN32
    _putenv_s(name, value ? value : "");
#  else
    if (value) {
      setenv(name, value, 1);
    }
    else {
      unsetenv(name);
    }
#  endif
  }

  ~ScopedEnvVar()
  {
#  ifdef _WIN32
    _putenv_s(_name.c_str(), _hadPrev ? _prev.c_str() : "");
#  else
    if (_hadPrev) {
      setenv(_name.c_str(), _prev.c_str(), 1);
    }
    else {
      unsetenv(_name.c_str());
    }
#  endif
  }

 private:
  std::string _name;
  std::string _prev;
  bool _hadPrev = false;
};

class TestSyncTask : public HdTask {
 public:
  TestSyncTask(HdSceneDelegate * /*delegate*/, const SdfPath &id)
      : HdTask(id), _tags({HdRenderTagTokens->geometry, HdRenderTagTokens->render})
  {
  }

  void Sync(HdSceneDelegate * /*delegate*/,
            HdTaskContext * /*ctx*/,
            HdDirtyBits * /*dirtyBits*/) override
  {
  }
  void Prepare(HdTaskContext * /*ctx*/, HdRenderIndex * /*ri*/) override {}
  void Execute(HdTaskContext * /*ctx*/) override {}

  const TfTokenVector &GetRenderTags() const override
  {
    return _tags;
  }

 private:
  TfTokenVector _tags;
};

class MemoryOutputDriver : public OutputDriver {
 public:
  MemoryOutputDriver(int width, int height, std::vector<float> &outPixels)
      : _width(width), _height(height), _pixels(outPixels)
  {
    _pixels.assign(size_t(width) * size_t(height) * 4u, 0.0f);
  }

  void write_render_tile(const Tile &tile) override
  {
    std::vector<float> buf(size_t(tile.size.x) * size_t(tile.size.y) * 4u, 0.0f);
    if (!tile.get_pass_pixels("combined", 4, buf.data())) {
      return;
    }
    for (int y = 0; y < tile.size.y; ++y) {
      const int dstY = tile.offset.y + y;
      if (dstY < 0 || dstY >= _height) {
        continue;
      }
      for (int x = 0; x < tile.size.x; ++x) {
        const int dstX = tile.offset.x + x;
        if (dstX < 0 || dstX >= _width) {
          continue;
        }
        const size_t src = (size_t(y) * size_t(tile.size.x) + size_t(x)) * 4u;
        const size_t dst = (size_t(dstY) * size_t(_width) + size_t(dstX)) * 4u;
        _pixels[dst + 0] = buf[src + 0];
        _pixels[dst + 1] = buf[src + 1];
        _pixels[dst + 2] = buf[src + 2];
        _pixels[dst + 3] = buf[src + 3];
      }
    }
  }

 private:
  int _width;
  int _height;
  std::vector<float> &_pixels;
};

struct MultilevelHydraHarness {
  std::unique_ptr<HdCycles::HdCyclesDelegate> delegate;
  std::unique_ptr<HdRenderIndex> render_index;
  HdRetainedSceneIndexRefPtr scene_index;
  HdRprimCollection collection;
  SdfPath task_path;

  explicit MultilevelHydraHarness(bool background = true)
      : collection(HdTokens->geometry, HdReprSelector(HdReprTokens->smoothHull)),
        task_path("/_test/SyncTask")
  {
    HdRenderSettingsMap settings;
    settings[HdCycles::HdCyclesRenderSettingsTokens->device] = VtValue(std::string("CPU"));
    settings[HdCycles::HdCyclesRenderSettingsTokens->threads] = VtValue(1);
    delegate = std::make_unique<HdCycles::HdCyclesDelegate>(settings);
    hd_session()->session->params.background = background;
    hd_session()->session->params.threads = 1;
    hd_session()->session->scene->params.background = background;
    render_index.reset(HdRenderIndex::New(delegate.get(), {}));
    scene_index = HdRetainedSceneIndex::New();

    const TfTokenVector render_tags = {HdRenderTagTokens->geometry, HdRenderTagTokens->render};
    HdContainerDataSourceHandle task_ds =
        HdLegacyTaskSchema::Builder()
            .SetFactory(HdRetainedTypedSampledDataSource<HdLegacyTaskFactorySharedPtr>::New(
                HdMakeLegacyTaskFactory<TestSyncTask>()))
            .SetCollection(HdRetainedTypedSampledDataSource<HdRprimCollection>::New(collection))
            .SetRenderTags(HdRetainedTypedSampledDataSource<TfTokenVector>::New(render_tags))
            .Build();
    scene_index->AddPrims({{task_path,
                            HdPrimTypeTokens->task,
                            HdRetainedContainerDataSource::New(
                                HdLegacyTaskSchema::GetSchemaToken(), task_ds)}});

    render_index->InsertSceneIndex(scene_index, SdfPath::AbsoluteRootPath(), false);
  }

  HdCycles::HdCyclesSession *hd_session() const
  {
    return static_cast<HdCycles::HdCyclesSession *>(delegate->GetRenderParam());
  }

  Scene *scene() const
  {
    return hd_session()->session->scene.get();
  }

  void sync_all()
  {
    render_index->EnqueueCollectionToSync(collection);
    HdTaskContext ctx;
    HdTaskSharedPtrVector tasks;
    if (HdTaskSharedPtr const &task = render_index->GetTask(task_path)) {
      tasks.push_back(task);
    }
    render_index->SyncAll(&tasks, &ctx);
    delegate->CommitResources(&render_index->GetChangeTracker());
  }
};

/* Time-sampled typed data source linearly interpolating between v0 at t0 and v1 at t1. */
template<typename T>
class LinearSampledDataSource final : public HdTypedSampledDataSource<T> {
 public:
  using Time = HdSampledDataSource::Time;
  HD_DECLARE_DATASOURCE(LinearSampledDataSource<T>);

  LinearSampledDataSource(float t0, T v0, float t1, T v1)
      : _t0(t0), _v0(std::move(v0)), _t1(t1), _v1(std::move(v1))
  {
  }

  VtValue GetValue(Time shutterOffset) override
  {
    return VtValue(GetTypedValue(shutterOffset));
  }

  T GetTypedValue(Time shutterOffset) override
  {
    if (_t1 <= _t0) {
      return _v0;
    }
    const float u = std::max(0.0f, std::min(1.0f, (shutterOffset - _t0) / (_t1 - _t0)));
    return interpolate(_v0, _v1, u);
  }

  bool GetContributingSampleTimesForInterval(Time /*startTime*/,
                                             Time /*endTime*/,
                                             std::vector<Time> *outSampleTimes) override
  {
    if (outSampleTimes) {
      *outSampleTimes = {_t0, _t1};
    }
    return true;
  }

 private:
  static GfMatrix4d interpolate(const GfMatrix4d &a, const GfMatrix4d &b, float u)
  {
    GfMatrix4d out(1.0);
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) {
        out[r][c] = a[r][c] * (1.0 - double(u)) + b[r][c] * double(u);
      }
    }
    return out;
  }

  static VtVec3fArray interpolate(const VtVec3fArray &a, const VtVec3fArray &b, float u)
  {
    VtVec3fArray out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
      const GfVec3f &vb = (i < b.size()) ? b[i] : a[i];
      out[i] = a[i] * (1.0f - u) + vb * u;
    }
    return out;
  }

  float _t0;
  T _v0;
  float _t1;
  T _v1;
};

HdContainerDataSourceHandle make_material_bindings_ds(const SdfPath &matPath)
{
  if (matPath.IsEmpty()) {
    return nullptr;
  }
  const TfToken purpose = HdMaterialBindingsSchemaTokens->allPurpose;
  HdDataSourceBaseHandle binding = HdMaterialBindingSchema::Builder()
                                       .SetPath(HdRetainedTypedSampledDataSource<SdfPath>::New(
                                           matPath))
                                       .Build();
  return HdMaterialBindingsSchema::BuildRetained(1, &purpose, &binding);
}

HdContainerDataSourceHandle make_material_overrides_leaf_ds(bool hasExplicitBinding)
{
  return HdRetainedContainerDataSource::New(
      TfToken("hasExplicitBinding"),
      HdRetainedTypedSampledDataSource<bool>::New(hasExplicitBinding));
}

HdContainerDataSourceHandle make_material_overrides_instancer_ds(
    const SdfPath &groupMat,
    int groupStrength,
    const VtArray<SdfPath> *perInstMats = nullptr,
    int perInstStrength = 0)
{
  std::vector<TfToken> names;
  std::vector<HdDataSourceBaseHandle> values;
  if (!groupMat.IsEmpty()) {
    names.push_back(TfToken("groupMaterial"));
    values.push_back(HdRetainedTypedSampledDataSource<SdfPath>::New(groupMat));
    names.push_back(TfToken("groupStrength"));
    values.push_back(HdRetainedTypedSampledDataSource<int>::New(groupStrength));
  }
  if (perInstMats && !perInstMats->empty()) {
    names.push_back(TfToken("perInstanceMaterials"));
    values.push_back(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(*perInstMats));
    names.push_back(TfToken("perInstanceStrength"));
    values.push_back(HdRetainedTypedSampledDataSource<int>::New(perInstStrength));
  }
  return HdRetainedContainerDataSource::New(names.size(), names.data(), values.data());
}

HdContainerDataSourceHandle make_light_linking_ds(bool hasReceiver,
                                                  int receiverSet,
                                                  bool hasBlocker = false,
                                                  int blockerSet = 0)
{
  std::vector<TfToken> names;
  std::vector<HdDataSourceBaseHandle> values;
  if (hasReceiver) {
    names.push_back(TfToken("receiverLightSet"));
    values.push_back(HdRetainedTypedSampledDataSource<int>::New(receiverSet));
  }
  if (hasBlocker) {
    names.push_back(TfToken("blockerShadowSet"));
    values.push_back(HdRetainedTypedSampledDataSource<int>::New(blockerSet));
  }
  return HdRetainedContainerDataSource::New(names.size(), names.data(), values.data());
}

HdContainerDataSourceHandle make_diffuse_material_ds(const GfVec3f &color,
                                                     const char *attrName = nullptr)
{
  std::vector<TfToken> nodeNames;
  std::vector<HdDataSourceBaseHandle> nodeValues;

  std::vector<TfToken> bsdfParamNames;
  std::vector<HdDataSourceBaseHandle> bsdfParamVals;
  std::vector<TfToken> bsdfConnNames;
  std::vector<HdDataSourceBaseHandle> bsdfConnVals;

  if (attrName) {
    nodeNames.push_back(TfToken("attr"));
    const TfToken attrPNames[] = {TfToken("attribute")};
    const HdDataSourceBaseHandle attrPVals[] = {
        HdMaterialNodeParameterSchema::Builder()
            .SetValue(HdRetainedTypedSampledDataSource<std::string>::New(std::string(attrName)))
            .Build()};
    nodeValues.push_back(
        HdMaterialNodeSchema::Builder()
            .SetNodeIdentifier(HdRetainedTypedSampledDataSource<TfToken>::New(
                TfToken("cycles_attribute")))
            .SetParameters(HdMaterialNodeParameterContainerSchema::BuildRetained(
                1, attrPNames, attrPVals))
            .Build());

    bsdfConnNames.push_back(TfToken("Color"));
    const HdDataSourceBaseHandle connElems[] = {
        HdMaterialConnectionSchema::Builder()
            .SetUpstreamNodePath(
                HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("attr")))
            .SetUpstreamNodeOutputName(
                HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("Color")))
            .Build()};
    bsdfConnVals.push_back(HdRetainedSmallVectorDataSource::New(1, connElems));
  }
  else {
    bsdfParamNames.push_back(TfToken("Color"));
    bsdfParamVals.push_back(
        HdMaterialNodeParameterSchema::Builder()
            .SetValue(HdRetainedTypedSampledDataSource<GfVec3f>::New(color))
            .Build());
  }

  nodeNames.push_back(TfToken("bsdf"));
  nodeValues.push_back(
      HdMaterialNodeSchema::Builder()
          .SetNodeIdentifier(
              HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("cycles_diffuse_bsdf")))
          .SetParameters(HdMaterialNodeParameterContainerSchema::BuildRetained(
              bsdfParamNames.size(), bsdfParamNames.data(), bsdfParamVals.data()))
          .SetInputConnections(HdMaterialConnectionVectorContainerSchema::BuildRetained(
              bsdfConnNames.size(), bsdfConnNames.data(), bsdfConnVals.data()))
          .Build());

  const TfToken termNames[] = {HdMaterialTerminalTokens->surface};
  const HdDataSourceBaseHandle termVals[] = {
      HdMaterialConnectionSchema::Builder()
          .SetUpstreamNodePath(HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("bsdf")))
          .SetUpstreamNodeOutputName(
              HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("BSDF")))
          .Build()};

  HdContainerDataSourceHandle network =
      HdMaterialNetworkSchema::Builder()
          .SetNodes(HdMaterialNodeContainerSchema::BuildRetained(
              nodeNames.size(), nodeNames.data(), nodeValues.data()))
          .SetTerminals(HdMaterialConnectionContainerSchema::BuildRetained(
              1, termNames, termVals))
          .Build();

  const TfToken ctxNames[] = {TfToken("cycles")};
  const HdDataSourceBaseHandle ctxVals[] = {network};
  return HdRetainedContainerDataSource::New(
      HdMaterialSchema::GetSchemaToken(),
      HdMaterialSchema::BuildRetained(1, ctxNames, ctxVals));
}

HdContainerDataSourceHandle make_uv_override_material_ds()
{
  const TfToken tcName("texcoord");
  const TfToken bsdfName("bsdf");
  const TfToken nodeNames[] = {tcName, bsdfName};

  const HdDataSourceBaseHandle connElems[] = {
      HdMaterialConnectionSchema::Builder()
          .SetUpstreamNodePath(HdRetainedTypedSampledDataSource<TfToken>::New(tcName))
          .SetUpstreamNodeOutputName(HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("UV")))
          .Build()};
  const TfToken connNames[] = {TfToken("Color")};
  const HdDataSourceBaseHandle connVals[] = {HdRetainedSmallVectorDataSource::New(1, connElems)};

  const HdDataSourceBaseHandle nodeVals[] = {
      HdMaterialNodeSchema::Builder()
          .SetNodeIdentifier(
              HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("cycles_texture_coordinate")))
          .Build(),
      HdMaterialNodeSchema::Builder()
          .SetNodeIdentifier(
              HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("cycles_diffuse_bsdf")))
          .SetInputConnections(HdMaterialConnectionVectorContainerSchema::BuildRetained(
              1, connNames, connVals))
          .Build(),
  };

  const TfToken termNames[] = {HdMaterialTerminalTokens->surface};
  const HdDataSourceBaseHandle termVals[] = {
      HdMaterialConnectionSchema::Builder()
          .SetUpstreamNodePath(HdRetainedTypedSampledDataSource<TfToken>::New(bsdfName))
          .SetUpstreamNodeOutputName(
              HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("BSDF")))
          .Build()};

  HdContainerDataSourceHandle network =
      HdMaterialNetworkSchema::Builder()
          .SetNodes(HdMaterialNodeContainerSchema::BuildRetained(2, nodeNames, nodeVals))
          .SetTerminals(HdMaterialConnectionContainerSchema::BuildRetained(1, termNames, termVals))
          .Build();

  const TfToken ctxNames[] = {TfToken("cycles")};
  const HdDataSourceBaseHandle ctxVals[] = {network};
  return HdRetainedContainerDataSource::New(
      HdMaterialSchema::GetSchemaToken(),
      HdMaterialSchema::BuildRetained(1, ctxNames, ctxVals));
}

HdContainerDataSourceHandle make_quad_mesh_ds(const SdfPath &matPath,
                                              bool hasExplicitBinding,
                                              const SdfPath &instancerPath,
                                              HdMatrixDataSourceHandle xformDs,
                                              bool includeUV = false,
                                              float halfSize = 0.45f)
{
  const VtIntArray counts = {4};
  const VtIntArray indices = {0, 1, 2, 3};
  const VtVec3fArray points = {
      GfVec3f(-halfSize, -halfSize, 0.0f),
      GfVec3f(halfSize, -halfSize, 0.0f),
      GfVec3f(halfSize, halfSize, 0.0f),
      GfVec3f(-halfSize, halfSize, 0.0f),
  };

  std::vector<TfToken> pvNames = {HdTokens->points};
  std::vector<HdDataSourceBaseHandle> pvVals = {
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(points))
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->vertex))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->point))
          .Build()};

  if (includeUV) {
    const VtVec2fArray uvs = {
        GfVec2f(0.0f, 0.0f),
        GfVec2f(1.0f, 0.0f),
        GfVec2f(1.0f, 1.0f),
        GfVec2f(0.0f, 1.0f),
    };
    pvNames.push_back(TfToken("st"));
    pvVals.push_back(
        HdPrimvarSchema::Builder()
            .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec2fArray>::New(uvs))
            .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
                HdPrimvarSchemaTokens->faceVarying))
            .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(
                HdPrimvarRoleTokens->textureCoordinate))
            .Build());
  }

  std::vector<TfToken> names;
  std::vector<HdDataSourceBaseHandle> values;

  names.push_back(HdMeshSchema::GetSchemaToken());
  values.push_back(
      HdMeshSchema::Builder()
          .SetTopology(
              HdMeshTopologySchema::Builder()
                  .SetFaceVertexCounts(HdRetainedTypedSampledDataSource<VtIntArray>::New(counts))
                  .SetFaceVertexIndices(HdRetainedTypedSampledDataSource<VtIntArray>::New(indices))
                  .SetOrientation(HdRetainedTypedSampledDataSource<TfToken>::New(
                      HdTokens->rightHanded))
                  .Build())
          .SetSubdivisionScheme(
              HdRetainedTypedSampledDataSource<TfToken>::New(PxOsdOpenSubdivTokens->none))
          .Build());

  names.push_back(HdPrimvarsSchema::GetSchemaToken());
  values.push_back(
      HdPrimvarsSchema::BuildRetained(pvNames.size(), pvNames.data(), pvVals.data()));

  names.push_back(HdXformSchema::GetSchemaToken());
  values.push_back(HdXformSchema::Builder().SetMatrix(xformDs).Build());

  if (!matPath.IsEmpty()) {
    names.push_back(HdMaterialBindingsSchema::GetSchemaToken());
    values.push_back(make_material_bindings_ds(matPath));
  }

  names.push_back(TfToken("cycles:materialOverrides"));
  values.push_back(make_material_overrides_leaf_ds(hasExplicitBinding));

  if (!instancerPath.IsEmpty()) {
    names.push_back(HdInstancedBySchema::GetSchemaToken());
    values.push_back(HdInstancedBySchema::Builder()
                         .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
                             VtArray<SdfPath>{instancerPath}))
                         .Build());
  }

  return HdRetainedContainerDataSource::New(names.size(), names.data(), values.data());
}

HdContainerDataSourceHandle make_curves_ds(bool hasExplicitBinding,
                                           const SdfPath &instancerPath,
                                           HdMatrixDataSourceHandle xformDs)
{
  const VtIntArray counts = {2};
  const VtVec3fArray points = {GfVec3f(-0.35f, -0.35f, 0.0f), GfVec3f(0.35f, 0.35f, 0.0f)};
  const VtFloatArray widths = {0.22f};

  const TfToken pvNames[] = {HdTokens->points, HdTokens->widths};
  const HdDataSourceBaseHandle pvVals[] = {
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(points))
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->vertex))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->point))
          .Build(),
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtFloatArray>::New(widths))
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->constant))
          .Build(),
  };

  const TfToken names[] = {
      HdBasisCurvesSchema::GetSchemaToken(),
      HdPrimvarsSchema::GetSchemaToken(),
      HdXformSchema::GetSchemaToken(),
      TfToken("cycles:materialOverrides"),
      HdInstancedBySchema::GetSchemaToken(),
  };
  const HdDataSourceBaseHandle values[] = {
      HdBasisCurvesSchema::Builder()
          .SetTopology(
              HdBasisCurvesTopologySchema::Builder()
                  .SetCurveVertexCounts(HdRetainedTypedSampledDataSource<VtIntArray>::New(counts))
                  .SetType(HdRetainedTypedSampledDataSource<TfToken>::New(HdTokens->linear))
                  .SetBasis(HdRetainedTypedSampledDataSource<TfToken>::New(HdTokens->bezier))
                  .SetWrap(HdRetainedTypedSampledDataSource<TfToken>::New(HdTokens->nonperiodic))
                  .Build())
          .Build(),
      HdPrimvarsSchema::BuildRetained(2, pvNames, pvVals),
      HdXformSchema::Builder().SetMatrix(xformDs).Build(),
      make_material_overrides_leaf_ds(hasExplicitBinding),
      HdInstancedBySchema::Builder()
          .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
              VtArray<SdfPath>{instancerPath}))
          .Build(),
  };
  return HdRetainedContainerDataSource::New(5, names, values);
}

HdContainerDataSourceHandle make_points_ds(bool hasExplicitBinding,
                                           const SdfPath &instancerPath,
                                           HdMatrixDataSourceHandle xformDs)
{
  const VtVec3fArray points = {GfVec3f(0.0f, 0.0f, 0.0f)};
  const VtFloatArray widths = {0.55f};

  const TfToken pvNames[] = {HdTokens->points, HdTokens->widths};
  const HdDataSourceBaseHandle pvVals[] = {
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(points))
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->vertex))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->point))
          .Build(),
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtFloatArray>::New(widths))
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->constant))
          .Build(),
  };

  const TfToken names[] = {
      HdPrimvarsSchema::GetSchemaToken(),
      HdXformSchema::GetSchemaToken(),
      TfToken("cycles:materialOverrides"),
      HdInstancedBySchema::GetSchemaToken(),
  };
  const HdDataSourceBaseHandle values[] = {
      HdPrimvarsSchema::BuildRetained(2, pvNames, pvVals),
      HdXformSchema::Builder().SetMatrix(xformDs).Build(),
      make_material_overrides_leaf_ds(hasExplicitBinding),
      HdInstancedBySchema::Builder()
          .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
              VtArray<SdfPath>{instancerPath}))
          .Build(),
  };
  return HdRetainedContainerDataSource::New(4, names, values);
}

HdContainerDataSourceHandle make_emission_material_ds(const GfVec3f &color, float strength)
{
  const TfToken emName("em");
  const TfToken pNames[] = {TfToken("Color"), TfToken("Strength")};
  const HdDataSourceBaseHandle pVals[] = {
      HdMaterialNodeParameterSchema::Builder()
          .SetValue(HdRetainedTypedSampledDataSource<GfVec3f>::New(color))
          .Build(),
      HdMaterialNodeParameterSchema::Builder()
          .SetValue(HdRetainedTypedSampledDataSource<float>::New(strength))
          .Build()};
  const TfToken nodeNames[] = {emName};
  const HdDataSourceBaseHandle nodeVals[] = {
      HdMaterialNodeSchema::Builder()
          .SetNodeIdentifier(
              HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("cycles_emission")))
          .SetParameters(HdMaterialNodeParameterContainerSchema::BuildRetained(2, pNames, pVals))
          .Build()};
  const TfToken termNames[] = {HdMaterialTerminalTokens->surface};
  const HdDataSourceBaseHandle termVals[] = {
      HdMaterialConnectionSchema::Builder()
          .SetUpstreamNodePath(HdRetainedTypedSampledDataSource<TfToken>::New(emName))
          .SetUpstreamNodeOutputName(
              HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("Emission")))
          .Build()};
  HdContainerDataSourceHandle network =
      HdMaterialNetworkSchema::Builder()
          .SetNodes(HdMaterialNodeContainerSchema::BuildRetained(1, nodeNames, nodeVals))
          .SetTerminals(HdMaterialConnectionContainerSchema::BuildRetained(1, termNames, termVals))
          .Build();
  const TfToken ctxNames[] = {TfToken("cycles")};
  const HdDataSourceBaseHandle ctxVals[] = {network};
  return HdRetainedContainerDataSource::New(
      HdMaterialSchema::GetSchemaToken(),
      HdMaterialSchema::BuildRetained(1, ctxNames, ctxVals));
}

HdContainerDataSourceHandle make_instancer_ds_ex(
    const VtArray<SdfPath> &prototypes,
    const std::vector<VtIntArray> &protoIndices,
    HdSampledDataSourceHandle translationsDs,
    const VtVec3fArray *displayColors = nullptr,
    const SdfPath &parentInstancer = SdfPath(),
    HdMatrixDataSourceHandle xformDs = nullptr,
    HdContainerDataSourceHandle materialOverridesDs = nullptr,
    HdContainerDataSourceHandle lightLinkingDs = nullptr,
    const VtBoolArray *mask = nullptr)
{
  std::vector<HdDataSourceBaseHandle> protoIdxDs;
  protoIdxDs.reserve(protoIndices.size());
  for (const VtIntArray &arr : protoIndices) {
    protoIdxDs.push_back(HdRetainedTypedSampledDataSource<VtIntArray>::New(arr));
  }

  std::vector<TfToken> pvNames = {HdInstancerTokens->instanceTranslations};
  std::vector<HdDataSourceBaseHandle> pvVals = {
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(translationsDs)
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->instance))
          .Build()};

  if (displayColors && !displayColors->empty()) {
    pvNames.push_back(HdTokens->displayColor);
    pvVals.push_back(
        HdPrimvarSchema::Builder()
            .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(*displayColors))
            .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
                HdPrimvarSchemaTokens->instance))
            .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->color))
            .Build());
  }

  std::vector<TfToken> names;
  std::vector<HdDataSourceBaseHandle> values;

  names.push_back(HdInstancerTopologySchema::GetSchemaToken());
  values.push_back(
      HdInstancerTopologySchema::Builder()
          .SetPrototypes(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(prototypes))
          .SetInstanceIndices(HdRetainedSmallVectorDataSource::New(
              protoIdxDs.size(), protoIdxDs.data()))
          .SetMask(mask ? HdRetainedTypedSampledDataSource<VtBoolArray>::New(*mask) : nullptr)
          .Build());

  names.push_back(HdPrimvarsSchema::GetSchemaToken());
  values.push_back(
      HdPrimvarsSchema::BuildRetained(pvNames.size(), pvNames.data(), pvVals.data()));

  names.push_back(HdXformSchema::GetSchemaToken());
  values.push_back(
      HdXformSchema::Builder()
          .SetMatrix(xformDs ? xformDs :
                               HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))
          .Build());

  if (!parentInstancer.IsEmpty()) {
    names.push_back(HdInstancedBySchema::GetSchemaToken());
    values.push_back(HdInstancedBySchema::Builder()
                         .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
                             VtArray<SdfPath>{parentInstancer}))
                         .Build());
  }

  if (materialOverridesDs) {
    names.push_back(TfToken("cycles:materialOverrides"));
    values.push_back(materialOverridesDs);
  }

  if (lightLinkingDs) {
    names.push_back(TfToken("cycles:lightLinking"));
    values.push_back(lightLinkingDs);
  }

  return HdRetainedContainerDataSource::New(names.size(), names.data(), values.data());
}

void setup_camera_and_lights(Scene *scene)
{
  const int width = 64;
  const int height = 64;

  Camera *cam = scene->camera;
  cam->set_full_width(width);
  cam->set_full_height(height);
  cam->set_camera_type(CAMERA_ORTHOGRAPHIC);
  cam->set_viewplane_left(-4.2f);
  cam->set_viewplane_right(4.2f);
  cam->set_viewplane_bottom(-4.2f);
  cam->set_viewplane_top(4.2f);
  cam->set_matrix(transform_translate(make_float3(0.0f, 0.0f, 10.0f)) *
                  transform_rotate(M_PI_F, make_float3(0.0f, 1.0f, 0.0f)));
  cam->set_nearclip(0.1f);
  cam->set_farclip(100.0f);
  cam->set_shuttertime(0.5f);
  cam->tag_modified();

  /* Black background so light linking differences stand out sharply. */
  for (ShaderNode *node : scene->default_background->graph->nodes) {
    if (node->is_a(BackgroundNode::get_node_type())) {
      static_cast<BackgroundNode *>(node)->set_color(make_float3(0.0f, 0.0f, 0.0f));
    }
  }
  scene->background->set_shader(scene->default_background);
  scene->background->set_transparent(false);
  scene->background->tag_update(scene);

  /* Two distinct lights for light-linking verification:
   * - Light 0 (warm white/reddish) in set 0 only (bit 0).
   * - Light 1 (cool cyan) in set 1 only (bit 1). */
  auto add_point_light = [&](const char *name,
                             const float3 pos,
                             const float3 color,
                             const float strength,
                             const uint64_t membership) {
    Shader *sh = scene->create_node<Shader>();
    sh->name = ustring(name);
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    EmissionNode *em = g->create_node<EmissionNode>();
    em->set_color(color);
    em->set_strength(1.0f);
    g->connect(em->output("Emission"), g->output()->input("Surface"));
    sh->set_graph(std::move(g));
    sh->tag_update(scene);

    PointLight *light = scene->create_node<PointLight>();
    light->name = ustring(name);
    light->set_strength(make_float3(strength, strength, strength));
    light->set_radius(0.25f);
    array<Node *> used(1);
    used[0] = sh;
    sh->tag_used(scene);
    light->set_used_shaders(used);
    light->tag_update(scene);

    Object *ob = scene->create_node<Object>();
    ob->name = ustring(name);
    ob->set_geometry(light);
    ob->set_tfm(transform_translate(pos));
    ob->set_light_set_membership(membership);
    ob->tag_update(scene);
  };

  add_point_light("/Lights/WarmSet0", make_float3(-2.0f, 2.0f, 6.0f), make_float3(1.0f, 0.85f, 0.7f),
                  140.0f, 1ULL << 0);
  add_point_light("/Lights/CoolSet1", make_float3(2.0f, -2.0f, 6.0f), make_float3(0.5f, 0.9f, 1.0f),
                  160.0f, 1ULL << 1);
  scene->light_manager->tag_update(scene, LightManager::UPDATE_ALL);
}

InstanceGroup *find_instance_group(Scene *scene, const SdfPath &path)
{
  const ustring target(path.GetString());
  for (InstanceGroup *g : scene->instance_groups) {
    if (g && g->name == target) {
      return g;
    }
  }
  return nullptr;
}

std::vector<float> render_scene_cpu(const bool enableMultilevel,
                                    size_t &outInstanceGroupCount,
                                    uint64_t &outKernelFeatures,
                                    int &outMaxDepth,
                                    size_t &outEntryCount,
                                    size_t &outMotionCount)
{
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", enableMultilevel ? "1" : "0");

  MultilevelHydraHarness h(true);
  h.delegate->SetRenderSetting(TfToken("cycles:motion_blur"), VtValue(true));
  h.delegate->SetRenderSetting(TfToken("cycles:shutter_open"), VtValue(-0.25f));
  h.delegate->SetRenderSetting(TfToken("cycles:shutter_close"), VtValue(0.25f));
  h.delegate->SetRenderSetting(TfToken("cycles:motion_steps"), VtValue(3));

  const SdfPath matExplicit("/World/MatProtoExplicit");
  const SdfPath matWeak("/World/MatWeak");
  const SdfPath matStrong("/World/MatStrong");

  const SdfPath instRoot("/World/InstRoot");
  const SdfPath instMid("/World/InstMid");
  const SdfPath instLeaf("/World/InstLeaf");

  const SdfPath protoMesh("/World/ProtoMesh");
  const SdfPath protoHair("/World/ProtoHair");
  const SdfPath protoPoints("/World/ProtoPoints");

  /* Leaf mesh has animated _geomTransform across [-0.25, +0.25]. */
  GfMatrix4d meshM0(1.0);
  meshM0.SetTranslate(GfVec3d(-0.08, 0.0, 0.0));
  GfMatrix4d meshM1(1.0);
  meshM1.SetTranslate(GfVec3d(0.08, 0.0, 0.0));
  auto meshXformDs = LinearSampledDataSource<GfMatrix4d>::New(-0.25f, meshM0, 0.25f, meshM1);
  auto idXformDs = HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0));

  /* InstMid has animated instanceTranslations across [-0.25, +0.25]. */
  const VtVec3fArray midT0 = {GfVec3f(-1.2f, -0.08f, 0.0f), GfVec3f(1.2f, 0.08f, 0.0f)};
  const VtVec3fArray midT1 = {GfVec3f(-1.2f, 0.08f, 0.0f), GfVec3f(1.2f, -0.08f, 0.0f)};
  auto midTransDs = LinearSampledDataSource<VtVec3fArray>::New(-0.25f, midT0, 0.25f, midT1);

  const VtVec3fArray rootTrans = {GfVec3f(0.0f, -1.7f, 0.0f), GfVec3f(0.0f, 1.7f, 0.0f)};
  const VtArray<SdfPath> rootPerInstMats = {matStrong, SdfPath()};

  const VtVec3fArray leafTrans = {
      GfVec3f(-0.75f, 0.0f, 0.0f),
      GfVec3f(0.0f, 0.0f, 0.0f),
      GfVec3f(0.75f, 0.0f, 0.0f),
  };
  const VtVec3fArray leafColors = {
      GfVec3f(0.95f, 0.25f, 0.15f),
      GfVec3f(0.9f, 0.85f, 0.1f),
      GfVec3f(0.75f, 0.2f, 0.9f),
  };

  h.scene_index->AddPrims({
      {matExplicit, HdPrimTypeTokens->material, make_diffuse_material_ds(GfVec3f(0.15f, 0.3f, 0.9f))},
      {matWeak, HdPrimTypeTokens->material, make_diffuse_material_ds(GfVec3f(0.15f, 0.85f, 0.25f))},
      {matStrong,
       HdPrimTypeTokens->material,
       make_diffuse_material_ds(GfVec3f(1.0f, 1.0f, 1.0f), "displayColor")},

      {instRoot,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {instMid},
           {{0, 1}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(rootTrans),
           nullptr,
           SdfPath(),
           nullptr,
           make_material_overrides_instancer_ds(SdfPath(), 0, &rootPerInstMats, 1),
           nullptr)},
      {instMid,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {instLeaf},
           {{0, 1}},
           midTransDs,
           nullptr,
           instRoot,
           nullptr,
           nullptr,
           make_light_linking_ds(true, 1))},
      {instLeaf,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {protoMesh, protoHair, protoPoints},
           {{0}, {1}, {2}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(leafTrans),
           &leafColors,
           instMid,
           nullptr,
           make_material_overrides_instancer_ds(matWeak, 0),
           nullptr)},

      {protoMesh,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(matExplicit, true, instLeaf, meshXformDs)},
      {protoHair,
       HdPrimTypeTokens->basisCurves,
       make_curves_ds(false, instLeaf, idXformDs)},
      {protoPoints,
       HdPrimTypeTokens->points,
       make_points_ds(false, instLeaf, idXformDs)},
  });

  h.sync_all();

  Scene *scene = h.scene();
  Session *session = h.hd_session()->session;
  setup_camera_and_lights(scene);

  Integrator *integrator = scene->integrator;
  integrator->set_seed(0);
  integrator->set_use_adaptive_sampling(false);
  integrator->set_use_denoise(false);
  integrator->set_max_bounce(2);
  integrator->set_max_diffuse_bounce(1);
  integrator->set_motion_blur(true);
  integrator->tag_update(scene, Integrator::UPDATE_ALL);

  Pass *combined = scene->create_node<Pass>();
  combined->set_type(PASS_COMBINED);
  combined->set_name(ustring("combined"));

  const int width = 64;
  const int height = 64;
  std::vector<float> pixels;
  session->set_output_driver(make_unique<MemoryOutputDriver>(width, height, pixels));
  session->params.samples = 16;
  session->params.threads = 1;
  session->params.headless = true;
  session->params.background = true;

  BufferParams buffer_params;
  buffer_params.width = width;
  buffer_params.height = height;
  buffer_params.full_width = width;
  buffer_params.full_height = height;

  session->reset(session->params, buffer_params);
  session->start();
  session->wait();

  outInstanceGroupCount = scene->instance_groups.size();
  outKernelFeatures = scene->dscene.data.kernel_features;
  outMaxDepth = scene->dscene.data.bvh.max_instance_depth;
  outEntryCount = scene->dscene.instance_entries.size();
  outMotionCount = scene->dscene.instance_motion.size();

  if (enableMultilevel) {
    InstanceGroup *rootGroup = find_instance_group(scene, instRoot);
    InstanceGroup *midGroup = find_instance_group(scene, instMid);
    InstanceGroup *leafGroup = find_instance_group(scene, instLeaf);
    EXPECT_NE(rootGroup, nullptr);
    EXPECT_NE(midGroup, nullptr);
    EXPECT_NE(leafGroup, nullptr);
    if (rootGroup && !rootGroup->entries.empty()) {
      EXPECT_EQ(rootGroup->entries[0].shader_override_strength, uint8_t(1));
      EXPECT_EQ(rootGroup->entries[0].instance_shader_overrides.size(), 2u);
      EXPECT_NE(rootGroup->entries[0].instance_shader_overrides[0], nullptr);
      EXPECT_EQ(rootGroup->entries[0].instance_shader_overrides[1], nullptr);
    }
    if (midGroup && !midGroup->entries.empty()) {
      EXPECT_TRUE(midGroup->entries[0].has_receiver_light_set_override);
      EXPECT_EQ(midGroup->entries[0].receiver_light_set, 1u);
    }
    if (leafGroup && !leafGroup->entries.empty()) {
      EXPECT_EQ(leafGroup->entries[0].shader_override_strength, uint8_t(0));
      EXPECT_NE(leafGroup->entries[0].group_shader_override, nullptr);
      const Attribute *dc = leafGroup->entries[0].attributes.find(ustring("displayColor"));
      EXPECT_NE(dc, nullptr);
      if (dc) {
        EXPECT_EQ(dc->element, ATTR_ELEMENT_INSTANCE_ARRAY);
      }
    }
  }
  return pixels;
}

}  // namespace

TEST(HdCyclesMultilevel, NestedPointInstancerRenderMatchesFlattenedReference)
{
  size_t mlGroups = 0, flatGroups = 0;
  uint64_t mlFeatures = 0, flatFeatures = 0;
  int mlDepth = 0, flatDepth = 0;
  size_t mlEntries = 0, flatEntries = 0;
  size_t mlMotion = 0, flatMotion = 0;

  const std::vector<float> mlPixels = render_scene_cpu(
      true, mlGroups, mlFeatures, mlDepth, mlEntries, mlMotion);
  const std::vector<float> flatPixels = render_scene_cpu(
      false, flatGroups, flatFeatures, flatDepth, flatEntries, flatMotion);

  const int expectedMlDepth =
#ifdef WITH_EMBREE
      std::min(3, int(RTC_MAX_INSTANCE_LEVEL_COUNT));
#else
      3;
#endif
  EXPECT_EQ(mlGroups, 3u);
  EXPECT_TRUE((mlFeatures & KERNEL_FEATURE_MULTILEVEL_INSTANCING) != 0);
  EXPECT_EQ(mlDepth, expectedMlDepth);
  EXPECT_GT(mlEntries, 0u);
  EXPECT_GT(mlMotion, 0u);

  EXPECT_EQ(flatGroups, 0u);
  EXPECT_TRUE((flatFeatures & KERNEL_FEATURE_MULTILEVEL_INSTANCING) == 0);
  EXPECT_EQ(flatDepth, 0);
  EXPECT_EQ(flatEntries, 0u);

  EXPECT_EQ(mlPixels.size(), flatPixels.size());
  double sqErrSum = 0.0;
  double maxDiff = 0.0;
  size_t nonZeroPixels = 0;
  const size_t numPixels = mlPixels.size() / 4u;
  double maxR = 0.0, maxG = 0.0, maxB = 0.0;
  for (size_t p = 0; p < numPixels; ++p) {
    float lum = 0.0f;
    maxR = std::max(maxR, double(mlPixels[p * 4u + 0]));
    maxG = std::max(maxG, double(mlPixels[p * 4u + 1]));
    maxB = std::max(maxB, double(mlPixels[p * 4u + 2]));
    for (size_t c = 0; c < 3; ++c) {
      const double a = mlPixels[p * 4u + c];
      const double b = flatPixels[p * 4u + c];
      const double d = std::fabs(a - b);
      sqErrSum += d * d;
      if (d > maxDiff) {
        maxDiff = d;
      }
      lum += float(a);
    }
    if (lum > 1e-4f) {
      nonZeroPixels++;
    }
  }
  const double rmse = std::sqrt(sqErrSum / double(numPixels * 3u));
  std::cout << "NestedPointInstancerRenderMatchesFlattenedReference: RMSE=" << rmse
            << " maxDiff=" << maxDiff << " nonZeroPixels=" << nonZeroPixels
            << " maxRGB=(" << maxR << "," << maxG << "," << maxB << ")\n";
  EXPECT_GT(nonZeroPixels, 200u);
  EXPECT_GT(maxR, 0.05);
  EXPECT_GT(maxG, 0.05);
  EXPECT_GT(maxB, 0.05);
  EXPECT_LT(rmse, 1e-3);
}

TEST(HdCyclesMultilevel, ParentTransformDragTriggersPartialRefitOnly)
{
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", "1");
  MultilevelHydraHarness h(true);

  const SdfPath parentPath("/World/ParentInst");
  const SdfPath childPath("/World/ChildInst");
  const SdfPath protoPath("/World/ProtoMesh");

  GfMatrix4d parentM0(1.0);
  GfMatrix4d parentM1(1.0);
  parentM1.SetTranslate(GfVec3d(2.0, 0.0, 0.0));

  const VtVec3fArray parentTrans = {GfVec3f(-1.0f, 0.0f, 0.0f), GfVec3f(1.0f, 0.0f, 0.0f)};
  const VtVec3fArray childTrans = {GfVec3f(0.0f, -0.5f, 0.0f), GfVec3f(0.0f, 0.5f, 0.0f)};

  h.scene_index->AddPrims({
      {parentPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {childPath},
           {{0, 1}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(parentTrans),
           nullptr,
           SdfPath(),
           HdRetainedTypedSampledDataSource<GfMatrix4d>::New(parentM0))},
      {childPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {protoPath},
           {{0, 1}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(childTrans),
           nullptr,
           parentPath)},
      {protoPath,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(SdfPath(),
                         false,
                         childPath,
                         HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))},
  });

  h.sync_all();

  Scene *scene = h.scene();
  Progress progress;
  {
    const HdCycles::SceneLock lock(h.hd_session());
    scene->device_update(h.hd_session()->session->device.get(), progress);
  }

  InstanceGroup *parentGroup = find_instance_group(scene, parentPath);
  InstanceGroup *childGroup = find_instance_group(scene, childPath);
  EXPECT_NE(parentGroup, nullptr);
  EXPECT_NE(childGroup, nullptr);
  if (!parentGroup || !childGroup) {
    return;
  }
  const BVH *childBvhBefore = childGroup->bvh.get();
#ifdef WITH_EMBREE
  const bool expectNestedChildBvh = (RTC_MAX_INSTANCE_LEVEL_COUNT >= 2);
#else
  const bool expectNestedChildBvh = true;
#endif
  if (expectNestedChildBvh) {
    EXPECT_NE(childBvhBefore, nullptr);
  }
  else {
    EXPECT_EQ(childBvhBefore, nullptr);
  }
  EXPECT_EQ(parentGroup->update_flags, INSTANCE_GROUP_UPDATE_NONE);
  EXPECT_EQ(childGroup->update_flags, INSTANCE_GROUP_UPDATE_NONE);

  /* Drag parent transform only. */
  h.scene_index->AddPrims({
      {parentPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {childPath},
           {{0, 1}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(parentTrans),
           nullptr,
           SdfPath(),
           HdRetainedTypedSampledDataSource<GfMatrix4d>::New(parentM1))},
  });
  h.scene_index->DirtyPrims({{parentPath, HdDataSourceLocatorSet(HdXformSchema::GetDefaultLocator())}});
  h.sync_all();

  EXPECT_TRUE((parentGroup->update_flags & TRANSFORMS_MODIFIED) != 0);
  EXPECT_EQ(childGroup->update_flags, INSTANCE_GROUP_UPDATE_NONE);

  {
    const HdCycles::SceneLock lock(h.hd_session());
    scene->device_update(h.hd_session()->session->device.get(), progress);
  }
  EXPECT_EQ(childGroup->bvh.get(), childBvhBefore);
  EXPECT_EQ(parentGroup->update_flags, INSTANCE_GROUP_UPDATE_NONE);
  EXPECT_EQ(childGroup->update_flags, INSTANCE_GROUP_UPDATE_NONE);
}

TEST(HdCyclesMultilevel, OverrideShaderTriggersPrototypeUVPopulation)
{
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", "1");
  MultilevelHydraHarness h(true);

  const SdfPath matUntextured("/World/MatUntextured");
  const SdfPath matUvOverride("/World/MatUvOverride");
  const SdfPath instPath("/World/InstUV");
  const SdfPath protoPath("/World/ProtoUV");

  const VtVec3fArray trans = {GfVec3f(0.0f, 0.0f, 0.0f), GfVec3f(2.0f, 0.0f, 0.0f)};

  h.scene_index->AddPrims({
      {matUntextured,
       HdPrimTypeTokens->material,
       make_diffuse_material_ds(GfVec3f(0.5f, 0.5f, 0.5f))},
      {matUvOverride, HdPrimTypeTokens->material, make_uv_override_material_ds()},
      {instPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {protoPath},
           {{0, 1}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(trans),
           nullptr,
           SdfPath(),
           nullptr,
           make_material_overrides_instancer_ds(matUvOverride, 1))},
      {protoPath,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(matUntextured,
                         true,
                         instPath,
                         HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)),
                         true)},
  });

  h.sync_all();

  Scene *scene = h.scene();
  Mesh *protoMesh = nullptr;
  for (Geometry *geom : scene->geometry) {
    if (geom && geom->is_mesh() && geom->name == ustring(protoPath.GetString())) {
      protoMesh = static_cast<Mesh *>(geom);
      break;
    }
  }
  EXPECT_NE(protoMesh, nullptr);
  if (!protoMesh) {
    return;
  }
  EXPECT_NE(protoMesh->attributes.find(ATTR_STD_UV), nullptr);

  Progress progress;
  {
    const HdCycles::SceneLock lock(h.hd_session());
    scene->device_update(h.hd_session()->session->device.get(), progress);
  }
  const AttributeMap *attrMap = scene->dscene.attributes_map.data();
  bool foundUvInMap = false;
  if (attrMap) {
    const uint64_t uvId = scene->shader_manager->get_attribute_id(ATTR_STD_UV);
    for (size_t idx = protoMesh->attr_map_offset; idx < scene->dscene.attributes_map.size();
         idx += ATTR_PRIM_TYPES)
    {
      if (attrMap[idx].id == ATTR_STD_NONE) {
        break;
      }
      if (attrMap[idx].id == uvId) {
        foundUvInMap = true;
        break;
      }
    }
  }
  EXPECT_TRUE(foundUvInMap);
}

TEST(HdCyclesMultilevel, FlushRemovedNodesHandlesDuplicateDeadChildEntries)
{
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", "1");
  MultilevelHydraHarness h(true);

  /* Build an unowned InstanceGroup AND an owned HdCyclesInstancer group, each
   * containing duplicate entries pointing to the same dead Object* at indices
   * 0 and 2 with a surviving Object* at index 1. */
  const SdfPath instPath("/World/DupInst");
  const SdfPath protoPath("/World/DupProto");
  const VtVec3fArray trans = {GfVec3f(0.0f, 0.0f, 0.0f)};
  h.scene_index->AddPrims({
      {instPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex({protoPath},
                            {{0}},
                            HdRetainedTypedSampledDataSource<VtVec3fArray>::New(trans))},
      {protoPath,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(SdfPath(),
                         false,
                         instPath,
                         HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))},
  });
  h.sync_all();

  Scene *scene = h.scene();
  InstanceGroup *ownedGroup = find_instance_group(scene, instPath);
  EXPECT_NE(ownedGroup, nullptr);
  if (!ownedGroup) {
    return;
  }

  Object *deadObj = nullptr;
  Object *aliveObj = nullptr;
  InstanceGroup *unownedGroup = nullptr;
  {
    const HdCycles::SceneLock lock(h.hd_session());
    Mesh *mesh = scene->create_node<Mesh>();
    mesh->name = ustring("/World/DupTempMesh");
    deadObj = scene->create_node<Object>();
    deadObj->name = ustring("/World/DupDead");
    deadObj->set_geometry(mesh);
    aliveObj = scene->create_node<Object>();
    aliveObj->name = ustring("/World/DupAlive");
    aliveObj->set_geometry(mesh);

    auto append_dup_entries = [&](InstanceGroup *g) {
      g->entries.clear();
      g->entries.emplace_back();
      g->entries.back().child_type = InstanceEntry::CHILD_OBJECT;
      g->entries.back().child = deadObj;
      g->entries.back().transforms.resize(1);
      g->entries.back().transforms[0] = transform_identity();
      g->entries.emplace_back();
      g->entries.back().child_type = InstanceEntry::CHILD_OBJECT;
      g->entries.back().child = aliveObj;
      g->entries.back().transforms.resize(1);
      g->entries.back().transforms[0] = transform_identity();
      g->entries.emplace_back();
      g->entries.back().child_type = InstanceEntry::CHILD_OBJECT;
      g->entries.back().child = deadObj;
      g->entries.back().transforms.resize(1);
      g->entries.back().transforms[0] = transform_identity();
      g->update_flags = INSTANCE_GROUP_UPDATE_NONE;
    };

    append_dup_entries(ownedGroup);
    unownedGroup = scene->create_node<InstanceGroup>();
    unownedGroup->name = ustring("/World/DupUnowned");
    append_dup_entries(unownedGroup);
  }

  h.hd_session()->DeferRemove(std::set<Object *>{deadObj}, std::set<Geometry *>{});
  {
    const HdCycles::SceneLock lock(h.hd_session());
    h.hd_session()->FlushRemovedNodes();
  }

  EXPECT_EQ(ownedGroup->entries.size(), 1u);
  if (ownedGroup->entries.size() == 1u) {
    EXPECT_EQ(ownedGroup->entries[0].child, static_cast<Node *>(aliveObj));
  }
  EXPECT_TRUE((ownedGroup->update_flags & TOPOLOGY_MODIFIED) != 0);

  EXPECT_EQ(unownedGroup->entries.size(), 1u);
  if (unownedGroup->entries.size() == 1u) {
    EXPECT_EQ(unownedGroup->entries[0].child, static_cast<Node *>(aliveObj));
  }
  EXPECT_TRUE((unownedGroup->update_flags & TOPOLOGY_MODIFIED) != 0);
}

TEST(HdCyclesMultilevel, ParentDirtyInstanceIndexUpdatesMaskAndTopology)
{
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", "1");
  MultilevelHydraHarness h(true);

  const SdfPath parentPath("/World/MaskParent");
  const SdfPath childPath("/World/MaskChild");
  const SdfPath protoPath("/World/MaskProto");

  const VtVec3fArray parentTrans = {GfVec3f(-1.0f, 0.0f, 0.0f), GfVec3f(1.0f, 0.0f, 0.0f)};
  const VtVec3fArray childTrans = {GfVec3f(0.0f, 0.0f, 0.0f)};

  h.scene_index->AddPrims({
      {parentPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {childPath},
           {{0, 1}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(parentTrans))},
      {childPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {protoPath},
           {{0}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(childTrans),
           nullptr,
           parentPath)},
      {protoPath,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(SdfPath(),
                         false,
                         childPath,
                         HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))},
  });

  h.sync_all();
  Scene *scene = h.scene();
  InstanceGroup *parentGroup = find_instance_group(scene, parentPath);
  EXPECT_NE(parentGroup, nullptr);
  if (!parentGroup || parentGroup->entries.empty()) {
    return;
  }
  EXPECT_EQ(parentGroup->entries[0].instance_count(), 2u);
  parentGroup->update_flags = INSTANCE_GROUP_UPDATE_NONE;

  /* Change only the parent mask (no xform or primvar change), dirty topology only. */
  const VtBoolArray halfMask = {true, false};
  h.scene_index->AddPrims({
      {parentPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {childPath},
           {{0, 1}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(parentTrans),
           nullptr,
           SdfPath(),
           nullptr,
           nullptr,
           nullptr,
           &halfMask)},
  });
  h.scene_index->DirtyPrims(
      {{parentPath, HdDataSourceLocatorSet(HdInstancerTopologySchema::GetDefaultLocator())}});
  h.sync_all();

  EXPECT_EQ(parentGroup->entries[0].instance_count(), 1u);
  EXPECT_TRUE((parentGroup->update_flags & TOPOLOGY_MODIFIED) != 0);

  /* Mask out all parent instances and verify visibility becomes NONE. */
  parentGroup->update_flags = INSTANCE_GROUP_UPDATE_NONE;
  const VtBoolArray zeroMask = {false, false};
  h.scene_index->AddPrims({
      {parentPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {childPath},
           {{0, 1}},
           HdRetainedTypedSampledDataSource<VtVec3fArray>::New(parentTrans),
           nullptr,
           SdfPath(),
           nullptr,
           nullptr,
           nullptr,
           &zeroMask)},
  });
  h.scene_index->DirtyPrims(
      {{parentPath, HdDataSourceLocatorSet(HdInstancerTopologySchema::GetDefaultLocator())}});
  h.sync_all();

  EXPECT_EQ(parentGroup->entries[0].visibility, uint(PATH_RAY_VISIBILITY_NONE));
  EXPECT_TRUE((parentGroup->update_flags & TOPOLOGY_MODIFIED) != 0);
}

TEST(HdCyclesMultilevel, SyncInstanceGroupPreservesLeafUpdatesAndUnregistration)
{
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", "1");
  MultilevelHydraHarness h(true);

  const SdfPath instAPath("/World/ReparentInstA");
  const SdfPath instBPath("/World/ReparentInstB");
  const SdfPath protoPath("/World/ReparentProto");
  const VtVec3fArray trans = {GfVec3f(1.0f, 0.0f, 0.0f)};

  GfMatrix4d leafM0(1.0);
  GfMatrix4d leafM1(1.0);
  leafM1.SetTranslate(GfVec3d(0.0, 3.0, 0.0));

  h.scene_index->AddPrims({
      {instAPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {protoPath}, {{0}}, HdRetainedTypedSampledDataSource<VtVec3fArray>::New(trans))},
      {instBPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {protoPath}, {{0}}, HdRetainedTypedSampledDataSource<VtVec3fArray>::New(trans))},
      {protoPath,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(SdfPath(),
                         false,
                         instAPath,
                         HdRetainedTypedSampledDataSource<GfMatrix4d>::New(leafM0))},
  });
  h.sync_all();

  Scene *scene = h.scene();
  InstanceGroup *groupA = find_instance_group(scene, instAPath);
  EXPECT_NE(groupA, nullptr);
  if (!groupA) {
    return;
  }
  EXPECT_EQ(groupA->entries.size(), 1u);

  /* Update leaf transform, then drag instA and verify leaf offset is preserved. */
  h.scene_index->AddPrims({
      {protoPath,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(SdfPath(),
                         false,
                         instAPath,
                         HdRetainedTypedSampledDataSource<GfMatrix4d>::New(leafM1))},
  });
  h.scene_index->DirtyPrims({{protoPath, HdDataSourceLocatorSet(HdXformSchema::GetDefaultLocator())}});
  h.sync_all();

  GfMatrix4d instAMoved(1.0);
  instAMoved.SetTranslate(GfVec3d(5.0, 0.0, 0.0));
  h.scene_index->AddPrims({
      {instAPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex({protoPath},
                            {{0}},
                            HdRetainedTypedSampledDataSource<VtVec3fArray>::New(trans),
                            nullptr,
                            SdfPath(),
                            HdRetainedTypedSampledDataSource<GfMatrix4d>::New(instAMoved))},
  });
  h.scene_index->DirtyPrims({{instAPath, HdDataSourceLocatorSet(HdXformSchema::GetDefaultLocator())}});
  h.sync_all();

  EXPECT_EQ(groupA->entries.size(), 1u);
  if (groupA->entries.size() == 1u && !groupA->entries[0].transforms.empty()) {
    EXPECT_NEAR(groupA->entries[0].transforms[0].x.w, 6.0f, 1e-5f);
    EXPECT_NEAR(groupA->entries[0].transforms[0].y.w, 3.0f, 1e-5f);
  }

  /* Re-parent prototype from instA to instB and re-sync instA: must stay detached from instA. */
  h.scene_index->AddPrims({
      {protoPath,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(SdfPath(),
                         false,
                         instBPath,
                         HdRetainedTypedSampledDataSource<GfMatrix4d>::New(leafM1))},
  });
  h.scene_index->DirtyPrims(
      {{protoPath, HdDataSourceLocatorSet(HdInstancedBySchema::GetDefaultLocator())}});
  h.sync_all();

  InstanceGroup *groupB = find_instance_group(scene, instBPath);
  EXPECT_EQ(groupA->entries.size(), 0u);
  EXPECT_NE(groupB, nullptr);
  if (groupB) {
    EXPECT_EQ(groupB->entries.size(), 1u);
  }

  /* Stress concurrent SyncInstanceGroup vs CommitChildEntryLocked/UnregisterChildLocked. */
  auto *instB = static_cast<HdCycles::HdCyclesInstancer *>(h.render_index->GetInstancer(instBPath));
  EXPECT_NE(instB, nullptr);
  if (instB && groupB && !groupB->entries.empty()) {
    Node *leafNode = groupB->entries[0].child;
    std::atomic<bool> stop{false};
    std::thread updater([&]() {
      for (int i = 0; i < 40; ++i) {
        GfMatrix4d m(1.0);
        m.SetTranslate(GfVec3d(0.0, double(i), 0.0));
        const std::vector<GfMatrix4d> leafTfms = {m};
        HdCycles::HdCyclesInstancer::EntryBuildData data;
        instB->BuildEntryDataUnlocked(protoPath, leafTfms, h.hd_session(), data);
        const HdCycles::SceneLock lock(h.hd_session());
        instB->CommitChildEntryLocked(h.hd_session(),
                                      lock.scene,
                                      protoPath,
                                      InstanceEntry::CHILD_OBJECT,
                                      leafNode,
                                      leafTfms,
                                      data);
      }
      stop.store(true, std::memory_order_release);
    });
    while (!stop.load(std::memory_order_acquire)) {
      HdDirtyBits dirty = HdChangeTracker::DirtyTransform;
      instB->Sync(h.render_index->GetSceneDelegateForRprim(protoPath), h.hd_session(), &dirty);
    }
    updater.join();
    EXPECT_EQ(groupB->entries.size(), 1u);
    if (groupB->entries.size() == 1u && !groupB->entries[0].transforms.empty()) {
      EXPECT_NEAR(groupB->entries[0].transforms[0].y.w, 39.0f, 1e-4f);
    }
  }
}

TEST(HdCyclesMultilevel, EmissivePrototypeAndEmissiveOverrideFallBackToFlattened)
{
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", "1");
  MultilevelHydraHarness h(true);

  const SdfPath matEmission("/World/MatEmission");
  const SdfPath matDiffuse("/World/MatDiffuse");
  const SdfPath instEmissive("/World/InstEmissive");
  const SdfPath instStrongEmissiveOv("/World/InstStrongEmissiveOv");
  const SdfPath instWeakEmissiveOv("/World/InstWeakEmissiveOv");
  const SdfPath protoEmissive("/World/ProtoEmissive");
  const SdfPath protoStrongOv("/World/ProtoStrongOv");
  const SdfPath protoWeakOvExplicit("/World/ProtoWeakOvExplicit");

  const VtVec3fArray twoTrans = {GfVec3f(-1.0f, 0.0f, 0.0f), GfVec3f(1.0f, 0.0f, 0.0f)};
  auto idXform = HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0));

  h.scene_index->AddPrims({
      {matEmission,
       HdPrimTypeTokens->material,
       make_emission_material_ds(GfVec3f(1.0f, 0.8f, 0.4f), 5.0f)},
      {matDiffuse,
       HdPrimTypeTokens->material,
       make_diffuse_material_ds(GfVec3f(0.2f, 0.4f, 0.8f))},

      {instEmissive,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex(
           {protoEmissive}, {{0, 1}}, HdRetainedTypedSampledDataSource<VtVec3fArray>::New(twoTrans))},
      {instStrongEmissiveOv,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex({protoStrongOv},
                            {{0, 1}},
                            HdRetainedTypedSampledDataSource<VtVec3fArray>::New(twoTrans),
                            nullptr,
                            SdfPath(),
                            nullptr,
                            make_material_overrides_instancer_ds(matEmission, 1))},
      {instWeakEmissiveOv,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex({protoWeakOvExplicit},
                            {{0, 1}},
                            HdRetainedTypedSampledDataSource<VtVec3fArray>::New(twoTrans),
                            nullptr,
                            SdfPath(),
                            nullptr,
                            make_material_overrides_instancer_ds(matEmission, 0))},

      {protoEmissive,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(matEmission, true, instEmissive, idXform)},
      {protoStrongOv,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(matDiffuse, true, instStrongEmissiveOv, idXform)},
      {protoWeakOvExplicit,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(matDiffuse, true, instWeakEmissiveOv, idXform)},
  });

  /* Sync ONLY (no device_update yet, so Shader::emission_sampling is still NONE). */
  h.sync_all();

  Scene *scene = h.scene();
  auto count_objects = [&](const SdfPath &p, size_t &outRoot, size_t &outLeaf) {
    outRoot = 0;
    outLeaf = 0;
    const ustring name(p.GetString());
    for (Object *ob : scene->objects) {
      if (ob && ob->name == name) {
        if (ob->attach_to_root) {
          outRoot++;
        }
        else {
          outLeaf++;
        }
      }
    }
  };

  size_t emRoot = 0, emLeaf = 0;
  size_t stRoot = 0, stLeaf = 0;
  size_t wkRoot = 0, wkLeaf = 0;
  count_objects(protoEmissive, emRoot, emLeaf);
  count_objects(protoStrongOv, stRoot, stLeaf);
  count_objects(protoWeakOvExplicit, wkRoot, wkLeaf);

  /* Emissive prototype and strong emissive override must flatten to 2 root objects. */
  EXPECT_EQ(emRoot, 2u);
  EXPECT_EQ(emLeaf, 0u);
  EXPECT_EQ(stRoot, 2u);
  EXPECT_EQ(stLeaf, 0u);

  /* Weak emissive override on explicitly bound diffuse prototype stays multi-level. */
  EXPECT_EQ(wkRoot, 0u);
  EXPECT_EQ(wkLeaf, 1u);
}

TEST(HdCyclesMultilevel, ApplyPrimvarsConstantRejectsEmptyAndMultiElement)
{
  AttributeSet attrs(nullptr, ATTR_PRIM_GEOMETRY);
  const ustring emptyName("empty_const");
  const ustring multiName("multi_const");
  const ustring scalarName("scalar_const");
  const ustring singleName("single_vec_const");

  HdCycles::ApplyPrimvars(
      attrs, emptyName, VtValue(VtFloatArray{}), ATTR_ELEMENT_OBJECT, ATTR_STD_NONE);
  EXPECT_EQ(attrs.find(emptyName), nullptr);

  HdCycles::ApplyPrimvars(attrs,
                          multiName,
                          VtValue(VtFloatArray{1.0f, 2.0f}),
                          ATTR_ELEMENT_OBJECT,
                          ATTR_STD_NONE);
  EXPECT_EQ(attrs.find(multiName), nullptr);

  HdCycles::ApplyPrimvars(attrs, scalarName, VtValue(1.5f), ATTR_ELEMENT_OBJECT, ATTR_STD_NONE);
  Attribute *scalarAttr = attrs.find(scalarName);
  EXPECT_NE(scalarAttr, nullptr);
  if (scalarAttr) {
    EXPECT_EQ(scalarAttr->size, 1);
    EXPECT_NEAR(*scalarAttr->data<float>(), 1.5f, 1e-6f);
  }

  HdCycles::ApplyPrimvars(attrs,
                          singleName,
                          VtValue(VtVec3fArray{GfVec3f(2.0f, 3.0f, 4.0f)}),
                          ATTR_ELEMENT_OBJECT,
                          ATTR_STD_NONE);
  Attribute *singleAttr = attrs.find(singleName);
  EXPECT_NE(singleAttr, nullptr);
  if (singleAttr) {
    EXPECT_EQ(singleAttr->size, 1);
  }
}

TEST(HdCyclesMultilevel, MixedOverrideStrengthParityBetweenMultilevelAndFlattened)
{
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", "1");
  MultilevelHydraHarness h(true);

  const SdfPath matGroup("/World/MatGroup");
  const SdfPath matPerInst("/World/MatPerInst");
  const SdfPath instStrongGroupWeakPer("/World/InstStrongGroupWeakPer");
  const SdfPath instWeakGroupStrongPer("/World/InstWeakGroupStrongPer");
  const SdfPath protoA("/World/ProtoA");
  const SdfPath protoB("/World/ProtoB");

  const VtVec3fArray twoTrans = {GfVec3f(-1.0f, 0.0f, 0.0f), GfVec3f(1.0f, 0.0f, 0.0f)};
  const VtArray<SdfPath> mixedMats = {matPerInst, SdfPath()};
  auto idXform = HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0));

  h.scene_index->AddPrims({
      {matGroup, HdPrimTypeTokens->material, make_diffuse_material_ds(GfVec3f(0.8f, 0.1f, 0.1f))},
      {matPerInst,
       HdPrimTypeTokens->material,
       make_diffuse_material_ds(GfVec3f(0.1f, 0.8f, 0.1f))},

      {instStrongGroupWeakPer,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex({protoA},
                            {{0, 1}},
                            HdRetainedTypedSampledDataSource<VtVec3fArray>::New(twoTrans),
                            nullptr,
                            SdfPath(),
                            nullptr,
                            make_material_overrides_instancer_ds(matGroup, 1, &mixedMats, 0))},
      {instWeakGroupStrongPer,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex({protoB},
                            {{0, 1}},
                            HdRetainedTypedSampledDataSource<VtVec3fArray>::New(twoTrans),
                            nullptr,
                            SdfPath(),
                            nullptr,
                            make_material_overrides_instancer_ds(matGroup, 0, &mixedMats, 1))},

      {protoA,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(SdfPath(), false, instStrongGroupWeakPer, idXform)},
      {protoB,
       HdPrimTypeTokens->mesh,
       make_quad_mesh_ds(SdfPath(), false, instWeakGroupStrongPer, idXform)},
  });

  h.sync_all();

  Scene *scene = h.scene();
  auto *groupMat = static_cast<HdCycles::HdCyclesMaterial *>(
      h.render_index->GetSprim(HdPrimTypeTokens->material, matGroup));
  auto *perInstMat = static_cast<HdCycles::HdCyclesMaterial *>(
      h.render_index->GetSprim(HdPrimTypeTokens->material, matPerInst));
  EXPECT_NE(groupMat, nullptr);
  EXPECT_NE(perInstMat, nullptr);
  if (!groupMat || !perInstMat) {
    return;
  }

  /* Case 1: groupStrength=1, perInstanceStrength=0 -> strong group wins for all slots. */
  InstanceGroup *grpA = find_instance_group(scene, instStrongGroupWeakPer);
  EXPECT_NE(grpA, nullptr);
  if (grpA && grpA->entries.size() == 1u) {
    EXPECT_EQ(grpA->entries[0].group_shader_override, groupMat->GetCyclesShader());
    EXPECT_TRUE(grpA->entries[0].instance_shader_overrides.empty());
    EXPECT_EQ(grpA->entries[0].shader_override_strength, uint8_t(1));
  }
  auto *instA = static_cast<HdCycles::HdCyclesInstancer *>(
      h.render_index->GetInstancer(instStrongGroupWeakPer));
  HdCycles::HdCyclesInstancer::FlattenedInstanceData flatA;
  instA->ComputeFlattenedInstanceData(
      protoA, {GfMatrix4d(1.0)}, h.hd_session()->GetShutterConfig(), flatA);
  EXPECT_EQ(flatA.materialOverrides.size(), 2u);
  for (const auto &ov : flatA.materialOverrides) {
    EXPECT_EQ(ov.material, groupMat);
    EXPECT_EQ(ov.strength, uint8_t(1));
  }

  /* Case 2: groupStrength=0, perInstanceStrength=1 -> effective strength 1 for both paths. */
  InstanceGroup *grpB = find_instance_group(scene, instWeakGroupStrongPer);
  EXPECT_NE(grpB, nullptr);
  if (grpB && grpB->entries.size() == 1u) {
    EXPECT_EQ(grpB->entries[0].group_shader_override, groupMat->GetCyclesShader());
    EXPECT_EQ(grpB->entries[0].instance_shader_overrides.size(), 2u);
    if (grpB->entries[0].instance_shader_overrides.size() == 2u) {
      EXPECT_EQ(grpB->entries[0].instance_shader_overrides[0], perInstMat->GetCyclesShader());
      EXPECT_EQ(grpB->entries[0].instance_shader_overrides[1], nullptr);
    }
    EXPECT_EQ(grpB->entries[0].shader_override_strength, uint8_t(1));
  }
  auto *instB = static_cast<HdCycles::HdCyclesInstancer *>(
      h.render_index->GetInstancer(instWeakGroupStrongPer));
  HdCycles::HdCyclesInstancer::FlattenedInstanceData flatB;
  instB->ComputeFlattenedInstanceData(
      protoB, {GfMatrix4d(1.0)}, h.hd_session()->GetShutterConfig(), flatB);
  EXPECT_EQ(flatB.materialOverrides.size(), 2u);
  if (flatB.materialOverrides.size() == 2u) {
    EXPECT_EQ(flatB.materialOverrides[0].material, perInstMat);
    EXPECT_EQ(flatB.materialOverrides[0].strength, uint8_t(1));
    EXPECT_EQ(flatB.materialOverrides[1].material, groupMat);
    EXPECT_EQ(flatB.materialOverrides[1].strength, uint8_t(1));
  }
}

namespace {

class MovingPointsDataSource final : public HdSampledDataSource {
 public:
  explicit MovingPointsDataSource(float halfSize) : _halfSize(halfSize) {}

  VtValue GetValue(Time shutterOffset) override
  {
    const float dx = shutterOffset * 2.0f;
    return VtValue(VtVec3fArray{
        GfVec3f(-_halfSize + dx, -_halfSize, 0.0f),
        GfVec3f(_halfSize + dx, -_halfSize, 0.0f),
        GfVec3f(_halfSize + dx, _halfSize, 0.0f),
        GfVec3f(-_halfSize + dx, _halfSize, 0.0f),
    });
  }

  bool GetContributingSampleTimesForInterval(Time startTime,
                                             Time endTime,
                                             std::vector<Time> *outSampleTimes) override
  {
    if (!outSampleTimes) {
      return false;
    }
    *outSampleTimes = {startTime, 0.5f * (startTime + endTime), endTime};
    return true;
  }

 private:
  float _halfSize;
};

}  // namespace

TEST(HdCyclesMultilevel, FallbackClonePreservesMotionAndNonUniformOverrideAttributes)
{
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", "1");
  MultilevelHydraHarness h(true);
  h.hd_session()->SetMotionBlur(true);
  h.hd_session()->SetMotionSteps(3);

  const SdfPath matBase("/World/CloneMatBase");
  const SdfPath matEmission("/World/CloneMatEmission");
  const SdfPath matUvAttr("/World/CloneMatUvAttr");
  const SdfPath instPath("/World/CloneInst");
  const SdfPath protoPath("/World/CloneProto");

  const VtVec3fArray twoTrans = {GfVec3f(-2.0f, 0.0f, 0.0f), GfVec3f(2.0f, 0.0f, 0.0f)};
  const VtArray<SdfPath> perInstMats = {matEmission, matUvAttr};
  auto idXform = HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0));

  const VtIntArray counts = {4};
  const VtIntArray indices = {0, 1, 2, 3};
  const VtVec2fArray uvs = {
      GfVec2f(0.0f, 0.0f),
      GfVec2f(1.0f, 0.0f),
      GfVec2f(1.0f, 1.0f),
      GfVec2f(0.0f, 1.0f),
  };
  const TfToken pvNames[] = {HdTokens->points, TfToken("st")};
  const HdDataSourceBaseHandle pvVals[] = {
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(std::make_shared<MovingPointsDataSource>(0.5f))
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->vertex))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->point))
          .Build(),
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec2fArray>::New(uvs))
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->faceVarying))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarRoleTokens->textureCoordinate))
          .Build(),
  };
  const TfToken meshNames[] = {
      HdMeshSchema::GetSchemaToken(),
      HdPrimvarsSchema::GetSchemaToken(),
      HdXformSchema::GetSchemaToken(),
      HdMaterialBindingsSchema::GetSchemaToken(),
      TfToken("cycles:materialOverrides"),
      HdInstancedBySchema::GetSchemaToken(),
  };
  const HdDataSourceBaseHandle meshVals[] = {
      HdMeshSchema::Builder()
          .SetTopology(
              HdMeshTopologySchema::Builder()
                  .SetFaceVertexCounts(HdRetainedTypedSampledDataSource<VtIntArray>::New(counts))
                  .SetFaceVertexIndices(HdRetainedTypedSampledDataSource<VtIntArray>::New(indices))
                  .SetOrientation(HdRetainedTypedSampledDataSource<TfToken>::New(
                      HdTokens->rightHanded))
                  .Build())
          .SetSubdivisionScheme(
              HdRetainedTypedSampledDataSource<TfToken>::New(PxOsdOpenSubdivTokens->none))
          .Build(),
      HdPrimvarsSchema::BuildRetained(2, pvNames, pvVals),
      HdXformSchema::Builder().SetMatrix(idXform).Build(),
      make_material_bindings_ds(matBase),
      make_material_overrides_leaf_ds(true),
      HdInstancedBySchema::Builder()
          .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
              VtArray<SdfPath>{instPath}))
          .Build(),
  };
  HdContainerDataSourceHandle movingMeshDs = HdRetainedContainerDataSource::New(
      6, meshNames, meshVals);

  h.scene_index->AddPrims({
      {matBase, HdPrimTypeTokens->material, make_diffuse_material_ds(GfVec3f(0.4f, 0.4f, 0.4f))},
      {matEmission,
       HdPrimTypeTokens->material,
       make_emission_material_ds(GfVec3f(1.0f, 0.5f, 0.2f), 3.0f)},
      {matUvAttr,
       HdPrimTypeTokens->material,
       make_diffuse_material_ds(GfVec3f(1.0f, 1.0f, 1.0f), "st")},
      {instPath,
       HdPrimTypeTokens->instancer,
       make_instancer_ds_ex({protoPath},
                            {{0, 1}},
                            HdRetainedTypedSampledDataSource<VtVec3fArray>::New(twoTrans),
                            nullptr,
                            SdfPath(),
                            nullptr,
                            make_material_overrides_instancer_ds(SdfPath(), 0, &perInstMats, 1))},
      {protoPath, HdPrimTypeTokens->mesh, movingMeshDs},
  });

  h.sync_all();

  Scene *scene = h.scene();
  auto *uvMat = static_cast<HdCycles::HdCyclesMaterial *>(
      h.render_index->GetSprim(HdPrimTypeTokens->material, matUvAttr));
  EXPECT_NE(uvMat, nullptr);
  if (!uvMat || !uvMat->GetCyclesShader()) {
    return;
  }

  /* Seed shader->attributes requests for matUvAttr and attach motion steps onto the
   * prototype's ATTR_STD_POSITION, then re-sync primvars/st + instancer so Phase-1 merges
   * non-uniform override attribute requests before Phase-2 and Phase-3 clones motion steps. */
  {
    const HdCycles::SceneLock lock(h.hd_session());
    uvMat->GetCyclesShader()->attributes.add(ustring("st"));
    lock.scene->shader_manager->tag_update(lock.scene, ShaderManager::UPDATE_ALL);
    h.hd_session()->MarkGlobalAttributesDirty();

    for (Geometry *g : lock.scene->geometry) {
      if (g && g->name == ustring(protoPath.GetString()) && g->is_mesh()) {
        g->set_motion_steps(3);
        g->set_use_motion_blur(true);
        if (Attribute *baseP = g->attributes.find(ATTR_STD_POSITION)) {
          baseP->add_motion(g);
          packed_float3 *m0 = baseP->data_for_write<packed_float3>(0);
          packed_float3 *m1 = baseP->data_for_write<packed_float3>(1);
          packed_float3 *m2 = baseP->data_for_write<packed_float3>(2);
          for (int vi = 0; vi < baseP->size; ++vi) {
            m1[vi] = packed_float3(make_float3(m0[vi].x + 10.0f, m0[vi].y, m0[vi].z));
            m2[vi] = packed_float3(make_float3(m0[vi].x + 20.0f, m0[vi].y, m0[vi].z));
          }
        }
        break;
      }
    }
  }
  h.scene_index->DirtyPrims(
      {{protoPath,
        HdDataSourceLocatorSet{HdInstancedBySchema::GetDefaultLocator(),
                               HdDataSourceLocator(TfToken("primvars"), TfToken("st"))}}});
  h.sync_all();

  Geometry *uvClone = nullptr;
  Geometry *baseGeom = nullptr;
  for (Object *ob : scene->objects) {
    if (ob && ob->name == ustring(protoPath.GetString()) && ob->get_geometry()) {
      Geometry *g = ob->get_geometry();
      if (!g->get_used_shaders().empty() && g->get_used_shaders()[0] == uvMat->GetCyclesShader()) {
        uvClone = g;
      }
      else {
        baseGeom = g;
      }
    }
  }
  EXPECT_NE(uvClone, nullptr);
  EXPECT_NE(baseGeom, nullptr);
  if (!uvClone || !baseGeom) {
    return;
  }

  Attribute *stAttr = uvClone->attributes.find(ustring("st"));
  EXPECT_NE(stAttr, nullptr);

  Attribute *posAttr = uvClone->attributes.find(ATTR_STD_POSITION);
  EXPECT_NE(posAttr, nullptr);
  EXPECT_TRUE(posAttr && posAttr->has_motion());
  if (posAttr && posAttr->has_motion()) {
    EXPECT_EQ(posAttr->num_motion_steps(), 3);
    const packed_float3 *step0 = posAttr->data<packed_float3>(0);
    const packed_float3 *step1 = posAttr->data<packed_float3>(1);
    const packed_float3 *step2 = posAttr->data<packed_float3>(2);
    EXPECT_NE(step0, nullptr);
    EXPECT_NE(step1, nullptr);
    EXPECT_NE(step2, nullptr);
    if (step0 && step1 && step2) {
      EXPECT_NEAR(step1[0].x - step0[0].x, 10.0f, 1e-5f);
      EXPECT_NEAR(step2[0].x - step0[0].x, 20.0f, 1e-5f);
    }
  }
}

#endif  // CYCLES_HAS_HYDRA_SESSION

CCL_NAMESPACE_END

#ifdef CYCLES_HYDRA_MULTILEVEL_STANDALONE_MAIN
int main()
{
  for (const auto &t : standalone_tests()) {
    std::cout << "[ RUN      ] " << t.suite << "." << t.name << "\n";
    const int before = standalone_failures();
    t.fn();
    if (standalone_failures() == before) {
      std::cout << "[       OK ] " << t.suite << "." << t.name << "\n";
    }
    else {
      std::cout << "[  FAILED  ] " << t.suite << "." << t.name << "\n";
    }
  }
  if (standalone_failures() != 0) {
    std::cerr << standalone_failures() << " assertion(s) failed.\n";
    return 1;
  }
  std::cout << "All " << standalone_tests().size() << " test(s) passed.\n";
  return 0;
}
#endif
