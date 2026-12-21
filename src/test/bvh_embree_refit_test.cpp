/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef CYCLES_BVH_EMBREE_REFIT_STANDALONE_MAIN
#  include <cmath>
#  include <cstdio>
#  include <iostream>
#  include <sstream>
#  include <vector>
#else
#  include <gtest/gtest.h>
#endif

#include "bvh/embree.h"
#include "bvh/params.h"
#include "device/device.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "session/session.h"
#include "util/progress.h"
#include "util/transform.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

#ifdef CYCLES_HAS_HYDRA_SESSION
#  include "hydra/session.h"
#endif

#ifdef CYCLES_BVH_EMBREE_REFIT_STANDALONE_MAIN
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
#  define EXPECT_NEAR(a, b, tol) \
    StandaloneAssertStream( \
        !(std::fabs(double(a) - double(b)) <= double(tol)), __FILE__, __LINE__, #a " ~= " #b)
#endif

CCL_NAMESPACE_BEGIN

#ifdef WITH_EMBREE

namespace {

unique_ptr<Mesh> make_unit_triangle_mesh(RTCDevice rtc_device)
{
  auto mesh = make_unique<Mesh>();
  mesh->resize_mesh(3, 1);
  packed_float3 *verts = mesh->get_position_for_write();
  verts[0] = packed_float3(make_float3(0.0f, 0.0f, 0.0f));
  verts[1] = packed_float3(make_float3(1.0f, 0.0f, 0.0f));
  verts[2] = packed_float3(make_float3(0.0f, 1.0f, 0.0f));

  array<int> tris(3);
  tris[0] = 0;
  tris[1] = 1;
  tris[2] = 2;
  mesh->set_triangles(tris);
  mesh->transform_applied = false;
  mesh->compute_bounds();

  /* Build BLAS so top-level BVHEmbree can attach instances / instance arrays. */
  Object blas_ob;
  blas_ob.set_geometry(mesh.get());
  blas_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);

  vector<Geometry *> geom_vec;
  geom_vec.push_back(mesh.get());
  vector<Object *> obj_vec;
  obj_vec.push_back(&blas_ob);

  BVHParams blas_params;
  blas_params.top_level = false;
  blas_params.bvh_type = BVH_TYPE_DYNAMIC;
  blas_params.bvh_layout = BVH_LAYOUT_EMBREE;

  auto blas = make_unique<BVHEmbree>(blas_params, geom_vec, obj_vec);
  Progress progress;
  blas->build(progress, nullptr, rtc_device);
  /* Drop stack-local &blas_ob before returning so mesh->bvh->objects never dangles. */
  blas->objects.clear();
  mesh->bvh = std::move(blas);
  return mesh;
}

void fill_packed_transforms(Object &ob, const size_t count, const float x_offset = 0.0f)
{
  ob.instance_tfm.resize(count);
  for (size_t i = 0; i < count; ++i) {
    ob.instance_tfm[i] = transform_translate(make_float3(x_offset + float(i) * 2.0f, 0.0f, 0.0f));
  }
}

}  // namespace

TEST(BVHEmbreeRefit, PackedInstanceCountGrowthShrinkAndSameCountRefit)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_unit_triangle_mesh(rtc_device);

  Object ob;
  ob.set_geometry(mesh.get());
  ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  ob.set_tfm(transform_identity());
  fill_packed_transforms(ob, 4);
  ob.compute_bounds(false);

  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());
  vector<Object *> objects;
  objects.push_back(&ob);

  BVHParams top_params;
  top_params.top_level = true;
  top_params.bvh_type = BVH_TYPE_DYNAMIC;
  top_params.bvh_layout = BVH_LAYOUT_EMBREE;

  BVHEmbree top_bvh(top_params, geoms, objects);
  Progress progress;
  top_bvh.build(progress, nullptr, rtc_device);

  /* Initial packed count (4) matches build. */
  EXPECT_TRUE(top_bvh.attach_set_matches(objects));

  /* Growing 4 -> 64 must invalidate attach_set_matches (force rebuild, NOT refit). */
  fill_packed_transforms(ob, 64);
  ob.compute_bounds(false);
  EXPECT_FALSE(top_bvh.attach_set_matches(objects));

  /* Rebuild at 64 -> matches again. */
  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_TRUE(top_bvh.attach_set_matches(objects));

  /* Shrinking 64 -> 2 must also invalidate attach_set_matches. */
  fill_packed_transforms(ob, 2);
  ob.compute_bounds(false);
  EXPECT_FALSE(top_bvh.attach_set_matches(objects));

  /* Rebuild at 2 -> matches again. */
  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_TRUE(top_bvh.attach_set_matches(objects));

  /* Same count (2) with updated transforms must match and refit cleanly in place. */
  ob.instance_tfm[0] = transform_translate(make_float3(10.0f, 1.0f, 2.0f));
  ob.instance_tfm[1] = transform_translate(make_float3(20.0f, 3.0f, 4.0f));
  ob.compute_bounds(false);
  EXPECT_TRUE(top_bvh.attach_set_matches(objects));

  top_bvh.refit(progress);

  RTCGeometry geom = rtcGetGeometry(top_bvh.scene, 0);
  EXPECT_NE(geom, nullptr);
  if (geom) {
    const float *tfms = static_cast<const float *>(
        rtcGetGeometryBufferData(geom, RTC_BUFFER_TYPE_TRANSFORM, 0));
    EXPECT_NE(tfms, nullptr);
    if (tfms) {
      /* FLOAT3X4_ROW_MAJOR: row 0 col 3 is tx (index 3), row 1 col 3 is ty (7), row 2 col 3 is tz (11). */
      EXPECT_NEAR(tfms[3], 10.0f, 1e-5f);
      EXPECT_NEAR(tfms[7], 1.0f, 1e-5f);
      EXPECT_NEAR(tfms[11], 2.0f, 1e-5f);
      EXPECT_NEAR(tfms[12 + 3], 20.0f, 1e-5f);
      EXPECT_NEAR(tfms[12 + 7], 3.0f, 1e-5f);
      EXPECT_NEAR(tfms[12 + 11], 4.0f, 1e-5f);
    }
  }

  /* Release scenes before rtcReleaseDevice. */
  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeRefit, PackedUnpackedTransitionsInvalidateAttachSet)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_unit_triangle_mesh(rtc_device);

  Object ob;
  ob.set_geometry(mesh.get());
  ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  ob.set_tfm(transform_identity());
  fill_packed_transforms(ob, 1);
  ob.compute_bounds(false);

  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());
  vector<Object *> objects;
  objects.push_back(&ob);

  BVHParams top_params;
  top_params.top_level = true;
  top_params.bvh_type = BVH_TYPE_DYNAMIC;
  top_params.bvh_layout = BVH_LAYOUT_EMBREE;

  BVHEmbree top_bvh(top_params, geoms, objects);
  Progress progress;
  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_TRUE(top_bvh.attach_set_matches(objects));

  /* Transition 1-element packed -> unpacked (0 packed) must force rebuild. */
  ob.instance_tfm.clear();
  ob.compute_bounds(false);
  EXPECT_FALSE(top_bvh.attach_set_matches(objects));

  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_TRUE(top_bvh.attach_set_matches(objects));

  /* Transition unpacked (0 packed) -> 1-element packed must force rebuild. */
  fill_packed_transforms(ob, 1);
  ob.compute_bounds(false);
  EXPECT_FALSE(top_bvh.attach_set_matches(objects));

  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_TRUE(top_bvh.attach_set_matches(objects));

  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeRefit, DirectRefitGuardsAgainstPackedCountMismatch)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_unit_triangle_mesh(rtc_device);

  Object ob;
  ob.set_geometry(mesh.get());
  ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  ob.set_tfm(transform_identity());
  fill_packed_transforms(ob, 4, 1.0f);
  ob.compute_bounds(false);

  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());
  vector<Object *> objects;
  objects.push_back(&ob);

  BVHParams top_params;
  top_params.top_level = true;
  top_params.bvh_type = BVH_TYPE_DYNAMIC;
  top_params.bvh_layout = BVH_LAYOUT_EMBREE;

  BVHEmbree top_bvh(top_params, geoms, objects);
  Progress progress;
  top_bvh.build(progress, nullptr, rtc_device);

  /* Grow without rebuilding. Only invoke direct refit() once attach_set_matches()
   * reports the mismatch so a pre-fix RED run fails cleanly without heap overflow. */
  fill_packed_transforms(ob, 64, 100.0f);
  const bool matches_after_grow = top_bvh.attach_set_matches(objects);
  EXPECT_FALSE(matches_after_grow);
  if (!matches_after_grow) {
    top_bvh.refit(progress);
    RTCGeometry geom = rtcGetGeometry(top_bvh.scene, 0);
    EXPECT_NE(geom, nullptr);
    if (geom) {
      const float *tfms = static_cast<const float *>(
          rtcGetGeometryBufferData(geom, RTC_BUFFER_TYPE_TRANSFORM, 0));
      EXPECT_NE(tfms, nullptr);
      if (tfms) {
        /* Defensive refit must have skipped the mismatched copy (original tx == 1.0f intact). */
        EXPECT_NEAR(tfms[3], 1.0f, 1e-5f);
      }
    }

    /* Also verify direct refit after packed -> unpacked transition does not crash. */
    ob.instance_tfm.clear();
    EXPECT_FALSE(top_bvh.attach_set_matches(objects));
    top_bvh.refit(progress);
  }

  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

#endif /* WITH_EMBREE */

#ifdef CYCLES_HAS_HYDRA_SESSION

TEST(HdCyclesSessionParams, BackgroundSelectsStaticBVHAndInteractiveSelectsDynamicBVH)
{
  const vector<DeviceInfo> cpu_devices = Device::available_devices(DEVICE_MASK_CPU);
  EXPECT_FALSE(cpu_devices.empty());
  if (cpu_devices.empty()) {
    return;
  }

  SessionParams bg_params;
  bg_params.device = cpu_devices.front();
  bg_params.denoise_device = bg_params.device;
  bg_params.threads = 1;
  bg_params.headless = true;
  bg_params.background = true;

  {
    HdCycles::HdCyclesSession bg_session(bg_params);
    EXPECT_NE(bg_session.session, nullptr);
    if (bg_session.session && bg_session.session->scene) {
      EXPECT_TRUE(bg_session.session->scene->params.background);
      EXPECT_EQ(bg_session.session->scene->params.bvh_type, BVH_TYPE_STATIC);
    }
  }

  SessionParams interactive_params = bg_params;
  interactive_params.background = false;

  {
    HdCycles::HdCyclesSession interactive_session(interactive_params);
    EXPECT_NE(interactive_session.session, nullptr);
    if (interactive_session.session && interactive_session.session->scene) {
      EXPECT_FALSE(interactive_session.session->scene->params.background);
      EXPECT_EQ(interactive_session.session->scene->params.bvh_type, BVH_TYPE_DYNAMIC);
    }
  }
}

#endif /* CYCLES_HAS_HYDRA_SESSION */

CCL_NAMESPACE_END

#ifdef CYCLES_BVH_EMBREE_REFIT_STANDALONE_MAIN
int main()
{
  int passed = 0;
  for (const auto &entry : standalone_tests()) {
    const int before = standalone_failures();
    std::printf("[ RUN      ] %s.%s\n", entry.suite, entry.name);
    entry.fn();
    if (standalone_failures() == before) {
      std::printf("[       OK ] %s.%s\n", entry.suite, entry.name);
      passed++;
    }
    else {
      std::printf("[  FAILED  ] %s.%s\n", entry.suite, entry.name);
    }
  }
  const int failures = standalone_failures();
  if (failures == 0) {
    std::printf("[  PASSED  ] %d tests.\n", passed);
    std::printf("cycles_bvh_embree_refit_test: all tests passed\n");
    return 0;
  }
  std::printf("[  FAILED  ] %d assertion failures.\n", failures);
  return 1;
}
#endif
