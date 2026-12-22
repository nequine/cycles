/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef CYCLES_MULTILEVEL_KERNEL_EVAL_STANDALONE_MAIN
#  include <cmath>
#  include <cstdio>
#  include <iostream>
#  include <sstream>
#  include <vector>
#else
#  include <gtest/gtest.h>
#endif

#ifndef __KERNEL_CPU__
#  define __KERNEL_CPU__
#endif
#ifndef __LIGHT_LINKING__
#  define __LIGHT_LINKING__
#endif
#ifndef __SHADOW_LINKING__
#  define __SHADOW_LINKING__
#endif
#ifndef __TRANSPARENT_SHADOWS__
#  define __TRANSPARENT_SHADOWS__
#endif
#ifndef __VISIBILITY_FLAG__
#  define __VISIBILITY_FLAG__
#endif
#ifndef __OBJECT_MOTION__
#  define __OBJECT_MOTION__
#endif
#ifndef __DPDU__
#  define __DPDU__
#endif

#include "util/defines.h"
#include "util/transform.h"
#include "util/types.h"
#include "kernel/device/cpu/compat.h"
#include "kernel/device/cpu/globals.h"
#include "kernel/types.h"
#include "kernel/integrator/state.h"
#include "kernel/integrator/state_util.h"
#include "kernel/bvh/util.h"
#include "kernel/bvh/intersect_filter.h"
#include "kernel/geom/attribute.h"
#include "kernel/geom/object.h"
#include "kernel/geom/primitive.h"
#include "kernel/geom/shader_data.h"

#ifdef CYCLES_MULTILEVEL_KERNEL_EVAL_STANDALONE_MAIN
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
    static StandaloneTestRegistrar reg_##suite##_##name(#suite, #name, &test_##suite##_##name); \
    static void test_##suite##_##name()

#  define EXPECT_TRUE(cond) StandaloneAssertStream(!(cond), __FILE__, __LINE__, #cond)
#  define EXPECT_FALSE(cond) StandaloneAssertStream((cond), __FILE__, __LINE__, "!(" #cond ")")
#  define EXPECT_EQ(a, b) StandaloneAssertStream(!((a) == (b)), __FILE__, __LINE__, #a " == " #b)
#  define EXPECT_NE(a, b) StandaloneAssertStream(!((a) != (b)), __FILE__, __LINE__, #a " != " #b)
#  define EXPECT_NEAR(a, b, eps) \
    StandaloneAssertStream(!(std::fabs((a) - (b)) <= (eps)), __FILE__, __LINE__, #a " ~= " #b)
#endif

CCL_NAMESPACE_BEGIN

namespace {

uint2 make_test_entries(const uint e0, const uint e1 = 0u, const uint e2 = 0u, const uint e3 = 0u)
{
  uint2 packed = make_uint2(0u, 0u);
  packed = multilevel_pack_entry_id(packed, 0u, e0);
  packed = multilevel_pack_entry_id(packed, 1u, e1);
  packed = multilevel_pack_entry_id(packed, 2u, e2);
  packed = multilevel_pack_entry_id(packed, 3u, e3);
  return packed;
}

uint4 make_test_inst_idx(const uint i0 = INSTANCE_LEVEL_NONE,
                         const uint i1 = INSTANCE_LEVEL_NONE,
                         const uint i2 = INSTANCE_LEVEL_NONE,
                         const uint i3 = INSTANCE_LEVEL_NONE)
{
  return make_uint4(i0, i1, i2, i3);
}

KernelInstanceEntry make_test_kentry()
{
  KernelInstanceEntry entry = {};
  entry.motion_pass_offset = 0xFFFFFFFFu;
  entry.attribute_map_offset = uint(ATTR_STD_NOT_FOUND);
  entry.shader_override_index = -1;
  entry.num_motion_steps = 1;
  entry.flags = INSTANCE_ENTRY_NONE;
  entry.leaf_object_index = OBJECT_NONE;
  return entry;
}

}  // namespace

TEST(MultilevelFilter, SiblingInstanceSamePrimNotCulledAsSelfIntersection)
{
  const uint2 entries = make_test_entries(3u, 5u);
  const uint4 inst_a = make_test_inst_idx(0u, 0u);
  const uint4 inst_b = make_test_inst_idx(0u, 1u);

  const uint64_t hash_none = multilevel_instance_hash(entries, make_test_inst_idx());
  const uint64_t hash_a = multilevel_instance_hash(entries, inst_a);
  const uint64_t hash_b = multilevel_instance_hash(entries, inst_b);

  EXPECT_EQ(hash_none, uint64_t(0));
  EXPECT_NE(hash_a, uint64_t(0));
  EXPECT_NE(hash_b, uint64_t(0));
  EXPECT_NE(hash_a, hash_b);

  RaySelfPrimitives self = {};
  self.prim = 7;
  self.object = 2;
  self.light_prim = PRIM_NONE;
  self.light_object = OBJECT_NONE;
  self.instance_hash = hash_a;

  EXPECT_TRUE(intersection_skip_self_shadow(self, 2, 7, hash_a));
  EXPECT_FALSE(intersection_skip_self_shadow(self, 2, 7, hash_b));
  EXPECT_FALSE(intersection_skip_self_shadow(self, 2, 7, hash_none));

  EXPECT_TRUE(intersection_skip_self(self, 2, 7, hash_a));
  EXPECT_FALSE(intersection_skip_self(self, 2, 7, hash_b));
}

TEST(MultilevelFilter, TransparentShadowRecordsTwoSiblingInstancesOfSamePrim)
{
  KernelGlobalsCPU kg_base = {};
  kg_base.data.kernel_features = KERNEL_FEATURE_MULTILEVEL_INSTANCING |
                                 KERNEL_FEATURE_SHADOW_LINKING | KERNEL_FEATURE_LIGHT_LINKING;
  Profiler profiler;
  ThreadKernelGlobalsCPU kg(kg_base, nullptr, profiler, 0);

  const uint2 entries = make_test_entries(1u, 4u);
  const uint4 inst_a = make_test_inst_idx(0u, 0u);
  const uint4 inst_b = make_test_inst_idx(0u, 1u);
  const uint64_t hash_a = multilevel_instance_hash(entries, inst_a);
  const uint64_t hash_b = multilevel_instance_hash(entries, inst_b);

  IntegratorShadowStateCPU shadow_state = {};
  Intersection isect_a = {};
  isect_a.t = 1.0f;
  isect_a.u = 0.25f;
  isect_a.v = 0.25f;
  isect_a.prim = 7;
  isect_a.object = 2;
  isect_a.instance = OBJECT_NONE;
  isect_a.type = PRIMITIVE_TRIANGLE;
  integrator_state_write_shadow_isect(&shadow_state, &isect_a, 0);

  MultilevelInstancePath path_a;
  path_a.inst_idx = inst_a;
  path_a.inst_entries = entries;
  integrator_state_write_shadow_isect_multilevel(&kg, &shadow_state, &path_a, 0);

  EXPECT_TRUE(intersection_skip_shadow_already_recoded(&kg, &shadow_state, 2, 7, 1, hash_a));
  EXPECT_FALSE(intersection_skip_shadow_already_recoded(&kg, &shadow_state, 2, 7, 1, hash_b));
}

TEST(MultilevelFilter, TransparentShadowResolvesOverriddenShaderAndBlockerSet)
{
  /* Objects:
   * - object 0: prototype with default surface, blocker_shadow_set=0, receiver_light_set=1
   * - object 1: light allowing blocker set 0 only (excludes set 2)
   * - object 2: light allowing blocker set 2 only */
  KernelObject objects[3] = {};
  objects[0].blocker_shadow_set = 0u;
  objects[0].receiver_light_set = 1u;
  objects[0].visibility = PATH_RAY_VISIBILITY_ALL;
  objects[1].shadow_set_membership = (uint64_t(1) << 0u);
  objects[2].shadow_set_membership = (uint64_t(1) << 2u);

  uint object_flags[3] = {SD_OBJECT_DEFAULT_SURFACE, 0u, 0u};

  KernelShader shaders[3] = {};
  shaders[0].flags = 0;                          /* opaque */
  shaders[1].flags = SD_HAS_TRANSPARENT_SHADOW;  /* transparent strong override */
  shaders[2].flags = 0;                          /* opaque weak/inner override */

  uint tri_shaders[1] = {0u | uint(SHADER_SMOOTH_NORMAL)};

  /* Instance entries:
   * - entry 0: level 0 strong override -> shader 1, blocker_shadow_set=2, receiver_light_set=3
   * - entry 1: level 1 weak per-instance override -> instance_shader_overrides[local_idx] */
  KernelInstanceEntry kentries[2] = {};
  kentries[0] = make_test_kentry();
  kentries[0].shader_override_index = 1;
  kentries[0].flags = INSTANCE_ENTRY_STRONGER_SHADER | INSTANCE_ENTRY_OVERRIDE_SHADOW_SET |
                      INSTANCE_ENTRY_OVERRIDE_LIGHT_SET;
  kentries[0].blocker_shadow_set = 2u;
  kentries[0].receiver_light_set = 3u;

  kentries[1] = make_test_kentry();
  kentries[1].shader_override_index = -2;
  kentries[1].shader_override_offset = 0u;

  int per_instance_overrides[2] = {2, -1};

  KernelGlobalsCPU kg_base = {};
  kg_base.data.kernel_features = KERNEL_FEATURE_MULTILEVEL_INSTANCING |
                                 KERNEL_FEATURE_SHADOW_LINKING | KERNEL_FEATURE_LIGHT_LINKING;
  kg_base.data.bvh.have_multilevel_shadow_linking = 1;
  kg_base.objects.data = objects;
  kg_base.objects.width = 3;
  kg_base.object_flag.data = object_flags;
  kg_base.object_flag.width = 3;
  kg_base.shaders.data = shaders;
  kg_base.shaders.width = 3;
  kg_base.tri_shader.data = tri_shaders;
  kg_base.tri_shader.width = 1;
  kg_base.instance_entries.data = kentries;
  kg_base.instance_entries.width = 2;
  kg_base.instance_shader_overrides.data = per_instance_overrides;
  kg_base.instance_shader_overrides.width = 2;
  Profiler profiler;
  ThreadKernelGlobalsCPU kg(kg_base, nullptr, profiler, 0);

  const uint2 entries_l0 = make_test_entries(0u);
  const uint4 inst_l0 = make_test_inst_idx(0u);

  const uint resolved = multilevel_resolve_shader(
      &kg, tri_shaders[0], 0, entries_l0, inst_l0);
  EXPECT_EQ(resolved, uint(1u | uint(SHADER_SMOOTH_NORMAL)));
  EXPECT_EQ(multilevel_resolve_blocker_shadow_set(&kg, 0, entries_l0, inst_l0), uint(2));
  EXPECT_EQ(multilevel_resolve_receiver_light_set(&kg, 0, entries_l0, inst_l0), uint(3));

  /* Verify outermost strong override beats inner override (level 0 strong vs level 1 weak). */
  const uint2 entries_nested = make_test_entries(0u, 1u);
  const uint4 inst_nested = make_test_inst_idx(0u, 0u);
  EXPECT_EQ(multilevel_resolve_shader(&kg, tri_shaders[0], 0, entries_nested, inst_nested),
            uint(1u | uint(SHADER_SMOOTH_NORMAL)));

  /* Verify weak per-instance override applies only when SD_OBJECT_DEFAULT_SURFACE is set. */
  const uint2 entries_weak = make_test_entries(1u);
  const uint4 inst_weak_0 = make_test_inst_idx(0u);
  const uint4 inst_weak_1 = make_test_inst_idx(1u);
  EXPECT_EQ(multilevel_resolve_shader(&kg, tri_shaders[0], 0, entries_weak, inst_weak_0),
            uint(2u | uint(SHADER_SMOOTH_NORMAL)));
  EXPECT_EQ(multilevel_resolve_shader(&kg, tri_shaders[0], 0, entries_weak, inst_weak_1),
            tri_shaders[0]);
  object_flags[0] = 0u;
  EXPECT_EQ(multilevel_resolve_shader(&kg, tri_shaders[0], 0, entries_weak, inst_weak_0),
            tri_shaders[0]);
  object_flags[0] = SD_OBJECT_DEFAULT_SURFACE;

  /* Verify shadow linking helper skips blocker set 2 against light 1, accepts against light 2. */
  RaySelfPrimitives self_l1 = {PRIM_NONE, OBJECT_NONE, PRIM_NONE, 1, 0ull};
  RaySelfPrimitives self_l2 = {PRIM_NONE, OBJECT_NONE, PRIM_NONE, 2, 0ull};
  EXPECT_TRUE(intersection_skip_shadow_link(&kg, self_l1, 0, entries_l0, inst_l0));
  EXPECT_FALSE(intersection_skip_shadow_link(&kg, self_l2, 0, entries_l0, inst_l0));

  /* Verify bvh_shadow_all_anyhit_filter resolves transparent override shader and records siblings. */
  IntegratorShadowStateCPU shadow_state = {};
  BVHShadowAllPayload payload = {};
  payload.state = &shadow_state;
  payload.max_transparent_hits = 8;
  payload.max_record_isect_t = 100.0f;

  Intersection hit_a = {};
  hit_a.t = 1.0f;
  hit_a.u = 0.2f;
  hit_a.v = 0.3f;
  hit_a.prim = 0;
  hit_a.object = 0;
  hit_a.instance = OBJECT_NONE;
  hit_a.type = PRIMITIVE_TRIANGLE;

  const uint2 sib_entries = make_test_entries(0u, 1u);
  const uint4 sib_a = make_test_inst_idx(0u, 0u);
  const uint4 sib_b = make_test_inst_idx(0u, 1u);

  EXPECT_TRUE(bvh_shadow_all_anyhit_filter<ISECT_TEST_ALL>(
      &kg, &shadow_state, payload, self_l2, PATH_RAY_VISIBILITY_SHADOW, hit_a, sib_entries, sib_a));
  EXPECT_EQ(payload.num_recorded_hits, uint16_t(1));

  /* Duplicate hit on same instance A is skipped. */
  EXPECT_TRUE(bvh_shadow_all_anyhit_filter<ISECT_TEST_ALL>(
      &kg, &shadow_state, payload, self_l2, PATH_RAY_VISIBILITY_SHADOW, hit_a, sib_entries, sib_a));
  EXPECT_EQ(payload.num_recorded_hits, uint16_t(1));

  /* Sibling instance B of same object/prim is recorded. */
  Intersection hit_b = hit_a;
  hit_b.t = 2.0f;
  EXPECT_TRUE(bvh_shadow_all_anyhit_filter<ISECT_TEST_ALL>(
      &kg, &shadow_state, payload, self_l2, PATH_RAY_VISIBILITY_SHADOW, hit_b, sib_entries, sib_b));
  EXPECT_EQ(payload.num_recorded_hits, uint16_t(2));

  /* Fast-path when have_multilevel_shadow_linking == 0 returns prototype blocker set. */
  kg.data.bvh.have_multilevel_shadow_linking = 0;
  EXPECT_EQ(multilevel_resolve_blocker_shadow_set(&kg, 0, entries_l0, inst_l0), uint(0));
#ifdef __INTEGRATOR_GPU_PACKED_STATE__
  static_assert(sizeof(packed_isect) == sizeof(Intersection),
                "packed_isect size must stay identical to Intersection");
  static_assert(offsetof(packed_isect, type) == offsetof(Intersection, type),
                "packed_isect layout must stay unchanged");
#endif
}

static void expect_transform_near(const Transform &a, const Transform &b, const float eps)
{
  EXPECT_NEAR(a.x.x, b.x.x, eps);
  EXPECT_NEAR(a.x.y, b.x.y, eps);
  EXPECT_NEAR(a.x.z, b.x.z, eps);
  EXPECT_NEAR(a.x.w, b.x.w, eps);
  EXPECT_NEAR(a.y.x, b.y.x, eps);
  EXPECT_NEAR(a.y.y, b.y.y, eps);
  EXPECT_NEAR(a.y.z, b.y.z, eps);
  EXPECT_NEAR(a.y.w, b.y.w, eps);
  EXPECT_NEAR(a.z.x, b.z.x, eps);
  EXPECT_NEAR(a.z.y, b.z.y, eps);
  EXPECT_NEAR(a.z.z, b.z.z, eps);
  EXPECT_NEAR(a.z.w, b.z.w, eps);
}

TEST(MultilevelShading, MixedStaticAndMovingLevelsComposeAtTimeAndPassMotion)
{
  /* Level 0: 3-step translating motion [0, 10, 20] on X. */
  const Transform l0_steps[3] = {
      transform_translate(0.0f, 0.0f, 0.0f),
      transform_translate(10.0f, 0.0f, 0.0f),
      transform_translate(20.0f, 0.0f, 0.0f),
  };
  DecomposedTransform l0_decomp[3];
  transform_motion_decompose(l0_decomp, l0_steps, 3);
  Transform l0_motion_pass[2] = {l0_steps[0], l0_steps[2]};

  /* Level 1: static rotation 90 deg around Z. */
  const Transform l1_static = transform_rotate(M_PI_2_F, make_float3(0.0f, 0.0f, 1.0f));
  Transform static_tfms[1] = {l1_static};
  Transform static_itfms[1] = {transform_inverse(l1_static)};

  /* Leaf Object: 3-step translating motion [0, 1, 2] on Y. */
  const Transform leaf_steps[3] = {
      transform_translate(0.0f, 0.0f, 0.0f),
      transform_translate(0.0f, 1.0f, 0.0f),
      transform_translate(0.0f, 2.0f, 0.0f),
  };
  DecomposedTransform leaf_decomp[3];
  transform_motion_decompose(leaf_decomp, leaf_steps, 3);
  const Transform leaf_mid_inv = transform_inverse(leaf_steps[1]);
  /* Matches src/scene/object.cpp:723 convention when SD_OBJECT_HAS_VERTEX_MOTION is unset. */
  Transform object_motion_pass[2] = {leaf_steps[0] * leaf_mid_inv, leaf_steps[2] * leaf_mid_inv};

  KernelObject objects[1] = {};
  objects[0].tfm = leaf_steps[1];
  objects[0].itfm = leaf_mid_inv;
  objects[0].motion_offset = 0u;
  objects[0].num_tfm_steps = 3;
  uint object_flags[1] = {SD_OBJECT_MOTION};

  KernelInstanceEntry kentries[2] = {};
  kentries[0] = make_test_kentry();
  kentries[0].tfm_offset = 0u;
  kentries[0].motion_pass_offset = 0u;
  kentries[0].num_motion_steps = 3;
  kentries[0].instance_count = 1u;

  kentries[1] = make_test_kentry();
  kentries[1].tfm_offset = 0u;
  kentries[1].motion_pass_offset = 0xFFFFFFFFu;
  kentries[1].num_motion_steps = 1;
  kentries[1].instance_count = 1u;
  kentries[1].leaf_object_index = 0;

  /* 1. Scene::MOTION_BLUR layout: SD_OBJECT_MOTION set, object_motion populated,
   *    object_motion_pass NOT allocated (nullptr) per src/scene/object.cpp:934-949. */
  KernelGlobalsCPU kg_base = {};
  kg_base.data.kernel_features = KERNEL_FEATURE_MULTILEVEL_INSTANCING;
  kg_base.objects.data = objects;
  kg_base.objects.width = 1;
  kg_base.object_flag.data = object_flags;
  kg_base.object_flag.width = 1;
  kg_base.object_motion.data = leaf_decomp;
  kg_base.object_motion.width = 3;
  kg_base.object_motion_pass.data = nullptr;
  kg_base.object_motion_pass.width = 0;
  kg_base.instance_entries.data = kentries;
  kg_base.instance_entries.width = 2;
  kg_base.instance_tfm.data = static_tfms;
  kg_base.instance_tfm.width = 1;
  kg_base.instance_itfm.data = static_itfms;
  kg_base.instance_itfm.width = 1;
  kg_base.instance_motion.data = l0_decomp;
  kg_base.instance_motion.width = 3;
  kg_base.instance_motion_pass.data = l0_motion_pass;
  kg_base.instance_motion_pass.width = 2;
  Profiler profiler;
  ThreadKernelGlobalsCPU kg(kg_base, nullptr, profiler, 0);

  ShaderData sd = {};
  sd.object = 0;
  sd.instance = OBJECT_NONE;
  sd.inst_entries = make_test_entries(0u, 1u);
  sd.inst_idx = make_test_inst_idx(0u, 0u);
  sd.object_flag = SD_OBJECT_MOTION;
  sd.time = 0.5f;

  shader_setup_object_transforms(&kg, &sd, 0.5f);
  EXPECT_TRUE((sd.object_flag & SD_OBJECT_MULTILEVEL_TRANSFORM) != 0u);

  const Transform expected_mid = l0_steps[1] * l1_static * leaf_steps[1];
  const Transform got_tfm = object_get_transform(&kg, &sd);
  const Transform got_itfm = object_get_inverse_transform(&kg, &sd);
  expect_transform_near(got_tfm, expected_mid, 1e-5f);
  expect_transform_near(got_itfm * got_tfm, transform_identity(), 1e-5f);

  /* Also verify helper routing uses ob_tfm_motion even when SD_OBJECT_MOTION is cleared. */
  sd.object_flag &= ~SD_OBJECT_MOTION;
  const float3 local_p = make_float3(1.0f, 0.0f, 0.0f);
  float3 p = local_p;
  object_position_transform(&kg, &sd, &p);
  const float3 expected_p = transform_point(&expected_mid, local_p);
  EXPECT_NEAR(p.x, expected_p.x, 1e-5f);
  EXPECT_NEAR(p.y, expected_p.y, 1e-5f);
  EXPECT_NEAR(p.z, expected_p.z, 1e-5f);

  const Transform expected_pre = l0_steps[0] * l1_static * leaf_steps[0];
  const Transform expected_post = l0_steps[2] * l1_static * leaf_steps[2];
  /* MOTION_BLUR path must read object_motion without dereferencing null object_motion_pass. */
  expect_transform_near(
      object_fetch_motion_pass_transform_sd(&kg, &sd, OBJECT_PASS_MOTION_PRE), expected_pre, 1e-5f);
  expect_transform_near(object_fetch_motion_pass_transform_sd(&kg, &sd, OBJECT_PASS_MOTION_POST),
                        expected_post,
                        1e-5f);

  /* 2. Real Scene::MOTION_PASS layout (rigid non-deforming moving leaf):
   *    SD_OBJECT_MOTION is NOT set, object_motion is nullptr, object_motion_pass stores
   *    T_leaf(t) * inv(T_leaf(0.5)) per src/scene/object.cpp:723, 928-933. */
  object_flags[0] = 0u;
  kg.object_motion.data = nullptr;
  kg.object_motion.width = 0;
  kg.object_motion_pass.data = object_motion_pass;
  kg.object_motion_pass.width = 2;
  sd.object_flag = 0u;
  shader_setup_object_transforms(&kg, &sd, 0.5f);
  expect_transform_near(
      object_fetch_motion_pass_transform_sd(&kg, &sd, OBJECT_PASS_MOTION_PRE), expected_pre, 1e-5f);
  expect_transform_near(object_fetch_motion_pass_transform_sd(&kg, &sd, OBJECT_PASS_MOTION_POST),
                        expected_post,
                        1e-5f);

  sd.P = transform_point(&expected_mid, local_p);
  sd.prim = 0;
  sd.type = PRIMITIVE_TRIANGLE;
  float3 m_center, m_pre, m_post;
  primitive_motion_data_without_camera(&kg, &sd, &m_center, &m_pre, &m_post);
  const float3 expected_pre_p = transform_point(&expected_pre, local_p);
  const float3 expected_post_p = transform_point(&expected_post, local_p);
  EXPECT_NEAR(m_pre.x, expected_pre_p.x, 1e-5f);
  EXPECT_NEAR(m_pre.y, expected_pre_p.y, 1e-5f);
  EXPECT_NEAR(m_pre.z, expected_pre_p.z, 1e-5f);
  EXPECT_NEAR(m_post.x, expected_post_p.x, 1e-5f);
  EXPECT_NEAR(m_post.y, expected_post_p.y, 1e-5f);
  EXPECT_NEAR(m_post.z, expected_post_p.z, 1e-5f);

  /* 3. Moving-level fallback when motion_pass_offset == 0xFFFFFFFFu and num_motion_steps > 1. */
  kentries[0].motion_pass_offset = 0xFFFFFFFFu;
  kg.instance_motion_pass.data = nullptr;
  kg.instance_motion_pass.width = 0;
  expect_transform_near(
      object_fetch_motion_pass_transform_sd(&kg, &sd, OBJECT_PASS_MOTION_PRE), expected_pre, 1e-5f);
  expect_transform_near(object_fetch_motion_pass_transform_sd(&kg, &sd, OBJECT_PASS_MOTION_POST),
                        expected_post,
                        1e-5f);
  kentries[0].motion_pass_offset = 0u;
  kg.instance_motion_pass.data = l0_motion_pass;
  kg.instance_motion_pass.width = 2;

  /* 4. Real Scene::MOTION_PASS layout with SD_OBJECT_HAS_VERTEX_MOTION (no SD_OBJECT_MOTION):
   *    object_motion_pass stores T_leaf(0) / T_leaf(1) directly (object.cpp:709-711, 721). */
  Transform deform_motion_pass[2] = {leaf_steps[0], leaf_steps[2]};
  kg.object_motion_pass.data = deform_motion_pass;
  object_flags[0] = SD_OBJECT_HAS_VERTEX_MOTION;
  objects[0].position_offset = 0;
  objects[0].numverts = 3;
  packed_uint3 deform_vindex[1] = {make_packed_uint3(0u, 1u, 2u)};
  const float3 v_center = make_float3(0.0f, 0.0f, 0.0f);
  const float3 v_pre = make_float3(0.0f, 0.0f, 1.0f);
  const float3 v_post = make_float3(0.0f, 0.0f, 3.0f);
  packed_float3 deform_verts[9] = {
      /* center (0..2) */
      packed_float3(v_center),
      packed_float3(make_float3(1.0f, 0.0f, 0.0f)),
      packed_float3(make_float3(0.0f, 1.0f, 0.0f)),
      /* pre (3..5) */
      packed_float3(v_pre),
      packed_float3(make_float3(1.0f, 0.0f, 1.0f)),
      packed_float3(make_float3(0.0f, 1.0f, 1.0f)),
      /* post (6..8) */
      packed_float3(v_post),
      packed_float3(make_float3(1.0f, 0.0f, 3.0f)),
      packed_float3(make_float3(0.0f, 1.0f, 3.0f)),
  };
  kg.tri_vindex.data = deform_vindex;
  kg.tri_vindex.width = 1;
  kg.tri_verts.data = deform_verts;
  kg.tri_verts.width = 9;
  sd.u = 0.0f;
  sd.v = 0.0f;
  sd.P = transform_point(&expected_mid, v_center);

  /* 3-step vertex motion. */
  objects[0].num_geom_steps = 3;
  sd.object_flag = SD_OBJECT_HAS_VERTEX_MOTION;
  shader_setup_object_transforms(&kg, &sd, 0.5f);
  primitive_motion_data_without_camera(&kg, &sd, &m_center, &m_pre, &m_post);
  const float3 exp_d3_pre = transform_point(&expected_pre, v_pre);
  const float3 exp_d3_post = transform_point(&expected_post, v_post);
  EXPECT_NEAR(m_pre.x, exp_d3_pre.x, 1e-5f);
  EXPECT_NEAR(m_pre.y, exp_d3_pre.y, 1e-5f);
  EXPECT_NEAR(m_pre.z, exp_d3_pre.z, 1e-5f);
  EXPECT_NEAR(m_post.x, exp_d3_post.x, 1e-5f);
  EXPECT_NEAR(m_post.y, exp_d3_post.y, 1e-5f);
  EXPECT_NEAR(m_post.z, exp_d3_post.z, 1e-5f);

  /* 2-step vertex motion (post falls back to pulling sd->P back to leaf local space). */
  objects[0].num_geom_steps = 2;
  primitive_motion_data_without_camera(&kg, &sd, &m_center, &m_pre, &m_post);
  const float3 exp_d2_post = transform_point(&expected_post, v_center);
  EXPECT_NEAR(m_pre.x, exp_d3_pre.x, 1e-5f);
  EXPECT_NEAR(m_pre.y, exp_d3_pre.y, 1e-5f);
  EXPECT_NEAR(m_pre.z, exp_d3_pre.z, 1e-5f);
  EXPECT_NEAR(m_post.x, exp_d2_post.x, 1e-5f);
  EXPECT_NEAR(m_post.y, exp_d2_post.y, 1e-5f);
  EXPECT_NEAR(m_post.z, exp_d2_post.z, 1e-5f);
}

TEST(MultilevelShading, ComposedNegativeDeterminantFlipsObjectFlagCorrectly)
{
  EXPECT_TRUE((SD_OBJECT_FLAGS & SD_OBJECT_MULTILEVEL_TRANSFORM) != 0u);

  Transform static_tfms[2] = {
      transform_scale(-1.0f, 1.0f, 1.0f),
      transform_scale(-1.0f, 1.0f, 1.0f),
  };
  Transform static_itfms[2] = {
      transform_inverse(static_tfms[0]),
      transform_inverse(static_tfms[1]),
  };

  packed_float3 mirror_verts[3] = {
      packed_float3(make_float3(0.0f, 0.0f, 0.0f)),
      packed_float3(make_float3(1.0f, 0.0f, 0.0f)),
      packed_float3(make_float3(0.0f, 1.0f, 0.0f)),
  };
  packed_uint3 mirror_vindex[1] = {make_packed_uint3(0u, 1u, 2u)};
  const float3 tilted_n = normalize(make_float3(1.0f, 0.0f, 1.0f));
  packed_normal mirror_normals[3] = {
      packed_normal(tilted_n),
      packed_normal(tilted_n),
      packed_normal(tilted_n),
  };
  uint mirror_tri_shaders[1] = {0u | uint(SHADER_SMOOTH_NORMAL)};
  KernelShader mirror_shaders[1] = {};

  KernelObject objects[1] = {};
  objects[0].tfm = transform_identity();
  objects[0].itfm = transform_identity();
  objects[0].position_offset = 0;
  objects[0].mesh_volume.normal_offset = 0;
  uint object_flags[1] = {0u};

  KernelInstanceEntry kentries[2] = {};
  kentries[0] = make_test_kentry();
  kentries[0].tfm_offset = 0u;
  kentries[0].instance_count = 1u;
  kentries[1] = make_test_kentry();
  kentries[1].tfm_offset = 1u;
  kentries[1].instance_count = 1u;
  kentries[1].leaf_object_index = 0;

  KernelGlobalsCPU kg_base = {};
  kg_base.data.kernel_features = KERNEL_FEATURE_MULTILEVEL_INSTANCING;
  kg_base.objects.data = objects;
  kg_base.objects.width = 1;
  kg_base.object_flag.data = object_flags;
  kg_base.object_flag.width = 1;
  kg_base.shaders.data = mirror_shaders;
  kg_base.shaders.width = 1;
  kg_base.tri_shader.data = mirror_tri_shaders;
  kg_base.tri_shader.width = 1;
  kg_base.tri_verts.data = mirror_verts;
  kg_base.tri_verts.width = 3;
  kg_base.tri_vindex.data = mirror_vindex;
  kg_base.tri_vindex.width = 1;
  kg_base.attributes_normal.data = mirror_normals;
  kg_base.attributes_normal.width = 3;
  kg_base.instance_entries.data = kentries;
  kg_base.instance_entries.width = 2;
  kg_base.instance_tfm.data = static_tfms;
  kg_base.instance_tfm.width = 2;
  kg_base.instance_itfm.data = static_itfms;
  kg_base.instance_itfm.width = 2;
  Profiler profiler;
  ThreadKernelGlobalsCPU kg(kg_base, nullptr, profiler, 0);

  Ray ray = {};
  ray.P = make_float3(-0.25f, 0.25f, 1.0f);
  ray.D = make_float3(0.0f, 0.0f, -1.0f);
  ray.time = 0.5f;
  Intersection isect = {};
  isect.t = 1.0f;
  isect.u = 0.25f;
  isect.v = 0.25f;
  isect.prim = 0;
  isect.object = 0;
  isect.instance = OBJECT_NONE;
  isect.type = PRIMITIVE_TRIANGLE;

  /* 1 mirrored level -> negative determinant -> SD_OBJECT_NEGATIVE_SCALE set, and
   * shader_setup_from_ray transforms N, Ng, dPdu, dPdv using composed negative scale. */
  ShaderData sd = {};
  MultilevelInstancePath path_1 = {make_test_inst_idx(0u), make_test_entries(0u)};
  shader_setup_from_ray(&kg, &sd, &ray, &isect, &path_1);
  EXPECT_TRUE((sd.object_flag & SD_OBJECT_NEGATIVE_SCALE) != 0u);
  EXPECT_TRUE((sd.object_flag & SD_OBJECT_MULTILEVEL_TRANSFORM) != 0u);
  EXPECT_NEAR(sd.P.x, -0.25f, 1e-5f);
  EXPECT_NEAR(sd.P.y, 0.25f, 1e-5f);
  EXPECT_NEAR(sd.Ng.z, 1.0f, 1e-5f);
  EXPECT_NEAR(sd.N.x, -tilted_n.x, 1e-3f);
  EXPECT_NEAR(sd.N.z, tilted_n.z, 1e-3f);
  EXPECT_NEAR(sd.dPdu.x, -1.0f, 1e-5f);
  EXPECT_NEAR(sd.dPdu.y, 0.0f, 1e-5f);
  EXPECT_NEAR(sd.dPdv.x, 0.0f, 1e-5f);
  EXPECT_NEAR(sd.dPdv.y, 1.0f, 1e-5f);

  /* 2 mirrored levels -> positive determinant -> SD_OBJECT_NEGATIVE_SCALE cleared, and
   * shader_setup_from_ray restores positive-scale N, Ng, dPdu, dPdv. */
  ray.P = make_float3(0.25f, 0.25f, 1.0f);
  MultilevelInstancePath path_2 = {make_test_inst_idx(0u, 0u), make_test_entries(0u, 1u)};
  shader_setup_from_ray(&kg, &sd, &ray, &isect, &path_2);
  EXPECT_EQ(sd.object_flag & SD_OBJECT_NEGATIVE_SCALE, 0u);
  EXPECT_NEAR(sd.P.x, 0.25f, 1e-5f);
  EXPECT_NEAR(sd.Ng.z, 1.0f, 1e-5f);
  EXPECT_NEAR(sd.N.x, tilted_n.x, 1e-3f);
  EXPECT_NEAR(sd.N.z, tilted_n.z, 1e-3f);
  EXPECT_NEAR(sd.dPdu.x, 1.0f, 1e-5f);
  EXPECT_NEAR(sd.dPdv.y, 1.0f, 1e-5f);
}

TEST(MultilevelShading, UsdPrimvarDomainPrecedenceAndInstanceArrayIndexing)
{
  const uint64_t id_uv = 101ull;
  const uint64_t id_display_color = 102ull;
  const uint64_t id_only_proto = 103ull;
  const uint64_t id_inst_matrix = 104ull;
  const uint64_t id_inner_const = 105ull;

  /* Cycles AttributeMap entries are laid out with stride ATTR_PRIM_TYPES (2).
   * Prototype map at offset 0: vertex "uv", constant "displayColor", constant "onlyProto".
   * Level 0 (outer) map at offset 8: instance array "displayColor", constant "uv",
   *                                     instance array matrix "instMatrix",
   *                                     instance array "innerConst".
   * Level 1 (inner) map at offset 18: instance array "displayColor", constant "innerConst". */
  AttributeMap attr_maps[] = {
      /* Prototype (0..7) */
      {id_uv, 1, uint16_t(ATTR_ELEMENT_VERTEX), uint8_t(NODE_ATTR_FLOAT2), 0},
      {id_uv, 1, uint16_t(ATTR_ELEMENT_VERTEX), uint8_t(NODE_ATTR_FLOAT2), 0},
      {id_display_color, 2, uint16_t(ATTR_ELEMENT_OBJECT), uint8_t(NODE_ATTR_FLOAT3), 0},
      {id_display_color, 2, uint16_t(ATTR_ELEMENT_OBJECT), uint8_t(NODE_ATTR_FLOAT3), 0},
      {id_only_proto, 3, uint16_t(ATTR_ELEMENT_OBJECT), uint8_t(NODE_ATTR_FLOAT3), 0},
      {id_only_proto, 3, uint16_t(ATTR_ELEMENT_OBJECT), uint8_t(NODE_ATTR_FLOAT3), 0},
      {uint64_t(ATTR_STD_NONE), 0, 0, 0, 0},
      {uint64_t(ATTR_STD_NONE), 0, 0, 0, 0},
      /* Level 0 outer (8..17) */
      {id_display_color, 10, uint16_t(ATTR_ELEMENT_INSTANCE_ARRAY), uint8_t(NODE_ATTR_FLOAT3), 0},
      {id_display_color, 10, uint16_t(ATTR_ELEMENT_INSTANCE_ARRAY), uint8_t(NODE_ATTR_FLOAT3), 0},
      {id_uv, 20, uint16_t(ATTR_ELEMENT_OBJECT), uint8_t(NODE_ATTR_FLOAT2), 0},
      {id_uv, 20, uint16_t(ATTR_ELEMENT_OBJECT), uint8_t(NODE_ATTR_FLOAT2), 0},
      {id_inst_matrix, 30, uint16_t(ATTR_ELEMENT_INSTANCE_ARRAY), uint8_t(NODE_ATTR_MATRIX), 0},
      {id_inst_matrix, 30, uint16_t(ATTR_ELEMENT_INSTANCE_ARRAY), uint8_t(NODE_ATTR_MATRIX), 0},
      {id_inner_const, 50, uint16_t(ATTR_ELEMENT_INSTANCE_ARRAY), uint8_t(NODE_ATTR_FLOAT3), 0},
      {id_inner_const, 50, uint16_t(ATTR_ELEMENT_INSTANCE_ARRAY), uint8_t(NODE_ATTR_FLOAT3), 0},
      {uint64_t(ATTR_STD_NONE), 0, 0, 0, 0},
      {uint64_t(ATTR_STD_NONE), 0, 0, 0, 0},
      /* Level 1 inner (18..23) */
      {id_display_color, 40, uint16_t(ATTR_ELEMENT_INSTANCE_ARRAY), uint8_t(NODE_ATTR_FLOAT3), 0},
      {id_display_color, 40, uint16_t(ATTR_ELEMENT_INSTANCE_ARRAY), uint8_t(NODE_ATTR_FLOAT3), 0},
      {id_inner_const, 60, uint16_t(ATTR_ELEMENT_OBJECT), uint8_t(NODE_ATTR_FLOAT3), 0},
      {id_inner_const, 60, uint16_t(ATTR_ELEMENT_OBJECT), uint8_t(NODE_ATTR_FLOAT3), 0},
      {uint64_t(ATTR_STD_NONE), 0, 0, 0, 0},
      {uint64_t(ATTR_STD_NONE), 0, 0, 0, 0},
  };

  /* Attributes float3 buffer for primitive_surface_attribute check. */
  packed_float3 attr_float3[61] = {};
  attr_float3[2] = packed_float3(make_float3(1.0f, 0.0f, 0.0f));   /* prototype constant */
  attr_float3[3] = packed_float3(make_float3(0.2f, 0.4f, 0.6f));   /* onlyProto constant */
  attr_float3[10] = packed_float3(make_float3(0.0f, 1.0f, 0.0f));  /* level 0 [0] */
  attr_float3[11] = packed_float3(make_float3(0.0f, 0.0f, 1.0f));  /* level 0 [1] */
  attr_float3[40] = packed_float3(make_float3(0.0f, 1.0f, 1.0f));  /* level 1 [0] */
  attr_float3[41] = packed_float3(make_float3(1.0f, 1.0f, 0.0f));  /* level 1 [1] */
  attr_float3[51] = packed_float3(make_float3(0.1f, 0.2f, 0.3f));  /* outer innerConst [1] */
  attr_float3[60] = packed_float3(make_float3(0.9f, 0.5f, 0.1f));  /* inner constant override */

  /* Attributes float4 buffer for primitive_attribute_matrix check (3 float4 per Transform). */
  const Transform expected_mat0 = transform_translate(1.0f, 2.0f, 3.0f);
  const Transform expected_mat1 = transform_translate(4.0f, 5.0f, 6.0f);
  float4 attr_float4[36] = {};
  attr_float4[30] = expected_mat0.x;
  attr_float4[31] = expected_mat0.y;
  attr_float4[32] = expected_mat0.z;
  attr_float4[33] = expected_mat1.x;
  attr_float4[34] = expected_mat1.y;
  attr_float4[35] = expected_mat1.z;

  KernelObject objects[1] = {};
  objects[0].attribute_map_offset = 0u;

  KernelInstanceEntry kentries[2] = {};
  kentries[0] = make_test_kentry();
  kentries[0].attribute_map_offset = 8u;
  kentries[0].instance_count = 2u;
  kentries[1] = make_test_kentry();
  kentries[1].attribute_map_offset = 18u;
  kentries[1].instance_count = 2u;
  kentries[1].leaf_object_index = 0;

  KernelGlobalsCPU kg_base = {};
  kg_base.data.kernel_features = KERNEL_FEATURE_MULTILEVEL_INSTANCING;
  kg_base.objects.data = objects;
  kg_base.objects.width = 1;
  kg_base.attributes_map.data = attr_maps;
  kg_base.attributes_map.width = sizeof(attr_maps) / sizeof(attr_maps[0]);
  kg_base.attributes_float3.data = attr_float3;
  kg_base.attributes_float3.width = 61;
  kg_base.attributes_float4.data = attr_float4;
  kg_base.attributes_float4.width = 36;
  kg_base.instance_entries.data = kentries;
  kg_base.instance_entries.width = 2;
  Profiler profiler;
  ThreadKernelGlobalsCPU kg(kg_base, nullptr, profiler, 0);

  ShaderData sd = {};
  sd.object = 0;
  sd.prim = 0;
  sd.type = PRIMITIVE_TRIANGLE;
  sd.inst_entries = make_test_entries(0u, 1u);
  sd.inst_idx = make_test_inst_idx(1u, 1u);

  /* Varying prototype "uv" beats outer instancer constant. */
  const AttributeDescriptor uv_desc = find_attribute(&kg, &sd, id_uv);
  EXPECT_EQ(uv_desc.element, ATTR_ELEMENT_VERTEX);
  EXPECT_EQ(uv_desc.offset, 1);

  /* Innermost instance array "displayColor" beats outer array and prototype constant. */
  const AttributeDescriptor dc_desc = find_attribute(&kg, &sd, id_display_color);
  EXPECT_EQ(dc_desc.element, ATTR_ELEMENT_INSTANCE_ARRAY);
  EXPECT_EQ(dc_desc.offset, 41);
  const float3 dc_val = primitive_surface_attribute<float3>(&kg, &sd, dc_desc);
  EXPECT_NEAR(dc_val.x, 1.0f, 1e-6f);
  EXPECT_NEAR(dc_val.y, 1.0f, 1e-6f);
  EXPECT_NEAR(dc_val.z, 0.0f, 1e-6f);

  /* Attribute present only on prototype constant falls back cleanly. */
  const AttributeDescriptor proto_desc = find_attribute(&kg, &sd, id_only_proto);
  EXPECT_EQ(proto_desc.element, ATTR_ELEMENT_OBJECT);
  EXPECT_EQ(proto_desc.offset, 3);

  /* TypeMatrix instance array advances offset by local_inst_idx * 3 (3 float4 per Transform). */
  const AttributeDescriptor mat_desc = find_attribute(&kg, &sd, id_inst_matrix);
  EXPECT_EQ(mat_desc.element, ATTR_ELEMENT_INSTANCE_ARRAY);
  EXPECT_EQ(mat_desc.type, NODE_ATTR_MATRIX);
  EXPECT_EQ(mat_desc.offset, 33);
  expect_transform_near(primitive_attribute_matrix(&kg, mat_desc), expected_mat1, 1e-6f);

  /* Inner ATTR_ELEMENT_OBJECT overrides outer ATTR_ELEMENT_INSTANCE_ARRAY. */
  const AttributeDescriptor inner_const_desc = find_attribute(&kg, &sd, id_inner_const);
  EXPECT_EQ(inner_const_desc.element, ATTR_ELEMENT_OBJECT);
  EXPECT_EQ(inner_const_desc.offset, 60);
  const float3 inner_const_val = primitive_surface_attribute<float3>(&kg, &sd, inner_const_desc);
  EXPECT_NEAR(inner_const_val.x, 0.9f, 1e-6f);
  EXPECT_NEAR(inner_const_val.y, 0.5f, 1e-6f);
  EXPECT_NEAR(inner_const_val.z, 0.1f, 1e-6f);

  /* sd.prim == PRIM_NONE still resolves ATTR_ELEMENT_INSTANCE_ARRAY and falls through vertex. */
  sd.prim = PRIM_NONE;
  const AttributeDescriptor dc_no_prim = find_attribute(&kg, &sd, id_display_color);
  EXPECT_EQ(dc_no_prim.element, ATTR_ELEMENT_INSTANCE_ARRAY);
  EXPECT_EQ(dc_no_prim.offset, 41);
  const AttributeDescriptor uv_no_prim = find_attribute(&kg, &sd, id_uv);
  EXPECT_EQ(uv_no_prim.element, ATTR_ELEMENT_OBJECT);
  EXPECT_EQ(uv_no_prim.offset, 20);
}

TEST(MultilevelShading, MaterialOverrideStrengthPrecedence)
{
  packed_float3 verts[3] = {
      packed_float3(make_float3(0.0f, 0.0f, 0.0f)),
      packed_float3(make_float3(1.0f, 0.0f, 0.0f)),
      packed_float3(make_float3(0.0f, 1.0f, 0.0f)),
  };
  packed_uint3 vindex[1] = {make_packed_uint3(0u, 1u, 2u)};
  packed_normal normals[3] = {
      packed_normal(make_float3(0.0f, 0.0f, 1.0f)),
      packed_normal(make_float3(0.0f, 0.0f, 1.0f)),
      packed_normal(make_float3(0.0f, 0.0f, 1.0f)),
  };
  uint tri_shaders[1] = {1u | uint(SHADER_SMOOTH_NORMAL)};

  KernelShader shaders[5] = {};
  shaders[1].flags = 0;
  shaders[2].flags = SD_HAS_EMISSION;
  shaders[3].flags = SD_HAS_TRANSPARENT_SHADOW;
  shaders[4].flags = SD_HAS_RAYTRACE;

  KernelObject objects[1] = {};
  objects[0].tfm = transform_identity();
  objects[0].itfm = transform_identity();
  objects[0].position_offset = 0;
  objects[0].mesh_volume.normal_offset = 0;
  objects[0].receiver_light_set = 1u;
  uint object_flags[1] = {0u};

  Transform static_tfms[4] = {
      transform_translate(5.0f, 0.0f, 0.0f),
      transform_identity(),
      transform_identity(),
      transform_identity(),
  };
  Transform static_itfms[4] = {
      transform_inverse(static_tfms[0]),
      transform_identity(),
      transform_identity(),
      transform_identity(),
  };

  /* Entry 0: weak override -> shader 2.
   * Entry 1: strong override -> shader 3, receiver_light_set = 5.
   * Entry 2: strong override -> shader 4. */
  KernelInstanceEntry kentries[3] = {};
  kentries[0] = make_test_kentry();
  kentries[0].tfm_offset = 0u;
  kentries[0].shader_override_index = 2;
  kentries[1] = make_test_kentry();
  kentries[1].tfm_offset = 1u;
  kentries[1].shader_override_index = 3;
  kentries[1].flags = INSTANCE_ENTRY_STRONGER_SHADER | INSTANCE_ENTRY_OVERRIDE_LIGHT_SET;
  kentries[1].receiver_light_set = 5u;
  kentries[2] = make_test_kentry();
  kentries[2].tfm_offset = 2u;
  kentries[2].shader_override_index = 4;
  kentries[2].flags = INSTANCE_ENTRY_STRONGER_SHADER;

  KernelGlobalsCPU kg_base = {};
  kg_base.data.kernel_features = KERNEL_FEATURE_MULTILEVEL_INSTANCING | KERNEL_FEATURE_LIGHT_LINKING;
  kg_base.objects.data = objects;
  kg_base.objects.width = 1;
  kg_base.object_flag.data = object_flags;
  kg_base.object_flag.width = 1;
  kg_base.shaders.data = shaders;
  kg_base.shaders.width = 5;
  kg_base.tri_shader.data = tri_shaders;
  kg_base.tri_shader.width = 1;
  kg_base.tri_verts.data = verts;
  kg_base.tri_verts.width = 3;
  kg_base.tri_vindex.data = vindex;
  kg_base.tri_vindex.width = 1;
  kg_base.attributes_normal.data = normals;
  kg_base.attributes_normal.width = 3;
  kg_base.instance_entries.data = kentries;
  kg_base.instance_entries.width = 3;
  kg_base.instance_tfm.data = static_tfms;
  kg_base.instance_tfm.width = 4;
  kg_base.instance_itfm.data = static_itfms;
  kg_base.instance_itfm.width = 4;
  Profiler profiler;
  ThreadKernelGlobalsCPU kg(kg_base, nullptr, profiler, 0);

  Ray ray = {};
  ray.P = make_float3(0.25f, 0.25f, 1.0f);
  ray.D = make_float3(0.0f, 0.0f, -1.0f);
  ray.time = 0.5f;

  Intersection isect = {};
  isect.t = 1.0f;
  isect.u = 0.25f;
  isect.v = 0.25f;
  isect.prim = 0;
  isect.object = 0;
  isect.instance = OBJECT_NONE;
  isect.type = PRIMITIVE_TRIANGLE;

  ShaderData sd = {};

  /* Outer weaker (2), inner stronger (3) -> shader 3 wins over explicit prototype 1. */
  MultilevelInstancePath path_ws = {make_test_inst_idx(0u, 0u), make_test_entries(0u, 1u)};
  shader_setup_from_ray(&kg, &sd, &ray, &isect, &path_ws);
  EXPECT_EQ(uint(sd.shader), uint(3u | uint(SHADER_SMOOTH_NORMAL)));
  EXPECT_EQ(sd.shader_flag, int(SD_HAS_TRANSPARENT_SHADOW));
  EXPECT_EQ(sd.receiver_light_set, 5u);
  EXPECT_NEAR(sd.P.x, 5.25f, 1e-5f);
  EXPECT_NEAR(sd.P.y, 0.25f, 1e-5f);
  EXPECT_NEAR(sd.Ng.z, 1.0f, 1e-5f);

  /* Outer stronger (4), inner stronger (3) -> outermost strong (4) wins. */
  MultilevelInstancePath path_ss = {make_test_inst_idx(0u, 0u), make_test_entries(2u, 1u)};
  shader_setup_from_ray(&kg, &sd, &ray, &isect, &path_ss);
  EXPECT_EQ(uint(sd.shader), uint(4u | uint(SHADER_SMOOTH_NORMAL)));
  EXPECT_EQ(sd.shader_flag, int(SD_HAS_RAYTRACE));

  /* Outer weaker (2), explicit prototype (1) -> prototype (1) wins. */
  MultilevelInstancePath path_w = {make_test_inst_idx(0u), make_test_entries(0u)};
  shader_setup_from_ray(&kg, &sd, &ray, &isect, &path_w);
  EXPECT_EQ(uint(sd.shader), uint(1u | uint(SHADER_SMOOTH_NORMAL)));
  EXPECT_EQ(sd.shader_flag, 0);

  /* Outer weaker (2), unbound prototype (SD_OBJECT_DEFAULT_SURFACE) -> (2) wins. */
  object_flags[0] = SD_OBJECT_DEFAULT_SURFACE;
  shader_setup_from_ray(&kg, &sd, &ray, &isect, &path_w);
  EXPECT_EQ(uint(sd.shader), uint(2u | uint(SHADER_SMOOTH_NORMAL)));
  EXPECT_EQ(sd.shader_flag, int(SD_HAS_EMISSION));
}

TEST(MultilevelShading, RandomIdUniqueDeterministicAndPassIdInherits)
{
  KernelObject objects[1] = {};
  objects[0].random_number = 0.37f;
  objects[0].pass_id = 42.0f;

  KernelInstanceEntry kentries[3] = {};
  kentries[0] = make_test_kentry();
  kentries[0].flags = INSTANCE_ENTRY_OVERRIDE_PASS_ID;
  kentries[0].pass_id = 7;
  kentries[1] = make_test_kentry();
  kentries[1].flags = INSTANCE_ENTRY_OVERRIDE_PASS_ID;
  kentries[1].pass_id = 0; /* zero must be ignored / inherit */
  kentries[2] = make_test_kentry();
  kentries[2].flags = INSTANCE_ENTRY_OVERRIDE_PASS_ID;
  kentries[2].pass_id = 19;

  KernelGlobalsCPU kg_base = {};
  kg_base.data.kernel_features = KERNEL_FEATURE_MULTILEVEL_INSTANCING;
  kg_base.objects.data = objects;
  kg_base.objects.width = 1;
  kg_base.instance_entries.data = kentries;
  kg_base.instance_entries.width = 3;
  Profiler profiler;
  ThreadKernelGlobalsCPU kg(kg_base, nullptr, profiler, 0);

  ShaderData sd_a = {};
  sd_a.object = 0;
  sd_a.inst_entries = make_test_entries(0u, 1u);
  sd_a.inst_idx = make_test_inst_idx(0u, 0u);

  ShaderData sd_b = sd_a;
  sd_b.inst_idx = make_test_inst_idx(0u, 1u);

  const float rand_a1 = object_random_number_sd(&kg, &sd_a);
  const float rand_a2 = object_random_number_sd(&kg, &sd_a);
  const float rand_b = object_random_number_sd(&kg, &sd_b);
  EXPECT_EQ(rand_a1, rand_a2);
  EXPECT_NE(rand_a1, rand_b);
  EXPECT_TRUE(rand_a1 >= 0.0f && rand_a1 < 1.0f);
  EXPECT_TRUE(rand_b >= 0.0f && rand_b < 1.0f);

  /* Inner entry has pass_id=0 -> inherits outer entry pass_id=7. */
  EXPECT_NEAR(object_pass_id_sd(&kg, &sd_a), 7.0f, 1e-6f);

  /* Inner entry has pass_id=19 -> overrides outer entry pass_id=7. */
  ShaderData sd_c = sd_a;
  sd_c.inst_entries = make_test_entries(0u, 2u);
  EXPECT_NEAR(object_pass_id_sd(&kg, &sd_c), 19.0f, 1e-6f);

  /* No non-zero override -> falls back to leaf object pass_id=42. */
  ShaderData sd_d = sd_a;
  sd_d.inst_entries = make_test_entries(1u);
  sd_d.inst_idx = make_test_inst_idx(0u);
  EXPECT_NEAR(object_pass_id_sd(&kg, &sd_d), 42.0f, 1e-6f);
}

TEST(MultilevelShadowLink, FeatureRequestRequiresBothFlags)
{
  const KernelFeatureRequest req = KernelFeatureRequest::all(KERNEL_FEATURE_MULTILEVEL_INSTANCING |
                                                             KERNEL_FEATURE_SHADOW_LINKING);
  EXPECT_FALSE(req.test(0ull));
  EXPECT_FALSE(req.test(KERNEL_FEATURE_MULTILEVEL_INSTANCING));
  EXPECT_FALSE(req.test(KERNEL_FEATURE_SHADOW_LINKING));
  EXPECT_TRUE(req.test(KERNEL_FEATURE_MULTILEVEL_INSTANCING | KERNEL_FEATURE_SHADOW_LINKING));
  EXPECT_TRUE(req.test(KERNEL_FEATURE_MULTILEVEL_INSTANCING | KERNEL_FEATURE_SHADOW_LINKING |
                       KERNEL_FEATURE_PATH_TRACING));
}

TEST(MultilevelShadowLink, ResolveShaderFlagsOverridesEmissionAndTransparentShadow)
{
  KernelShader shaders[3] = {};
  shaders[0].flags = 0;                         /* opaque non-emissive base */
  shaders[1].flags = SD_HAS_EMISSION;           /* emissive override */
  shaders[2].flags = SD_HAS_TRANSPARENT_SHADOW; /* transparent-shadow override */

  KernelInstanceEntry kentries[2] = {};
  kentries[0] = make_test_kentry();
  kentries[0].shader_override_index = 1;
  kentries[0].flags = INSTANCE_ENTRY_STRONGER_SHADER;
  kentries[1] = make_test_kentry();
  kentries[1].shader_override_index = 2;
  kentries[1].flags = INSTANCE_ENTRY_STRONGER_SHADER;

  uint object_flags[1] = {0};
  uint tri_shaders[1] = {0u};

  KernelGlobalsCPU kg_base = {};
  kg_base.data.kernel_features = KERNEL_FEATURE_MULTILEVEL_INSTANCING |
                                 KERNEL_FEATURE_SHADOW_LINKING;
  kg_base.shaders.data = shaders;
  kg_base.shaders.width = 3;
  kg_base.instance_entries.data = kentries;
  kg_base.instance_entries.width = 2;
  kg_base.object_flag.data = object_flags;
  kg_base.object_flag.width = 1;
  kg_base.tri_shader.data = tri_shaders;
  kg_base.tri_shader.width = 1;
  Profiler profiler;
  ThreadKernelGlobalsCPU kg_storage(kg_base, nullptr, profiler, 0);
  KernelGlobals kg = &kg_storage;

  const uint prim_shader = intersection_get_raw_shader_from_isect_prim(kg, 0, PRIMITIVE_TRIANGLE);
  const uint resolved_em = multilevel_resolve_shader(
      kg, prim_shader, 0, make_test_entries(0u), make_test_inst_idx(0u));
  EXPECT_EQ(kernel_data_fetch(shaders, (resolved_em & uint(SHADER_MASK))).flags,
            int(SD_HAS_EMISSION));

  const uint resolved_tr = multilevel_resolve_shader(
      kg, prim_shader, 0, make_test_entries(1u), make_test_inst_idx(0u));
  EXPECT_EQ(kernel_data_fetch(shaders, (resolved_tr & uint(SHADER_MASK))).flags,
            int(SD_HAS_TRANSPARENT_SHADOW));
}

CCL_NAMESPACE_END

#ifdef CYCLES_MULTILEVEL_KERNEL_EVAL_STANDALONE_MAIN
int main()
{
  int passed = 0;
  for (const StandaloneTestEntry &t : standalone_tests()) {
    const int before = standalone_failures();
    t.fn();
    if (standalone_failures() == before) {
      std::cout << "[PASS] " << t.suite << "." << t.name << "\n";
      passed++;
    }
    else {
      std::cout << "[FAIL] " << t.suite << "." << t.name << "\n";
    }
  }
  std::cout << "Summary: " << passed << " passed, " << standalone_failures() << " failed.\n";
  return standalone_failures() == 0 ? 0 : 1;
}
#endif
