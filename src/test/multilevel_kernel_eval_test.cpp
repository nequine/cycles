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

#include "util/defines.h"
#include "util/types.h"
#include "kernel/device/cpu/compat.h"
#include "kernel/device/cpu/globals.h"
#include "kernel/types.h"
#include "kernel/integrator/state.h"
#include "kernel/integrator/state_util.h"
#include "kernel/bvh/util.h"
#include "kernel/bvh/intersect_filter.h"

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
