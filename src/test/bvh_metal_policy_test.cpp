/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef CYCLES_BVH_METAL_POLICY_STANDALONE_MAIN
#  include <cstdio>
#  include <iostream>
#  include <sstream>
#  include <vector>
#else
#  include <gtest/gtest.h>
#endif

#include <climits>
#include <limits>

#include "bvh/params.h"
#include "device/metal/bvh_policy.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

#ifdef CYCLES_BVH_METAL_POLICY_STANDALONE_MAIN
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
#  define EXPECT_GT(a, b) StandaloneAssertStream(!((a) > (b)), __FILE__, __LINE__, #a " > " #b)
#endif

CCL_NAMESPACE_BEGIN

TEST(BVHMetalPolicy, StandardLimitsDynamicAllowsRefitAndFastBuild)
{
  EXPECT_EQ(kMetalRTStandardMaxInstances, size_t(1) << 24);

  const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
      100000, BVH_TYPE_DYNAMIC, /*support_refit_blas=*/true, /*requested_refit=*/true,
      /*device_extended_limits=*/false);

  EXPECT_FALSE(policy.extended_limits);
  EXPECT_TRUE(policy.allow_refit_fast_build);
  EXPECT_TRUE(policy.refit);
  EXPECT_FALSE(policy.use_fast_trace);
}

TEST(BVHMetalPolicy, StandardLimitsBoundaryAt2To24)
{
  const size_t boundary = size_t(1) << 24; /* 16,777,216 */
  const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
      boundary, BVH_TYPE_DYNAMIC, /*support_refit_blas=*/true, /*requested_refit=*/true,
      /*device_extended_limits=*/false);

  EXPECT_FALSE(policy.extended_limits);
  EXPECT_TRUE(policy.allow_refit_fast_build);
  EXPECT_TRUE(policy.refit);
  EXPECT_FALSE(policy.use_fast_trace);
}

TEST(BVHMetalPolicy, ExtendedLimitsAbove2To24DisallowsRefitFastBuild)
{
  const size_t counts[] = {(size_t(1) << 24) + 1, 49218530};
  const BVHType types[] = {BVH_TYPE_DYNAMIC, BVH_TYPE_STATIC};

  for (const size_t count : counts) {
    for (const BVHType bvh_type : types) {
      for (const bool device_extended : {false, true}) {
        const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
            count, bvh_type, /*support_refit_blas=*/true, /*requested_refit=*/true,
            device_extended);

        EXPECT_TRUE(policy.extended_limits);
        EXPECT_FALSE(policy.refit);
        EXPECT_FALSE(policy.allow_refit_fast_build);
        EXPECT_TRUE(policy.use_fast_trace);
      }
    }
  }
}

TEST(BVHMetalPolicy, StaticBVHAtStandardLimitsUsesFastTrace)
{
  const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
      100000, BVH_TYPE_STATIC, /*support_refit_blas=*/true, /*requested_refit=*/true,
      /*device_extended_limits=*/false);

  EXPECT_FALSE(policy.extended_limits);
  EXPECT_FALSE(policy.allow_refit_fast_build);
  EXPECT_TRUE(policy.use_fast_trace);
  EXPECT_FALSE(policy.refit);
}

TEST(BVHMetalPolicy, UnsupportedRefitBlasFallsBackToFastTrace)
{
  const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
      100000, BVH_TYPE_DYNAMIC, /*support_refit_blas=*/false, /*requested_refit=*/true,
      /*device_extended_limits=*/false);

  EXPECT_FALSE(policy.extended_limits);
  EXPECT_FALSE(policy.allow_refit_fast_build);
  EXPECT_TRUE(policy.use_fast_trace);
  EXPECT_FALSE(policy.refit);
}

TEST(BVHMetalPolicy, DeviceExtendedLimitsPreservedBelowThreshold)
{
  const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
      100000, BVH_TYPE_DYNAMIC, /*support_refit_blas=*/true, /*requested_refit=*/false,
      /*device_extended_limits=*/true);

  EXPECT_TRUE(policy.extended_limits);
  EXPECT_TRUE(policy.allow_refit_fast_build);
  EXPECT_FALSE(policy.use_fast_trace);
  EXPECT_FALSE(policy.refit);
}

TEST(BVHMetalPolicy, CountTotalTLASInstancesIncludesPackedTransforms)
{
  vector<unique_ptr<Object>> storage;
  vector<Object *> objects;

  /* 3 unpacked objects. */
  for (int i = 0; i < 3; ++i) {
    storage.push_back(make_unique<Object>());
    objects.push_back(storage.back().get());
  }

  /* 2 packed objects with 10,000,000 and 7,000,000 packed instances. */
  {
    auto ob = make_unique<Object>();
    ob->instance_tfm.resize(10000000);
    objects.push_back(ob.get());
    storage.push_back(std::move(ob));
  }
  {
    auto ob = make_unique<Object>();
    ob->instance_tfm.resize(7000000);
    objects.push_back(ob.get());
    storage.push_back(std::move(ob));
  }

  const size_t total = count_total_tlas_instances(objects);
  EXPECT_EQ(total, size_t(17000005));
  EXPECT_GT(total, kMetalRTStandardMaxInstances);

  /* Verify feeding the counted total into the policy automatically triggers extended limits
   * and disables Refit | PreferFastBuild even on BVH_TYPE_DYNAMIC. */
  const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
      total, BVH_TYPE_DYNAMIC, /*support_refit_blas=*/true, /*requested_refit=*/true,
      /*device_extended_limits=*/false);
  EXPECT_TRUE(policy.extended_limits);
  EXPECT_FALSE(policy.allow_refit_fast_build);
  EXPECT_FALSE(policy.refit);
  EXPECT_TRUE(policy.use_fast_trace);
}

TEST(BVHMetalPolicy, BLASPolicyDynamicStandardLimitsAllowsRefit)
{
  const MetalBLASBuildPolicy policy = compute_metal_blas_build_policy(
      BVH_TYPE_DYNAMIC, /*support_refit_blas=*/true, /*requested_refit=*/true,
      /*extended_limits=*/false);

  EXPECT_FALSE(policy.use_fast_trace);
  EXPECT_TRUE(policy.refit);
}

TEST(BVHMetalPolicy, BLASPolicyDynamicExtendedLimitsForcesFastTraceAndDisablesRefit)
{
  const MetalBLASBuildPolicy policy = compute_metal_blas_build_policy(
      BVH_TYPE_DYNAMIC, /*support_refit_blas=*/true, /*requested_refit=*/true,
      /*extended_limits=*/true);

  EXPECT_TRUE(policy.use_fast_trace);
  EXPECT_FALSE(policy.refit);
}

TEST(BVHMetalPolicy, BLASPolicyStaticStandardLimitsUsesFastTraceAndDisablesRefit)
{
  const MetalBLASBuildPolicy policy = compute_metal_blas_build_policy(
      BVH_TYPE_STATIC, /*support_refit_blas=*/true, /*requested_refit=*/true,
      /*extended_limits=*/false);

  EXPECT_TRUE(policy.use_fast_trace);
  EXPECT_FALSE(policy.refit);
}

TEST(BVHMetalPolicy, BLASPolicyUnsupportedRefitFallsBackToFastTrace)
{
  const MetalBLASBuildPolicy policy = compute_metal_blas_build_policy(
      BVH_TYPE_DYNAMIC, /*support_refit_blas=*/false, /*requested_refit=*/true,
      /*extended_limits=*/false);

  EXPECT_TRUE(policy.use_fast_trace);
  EXPECT_FALSE(policy.refit);
}

TEST(BVHMetalPolicy, MaxIntersectWorkSizePolicyAndConstants)
{
  EXPECT_EQ(kMetalRTExtendedLimitsMaxIntersectWorkSize, 32768);
  EXPECT_EQ(kMetalRTExtendedLimitsMaxConcurrentStates, 262144);
  EXPECT_EQ(kMetalRTExtendedLimitsMaxConcurrentStates % 65536, 0);

  EXPECT_EQ(compute_metal_max_intersect_work_size(/*extended_limits=*/false, /*env_override=*/0),
            INT_MAX);
  EXPECT_EQ(compute_metal_max_intersect_work_size(/*extended_limits=*/true, /*env_override=*/0),
            32768);
  EXPECT_EQ(
      compute_metal_max_intersect_work_size(/*extended_limits=*/true, /*env_override=*/8192),
      8192);
  EXPECT_EQ(
      compute_metal_max_intersect_work_size(/*extended_limits=*/false, /*env_override=*/2048),
      2048);
  EXPECT_EQ(compute_metal_max_intersect_work_size(/*extended_limits=*/true, /*env_override=*/-1),
            32768);
  EXPECT_EQ(compute_metal_max_intersect_work_size(/*extended_limits=*/false, /*env_override=*/-1),
            INT_MAX);
}

TEST(BVHMetalPolicy, ExtendedLimitsInteractivityYieldPolicy)
{
  EXPECT_EQ(kMetalRTExtendedLimitsYieldThresholdSec, 0.04);
  EXPECT_EQ(kMetalRTExtendedLimitsYieldMs, 16);

  /* Zero cost on standard scenes regardless of command buffer duration or env override. */
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/false, /*cmd_buffer_seconds=*/0.5, /*env_override_ms=*/-1),
            0);
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/false, /*cmd_buffer_seconds=*/0.5, /*env_override_ms=*/32),
            0);

  /* Fast shade/sort dispatches below threshold never yield. */
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/true, /*cmd_buffer_seconds=*/0.01, /*env_override_ms=*/-1),
            0);
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/true, /*cmd_buffer_seconds=*/0.01, /*env_override_ms=*/32),
            0);

  /* At and above threshold, default yields 16 ms. */
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/true, /*cmd_buffer_seconds=*/0.04, /*env_override_ms=*/-1),
            16);
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/true, /*cmd_buffer_seconds=*/0.15, /*env_override_ms=*/-1),
            16);

  /* Explicit env overrides: 0 disables, positive value overrides default. */
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/true, /*cmd_buffer_seconds=*/0.15, /*env_override_ms=*/0),
            0);
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/true, /*cmd_buffer_seconds=*/0.15, /*env_override_ms=*/32),
            32);

  /* NaN command buffer duration must fail closed and never yield. */
  const double nan_sec = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/true, /*cmd_buffer_seconds=*/nan_sec, /*env_override_ms=*/-1),
            0);
  EXPECT_EQ(compute_metal_extended_limits_yield_ms(
                /*extended_limits=*/true, /*cmd_buffer_seconds=*/nan_sec, /*env_override_ms=*/32),
            0);
}

TEST(BVHMetalPolicy, NestedFiftyMillionEffectiveInstancesStaysUnderPerIASLimit)
{
  /* 10,000 trees x 5,000 leaves = 50,000,000 effective instances,
   * while max_single_ias_instances = 10,000 <= 2^24. */
  const size_t max_single_ias_instances = 10000;
  const size_t max_prim_count = 50000;
  EXPECT_FALSE(compute_metal_multilevel_needs_extended_limits(max_single_ias_instances,
                                                              max_prim_count));

  const MetalTLASBuildPolicy policy = compute_metal_tlas_build_policy(
      max_single_ias_instances,
      BVH_TYPE_DYNAMIC,
      /*support_refit_blas=*/true,
      /*requested_refit=*/true,
      /*device_extended_limits=*/false);
  EXPECT_FALSE(policy.extended_limits);
  EXPECT_TRUE(policy.allow_refit_fast_build);
  EXPECT_TRUE(policy.refit);
  EXPECT_FALSE(policy.use_fast_trace);
}

TEST(BVHMetalPolicy, PerIASPolicyEnablesExtendedLimitsDeviceWideIfAnySingleIASExceedsLimit)
{
  const size_t inst_boundary = size_t(1) << 24;
  const size_t prim_boundary = size_t(1) << 28;

  EXPECT_FALSE(compute_metal_multilevel_needs_extended_limits(inst_boundary, prim_boundary));
  EXPECT_TRUE(compute_metal_multilevel_needs_extended_limits(inst_boundary + 1, 50000));
  EXPECT_TRUE(compute_metal_multilevel_needs_extended_limits(10000, prim_boundary + 1));

  /* Once device-wide extended_limits is enabled, even smaller sub-IASes receive
   * extended_limits = true so all BLASes and IASes match. */
  const bool device_extended = compute_metal_multilevel_needs_extended_limits(inst_boundary + 1,
                                                                              50000);
  EXPECT_TRUE(device_extended);
  const MetalTLASBuildPolicy sub_policy = compute_metal_tlas_build_policy(
      5000,
      BVH_TYPE_DYNAMIC,
      /*support_refit_blas=*/true,
      /*requested_refit=*/true,
      device_extended);
  EXPECT_TRUE(sub_policy.extended_limits);
}

TEST(BVHMetalPolicy, MultiEntryIASUserIDAndInstanceOffsetRoundTrip)
{
  struct EntrySpec {
    uint32_t entry_id;
    uint32_t base_offset;
    uint32_t count;
  };
  const EntrySpec entries[] = {
      {0u, 0u, 1500000u},
      {17u, 1500000u, 2200000u},
      {65535u, 3700000u, 1000000u},
  };

  /* Regular single-level root object userIDs must never set the multi-level flag. */
  EXPECT_FALSE(is_metal_multilevel_user_id(0u));
  EXPECT_FALSE(is_metal_multilevel_user_id(12345u));
  EXPECT_FALSE(is_metal_multilevel_user_id(uint32_t(1u << 28)));

  for (const EntrySpec &e : entries) {
    const uint32_t encoded = encode_metal_multilevel_user_id(e.entry_id);
    EXPECT_TRUE(is_metal_multilevel_user_id(encoded));
    EXPECT_FALSE(is_metal_multilevel_wrapper_user_id(encoded));
    EXPECT_EQ(encoded, (kMetalRTMultilevelUserIDFlag | (e.entry_id & 0xFFFFu)));
    EXPECT_EQ(decode_metal_multilevel_entry_id(encoded), e.entry_id);

    const uint32_t local_indices[] = {0u, 1u, e.count / 2u, e.count - 1u};
    for (const uint32_t local : local_indices) {
      const uint32_t hw_instance_id = e.base_offset + local;
      EXPECT_EQ(decode_metal_multilevel_local_instance_index(hw_instance_id, e.base_offset),
                local);
    }
  }

  const uint32_t wrapper_id = encode_metal_multilevel_wrapper_user_id();
  EXPECT_TRUE(is_metal_multilevel_user_id(wrapper_id));
  EXPECT_TRUE(is_metal_multilevel_wrapper_user_id(wrapper_id));
  EXPECT_FALSE(is_metal_multilevel_wrapper_user_id(0u));
}

CCL_NAMESPACE_END

#ifdef CYCLES_BVH_METAL_POLICY_STANDALONE_MAIN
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
    std::printf("cycles_bvh_metal_policy_test: all tests passed\n");
    return 0;
  }
  std::printf("[  FAILED  ] %d assertion failures.\n", failures);
  return 1;
}
#endif
