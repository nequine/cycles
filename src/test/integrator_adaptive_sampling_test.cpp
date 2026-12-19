/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <climits>

#ifdef CYCLES_ADAPTIVE_SAMPLING_STANDALONE_MAIN
#  include <cstdio>
#  include <iostream>
#  include <sstream>
#  include <vector>
#else
#  include <gtest/gtest.h>
#endif

#include "integrator/adaptive_sampling.h"
#include "integrator/path_trace_work_gpu.h"
#include "util/vector.h"

#ifdef CYCLES_ADAPTIVE_SAMPLING_STANDALONE_MAIN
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

#  define ASSERT_GT(a, b) \
    do { \
      if (!((a) > (b))) { \
        StandaloneAssertStream(true, __FILE__, __LINE__, #a " > " #b); \
        return; \
      } \
    } while (0)
#endif

CCL_NAMESPACE_BEGIN

TEST(AdaptiveSampling, schedule_samples)
{
  AdaptiveSampling adaptive_sampling;
  adaptive_sampling.use = true;
  adaptive_sampling.min_samples = 0;
  adaptive_sampling.adaptive_step = 4;

  for (int sample = 2; sample < 32; ++sample) {
    for (int num_samples = 8; num_samples < 32; ++num_samples) {
      const int num_samples_aligned = adaptive_sampling.align_samples(sample, num_samples);
      /* NOTE: `sample + num_samples_aligned` is the number of samples after rendering, so need
       * to convert this to the 0-based index of the last sample. */
      EXPECT_TRUE(adaptive_sampling.need_filter(sample + num_samples_aligned - 1));
    }
  }
}

TEST(AdaptiveSampling, align_samples)
{
  AdaptiveSampling adaptive_sampling;
  adaptive_sampling.use = true;
  adaptive_sampling.min_samples = 11 /* Rounded result of `sqrt(128)`. */;
  adaptive_sampling.adaptive_step = 4;

  /* Filtering will happen at the following samples:
   * 15, 19, 23, 27, 31, 35, 39, 43 */

  /* Requested sample and number of samples will result in number of samples lower than
   * `min_samples`. */
  EXPECT_EQ(adaptive_sampling.align_samples(0, 4), 4);
  EXPECT_EQ(adaptive_sampling.align_samples(0, 7), 7);

  /* Request number of samples higher than the minimum samples before filter, but prior to the
   * first sample at which filtering will happen. */
  EXPECT_EQ(adaptive_sampling.align_samples(0, 15), 15);

  /* When rendering many samples from the very beginning, limit number of samples by the first
   * sample at which filtering is to happen. */
  EXPECT_EQ(adaptive_sampling.align_samples(0, 16), 16);
  EXPECT_EQ(adaptive_sampling.align_samples(0, 17), 16);
  EXPECT_EQ(adaptive_sampling.align_samples(0, 20), 16);
  EXPECT_EQ(adaptive_sampling.align_samples(0, 60), 16);

  /* Similar to above, but start sample is not 0. */
  EXPECT_EQ(adaptive_sampling.align_samples(9, 8), 7);
  EXPECT_EQ(adaptive_sampling.align_samples(9, 20), 7);
  EXPECT_EQ(adaptive_sampling.align_samples(9, 60), 7);

  /* Start sample is past the minimum required samples, but prior to the first filter sample. */
  EXPECT_EQ(adaptive_sampling.align_samples(12, 6), 4);
  EXPECT_EQ(adaptive_sampling.align_samples(12, 20), 4);
  EXPECT_EQ(adaptive_sampling.align_samples(12, 60), 4);

  /* Start sample is the sample which is to be filtered. */
  EXPECT_EQ(adaptive_sampling.align_samples(15, 4), 1);
  EXPECT_EQ(adaptive_sampling.align_samples(15, 6), 1);
  EXPECT_EQ(adaptive_sampling.align_samples(15, 10), 1);
  EXPECT_EQ(adaptive_sampling.align_samples(58, 2), 2);

  /* Start sample is past the sample which is to be filtered. */
  EXPECT_EQ(adaptive_sampling.align_samples(16, 3), 3);
  EXPECT_EQ(adaptive_sampling.align_samples(16, 4), 4);
  EXPECT_EQ(adaptive_sampling.align_samples(16, 5), 4);
  EXPECT_EQ(adaptive_sampling.align_samples(16, 10), 4);

  /* Should never exceed requested number of samples. */
  EXPECT_EQ(adaptive_sampling.align_samples(15, 2), 1);
  EXPECT_EQ(adaptive_sampling.align_samples(16, 2), 2);
  EXPECT_EQ(adaptive_sampling.align_samples(17, 2), 2);
  EXPECT_EQ(adaptive_sampling.align_samples(18, 2), 2);
}

TEST(AdaptiveSampling, need_filter)
{
  AdaptiveSampling adaptive_sampling;
  adaptive_sampling.use = true;
  adaptive_sampling.min_samples = 11 /* Rounded result of `sqrt(128)`. */;
  adaptive_sampling.adaptive_step = 4;

  const vector<int> expected_samples_to_filter = {
      {15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59}};

  vector<int> actual_samples_to_filter;
  for (int sample = 0; sample < 60; ++sample) {
    if (adaptive_sampling.need_filter(sample)) {
      actual_samples_to_filter.push_back(sample);
    }
  }

  EXPECT_EQ(actual_samples_to_filter, expected_samples_to_filter);
}

TEST(AdaptiveSampling, progressive_high_spp_step)
{
  AdaptiveSampling adaptive_sampling;
  adaptive_sampling.use = true;
  adaptive_sampling.min_samples = 64;
  adaptive_sampling.adaptive_step = 16;

  /* Exact base step below 256 spp, then power-of-two progression up to 256. */
  EXPECT_EQ(adaptive_sampling.step_for_sample(64), 16);
  EXPECT_EQ(adaptive_sampling.step_for_sample(255), 16);
  EXPECT_EQ(adaptive_sampling.step_for_sample(256), 32);
  EXPECT_EQ(adaptive_sampling.step_for_sample(511), 32);
  EXPECT_EQ(adaptive_sampling.step_for_sample(512), 64);
  EXPECT_EQ(adaptive_sampling.step_for_sample(1024), 128);
  EXPECT_EQ(adaptive_sampling.step_for_sample(2048), 256);
  EXPECT_EQ(adaptive_sampling.step_for_sample(4095), 256);

  /* Every scheduled chunk across 0..4096 must land exactly on a filter point, never skip one,
   * and significantly reduce total barrier count vs fixed 16-sample checks (252 -> 44). */
  int sample = 0;
  int barriers = 0;
  while (sample < 4096) {
    const int n = adaptive_sampling.align_samples(sample, 4096 - sample);
    ASSERT_GT(n, 0);
    for (int s = sample; s < sample + n - 1; ++s) {
      EXPECT_FALSE(adaptive_sampling.need_filter(s)) << "Skipped filter at sample " << s;
    }
    EXPECT_TRUE(adaptive_sampling.need_filter(sample + n - 1))
        << "Did not land on filter at sample " << (sample + n - 1);
    sample += n;
    barriers++;
  }
  EXPECT_EQ(sample, 4096);
  EXPECT_EQ(barriers, 44);
}

TEST(PathTraceWorkGPUHelpers, DrainTailCompactionHysteresis)
{
  const int max_paths = 1 << 20; /* 1,048,576 */
  /* Below 262144 high-water floor: do not compact on drain trigger. */
  EXPECT_FALSE(gpu_should_compact_main_paths(262143, 1000, max_paths, false));
  /* At/above 262144 floor: compact iff max_active >= 4 * num_active_main. */
  EXPECT_TRUE(gpu_should_compact_main_paths(262144, 65536, max_paths, false));
  EXPECT_FALSE(gpu_should_compact_main_paths(262144, 65537, max_paths, false));
  /* Zero active main paths with stale high-water mark: compact (O(1) reset). */
  EXPECT_TRUE(gpu_should_compact_main_paths(500000, 0, max_paths, false));
  /* ADRRS headroom trigger (> 7/8 max_paths while active < 5/8 max_paths). */
  EXPECT_TRUE(gpu_should_compact_main_paths(950000, 600000, max_paths, true));
  EXPECT_FALSE(gpu_should_compact_main_paths(950000, 600000, max_paths, false));
  EXPECT_FALSE(gpu_should_compact_main_paths(950000, 700000, max_paths, true));
  /* Integer overflow safety for large path counts. */
  EXPECT_FALSE(gpu_should_compact_main_paths(262144, 1 << 29, max_paths, false));
  EXPECT_TRUE(gpu_should_compact_main_paths(500000000, 300000000, 1 << 29, true));
  EXPECT_FALSE(gpu_should_compact_main_paths(400000000, 300000000, 1 << 29, true));
}

TEST(PathTraceWorkGPUHelpers, ActiveSortPartitionsClamping)
{
  EXPECT_EQ(gpu_active_sort_partitions(0, 65536, 256), 1);
  EXPECT_EQ(gpu_active_sort_partitions(1, 65536, 256), 1);
  EXPECT_EQ(gpu_active_sort_partitions(65536, 65536, 256), 1);
  EXPECT_EQ(gpu_active_sort_partitions(65537, 65536, 256), 2);
  EXPECT_EQ(gpu_active_sort_partitions(1000000, 65536, 8), 8);
  EXPECT_EQ(gpu_active_sort_partitions(100000, 0, 256), 256);
  EXPECT_EQ(gpu_active_sort_partitions(100000, -1, 256), 256);
  EXPECT_EQ(gpu_active_sort_partitions(100000, 65536, 0), 1);
  EXPECT_EQ(gpu_active_sort_partitions(100000, 0, -4), 1);
  EXPECT_EQ(gpu_active_sort_partitions(INT_MAX, 1, 256), 256);
}

CCL_NAMESPACE_END

#ifdef CYCLES_ADAPTIVE_SAMPLING_STANDALONE_MAIN
int main()
{
  for (const auto &entry : standalone_tests()) {
    entry.fn();
  }
  const int failures = standalone_failures();
  if (failures == 0) {
    std::printf("cycles_integrator_adaptive_sampling_test: all tests passed\n");
    return 0;
  }
  std::printf("cycles_integrator_adaptive_sampling_test: %d failures\n", failures);
  return 1;
}
#endif
