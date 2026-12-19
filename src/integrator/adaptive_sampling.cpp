/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "integrator/adaptive_sampling.h"

#include "util/math.h"

CCL_NAMESPACE_BEGIN

AdaptiveSampling::AdaptiveSampling() = default;

int AdaptiveSampling::step_for_sample(const int sample) const
{
  if (adaptive_step <= 1) {
    return 1;
  }
  int step = adaptive_step;
  const int max_step = max(adaptive_step, 256);
  while (step < max_step && sample >= step * 16) {
    step <<= 1;
  }
  return step;
}

int AdaptiveSampling::align_samples(const int start_sample, const int num_samples) const
{
  if (!use) {
    return num_samples;
  }

  /* 0-based sample index at which first filtering will happen. */
  const int first_step = step_for_sample(min_samples + 1);
  const int first_filter_sample = (min_samples + 1) | (first_step - 1);

  /* Allow as many samples as possible until the first filter sample. */
  if (start_sample + num_samples <= first_filter_sample) {
    return num_samples;
  }

  const int base_sample = max(first_filter_sample, start_sample);
  const int step = step_for_sample(base_sample);
  const int next_filter_sample = base_sample | (step - 1);

  const int num_samples_until_filter = next_filter_sample - start_sample + 1;

  return min(num_samples_until_filter, num_samples);
}

bool AdaptiveSampling::need_filter(const int sample) const
{
  if (!use) {
    return false;
  }

  if (sample <= min_samples) {
    return false;
  }

  const int step = step_for_sample(sample);
  return (sample & (step - 1)) == (step - 1);
}

CCL_NAMESPACE_END
