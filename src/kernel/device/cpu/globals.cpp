/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "kernel/device/cpu/globals.h"
#include "kernel/integrator/state.h"
#include "kernel/osl/globals.h"

#include "util/guiding.h"  // IWYU pragma: keep
#include "util/profiling.h"

#include <utility>

CCL_NAMESPACE_BEGIN

ThreadKernelGlobalsCPU::ThreadKernelGlobalsCPU(const KernelGlobalsCPU &kernel_globals,
                                               OSLGlobals *osl_globals,
                                               Profiler &cpu_profiler,
                                               const int thread_index)
    : KernelGlobalsCPU(kernel_globals),
#ifdef WITH_OSL
      osl(osl_globals, thread_index),
#endif
      cpu_profiler_(cpu_profiler)
{
#ifndef WITH_OSL
  (void)thread_index;
  (void)osl_globals;
#endif

#if defined(WITH_PATH_GUIDING)
  opgl_path_segment_storage = make_unique<openpgl::cpp::PathSegmentStorage>();
#endif
}

ThreadKernelGlobalsCPU::ThreadKernelGlobalsCPU(ThreadKernelGlobalsCPU &&other) noexcept
    : KernelGlobalsCPU(std::move(other)),
#ifdef WITH_OSL
      osl(std::move(other.osl)),
#endif
#if defined(__PATH_GUIDING__)
      opgl_sample_data_storage(other.opgl_sample_data_storage),
      opgl_guiding_field(other.opgl_guiding_field),
      opgl_path_segment_storage(std::move(other.opgl_path_segment_storage)),
      opgl_path_segment_storage_size(other.opgl_path_segment_storage_size),
      opgl_surface_sampling_distribution(std::move(other.opgl_surface_sampling_distribution)),
      opgl_volume_sampling_distribution(std::move(other.opgl_volume_sampling_distribution)),
#endif
      adrrs_split_stack(other.adrrs_split_stack),
      adrrs_split_stack_top(other.adrrs_split_stack_top),
      cpu_profiler_(other.cpu_profiler_)
{
  other.adrrs_split_stack = nullptr;
  other.adrrs_split_stack_top = 0;
}

ThreadKernelGlobalsCPU::~ThreadKernelGlobalsCPU()
{
  delete[] adrrs_split_stack;
}

void ThreadKernelGlobalsCPU::start_profiling()
{
  cpu_profiler_.add_state(&profiler);
}

void ThreadKernelGlobalsCPU::stop_profiling()
{
  cpu_profiler_.remove_state(&profiler);
}

void ThreadKernelGlobalsCPU::ensure_adrrs_split_stack()
{
  if (adrrs_split_stack == nullptr) {
    adrrs_split_stack = new IntegratorSplitBranchCPU[ADRRS_CPU_SPLIT_STACK_SIZE + 1];
  }
}

CCL_NAMESPACE_END
