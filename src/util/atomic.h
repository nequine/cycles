/* SPDX-FileCopyrightText: 2014-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifndef __KERNEL_GPU__

/* Using atomic ops header from Blender. */
#  include "atomic_ops.h"  // IWYU pragma: export

#  define atomic_add_and_fetch_float(p, x) atomic_add_and_fetch_fl((p), (x))
#  define atomic_compare_and_swap_float(p, old_val, new_val) \
    atomic_cas_float((p), (old_val), (new_val))

#  define atomic_fetch_and_inc_uint32(p) atomic_fetch_and_add_uint32((p), 1)
#  define atomic_fetch_and_dec_uint32(p) atomic_fetch_and_add_uint32((p), -1)
#  define atomic_compare_and_swap_uint32(p, old_val, new_val) \
    atomic_cas_uint32((p), (old_val), (new_val))

static inline void atomic_thread_fence_release()
{
  __atomic_thread_fence(__ATOMIC_RELEASE);
}

static inline void atomic_thread_fence_acquire()
{
  __atomic_thread_fence(__ATOMIC_ACQUIRE);
}

static inline void atomic_max_nonneg_float(float *p, const float val)
{
  union {
    uint32_t u;
    float f;
  } conv;
  conv.f = val;
  const uint32_t new_bits = conv.u;
  uint32_t *u = (uint32_t *)p;
  uint32_t old_bits = *u;
  while (old_bits < new_bits) {
    const uint32_t prev = atomic_cas_uint32(u, old_bits, new_bits);
    if (prev == old_bits) {
      break;
    }
    old_bits = prev;
  }
}

static inline void atomic_min_nonneg_float(float *p, const float val)
{
  union {
    uint32_t u;
    float f;
  } conv;
  conv.f = val;
  const uint32_t new_bits = conv.u;
  uint32_t *u = (uint32_t *)p;
  uint32_t old_bits = *u;
  while (old_bits > new_bits) {
    const uint32_t prev = atomic_cas_uint32(u, old_bits, new_bits);
    if (prev == old_bits) {
      break;
    }
    old_bits = prev;
  }
}

#  define CCL_LOCAL_MEM_FENCE 0
#  define ccl_barrier(flags) ((void)0)

#else /* __KERNEL_GPU__ */

#  ifndef __KERNEL_ONEAPI__
#    define atomic_fetch_and_add_uint32_shared atomic_fetch_and_add_uint32
#  endif

#  if defined(__KERNEL_CUDA__) || defined(__KERNEL_HIP__)

#    define atomic_add_and_fetch_float(p, x) (atomicAdd((float *)(p), (float)(x)) + (float)(x))

#    define atomic_fetch_and_add_uint32(p, x) atomicAdd((unsigned int *)(p), (unsigned int)(x))
#    define atomic_fetch_and_sub_uint32(p, x) atomicSub((unsigned int *)(p), (unsigned int)(x))
#    define atomic_fetch_and_inc_uint32(p) atomic_fetch_and_add_uint32((p), 1)
#    define atomic_fetch_and_dec_uint32(p) atomic_fetch_and_sub_uint32((p), 1)
#    define atomic_fetch_and_or_uint32(p, x) atomicOr((unsigned int *)(p), (unsigned int)(x))
#    define atomic_compare_and_swap_uint32(p, old_val, new_val) \
      atomicCAS((unsigned int *)(p), (unsigned int)(old_val), (unsigned int)(new_val))
#    define atomic_load_uint32(p) (*(volatile unsigned int *)(p))
#    define atomic_store_uint32(p, val) (*(volatile unsigned int *)(p) = (unsigned int)(val))
#    define atomic_thread_fence_release() __threadfence()
#    define atomic_thread_fence_acquire() __threadfence()

ccl_device_inline float atomic_compare_and_swap_float(volatile float *dest,
                                                      const float old_val,
                                                      const float new_val)
{
  union {
    unsigned int int_value;
    float float_value;
  } new_value, prev_value, result;
  prev_value.float_value = old_val;
  new_value.float_value = new_val;
  result.int_value = atomicCAS((unsigned int *)dest, prev_value.int_value, new_value.int_value);
  return result.float_value;
}

ccl_device_inline void atomic_max_nonneg_float(float *p, const float val)
{
  union {
    unsigned int u;
    float f;
  } conv;
  conv.f = val;
  atomicMax((unsigned int *)p, conv.u);
}

ccl_device_inline void atomic_min_nonneg_float(float *p, const float val)
{
  union {
    unsigned int u;
    float f;
  } conv;
  conv.f = val;
  atomicMin((unsigned int *)p, conv.u);
}

#    define atomic_store_local(p, x) (*(p) = (x))
#    define atomic_load_local(p) (*(p))

#    define CCL_LOCAL_MEM_FENCE
#    define ccl_barrier(flags) __syncthreads()

#  endif /* __KERNEL_CUDA__ */

#  ifdef __KERNEL_METAL__

// global address space versions
ccl_device_inline float atomic_add_and_fetch_float(volatile ccl_global float *_source,
                                                   const float operand)
{
#    if __METAL_VERSION__ >= 300
  return atomic_fetch_add_explicit(
      (ccl_global metal::atomic_float *)_source, operand, metal::memory_order_relaxed);
#    else
  volatile ccl_global metal::atomic_int *source = (ccl_global metal::atomic_int *)_source;
  union {
    int int_value;
    float float_value;
  } new_value, prev_value;
  prev_value.int_value = atomic_load_explicit(source, metal::memory_order_relaxed);
  do {
    new_value.float_value = prev_value.float_value + operand;
  } while (!atomic_compare_exchange_weak_explicit(source,
                                                  &prev_value.int_value,
                                                  new_value.int_value,
                                                  metal::memory_order_relaxed,
                                                  metal::memory_order_relaxed));

  return new_value.float_value;
#    endif
}

template<class T> ccl_device_inline uint32_t atomic_fetch_and_add_uint32(device T *p, const int x)
{
  return atomic_fetch_add_explicit((device metal::atomic_uint *)p, x, metal::memory_order_relaxed);
}

template<class T> ccl_device_inline uint32_t atomic_fetch_and_sub_uint32(device T *p, const int x)
{
  return atomic_fetch_sub_explicit((device metal::atomic_uint *)p, x, metal::memory_order_relaxed);
}

template<class T> ccl_device_inline uint32_t atomic_fetch_and_inc_uint32(device T *p)
{
  return atomic_fetch_add_explicit((device metal::atomic_uint *)p, 1, metal::memory_order_relaxed);
}

template<class T> ccl_device_inline uint32_t atomic_fetch_and_dec_uint32(device T *p)
{
  return atomic_fetch_sub_explicit((device metal::atomic_uint *)p, 1, metal::memory_order_relaxed);
}

template<class T>
ccl_device_inline uint32_t atomic_fetch_and_or_uint32(device T *p, const uint32_t x)
{
  return atomic_fetch_or_explicit((device metal::atomic_uint *)p, x, metal::memory_order_relaxed);
}

ccl_device_inline uint32_t atomic_compare_and_swap_uint32(device uint32_t *p,
                                                          const uint32_t old_val,
                                                          const uint32_t new_val)
{
  uint32_t prev = old_val;
  while (!atomic_compare_exchange_weak_explicit((device metal::atomic_uint *)p,
                                                &prev,
                                                new_val,
                                                metal::memory_order_relaxed,
                                                metal::memory_order_relaxed))
  {
    if (prev != old_val) {
      break;
    }
  }
  return prev;
}

ccl_device_inline uint32_t atomic_load_uint32(const device uint32_t *p)
{
  return atomic_load_explicit((const device metal::atomic_uint *)p, metal::memory_order_relaxed);
}

ccl_device_inline void atomic_store_uint32(device uint32_t *p, const uint32_t val)
{
  atomic_store_explicit((device metal::atomic_uint *)p, val, metal::memory_order_relaxed);
}

/* MSL 3.2+ provides per-thread device-scope atomic_thread_fence safe in divergent control flow.
 * MSL 3.x-4.0 only defines metal::memory_order_relaxed; the mem_device + thread_scope_device
 * fence itself supplies cross-threadgroup device-memory ordering. Earlier MSL (< 3.2) lacks a
 * divergence-safe device fence (threadgroup_barrier would deadlock in divergent control flow). */
ccl_device_inline void atomic_thread_fence_release()
{
#    if __METAL_VERSION__ >= 320
  metal::atomic_thread_fence(
      metal::mem_flags::mem_device, metal::memory_order_relaxed, metal::thread_scope_device);
#    endif
}

ccl_device_inline void atomic_thread_fence_acquire()
{
#    if __METAL_VERSION__ >= 320
  metal::atomic_thread_fence(
      metal::mem_flags::mem_device, metal::memory_order_relaxed, metal::thread_scope_device);
#    endif
}

template<class T>
ccl_device_inline uint32_t atomic_fetch_and_add_uint32(threadgroup T *p, const int x)
{
  return atomic_fetch_add_explicit(
      (threadgroup metal::atomic_uint *)p, x, metal::memory_order_relaxed);
}

template<class T>
ccl_device_inline uint32_t atomic_fetch_and_sub_uint32(threadgroup T *p, const int x)
{
  return atomic_fetch_sub_explicit(
      (threadgroup metal::atomic_uint *)p, x, metal::memory_order_relaxed);
}

template<class T> ccl_device_inline uint32_t atomic_fetch_and_inc_uint32(threadgroup T *p)
{
  return atomic_fetch_add_explicit(
      (threadgroup metal::atomic_uint *)p, 1, metal::memory_order_relaxed);
}

template<class T> ccl_device_inline uint32_t atomic_fetch_and_dec_uint32(threadgroup T *p)
{
  return atomic_fetch_sub_explicit(
      (threadgroup metal::atomic_uint *)p, 1, metal::memory_order_relaxed);
}

template<class T>
ccl_device_inline uint32_t atomic_fetch_and_or_uint32(threadgroup T *p, const uint32_t x)
{
  return atomic_fetch_or_explicit(
      (threadgroup metal::atomic_uint *)p, x, metal::memory_order_relaxed);
}

ccl_device_inline float atomic_compare_and_swap_float(volatile ccl_global float *dest,
                                                      const float old_val,
                                                      const float new_val)
{
#    if __METAL_VERSION__ >= 300
  float prev_value = old_val;
  atomic_compare_exchange_weak_explicit((ccl_global metal::atomic_float *)dest,
                                        &prev_value,
                                        new_val,
                                        metal::memory_order_relaxed,
                                        metal::memory_order_relaxed);
  return prev_value;
#    else
  int prev_value;
  prev_value = __float_as_int(old_val);
  atomic_compare_exchange_weak_explicit((ccl_global metal::atomic_int *)dest,
                                        &prev_value,
                                        __float_as_int(new_val),
                                        metal::memory_order_relaxed,
                                        metal::memory_order_relaxed);
  return __int_as_float(prev_value);
#    endif
}

ccl_device_inline void atomic_max_nonneg_float(ccl_global float *p, const float val)
{
  atomic_fetch_max_explicit(
      (device metal::atomic_uint *)p, as_type<uint32_t>(val), metal::memory_order_relaxed);
}

ccl_device_inline void atomic_min_nonneg_float(ccl_global float *p, const float val)
{
  atomic_fetch_min_explicit(
      (device metal::atomic_uint *)p, as_type<uint32_t>(val), metal::memory_order_relaxed);
}

#    define atomic_store(p, x) atomic_store_explicit(p, x, metal::memory_order_relaxed)
#    define atomic_fetch(p) atomic_load_explicit(p, metal::memory_order_relaxed)

#    define atomic_store_local(p, x) \
      atomic_store_explicit((ccl_gpu_shared metal::atomic_int *)p, x, metal::memory_order_relaxed)
#    define atomic_load_local(p) \
      atomic_load_explicit((ccl_gpu_shared metal::atomic_int *)p, metal::memory_order_relaxed)

#    define CCL_LOCAL_MEM_FENCE metal::mem_flags::mem_threadgroup
#    define ccl_barrier(flags) threadgroup_barrier(flags)

#  endif /* __KERNEL_METAL__ */

#  ifdef __KERNEL_ONEAPI__

#    if defined(__LIBSYCL_MAJOR_VERSION) && __LIBSYCL_MAJOR_VERSION >= 9
#      define CYCLES_SYCL_GLOBAL_ADDRESS_SPACE sycl::access::address_space::global_space
#    else
#      define CYCLES_SYCL_GLOBAL_ADDRESS_SPACE \
        sycl::access::address_space::ext_intel_global_device_space
#    endif

ccl_device_inline float atomic_add_and_fetch_float(ccl_global float *p, const float x)
{
  sycl::atomic_ref<float,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*p);
  return atomic.fetch_add(x);
}

ccl_device_inline float atomic_compare_and_swap_float(ccl_global float *source,
                                                      float old_val,
                                                      float new_val)
{
  sycl::atomic_ref<float,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*source);
  atomic.compare_exchange_weak(old_val, new_val);
  return old_val;
}

ccl_device_inline void atomic_max_nonneg_float(ccl_global float *p, const float val)
{
  union {
    unsigned int u;
    float f;
  } conv;
  conv.f = val;
  sycl::atomic_ref<unsigned int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*(ccl_global unsigned int *)p);
  atomic.fetch_max(conv.u);
}

ccl_device_inline void atomic_min_nonneg_float(ccl_global float *p, const float val)
{
  union {
    unsigned int u;
    float f;
  } conv;
  conv.f = val;
  sycl::atomic_ref<unsigned int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*(ccl_global unsigned int *)p);
  atomic.fetch_min(conv.u);
}

ccl_device_inline unsigned int atomic_fetch_and_add_uint32(ccl_global unsigned int *p,
                                                           unsigned int x)
{
  sycl::atomic_ref<unsigned int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*p);
  return atomic.fetch_add(x);
}

ccl_device_inline int atomic_fetch_and_add_uint32(ccl_global int *p, const int x)
{
  sycl::atomic_ref<int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*p);
  return atomic.fetch_add(x);
}

ccl_device_inline int atomic_fetch_and_add_uint32_shared(int *p, const int x)
{
  sycl::atomic_ref<int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   sycl::access::address_space::local_space>
      atomic(*p);
  return atomic.fetch_add(x);
}

ccl_device_inline unsigned int atomic_fetch_and_sub_uint32(ccl_global unsigned int *p,
                                                           unsigned int x)
{
  sycl::atomic_ref<unsigned int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*p);
  return atomic.fetch_sub(x);
}

ccl_device_inline int atomic_fetch_and_sub_uint32(ccl_global int *p, const int x)
{
  sycl::atomic_ref<int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*p);
  return atomic.fetch_sub(x);
}

ccl_device_inline unsigned int atomic_fetch_and_inc_uint32(ccl_global unsigned int *p)
{
  return atomic_fetch_and_add_uint32(p, 1);
}

ccl_device_inline int atomic_fetch_and_inc_uint32(ccl_global int *p)
{
  return atomic_fetch_and_add_uint32(p, 1);
}

ccl_device_inline unsigned int atomic_fetch_and_dec_uint32(ccl_global unsigned int *p)
{
  return atomic_fetch_and_sub_uint32(p, 1);
}

ccl_device_inline int atomic_fetch_and_dec_uint32(ccl_global int *p)
{
  return atomic_fetch_and_sub_uint32(p, 1);
}

ccl_device_inline unsigned int atomic_fetch_and_or_uint32(ccl_global unsigned int *p,
                                                          unsigned int x)
{
  sycl::atomic_ref<unsigned int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*p);
  return atomic.fetch_or(x);
}

ccl_device_inline int atomic_fetch_and_or_uint32(ccl_global int *p, const int x)
{
  sycl::atomic_ref<int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*p);
  return atomic.fetch_or(x);
}

ccl_device_inline uint32_t atomic_compare_and_swap_uint32(ccl_global uint32_t *p,
                                                          uint32_t old_val,
                                                          const uint32_t new_val)
{
  sycl::atomic_ref<uint32_t,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*p);
  atomic.compare_exchange_strong(old_val, new_val);
  return old_val;
}

ccl_device_inline uint32_t atomic_load_uint32(const ccl_global uint32_t *p)
{
  sycl::atomic_ref<uint32_t,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*const_cast<ccl_global uint32_t *>(p));
  return atomic.load();
}

ccl_device_inline void atomic_store_uint32(ccl_global uint32_t *p, const uint32_t val)
{
  sycl::atomic_ref<uint32_t,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   CYCLES_SYCL_GLOBAL_ADDRESS_SPACE>
      atomic(*p);
  atomic.store(val);
}

ccl_device_inline void atomic_thread_fence_release()
{
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
}

ccl_device_inline void atomic_thread_fence_acquire()
{
  sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
}

ccl_device_inline void atomic_store_local(int *p, const int x)
{
  sycl::atomic_ref<int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   sycl::access::address_space::local_space>
      atomic(*p);
  atomic.store(x);
}

ccl_device_inline int atomic_load_local(int *p)
{
  sycl::atomic_ref<int,
                   sycl::memory_order::relaxed,
                   sycl::memory_scope::device,
                   sycl::access::address_space::local_space>
      atomic(*p);
  return atomic.load();
}

#  endif /* __KERNEL_ONEAPI__ */

#endif /* __KERNEL_GPU__ */
