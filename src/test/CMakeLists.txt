# SPDX-FileCopyrightText: 2011-2022 Blender Foundation
#
# SPDX-License-Identifier: Apache-2.0

if(WITH_GTESTS)
  # Otherwise we get warnings here that we can't fix in external projects
  remove_strict_flags()
endif()

set(INC
  ..
)

set(LIB
  cycles_kernel
  cycles_integrator
  cycles_scene
  cycles_session
  cycles_bvh
  cycles_graph
  cycles_subd
  cycles_device
  cycles_util
)
cycles_external_libraries_append(LIB)

include_directories(${INC})

set(SRC
  bvh_embree_multilevel_test.cpp
  bvh_embree_refit_test.cpp
  bvh_metal_policy_test.cpp
  hydra_determinism_test.cpp
  hydra_multilevel_test.cpp
  integrator_adaptive_sampling_test.cpp
  integrator_guiding_test.cpp
  integrator_render_scheduler_test.cpp
  integrator_tile_test.cpp
  kernel_camera_projection_test.cpp
  multilevel_instance_group_test.cpp
  multilevel_kernel_eval_test.cpp
  render_graph_finalize_test.cpp
  scene_determinism_test.cpp
  util_aligned_malloc_test.cpp
  util_boundbox_test.cpp
  util_cache_limiter_test.cpp
  util_colorspace_test.cpp
  util_half_test.cpp
  util_ies_test.cpp
  util_math_test.cpp
  util_math_fast_test.cpp
  util_math_float3_test.cpp
  util_math_float4_test.cpp
  util_math_float3x3_test.cpp
  util_math_quaternion_test.cpp
  util_rgbe_test.cpp
  util_md5_test.cpp
  util_path_test.cpp
  util_simd_test.cpp
  util_string_test.cpp
  util_task_limiter_test.cpp
  util_task_test.cpp
  util_time_test.cpp
  util_transform_test.cpp
  util_types_base_test.cpp
  util_types_spherical_harmonics_test.cpp
)

# Disable AVX tests on macOS. Rosetta has problems running them, and other
# platforms should be enough to verify AVX operations are implemented correctly.
if(NOT APPLE)
  if(CXX_HAS_AVX2)
    list(APPEND SRC
      util_float8_avx2_test.cpp
      util_half_avx2_test.cpp
    )
    set_source_files_properties(util_float8_avx2_test.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_AVX2_F16C_FLAGS}")
    set_source_files_properties(util_half_avx2_test.cpp PROPERTIES COMPILE_FLAGS "${CYCLES_AVX2_F16C_FLAGS}")
  endif()
endif()

if(APPLE AND WITH_CYCLES_DEVICE_METAL)
  list(APPEND SRC
    bvh_metal_multilevel_test.mm
  )
endif()

if(WITH_GTESTS)
  if(TARGET cycles_hydra)
    add_definitions(-DCYCLES_HAS_HYDRA_SESSION)
    list(APPEND LIB cycles_hydra)
  endif()
  set(INC_SYS "")
  blender_add_test_suite_executable(cycles "${SRC}" "${INC}" "${INC_SYS}" "${LIB}")
endif()

if(NOT WITH_GTESTS)
  add_executable(cycles_integrator_guiding_test integrator_guiding_test.cpp)
  target_compile_definitions(cycles_integrator_guiding_test PRIVATE CYCLES_GUIDING_STANDALONE_MAIN)
  target_link_libraries(cycles_integrator_guiding_test PRIVATE cycles_kernel_cpu cycles_util ${TBB_LIBRARIES})
  set_target_properties(cycles_integrator_guiding_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_integrator_guiding_test COMMAND cycles_integrator_guiding_test)

  add_executable(cycles_integrator_adaptive_sampling_test
    integrator_adaptive_sampling_test.cpp
    ../integrator/adaptive_sampling.cpp
  )
  target_compile_definitions(cycles_integrator_adaptive_sampling_test PRIVATE CYCLES_ADAPTIVE_SAMPLING_STANDALONE_MAIN)
  target_link_libraries(cycles_integrator_adaptive_sampling_test PRIVATE cycles_util ${TBB_LIBRARIES})
  set_target_properties(cycles_integrator_adaptive_sampling_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_integrator_adaptive_sampling_test COMMAND cycles_integrator_adaptive_sampling_test)

  add_executable(cycles_bvh_metal_policy_test bvh_metal_policy_test.cpp)
  target_compile_definitions(cycles_bvh_metal_policy_test PRIVATE CYCLES_BVH_METAL_POLICY_STANDALONE_MAIN)
  target_link_libraries(cycles_bvh_metal_policy_test PRIVATE ${LIB})
  set_target_properties(cycles_bvh_metal_policy_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_bvh_metal_policy_test COMMAND cycles_bvh_metal_policy_test)

  add_executable(cycles_bvh_embree_refit_test bvh_embree_refit_test.cpp)
  target_compile_definitions(cycles_bvh_embree_refit_test PRIVATE
    CYCLES_BVH_EMBREE_REFIT_STANDALONE_MAIN
    GLOG_NO_ABBREVIATED_SEVERITIES=1
    TBB_USE_DEBUG=$<CONFIG:DEBUG>
  )
  target_link_libraries(cycles_bvh_embree_refit_test PRIVATE ${LIB})
  if(TARGET cycles_hydra)
    target_compile_definitions(cycles_bvh_embree_refit_test PRIVATE CYCLES_HAS_HYDRA_SESSION)
    target_link_libraries(cycles_bvh_embree_refit_test PRIVATE cycles_hydra)
  endif()
  set_target_properties(cycles_bvh_embree_refit_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_bvh_embree_refit_test COMMAND cycles_bvh_embree_refit_test)

  add_executable(cycles_bvh_embree_multilevel_test bvh_embree_multilevel_test.cpp)
  target_compile_definitions(cycles_bvh_embree_multilevel_test PRIVATE
    CYCLES_BVH_EMBREE_MULTILEVEL_STANDALONE_MAIN
    GLOG_NO_ABBREVIATED_SEVERITIES=1
    TBB_USE_DEBUG=$<CONFIG:DEBUG>
  )
  target_link_libraries(cycles_bvh_embree_multilevel_test PRIVATE ${LIB})
  set_target_properties(cycles_bvh_embree_multilevel_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../embree4-ml/lib;${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_bvh_embree_multilevel_test COMMAND cycles_bvh_embree_multilevel_test)

  add_executable(cycles_hydra_determinism_test hydra_determinism_test.cpp)
  target_compile_definitions(cycles_hydra_determinism_test PRIVATE
    CYCLES_HYDRA_DETERMINISM_STANDALONE_MAIN
    GLOG_NO_ABBREVIATED_SEVERITIES=1
    TBB_USE_DEBUG=$<CONFIG:DEBUG>
  )
  target_link_libraries(cycles_hydra_determinism_test PRIVATE ${LIB})
  if(TARGET cycles_hydra)
    target_compile_definitions(cycles_hydra_determinism_test PRIVATE CYCLES_HAS_HYDRA_SESSION)
    target_link_libraries(cycles_hydra_determinism_test PRIVATE cycles_hydra)
  endif()
  set_target_properties(cycles_hydra_determinism_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_hydra_determinism_test COMMAND cycles_hydra_determinism_test)

  add_executable(cycles_hydra_multilevel_test hydra_multilevel_test.cpp)
  target_compile_definitions(cycles_hydra_multilevel_test PRIVATE
    CYCLES_HYDRA_MULTILEVEL_STANDALONE_MAIN
    GLOG_NO_ABBREVIATED_SEVERITIES=1
    TBB_USE_DEBUG=$<CONFIG:DEBUG>
  )
  target_link_libraries(cycles_hydra_multilevel_test PRIVATE ${LIB})
  if(TARGET cycles_hydra)
    target_compile_definitions(cycles_hydra_multilevel_test PRIVATE CYCLES_HAS_HYDRA_SESSION)
    target_link_libraries(cycles_hydra_multilevel_test PRIVATE cycles_hydra)
  endif()
  set_target_properties(cycles_hydra_multilevel_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../embree4-ml/lib;${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_hydra_multilevel_test COMMAND cycles_hydra_multilevel_test)

  add_executable(cycles_scene_determinism_test scene_determinism_test.cpp)
  target_compile_definitions(cycles_scene_determinism_test PRIVATE
    CYCLES_SCENE_DETERMINISM_STANDALONE_MAIN
    GLOG_NO_ABBREVIATED_SEVERITIES=1
    TBB_USE_DEBUG=$<CONFIG:DEBUG>
  )
  target_link_libraries(cycles_scene_determinism_test PRIVATE ${LIB})
  set_target_properties(cycles_scene_determinism_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_scene_determinism_test COMMAND cycles_scene_determinism_test)

  add_executable(cycles_multilevel_instance_group_test multilevel_instance_group_test.cpp)
  target_compile_definitions(cycles_multilevel_instance_group_test PRIVATE
    CYCLES_MULTILEVEL_INSTANCE_GROUP_STANDALONE_MAIN
    GLOG_NO_ABBREVIATED_SEVERITIES=1
    TBB_USE_DEBUG=$<CONFIG:DEBUG>
  )
  target_link_libraries(cycles_multilevel_instance_group_test PRIVATE ${LIB})
  set_target_properties(cycles_multilevel_instance_group_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_multilevel_instance_group_test COMMAND cycles_multilevel_instance_group_test)

  add_executable(cycles_multilevel_kernel_eval_test multilevel_kernel_eval_test.cpp)
  target_compile_definitions(cycles_multilevel_kernel_eval_test PRIVATE
    CYCLES_MULTILEVEL_KERNEL_EVAL_STANDALONE_MAIN
    GLOG_NO_ABBREVIATED_SEVERITIES=1
    TBB_USE_DEBUG=$<CONFIG:DEBUG>
  )
  target_link_libraries(cycles_multilevel_kernel_eval_test PRIVATE cycles_kernel_cpu cycles_util ${TBB_LIBRARIES})
  set_target_properties(cycles_multilevel_kernel_eval_test PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    BUILD_RPATH "${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
  )
  add_test(NAME cycles_multilevel_kernel_eval_test COMMAND cycles_multilevel_kernel_eval_test)

  if(APPLE AND WITH_CYCLES_DEVICE_METAL)
    add_executable(cycles_bvh_metal_multilevel_test bvh_metal_multilevel_test.mm)
    target_compile_definitions(cycles_bvh_metal_multilevel_test PRIVATE
      CYCLES_BVH_METAL_MULTILEVEL_STANDALONE_MAIN
      CYCLES_TEST_SOURCE_DIR="${CMAKE_SOURCE_DIR}/src"
      GLOG_NO_ABBREVIATED_SEVERITIES=1
      TBB_USE_DEBUG=$<CONFIG:DEBUG>
    )
    target_link_libraries(cycles_bvh_metal_multilevel_test PRIVATE ${LIB})
    if(TARGET cycles_hydra)
      target_compile_definitions(cycles_bvh_metal_multilevel_test PRIVATE CYCLES_HAS_HYDRA_SESSION)
      target_link_libraries(cycles_bvh_metal_multilevel_test PRIVATE cycles_hydra)
    endif()
    set_target_properties(cycles_bvh_metal_multilevel_test PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
      BUILD_RPATH "${CMAKE_BINARY_DIR}/../embree4-ml/lib;${CMAKE_BINARY_DIR}/../deps-install/lib;${CMAKE_BINARY_DIR}/../vcpkg/arm64-osx-atelier/lib"
    )
    add_test(NAME cycles_bvh_metal_multilevel_test COMMAND cycles_bvh_metal_multilevel_test)
    set_tests_properties(cycles_bvh_metal_multilevel_test PROPERTIES
      ENVIRONMENT "CYCLES_METAL_ADAPTIVE_COMPILE=1;CYCLES_METAL_SPECIALIZATION_LEVEL=1;MTL_DEBUG_LAYER=1"
    )
  endif()
endif()
