/* SPDX-FileCopyrightText: 2018-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_EMBREE

#  include <embree4/rtcore.h>
#  include <embree4/rtcore_scene.h>

#  include "bvh/bvh.h"
#  include "bvh/params.h"

#  include "util/vector.h"

CCL_NAMESPACE_BEGIN

class Hair;
class Mesh;
class PointCloud;

class BVHEmbree : public BVH {
 public:
  void build(Progress &progress,
             Stats *stats,
             RTCDevice rtc_device,
             const bool rtc_device_is_sycl_ = false);
  void refit(Progress &progress);

  /* Atelier patch: whether the objects build attached still match the ones
   * it would attach now. A refit may only touch attached slots, so a changed
   * attachable set forces a rebuild (scene/geometry_bvh.cpp). */
  bool attach_set_matches(const vector<Object *> &objects) const override;

#  if defined(WITH_EMBREE_GPU) && RTC_VERSION >= 40302
  RTCError offload_scenes_to_gpu(const vector<RTCScene> &scenes);
#  endif

  const char *get_error_string(RTCError error_code);

  RTCScene scene;

  /* Compact per-SSS-group Mini-TLASes referencing existing member BLASes (P2.4). */
  vector<RTCScene> sss_group_scenes;
#  if RTC_VERSION >= 40400
  vector<RTCTraversable> sss_group_traversables;
#  else
  vector<RTCScene> sss_group_traversables;
#  endif

  BVHEmbree(const BVHParams &params,
            const vector<Geometry *> &geometry,
            const vector<Object *> &objects);
  ~BVHEmbree() override;

 protected:
  void add_object(Object *ob, const int i);
  void add_instance(Object *ob, const int i, RTCScene target_scene = nullptr);
  /* Atelier packed instances (docs/cycles-instancing.md). */
  void add_instance_array(Object *ob, const int i);
  void add_curves(const Object *ob, const Hair *hair, const int i);
  void add_points(const Object *ob, const PointCloud *pointcloud, const int i);
  void add_gsplats(const Object *ob, const PointCloud *pointcloud, const int i);
  void add_triangles(const Object *ob,
                     const Mesh *mesh,
                     const int i,
                     RTCScene target_scene = nullptr);
  void build_sss_group_scenes(bool dynamic, bool compact);
  void free_sss_group_scenes();

 private:
  /* Atelier patch: the attach decisions build made, one entry per object
   * slot. attachable_ is the cull predicate's verdict — what
   * attach_set_matches compares against, so a change in it is a rebuild.
   * attached_ is whether a geometry actually exists at the slot — what refit
   * may touch. They differ for an object that passes the cull but has
   * nothing to attach (a mesh with no triangles), which is why they are two
   * records and not one. */
  vector<uint8_t> attachable_;
  vector<uint8_t> attached_;
  vector<uint16_t> sss_group_indices_;
  /* Per-object packed instance count recorded when add_instance_array()
   * allocates the Embree RTC_GEOMETRY_TYPE_INSTANCE_ARRAY transform buffer
   * (0 for unpacked objects). A change in count or packed/unpacked state
   * invalidates attach_set_matches() so refit() never writes past the
   * allocated buffer or leaves stale trailing instances. */
  vector<size_t> packed_instance_counts_;

  /* The one cull predicate. build and attach_set_matches must agree on it,
   * so it is written once here rather than twice. */
  static bool object_is_attachable(const Object *ob, bool top_level);

  void set_tri_vertex_buffer(RTCGeometry geom_id, const Mesh *mesh, const bool update);
  void set_curve_vertex_buffer(RTCGeometry geom_id, const Hair *hair, const bool update);
  void set_point_vertex_buffer(RTCGeometry geom_id,
                               const PointCloud *pointcloud,
                               const bool update);

  RTCDevice rtc_device;
  bool rtc_device_is_sycl;
  enum RTCBuildQuality build_quality;
  Stats *stats_ = nullptr;
  bool scene_is_dynamic_ = false;
  bool blas_has_deformed_ = false;
};

CCL_NAMESPACE_END

#endif /* WITH_EMBREE */
