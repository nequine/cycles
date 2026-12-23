/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef CYCLES_BVH_EMBREE_MULTILEVEL_STANDALONE_MAIN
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
#include "kernel/device/cpu/bvh.h"
#include "kernel/device/cpu/globals.h"
#include "scene/geometry.h"
#include "scene/hair.h"
#include "scene/instance_group.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pointcloud.h"
#include "scene/scene.h"
#include "util/progress.h"
#include "util/transform.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

#ifdef CYCLES_BVH_EMBREE_MULTILEVEL_STANDALONE_MAIN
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

void build_geometry_blas(Geometry *geom, RTCDevice rtc_device)
{
  Object blas_ob;
  blas_ob.set_geometry(geom);
  blas_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);

  vector<Geometry *> geom_vec;
  geom_vec.push_back(geom);
  vector<Object *> obj_vec;
  obj_vec.push_back(&blas_ob);

  BVHParams blas_params;
  blas_params.top_level = false;
  blas_params.bvh_type = BVH_TYPE_DYNAMIC;
  blas_params.bvh_layout = BVH_LAYOUT_EMBREE;

  auto blas = make_unique<BVHEmbree>(blas_params, geom_vec, obj_vec);
  Progress progress;
  blas->build(progress, nullptr, rtc_device);
  blas->objects.clear();
  geom->bvh = std::move(blas);
}

unique_ptr<Mesh> make_quad_mesh(RTCDevice rtc_device, const float half_extent = 0.5f)
{
  auto mesh = make_unique<Mesh>();
  mesh->resize_mesh(4, 2);
  packed_float3 *verts = mesh->get_position_for_write();
  verts[0] = packed_float3(make_float3(-half_extent, -half_extent, 0.0f));
  verts[1] = packed_float3(make_float3(half_extent, -half_extent, 0.0f));
  verts[2] = packed_float3(make_float3(half_extent, half_extent, 0.0f));
  verts[3] = packed_float3(make_float3(-half_extent, half_extent, 0.0f));

  array<int> tris(6);
  tris[0] = 0;
  tris[1] = 1;
  tris[2] = 2;
  tris[3] = 0;
  tris[4] = 2;
  tris[5] = 3;
  mesh->set_triangles(tris);
  mesh->transform_applied = false;
  mesh->compute_bounds();
  build_geometry_blas(mesh.get(), rtc_device);
  return mesh;
}

#if RTC_MAX_INSTANCE_LEVEL_COUNT >= MAX_INSTANCE_LEVELS
unique_ptr<Hair> make_hair_strand(RTCDevice rtc_device, const float x_center)
{
  auto hair = make_unique<Hair>();
  hair->curve_shape = CURVE_THICK_LINEAR;
  hair->resize_curves(1, 2);
  array<int> first_keys(1);
  first_keys[0] = 0;
  hair->set_curve_first_key(first_keys);
  array<int> shaders(1);
  shaders[0] = 0;
  hair->set_curve_shader(shaders);
  packed_float3 *keys = hair->get_position_for_write();
  keys[0] = packed_float3(make_float3(x_center, -0.5f, 0.0f));
  keys[1] = packed_float3(make_float3(x_center, 0.5f, 0.0f));
  float *radius = hair->get_radius_for_write();
  radius[0] = 0.25f;
  radius[1] = 0.25f;
  hair->transform_applied = false;
  hair->compute_bounds();
  build_geometry_blas(hair.get(), rtc_device);
  return hair;
}

unique_ptr<PointCloud> make_single_point(RTCDevice rtc_device, const float x_center)
{
  auto pc = make_unique<PointCloud>();
  pc->resize(1);
  packed_float3 *pts = pc->get_position_for_write();
  pts[0] = packed_float3(make_float3(x_center, 0.0f, 0.0f));
  float *radius = pc->get_radius_for_write();
  radius[0] = 0.35f;
  array<int> shaders(1);
  shaders[0] = 0;
  pc->set_shader(shaders);
  pc->transform_applied = false;
  pc->compute_bounds();
  build_geometry_blas(pc.get(), rtc_device);
  return pc;
}
#endif /* RTC_MAX_INSTANCE_LEVEL_COUNT >= MAX_INSTANCE_LEVELS */

struct TestKernelEnv {
  vector<KernelObject> objects;
  vector<uint> object_prim_offset;
  vector<uint> object_flag;
  vector<KernelCurveSegment> curve_segments;
  vector<KernelInstanceEntry> instance_entries;
  KernelGlobalsCPU base_kg;
  unique_ptr<ThreadKernelGlobalsCPU> kg;

  void init(const vector<Object *> &scene_objects,
            const CompiledInstancePlan &plan,
            BVHEmbree &top_bvh)
  {
    objects.resize(scene_objects.size());
    object_prim_offset.resize(scene_objects.size());
    object_flag.resize(scene_objects.size());
    curve_segments.clear();

    uint prim_cursor = 0u;
    for (size_t i = 0; i < scene_objects.size(); ++i) {
      Object *ob = scene_objects[i];
      objects[i] = {};
      objects[i].tfm = ob->get_tfm();
      objects[i].itfm = transform_inverse(ob->get_tfm());
      object_prim_offset[i] = prim_cursor;
      object_flag[i] = 0;

      Geometry *geom = ob->get_geometry();
      if (geom && geom->is_mesh()) {
        objects[i].primitive_type = PRIMITIVE_TRIANGLE;
        prim_cursor += uint(static_cast<Mesh *>(geom)->num_triangles());
      }
      else if (geom && geom->is_hair()) {
        Hair *hair = static_cast<Hair *>(geom);
        objects[i].primitive_type = PRIMITIVE_CURVE_THICK_LINEAR;
        for (size_t c = 0; c < hair->num_curves(); ++c) {
          const Hair::Curve curve = hair->get_curve(c);
          for (int s = 0; s < curve.num_segments(); ++s) {
            KernelCurveSegment seg;
            seg.prim = int(c);
            seg.type = PRIMITIVE_PACK_SEGMENT(PRIMITIVE_CURVE_THICK_LINEAR, s);
            curve_segments.push_back(seg);
            prim_cursor++;
          }
        }
      }
      else if (geom && geom->is_pointcloud()) {
        objects[i].primitive_type = PRIMITIVE_POINT;
        prim_cursor += uint(static_cast<PointCloud *>(geom)->num_points());
      }
      else {
        objects[i].primitive_type = PRIMITIVE_NONE;
      }
    }

    if (curve_segments.empty()) {
      KernelCurveSegment dummy{};
      curve_segments.push_back(dummy);
    }

    instance_entries.resize(max(size_t(1), size_t(plan.total_entry_count)));
    for (KernelInstanceEntry &ke : instance_entries) {
      ke = {};
      ke.attribute_map_offset = uint(ATTR_STD_NOT_FOUND);
      ke.motion_pass_offset = 0xFFFFFFFFu;
      ke.shader_override_index = -1;
      ke.leaf_object_index = OBJECT_NONE;
    }
    for (const CompiledInstanceGroup &cg : plan.groups) {
      for (const CompiledInstanceEntry &ce : cg.entries) {
        KernelInstanceEntry &ke = instance_entries[ce.entry_id];
        ke.num_motion_steps = ce.num_motion_steps;
        ke.instance_count = ce.instance_count;
        ke.ias_instance_base = ce.ias_instance_base;
        ke.leaf_object_index = (ce.child_type == InstanceEntry::CHILD_OBJECT && ce.child) ?
                                   static_cast<const Object *>(ce.child)->index :
                                   OBJECT_NONE;
      }
    }

    base_kg.objects.data = objects.data();
    base_kg.objects.width = int(objects.size());
    base_kg.object_prim_offset.data = object_prim_offset.data();
    base_kg.object_prim_offset.width = int(object_prim_offset.size());
    base_kg.object_flag.data = object_flag.data();
    base_kg.object_flag.width = int(object_flag.size());
    base_kg.curve_segments.data = curve_segments.data();
    base_kg.curve_segments.width = int(curve_segments.size());
    base_kg.instance_entries.data = instance_entries.data();
    base_kg.instance_entries.width = int(instance_entries.size());

    base_kg.data = {};
    base_kg.data.kernel_features = KERNEL_FEATURE_MULTILEVEL_INSTANCING;
    base_kg.data.device_bvh = rtcGetSceneTraversable(top_bvh.scene);
    base_kg.embree_multilevel_lookup = top_bvh.has_multilevel_lookup() ?
                                           &top_bvh.multilevel_lookup() :
                                           nullptr;

    static OSLGlobals *kNullOSL = nullptr;
    static Profiler kProfiler;
    kg = make_unique<ThreadKernelGlobalsCPU>(base_kg, kNullOSL, kProfiler, 0);
  }
};

Ray make_ray(const float3 origin, const float3 dir, const float time = 0.0f)
{
  Ray ray{};
  ray.P = origin;
  ray.D = dir;
  ray.tmin = 0.0f;
  ray.tmax = 100.0f;
  ray.time = time;
  ray.self.object = OBJECT_NONE;
  ray.self.prim = PRIM_NONE;
  ray.self.light_object = OBJECT_NONE;
  ray.self.light_prim = PRIM_NONE;
  ray.self.instance_hash = 0ull;
  return ray;
}

#if RTC_MAX_INSTANCE_LEVEL_COUNT >= MAX_INSTANCE_LEVELS
const CompiledInstanceEntry *find_entry_for_child(const CompiledInstanceGroup &cg,
                                                  const Node *child)
{
  for (const CompiledInstanceEntry &ce : cg.entries) {
    if (ce.child == child) {
      return &ce;
    }
  }
  return nullptr;
}

const CompiledInstanceGroup *find_group(const CompiledInstancePlan &plan,
                                        const InstanceGroup *source)
{
  for (const CompiledInstanceGroup &cg : plan.groups) {
    if (cg.source == source) {
      return &cg;
    }
  }
  return nullptr;
}
#endif /* RTC_MAX_INSTANCE_LEVEL_COUNT >= MAX_INSTANCE_LEVELS */

BVHParams make_group_bvh_params()
{
  BVHParams p;
  p.top_level = true;
  p.bvh_type = BVH_TYPE_DYNAMIC;
  p.bvh_layout = BVH_LAYOUT_EMBREE;
  return p;
}

}  // namespace

#if RTC_MAX_INSTANCE_LEVEL_COUNT >= MAX_INSTANCE_LEVELS

TEST(BVHEmbreeMultilevel, NestedThreeLevelMeshHairPointCloudRayHit)
{
  EXPECT_TRUE(RTC_MAX_INSTANCE_LEVEL_COUNT >= MAX_INSTANCE_LEVELS);

  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.5f);
  unique_ptr<Hair> hair = make_hair_strand(rtc_device, 2.0f);
  unique_ptr<PointCloud> pc = make_single_point(rtc_device, 4.0f);

  Object mesh_ob, hair_ob, pc_ob;
  mesh_ob.set_geometry(mesh.get());
  hair_ob.set_geometry(hair.get());
  pc_ob.set_geometry(pc.get());
  mesh_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  hair_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  pc_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  mesh_ob.attach_to_root = false;
  hair_ob.attach_to_root = false;
  pc_ob.attach_to_root = false;
  mesh_ob.index = 0;
  hair_ob.index = 1;
  pc_ob.index = 2;

  vector<Object *> objects;
  objects.push_back(&mesh_ob);
  objects.push_back(&hair_ob);
  objects.push_back(&pc_ob);

  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());
  geoms.push_back(hair.get());
  geoms.push_back(pc.get());

  InstanceGroup tree;
  {
    InstanceEntry e_mesh;
    e_mesh.child_type = InstanceEntry::CHILD_OBJECT;
    e_mesh.child = &mesh_ob;
    e_mesh.transforms.resize(3);
    e_mesh.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e_mesh.transforms[1] = transform_translate(make_float3(0.0f, 4.0f, 0.0f));
    e_mesh.transforms[2] = transform_translate(make_float3(0.0f, 8.0f, 0.0f));
    tree.entries.push_back(std::move(e_mesh));

    InstanceEntry e_hair;
    e_hair.child_type = InstanceEntry::CHILD_OBJECT;
    e_hair.child = &hair_ob;
    e_hair.transforms.resize(3);
    e_hair.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e_hair.transforms[1] = transform_translate(make_float3(0.0f, 4.0f, 0.0f));
    e_hair.transforms[2] = transform_translate(make_float3(0.0f, 8.0f, 0.0f));
    tree.entries.push_back(std::move(e_hair));

    InstanceEntry e_pc;
    e_pc.child_type = InstanceEntry::CHILD_OBJECT;
    e_pc.child = &pc_ob;
    e_pc.transforms.resize(3);
    e_pc.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e_pc.transforms[1] = transform_translate(make_float3(0.0f, 4.0f, 0.0f));
    e_pc.transforms[2] = transform_translate(make_float3(0.0f, 8.0f, 0.0f));
    tree.entries.push_back(std::move(e_pc));
  }

  InstanceGroup forest;
  forest.is_root_attached = true;
  {
    InstanceEntry e_tree;
    e_tree.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e_tree.child = &tree;
    e_tree.transforms.resize(2);
    e_tree.transforms[0] = transform_translate(make_float3(10.0f, 0.0f, 0.0f));
    e_tree.transforms[1] = transform_translate(make_float3(30.0f, 2.0f, 1.0f)) *
                           transform_scale(make_float3(1.0f, 1.0f, 1.0f));
    forest.entries.push_back(std::move(e_tree));
  }

  vector<InstanceGroup *> authored;
  authored.push_back(&tree);
  authored.push_back(&forest);

  CompiledInstancePlan plan;
  InstanceCompilePolicy policy;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));
  EXPECT_EQ(plan.max_depth, 2);

  const CompiledInstanceGroup *cg_tree = find_group(plan, &tree);
  const CompiledInstanceGroup *cg_forest = find_group(plan, &forest);
  EXPECT_NE(cg_tree, nullptr);
  EXPECT_NE(cg_forest, nullptr);

  Progress progress;
  auto tree_bvh = make_unique<BVHEmbree>(make_group_bvh_params(), geoms, objects);
  tree_bvh->build_group(progress, nullptr, rtc_device, *cg_tree);
  tree.bvh = std::move(tree_bvh);

  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan);
  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_EQ(rtcGetDeviceError(rtc_device), RTC_ERROR_NONE);

  /* Leaf prototypes with attach_to_root == false must not be double-attached at slots 0, 2, 4. */
  EXPECT_EQ(rtcGetGeometry(top_bvh.scene, 0), nullptr);
  EXPECT_EQ(rtcGetGeometry(top_bvh.scene, 2), nullptr);
  EXPECT_EQ(rtcGetGeometry(top_bvh.scene, 4), nullptr);

  TestKernelEnv env;
  env.init(objects, plan, top_bvh);

  const CompiledInstanceEntry *ce_forest_tree = find_entry_for_child(*cg_forest, &tree);
  const CompiledInstanceEntry *ce_tree_mesh = find_entry_for_child(*cg_tree, &mesh_ob);
  const CompiledInstanceEntry *ce_tree_hair = find_entry_for_child(*cg_tree, &hair_ob);
  const CompiledInstanceEntry *ce_tree_pc = find_entry_for_child(*cg_tree, &pc_ob);
  EXPECT_NE(ce_forest_tree, nullptr);
  EXPECT_NE(ce_tree_mesh, nullptr);
  EXPECT_NE(ce_tree_hair, nullptr);
  EXPECT_NE(ce_tree_pc, nullptr);

  struct LeafCase {
    const Object *ob;
    const CompiledInstanceEntry *tree_entry;
    float3 local_pt;
    float expected_z_offset;
  };
  const LeafCase leaves[3] = {
      {&mesh_ob, ce_tree_mesh, make_float3(0.0f, 0.0f, 0.0f), 0.0f},
      {&hair_ob, ce_tree_hair, make_float3(2.0f, 0.0f, 0.0f), 0.25f},
      {&pc_ob, ce_tree_pc, make_float3(4.0f, 0.0f, 0.0f), 0.35f},
  };

  for (uint32_t fi = 0; fi < 2; ++fi) {
    const Transform &f_tfm = ce_forest_tree->transforms[fi];
    for (uint32_t ti = 0; ti < 3; ++ti) {
      for (const LeafCase &lc : leaves) {
        const Transform &t_tfm = lc.tree_entry->transforms[ti];
        const Transform composed = f_tfm * t_tfm;
        const float3 expected_center = transform_point(&composed, lc.local_pt);
        const float3 expected_hit = expected_center + make_float3(0.0f, 0.0f, lc.expected_z_offset);

        Ray ray = make_ray(expected_center + make_float3(0.0f, 0.0f, 5.0f),
                           make_float3(0.0f, 0.0f, -1.0f));
        Intersection isect{};
        MultilevelInstancePath ml_path = multilevel_instance_path_none();
        const bool hit = kernel_embree_intersect(
            env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path);
        EXPECT_TRUE(hit);
        if (hit) {
          EXPECT_EQ(isect.object, lc.ob->index);
          EXPECT_EQ(multilevel_unpack_entry_id(ml_path.inst_entries, 0u), ce_forest_tree->entry_id);
          EXPECT_EQ(multilevel_unpack_entry_id(ml_path.inst_entries, 1u), lc.tree_entry->entry_id);
          EXPECT_EQ(ml_path.inst_idx.x, fi);
          EXPECT_EQ(ml_path.inst_idx.y, ti);
          EXPECT_EQ(ml_path.inst_idx.z, INSTANCE_LEVEL_NONE);
          EXPECT_EQ(ml_path.inst_idx.w, INSTANCE_LEVEL_NONE);

          const float3 hit_p = ray.P + ray.D * isect.t;
          EXPECT_NEAR(hit_p.x, expected_hit.x, 1e-4f);
          EXPECT_NEAR(hit_p.y, expected_hit.y, 1e-4f);
          EXPECT_NEAR(hit_p.z, expected_hit.z, 1e-4f);
        }
      }
    }
  }

  /* Origin must miss because leaf prototypes are not attached to root. */
  {
    Ray ray = make_ray(make_float3(0.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_FALSE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
  }

  /* Self-intersection culling must distinguish sibling instances of the same prototype prim. */
  {
    const Transform c0 = ce_forest_tree->transforms[0] * ce_tree_mesh->transforms[0];
    const Transform c1 = ce_forest_tree->transforms[1] * ce_tree_mesh->transforms[0];
    const float3 p0 = transform_point(&c0, make_float3(0.2f, -0.2f, 0.0f));
    const float3 p1 = transform_point(&c1, make_float3(0.2f, -0.2f, 0.0f));
    Ray r0 = make_ray(p0 + make_float3(0.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    Intersection isect0{};
    MultilevelInstancePath ml0 = multilevel_instance_path_none();
    EXPECT_TRUE(
        kernel_embree_intersect(env.kg.get(), &r0, PATH_RAY_VISIBILITY_ALL, &isect0, &ml0));

    const uint64_t hash0 = multilevel_instance_hash(ml0.inst_entries, ml0.inst_idx);
    r0.self.object = isect0.object;
    r0.self.prim = isect0.prim;
    r0.self.instance_hash = hash0;
    EXPECT_FALSE(
        kernel_embree_intersect(env.kg.get(), &r0, PATH_RAY_VISIBILITY_ALL, &isect0, &ml0));

    Ray r1 = make_ray(p1 + make_float3(0.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    r1.self = r0.self;
    Intersection isect1{};
    MultilevelInstancePath ml1 = multilevel_instance_path_none();
    EXPECT_TRUE(
        kernel_embree_intersect(env.kg.get(), &r1, PATH_RAY_VISIBILITY_ALL, &isect1, &ml1));
    EXPECT_EQ(ml1.inst_idx.x, 1u);
    EXPECT_EQ(ml1.inst_idx.y, 0u);
  }

  tree.bvh.reset();
  mesh->bvh.reset();
  hair->bvh.reset();
  pc->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeMultilevel, PartialParentRefitDoesNotRebuildChildIAS)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.5f);

  Object leaf_ob;
  leaf_ob.set_geometry(mesh.get());
  leaf_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  leaf_ob.attach_to_root = false;
  leaf_ob.index = 0;

  vector<Object *> objects;
  objects.push_back(&leaf_ob);
  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());

  InstanceGroup child;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = &leaf_ob;
    e.transforms.resize(2);
    e.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e.transforms[1] = transform_translate(make_float3(2.0f, 0.0f, 0.0f));
    child.entries.push_back(std::move(e));
  }

  InstanceGroup parent;
  parent.is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e.child = &child;
    e.transforms.resize(1);
    e.transforms[0] = transform_translate(make_float3(10.0f, 0.0f, 0.0f));
    parent.entries.push_back(std::move(e));
  }

  vector<InstanceGroup *> authored;
  authored.push_back(&child);
  authored.push_back(&parent);

  CompiledInstancePlan plan;
  InstanceCompilePolicy policy;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));

  Progress progress;
  auto child_bvh = make_unique<BVHEmbree>(make_group_bvh_params(), geoms, objects);
  child_bvh->build_group(progress, nullptr, rtc_device, *find_group(plan, &child));
  const RTCScene saved_child_scene = child_bvh->scene;
  const uint64_t saved_child_builds = child_bvh->build_count();
  const uint64_t saved_child_refits = child_bvh->refit_count();
  child.bvh = std::move(child_bvh);

  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan);
  top_bvh.build(progress, nullptr, rtc_device);
  const uint64_t saved_top_builds = top_bvh.build_count();

  /* Modify only parent transforms (same count). */
  parent.entries[0].transforms[0] = transform_translate(make_float3(50.0f, 5.0f, 0.0f));
  parent.update_flags = TRANSFORMS_MODIFIED;
  child.update_flags = INSTANCE_GROUP_UPDATE_NONE;

  CompiledInstancePlan plan2;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan2));

  const CompiledInstanceGroup *cg_child2 = find_group(plan2, &child);
  EXPECT_NE(cg_child2, nullptr);
  BVHEmbree *child_ptr = static_cast<BVHEmbree *>(child.bvh.get());
  EXPECT_TRUE(child_ptr->group_attach_set_matches(*cg_child2));

  /* Only dirty parent group is refitted; child scene must stay completely untouched. */
  if (child.update_flags != INSTANCE_GROUP_UPDATE_NONE) {
    child_ptr->refit_group(progress, *cg_child2);
  }
  top_bvh.set_instance_plan(&plan2);
  EXPECT_TRUE(top_bvh.attach_set_matches(objects));
  top_bvh.refit(progress);

  EXPECT_EQ(child_ptr->scene, saved_child_scene);
  EXPECT_EQ(child_ptr->build_count(), saved_child_builds);
  EXPECT_EQ(child_ptr->refit_count(), saved_child_refits);
  EXPECT_EQ(top_bvh.build_count(), saved_top_builds);

  TestKernelEnv env;
  env.init(objects, plan2, top_bvh);

  /* New position hits, old position misses. */
  {
    Ray ray = make_ray(make_float3(50.0f, 5.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_TRUE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
    EXPECT_EQ(ml_path.inst_idx.x, 0u);
    EXPECT_EQ(ml_path.inst_idx.y, 0u);
  }
  {
    Ray ray = make_ray(make_float3(10.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_FALSE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
  }

  child.bvh.reset();
  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeMultilevel, ChildCountChangeRebuildsChildAndRefitsParent)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.4f);

  Object leaf_ob;
  leaf_ob.set_geometry(mesh.get());
  leaf_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  leaf_ob.attach_to_root = false;
  leaf_ob.index = 0;

  vector<Object *> objects;
  objects.push_back(&leaf_ob);
  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());

  InstanceGroup child;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = &leaf_ob;
    e.transforms.resize(2);
    e.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e.transforms[1] = transform_translate(make_float3(2.0f, 0.0f, 0.0f));
    child.entries.push_back(std::move(e));
  }

  InstanceGroup parent;
  parent.is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e.child = &child;
    e.transforms.resize(1);
    e.transforms[0] = transform_translate(make_float3(0.0f, 3.0f, 0.0f));
    parent.entries.push_back(std::move(e));
  }

  vector<InstanceGroup *> authored;
  authored.push_back(&child);
  authored.push_back(&parent);

  CompiledInstancePlan plan1;
  InstanceCompilePolicy policy;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan1));

  Progress progress;
  auto child_bvh = make_unique<BVHEmbree>(make_group_bvh_params(), geoms, objects);
  child_bvh->build_group(progress, nullptr, rtc_device, *find_group(plan1, &child));
  const uint64_t saved_child_builds = child_bvh->build_count();
  child.bvh = std::move(child_bvh);

  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan1);
  top_bvh.build(progress, nullptr, rtc_device);
  const uint64_t saved_top_builds = top_bvh.build_count();
  const uint64_t saved_top_refits = top_bvh.refit_count();

  /* Grow child entry from 2 -> 8 instances. */
  child.entries[0].transforms.resize(8);
  for (int i = 0; i < 8; ++i) {
    child.entries[0].transforms[i] = transform_translate(make_float3(float(i) * 2.0f, 0.0f, 0.0f));
  }
  child.update_flags = TOPOLOGY_MODIFIED;

  CompiledInstancePlan plan2;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan2));

  BVHEmbree *child_ptr = static_cast<BVHEmbree *>(child.bvh.get());
  const CompiledInstanceGroup *cg_child2 = find_group(plan2, &child);
  EXPECT_FALSE(child_ptr->group_attach_set_matches(*cg_child2));

  child_ptr->build_group(progress, nullptr, rtc_device, *cg_child2);
  EXPECT_EQ(child_ptr->build_count(), saved_child_builds + 1);
  EXPECT_TRUE(child_ptr->group_attach_set_matches(*cg_child2));

  /* Refit parent to swap in the rebuilt child RTCScene pointer without rebuilding parent. */
  top_bvh.set_instance_plan(&plan2);
  top_bvh.refit(progress);
  EXPECT_EQ(top_bvh.build_count(), saved_top_builds);
  EXPECT_EQ(top_bvh.refit_count(), saved_top_refits + 1);
  EXPECT_EQ(rtcGetDeviceError(rtc_device), RTC_ERROR_NONE);

  TestKernelEnv env;
  env.init(objects, plan2, top_bvh);

  for (uint32_t i = 0; i < 8; ++i) {
    Ray ray = make_ray(make_float3(float(i) * 2.0f, 3.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    const bool hit = kernel_embree_intersect(
        env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path);
    EXPECT_TRUE(hit);
    if (hit) {
      EXPECT_EQ(isect.object, leaf_ob.index);
      EXPECT_EQ(ml_path.inst_idx.x, 0u);
      EXPECT_EQ(ml_path.inst_idx.y, i);
    }
  }

  child.bvh.reset();
  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeMultilevel, MultiLevelMotionBlurRayAtMidShutter)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.5f);

  Object leaf_ob;
  leaf_ob.set_geometry(mesh.get());
  leaf_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  leaf_ob.attach_to_root = false;
  leaf_ob.index = 0;

  vector<Object *> objects;
  objects.push_back(&leaf_ob);
  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());

  /* Child translates along Y across 3 steps for 2 instances (tests motion-blurred INSTANCE_ARRAY). */
  InstanceGroup child;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = &leaf_ob;
    e.num_motion_steps = 3;
    e.transforms.resize(6);
    /* Instance 0: Y = 0 -> 3 -> 6 */
    e.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e.transforms[1] = transform_translate(make_float3(0.0f, 3.0f, 0.0f));
    e.transforms[2] = transform_translate(make_float3(0.0f, 6.0f, 0.0f));
    /* Instance 1: offset X = 10, Y = 0 -> 3 -> 6 */
    e.transforms[3] = transform_translate(make_float3(10.0f, 0.0f, 0.0f));
    e.transforms[4] = transform_translate(make_float3(10.0f, 3.0f, 0.0f));
    e.transforms[5] = transform_translate(make_float3(10.0f, 6.0f, 0.0f));
    child.entries.push_back(std::move(e));
  }

  /* Parent translates along X across 3 steps: 0 -> 4 -> 8. */
  InstanceGroup parent;
  parent.is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e.child = &child;
    e.num_motion_steps = 3;
    e.transforms.resize(3);
    e.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e.transforms[1] = transform_translate(make_float3(4.0f, 0.0f, 0.0f));
    e.transforms[2] = transform_translate(make_float3(8.0f, 0.0f, 0.0f));
    parent.entries.push_back(std::move(e));
  }

  vector<InstanceGroup *> authored;
  authored.push_back(&child);
  authored.push_back(&parent);

  CompiledInstancePlan plan;
  InstanceCompilePolicy policy;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));

  Progress progress;
  auto child_bvh = make_unique<BVHEmbree>(make_group_bvh_params(), geoms, objects);
  child_bvh->build_group(progress, nullptr, rtc_device, *find_group(plan, &child));
  child.bvh = std::move(child_bvh);

  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan);
  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_EQ(rtcGetDeviceError(rtc_device), RTC_ERROR_NONE);

  TestKernelEnv env;
  env.init(objects, plan, top_bvh);

  /* Mid-shutter t = 0.5 hits instance 0 at (4, 3, 0) and instance 1 at (14, 3, 0). */
  for (uint32_t inst = 0; inst < 2; ++inst) {
    const float expected_x = 4.0f + float(inst) * 10.0f;
    const float expected_y = 3.0f;
    Ray ray = make_ray(
        make_float3(expected_x, expected_y, 5.0f), make_float3(0.0f, 0.0f, -1.0f), 0.5f);
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    const bool hit = kernel_embree_intersect(
        env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path);
    EXPECT_TRUE(hit);
    if (hit) {
      EXPECT_EQ(ml_path.inst_idx.x, 0u);
      EXPECT_EQ(ml_path.inst_idx.y, inst);
      const float3 hit_p = ray.P + ray.D * isect.t;
      EXPECT_NEAR(hit_p.x, expected_x, 1e-4f);
      EXPECT_NEAR(hit_p.y, expected_y, 1e-4f);
      EXPECT_NEAR(hit_p.z, 0.0f, 1e-4f);
    }
  }

  /* At t = 0.5, the t = 0 origin position (0, 0, 0) must miss. */
  {
    Ray ray = make_ray(make_float3(0.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f), 0.5f);
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_FALSE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
  }

  /* Start t = 0.0 hits (0, 0, 0) and end t = 1.0 hits (8, 6, 0). */
  {
    Ray r0 = make_ray(make_float3(0.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f), 0.0f);
    Ray r1 = make_ray(make_float3(8.0f, 6.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f), 1.0f);
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_TRUE(
        kernel_embree_intersect(env.kg.get(), &r0, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
    EXPECT_TRUE(
        kernel_embree_intersect(env.kg.get(), &r1, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
  }

  child.bvh.reset();
  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeMultilevel, AllMaskedSubgroupAttachAndRefitSafe)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.5f);

  Object leaf_ob;
  leaf_ob.set_geometry(mesh.get());
  leaf_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  leaf_ob.attach_to_root = false;
  leaf_ob.index = 0;

  vector<Object *> objects;
  objects.push_back(&leaf_ob);
  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());

  InstanceGroup child;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = &leaf_ob;
    e.visibility = 0u; /* All masked! */
    e.transforms.resize(2);
    e.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e.transforms[1] = transform_translate(make_float3(2.0f, 0.0f, 0.0f));
    child.entries.push_back(std::move(e));
  }

  InstanceGroup parent;
  parent.is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e.child = &child;
    e.transforms.resize(1);
    e.transforms[0] = transform_translate(make_float3(5.0f, 0.0f, 0.0f));
    parent.entries.push_back(std::move(e));
  }

  vector<InstanceGroup *> authored;
  authored.push_back(&child);
  authored.push_back(&parent);

  CompiledInstancePlan plan1;
  InstanceCompilePolicy policy;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan1));

  Progress progress;
  auto child_bvh = make_unique<BVHEmbree>(make_group_bvh_params(), geoms, objects);
  CompiledInstanceGroup empty_child_group;
  empty_child_group.source = &child;
  const CompiledInstanceGroup *cg_child1 = find_group(plan1, &child);
  const CompiledInstanceGroup &initial_child_cg = cg_child1 ? *cg_child1 : empty_child_group;
  child_bvh->build_group(progress, nullptr, rtc_device, initial_child_cg);
  child_bvh->refit_group(progress, initial_child_cg);
  EXPECT_NE(child_bvh->scene, nullptr);
  EXPECT_EQ(rtcGetDeviceError(rtc_device), RTC_ERROR_NONE);
  child.bvh = std::move(child_bvh);

  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan1);
  top_bvh.build(progress, nullptr, rtc_device);
  top_bvh.refit(progress);
  EXPECT_EQ(rtcGetDeviceError(rtc_device), RTC_ERROR_NONE);

  /* Trace while masked -> must miss cleanly. */
  {
    TestKernelEnv env;
    env.init(objects, plan1, top_bvh);
    Ray ray = make_ray(make_float3(5.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_FALSE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
  }

  /* Unmask subgroup -> attach set changes -> rebuild child & update parent -> hits cleanly. */
  child.entries[0].visibility = PATH_RAY_VISIBILITY_ALL;
  child.update_flags = TOPOLOGY_MODIFIED;

  CompiledInstancePlan plan2;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan2));

  BVHEmbree *child_ptr = static_cast<BVHEmbree *>(child.bvh.get());
  const CompiledInstanceGroup *cg_child2 = find_group(plan2, &child);
  EXPECT_NE(cg_child2, nullptr);
  if (cg_child2) {
    EXPECT_FALSE(child_ptr->group_attach_set_matches(*cg_child2));
    child_ptr->build_group(progress, nullptr, rtc_device, *cg_child2);
  }

  top_bvh.set_instance_plan(&plan2);
  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_EQ(rtcGetDeviceError(rtc_device), RTC_ERROR_NONE);

  {
    TestKernelEnv env;
    env.init(objects, plan2, top_bvh);
    Ray ray = make_ray(make_float3(5.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_TRUE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
    EXPECT_EQ(isect.object, leaf_ob.index);
    EXPECT_EQ(ml_path.inst_idx.x, 0u);
    EXPECT_EQ(ml_path.inst_idx.y, 0u);
  }

  child.bvh.reset();
  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeMultilevel, NonZeroVisibilityMaskUpdateOnRefit)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.5f);

  Object leaf_ob;
  leaf_ob.set_geometry(mesh.get());
  leaf_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  leaf_ob.attach_to_root = false;
  leaf_ob.index = 0;

  vector<Object *> objects;
  objects.push_back(&leaf_ob);
  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());

  InstanceGroup child;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = &leaf_ob;
    e.visibility = PATH_RAY_VISIBILITY_CAMERA;
    e.transforms.resize(1);
    e.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    child.entries.push_back(std::move(e));
  }

  InstanceGroup parent;
  parent.is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e.child = &child;
    e.visibility = PATH_RAY_VISIBILITY_ALL;
    e.transforms.resize(1);
    e.transforms[0] = transform_translate(make_float3(4.0f, 0.0f, 0.0f));
    parent.entries.push_back(std::move(e));
  }

  vector<InstanceGroup *> authored;
  authored.push_back(&child);
  authored.push_back(&parent);

  CompiledInstancePlan plan1;
  InstanceCompilePolicy policy;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan1));

  Progress progress;
  auto child_bvh = make_unique<BVHEmbree>(make_group_bvh_params(), geoms, objects);
  child_bvh->build_group(progress, nullptr, rtc_device, *find_group(plan1, &child));
  const uint64_t saved_child_builds = child_bvh->build_count();
  const uint64_t saved_child_refits = child_bvh->refit_count();
  child.bvh = std::move(child_bvh);

  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan1);
  top_bvh.build(progress, nullptr, rtc_device);
  const uint64_t saved_top_builds = top_bvh.build_count();
  const uint64_t saved_top_refits = top_bvh.refit_count();

  {
    TestKernelEnv env;
    env.init(objects, plan1, top_bvh);
    Ray ray = make_ray(make_float3(4.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_TRUE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_CAMERA, &isect, &ml_path));
    EXPECT_FALSE(kernel_embree_intersect(
        env.kg.get(), &ray, PATH_RAY_VISIBILITY_SHADOW_OPAQUE, &isect, &ml_path));
  }

  /* Change child entry non-zero visibility CAMERA -> SHADOW_OPAQUE and refit in place. */
  child.entries[0].visibility = PATH_RAY_VISIBILITY_SHADOW_OPAQUE;
  parent.entries[0].visibility = PATH_RAY_VISIBILITY_SHADOW_OPAQUE;

  CompiledInstancePlan plan2;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan2));

  BVHEmbree *child_ptr = static_cast<BVHEmbree *>(child.bvh.get());
  const CompiledInstanceGroup *cg_child2 = find_group(plan2, &child);
  EXPECT_NE(cg_child2, nullptr);
  EXPECT_FALSE(child_ptr->group_attach_set_matches(*cg_child2));
  EXPECT_TRUE(child_ptr->entry_structure_matches(*cg_child2));
  child_ptr->refit_group(progress, *cg_child2);
  EXPECT_EQ(child_ptr->build_count(), saved_child_builds);
  EXPECT_EQ(child_ptr->refit_count(), saved_child_refits + 1);
  EXPECT_TRUE(child_ptr->group_attach_set_matches(*cg_child2));

  top_bvh.set_instance_plan(&plan2);
  EXPECT_FALSE(top_bvh.attach_set_matches(objects));
  EXPECT_TRUE(top_bvh.root_entry_structure_matches(plan2));
  top_bvh.refit(progress);
  EXPECT_EQ(top_bvh.build_count(), saved_top_builds);
  EXPECT_EQ(top_bvh.refit_count(), saved_top_refits + 1);
  EXPECT_TRUE(top_bvh.attach_set_matches(objects));

  {
    TestKernelEnv env;
    env.init(objects, plan2, top_bvh);
    Ray ray = make_ray(make_float3(4.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_FALSE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_CAMERA, &isect, &ml_path));
    EXPECT_TRUE(kernel_embree_intersect(
        env.kg.get(), &ray, PATH_RAY_VISIBILITY_SHADOW_OPAQUE, &isect, &ml_path));
  }

  child.bvh.reset();
  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeMultilevel, LocalIntersectionHitsMultilevelLeafViaComposedItfm)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.5f);

  Object leaf_ob;
  leaf_ob.set_geometry(mesh.get());
  leaf_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  leaf_ob.attach_to_root = false;
  leaf_ob.index = 0;

  vector<Object *> objects;
  objects.push_back(&leaf_ob);
  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());

  InstanceGroup child;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = &leaf_ob;
    e.transforms.resize(2);
    e.transforms[0] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e.transforms[1] = transform_translate(make_float3(0.0f, 5.0f, 0.0f));
    child.entries.push_back(std::move(e));
  }

  InstanceGroup parent;
  parent.is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e.child = &child;
    e.transforms.resize(2);
    e.transforms[0] = transform_translate(make_float3(10.0f, 0.0f, 0.0f));
    e.transforms[1] = transform_translate(make_float3(25.0f, 3.0f, 2.0f));
    parent.entries.push_back(std::move(e));
  }

  vector<InstanceGroup *> authored;
  authored.push_back(&child);
  authored.push_back(&parent);

  CompiledInstancePlan plan;
  InstanceCompilePolicy policy;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));

  Progress progress;
  auto child_bvh = make_unique<BVHEmbree>(make_group_bvh_params(), geoms, objects);
  child_bvh->build_group(progress, nullptr, rtc_device, *find_group(plan, &child));
  child.bvh = std::move(child_bvh);

  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan);
  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_EQ(rtcGetGeometry(top_bvh.scene, 0), nullptr);

  TestKernelEnv env;
  env.init(objects, plan, top_bvh);

  const Transform composed = parent.entries[0].transforms[1] * child.entries[0].transforms[1];
  const Transform local_itfm = transform_inverse(composed);
  const float3 expected_world = transform_point(&composed, make_float3(0.1f, -0.1f, 0.0f));

  /* Local ray aimed at composed world position must hit via ml_lookup->object_blas_traversables. */
  {
    Ray ray = make_ray(expected_world + make_float3(0.0f, 0.0f, 4.0f),
                       make_float3(0.0f, 0.0f, -1.0f));
    LocalIntersection local_isect{};
    const bool hit = kernel_embree_intersect_local(
        env.kg.get(), &ray, &local_isect, leaf_ob.index, nullptr, 1, &local_itfm);
    EXPECT_TRUE(hit);
    EXPECT_EQ(local_isect.num_hits, 1);
    if (local_isect.num_hits > 0) {
      EXPECT_EQ(local_isect.hits[0].object, leaf_ob.index);
      EXPECT_NEAR(local_isect.hits[0].t, 4.0f, 1e-4f);
    }
  }

  /* Local ray aimed at the un-transformed origin must miss. */
  {
    Ray ray = make_ray(make_float3(0.0f, 0.0f, 4.0f), make_float3(0.0f, 0.0f, -1.0f));
    LocalIntersection local_isect{};
    EXPECT_FALSE(kernel_embree_intersect_local(
        env.kg.get(), &ray, &local_isect, leaf_ob.index, nullptr, 1, &local_itfm));
  }

  child.bvh.reset();
  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

#endif /* RTC_MAX_INSTANCE_LEVEL_COUNT >= MAX_INSTANCE_LEVELS */

TEST(BVHEmbreeMultilevel, DepthClampedPlanResolvesRootInstanceGroupEntrySafely)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.5f);

  Object leaf_ob;
  leaf_ob.set_geometry(mesh.get());
  leaf_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  leaf_ob.attach_to_root = false;
  leaf_ob.index = 0;

  vector<Object *> objects;
  objects.push_back(&leaf_ob);
  vector<Geometry *> geoms;
  geoms.push_back(mesh.get());

  InstanceGroup child;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = &leaf_ob;
    e.transforms.resize(1);
    e.transforms[0] = transform_translate(make_float3(2.0f, 0.0f, 0.0f));
    child.entries.push_back(std::move(e));
  }

  InstanceGroup parent;
  parent.is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e.child = &child;
    e.transforms.resize(1);
    e.transforms[0] = transform_translate(make_float3(10.0f, 0.0f, 0.0f));
    parent.entries.push_back(std::move(e));
  }

  vector<InstanceGroup *> authored;
  authored.push_back(&child);
  authored.push_back(&parent);

  /* Simulate clamping max_depth to 1 (matching default Embree RTC_MAX_INSTANCE_LEVEL_COUNT == 1). */
  CompiledInstancePlan plan;
  InstanceCompilePolicy policy;
  policy.max_depth = 1;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));
  EXPECT_EQ(plan.max_depth, 1);

  Progress progress;
  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan);
  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_EQ(rtcGetDeviceError(rtc_device), RTC_ERROR_NONE);

  TestKernelEnv env;
  env.init(objects, plan, top_bvh);
  Ray ray = make_ray(make_float3(12.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
  Intersection isect{};
  MultilevelInstancePath ml_path = multilevel_instance_path_none();
  EXPECT_TRUE(
      kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
  EXPECT_EQ(isect.object, leaf_ob.index);
  EXPECT_EQ(ml_path.inst_idx.x, 0u);
  EXPECT_EQ(ml_path.inst_idx.y, INSTANCE_LEVEL_NONE);

  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeMultilevel, ExceededMotionStepsStrideAndLookupPointerStableOnRefit)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.5f);
  Object leaf_ob;
  leaf_ob.set_geometry(mesh.get());
  leaf_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  leaf_ob.attach_to_root = false;
  leaf_ob.index = 0;

  vector<Object *> objects = {&leaf_ob};
  vector<Geometry *> geoms = {mesh.get()};

  const uint16_t src_steps = uint16_t(RTC_MAX_TIME_STEP_COUNT + 2);
  InstanceGroup root;
  root.is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = &leaf_ob;
    e.num_motion_steps = src_steps;
    e.transforms.resize(size_t(2) * size_t(src_steps));
    for (uint16_t s = 0; s < src_steps; ++s) {
      /* Put decoy offset at index RTC_MAX_TIME_STEP_COUNT so a clamped stride
       * causes instance 1 step 0 to read x=99 instead of x=20. */
      e.transforms[s] = transform_translate(
          make_float3((s == RTC_MAX_TIME_STEP_COUNT) ? 99.0f : 0.0f, 0.0f, 0.0f));
      e.transforms[size_t(src_steps) + s] = transform_translate(make_float3(20.0f, 0.0f, 0.0f));
    }
    root.entries.push_back(std::move(e));
  }

  vector<InstanceGroup *> authored = {&root};
  CompiledInstancePlan plan;
  InstanceCompilePolicy policy;
  policy.max_depth = 4;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));

  Progress progress;
  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan);
  top_bvh.build(progress, nullptr, rtc_device);
  EXPECT_EQ(rtcGetDeviceError(rtc_device), RTC_ERROR_NONE);

  const EmbreeMultilevelLookup *lookup_ptr_before = &top_bvh.multilevel_lookup();

  TestKernelEnv env;
  env.init(objects, plan, top_bvh);
  {
    Ray ray = make_ray(make_float3(20.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f), 0.0f);
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_TRUE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
    EXPECT_EQ(isect.object, leaf_ob.index);
    EXPECT_EQ(ml_path.inst_idx.x, 1u);
  }

  /* Update instance 1 across all src_steps and refit: lookup pointer must be reused in place. */
  for (uint16_t s = 0; s < src_steps; ++s) {
    root.entries[0].transforms[size_t(src_steps) + s] = transform_translate(
        make_float3(24.0f, 0.0f, 0.0f));
  }
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));
  top_bvh.refit(progress);
  EXPECT_EQ(rtcGetDeviceError(rtc_device), RTC_ERROR_NONE);
  EXPECT_EQ(&top_bvh.multilevel_lookup(), lookup_ptr_before);

  env.init(objects, plan, top_bvh);
  {
    Ray ray = make_ray(make_float3(24.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f), 0.0f);
    Intersection isect{};
    MultilevelInstancePath ml_path = multilevel_instance_path_none();
    EXPECT_TRUE(
        kernel_embree_intersect(env.kg.get(), &ray, PATH_RAY_VISIBILITY_ALL, &isect, &ml_path));
    EXPECT_EQ(isect.object, leaf_ob.index);
    EXPECT_EQ(ml_path.inst_idx.x, 1u);
  }

  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

TEST(BVHEmbreeMultilevel, UnresolvedHitObjectNoneGuardsAreSafe)
{
  RTCDevice rtc_device = rtcNewDevice(nullptr);
  EXPECT_NE(rtc_device, nullptr);
  if (!rtc_device) {
    return;
  }

  unique_ptr<Mesh> mesh = make_quad_mesh(rtc_device, 0.5f);
  Object leaf_ob;
  leaf_ob.set_geometry(mesh.get());
  leaf_ob.set_visibility(PATH_RAY_VISIBILITY_ALL);
  leaf_ob.attach_to_root = false;
  leaf_ob.index = 0;

  vector<Object *> objects = {&leaf_ob};
  vector<Geometry *> geoms = {mesh.get()};

  InstanceGroup root;
  root.is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = &leaf_ob;
    e.transforms.resize(1);
    e.transforms[0] = transform_identity();
    root.entries.push_back(std::move(e));
  }

  vector<InstanceGroup *> authored = {&root};
  CompiledInstancePlan plan;
  InstanceCompilePolicy policy;
  policy.max_depth = 4;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));

  Progress progress;
  BVHEmbree top_bvh(make_group_bvh_params(), geoms, objects);
  top_bvh.set_instance_plan(&plan);
  top_bvh.build(progress, nullptr, rtc_device);

  TestKernelEnv env;
  env.init(objects, plan, top_bvh);

  /* Construct an RTCHit whose instID[0] lies outside root_slot_count so lookup yields OBJECT_NONE. */
  RTCRay ray{};
  ray.tfar = 5.0f;
  RTCHit hit{};
  hit.geomID = 0;
  hit.primID = 0;
  hit.u = 0.25f;
  hit.v = 0.5f;
  for (int i = 0; i < RTC_MAX_INSTANCE_LEVEL_COUNT; ++i) {
    hit.instID[i] = RTC_INVALID_GEOMETRY_ID;
    hit.instPrimID[i] = RTC_INVALID_GEOMETRY_ID;
  }
  hit.instID[0] = top_bvh.multilevel_lookup().root_geom_id_base + 100u;

  int object = 123;
  MultilevelInstancePath ml_path = multilevel_instance_path_none();
  EXPECT_FALSE(kernel_embree_resolve_hit(env.kg.get(), &hit, &object, &ml_path));
  EXPECT_EQ(object, OBJECT_NONE);
  EXPECT_EQ(ml_path.inst_idx.x, INSTANCE_LEVEL_NONE);

  Ray cray = make_ray(make_float3(0.0f, 0.0f, 5.0f), make_float3(0.0f, 0.0f, -1.0f));
  cray.self.object = OBJECT_NONE;
  EXPECT_FALSE(kernel_embree_is_self_intersection(env.kg.get(), &hit, &cray, OBJECT_NONE, 0ull));

  Intersection isect{};
  isect.object = 99;
  isect.prim = 99;
  isect.type = PRIMITIVE_TRIANGLE;
  kernel_embree_convert_hit(env.kg.get(), &ray, &hit, &isect, &ml_path);
  EXPECT_EQ(isect.object, OBJECT_NONE);
  EXPECT_EQ(isect.prim, PRIM_NONE);
  EXPECT_EQ(isect.type, int(PRIMITIVE_NONE));
  EXPECT_EQ(ml_path.inst_idx.x, INSTANCE_LEVEL_NONE);

  mesh->bvh.reset();
  if (top_bvh.scene) {
    rtcReleaseScene(top_bvh.scene);
    top_bvh.scene = nullptr;
  }
  rtcReleaseDevice(rtc_device);
}

#endif /* WITH_EMBREE */

CCL_NAMESPACE_END

#ifdef CYCLES_BVH_EMBREE_MULTILEVEL_STANDALONE_MAIN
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
    std::printf("cycles_bvh_embree_multilevel_test: all tests passed\n");
    return 0;
  }
  std::printf("[  FAILED  ] %d assertion failures.\n", failures);
  return 1;
}
#endif
