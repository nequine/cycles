/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef CYCLES_SCENE_DETERMINISM_STANDALONE_MAIN
#  include <algorithm>
#  include <cmath>
#  include <cstdio>
#  include <cstring>
#  include <functional>
#  include <iostream>
#  include <sstream>
#  include <vector>
#else
#  include <algorithm>
#  include <cmath>
#  include <cstring>
#  include <functional>
#  include <gtest/gtest.h>
#endif

#include "bvh/octree.h"
#include "device/device.h"
#include "scene/camera.h"
#include "scene/geometry.h"
#include "scene/hair.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pointcloud.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/volume.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"
#include "util/transform.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

#ifdef CYCLES_SCENE_DETERMINISM_STANDALONE_MAIN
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
#  define EXPECT_GT(a, b) StandaloneAssertStream(!((a) > (b)), __FILE__, __LINE__, #a " > " #b)
#  define EXPECT_GE(a, b) StandaloneAssertStream(!((a) >= (b)), __FILE__, __LINE__, #a " >= " #b)
#  define EXPECT_NEAR(a, b, tol) \
    StandaloneAssertStream( \
        !(std::fabs(double(a) - double(b)) <= double(tol)), __FILE__, __LINE__, #a " ~= " #b)
#endif

CCL_NAMESPACE_BEGIN

namespace {

unique_ptr<Device> make_cpu_device(Stats &stats, Profiler &profiler, const int threads)
{
  const vector<DeviceInfo> cpu_devices = Device::available_devices(DEVICE_MASK_CPU);
  if (cpu_devices.empty()) {
    return nullptr;
  }
  DeviceInfo info = cpu_devices.front();
  info.cpu_threads = threads;
  return Device::create(info, stats, profiler, /*headless=*/true);
}

Mesh *make_box_mesh(Scene *scene,
                    const char *name,
                    const float3 bmin,
                    const float3 bmax,
                    array<Node *> shaders,
                    const bool split_shader_faces = false)
{
  Mesh *mesh = scene->create_node<Mesh>();
  mesh->name = ustring(name);
  mesh->set_used_shaders(shaders);

  mesh->resize_mesh(8, 12);
  packed_float3 *verts = mesh->get_position_for_write();
  verts[0] = packed_float3(make_float3(bmin.x, bmin.y, bmin.z));
  verts[1] = packed_float3(make_float3(bmax.x, bmin.y, bmin.z));
  verts[2] = packed_float3(make_float3(bmax.x, bmax.y, bmin.z));
  verts[3] = packed_float3(make_float3(bmin.x, bmax.y, bmin.z));
  verts[4] = packed_float3(make_float3(bmin.x, bmin.y, bmax.z));
  verts[5] = packed_float3(make_float3(bmax.x, bmin.y, bmax.z));
  verts[6] = packed_float3(make_float3(bmax.x, bmax.y, bmax.z));
  verts[7] = packed_float3(make_float3(bmin.x, bmax.y, bmax.z));

  static const int kBoxTris[12][3] = {
      {0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}, {0, 1, 5}, {0, 5, 4},
      {2, 3, 7}, {2, 7, 6}, {0, 4, 7}, {0, 7, 3}, {1, 2, 6}, {1, 6, 5},
  };
  array<int> triangles(36);
  array<int> tri_shader(12);
  array<bool> tri_smooth(12);
  for (int i = 0; i < 12; ++i) {
    triangles[i * 3 + 0] = kBoxTris[i][0];
    triangles[i * 3 + 1] = kBoxTris[i][1];
    triangles[i * 3 + 2] = kBoxTris[i][2];
    tri_shader[i] = (split_shader_faces && shaders.size() > 1 && i >= 6) ? 1 : 0;
    tri_smooth[i] = false;
  }
  mesh->set_triangles(triangles);
  mesh->set_shader(tri_shader);
  mesh->set_smooth(tri_smooth);
  mesh->tag_update(scene, true);
  return mesh;
}

struct VolumeOctreeSnapshot {
  vector<std::pair<int, uint>> ordered_keys;
  vector<int> root_ids;
  vector<KernelOctreeRoot> roots;
  vector<KernelOctreeNode> nodes;
};

VolumeOctreeSnapshot build_volume_scene_snapshot(Device *device, const bool reverse_pointer_order)
{
  SceneParams scene_params;
  scene_params.background = true;
  scene_params.bvh_type = BVH_TYPE_DYNAMIC;
  Scene scene(scene_params, device);
  scene.integrator->set_volume_ray_marching(false);

  /* Allocate two volume shaders and force either ascending or descending pointer address order
   * relative to their logical shader IDs in `scene.shaders`. */
  vector<unique_ptr<Shader>> shader_storage;
  shader_storage.push_back(make_unique<Shader>());
  shader_storage.push_back(make_unique<Shader>());
  std::sort(shader_storage.begin(),
            shader_storage.end(),
            [](const unique_ptr<Shader> &a, const unique_ptr<Shader> &b) {
              return std::less<const Shader *>()(a.get(), b.get());
            });
  if (reverse_pointer_order) {
    std::reverse(shader_storage.begin(), shader_storage.end());
  }

  Shader *sh0 = shader_storage[0].get();
  Shader *sh1 = shader_storage[1].get();
  if (reverse_pointer_order) {
    EXPECT_TRUE(std::less<const Shader *>()(sh1, sh0));
  }
  else {
    EXPECT_TRUE(std::less<const Shader *>()(sh0, sh1));
  }
  scene.shaders.push_back(std::move(shader_storage[0]));
  scene.shaders.push_back(std::move(shader_storage[1]));

  /* Configure logical properties AFTER selecting pointer roles so sh0/sh1 have identical logical
   * semantics in both runs while having opposite heap pointer ordering. */
  auto configure_shader = [&](Shader *sh, const char *name, const float3 color, const float dens) {
    sh->name = ustring(name);
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    ScatterVolumeNode *vol = graph->create_node<ScatterVolumeNode>();
    vol->set_color(color);
    vol->set_density(dens);
    graph->connect(vol->output("Volume"), graph->output()->input("Volume"));
    sh->set_graph(std::move(graph));
    sh->tag_update(&scene);
  };
  configure_shader(sh0, "vol_shader_0", make_float3(0.25f, 0.50f, 0.75f), 1.5f);
  configure_shader(sh1, "vol_shader_1", make_float3(0.80f, 0.30f, 0.20f), 3.0f);

  array<Node *> shaders_0(1);
  shaders_0[0] = sh0;
  array<Node *> shaders_1(1);
  shaders_1[0] = sh1;
  array<Node *> shaders_both(2);
  shaders_both[0] = sh0;
  shaders_both[1] = sh1;

  Mesh *mesh0 = make_box_mesh(
      &scene, "vol_box_0", make_float3(-1.0f, -1.0f, -1.0f), make_float3(1.0f, 1.0f, 1.0f),
      shaders_0);
  Mesh *mesh1 = make_box_mesh(
      &scene, "vol_box_1", make_float3(-2.0f, -2.0f, -2.0f), make_float3(2.0f, 2.0f, 2.0f),
      shaders_1);
  Mesh *mesh2 = make_box_mesh(
      &scene, "vol_box_multi", make_float3(-0.5f, -0.5f, -0.5f), make_float3(0.5f, 0.5f, 0.5f),
      shaders_both, /*split_shader_faces=*/true);

  /* Allocate 3 Objects and sort them in ascending or descending pointer-address order so
   * `scene.objects` assigns device indices 0, 1, 2 in deliberately reversed heap address order. */
  vector<unique_ptr<Object>> obj_storage;
  obj_storage.push_back(make_unique<Object>());
  obj_storage.push_back(make_unique<Object>());
  obj_storage.push_back(make_unique<Object>());
  std::sort(obj_storage.begin(),
            obj_storage.end(),
            [](const unique_ptr<Object> &a, const unique_ptr<Object> &b) {
              return std::less<const Object *>()(a.get(), b.get());
            });
  if (reverse_pointer_order) {
    std::reverse(obj_storage.begin(), obj_storage.end());
    EXPECT_TRUE(std::less<const Object *>()(obj_storage[2].get(), obj_storage[1].get()));
    EXPECT_TRUE(std::less<const Object *>()(obj_storage[1].get(), obj_storage[0].get()));
  }
  else {
    EXPECT_TRUE(std::less<const Object *>()(obj_storage[0].get(), obj_storage[1].get()));
    EXPECT_TRUE(std::less<const Object *>()(obj_storage[1].get(), obj_storage[2].get()));
  }

  obj_storage[0]->name = ustring("vol_obj_0");
  obj_storage[0]->set_asset_name(ustring("vol_obj_0"));
  obj_storage[0]->set_geometry(mesh0);
  obj_storage[0]->set_tfm(transform_translate(make_float3(0.0f, 0.0f, 0.0f)));

  obj_storage[1]->name = ustring("vol_obj_1");
  obj_storage[1]->set_asset_name(ustring("vol_obj_1"));
  obj_storage[1]->set_geometry(mesh1);
  obj_storage[1]->set_tfm(transform_translate(make_float3(5.0f, 0.0f, 0.0f)));

  obj_storage[2]->name = ustring("vol_obj_2");
  obj_storage[2]->set_asset_name(ustring("vol_obj_2"));
  obj_storage[2]->set_geometry(mesh2);
  obj_storage[2]->set_tfm(transform_translate(make_float3(10.0f, 0.0f, 0.0f)));

  for (unique_ptr<Object> &ob : obj_storage) {
    scene.objects.push_back(std::move(ob));
  }
  scene.object_manager->tag_update(&scene, ObjectManager::UPDATE_ALL);
  scene.shader_manager->tag_update(&scene, ShaderManager::UPDATE_ALL);
  scene.volume_manager->tag_update();

  Progress progress;
  scene.device_update(device, progress);

  VolumeOctreeSnapshot snap;
  const vector<VolumeManager::OctreeEntry> ordered = scene.volume_manager->ordered_octrees();
  for (const VolumeManager::OctreeEntry &entry : ordered) {
    snap.ordered_keys.emplace_back(entry.object->get_device_index(), entry.shader->id);
  }
  for (size_t i = 0; i < scene.dscene.volume_tree_root_ids.size(); ++i) {
    snap.root_ids.push_back(scene.dscene.volume_tree_root_ids[i]);
  }
  for (size_t i = 0; i < scene.dscene.volume_tree_roots.size(); ++i) {
    snap.roots.push_back(scene.dscene.volume_tree_roots[i]);
  }
  for (size_t i = 0; i < scene.dscene.volume_tree_nodes.size(); ++i) {
    snap.nodes.push_back(scene.dscene.volume_tree_nodes[i]);
  }

  return snap;
}

}  // namespace

TEST(VolumeManagerDeterminism, OctreeKeyLessIgnoresPointerOrderAndTieBreaksLexicographically)
{
  /* Contiguous arrays guarantee &objs[1] > &objs[0] and &shaders[1] > &shaders[0]. */
  Object objs[2];
  Shader shaders[2];
  EXPECT_TRUE(std::less<const Object *>()(&objs[0], &objs[1]));
  EXPECT_TRUE(std::less<const Shader *>()(&shaders[0], &shaders[1]));

  /* Reversed logical IDs relative to heap/stack pointer order. */
  objs[1].index = 0;
  objs[0].index = 1;
  shaders[1].id = 0;
  shaders[0].id = 1;

  /* Primary key: object->get_device_index() overrides pointer order and shader->id. */
  EXPECT_TRUE(VolumeManager::octree_key_less(&objs[1], &shaders[0], &objs[0], &shaders[1]));
  EXPECT_FALSE(VolumeManager::octree_key_less(&objs[0], &shaders[1], &objs[1], &shaders[0]));

  /* Secondary key: shader->id overrides shader pointer order on same object. */
  EXPECT_TRUE(VolumeManager::octree_key_less(&objs[1], &shaders[1], &objs[1], &shaders[0]));
  EXPECT_FALSE(VolumeManager::octree_key_less(&objs[1], &shaders[0], &objs[1], &shaders[1]));

  /* Tie-break 1: unset/equal indices & shader IDs -> lexicographical object->name via strcmp,
   * never pointer order or ustring::operator<. Intern "zeta" before "alpha" deliberately. */
  const ustring zeta_name("zeta_volume_obj");
  const ustring alpha_name("alpha_volume_obj");
  objs[0].index = -1;
  objs[1].index = -1;
  shaders[0].id = uint(-1);
  shaders[1].id = uint(-1);
  objs[0].name = zeta_name;
  objs[1].name = alpha_name;
  EXPECT_TRUE(VolumeManager::octree_key_less(&objs[1], &shaders[0], &objs[0], &shaders[0]));
  EXPECT_FALSE(VolumeManager::octree_key_less(&objs[0], &shaders[0], &objs[1], &shaders[0]));

  /* Tie-break 2: equal object names -> object->get_random_id(). */
  objs[0].name = alpha_name;
  objs[1].name = alpha_name;
  objs[1].set_random_id(10u);
  objs[0].set_random_id(20u);
  EXPECT_TRUE(VolumeManager::octree_key_less(&objs[1], &shaders[0], &objs[0], &shaders[0]));
  EXPECT_FALSE(VolumeManager::octree_key_less(&objs[0], &shaders[0], &objs[1], &shaders[0]));

  /* Tie-break 3: equal object fields -> lexicographical shader->name via strcmp. */
  objs[0].set_random_id(10u);
  const ustring z_shader("zzz_volume_shader");
  const ustring a_shader("aaa_volume_shader");
  shaders[0].name = z_shader;
  shaders[1].name = a_shader;
  EXPECT_TRUE(VolumeManager::octree_key_less(&objs[0], &shaders[1], &objs[0], &shaders[0]));
  EXPECT_FALSE(VolumeManager::octree_key_less(&objs[0], &shaders[0], &objs[0], &shaders[1]));

  /* Irreflexivity. */
  EXPECT_FALSE(VolumeManager::octree_key_less(&objs[0], &shaders[0], &objs[0], &shaders[0]));
}

TEST(VolumeManagerDeterminism, OrderedOctreesAndFlatteningIdenticalUnderReversedPointerOrder)
{
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = make_cpu_device(stats, profiler, /*threads=*/2);
  EXPECT_TRUE(device != nullptr);
  if (!device) {
    return;
  }

  const VolumeOctreeSnapshot asc = build_volume_scene_snapshot(device.get(), false);
  const VolumeOctreeSnapshot desc = build_volume_scene_snapshot(device.get(), true);

  /* Expect 4 octree entries: (obj0, sh0), (obj1, sh1), (obj2, sh0), (obj2, sh1). */
  EXPECT_EQ(asc.ordered_keys.size(), size_t(4));
  EXPECT_EQ(desc.ordered_keys.size(), size_t(4));
  for (size_t i = 0; i < asc.ordered_keys.size() && i < desc.ordered_keys.size(); ++i) {
    EXPECT_EQ(asc.ordered_keys[i].first, desc.ordered_keys[i].first);
    EXPECT_EQ(asc.ordered_keys[i].second, desc.ordered_keys[i].second);
    if (i > 0) {
      EXPECT_TRUE(asc.ordered_keys[i - 1] < asc.ordered_keys[i]);
    }
  }

  /* Root index table must match element-for-element and satisfy kernel `--root` multi-shader
   * lookup: obj0 -> root 0, obj1 -> root 1, obj2 (2 shaders) -> root 3 (with root 2 preceding). */
  EXPECT_EQ(asc.root_ids.size(), size_t(3));
  EXPECT_EQ(asc.root_ids.size(), desc.root_ids.size());
  EXPECT_EQ(asc.root_ids[0], 0);
  EXPECT_EQ(asc.root_ids[1], 1);
  EXPECT_EQ(asc.root_ids[2], 3);
  for (size_t i = 0; i < asc.root_ids.size() && i < desc.root_ids.size(); ++i) {
    EXPECT_EQ(asc.root_ids[i], desc.root_ids[i]);
  }

  /* Flattened KernelOctreeRoot buffers must match identically. */
  EXPECT_EQ(asc.roots.size(), size_t(4));
  EXPECT_EQ(asc.roots.size(), desc.roots.size());
  for (size_t i = 0; i < asc.roots.size() && i < desc.roots.size(); ++i) {
    EXPECT_EQ(asc.roots[i].shader, desc.roots[i].shader);
    EXPECT_EQ(asc.roots[i].id, desc.roots[i].id);
    EXPECT_EQ(asc.roots[i].control_flags, desc.roots[i].control_flags);
    EXPECT_EQ(asc.roots[i].spectral_node_offset, desc.roots[i].spectral_node_offset);
    EXPECT_NEAR(asc.roots[i].scale.x, desc.roots[i].scale.x, 1e-6f);
    EXPECT_NEAR(asc.roots[i].scale.y, desc.roots[i].scale.y, 1e-6f);
    EXPECT_NEAR(asc.roots[i].scale.z, desc.roots[i].scale.z, 1e-6f);
    EXPECT_NEAR(asc.roots[i].translation.x, desc.roots[i].translation.x, 1e-6f);
    EXPECT_NEAR(asc.roots[i].translation.y, desc.roots[i].translation.y, 1e-6f);
    EXPECT_NEAR(asc.roots[i].translation.z, desc.roots[i].translation.z, 1e-6f);
  }

  /* Flattened KernelOctreeNode buffers must match identically. */
  EXPECT_GT(asc.nodes.size(), size_t(0));
  EXPECT_EQ(asc.nodes.size(), desc.nodes.size());
  for (size_t i = 0; i < asc.nodes.size() && i < desc.nodes.size(); ++i) {
    EXPECT_EQ(asc.nodes[i].parent, desc.nodes[i].parent);
    EXPECT_EQ(asc.nodes[i].first_child, desc.nodes[i].first_child);
    EXPECT_NEAR(asc.nodes[i].sigma_max, desc.nodes[i].sigma_max, 1e-6f);
    EXPECT_NEAR(asc.nodes[i].sigma_min, desc.nodes[i].sigma_min, 1e-6f);
  }
}

TEST(VolumeManagerDeterminism, NonVolumeDeletionPreservesRootIndexToRootMapping)
{
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = make_cpu_device(stats, profiler, /*threads=*/2);
  EXPECT_TRUE(device != nullptr);
  if (!device) {
    return;
  }

  SceneParams scene_params;
  scene_params.background = true;
  scene_params.bvh_type = BVH_TYPE_DYNAMIC;
  Scene scene(scene_params, device.get());
  scene.integrator->set_volume_ray_marching(false);

  auto make_vol_shader = [&](const char *name, const float3 color, const float density) {
    Shader *sh = scene.create_node<Shader>();
    sh->name = ustring(name);
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    ScatterVolumeNode *vol = graph->create_node<ScatterVolumeNode>();
    vol->set_color(color);
    vol->set_density(density);
    graph->connect(vol->output("Volume"), graph->output()->input("Volume"));
    sh->set_graph(std::move(graph));
    sh->tag_update(&scene);
    return sh;
  };

  Shader *sh_a = make_vol_shader("vol_shader_a", make_float3(0.3f, 0.5f, 0.7f), 1.5f);
  Shader *sh_b = make_vol_shader("vol_shader_b", make_float3(0.8f, 0.2f, 0.4f), 3.0f);

  array<Node *> surface_shaders(1);
  surface_shaders[0] = scene.default_surface;
  array<Node *> shaders_a(1);
  shaders_a[0] = sh_a;
  array<Node *> shaders_b(1);
  shaders_b[0] = sh_b;

  /* Distinct non-volume mesh + two volume meshes with distinct bounds so both shader ID and
   * octree root scale/translation uniquely identify each object's octree. */
  const float3 a_min = make_float3(-1.0f, -1.0f, -1.0f);
  const float3 a_max = make_float3(1.0f, 1.0f, 1.0f);
  const float3 b_min = make_float3(0.0f, 0.0f, 0.0f);
  const float3 b_max = make_float3(4.0f, 4.0f, 4.0f);

  Mesh *non_vol_mesh = make_box_mesh(
      &scene, "non_vol_box", make_float3(-0.5f, -0.5f, -0.5f), make_float3(0.5f, 0.5f, 0.5f),
      surface_shaders);
  Mesh *vol_mesh_a = make_box_mesh(&scene, "vol_box_a", a_min, a_max, shaders_a);
  Mesh *vol_mesh_b = make_box_mesh(&scene, "vol_box_b", b_min, b_max, shaders_b);

  /* Frame 1 object layout: [non_vol (0), vol_A (1), vol_B (2)]. */
  Object *non_vol_obj = scene.create_node<Object>();
  non_vol_obj->name = ustring("non_vol_obj");
  non_vol_obj->set_geometry(non_vol_mesh);
  non_vol_obj->set_tfm(transform_translate(make_float3(-5.0f, 0.0f, 0.0f)));

  Object *vol_obj_a = scene.create_node<Object>();
  vol_obj_a->name = ustring("vol_obj_a");
  vol_obj_a->set_geometry(vol_mesh_a);
  vol_obj_a->set_tfm(transform_identity());

  Object *vol_obj_b = scene.create_node<Object>();
  vol_obj_b->name = ustring("vol_obj_b");
  vol_obj_b->set_geometry(vol_mesh_b);
  vol_obj_b->set_tfm(transform_translate(make_float3(10.0f, 0.0f, 0.0f)));

  auto check_object_octree_root = [&](const Object *ob,
                                      const Shader *expected_shader,
                                      const float3 expected_min,
                                      const float3 expected_max) {
    const int obj_idx = ob->get_device_index();
    EXPECT_GE(obj_idx, 0);
    EXPECT_TRUE(size_t(obj_idx) < scene.dscene.volume_tree_root_ids.size());
    if (obj_idx < 0 || size_t(obj_idx) >= scene.dscene.volume_tree_root_ids.size()) {
      return;
    }
    const int root_idx = scene.dscene.volume_tree_root_ids[obj_idx];
    EXPECT_GE(root_idx, 0);
    EXPECT_TRUE(size_t(root_idx) < scene.dscene.volume_tree_roots.size());
    if (root_idx < 0 || size_t(root_idx) >= scene.dscene.volume_tree_roots.size()) {
      return;
    }
    const KernelOctreeRoot &kroot = scene.dscene.volume_tree_roots[root_idx];
    const float3 expected_scale = 1.0f / (expected_max - expected_min);
    const float3 expected_translation = -expected_min * expected_scale + 1.0f;
    EXPECT_EQ(kroot.shader, expected_shader->id);
    EXPECT_NEAR(kroot.scale.x, expected_scale.x, 1e-5f);
    EXPECT_NEAR(kroot.scale.y, expected_scale.y, 1e-5f);
    EXPECT_NEAR(kroot.scale.z, expected_scale.z, 1e-5f);
    EXPECT_NEAR(kroot.translation.x, expected_translation.x, 1e-5f);
    EXPECT_NEAR(kroot.translation.y, expected_translation.y, 1e-5f);
    EXPECT_NEAR(kroot.translation.z, expected_translation.z, 1e-5f);
  };

  Progress progress;
  scene.device_update(device.get(), progress);

  EXPECT_EQ(non_vol_obj->get_device_index(), 0);
  EXPECT_EQ(vol_obj_a->get_device_index(), 1);
  EXPECT_EQ(vol_obj_b->get_device_index(), 2);
  check_object_octree_root(vol_obj_a, sh_a, a_min, a_max);
  check_object_octree_root(vol_obj_b, sh_b, b_min, b_max);

  /* Frame 2: delete non-volume object via Scene::delete_node.
   * `erase_by_swap` moves `vol_obj_b` into slot 0 -> objects = [vol_B (0), vol_A (1)].
   * VolumeManager does NOT trigger `need_rebuild_` because the deleted object has no volume;
   * ObjectManager triggers `tag_update_indices()` (`update_root_indices_ = true`). */
  scene.delete_node(non_vol_obj);
  scene.device_update(device.get(), progress);

  EXPECT_EQ(scene.objects.size(), size_t(2));
  EXPECT_EQ(vol_obj_b->get_device_index(), 0);
  EXPECT_EQ(vol_obj_a->get_device_index(), 1);
  EXPECT_EQ(scene.dscene.volume_tree_root_ids.size(), size_t(2));
  EXPECT_EQ(scene.dscene.volume_tree_roots.size(), size_t(2));

  /* Both surviving volume objects must resolve to their own octree root (shader + bounds). */
  check_object_octree_root(vol_obj_a, sh_a, a_min, a_max);
  check_object_octree_root(vol_obj_b, sh_b, b_min, b_max);
}

TEST(ParallelDeviceUpdate, ObjectManagerTransformsAndInteractiveMotionAreDeterministic)
{
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = make_cpu_device(stats, profiler, /*threads=*/4);
  EXPECT_TRUE(device != nullptr);
  if (!device) {
    return;
  }

  SceneParams scene_params;
  scene_params.background = true;
  scene_params.bvh_type = BVH_TYPE_DYNAMIC;
  Scene scene(scene_params, device.get());
  scene.integrator->set_motion_blur(true);

  array<Node *> default_shaders(1);
  default_shaders[0] = scene.default_surface;

  /* Create 128 objects (4 x OBJECTS_PER_TASK=32 chunks) mixing motion, hair, pointcloud, and
   * volume geometries across every chunk so concurrent writes hit every atomic flag. */
  Mesh *motion_mesh = make_box_mesh(
      &scene, "motion_mesh", make_float3(-0.5f, -0.5f, -0.5f), make_float3(0.5f, 0.5f, 0.5f),
      default_shaders);
  motion_mesh->set_use_motion_blur(true);

  Hair *hair = scene.create_node<Hair>();
  hair->name = ustring("test_hair");
  hair->set_used_shaders(default_shaders);
  hair->resize_curves(1, 2);
  packed_float3 *hair_p = hair->get_position_for_write();
  hair_p[0] = packed_float3(make_float3(0.0f, 0.0f, 0.0f));
  hair_p[1] = packed_float3(make_float3(0.0f, 1.0f, 0.0f));
  float *hair_r = hair->get_radius_for_write();
  hair_r[0] = 0.05f;
  hair_r[1] = 0.05f;
  array<int> first_key(1);
  first_key[0] = 0;
  hair->set_curve_first_key(first_key);
  array<int> curve_sh(1);
  curve_sh[0] = 0;
  hair->set_curve_shader(curve_sh);

  PointCloud *pc = scene.create_node<PointCloud>();
  pc->name = ustring("test_points");
  pc->set_used_shaders(default_shaders);
  pc->resize(1);
  pc->get_position_for_write()[0] = packed_float3(make_float3(0.0f, 0.0f, 0.0f));
  pc->get_radius_for_write()[0] = 0.1f;
  array<int> pc_sh(1);
  pc_sh[0] = 0;
  pc->set_shader(pc_sh);

  Volume *vol = scene.create_node<Volume>();
  vol->name = ustring("test_volume");
  vol->set_used_shaders(default_shaders);
  vol->resize_mesh(3, 1);
  packed_float3 *vp = vol->get_position_for_write();
  vp[0] = packed_float3(make_float3(0.0f, 0.0f, 0.0f));
  vp[1] = packed_float3(make_float3(1.0f, 0.0f, 0.0f));
  vp[2] = packed_float3(make_float3(0.0f, 1.0f, 0.0f));
  array<int> vtris(3);
  vtris[0] = 0;
  vtris[1] = 1;
  vtris[2] = 2;
  vol->set_triangles(vtris);

  constexpr int kNumObjects = 128;
  for (int i = 0; i < kNumObjects; ++i) {
    Object *ob = scene.create_node<Object>();
    ob->name = ustring(string_printf("par_obj_%d", i));
    const Transform t0 = transform_translate(make_float3(float(i), 0.0f, 0.0f));
    const Transform t1 = transform_translate(make_float3(float(i) + 1.0f, 0.0f, 0.0f));
    ob->set_tfm(t0);
    array<Transform> motion(2);
    motion[0] = t0;
    motion[1] = t1;
    ob->set_motion(motion);

    switch (i % 4) {
      case 0:
        ob->set_geometry(motion_mesh);
        break;
      case 1:
        ob->set_geometry(hair);
        break;
      case 2:
        ob->set_geometry(pc);
        break;
      default:
        ob->set_geometry(vol);
        break;
    }
  }

  Progress progress;
  for (int iter = 0; iter < 5; ++iter) {
    scene.object_manager->tag_update(&scene, ObjectManager::UPDATE_ALL);
    scene.object_manager->device_update(device.get(), &scene.dscene, &scene, progress);
    EXPECT_TRUE(scene.dscene.data.bvh.have_motion);
    EXPECT_TRUE(scene.dscene.data.bvh.have_curves);
    EXPECT_TRUE(scene.dscene.data.bvh.have_points);
    EXPECT_TRUE(scene.dscene.data.bvh.have_volumes);
    EXPECT_EQ(scene.dscene.objects.size(), size_t(kNumObjects));
  }

  /* Exercise ObjectManager::update_interactive_motion across 128 moving objects. */
  scene.object_manager->tag_update(&scene, ObjectManager::UPDATE_NONE);
  /* Clear update_flags via a clean device_update_flags call, then move objects. */
  scene.object_manager->device_update_flags(device.get(), &scene.dscene, &scene, progress, false);
  scene.object_manager->device_update_flags(device.get(), &scene.dscene, &scene, progress, true);
  EXPECT_FALSE(scene.object_manager->need_update());
  for (int i = 0; i < kNumObjects; ++i) {
    Object *ob = scene.objects[i];
    array<Transform> motion(2);
    motion[0] = transform_translate(make_float3(float(i) - 1.0f, 0.0f, 0.0f));
    motion[1] = transform_translate(make_float3(float(i) + 2.0f, 0.0f, 0.0f));
    ob->set_motion(motion);
    ob->set_tfm(transform_translate(make_float3(float(i) + 0.5f, 0.0f, 0.0f)));
  }
  scene.object_manager->update_interactive_motion(&scene);
  EXPECT_TRUE(scene.object_manager->need_update());
}

TEST(ParallelDeviceUpdate, CameraDeviceUpdateVolumeIsDeterministic)
{
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = make_cpu_device(stats, profiler, /*threads=*/4);
  EXPECT_TRUE(device != nullptr);
  if (!device) {
    return;
  }

  SceneParams scene_params;
  scene_params.background = true;
  Scene scene(scene_params, device.get());

  scene.camera->set_camera_type(CAMERA_PERSPECTIVE);
  scene.camera->set_full_width(64);
  scene.camera->set_full_height(64);
  scene.camera->set_screen_size(64, 64);
  scene.camera->set_matrix(transform_identity());
  scene.camera->update(&scene);
  scene.camera->device_update(device.get(), &scene.dscene, &scene);

  Mesh *vol_mesh = scene.create_node<Mesh>();
  vol_mesh->has_volume = true;

  constexpr int kNumObjects = 128;
  for (int i = 0; i < kNumObjects; ++i) {
    Object *ob = scene.create_node<Object>();
    ob->set_geometry(vol_mesh);
    /* Place volume objects in every 32-object chunk overlapping the camera viewplane at origin. */
    if (i % 16 == 0) {
      ob->bounds = BoundBox(make_float3(-5.0f, -5.0f, -5.0f), make_float3(5.0f, 5.0f, 5.0f));
    }
    else {
      ob->bounds = BoundBox(
          make_float3(100.0f + float(i), 100.0f, 100.0f),
          make_float3(101.0f + float(i), 101.0f, 101.0f));
    }
  }

  scene.dscene.data.integrator.use_volumes = true;
  for (int iter = 0; iter < 10; ++iter) {
    scene.camera->need_flags_update = true;
    scene.camera->device_update_volume(device.get(), &scene.dscene, &scene);
    EXPECT_EQ(scene.dscene.data.cam.is_inside_volume, 1);
  }

  /* Move all volume bounds far away from the camera and verify outside-volume detection. */
  for (Object *ob : scene.objects) {
    ob->bounds = BoundBox(make_float3(500.0f, 500.0f, 500.0f), make_float3(501.0f, 501.0f, 501.0f));
  }
  scene.camera->need_flags_update = true;
  scene.camera->device_update_volume(device.get(), &scene.dscene, &scene);
  EXPECT_EQ(scene.dscene.data.cam.is_inside_volume, 0);
}

TEST(ParallelDeviceUpdate, GeometryManagerParallelBVHAndInteractiveMotionAreDeterministic)
{
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = make_cpu_device(stats, profiler, /*threads=*/4);
  EXPECT_TRUE(device != nullptr);
  if (!device) {
    return;
  }

  SceneParams scene_params;
  scene_params.background = true;
  scene_params.bvh_type = BVH_TYPE_DYNAMIC;
  Scene scene(scene_params, device.get());

  array<Node *> default_shaders(1);
  default_shaders[0] = scene.default_surface;

  /* Create 64 distinct dynamic meshes (each needs its own BLAS BVH build in parallel via
   * `bvh_task_pool_` during `GeometryManager::device_update`). */
  constexpr int kNumGeoms = 64;
  vector<Mesh *> meshes;
  meshes.reserve(kNumGeoms);
  for (int i = 0; i < kNumGeoms; ++i) {
    const float x = float(i) * 3.0f;
    Mesh *mesh = make_box_mesh(
        &scene,
        string_printf("par_mesh_%d", i).c_str(),
        make_float3(x, 0.0f, 0.0f),
        make_float3(x + 1.0f, 1.0f, 1.0f),
        default_shaders);
    mesh->transform_applied = false;
    meshes.push_back(mesh);

    Object *ob = scene.create_node<Object>();
    ob->name = ustring(string_printf("par_mesh_obj_%d", i));
    ob->set_geometry(mesh);
    ob->set_tfm(transform_identity());
  }

  Progress progress;
  scene.device_update(device.get(), progress);

  EXPECT_TRUE(scene.bvh != nullptr);
  for (int i = 0; i < kNumGeoms; ++i) {
    EXPECT_TRUE(meshes[i]->bvh != nullptr);
    EXPECT_TRUE(meshes[i]->bounds.valid());
  }

  /* Trigger a second parallel BVH update across all 64 geometries to stress `bvh_task_pool_`. */
  for (int i = 0; i < kNumGeoms; ++i) {
    meshes[i]->tag_modified();
  }
  scene.geometry_manager->tag_update(&scene, GeometryManager::GEOMETRY_MODIFIED);
  scene.geometry_manager->device_update(device.get(), &scene.dscene, &scene, progress);
  for (int i = 0; i < kNumGeoms; ++i) {
    EXPECT_TRUE(meshes[i]->bvh != nullptr);
  }

  /* Exercise GeometryManager::update_interactive_motion across 64 meshes with vertex motion. */
  for (int i = 0; i < kNumGeoms; ++i) {
    Mesh *mesh = meshes[i];
    mesh->set_motion_steps(3);
    Attribute *attr_P = mesh->attributes.find(ATTR_STD_POSITION);
    EXPECT_TRUE(attr_P != nullptr);
    if (attr_P) {
      attr_P->add_motion(mesh);
      packed_float3 *prev = attr_P->data_for_write<packed_float3>(1);
      const packed_float3 *center = attr_P->data<packed_float3>(0);
      for (size_t v = 0; v < attr_P->size; ++v) {
        prev[v] = packed_float3(float3(center[v]) + make_float3(0.0f, 0.25f, 0.0f));
      }
    }
  }
  EXPECT_FALSE(scene.geometry_manager->need_update());
  scene.geometry_manager->update_interactive_motion(&scene);
  EXPECT_TRUE(scene.geometry_manager->need_update());
}

CCL_NAMESPACE_END

#ifdef CYCLES_SCENE_DETERMINISM_STANDALONE_MAIN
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
    std::printf("cycles_scene_determinism_test: all tests passed\n");
    return 0;
  }
  std::printf("[  FAILED  ] %d assertion failures.\n", failures);
  return 1;
}
#endif
