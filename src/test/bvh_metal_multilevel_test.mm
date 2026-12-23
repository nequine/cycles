/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifndef CYCLES_BVH_METAL_MULTILEVEL_STANDALONE_MAIN
#  include <gtest/gtest.h>
#endif

#include <algorithm>
#include <chrono>
#include <mach/mach.h>

#include "bvh/bvh.h"
#ifdef WITH_EMBREE
#  include <embree4/rtcore_config.h>
#endif
#include "device/device.h"
#include "scene/attribute.h"
#include "scene/shader.h"
#include "scene/geometry.h"
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/instance_group.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "session/buffers.h"
#include "session/output_driver.h"
#include "session/session.h"
#include "util/log.h"
#include "util/progress.h"
#include "util/transform.h"

#ifdef WITH_METAL
#  import <Metal/Metal.h>
#  include "device/metal/bvh.h"
#  include "device/metal/device_impl.h"
#endif

#ifdef CYCLES_HAS_HYDRA_SESSION
#  include "hydra/render_delegate.h"
#  include "hydra/session.h"

#  include <pxr/base/gf/matrix4d.h>
#  include <pxr/base/gf/vec2f.h>
#  include <pxr/base/gf/vec3f.h>
#  include <pxr/base/vt/array.h>
#  include <pxr/imaging/hd/basisCurvesSchema.h>
#  include <pxr/imaging/hd/basisCurvesTopologySchema.h>
#  include <pxr/imaging/hd/instancedBySchema.h>
#  include <pxr/imaging/hd/instancerTopologySchema.h>
#  include <pxr/imaging/hd/legacyTaskFactory.h>
#  include <pxr/imaging/hd/legacyTaskSchema.h>
#  include <pxr/imaging/hd/materialBindingSchema.h>
#  include <pxr/imaging/hd/materialBindingsSchema.h>
#  include <pxr/imaging/hd/materialConnectionSchema.h>
#  include <pxr/imaging/hd/materialNetworkSchema.h>
#  include <pxr/imaging/hd/materialNodeParameterSchema.h>
#  include <pxr/imaging/hd/materialNodeSchema.h>
#  include <pxr/imaging/hd/materialSchema.h>
#  include <pxr/imaging/hd/meshSchema.h>
#  include <pxr/imaging/hd/meshTopologySchema.h>
#  include <pxr/imaging/hd/primvarSchema.h>
#  include <pxr/imaging/hd/primvarsSchema.h>
#  include <pxr/imaging/hd/renderIndex.h>
#  include <pxr/imaging/hd/retainedDataSource.h>
#  include <pxr/imaging/hd/retainedSceneIndex.h>
#  include <pxr/imaging/hd/rprimCollection.h>
#  include <pxr/imaging/hd/task.h>
#  include <pxr/imaging/hd/tokens.h>
#  include <pxr/imaging/hd/xformSchema.h>
#  include <pxr/imaging/pxOsd/tokens.h>
#endif

#ifdef CYCLES_BVH_METAL_MULTILEVEL_STANDALONE_MAIN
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
#  define EXPECT_LT(a, b) StandaloneAssertStream(!((a) < (b)), __FILE__, __LINE__, #a " < " #b)
#  define EXPECT_LE(a, b) StandaloneAssertStream(!((a) <= (b)), __FILE__, __LINE__, #a " <= " #b)
#  define EXPECT_GT(a, b) StandaloneAssertStream(!((a) > (b)), __FILE__, __LINE__, #a " > " #b)
#  define EXPECT_GE(a, b) StandaloneAssertStream(!((a) >= (b)), __FILE__, __LINE__, #a " >= " #b)
#  define EXPECT_NEAR(a, b, tol) \
    StandaloneAssertStream( \
        !(std::fabs(double(a) - double(b)) <= double(tol)), __FILE__, __LINE__, #a " ~= " #b)
#endif

CCL_NAMESPACE_BEGIN

#if defined(WITH_METAL) && defined(WITH_EMBREE)

namespace {

size_t get_process_rss_bytes()
{
  mach_task_basic_info info;
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &count) ==
      KERN_SUCCESS)
  {
    return size_t(info.resident_size);
  }
  return 0;
}

struct ImageMetrics {
  double rmse = 0.0;
  double max_diff = 0.0;
  size_t non_zero_pixels = 0;
  double max_c[4] = {0.0, 0.0, 0.0, 0.0};
  double max_abs_value = 0.0;
};

ImageMetrics compare_images(const std::vector<float> &a,
                            const std::vector<float> &b,
                            const int channels)
{
  ImageMetrics m;
  if (a.size() != b.size() || a.empty() || channels <= 0 || channels > 4) {
    m.rmse = 1e9;
    return m;
  }
  const size_t num_pixels = a.size() / 4u;
  double sq_sum = 0.0;
  for (size_t p = 0; p < num_pixels; ++p) {
    double mag = 0.0;
    for (int c = 0; c < channels; ++c) {
      const double va = double(a[p * 4u + size_t(c)]);
      const double vb = double(b[p * 4u + size_t(c)]);
      const double d = std::fabs(va - vb);
      sq_sum += d * d;
      if (d > m.max_diff) {
        m.max_diff = d;
      }
      m.max_c[c] = std::max(m.max_c[c], va);
      m.max_abs_value = std::max(m.max_abs_value, std::fabs(va));
      mag += std::fabs(va);
    }
    if (mag > 1e-4) {
      m.non_zero_pixels++;
    }
  }
  m.rmse = std::sqrt(sq_sum / double(num_pixels * size_t(channels)));
  return m;
}

class MemoryOutputDriver : public OutputDriver {
 public:
  MemoryOutputDriver(int width,
                     int height,
                     std::vector<float> &out_combined,
                     std::vector<float> *out_motion = nullptr)
      : width_(width), height_(height), combined_(out_combined), motion_(out_motion)
  {
    combined_.assign(size_t(width) * size_t(height) * 4u, 0.0f);
    if (motion_) {
      motion_->assign(size_t(width) * size_t(height) * 4u, 0.0f);
    }
  }

  void write_render_tile(const Tile &tile) override
  {
    copy_pass(tile, "combined", combined_);
    if (motion_) {
      copy_pass(tile, "motion", *motion_);
    }
  }

 private:
  void copy_pass(const Tile &tile, const char *name, std::vector<float> &dst_pixels)
  {
    std::vector<float> buf(size_t(tile.size.x) * size_t(tile.size.y) * 4u, 0.0f);
    if (!tile.get_pass_pixels(name, 4, buf.data())) {
      return;
    }
    for (int y = 0; y < tile.size.y; ++y) {
      const int dst_y = tile.offset.y + y;
      if (dst_y < 0 || dst_y >= height_) {
        continue;
      }
      for (int x = 0; x < tile.size.x; ++x) {
        const int dst_x = tile.offset.x + x;
        if (dst_x < 0 || dst_x >= width_) {
          continue;
        }
        const size_t src = (size_t(y) * size_t(tile.size.x) + size_t(x)) * 4u;
        const size_t dst = (size_t(dst_y) * size_t(width_) + size_t(dst_x)) * 4u;
        dst_pixels[dst + 0] = buf[src + 0];
        dst_pixels[dst + 1] = buf[src + 1];
        dst_pixels[dst + 2] = buf[src + 2];
        dst_pixels[dst + 3] = buf[src + 3];
      }
    }
  }

  int width_;
  int height_;
  std::vector<float> &combined_;
  std::vector<float> *motion_;
};

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char *name, const char *value) : name_(name)
  {
    const char *prev = std::getenv(name);
    if (prev) {
      had_prev_ = true;
      prev_ = prev;
    }
    if (value) {
      setenv(name, value, 1);
    }
    else {
      unsetenv(name);
    }
  }

  ~ScopedEnvVar()
  {
    if (had_prev_) {
      setenv(name_.c_str(), prev_.c_str(), 1);
    }
    else {
      unsetenv(name_.c_str());
    }
  }

 private:
  std::string name_;
  std::string prev_;
  bool had_prev_ = false;
};

SessionParams make_session_params(const DeviceType dev_type, const int samples = 16)
{
  SessionParams params;
  params.background = true;
  params.headless = true;
  params.use_auto_tile = false;
  params.samples = samples;
  params.threads = (dev_type == DEVICE_CPU) ? 1 : 0;

  vector<DeviceInfo> devices = Device::available_devices(DEVICE_MASK(dev_type));
  bool found = false;
  for (const DeviceInfo &info : devices) {
    if (info.type == dev_type && info.meets_driver_requirement) {
      if (dev_type == DEVICE_METAL && !info.use_hardware_raytracing) {
        continue;
      }
      params.device = info;
      params.denoise_device = info;
      found = true;
      break;
    }
  }
  EXPECT_TRUE(found);
  return params;
}

SceneParams make_scene_params(const BVHType bvh_type = BVH_TYPE_DYNAMIC)
{
  SceneParams sp;
  sp.background = true;
  sp.bvh_type = bvh_type;
  sp.bvh_layout = BVH_LAYOUT_AUTO;
  sp.shadingsystem = SHADINGSYSTEM_SVM;
  return sp;
}

Shader *make_diffuse_shader(Scene *scene,
                            const char *name,
                            const float3 color,
                            const char *attr_name = nullptr)
{
  Shader *sh = scene->create_node<Shader>();
  sh->name = ustring(name);
  unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
  DiffuseBsdfNode *bsdf = g->create_node<DiffuseBsdfNode>();
  if (attr_name != nullptr) {
    AttributeNode *attr = g->create_node<AttributeNode>();
    attr->set_attribute(ustring(attr_name));
    g->connect(attr->output("Color"), bsdf->input("Color"));
  }
  else {
    bsdf->set_color(color);
  }
  g->connect(bsdf->output("BSDF"), g->output()->input("Surface"));
  sh->set_graph(std::move(g));
  sh->tag_used(scene);
  sh->tag_update(scene);
  return sh;
}

Shader *make_transparent_mix_shader(Scene *scene,
                                    const char *name,
                                    const float3 diffuse_color,
                                    const float3 trans_color,
                                    const float trans_fac)
{
  Shader *sh = scene->create_node<Shader>();
  sh->name = ustring(name);
  unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
  DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
  diff->set_color(diffuse_color);
  TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
  trans->set_color(trans_color);
  MixClosureNode *mix = g->create_node<MixClosureNode>();
  mix->set_fac(trans_fac);
  g->connect(diff->output("BSDF"), mix->input("Closure1"));
  g->connect(trans->output("BSDF"), mix->input("Closure2"));
  g->connect(mix->output("Closure"), g->output()->input("Surface"));
  sh->set_graph(std::move(g));
  sh->tag_used(scene);
  sh->tag_update(scene);
  return sh;
}

Mesh *make_quad_mesh_node(Scene *scene, const char *name, const float half_size, Shader *shader)
{
  Mesh *mesh = scene->create_node<Mesh>();
  mesh->name = ustring(name);
  mesh->resize_mesh(4, 2);
  packed_float3 *verts = mesh->get_position_for_write();
  verts[0] = packed_float3(make_float3(-half_size, -half_size, 0.0f));
  verts[1] = packed_float3(make_float3(half_size, -half_size, 0.0f));
  verts[2] = packed_float3(make_float3(half_size, half_size, 0.0f));
  verts[3] = packed_float3(make_float3(-half_size, half_size, 0.0f));

  array<int> tris(6);
  tris[0] = 0;
  tris[1] = 1;
  tris[2] = 2;
  tris[3] = 0;
  tris[4] = 2;
  tris[5] = 3;
  mesh->set_triangles(tris);

  array<int> shaders(2);
  shaders[0] = 0;
  shaders[1] = 0;
  mesh->set_shader(shaders);

  array<bool> smooth(2);
  smooth[0] = false;
  smooth[1] = false;
  mesh->set_smooth(smooth);

  array<Node *> used(1);
  used[0] = shader;
  mesh->set_used_shaders(used);
  mesh->transform_applied = false;
  mesh->tag_update(scene, true);
  return mesh;
}

void setup_ortho_camera_and_lights(Scene *scene,
                                   const int width,
                                   const int height,
                                   const float half_extent,
                                   const bool add_two_linked_lights,
                                   const bool use_motion_blur,
                                   const bool add_motion_pass)
{
  Camera *cam = scene->camera;
  cam->set_full_width(width);
  cam->set_full_height(height);
  cam->set_camera_type(CAMERA_ORTHOGRAPHIC);
  cam->set_viewplane_left(-half_extent);
  cam->set_viewplane_right(half_extent);
  cam->set_viewplane_bottom(-half_extent);
  cam->set_viewplane_top(half_extent);
  cam->set_matrix(transform_translate(make_float3(0.0f, 0.0f, 10.0f)) *
                  transform_rotate(M_PI_F, make_float3(0.0f, 1.0f, 0.0f)));
  cam->set_nearclip(0.1f);
  cam->set_farclip(100.0f);
  cam->set_shuttertime(0.5f);
  cam->tag_modified();

  for (ShaderNode *node : scene->default_background->graph->nodes) {
    if (node->is_a(BackgroundNode::get_node_type())) {
      static_cast<BackgroundNode *>(node)->set_color(make_float3(0.0f, 0.0f, 0.0f));
    }
  }
  scene->background->set_shader(scene->default_background);
  scene->background->set_transparent(false);
  scene->background->tag_update(scene);

  auto add_point_light = [&](const char *name,
                             const float3 pos,
                             const float3 color,
                             const float strength,
                             const uint64_t light_membership,
                             const uint64_t shadow_membership) {
    Shader *sh = scene->create_node<Shader>();
    sh->name = ustring(name);
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    EmissionNode *em = g->create_node<EmissionNode>();
    em->set_color(color);
    em->set_strength(1.0f);
    g->connect(em->output("Emission"), g->output()->input("Surface"));
    sh->set_graph(std::move(g));
    sh->tag_used(scene);
    sh->tag_update(scene);

    PointLight *light = scene->create_node<PointLight>();
    light->name = ustring(name);
    light->set_strength(make_float3(strength, strength, strength));
    light->set_radius(0.2f);
    array<Node *> used(1);
    used[0] = sh;
    light->set_used_shaders(used);
    light->tag_update(scene);

    Object *ob = scene->create_node<Object>();
    ob->name = ustring(name);
    ob->set_geometry(light);
    ob->set_tfm(transform_translate(pos));
    ob->set_light_set_membership(light_membership);
    ob->set_shadow_set_membership(shadow_membership);
    ob->tag_update(scene);
  };

  if (add_two_linked_lights) {
    add_point_light("/Lights/WarmSet0",
                    make_float3(-2.0f, 1.8f, 6.0f),
                    make_float3(1.0f, 0.85f, 0.65f),
                    150.0f,
                    1ULL << 0,
                    1ULL << 0);
    add_point_light("/Lights/CoolSet1",
                    make_float3(2.0f, -1.8f, 6.0f),
                    make_float3(0.45f, 0.85f, 1.0f),
                    160.0f,
                    1ULL << 1,
                    1ULL << 1);
  }
  else {
    add_point_light("/Lights/Key",
                    make_float3(-1.5f, 1.5f, 7.0f),
                    make_float3(1.0f, 0.95f, 0.9f),
                    220.0f,
                    LIGHT_LINK_MASK_ALL,
                    LIGHT_LINK_MASK_ALL);
  }
  scene->light_manager->tag_update(scene, LightManager::UPDATE_ALL);

  Integrator *integrator = scene->integrator;
  integrator->set_seed(0);
  integrator->set_use_adaptive_sampling(false);
  integrator->set_use_denoise(false);
  integrator->set_max_bounce(3);
  integrator->set_max_diffuse_bounce(2);
  integrator->set_transparent_max_bounce(4);
  integrator->set_motion_blur(use_motion_blur);
  integrator->tag_update(scene, Integrator::UPDATE_ALL);

  Pass *combined = scene->create_node<Pass>();
  combined->set_type(PASS_COMBINED);
  combined->set_name(ustring("combined"));
  if (add_motion_pass) {
    Pass *motion = scene->create_node<Pass>();
    motion->set_type(PASS_MOTION);
    motion->set_name(ustring("motion"));
  }
}

void add_display_color_instance_attr(InstanceEntry &entry, const std::vector<float3> &colors)
{
  Attribute *attr = entry.attributes.add(
      ustring("displayColor"), TypeColor, ATTR_ELEMENT_INSTANCE_ARRAY);
  attr->resize(colors.size());
  float3 *dst = attr->data_for_write<float3>();
  for (size_t i = 0; i < colors.size(); ++i) {
    dst[i] = colors[i];
  }
}

void build_test1_scene(Scene *scene, const int width, const int height)
{
  setup_ortho_camera_and_lights(scene, width, height, 4.2f, true, false, false);

  Shader *mat_explicit_blue = make_diffuse_shader(
      scene, "/Mats/ExplicitBlue", make_float3(0.15f, 0.35f, 0.92f));
  Shader *mat_default_grey = make_diffuse_shader(
      scene, "/Mats/DefaultGrey", make_float3(0.35f, 0.35f, 0.35f));
  Shader *mat_weak_green = make_diffuse_shader(
      scene, "/Mats/WeakGreen", make_float3(0.15f, 0.85f, 0.25f));
  Shader *mat_strong_display = make_diffuse_shader(
      scene, "/Mats/StrongDisplayColor", make_float3(1.0f, 1.0f, 1.0f), "displayColor");
  Shader *mat_strong_trans = make_transparent_mix_shader(
      scene,
      "/Mats/StrongTransparentTint",
      make_float3(0.95f, 0.35f, 0.1f),
      make_float3(0.45f, 0.92f, 0.65f),
      0.7f);
  Shader *mat_blocker = make_diffuse_shader(
      scene, "/Mats/BlockerDark", make_float3(0.25f, 0.2f, 0.2f));

  Mesh *mesh_explicit = make_quad_mesh_node(scene, "/Mesh/Explicit", 0.42f, mat_explicit_blue);
  Mesh *mesh_implicit = make_quad_mesh_node(scene, "/Mesh/Implicit", 0.38f, mat_default_grey);
  Mesh *mesh_panel = make_quad_mesh_node(scene, "/Mesh/Panel", 0.85f, mat_blocker);

  Object *ob_explicit = scene->create_node<Object>();
  ob_explicit->name = ustring("/Obj/Explicit");
  ob_explicit->set_geometry(mesh_explicit);
  ob_explicit->attach_to_root = false;
  ob_explicit->has_explicit_material_binding = true;
  ob_explicit->tag_update(scene);

  Object *ob_implicit = scene->create_node<Object>();
  ob_implicit->name = ustring("/Obj/Implicit");
  ob_implicit->set_geometry(mesh_implicit);
  ob_implicit->attach_to_root = false;
  ob_implicit->has_explicit_material_binding = false;
  ob_implicit->tag_update(scene);

  Object *ob_panel = scene->create_node<Object>();
  ob_panel->name = ustring("/Obj/Panel");
  ob_panel->set_geometry(mesh_panel);
  ob_panel->attach_to_root = false;
  ob_panel->has_explicit_material_binding = true;
  ob_panel->tag_update(scene);

  /* Level 2 (leaf group): primvars, weak override, and adjacent sibling self-intersection pair. */
  InstanceGroup *leaf_group = scene->create_node<InstanceGroup>();
  leaf_group->name = ustring("/Groups/Leaf");
  {
    InstanceEntry e_explicit;
    e_explicit.child_type = InstanceEntry::CHILD_OBJECT;
    e_explicit.child = ob_explicit;
    e_explicit.transforms.resize(3);
    e_explicit.transforms[0] = transform_translate(make_float3(-0.92f, 0.35f, 0.0f));
    e_explicit.transforms[1] = transform_translate(make_float3(0.0f, 0.35f, 0.0f));
    e_explicit.transforms[2] = transform_translate(make_float3(0.92f, 0.35f, 0.0f));
    e_explicit.group_shader_override = mat_weak_green;
    e_explicit.shader_override_strength = 0;
    add_display_color_instance_attr(
        e_explicit,
        {make_float3(0.95f, 0.25f, 0.15f),
         make_float3(0.92f, 0.85f, 0.12f),
         make_float3(0.75f, 0.22f, 0.92f)});
    leaf_group->entries.push_back(std::move(e_explicit));

    InstanceEntry e_implicit;
    e_implicit.child_type = InstanceEntry::CHILD_OBJECT;
    e_implicit.child = ob_implicit;
    e_implicit.transforms.resize(2);
    e_implicit.transforms[0] = transform_translate(make_float3(-0.55f, -0.55f, 0.0f));
    e_implicit.transforms[1] = transform_translate(make_float3(0.55f, -0.55f, 0.0f));
    e_implicit.group_shader_override = mat_weak_green;
    e_implicit.shader_override_strength = 0;
    leaf_group->entries.push_back(std::move(e_implicit));

    /* Angled sibling quad behind center instance of the same prototype for bounce & self-isect. */
    InstanceEntry e_sibling;
    e_sibling.child_type = InstanceEntry::CHILD_OBJECT;
    e_sibling.child = ob_explicit;
    e_sibling.transforms.resize(1);
    e_sibling.transforms[0] = transform_translate(make_float3(0.0f, -0.15f, -0.45f)) *
                              transform_rotate(0.45f, make_float3(1.0f, 0.0f, 0.0f));
    leaf_group->entries.push_back(std::move(e_sibling));
  }

  /* Transparent occluder leaf group (overridden strongly by rootGroup to transparent mix). */
  InstanceGroup *trans_group = scene->create_node<InstanceGroup>();
  trans_group->name = ustring("/Groups/TransparentPanel");
  {
    InstanceEntry e_trans;
    e_trans.child_type = InstanceEntry::CHILD_OBJECT;
    e_trans.child = ob_panel;
    e_trans.transforms.resize(1);
    e_trans.transforms[0] = transform_identity();
    trans_group->entries.push_back(std::move(e_trans));
  }

  /* Blocker-shadow-linked occluder group (blocks light set 0 only). */
  InstanceGroup *blocker_group = scene->create_node<InstanceGroup>();
  blocker_group->name = ustring("/Groups/BlockerPanel");
  {
    InstanceEntry e_blk;
    e_blk.child_type = InstanceEntry::CHILD_OBJECT;
    e_blk.child = ob_panel;
    e_blk.transforms.resize(1);
    e_blk.transforms[0] = transform_scale(make_float3(1.2f, 0.7f, 1.0f));
    e_blk.has_blocker_shadow_set_override = true;
    e_blk.blocker_shadow_set = 0;
    blocker_group->entries.push_back(std::move(e_blk));
  }

  /* Level 1 (mid group): two branches with distinct receiver light sets. */
  InstanceGroup *mid_group = scene->create_node<InstanceGroup>();
  mid_group->name = ustring("/Groups/Mid");
  {
    InstanceEntry e_left;
    e_left.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e_left.child = leaf_group;
    e_left.transforms.resize(1);
    e_left.transforms[0] = transform_translate(make_float3(-1.75f, 0.0f, 0.0f));
    e_left.has_receiver_light_set_override = true;
    e_left.receiver_light_set = 0;
    mid_group->entries.push_back(std::move(e_left));

    InstanceEntry e_right;
    e_right.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e_right.child = leaf_group;
    e_right.transforms.resize(1);
    e_right.transforms[0] = transform_translate(make_float3(1.75f, 0.0f, 0.0f));
    e_right.has_receiver_light_set_override = true;
    e_right.receiver_light_set = 1;
    mid_group->entries.push_back(std::move(e_right));
  }

  /* Level 0 (root group): strong per-instance overrides (displayColor & transparent mix) +
   * shadow-linked blocker. */
  InstanceGroup *root_group = scene->create_node<InstanceGroup>();
  root_group->name = ustring("/Groups/Root");
  root_group->is_root_attached = true;
  {
    InstanceEntry e_mid;
    e_mid.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e_mid.child = mid_group;
    e_mid.transforms.resize(2);
    e_mid.transforms[0] = transform_translate(make_float3(0.0f, -1.65f, 0.0f));
    e_mid.transforms[1] = transform_translate(make_float3(0.0f, 1.65f, 0.0f));
    e_mid.shader_override_strength = 1;
    e_mid.instance_shader_overrides.resize(2);
    e_mid.instance_shader_overrides[0] = mat_strong_display;
    e_mid.instance_shader_overrides[1] = nullptr;
    root_group->entries.push_back(std::move(e_mid));

    /* Transparent overlay partially covering center instances and casting tinted shadows. */
    InstanceEntry e_trans_ov;
    e_trans_ov.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e_trans_ov.child = trans_group;
    e_trans_ov.transforms.resize(2);
    e_trans_ov.transforms[0] = transform_translate(make_float3(-1.35f, -1.1f, 2.2f));
    e_trans_ov.transforms[1] = transform_translate(make_float3(1.25f, 1.4f, 2.2f));
    e_trans_ov.group_shader_override = mat_strong_trans;
    e_trans_ov.shader_override_strength = 1;
    root_group->entries.push_back(std::move(e_trans_ov));

    /* Opaque shadow blocker placed between WarmSet0 (-2, 1.8, 6) and upper-left branch. */
    InstanceEntry e_blocker;
    e_blocker.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e_blocker.child = blocker_group;
    e_blocker.transforms.resize(1);
    e_blocker.transforms[0] = transform_translate(make_float3(-1.85f, 1.75f, 3.6f));
    e_blocker.has_blocker_shadow_set_override = true;
    e_blocker.blocker_shadow_set = 0;
    root_group->entries.push_back(std::move(e_blocker));
  }

  scene->object_manager->tag_update(scene, ObjectManager::UPDATE_ALL);
}

void build_test2_mixed_motion_scene(Scene *scene,
                                    const int width,
                                    const int height,
                                    const bool use_motion_blur,
                                    const bool add_motion_pass)
{
  setup_ortho_camera_and_lights(
      scene, width, height, 4.0f, false, use_motion_blur, add_motion_pass);

  Shader *mat_a = make_diffuse_shader(scene, "/Mats/MotionA", make_float3(0.9f, 0.35f, 0.2f));
  Shader *mat_b = make_diffuse_shader(scene, "/Mats/MotionB", make_float3(0.25f, 0.75f, 0.9f));

  Mesh *mesh_a = make_quad_mesh_node(scene, "/Mesh/MotionA", 0.55f, mat_a);
  Mesh *mesh_b = make_quad_mesh_node(scene, "/Mesh/MotionB", 0.45f, mat_b);

  Object *ob_a = scene->create_node<Object>();
  ob_a->name = ustring("/Obj/MotionA");
  ob_a->set_geometry(mesh_a);
  ob_a->attach_to_root = false;
  ob_a->has_explicit_material_binding = true;
  ob_a->tag_update(scene);

  Object *ob_b = scene->create_node<Object>();
  ob_b->name = ustring("/Obj/MotionB");
  ob_b->set_geometry(mesh_b);
  ob_b->attach_to_root = false;
  ob_b->has_explicit_material_binding = true;
  ob_b->tag_update(scene);

  /* Level 2 (leaf): MOVING with 3 motion steps. */
  InstanceGroup *leaf_group = scene->create_node<InstanceGroup>();
  leaf_group->name = ustring("/Groups/MotionLeaf");
  {
    InstanceEntry e_a;
    e_a.child_type = InstanceEntry::CHILD_OBJECT;
    e_a.child = ob_a;
    e_a.num_motion_steps = 3;
    e_a.transforms.resize(3);
    e_a.transforms[0] = transform_translate(make_float3(-0.32f, -0.18f, 0.0f));
    e_a.transforms[1] = transform_translate(make_float3(0.0f, 0.0f, 0.0f));
    e_a.transforms[2] = transform_translate(make_float3(0.32f, 0.18f, 0.0f));
    leaf_group->entries.push_back(std::move(e_a));

    InstanceEntry e_b;
    e_b.child_type = InstanceEntry::CHILD_OBJECT;
    e_b.child = ob_b;
    e_b.num_motion_steps = 3;
    e_b.transforms.resize(3);
    e_b.transforms[0] = transform_translate(make_float3(0.95f, 0.25f, 0.2f));
    e_b.transforms[1] = transform_translate(make_float3(0.95f, 0.0f, 0.2f));
    e_b.transforms[2] = transform_translate(make_float3(0.95f, -0.25f, 0.2f));
    leaf_group->entries.push_back(std::move(e_b));
  }

  /* Level 1 (mid): STATIC (1 step). */
  InstanceGroup *mid_group = scene->create_node<InstanceGroup>();
  mid_group->name = ustring("/Groups/StaticMid");
  {
    InstanceEntry e_leaf;
    e_leaf.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e_leaf.child = leaf_group;
    e_leaf.num_motion_steps = 1;
    e_leaf.transforms.resize(2);
    e_leaf.transforms[0] = transform_translate(make_float3(-1.35f, 0.0f, 0.0f));
    e_leaf.transforms[1] = transform_translate(make_float3(1.15f, 0.0f, 0.0f));
    mid_group->entries.push_back(std::move(e_leaf));
  }

  /* Level 0 (root): MOVING with 3 motion steps. */
  InstanceGroup *root_group = scene->create_node<InstanceGroup>();
  root_group->name = ustring("/Groups/MovingRoot");
  root_group->is_root_attached = true;
  {
    InstanceEntry e_mid;
    e_mid.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e_mid.child = mid_group;
    e_mid.num_motion_steps = 3;
    e_mid.transforms.resize(6);
    /* Instance 0 moving right/up. */
    e_mid.transforms[0] = transform_translate(make_float3(-0.35f, -1.65f, 0.0f));
    e_mid.transforms[1] = transform_translate(make_float3(0.0f, -1.45f, 0.0f));
    e_mid.transforms[2] = transform_translate(make_float3(0.35f, -1.25f, 0.0f));
    /* Instance 1 moving left/down. */
    e_mid.transforms[3] = transform_translate(make_float3(0.30f, 1.55f, 0.0f));
    e_mid.transforms[4] = transform_translate(make_float3(0.0f, 1.40f, 0.0f));
    e_mid.transforms[5] = transform_translate(make_float3(-0.30f, 1.25f, 0.0f));
    root_group->entries.push_back(std::move(e_mid));
  }

  scene->object_manager->tag_update(scene, ObjectManager::UPDATE_ALL);
}

struct RenderResult {
  std::vector<float> combined;
  std::vector<float> motion;
  uint64_t kernel_features = 0;
  int max_depth = 0;
  size_t instance_entries = 0;
  size_t instance_motion = 0;
  bool used_metalrt = false;
  bool has_error = false;
};

template<typename BuildFn>
RenderResult render_with_device(const DeviceType dev_type,
                                const int width,
                                const int height,
                                const int samples,
                                const bool capture_motion,
                                BuildFn &&build_fn)
{
  RenderResult res;
  SessionParams sp = make_session_params(dev_type, samples);
  SceneParams scp = make_scene_params(BVH_TYPE_DYNAMIC);
  unique_ptr<Session> session = make_unique<Session>(sp, scp);
  Scene *scene = session->scene.get();

  build_fn(scene, width, height);

  session->set_output_driver(make_unique<MemoryOutputDriver>(
      width, height, res.combined, capture_motion ? &res.motion : nullptr));

  BufferParams bp;
  bp.width = width;
  bp.height = height;
  bp.full_width = width;
  bp.full_height = height;

  session->reset(sp, bp);
  session->start();
  session->wait();

  res.kernel_features = scene->dscene.data.kernel_features;
  res.max_depth = scene->dscene.data.bvh.max_instance_depth;
  res.instance_entries = scene->dscene.instance_entries.size();
  res.instance_motion = scene->dscene.instance_motion.size();
  if (dev_type == DEVICE_METAL) {
    const MetalDevice *mdev = static_cast<const MetalDevice *>(session->device.get());
    res.used_metalrt = (mdev != nullptr && mdev->use_metalrt);
    res.has_error = (mdev != nullptr && mdev->has_error);
  }
  else {
    res.has_error = session->device->have_error();
  }
  return res;
}

InstanceGroup *find_group_by_name(Scene *scene, const char *name)
{
  const ustring target(name);
  for (InstanceGroup *g : scene->instance_groups) {
    if (g && g->name == target) {
      return g;
    }
  }
  return nullptr;
}

bool delayed_free_list_contains(MetalDevice *mdev, const void *resource)
{
  std::lock_guard<std::recursive_mutex> lock(mdev->metal_mem_map_mutex);
  for (id<MTLResource> r : mdev->delayed_free_list) {
    if ((__bridge const void *)r == resource) {
      return true;
    }
  }
  return false;
}

id<MTLComputePipelineState> compile_ias_probe_pso(id<MTLDevice> dev)
{
  static const char *kProbeMSL = R"(
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace metal::raytracing;

kernel void trace_ias_probe(
    acceleration_structure<instancing> accel [[buffer(0)]],
    device const float4 *ray_od [[buffer(1)]],
    device float *out_hit_t [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
  if (tid != 0) {
    return;
  }
  ray r;
  r.origin = ray_od[0].xyz;
  r.direction = ray_od[1].xyz;
  r.min_distance = 0.0f;
  r.max_distance = 100.0f;
  intersector<triangle_data, instancing, max_levels<5>> isect;
  isect.force_opacity(forced_opacity::opaque);
  auto res = isect.intersect(r, accel);
  out_hit_t[0] = (res.type == intersection_type::triangle) ? res.distance : -1.0f;
}
)";
  NSError *err = nil;
  NSString *src = [NSString stringWithUTF8String:kProbeMSL];
  id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
  if (!lib || err) {
    std::cerr << "Failed to compile IAS probe MSL: "
              << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
    if (lib) {
      [lib release];
    }
    return nil;
  }
  id<MTLFunction> fn = [lib newFunctionWithName:@"trace_ias_probe"];
  if (!fn) {
    [lib release];
    return nil;
  }
  id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
  [fn release];
  [lib release];
  if (!pso || err) {
    std::cerr << "Failed to create IAS probe PSO: "
              << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
    if (pso) {
      [pso release];
    }
    return nil;
  }
  return pso;
}

id<MTLCommandBuffer> enqueue_delayed_ias_probe(id<MTLCommandQueue> queue,
                                               id<MTLComputePipelineState> pso,
                                               id<MTLSharedEvent> event,
                                               const uint64_t wait_value,
                                               id<MTLAccelerationStructure> root_ias,
                                               id<MTLAccelerationStructure> child_ias,
                                               id<MTLAccelerationStructure> leaf_blas,
                                               const float3 origin,
                                               const float3 dir,
                                               id<MTLBuffer> out_hit_buf)
{
  id<MTLCommandBuffer> cmd = [[queue commandBuffer] retain];
  [cmd encodeWaitForEvent:event value:wait_value];
  id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
  [enc setComputePipelineState:pso];
  [enc setAccelerationStructure:root_ias atBufferIndex:0];
  const float ray_od[8] = {
      origin.x, origin.y, origin.z, 0.0f, dir.x, dir.y, dir.z, 0.0f};
  [enc setBytes:ray_od length:sizeof(ray_od) atIndex:1];
  [enc setBuffer:out_hit_buf offset:0 atIndex:2];
  [enc useResource:root_ias usage:MTLResourceUsageRead];
  if (child_ias) {
    [enc useResource:child_ias usage:MTLResourceUsageRead];
  }
  if (leaf_blas) {
    [enc useResource:leaf_blas usage:MTLResourceUsageRead];
  }
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [enc endEncoding];
  [cmd commit];
  return cmd;
}

#ifdef CYCLES_HAS_HYDRA_SESSION

using namespace PXR_NS;

class TestSyncTask : public HdTask {
 public:
  TestSyncTask(HdSceneDelegate * /*delegate*/, const SdfPath &id)
      : HdTask(id), tags_({HdRenderTagTokens->geometry, HdRenderTagTokens->render})
  {
  }
  void Sync(HdSceneDelegate * /*delegate*/,
            HdTaskContext * /*ctx*/,
            HdDirtyBits * /*dirtyBits*/) override
  {
  }
  void Prepare(HdTaskContext * /*ctx*/, HdRenderIndex * /*ri*/) override {}
  void Execute(HdTaskContext * /*ctx*/) override {}
  const TfTokenVector &GetRenderTags() const override
  {
    return tags_;
  }

 private:
  TfTokenVector tags_;
};

HdContainerDataSourceHandle make_diffuse_material_ds(const GfVec3f &color,
                                                     const char *attr_name = nullptr)
{
  std::vector<TfToken> node_names;
  std::vector<HdDataSourceBaseHandle> node_vals;
  std::vector<TfToken> bsdf_pnames;
  std::vector<HdDataSourceBaseHandle> bsdf_pvals;
  std::vector<TfToken> bsdf_cnames;
  std::vector<HdDataSourceBaseHandle> bsdf_cvals;

  if (attr_name) {
    node_names.push_back(TfToken("attr"));
    const TfToken apn[] = {TfToken("attribute")};
    const HdDataSourceBaseHandle apv[] = {
        HdMaterialNodeParameterSchema::Builder()
            .SetValue(HdRetainedTypedSampledDataSource<std::string>::New(std::string(attr_name)))
            .Build()};
    node_vals.push_back(
        HdMaterialNodeSchema::Builder()
            .SetNodeIdentifier(
                HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("cycles_attribute")))
            .SetParameters(HdMaterialNodeParameterContainerSchema::BuildRetained(1, apn, apv))
            .Build());

    bsdf_cnames.push_back(TfToken("Color"));
    const HdDataSourceBaseHandle elems[] = {
        HdMaterialConnectionSchema::Builder()
            .SetUpstreamNodePath(HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("attr")))
            .SetUpstreamNodeOutputName(
                HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("Color")))
            .Build()};
    bsdf_cvals.push_back(HdRetainedSmallVectorDataSource::New(1, elems));
  }
  else {
    bsdf_pnames.push_back(TfToken("Color"));
    bsdf_pvals.push_back(
        HdMaterialNodeParameterSchema::Builder()
            .SetValue(HdRetainedTypedSampledDataSource<GfVec3f>::New(color))
            .Build());
  }

  node_names.push_back(TfToken("bsdf"));
  node_vals.push_back(
      HdMaterialNodeSchema::Builder()
          .SetNodeIdentifier(
              HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("cycles_diffuse_bsdf")))
          .SetParameters(HdMaterialNodeParameterContainerSchema::BuildRetained(
              bsdf_pnames.size(), bsdf_pnames.data(), bsdf_pvals.data()))
          .SetInputConnections(HdMaterialConnectionVectorContainerSchema::BuildRetained(
              bsdf_cnames.size(), bsdf_cnames.data(), bsdf_cvals.data()))
          .Build());

  const TfToken term_names[] = {HdMaterialTerminalTokens->surface};
  const HdDataSourceBaseHandle term_vals[] = {
      HdMaterialConnectionSchema::Builder()
          .SetUpstreamNodePath(HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("bsdf")))
          .SetUpstreamNodeOutputName(
              HdRetainedTypedSampledDataSource<TfToken>::New(TfToken("BSDF")))
          .Build()};

  HdContainerDataSourceHandle network =
      HdMaterialNetworkSchema::Builder()
          .SetNodes(HdMaterialNodeContainerSchema::BuildRetained(
              node_names.size(), node_names.data(), node_vals.data()))
          .SetTerminals(
              HdMaterialConnectionContainerSchema::BuildRetained(1, term_names, term_vals))
          .Build();

  const TfToken ctx_names[] = {TfToken("cycles")};
  const HdDataSourceBaseHandle ctx_vals[] = {network};
  return HdRetainedContainerDataSource::New(
      HdMaterialSchema::GetSchemaToken(),
      HdMaterialSchema::BuildRetained(1, ctx_names, ctx_vals));
}

HdContainerDataSourceHandle make_material_bindings_ds(const SdfPath &mat_path)
{
  const TfToken purpose = HdMaterialBindingsSchemaTokens->allPurpose;
  HdDataSourceBaseHandle binding = HdMaterialBindingSchema::Builder()
                                       .SetPath(HdRetainedTypedSampledDataSource<SdfPath>::New(
                                           mat_path))
                                       .Build();
  return HdMaterialBindingsSchema::BuildRetained(1, &purpose, &binding);
}

HdContainerDataSourceHandle make_material_overrides_leaf_ds(const bool has_explicit)
{
  return HdRetainedContainerDataSource::New(
      TfToken("hasExplicitBinding"),
      HdRetainedTypedSampledDataSource<bool>::New(has_explicit));
}

HdContainerDataSourceHandle make_quad_mesh_ds(const SdfPath &mat_path,
                                              const bool has_explicit,
                                              const SdfPath &instancer_path,
                                              const float half_size = 0.45f)
{
  const VtIntArray counts = {4};
  const VtIntArray indices = {0, 1, 2, 3};
  const VtVec3fArray points = {
      GfVec3f(-half_size, -half_size, 0.0f),
      GfVec3f(half_size, -half_size, 0.0f),
      GfVec3f(half_size, half_size, 0.0f),
      GfVec3f(-half_size, half_size, 0.0f),
  };
  const TfToken pv_names[] = {HdTokens->points};
  const HdDataSourceBaseHandle pv_vals[] = {
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(points))
          .SetInterpolation(
              HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarSchemaTokens->vertex))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->point))
          .Build()};

  std::vector<TfToken> names = {
      HdMeshSchema::GetSchemaToken(),
      HdPrimvarsSchema::GetSchemaToken(),
      HdXformSchema::GetSchemaToken(),
      TfToken("cycles:materialOverrides"),
      HdInstancedBySchema::GetSchemaToken(),
  };
  std::vector<HdDataSourceBaseHandle> vals = {
      HdMeshSchema::Builder()
          .SetTopology(
              HdMeshTopologySchema::Builder()
                  .SetFaceVertexCounts(HdRetainedTypedSampledDataSource<VtIntArray>::New(counts))
                  .SetFaceVertexIndices(HdRetainedTypedSampledDataSource<VtIntArray>::New(indices))
                  .SetOrientation(
                      HdRetainedTypedSampledDataSource<TfToken>::New(HdTokens->rightHanded))
                  .Build())
          .SetSubdivisionScheme(
              HdRetainedTypedSampledDataSource<TfToken>::New(PxOsdOpenSubdivTokens->none))
          .Build(),
      HdPrimvarsSchema::BuildRetained(1, pv_names, pv_vals),
      HdXformSchema::Builder()
          .SetMatrix(HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))
          .Build(),
      make_material_overrides_leaf_ds(has_explicit),
      HdInstancedBySchema::Builder()
          .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
              VtArray<SdfPath>{instancer_path}))
          .Build(),
  };
  if (!mat_path.IsEmpty()) {
    names.push_back(HdMaterialBindingsSchema::GetSchemaToken());
    vals.push_back(make_material_bindings_ds(mat_path));
  }
  return HdRetainedContainerDataSource::New(names.size(), names.data(), vals.data());
}

HdContainerDataSourceHandle make_curves_ds(const SdfPath &mat_path,
                                           const bool has_explicit,
                                           const SdfPath &instancer_path)
{
  const VtIntArray counts = {2};
  const VtVec3fArray points = {GfVec3f(-0.35f, -0.35f, 0.0f), GfVec3f(0.35f, 0.35f, 0.0f)};
  const VtFloatArray widths = {0.24f};
  const TfToken pv_names[] = {HdTokens->points, HdTokens->widths};
  const HdDataSourceBaseHandle pv_vals[] = {
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(points))
          .SetInterpolation(
              HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarSchemaTokens->vertex))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->point))
          .Build(),
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtFloatArray>::New(widths))
          .SetInterpolation(
              HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarSchemaTokens->constant))
          .Build(),
  };
  const TfToken names[] = {
      HdBasisCurvesSchema::GetSchemaToken(),
      HdPrimvarsSchema::GetSchemaToken(),
      HdXformSchema::GetSchemaToken(),
      HdMaterialBindingsSchema::GetSchemaToken(),
      TfToken("cycles:materialOverrides"),
      HdInstancedBySchema::GetSchemaToken(),
  };
  const HdDataSourceBaseHandle vals[] = {
      HdBasisCurvesSchema::Builder()
          .SetTopology(
              HdBasisCurvesTopologySchema::Builder()
                  .SetCurveVertexCounts(HdRetainedTypedSampledDataSource<VtIntArray>::New(counts))
                  .SetType(HdRetainedTypedSampledDataSource<TfToken>::New(HdTokens->linear))
                  .SetBasis(HdRetainedTypedSampledDataSource<TfToken>::New(HdTokens->bezier))
                  .SetWrap(HdRetainedTypedSampledDataSource<TfToken>::New(HdTokens->nonperiodic))
                  .Build())
          .Build(),
      HdPrimvarsSchema::BuildRetained(2, pv_names, pv_vals),
      HdXformSchema::Builder()
          .SetMatrix(HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))
          .Build(),
      make_material_bindings_ds(mat_path),
      make_material_overrides_leaf_ds(has_explicit),
      HdInstancedBySchema::Builder()
          .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
              VtArray<SdfPath>{instancer_path}))
          .Build(),
  };
  return HdRetainedContainerDataSource::New(6, names, vals);
}

HdContainerDataSourceHandle make_points_ds(const SdfPath &mat_path,
                                           const bool has_explicit,
                                           const SdfPath &instancer_path)
{
  const VtVec3fArray points = {GfVec3f(0.0f, 0.0f, 0.0f)};
  const VtFloatArray widths = {0.6f};
  const TfToken pv_names[] = {HdTokens->points, HdTokens->widths};
  const HdDataSourceBaseHandle pv_vals[] = {
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(points))
          .SetInterpolation(
              HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarSchemaTokens->vertex))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->point))
          .Build(),
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtFloatArray>::New(widths))
          .SetInterpolation(
              HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarSchemaTokens->constant))
          .Build(),
  };
  const TfToken names[] = {
      HdPrimvarsSchema::GetSchemaToken(),
      HdXformSchema::GetSchemaToken(),
      HdMaterialBindingsSchema::GetSchemaToken(),
      TfToken("cycles:materialOverrides"),
      HdInstancedBySchema::GetSchemaToken(),
  };
  const HdDataSourceBaseHandle vals[] = {
      HdPrimvarsSchema::BuildRetained(2, pv_names, pv_vals),
      HdXformSchema::Builder()
          .SetMatrix(HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))
          .Build(),
      make_material_bindings_ds(mat_path),
      make_material_overrides_leaf_ds(has_explicit),
      HdInstancedBySchema::Builder()
          .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
              VtArray<SdfPath>{instancer_path}))
          .Build(),
  };
  return HdRetainedContainerDataSource::New(5, names, vals);
}

HdContainerDataSourceHandle make_instancer_ds(const VtArray<SdfPath> &prototypes,
                                              const std::vector<VtIntArray> &proto_indices,
                                              const VtVec3fArray &translations,
                                              const SdfPath &parent_instancer = SdfPath())
{
  std::vector<HdDataSourceBaseHandle> proto_idx_ds;
  proto_idx_ds.reserve(proto_indices.size());
  for (const VtIntArray &arr : proto_indices) {
    proto_idx_ds.push_back(HdRetainedTypedSampledDataSource<VtIntArray>::New(arr));
  }
  const TfToken pv_names[] = {HdInstancerTokens->instanceTranslations};
  const HdDataSourceBaseHandle pv_vals[] = {
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(translations))
          .SetInterpolation(
              HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarSchemaTokens->instance))
          .Build()};
  std::vector<TfToken> names = {
      HdInstancerTopologySchema::GetSchemaToken(),
      HdPrimvarsSchema::GetSchemaToken(),
      HdXformSchema::GetSchemaToken(),
  };
  std::vector<HdDataSourceBaseHandle> vals = {
      HdInstancerTopologySchema::Builder()
          .SetPrototypes(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(prototypes))
          .SetInstanceIndices(
              HdRetainedSmallVectorDataSource::New(proto_idx_ds.size(), proto_idx_ds.data()))
          .Build(),
      HdPrimvarsSchema::BuildRetained(1, pv_names, pv_vals),
      HdXformSchema::Builder()
          .SetMatrix(HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))
          .Build(),
  };
  if (!parent_instancer.IsEmpty()) {
    names.push_back(HdInstancedBySchema::GetSchemaToken());
    vals.push_back(HdInstancedBySchema::Builder()
                       .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(
                           VtArray<SdfPath>{parent_instancer}))
                       .Build());
  }
  return HdRetainedContainerDataSource::New(names.size(), names.data(), vals.data());
}

struct HydraRenderOut {
  std::vector<float> pixels;
  size_t mesh_root = 0;
  size_t mesh_leaf = 0;
  size_t hair_root = 0;
  size_t hair_leaf = 0;
  size_t points_root = 0;
  size_t points_leaf = 0;
  size_t instance_groups = 0;
  uint64_t kernel_features = 0;
  double sync_ms = 0.0;
  double first_render_ms = 0.0;
  double steady_render_ms = 0.0;
  double live_rss_delta_mb = 0.0;
  bool used_metalrt = false;
  bool has_error = false;
};

HydraRenderOut render_hydra_mixed_scene(const char *device_name,
                                        const bool enable_multilevel = true,
                                        const int grid_side = 0)
{
  using Clock = std::chrono::steady_clock;
  ScopedEnvVar env("HD_CYCLES_MULTILEVEL_INSTANCES", enable_multilevel ? "1" : "0");
  HydraRenderOut out;
  const size_t rss_before = get_process_rss_bytes();
  const auto t_sync0 = Clock::now();

  HdRenderSettingsMap settings;
  settings[HdCycles::HdCyclesRenderSettingsTokens->device] = VtValue(std::string(device_name));
  settings[HdCycles::HdCyclesRenderSettingsTokens->threads] = VtValue(
      std::string(device_name) == "CPU" ? 1 : 0);
  auto delegate = std::make_unique<HdCycles::HdCyclesDelegate>(settings);
  auto *hd_session = static_cast<HdCycles::HdCyclesSession *>(delegate->GetRenderParam());
  hd_session->session->params.background = true;
  hd_session->session->params.headless = true;
  hd_session->session->scene->params.background = true;

  std::unique_ptr<HdRenderIndex> render_index(HdRenderIndex::New(delegate.get(), {}));
  HdRetainedSceneIndexRefPtr scene_index = HdRetainedSceneIndex::New();

  const HdRprimCollection collection(HdTokens->geometry, HdReprSelector(HdReprTokens->smoothHull));
  const SdfPath task_path("/_test/SyncTask");
  const TfTokenVector render_tags = {HdRenderTagTokens->geometry, HdRenderTagTokens->render};
  HdContainerDataSourceHandle task_ds =
      HdLegacyTaskSchema::Builder()
          .SetFactory(HdRetainedTypedSampledDataSource<HdLegacyTaskFactorySharedPtr>::New(
              HdMakeLegacyTaskFactory<TestSyncTask>()))
          .SetCollection(HdRetainedTypedSampledDataSource<HdRprimCollection>::New(collection))
          .SetRenderTags(HdRetainedTypedSampledDataSource<TfTokenVector>::New(render_tags))
          .Build();
  scene_index->AddPrims({{task_path,
                          HdPrimTypeTokens->task,
                          HdRetainedContainerDataSource::New(HdLegacyTaskSchema::GetSchemaToken(),
                                                             task_ds)}});
  render_index->InsertSceneIndex(scene_index, SdfPath::AbsoluteRootPath(), false);

  const SdfPath mat_mesh("/World/MatMesh");
  const SdfPath mat_hair("/World/MatHair");
  const SdfPath mat_points("/World/MatPoints");
  const SdfPath inst_root("/World/InstRoot");
  const SdfPath inst_mid("/World/InstMid");
  const SdfPath inst_leaf("/World/InstLeaf");
  const SdfPath proto_mesh("/World/ProtoMesh");
  const SdfPath proto_hair("/World/ProtoHair");
  const SdfPath proto_points("/World/ProtoPoints");

  if (grid_side <= 0) {
    const VtVec3fArray root_trans = {GfVec3f(0.0f, -1.6f, 0.0f), GfVec3f(0.0f, 1.6f, 0.0f)};
    const VtVec3fArray mid_trans = {GfVec3f(-1.45f, 0.0f, 0.0f), GfVec3f(1.45f, 0.0f, 0.0f)};
    const VtVec3fArray leaf_trans = {
        GfVec3f(-0.85f, 0.0f, 0.0f),
        GfVec3f(0.0f, 0.0f, 0.0f),
        GfVec3f(0.85f, 0.0f, 0.0f),
    };

    scene_index->AddPrims({
        {mat_mesh, HdPrimTypeTokens->material, make_diffuse_material_ds(GfVec3f(0.9f, 0.25f, 0.15f))},
        {mat_hair, HdPrimTypeTokens->material, make_diffuse_material_ds(GfVec3f(0.2f, 0.9f, 0.3f))},
        {mat_points,
         HdPrimTypeTokens->material,
         make_diffuse_material_ds(GfVec3f(0.25f, 0.4f, 0.95f))},
        {inst_root,
         HdPrimTypeTokens->instancer,
         make_instancer_ds({inst_mid}, {{0, 1}}, root_trans)},
        {inst_mid,
         HdPrimTypeTokens->instancer,
         make_instancer_ds({inst_leaf}, {{0, 1}}, mid_trans, inst_root)},
        {inst_leaf,
         HdPrimTypeTokens->instancer,
         make_instancer_ds({proto_mesh, proto_hair, proto_points},
                           {{0}, {1}, {2}},
                           leaf_trans,
                           inst_mid)},
        {proto_mesh, HdPrimTypeTokens->mesh, make_quad_mesh_ds(mat_mesh, true, inst_leaf)},
        {proto_hair, HdPrimTypeTokens->basisCurves, make_curves_ds(mat_hair, true, inst_leaf)},
        {proto_points, HdPrimTypeTokens->points, make_points_ds(mat_points, true, inst_leaf)},
    });
  }
  else {
    /* A/B benchmark scene (mesh-only nested grid_side x grid_side). */
    VtVec3fArray root_trans;
    VtIntArray root_indices;
    VtVec3fArray leaf_trans;
    VtIntArray leaf_indices;
    root_trans.reserve(size_t(grid_side));
    root_indices.reserve(size_t(grid_side));
    leaf_trans.reserve(size_t(grid_side));
    leaf_indices.reserve(size_t(grid_side));
    for (int i = 0; i < grid_side; ++i) {
      leaf_trans.push_back(GfVec3f(float(i) * 1.2f - 2.0f, 0.0f, 0.0f));
      leaf_indices.push_back(i);
      root_trans.push_back(GfVec3f(0.0f, float(i) * 1.4f - 2.0f, 0.0f));
      root_indices.push_back(i);
    }
    scene_index->AddPrims({
        {mat_mesh, HdPrimTypeTokens->material, make_diffuse_material_ds(GfVec3f(0.8f, 0.3f, 0.2f))},
        {inst_root,
         HdPrimTypeTokens->instancer,
         make_instancer_ds({inst_leaf}, {root_indices}, root_trans)},
        {inst_leaf,
         HdPrimTypeTokens->instancer,
         make_instancer_ds({proto_mesh}, {leaf_indices}, leaf_trans, inst_root)},
        {proto_mesh, HdPrimTypeTokens->mesh, make_quad_mesh_ds(mat_mesh, true, inst_leaf, 0.4f)},
    });
  }

  render_index->EnqueueCollectionToSync(collection);
  HdTaskContext ctx;
  HdTaskSharedPtrVector tasks;
  if (HdTaskSharedPtr const &task = render_index->GetTask(task_path)) {
    tasks.push_back(task);
  }
  render_index->SyncAll(&tasks, &ctx);
  delegate->CommitResources(&render_index->GetChangeTracker());

  Scene *scene = hd_session->session->scene.get();
  Session *session = hd_session->session;

  const int width = 64;
  const int height = 64;
  setup_ortho_camera_and_lights(scene, width, height, 4.2f, false, false, false);

  auto count_objs = [&](const SdfPath &p, size_t &root_cnt, size_t &leaf_cnt) {
    root_cnt = 0;
    leaf_cnt = 0;
    const ustring name(p.GetString());
    for (Object *ob : scene->objects) {
      if (ob && ob->name == name) {
        if (ob->attach_to_root) {
          root_cnt++;
        }
        else {
          leaf_cnt++;
        }
      }
    }
  };
  count_objs(proto_mesh, out.mesh_root, out.mesh_leaf);
  count_objs(proto_hair, out.hair_root, out.hair_leaf);
  count_objs(proto_points, out.points_root, out.points_leaf);
  out.instance_groups = scene->instance_groups.size();

  session->set_output_driver(make_unique<MemoryOutputDriver>(width, height, out.pixels));
  session->params.samples = (grid_side <= 0) ? 16 : 4;
  session->params.threads = (std::string(device_name) == "CPU") ? 1 : 0;
  session->params.headless = true;
  session->params.background = true;

  BufferParams bp;
  bp.width = width;
  bp.height = height;
  bp.full_width = width;
  bp.full_height = height;

  out.sync_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_sync0).count();
  const auto t_r0 = Clock::now();
  session->reset(session->params, bp);
  session->start();
  session->wait();
  out.first_render_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_r0).count();
  /* Sample live RSS before delegate/render_index/session teardown. */
  const size_t rss_live = get_process_rss_bytes();
  out.live_rss_delta_mb = double(int64_t(rss_live) - int64_t(rss_before)) / (1024.0 * 1024.0);

  if (grid_side > 0) {
    /* Measure a steady-state re-render without rebuilding the Hydra scene or BVH. */
    std::vector<float> steady_pixels;
    session->set_output_driver(make_unique<MemoryOutputDriver>(width, height, steady_pixels));
    const auto t_s0 = Clock::now();
    session->reset(session->params, bp);
    session->start();
    session->wait();
    out.steady_render_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_s0).count();
  }

  out.kernel_features = scene->dscene.data.kernel_features;
  if (std::string(device_name) == "METAL") {
    const MetalDevice *mdev = static_cast<const MetalDevice *>(session->device.get());
    out.used_metalrt = (mdev != nullptr && mdev->use_metalrt);
    out.has_error = (mdev != nullptr && mdev->has_error);
  }
  else {
    out.has_error = session->device->have_error();
  }
  return out;
}

#endif  // CYCLES_HAS_HYDRA_SESSION

}  // namespace

TEST(BVHMetalMultilevel, MatchesEmbreeOnNestedStaticPrimvarsOverridesAndShadowLinking)
{
  const int width = 64;
  const int height = 64;
  const int samples = 16;

  const RenderResult cpu = render_with_device(
      DEVICE_CPU, width, height, samples, false, build_test1_scene);
  const RenderResult metal = render_with_device(
      DEVICE_METAL, width, height, samples, false, build_test1_scene);

  EXPECT_FALSE(cpu.has_error);
  EXPECT_FALSE(metal.has_error);
  EXPECT_TRUE(metal.used_metalrt);
  EXPECT_TRUE((cpu.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING) != 0);
  EXPECT_TRUE((metal.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING) != 0);
  const int expected_cpu_depth =
#ifdef WITH_EMBREE
      std::min(3, int(RTC_MAX_INSTANCE_LEVEL_COUNT));
#else
      3;
#endif
  EXPECT_EQ(cpu.max_depth, expected_cpu_depth);
  EXPECT_EQ(metal.max_depth, 3);
  EXPECT_GT(metal.instance_entries, 0u);

  const ImageMetrics m = compare_images(metal.combined, cpu.combined, 3);
  std::cout << "MatchesEmbreeOnNestedStaticPrimvarsOverridesAndShadowLinking: RMSE=" << m.rmse
            << " maxDiff=" << m.max_diff << " nonZeroPixels=" << m.non_zero_pixels
            << " maxRGB=(" << m.max_c[0] << "," << m.max_c[1] << "," << m.max_c[2] << ")\n";

  EXPECT_GT(m.non_zero_pixels, 300u);
  EXPECT_GT(m.max_c[0], 0.05);
  EXPECT_GT(m.max_c[1], 0.05);
  EXPECT_GT(m.max_c[2], 0.05);
  EXPECT_LT(m.rmse, 1e-3);
}

TEST(BVHMetalMultilevel, MetalRTMatchesEmbreeOnMixedStaticAndMovingHierarchy)
{
  const int width = 64;
  const int height = 64;
  const int samples = 16;

  /* Sub-check A: real motion blur (Scene::MOTION_BLUR). */
  auto build_mblur = [](Scene *s, int w, int h) {
    build_test2_mixed_motion_scene(s, w, h, true, false);
  };
  const RenderResult cpu_mb = render_with_device(
      DEVICE_CPU, width, height, samples, false, build_mblur);
  const RenderResult metal_mb = render_with_device(
      DEVICE_METAL, width, height, samples, false, build_mblur);

  EXPECT_FALSE(cpu_mb.has_error);
  EXPECT_FALSE(metal_mb.has_error);
  EXPECT_TRUE(metal_mb.used_metalrt);
  EXPECT_EQ(metal_mb.max_depth, 3);
  EXPECT_GT(metal_mb.instance_motion, 0u);

  const ImageMetrics mb_m = compare_images(metal_mb.combined, cpu_mb.combined, 3);
  std::cout << "MetalRTMatchesEmbreeOnMixedStaticAndMovingHierarchy (MOTION_BLUR): RMSE="
            << mb_m.rmse << " maxDiff=" << mb_m.max_diff
            << " nonZeroPixels=" << mb_m.non_zero_pixels
            << " maxRGB=(" << mb_m.max_c[0] << "," << mb_m.max_c[1] << "," << mb_m.max_c[2]
            << ")\n";
  EXPECT_GT(mb_m.non_zero_pixels, 150u);
  EXPECT_GT(mb_m.max_c[0], 0.05);
  EXPECT_GT(mb_m.max_c[2], 0.05);
  EXPECT_LT(mb_m.rmse, 1e-3);

  /* Sub-check B: motion vector pass (Scene::MOTION_PASS / PASS_MOTION). */
  auto build_mpass = [](Scene *s, int w, int h) {
    build_test2_mixed_motion_scene(s, w, h, false, true);
  };
  const RenderResult cpu_mp = render_with_device(
      DEVICE_CPU, width, height, samples, true, build_mpass);
  const RenderResult metal_mp = render_with_device(
      DEVICE_METAL, width, height, samples, true, build_mpass);

  EXPECT_FALSE(cpu_mp.has_error);
  EXPECT_FALSE(metal_mp.has_error);
  EXPECT_TRUE(metal_mp.used_metalrt);
  EXPECT_EQ(metal_mp.max_depth, 3);
  EXPECT_GT(metal_mp.instance_motion, 0u);

  const ImageMetrics mp_color = compare_images(metal_mp.combined, cpu_mp.combined, 3);
  const ImageMetrics mp_motion = compare_images(metal_mp.motion, cpu_mp.motion, 4);
  std::cout << "MetalRTMatchesEmbreeOnMixedStaticAndMovingHierarchy (PASS_MOTION): colorRMSE="
            << mp_color.rmse << " motionRMSE=" << mp_motion.rmse
            << " motionMaxDiff=" << mp_motion.max_diff
            << " maxAbsMotion=" << mp_motion.max_abs_value
            << " motionNonZero=" << mp_motion.non_zero_pixels << "\n";
  EXPECT_GT(mp_color.non_zero_pixels, 150u);
  EXPECT_LT(mp_color.rmse, 1e-3);
  EXPECT_GT(mp_motion.non_zero_pixels, 150u);
  EXPECT_GT(mp_motion.max_abs_value, 0.5);
  EXPECT_LT(mp_motion.rmse, 1e-3);
}

TEST(BVHMetalMultilevel, PartialSubIASRefitRetainsOldIASUntilCommandBufferCompletes)
{
  const int width = 64;
  const int height = 64;
  const int samples = 8;

  auto build_two_level = [](Scene *scene, const float3 parent_offset, const float3 child_offset) {
    setup_ortho_camera_and_lights(scene, width, height, 4.0f, false, false, false);
    Shader *mat = make_diffuse_shader(scene, "/Mats/RefitMat", make_float3(0.85f, 0.45f, 0.2f));
    Mesh *mesh = make_quad_mesh_node(scene, "/Mesh/RefitQuad", 0.55f, mat);
    Object *ob = scene->create_node<Object>();
    ob->name = ustring("/Obj/RefitQuad");
    ob->set_geometry(mesh);
    ob->attach_to_root = false;
    ob->has_explicit_material_binding = true;
    ob->tag_update(scene);

    InstanceGroup *child = scene->create_node<InstanceGroup>();
    child->name = ustring("/Groups/RefitChild");
    {
      InstanceEntry e;
      e.child_type = InstanceEntry::CHILD_OBJECT;
      e.child = ob;
      e.transforms.resize(2);
      e.transforms[0] = transform_translate(make_float3(-0.9f, 0.0f, 0.0f) + child_offset);
      e.transforms[1] = transform_translate(make_float3(0.9f, 0.0f, 0.0f) + child_offset);
      child->entries.push_back(std::move(e));
    }

    InstanceGroup *parent = scene->create_node<InstanceGroup>();
    parent->name = ustring("/Groups/RefitParent");
    parent->is_root_attached = true;
    {
      InstanceEntry e;
      e.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
      e.child = child;
      e.transforms.resize(2);
      e.transforms[0] = transform_translate(make_float3(0.0f, -1.35f, 0.0f) + parent_offset);
      e.transforms[1] = transform_translate(make_float3(0.0f, 1.35f, 0.0f));
      parent->entries.push_back(std::move(e));
    }
    scene->object_manager->tag_update(scene, ObjectManager::UPDATE_ALL);
  };

  SessionParams sp = make_session_params(DEVICE_METAL, samples);
  SceneParams scp = make_scene_params(BVH_TYPE_DYNAMIC);
  unique_ptr<Session> session = make_unique<Session>(sp, scp);
  Scene *scene = session->scene.get();
  MetalDevice *mdev = static_cast<MetalDevice *>(session->device.get());
  EXPECT_NE(mdev, nullptr);
  if (mdev == nullptr) {
    return;
  }
  EXPECT_TRUE(mdev->use_metalrt);

  const float3 parent_shift_f2 = make_float3(1.1f, 0.3f, 0.0f);
  const float3 child_shift_f3 = make_float3(0.0f, -0.45f, 0.0f);
  build_two_level(scene, make_float3(0.0f, 0.0f, 0.0f), make_float3(0.0f, 0.0f, 0.0f));

  std::vector<float> frame1_pixels;
  session->set_output_driver(make_unique<MemoryOutputDriver>(width, height, frame1_pixels));

  BufferParams bp;
  bp.width = width;
  bp.height = height;
  bp.full_width = width;
  bp.full_height = height;

  /* Render frame 1. */
  session->reset(sp, bp);
  session->start();
  session->wait();
  EXPECT_FALSE(mdev->has_error);

  InstanceGroup *parent = find_group_by_name(scene, "/Groups/RefitParent");
  InstanceGroup *child = find_group_by_name(scene, "/Groups/RefitChild");
  EXPECT_NE(parent, nullptr);
  EXPECT_NE(child, nullptr);
  if (!parent || !child) {
    return;
  }

  Object *leaf_ob = nullptr;
  for (Object *ob : scene->objects) {
    if (ob && ob->name == ustring("/Obj/RefitQuad")) {
      leaf_ob = ob;
      break;
    }
  }
  EXPECT_NE(leaf_ob, nullptr);
  if (!leaf_ob || !leaf_ob->get_geometry() || !leaf_ob->get_geometry()->bvh) {
    return;
  }
  id<MTLAccelerationStructure> leaf_blas =
      static_cast<BVHMetal *>(leaf_ob->get_geometry()->bvh.get())->accel_struct;
  EXPECT_NE(leaf_blas, nil);

  BVH *child_bvh_ptr_f1 = child->bvh.get();
  id<MTLAccelerationStructure> child_ias_f1 = static_cast<BVHMetal *>(child_bvh_ptr_f1)->accel_struct;
  id<MTLAccelerationStructure> root_ias_f1 = static_cast<BVHMetal *>(scene->bvh.get())->accel_struct;
  const void *root_ias_f1_raw = (__bridge const void *)root_ias_f1;
  EXPECT_NE(child_ias_f1, nil);
  EXPECT_NE(root_ias_f1, nil);

  /* Create an independent command queue, shared event, and real MetalRT raytracing probe PSO so
   * an actual in-flight GPU raytracing command buffer traverses the replaced IAS while partial
   * refit runs on the CPU / general queue. */
  id<MTLCommandQueue> overlap_queue = [mdev->mtlDevice newCommandQueue];
  id<MTLSharedEvent> gate_event = [mdev->mtlDevice newSharedEvent];
  id<MTLComputePipelineState> probe_pso = compile_ias_probe_pso(mdev->mtlDevice);
  id<MTLBuffer> hit_buf_f2 = [mdev->mtlDevice newBufferWithLength:sizeof(float)
                                                          options:MTLResourceStorageModeShared];
  id<MTLBuffer> hit_buf_f3 = [mdev->mtlDevice newBufferWithLength:sizeof(float)
                                                          options:MTLResourceStorageModeShared];
  EXPECT_NE(overlap_queue, nil);
  EXPECT_NE(gate_event, nil);
  EXPECT_NE(probe_pso, nil);
  EXPECT_NE(hit_buf_f2, nil);
  EXPECT_NE(hit_buf_f3, nil);
  if (!overlap_queue || !gate_event || !probe_pso || !hit_buf_f2 || !hit_buf_f3) {
    [hit_buf_f3 release];
    [hit_buf_f2 release];
    [probe_pso release];
    [gate_event release];
    [overlap_queue release];
    return;
  }

#if defined(MAC_OS_VERSION_15_0)
  if (@available(macos 15.0, *)) {
    if (mdev->mtlResidencySet) {
      [overlap_queue addResidencySet:mdev->mtlResidencySet];
    }
  }
#endif

  /* Frame 2: parent-only transform mutation; child sub-IAS must NOT be rebuilt or refitted.
   * Ray (-0.9, -1.35, 2.0) -> (0, 0, -1) hits Frame 1 (parent[0], child[0]) at t=2.0 and misses
   * after parent_shift_f2 = (1.1, 0.3, 0.0) moves it to (0.2, -1.05, 0.0). */
  *static_cast<float *>([hit_buf_f2 contents]) = -999.0f;
  id<MTLCommandBuffer> cmd2 = enqueue_delayed_ias_probe(overlap_queue,
                                                        probe_pso,
                                                        gate_event,
                                                        1,
                                                        root_ias_f1,
                                                        child_ias_f1,
                                                        leaf_blas,
                                                        make_float3(-0.9f, -1.35f, 2.0f),
                                                        make_float3(0.0f, 0.0f, -1.0f),
                                                        hit_buf_f2);
  EXPECT_NE(cmd2.status, MTLCommandBufferStatusCompleted);
  EXPECT_NE(cmd2.status, MTLCommandBufferStatusError);

  parent->entries[0].transforms[0] = transform_translate(
      make_float3(0.0f, -1.35f, 0.0f) + parent_shift_f2);
  parent->update_flags = TRANSFORMS_MODIFIED;
  child->update_flags = INSTANCE_GROUP_UPDATE_NONE;
  scene->object_manager->tag_update(scene, ObjectManager::TRANSFORM_MODIFIED);

  Progress progress;
  scene->device_update(mdev, progress);

  BVH *child_bvh_ptr_f2 = child->bvh.get();
  id<MTLAccelerationStructure> child_ias_f2 = static_cast<BVHMetal *>(child_bvh_ptr_f2)->accel_struct;
  id<MTLAccelerationStructure> root_ias_f2 = static_cast<BVHMetal *>(scene->bvh.get())->accel_struct;
  const void *child_ias_f2_raw = (__bridge const void *)child_ias_f2;
  const void *root_ias_f2_raw = (__bridge const void *)root_ias_f2;
  EXPECT_EQ(child_bvh_ptr_f2, child_bvh_ptr_f1);
  EXPECT_EQ(child_ias_f2, child_ias_f1);
  EXPECT_NE(root_ias_f2_raw, root_ias_f1_raw);
  EXPECT_TRUE(delayed_free_list_contains(mdev, root_ias_f1_raw));
  EXPECT_NE(cmd2.status, MTLCommandBufferStatusCompleted);
  EXPECT_NE(cmd2.status, MTLCommandBufferStatusError);

  /* Release the GPU gate so cmd2 genuinely traverses root_ias_f1 after partial refit. */
  gate_event.signaledValue = 1;
  [cmd2 waitUntilCompleted];
  EXPECT_EQ(cmd2.status, MTLCommandBufferStatusCompleted);
  EXPECT_EQ(cmd2.error, nil);
  const float hit_t_f2 = *static_cast<const float *>([hit_buf_f2 contents]);
  EXPECT_NEAR(hit_t_f2, 2.0f, 0.05f);
  EXPECT_TRUE(delayed_free_list_contains(mdev, root_ias_f1_raw));
  [cmd2 release];

  /* Render frame 2 (flushes delayed_free_list after frame 2 command buffer completes). */
  std::vector<float> frame2_pixels;
  session->set_output_driver(make_unique<MemoryOutputDriver>(width, height, frame2_pixels));
  session->reset(sp, bp);
  session->start();
  session->wait();
  EXPECT_FALSE(mdev->has_error);
  EXPECT_FALSE(delayed_free_list_contains(mdev, root_ias_f1_raw));

  /* Compare frame 2 against CPU Embree reference. */
  const RenderResult cpu_f2 = render_with_device(
      DEVICE_CPU, width, height, samples, false, [&](Scene *s, int /*w*/, int /*h*/) {
        build_two_level(s, parent_shift_f2, make_float3(0.0f, 0.0f, 0.0f));
      });
  const ImageMetrics m_f2 = compare_images(frame2_pixels, cpu_f2.combined, 3);
  std::cout << "PartialSubIASRefitRetainsOldIASUntilCommandBufferCompletes (frame2): RMSE="
            << m_f2.rmse << " maxDiff=" << m_f2.max_diff
            << " nonZeroPixels=" << m_f2.non_zero_pixels
            << " overlapHitT=" << hit_t_f2 << "\n";
  EXPECT_GT(m_f2.non_zero_pixels, 150u);
  EXPECT_LT(m_f2.rmse, 1e-3);

  /* Frame 3: partial sub-IAS refit (mutate child transforms) retains old child IAS while an
   * actual raytracing command buffer traverses root_ias_f2 -> child_ias_f2.
   * Ray (0.2, -0.60, 2.0) -> (0, 0, -1) hits Frame 2 (Y in [-1.60, -0.50]) at t=2.0 and misses
   * after child_shift_f3 = (0.0, -0.45, 0.0) moves Y to [-2.05, -0.95]. */
  *static_cast<float *>([hit_buf_f3 contents]) = -999.0f;
  id<MTLCommandBuffer> cmd3 = enqueue_delayed_ias_probe(overlap_queue,
                                                        probe_pso,
                                                        gate_event,
                                                        2,
                                                        root_ias_f2,
                                                        child_ias_f2,
                                                        leaf_blas,
                                                        make_float3(0.2f, -0.60f, 2.0f),
                                                        make_float3(0.0f, 0.0f, -1.0f),
                                                        hit_buf_f3);
  EXPECT_NE(cmd3.status, MTLCommandBufferStatusCompleted);
  EXPECT_NE(cmd3.status, MTLCommandBufferStatusError);

  child->entries[0].transforms[0] = transform_translate(
      make_float3(-0.9f, 0.0f, 0.0f) + child_shift_f3);
  child->entries[0].transforms[1] = transform_translate(
      make_float3(0.9f, 0.0f, 0.0f) + child_shift_f3);
  child->update_flags = TRANSFORMS_MODIFIED;
  scene->object_manager->tag_update(scene, ObjectManager::TRANSFORM_MODIFIED);
  scene->device_update(mdev, progress);

  const void *child_ias_f3_raw =
      (__bridge const void *)static_cast<BVHMetal *>(child->bvh.get())->accel_struct;
  EXPECT_NE(child_ias_f3_raw, nullptr);
  EXPECT_NE(child_ias_f3_raw, child_ias_f2_raw);
  EXPECT_TRUE(delayed_free_list_contains(mdev, child_ias_f2_raw));
  EXPECT_NE(cmd3.status, MTLCommandBufferStatusCompleted);
  EXPECT_NE(cmd3.status, MTLCommandBufferStatusError);

  gate_event.signaledValue = 2;
  [cmd3 waitUntilCompleted];
  EXPECT_EQ(cmd3.status, MTLCommandBufferStatusCompleted);
  EXPECT_EQ(cmd3.error, nil);
  const float hit_t_f3 = *static_cast<const float *>([hit_buf_f3 contents]);
  EXPECT_NEAR(hit_t_f3, 2.0f, 0.05f);
  EXPECT_TRUE(delayed_free_list_contains(mdev, child_ias_f2_raw));
  [cmd3 release];

  std::vector<float> frame3_pixels;
  session->set_output_driver(make_unique<MemoryOutputDriver>(width, height, frame3_pixels));
  session->reset(sp, bp);
  session->start();
  session->wait();
  EXPECT_FALSE(mdev->has_error);
  EXPECT_FALSE(delayed_free_list_contains(mdev, child_ias_f2_raw));
  EXPECT_FALSE(delayed_free_list_contains(mdev, root_ias_f2_raw));

#if defined(MAC_OS_VERSION_15_0)
  if (@available(macos 15.0, *)) {
    if (mdev->mtlResidencySet) {
      [overlap_queue removeResidencySet:mdev->mtlResidencySet];
    }
  }
#endif
  [hit_buf_f3 release];
  [hit_buf_f2 release];
  [probe_pso release];
  [gate_event release];
  [overlap_queue release];

  const RenderResult cpu_f3 = render_with_device(
      DEVICE_CPU, width, height, samples, false, [&](Scene *s, int /*w*/, int /*h*/) {
        build_two_level(s, parent_shift_f2, child_shift_f3);
      });
  const ImageMetrics m_f3 = compare_images(frame3_pixels, cpu_f3.combined, 3);
  std::cout << "PartialSubIASRefitRetainsOldIASUntilCommandBufferCompletes (frame3): RMSE="
            << m_f3.rmse << " maxDiff=" << m_f3.max_diff
            << " nonZeroPixels=" << m_f3.non_zero_pixels
            << " overlapHitT=" << hit_t_f3 << "\n";
  EXPECT_GT(m_f3.non_zero_pixels, 150u);
  EXPECT_LT(m_f3.rmse, 1e-3);
}

TEST(BVHMetalMultilevel, RootGroupOverrideOnlyUpdatePreservesMetalRTInstanceBase)
{
  const int width = 64;
  const int height = 64;
  const int samples = 8;

  auto build_scene = [](Scene *scene, const bool swap_overrides) {
    setup_ortho_camera_and_lights(scene, width, height, 4.0f, false, false, false);
    Shader *mat_root = make_diffuse_shader(scene, "/Mats/RootBase", make_float3(0.25f, 0.75f, 0.25f));
    Shader *mat_red = make_diffuse_shader(scene, "/Mats/RootGrpRed", make_float3(0.9f, 0.1f, 0.1f));
    Shader *mat_blue = make_diffuse_shader(scene, "/Mats/RootGrpBlue", make_float3(0.1f, 0.2f, 0.9f));

    /* Regular root object + non-root leaf prototype guarantee root_group_base >= 2. */
    Mesh *root_mesh = make_quad_mesh_node(scene, "/Mesh/RegularRootQuad", 0.35f, mat_root);
    Object *root_ob = scene->create_node<Object>();
    root_ob->name = ustring("/Obj/RegularRootQuad");
    root_ob->set_geometry(root_mesh);
    root_ob->set_tfm(transform_translate(make_float3(0.0f, 1.35f, 0.0f)));
    root_ob->attach_to_root = true;
    root_ob->has_explicit_material_binding = true;
    root_ob->tag_update(scene);

    Mesh *leaf_mesh = make_quad_mesh_node(scene, "/Mesh/RootGrpLeafQuad", 0.55f, mat_root);
    Object *leaf_ob = scene->create_node<Object>();
    leaf_ob->name = ustring("/Obj/RootGrpLeafQuad");
    leaf_ob->set_geometry(leaf_mesh);
    leaf_ob->attach_to_root = false;
    leaf_ob->has_explicit_material_binding = true;
    leaf_ob->tag_update(scene);

    InstanceGroup *group = scene->create_node<InstanceGroup>();
    group->name = ustring("/Groups/RootOnlyOverride");
    group->is_root_attached = true;
    {
      InstanceEntry e;
      e.child_type = InstanceEntry::CHILD_OBJECT;
      e.child = leaf_ob;
      e.transforms.resize(2);
      e.transforms[0] = transform_translate(make_float3(-0.85f, -0.4f, 0.0f));
      e.transforms[1] = transform_translate(make_float3(0.85f, -0.4f, 0.0f));
      e.instance_shader_overrides.resize(2);
      e.instance_shader_overrides[0] = swap_overrides ? mat_blue : mat_red;
      e.instance_shader_overrides[1] = swap_overrides ? mat_red : mat_blue;
      e.shader_override_strength = 1;
      group->entries.push_back(std::move(e));
    }
    scene->object_manager->tag_update(scene, ObjectManager::UPDATE_ALL);
  };

  SessionParams sp = make_session_params(DEVICE_METAL, samples);
  SceneParams scp = make_scene_params(BVH_TYPE_DYNAMIC);
  unique_ptr<Session> session = make_unique<Session>(sp, scp);
  Scene *scene = session->scene.get();
  MetalDevice *mdev = static_cast<MetalDevice *>(session->device.get());
  EXPECT_NE(mdev, nullptr);
  if (mdev == nullptr) {
    return;
  }
  EXPECT_TRUE(mdev->use_metalrt);

  build_scene(scene, false);

  std::vector<float> frame1_pixels;
  session->set_output_driver(make_unique<MemoryOutputDriver>(width, height, frame1_pixels));

  BufferParams bp;
  bp.width = width;
  bp.height = height;
  bp.full_width = width;
  bp.full_height = height;

  session->reset(sp, bp);
  session->start();
  session->wait();
  EXPECT_FALSE(mdev->has_error);

  InstanceGroup *group = find_group_by_name(scene, "/Groups/RootOnlyOverride");
  EXPECT_NE(group, nullptr);
  if (!group) {
    return;
  }
  const void *root_ias_f1_raw =
      (__bridge const void *)static_cast<BVHMetal *>(scene->bvh.get())->accel_struct;
  EXPECT_NE(root_ias_f1_raw, nullptr);
  EXPECT_EQ(scene->dscene.instance_entries.size(), 1u);
  if (scene->dscene.instance_entries.size() != 1u) {
    return;
  }
  const uint32_t base_f1 = scene->dscene.instance_entries.data()[0].ias_instance_base;
  EXPECT_GE(base_f1, 2u);

  const RenderResult cpu_f1 = render_with_device(
      DEVICE_CPU, width, height, samples, false, [&](Scene *s, int /*w*/, int /*h*/) {
        build_scene(s, false);
      });
  const ImageMetrics m_f1 = compare_images(frame1_pixels, cpu_f1.combined, 3);
  EXPECT_GT(m_f1.non_zero_pixels, 150u);
  EXPECT_LT(m_f1.rmse, 1e-3);

  /* Frame 2: mutate ONLY material overrides (OVERRIDES_MODIFIED, no TRANSFORM_MODIFIED).
   * device_update_bvh() must NOT run (root IAS pointer stays identical), and
   * ias_instance_base must stay patched to base_f1 instead of reverting to 0. */
  std::swap(group->entries[0].instance_shader_overrides[0],
            group->entries[0].instance_shader_overrides[1]);
  group->tag_update(scene, OVERRIDES_MODIFIED);

  Progress progress;
  scene->device_update(mdev, progress);
  EXPECT_FALSE(mdev->has_error);

  const void *root_ias_f2_raw =
      (__bridge const void *)static_cast<BVHMetal *>(scene->bvh.get())->accel_struct;
  EXPECT_EQ(root_ias_f2_raw, root_ias_f1_raw);
  EXPECT_EQ(scene->dscene.instance_entries.data()[0].ias_instance_base, base_f1);

  std::vector<float> frame2_pixels;
  session->set_output_driver(make_unique<MemoryOutputDriver>(width, height, frame2_pixels));
  session->reset(sp, bp);
  session->start();
  session->wait();
  EXPECT_FALSE(mdev->has_error);

  const void *root_ias_after_f2_raw =
      (__bridge const void *)static_cast<BVHMetal *>(scene->bvh.get())->accel_struct;
  EXPECT_EQ(root_ias_after_f2_raw, root_ias_f1_raw);

  const ImageMetrics diff_f2_f1 = compare_images(frame2_pixels, frame1_pixels, 3);
  const RenderResult cpu_f2 = render_with_device(
      DEVICE_CPU, width, height, samples, false, [&](Scene *s, int /*w*/, int /*h*/) {
        build_scene(s, true);
      });
  const ImageMetrics m_f2 = compare_images(frame2_pixels, cpu_f2.combined, 3);
  std::cout << "RootGroupOverrideOnlyUpdatePreservesMetalRTInstanceBase: base=" << base_f1
            << " f1RMSE=" << m_f1.rmse << " f2RMSE=" << m_f2.rmse
            << " f2VsF1RMSE=" << diff_f2_f1.rmse
            << " f2VsF1MaxDiff=" << diff_f2_f1.max_diff
            << " nonZeroPixels=" << m_f2.non_zero_pixels << "\n";
  EXPECT_GT(diff_f2_f1.rmse, 0.005);
  EXPECT_GT(diff_f2_f1.max_diff, 0.05);
  EXPECT_GT(m_f2.non_zero_pixels, 150u);
  EXPECT_LT(m_f2.rmse, 1e-3);
}

#ifdef CYCLES_HAS_HYDRA_SESSION
TEST(BVHMetalMultilevel, HairAndPointCloudFallbackToFlattenedOnMetalRT)
{
  const HydraRenderOut cpu = render_hydra_mixed_scene("CPU", true);
  const HydraRenderOut metal = render_hydra_mixed_scene("METAL", true);

  EXPECT_FALSE(cpu.has_error);
  EXPECT_FALSE(metal.has_error);
  EXPECT_TRUE(metal.used_metalrt);

  /* CPU Embree keeps all 3 geometry types multi-level. */
  EXPECT_EQ(cpu.mesh_root, 0u);
  EXPECT_EQ(cpu.mesh_leaf, 1u);
  EXPECT_EQ(cpu.hair_root, 0u);
  EXPECT_EQ(cpu.hair_leaf, 1u);
  EXPECT_EQ(cpu.points_root, 0u);
  EXPECT_EQ(cpu.points_leaf, 1u);

  /* MetalRT v1 keeps Mesh in InstanceGroup and falls back Hair & PointCloud to flattened root
   * objects. */
  EXPECT_EQ(metal.instance_groups, 3u);
  EXPECT_TRUE((metal.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING) != 0);
  EXPECT_EQ(metal.mesh_root, 0u);
  EXPECT_EQ(metal.mesh_leaf, 1u);
  EXPECT_EQ(metal.hair_root, 4u);
  EXPECT_EQ(metal.hair_leaf, 0u);
  EXPECT_EQ(metal.points_root, 4u);
  EXPECT_EQ(metal.points_leaf, 0u);

  const ImageMetrics m = compare_images(metal.pixels, cpu.pixels, 3);
  std::cout << "HairAndPointCloudFallbackToFlattenedOnMetalRT: RMSE=" << m.rmse
            << " maxDiff=" << m.max_diff << " nonZeroPixels=" << m.non_zero_pixels
            << " maxRGB=(" << m.max_c[0] << "," << m.max_c[1] << "," << m.max_c[2] << ")\n";
  EXPECT_GT(m.non_zero_pixels, 200u);
  EXPECT_GT(m.max_c[0], 0.05);
  EXPECT_GT(m.max_c[1], 0.05);
  EXPECT_GT(m.max_c[2], 0.05);
  EXPECT_LT(m.rmse, 1e-3);
}
#endif

TEST(BVHMetalMultilevel, MegaSceneNestedStaysUnderStandardLimitsAndPartialRefits)
{
  using Clock = std::chrono::steady_clock;

  constexpr int kChildCols = 100;
  constexpr int kChildRows = 50;
  constexpr int kChildCount = kChildCols * kChildRows; /* 5,000 */
  constexpr int kParentCols = 100;
  constexpr int kParentRows = 100;
  constexpr int kParentCount = kParentCols * kParentRows; /* 10,000 */
  constexpr uint64_t kEffectiveInstances = uint64_t(kParentCount) * uint64_t(kChildCount); /* 50M */

  const size_t rss_before = get_process_rss_bytes();
  SessionParams sp = make_session_params(DEVICE_METAL, 1);
  SceneParams scp = make_scene_params(BVH_TYPE_DYNAMIC);
  unique_ptr<Session> session = make_unique<Session>(sp, scp);
  Scene *scene = session->scene.get();
  MetalDevice *mdev = static_cast<MetalDevice *>(session->device.get());
  EXPECT_NE(mdev, nullptr);
  if (mdev == nullptr) {
    return;
  }
  EXPECT_TRUE(mdev->use_metalrt);

  setup_ortho_camera_and_lights(scene, 32, 32, 6.0f, false, false, false);
  Shader *mat = make_diffuse_shader(scene, "/Mats/MegaMat", make_float3(0.25f, 0.75f, 0.35f));
  Mesh *mesh = make_quad_mesh_node(scene, "/Mesh/MegaQuad", 0.45f, mat);
  Object *ob = scene->create_node<Object>();
  ob->name = ustring("/Obj/MegaQuad");
  ob->set_geometry(mesh);
  ob->attach_to_root = false;
  ob->has_explicit_material_binding = true;
  ob->tag_update(scene);

  InstanceGroup *child = scene->create_node<InstanceGroup>();
  child->name = ustring("/Groups/MegaChild");
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_OBJECT;
    e.child = ob;
    e.transforms.resize(size_t(kChildCount));
    for (int r = 0; r < kChildRows; ++r) {
      for (int c = 0; c < kChildCols; ++c) {
        const size_t idx = size_t(r) * size_t(kChildCols) + size_t(c);
        e.transforms[idx] = transform_translate(
            make_float3((float(c) - 1.5f) * 1.4f, (float(r) - 1.5f) * 1.4f, 0.0f));
      }
    }
    child->entries.push_back(std::move(e));
  }

  InstanceGroup *parent = scene->create_node<InstanceGroup>();
  parent->name = ustring("/Groups/MegaParent");
  parent->is_root_attached = true;
  {
    InstanceEntry e;
    e.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
    e.child = child;
    e.transforms.resize(size_t(kParentCount));
    for (int r = 0; r < kParentRows; ++r) {
      for (int c = 0; c < kParentCols; ++c) {
        const size_t idx = size_t(r) * size_t(kParentCols) + size_t(c);
        e.transforms[idx] = transform_translate(
            make_float3(float(c) * 180.0f, float(r) * 100.0f, 0.0f));
      }
    }
    parent->entries.push_back(std::move(e));
  }
  scene->object_manager->tag_update(scene, ObjectManager::UPDATE_ALL);

  std::vector<float> probe_pixels;
  session->set_output_driver(make_unique<MemoryOutputDriver>(32, 32, probe_pixels));
  BufferParams bp;
  bp.width = 32;
  bp.height = 32;
  bp.full_width = 32;
  bp.full_height = 32;

  const auto t_build_start = Clock::now();
  session->reset(sp, bp);
  session->start();
  session->wait();
  const double build_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_build_start)
                              .count();
  const size_t rss_after_build = get_process_rss_bytes();

  EXPECT_FALSE(mdev->has_error);
  EXPECT_FALSE(mdev->use_metalrt_extended_limits);

  BVHMetal *child_bvh = static_cast<BVHMetal *>(child->bvh.get());
  BVHMetal *root_bvh = static_cast<BVHMetal *>(scene->bvh.get());
  EXPECT_NE(child_bvh, nullptr);
  EXPECT_NE(root_bvh, nullptr);
  if (!child_bvh || !root_bvh) {
    return;
  }
  EXPECT_FALSE(child_bvh->extended_limits);
  EXPECT_FALSE(root_bvh->extended_limits);
  EXPECT_EQ(child_bvh->last_ias_instance_count, uint32_t(kChildCount));
  EXPECT_LE(child_bvh->last_ias_instance_count, (1u << 24));
  EXPECT_GE(root_bvh->last_ias_instance_count, uint32_t(kParentCount));
  EXPECT_LE(root_bvh->last_ias_instance_count, (1u << 24));
  id<MTLAccelerationStructure> saved_child_ias = child_bvh->accel_struct;

  const ImageMetrics probe_m = compare_images(probe_pixels, probe_pixels, 3);
  EXPECT_GT(probe_m.non_zero_pixels, 100u);

  /* Parent-assembly transform mutation triggers partial refit only. Shift by half a grid pitch
   * so a post-refit probe render visibly moves the hit. */
  parent->entries[0].transforms[0] = transform_translate(make_float3(0.75f, 0.35f, 0.0f));
  parent->update_flags = TRANSFORMS_MODIFIED;
  child->update_flags = INSTANCE_GROUP_UPDATE_NONE;
  scene->object_manager->tag_update(scene, ObjectManager::TRANSFORM_MODIFIED);

  const auto t_refit_start = Clock::now();
  Progress progress;
  scene->device_update(mdev, progress);
  const double refit_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_refit_start)
                              .count();
  const size_t rss_after_refit = get_process_rss_bytes();

  EXPECT_FALSE(mdev->has_error);
  EXPECT_FALSE(mdev->use_metalrt_extended_limits);
  EXPECT_EQ(static_cast<BVHMetal *>(child->bvh.get()), child_bvh);
  EXPECT_EQ(child_bvh->accel_struct, saved_child_ias);
  EXPECT_FALSE(child_bvh->extended_limits);
  EXPECT_FALSE(root_bvh->extended_limits);
  EXPECT_LE(child_bvh->last_ias_instance_count, (1u << 24));
  EXPECT_LE(root_bvh->last_ias_instance_count, (1u << 24));

  /* Post-refit probe render confirms the updated parent transform actually moved the rendered hit. */
  std::vector<float> probe_pixels_after;
  session->set_output_driver(make_unique<MemoryOutputDriver>(32, 32, probe_pixels_after));
  session->reset(sp, bp);
  session->start();
  session->wait();
  EXPECT_FALSE(mdev->has_error);
  const ImageMetrics probe_after_m = compare_images(probe_pixels_after, probe_pixels_after, 3);
  const ImageMetrics probe_diff_m = compare_images(probe_pixels_after, probe_pixels, 3);
  EXPECT_GT(probe_after_m.non_zero_pixels, 100u);
  EXPECT_GT(probe_diff_m.rmse, 1e-2);

  std::cout << "MegaSceneNested50M: effectiveInstances=" << kEffectiveInstances
            << " extendedLimits=" << (mdev->use_metalrt_extended_limits ? "true" : "false")
            << " childIAS=" << child_bvh->last_ias_instance_count
            << " rootIAS=" << root_bvh->last_ias_instance_count
            << " buildAndProbeMs=" << build_ms << " partialRefitMs=" << refit_ms
            << " rssBeforeMB=" << (double(rss_before) / (1024.0 * 1024.0))
            << " rssAfterBuildMB=" << (double(rss_after_build) / (1024.0 * 1024.0))
            << " rssAfterRefitMB=" << (double(rss_after_refit) / (1024.0 * 1024.0))
            << " probeNonZero=" << probe_m.non_zero_pixels
            << " probeAfterNonZero=" << probe_after_m.non_zero_pixels
            << " refitDiffRMSE=" << probe_diff_m.rmse << "\n";

#ifdef CYCLES_HAS_HYDRA_SESSION
  /* Small A/B comparison: HD_CYCLES_MULTILEVEL_INSTANCES=1 vs 0 on 100x100 = 10,000 instances.
   * Measure sync time, first-frame render time, steady-state re-render time, and live RSS delta
   * before delegate teardown (note sequential in-process runs share process allocator arenas). */
  const HydraRenderOut ml_ab = render_hydra_mixed_scene("METAL", true, 100);
  const HydraRenderOut flat_ab = render_hydra_mixed_scene("METAL", false, 100);

  EXPECT_FALSE(ml_ab.has_error);
  EXPECT_FALSE(flat_ab.has_error);
  EXPECT_TRUE(ml_ab.used_metalrt);
  EXPECT_TRUE(flat_ab.used_metalrt);
  EXPECT_GT(ml_ab.instance_groups, 0u);
  EXPECT_EQ(flat_ab.instance_groups, 0u);

  const ImageMetrics ab_m = compare_images(ml_ab.pixels, flat_ab.pixels, 3);
  EXPECT_GT(ab_m.non_zero_pixels, 100u);
  EXPECT_LT(ab_m.rmse, 1e-3);

  std::cout << "AB_10k_MetalRT: ml_syncMs=" << ml_ab.sync_ms
            << " ml_firstRenderMs=" << ml_ab.first_render_ms
            << " ml_steadyRenderMs=" << ml_ab.steady_render_ms
            << " ml_liveRssDeltaMB=" << ml_ab.live_rss_delta_mb
            << " flat_syncMs=" << flat_ab.sync_ms
            << " flat_firstRenderMs=" << flat_ab.first_render_ms
            << " flat_steadyRenderMs=" << flat_ab.steady_render_ms
            << " flat_liveRssDeltaMB=" << flat_ab.live_rss_delta_mb
            << " parityRMSE=" << ab_m.rmse
            << " nonZeroPixels=" << ab_m.non_zero_pixels << "\n";
#endif
}

#endif  // defined(WITH_METAL) && defined(WITH_EMBREE)

CCL_NAMESPACE_END

#ifdef CYCLES_BVH_METAL_MULTILEVEL_STANDALONE_MAIN
int main(int argc, char **argv)
{
#  ifdef CYCLES_TEST_SOURCE_DIR
  if (std::getenv("CYCLES_KERNEL_PATH") == nullptr) {
    setenv("CYCLES_KERNEL_PATH", CYCLES_TEST_SOURCE_DIR, 0);
  }
#  endif
  if (const char *lvl = std::getenv("CYCLES_TEST_LOG_LEVEL")) {
    ccl::log_init();
    ccl::log_level_set(ccl::log_string_to_level(lvl));
  }
  const char *filter = (argc > 1) ? argv[1] : nullptr;
  size_t ran = 0;
  for (const auto &t : standalone_tests()) {
    if (filter && std::string(t.name).find(filter) == std::string::npos) {
      continue;
    }
    ran++;
    std::cout << "[ RUN      ] " << t.suite << "." << t.name << "\n";
    const int before = standalone_failures();
    t.fn();
    if (standalone_failures() == before) {
      std::cout << "[       OK ] " << t.suite << "." << t.name << "\n";
    }
    else {
      std::cout << "[  FAILED  ] " << t.suite << "." << t.name << "\n";
    }
  }
  if (ran == 0) {
    std::cerr << "0 tests matched.\n";
    return 1;
  }
  if (standalone_failures() != 0) {
    std::cerr << standalone_failures() << " assertion(s) failed.\n";
    return 1;
  }
  std::cout << "[  PASSED  ] " << ran << " tests.\n";
  return 0;
}
#endif
