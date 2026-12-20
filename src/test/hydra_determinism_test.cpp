/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef CYCLES_HYDRA_DETERMINISM_STANDALONE_MAIN
#  include <cmath>
#  include <cstdio>
#  include <cstring>
#  include <iostream>
#  include <sstream>
#  include <string>
#  include <vector>
#else
#  include <gtest/gtest.h>
#endif

#include "device/device.h"
#include "scene/background.h"
#include "scene/geometry.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "session/session.h"
#include "util/progress.h"
#include "util/transform.h"

#ifdef CYCLES_HAS_HYDRA_SESSION
#  include "hydra/render_delegate.h"
#  include "hydra/session.h"
#endif

#ifdef CYCLES_HYDRA_DETERMINISM_STANDALONE_MAIN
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

#ifdef CYCLES_HAS_HYDRA_SESSION

namespace {

SessionParams make_cpu_headless_params()
{
  SessionParams params;
  const vector<DeviceInfo> cpu_devices = Device::available_devices(DEVICE_MASK_CPU);
  if (!cpu_devices.empty()) {
    params.device = cpu_devices.front();
    params.denoise_device = params.device;
  }
  params.threads = 1;
  params.headless = true;
  params.background = true;
  return params;
}

Shader *make_constant_bg_shader(Scene *scene, const char *name, const float3 color)
{
  Shader *shader = scene->create_node<Shader>();
  shader->name = ustring(name);
  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  BackgroundNode *bg = graph->create_node<BackgroundNode>();
  bg->set_color(color);
  bg->set_strength(1.0f);
  graph->connect(bg->output("Background"), graph->output()->input("Surface"));
  shader->set_graph(std::move(graph));
  shader->tag_update(scene);
  return shader;
}

Shader *make_spatial_bg_shader(Scene *scene, const char *name)
{
  Shader *shader = scene->create_node<Shader>();
  shader->name = ustring(name);
  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  TextureCoordinateNode *texcoord = graph->create_node<TextureCoordinateNode>();
  NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
  BackgroundNode *bg = graph->create_node<BackgroundNode>();
  bg->set_strength(1.0f);
  graph->connect(texcoord->output("Generated"), noise->input("Vector"));
  graph->connect(noise->output("Color"), bg->input("Color"));
  graph->connect(bg->output("Background"), graph->output()->input("Surface"));
  shader->set_graph(std::move(graph));
  shader->tag_update(scene);
  return shader;
}

Shader *make_diffuse_shader(Scene *scene, const char *name, const float3 color)
{
  Shader *shader = scene->create_node<Shader>();
  shader->name = ustring(name);
  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
  bsdf->set_color(color);
  graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
  shader->set_graph(std::move(graph));
  shader->tag_update(scene);
  return shader;
}

Shader *make_emission_shader(Scene *scene, const char *name, const float3 color)
{
  Shader *shader = scene->create_node<Shader>();
  shader->name = ustring(name);
  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  EmissionNode *em = graph->create_node<EmissionNode>();
  em->set_color(color);
  em->set_strength(1.0f);
  graph->connect(em->output("Emission"), graph->output()->input("Surface"));
  shader->set_graph(std::move(graph));
  shader->tag_update(scene);
  return shader;
}

Mesh *make_triangle_mesh(Scene *scene, const char *name, Shader *shader)
{
  Mesh *mesh = scene->create_node<Mesh>();
  mesh->name = ustring(name);
  mesh->resize_mesh(3, 1);
  packed_float3 *verts = mesh->get_position_for_write();
  verts[0] = packed_float3(make_float3(0.0f, 0.0f, 0.0f));
  verts[1] = packed_float3(make_float3(1.0f, 0.0f, 0.0f));
  verts[2] = packed_float3(make_float3(0.0f, 1.0f, 0.0f));
  array<int> tris(3);
  tris[0] = 0;
  tris[1] = 1;
  tris[2] = 2;
  mesh->set_triangles(tris);
  if (shader) {
    array<Node *> used_shaders(1);
    used_shaders[0] = shader;
    shader->tag_used(scene);
    mesh->set_used_shaders(used_shaders);
  }
  mesh->tag_update(scene, true);
  return mesh;
}

struct DomeNodes {
  Object *object = nullptr;
  BackgroundLight *light = nullptr;
  Shader *shader = nullptr;
};

DomeNodes add_dome_light(Scene *scene,
                         const char *path,
                         const float3 color,
                         const uint64_t light_set_membership,
                         const bool enabled,
                         const bool use_mis)
{
  DomeNodes nodes;
  nodes.shader = make_constant_bg_shader(scene, path, color);

  nodes.light = scene->create_node<BackgroundLight>();
  nodes.light->name = ustring(path);
  nodes.light->set_strength(enabled ? one_float3() : zero_float3());
  nodes.light->set_is_enabled(enabled);
  nodes.light->set_use_mis(use_mis);
  array<Node *> used_shaders(1);
  used_shaders[0] = nodes.shader;
  nodes.shader->tag_used(scene);
  nodes.light->set_used_shaders(used_shaders);
  nodes.light->tag_update(scene);

  nodes.object = scene->create_node<Object>();
  nodes.object->name = ustring(path);
  nodes.object->set_geometry(nodes.light);
  nodes.object->set_light_set_membership(light_set_membership);
  nodes.object->set_random_id(hash_uint2(hash_string(path), 0));
  nodes.object->tag_update(scene);

  scene->light_manager->tag_update(scene, LightManager::UPDATE_ALL);
  return nodes;
}

/* Extract the constant RGB color from a BackgroundNode reached through an input socket. */
bool extract_bg_color(ShaderInput *input, float3 &out_color)
{
  if (!input || !input->link || !input->link->parent) {
    return false;
  }
  ShaderNode *node = input->link->parent;
  if (node->is_a(BackgroundNode::get_node_type())) {
    out_color = static_cast<BackgroundNode *>(node)->get_color();
    return true;
  }
  return false;
}

/* Expose LightManager::device_update_background() for direct unit testing. */
struct LightManagerAccessor : public LightManager {
  static void run_device_update_background(
      LightManager *mgr, Device *device, DeviceScene *dscene, Scene *scene, Progress &progress)
  {
    (mgr->*&LightManagerAccessor::device_update_background)(device, dscene, scene, progress);
  }
};

}  // namespace

TEST(HydraDeterminism, CanonicalOrderingUnderShuffledInsertionAndIdempotentSecondUpdate)
{
  const SessionParams params = make_cpu_headless_params();
  EXPECT_NE(params.device.type, DEVICE_NONE);
  if (params.device.type == DEVICE_NONE) {
    return;
  }

  auto populate_scene = [](Scene *scene, const bool reversed) {
    struct ShaderSpec {
      const char *name;
      float3 color;
    };
    std::vector<ShaderSpec> shader_specs = {
        {"shared:zzz_digest", make_float3(0.1f, 0.2f, 0.3f)},
        {"/World/Mat_M", make_float3(0.4f, 0.5f, 0.6f)},
        {"shared:aaa_digest", make_float3(0.7f, 0.8f, 0.9f)},
    };
    if (reversed) {
      std::reverse(shader_specs.begin(), shader_specs.end());
    }
    Shader *mat_a = nullptr;
    Shader *mat_m = nullptr;
    Shader *mat_z = nullptr;
    for (const auto &spec : shader_specs) {
      Shader *s = make_diffuse_shader(scene, spec.name, spec.color);
      if (std::strcmp(spec.name, "shared:aaa_digest") == 0) {
        mat_a = s;
      }
      else if (std::strcmp(spec.name, "/World/Mat_M") == 0) {
        mat_m = s;
      }
      else {
        mat_z = s;
      }
    }

    struct MeshSpec {
      const char *name;
      Shader *shader;
    };
    std::vector<MeshSpec> mesh_specs = {
        {"/World/Mesh_C", mat_z},
        {"/World/Mesh_A", mat_a},
        {"/World/Mesh_B", mat_m},
    };
    if (reversed) {
      std::reverse(mesh_specs.begin(), mesh_specs.end());
    }
    Mesh *mesh_a = nullptr;
    Mesh *mesh_b = nullptr;
    Mesh *mesh_c = nullptr;
    for (const auto &spec : mesh_specs) {
      Mesh *m = make_triangle_mesh(scene, spec.name, spec.shader);
      if (std::strcmp(spec.name, "/World/Mesh_A") == 0) {
        mesh_a = m;
      }
      else if (std::strcmp(spec.name, "/World/Mesh_B") == 0) {
        mesh_b = m;
      }
      else {
        mesh_c = m;
      }
    }

    struct ObjSpec {
      const char *name;
      Geometry *geom;
      uint random_id;
    };
    std::vector<ObjSpec> obj_specs = {
        {"/World/Mesh_C", mesh_c, 10u},
        {"/World/Mesh_B", mesh_b, 300u},
        {"/World/Mesh_A", mesh_a, 20u},
        {"/World/Mesh_B", mesh_b, 100u},
        {"/World/Mesh_B", mesh_b, 200u},
    };
    if (reversed) {
      std::reverse(obj_specs.begin(), obj_specs.end());
    }
    for (const auto &spec : obj_specs) {
      Object *obj = scene->create_node<Object>();
      obj->name = ustring(spec.name);
      obj->set_geometry(spec.geom);
      obj->set_random_id(spec.random_id);
      obj->tag_update(scene);
    }
  };

  HdCycles::HdCyclesSession session_a(params);
  HdCycles::HdCyclesSession session_b(params);
  Scene *scene_a = session_a.session->scene.get();
  Scene *scene_b = session_b.session->scene.get();

  populate_scene(scene_a, false);
  populate_scene(scene_b, true);

  {
    const HdCycles::SceneLock lock_a(&session_a);
    session_a.MarkSceneOrderDirty();
    session_a.UpdateScene();
  }
  {
    const HdCycles::SceneLock lock_b(&session_b);
    session_b.MarkSceneOrderDirty();
    session_b.UpdateScene();
  }

  /* Verify the 6 built-in default_* shaders remain pinned at indices 0..5. */
  auto verify_builtin_shaders = [](Scene *scene) {
    EXPECT_TRUE(scene->shaders.size() >= 6);
    if (scene->shaders.size() < 6) {
      return;
    }
    EXPECT_EQ(scene->shaders[0], scene->default_surface);
    EXPECT_EQ(scene->shaders[1], scene->default_volume);
    EXPECT_EQ(scene->shaders[2], scene->default_light);
    EXPECT_EQ(scene->shaders[3], scene->default_background);
    EXPECT_EQ(scene->shaders[4], scene->default_empty);
    EXPECT_EQ(scene->shaders[5], scene->default_gsplat);
  };
  verify_builtin_shaders(scene_a);
  verify_builtin_shaders(scene_b);

  /* User/shared shaders after built-ins must match identically in canonical lexicographical order. */
  EXPECT_EQ(scene_a->shaders.size(), scene_b->shaders.size());
  if (scene_a->shaders.size() == scene_b->shaders.size()) {
    for (size_t i = 6; i < scene_a->shaders.size(); ++i) {
      EXPECT_EQ(std::string(scene_a->shaders[i]->name.c_str()),
                std::string(scene_b->shaders[i]->name.c_str()));
      if (i > 6) {
        EXPECT_TRUE(std::strcmp(scene_a->shaders[i - 1]->name.c_str(),
                                scene_a->shaders[i]->name.c_str()) <= 0);
      }
    }
  }

  /* Geometry order must be identical and lexicographically sorted. */
  EXPECT_EQ(scene_a->geometry.size(), scene_b->geometry.size());
  if (scene_a->geometry.size() == scene_b->geometry.size()) {
    for (size_t i = 0; i < scene_a->geometry.size(); ++i) {
      EXPECT_EQ(std::string(scene_a->geometry[i]->name.c_str()),
                std::string(scene_b->geometry[i]->name.c_str()));
      if (i > 0) {
        EXPECT_TRUE(std::strcmp(scene_a->geometry[i - 1]->name.c_str(),
                                scene_a->geometry[i]->name.c_str()) <= 0);
      }
    }
  }

  /* Object order must be identical, including multi-instance Mesh_B disambiguated by random_id. */
  EXPECT_EQ(scene_a->objects.size(), scene_b->objects.size());
  if (scene_a->objects.size() == scene_b->objects.size()) {
    for (size_t i = 0; i < scene_a->objects.size(); ++i) {
      EXPECT_EQ(std::string(scene_a->objects[i]->name.c_str()),
                std::string(scene_b->objects[i]->name.c_str()));
      EXPECT_EQ(scene_a->objects[i]->get_random_id(), scene_b->objects[i]->get_random_id());
    }
    /* Specifically verify Mesh_B's 3 instances are ordered 100, 200, 300. */
    EXPECT_EQ(std::string(scene_a->objects[0]->name.c_str()), std::string("/World/Mesh_A"));
    EXPECT_EQ(std::string(scene_a->objects[1]->name.c_str()), std::string("/World/Mesh_B"));
    EXPECT_EQ(scene_a->objects[1]->get_random_id(), 100u);
    EXPECT_EQ(std::string(scene_a->objects[2]->name.c_str()), std::string("/World/Mesh_B"));
    EXPECT_EQ(scene_a->objects[2]->get_random_id(), 200u);
    EXPECT_EQ(std::string(scene_a->objects[3]->name.c_str()), std::string("/World/Mesh_B"));
    EXPECT_EQ(scene_a->objects[3]->get_random_id(), 300u);
    EXPECT_EQ(std::string(scene_a->objects[4]->name.c_str()), std::string("/World/Mesh_C"));
  }

  /* Run device_update to consume all initial dirty flags, then call UpdateScene() a second time
   * with no changes and verify no managers are re-tagged dirty (preserving camera-only fast path). */
  Progress progress;
  {
    const HdCycles::SceneLock lock_a(&session_a);
    scene_a->device_update(session_a.session->device.get(), progress);
    EXPECT_FALSE(scene_a->object_manager->need_update());
    EXPECT_FALSE(scene_a->geometry_manager->need_update());
    EXPECT_FALSE(scene_a->shader_manager->need_update());

    session_a.UpdateScene();
    EXPECT_FALSE(scene_a->object_manager->need_update());
    EXPECT_FALSE(scene_a->geometry_manager->need_update());
    EXPECT_FALSE(scene_a->shader_manager->need_update());
  }
}

TEST(HydraDeterminism, DualDomeWithLightLinkingBothOrders)
{
  const SessionParams params = make_cpu_headless_params();
  if (params.device.type == DEVICE_NONE) {
    return;
  }

  const float3 env_color = make_float3(0.9f, 0.4f, 0.1f);
  const float3 cam_color = make_float3(0.1f, 0.2f, 0.95f);

  auto run_dual_dome = [&](const bool cam_first,
                           const bool env_mis,
                           const bool cam_mis,
                           int &out_bg_obj_index,
                           std::string &out_bg_obj_name,
                           float &out_map_weight,
                           float3 &out_closure1_color,
                           float3 &out_closure2_color) {
    HdCycles::HdCyclesSession hd_session(params);
    Scene *scene = hd_session.session->scene.get();

    /* Deliberately choose paths where cam < env lexicographically ("sky_dome_cam_llc" <
     * "sky_dome_env_llc", matching Disney Moana Island!) to prove light_set_membership priority
     * beats path order AND insertion order. */
    DomeNodes env_dome;
    DomeNodes cam_dome;
    if (cam_first) {
      cam_dome = add_dome_light(
          scene, "/Lights/sky_dome_cam_llc", cam_color, 0ULL, true, cam_mis);
      env_dome = add_dome_light(
          scene, "/Lights/sky_dome_env_llc", env_color, ~0ULL, true, env_mis);
    }
    else {
      env_dome = add_dome_light(
          scene, "/Lights/sky_dome_env_llc", env_color, ~0ULL, true, env_mis);
      cam_dome = add_dome_light(
          scene, "/Lights/sky_dome_cam_llc", cam_color, 0ULL, true, cam_mis);
    }

    Progress progress;
    {
      const HdCycles::SceneLock lock(&hd_session);
      hd_session.MarkSceneOrderDirty();
      hd_session.UpdateScene();
      /* Run full scene->device_update so SVM shader tables and CPU kernels are initialized,
       * then run object_manager->device_update and light_manager->device_update_background
       * directly with the dome lights' configured is_enabled / use_mis flags intact. */
      scene->device_update(hd_session.session->device.get(), progress);
      env_dome.light->set_is_enabled(true);
      env_dome.light->set_use_mis(env_mis);
      cam_dome.light->set_is_enabled(true);
      cam_dome.light->set_use_mis(cam_mis);
      scene->object_manager->tag_update(scene, ObjectManager::UPDATE_ALL);
      scene->object_manager->device_update(
          hd_session.session->device.get(), &scene->dscene, scene, progress);
      LightManagerAccessor::run_device_update_background(
          scene->light_manager.get(),
          hd_session.session->device.get(),
          &scene->dscene,
          scene,
          progress);
    }

    out_bg_obj_index = scene->dscene.data.background.object_index;
    EXPECT_TRUE(out_bg_obj_index >= 0 &&
                static_cast<size_t>(out_bg_obj_index) < scene->objects.size());
    if (out_bg_obj_index >= 0 && static_cast<size_t>(out_bg_obj_index) < scene->objects.size()) {
      out_bg_obj_name = scene->objects[out_bg_obj_index]->name.c_str();
    }
    out_map_weight = scene->dscene.data.background.map_weight;

    /* Inspect combined shader graph: MixClosure(LightPath.IsCameraRay, Closure1=env, Closure2=cam). */
    Shader *bg_shader = scene->background->get_shader(scene);
    EXPECT_NE(bg_shader, nullptr);
    EXPECT_EQ(std::string(bg_shader->name.c_str()), std::string("hdcycles_combined_background"));
    ShaderInput *surf = bg_shader->graph->output()->input("Surface");
    EXPECT_TRUE(surf && surf->link && surf->link->parent &&
                surf->link->parent->is_a(MixClosureNode::get_node_type()));
    if (surf && surf->link && surf->link->parent &&
        surf->link->parent->is_a(MixClosureNode::get_node_type()))
    {
      MixClosureNode *mix = static_cast<MixClosureNode *>(surf->link->parent);
      EXPECT_TRUE(extract_bg_color(mix->input("Closure1"), out_closure1_color));
      EXPECT_TRUE(extract_bg_color(mix->input("Closure2"), out_closure2_color));
    }
  };

  /* Subcase A1: env use_mis=true, cam use_mis=false. */
  {
    int idx_ec = -1, idx_ce = -1;
    std::string name_ec, name_ce;
    float mw_ec = -1.0f, mw_ce = -1.0f;
    float3 c1_ec = zero_float3(), c2_ec = zero_float3();
    float3 c1_ce = zero_float3(), c2_ce = zero_float3();

    run_dual_dome(false, true, false, idx_ec, name_ec, mw_ec, c1_ec, c2_ec);
    run_dual_dome(true, true, false, idx_ce, name_ce, mw_ce, c1_ce, c2_ce);

    EXPECT_EQ(idx_ec, idx_ce);
    EXPECT_EQ(name_ec, std::string("/Lights/sky_dome_env_llc"));
    EXPECT_EQ(name_ce, std::string("/Lights/sky_dome_env_llc"));
    EXPECT_NEAR(mw_ec, 1.0f, 1e-6f);
    EXPECT_NEAR(mw_ce, 1.0f, 1e-6f);
    EXPECT_NEAR(c1_ec.x, env_color.x, 1e-5f);
    EXPECT_NEAR(c1_ce.x, env_color.x, 1e-5f);
    EXPECT_NEAR(c2_ec.z, cam_color.z, 1e-5f);
    EXPECT_NEAR(c2_ce.z, cam_color.z, 1e-5f);
  }

  /* Subcase A2: env use_mis=false, cam use_mis=true — cam dome must not pollute env MIS flag. */
  {
    int idx_ec = -1, idx_ce = -1;
    std::string name_ec, name_ce;
    float mw_ec = -1.0f, mw_ce = -1.0f;
    float3 c1_ec = zero_float3(), c2_ec = zero_float3();
    float3 c1_ce = zero_float3(), c2_ce = zero_float3();

    run_dual_dome(false, false, true, idx_ec, name_ec, mw_ec, c1_ec, c2_ec);
    run_dual_dome(true, false, true, idx_ce, name_ce, mw_ce, c1_ce, c2_ce);

    EXPECT_EQ(idx_ec, idx_ce);
    EXPECT_EQ(name_ec, std::string("/Lights/sky_dome_env_llc"));
    EXPECT_EQ(name_ce, std::string("/Lights/sky_dome_env_llc"));
    EXPECT_NEAR(mw_ec, 0.0f, 1e-6f);
    EXPECT_NEAR(mw_ce, 0.0f, 1e-6f);
  }
}

TEST(HydraDeterminism, DualDomeWithoutLightLinkingDeterministicByName)
{
  const SessionParams params = make_cpu_headless_params();
  if (params.device.type == DEVICE_NONE) {
    return;
  }

  const float3 color_a = make_float3(1.0f, 0.1f, 0.1f);
  const float3 color_b = make_float3(0.1f, 0.9f, 0.9f);

  auto run_pair = [&](const bool b_first,
                      int &out_obj_index,
                      std::string &out_obj_name,
                      std::string &out_shader_name) {
    HdCycles::HdCyclesSession hd_session(params);
    Scene *scene = hd_session.session->scene.get();

    DomeNodes dome_a;
    DomeNodes dome_b;
    if (b_first) {
      dome_b = add_dome_light(scene, "/Lights/DomeB", color_b, ~0ULL, true, true);
      dome_a = add_dome_light(scene, "/Lights/DomeA", color_a, ~0ULL, true, true);
    }
    else {
      dome_a = add_dome_light(scene, "/Lights/DomeA", color_a, ~0ULL, true, true);
      dome_b = add_dome_light(scene, "/Lights/DomeB", color_b, ~0ULL, true, true);
    }

    Progress progress;
    {
      const HdCycles::SceneLock lock(&hd_session);
      hd_session.MarkSceneOrderDirty();
      hd_session.UpdateScene();
      scene->device_update(hd_session.session->device.get(), progress);
      dome_a.light->set_is_enabled(true);
      dome_b.light->set_is_enabled(true);
      scene->object_manager->tag_update(scene, ObjectManager::UPDATE_ALL);
      scene->object_manager->device_update(
          hd_session.session->device.get(), &scene->dscene, scene, progress);
      LightManagerAccessor::run_device_update_background(
          scene->light_manager.get(),
          hd_session.session->device.get(),
          &scene->dscene,
          scene,
          progress);
    }

    out_obj_index = scene->dscene.data.background.object_index;
    if (out_obj_index >= 0 && static_cast<size_t>(out_obj_index) < scene->objects.size()) {
      out_obj_name = scene->objects[out_obj_index]->name.c_str();
    }
    out_shader_name = scene->background->get_shader(scene)->name.c_str();
  };

  int idx_ab = -1, idx_ba = -1;
  std::string obj_ab, obj_ba, sh_ab, sh_ba;
  run_pair(false, idx_ab, obj_ab, sh_ab);
  run_pair(true, idx_ba, obj_ba, sh_ba);

  EXPECT_EQ(idx_ab, idx_ba);
  EXPECT_EQ(obj_ab, std::string("/Lights/DomeA"));
  EXPECT_EQ(obj_ba, std::string("/Lights/DomeA"));
  EXPECT_EQ(sh_ab, std::string("/Lights/DomeA"));
  EXPECT_EQ(sh_ba, std::string("/Lights/DomeA"));
}

TEST(HydraDeterminism, DisabledDomeNeverOverwritesBackgroundObjectIndex)
{
  const SessionParams params = make_cpu_headless_params();
  if (params.device.type == DEVICE_NONE) {
    return;
  }

  HdCycles::HdCyclesSession hd_session(params);
  Scene *scene = hd_session.session->scene.get();

  DomeNodes enabled_dome = add_dome_light(
      scene, "/Lights/DomeA_Enabled", make_float3(0.8f, 0.7f, 0.6f), ~0ULL, true, true);
  add_dome_light(
      scene, "/Lights/DomeZ_Disabled", make_float3(0.0f, 0.0f, 0.0f), ~0ULL, false, true);

  Progress progress;
  {
    const HdCycles::SceneLock lock(&hd_session);
    hd_session.MarkSceneOrderDirty();
    hd_session.UpdateScene();
    scene->object_manager->device_update(
        hd_session.session->device.get(), &scene->dscene, scene, progress);
  }

  const int bg_idx = scene->dscene.data.background.object_index;
  EXPECT_EQ(bg_idx, enabled_dome.object->index);
  if (bg_idx >= 0 && static_cast<size_t>(bg_idx) < scene->objects.size()) {
    EXPECT_EQ(std::string(scene->objects[bg_idx]->name.c_str()),
              std::string("/Lights/DomeA_Enabled"));
  }
}

TEST(HydraDeterminism, CommitResourcesFlushesDeletedObjectsWithoutDirtyLights)
{
  PXR_NS::HdRenderSettingsMap settings;
  settings[HdCycles::HdCyclesRenderSettingsTokens->device] = PXR_NS::VtValue(std::string("CPU"));
  settings[HdCycles::HdCyclesRenderSettingsTokens->threads] = PXR_NS::VtValue(1);

  HdCycles::HdCyclesDelegate delegate(settings);
  auto *hd_session = static_cast<HdCycles::HdCyclesSession *>(delegate.GetRenderParam());
  EXPECT_NE(hd_session, nullptr);
  if (!hd_session) {
    return;
  }

  Scene *scene = hd_session->session->scene.get();
  Object *obj0 = nullptr;
  Object *obj1 = nullptr;
  Object *obj2 = nullptr;
  {
    const HdCycles::SceneLock lock(hd_session);
    Mesh *mesh = make_triangle_mesh(scene, "/World/UnpackedMesh", scene->default_surface);
    obj0 = scene->create_node<Object>();
    obj0->name = ustring("/World/UnpackedMesh");
    obj0->set_geometry(mesh);
    obj0->set_random_id(1u);

    obj1 = scene->create_node<Object>();
    obj1->name = ustring("/World/UnpackedMesh");
    obj1->set_geometry(mesh);
    obj1->set_random_id(2u);

    obj2 = scene->create_node<Object>();
    obj2->name = ustring("/World/UnpackedMesh");
    obj2->set_geometry(mesh);
    obj2->set_random_id(3u);
  }

  /* Initial commit consumes initial _lightsDirty flag. */
  delegate.CommitResources(nullptr);
  EXPECT_FALSE(hd_session->AreLightsDirty());
  EXPECT_FALSE(hd_session->HasPendingRemovedNodes());
  EXPECT_FALSE(hd_session->HasPendingDeletedNodes());
  EXPECT_FALSE(hd_session->IsSceneOrderDirty());
  EXPECT_EQ(scene->objects.size(), 3u);

  /* MarkSceneOrderDirty() triggers canonicalization on CommitResources without touching lights. */
  hd_session->MarkSceneOrderDirty();
  EXPECT_TRUE(hd_session->IsSceneOrderDirty());
  delegate.CommitResources(nullptr);
  EXPECT_FALSE(hd_session->IsSceneOrderDirty());

  /* Queue _deletedObjects (simulating shrinking an unpacked prim's instances) without touching
   * _lightsDirty or _removedObjects. */
  {
    const HdCycles::SceneLock lock(hd_session);
    hd_session->DeleteNode(obj1);
    hd_session->DeleteNode(obj2);
  }
  EXPECT_FALSE(hd_session->AreLightsDirty());
  EXPECT_FALSE(hd_session->HasPendingRemovedNodes());
  EXPECT_TRUE(hd_session->HasPendingDeletedNodes());

  /* CommitResources must flush _deletedObjects from scene->objects. */
  delegate.CommitResources(nullptr);
  EXPECT_FALSE(hd_session->HasPendingDeletedNodes());
  EXPECT_FALSE(hd_session->IsSceneOrderDirty());
  EXPECT_EQ(scene->objects.size(), 1u);
  if (scene->objects.size() == 1u) {
    EXPECT_EQ(scene->objects[0], obj0);
  }
}

TEST(HydraDeterminism, ShaderReorderInvalidatesPackedShaderIdsAcrossDeviceTables)
{
  const SessionParams params = make_cpu_headless_params();
  EXPECT_NE(params.device.type, DEVICE_NONE);
  if (params.device.type == DEVICE_NONE) {
    return;
  }

  HdCycles::HdCyclesSession hd_session(params);
  Scene *scene = hd_session.session->scene.get();

  /* Frame 1: create mesh shader, point light shader, and dome light shader with names starting
   * at "/World/Z_*" so a frame-2 shader named "/World/A_New" will sort before all three and
   * shift their shader->id values by +1. */
  Shader *mat_z = make_diffuse_shader(scene, "/World/Z_Mat", make_float3(0.8f, 0.2f, 0.1f));
  Mesh *mesh_z = make_triangle_mesh(scene, "/World/Z_Mesh", mat_z);
  Object *mesh_obj = scene->create_node<Object>();
  mesh_obj->name = ustring("/World/Z_Mesh");
  mesh_obj->set_geometry(mesh_z);
  mesh_obj->set_random_id(1u);
  mesh_obj->tag_update(scene);

  Shader *pt_shader = make_emission_shader(scene, "/World/Z_Light", make_float3(1.0f, 1.0f, 1.0f));
  PointLight *pt_light = scene->create_node<PointLight>();
  pt_light->name = ustring("/World/Z_Light");
  pt_light->set_strength(make_float3(5.0f, 5.0f, 5.0f));
  pt_light->set_radius(0.25f);
  pt_light->set_is_enabled(true);
  {
    array<Node *> used_shaders(1);
    used_shaders[0] = pt_shader;
    pt_shader->tag_used(scene);
    pt_light->set_used_shaders(used_shaders);
  }
  pt_light->tag_update(scene);

  Object *pt_obj = scene->create_node<Object>();
  pt_obj->name = ustring("/World/Z_Light");
  pt_obj->set_geometry(pt_light);
  pt_obj->set_tfm(transform_translate(make_float3(0.0f, 2.0f, 0.0f)));
  pt_obj->set_random_id(2u);
  pt_obj->tag_update(scene);

  DomeNodes dome_z = add_dome_light(
      scene, "/World/Z_Dome", make_float3(0.2f, 0.4f, 0.8f), ~0ULL, true, true);

  Progress progress;
  {
    const HdCycles::SceneLock lock(&hd_session);
    hd_session.MarkSceneOrderDirty();
    hd_session.UpdateScene();
    scene->device_update(hd_session.session->device.get(), progress);
  }

  const int mat_z_id_f1 = mat_z->id;
  const int pt_id_f1 = pt_shader->id;
  const int dome_id_f1 = dome_z.shader->id;
  EXPECT_TRUE(mat_z_id_f1 >= 6);
  EXPECT_TRUE(pt_id_f1 >= 6);
  EXPECT_TRUE(dome_id_f1 >= 6);

  /* Verify Frame 1 packed device tables match Frame 1 shader IDs. */
  EXPECT_EQ(scene->dscene.tri_shader.size(), 1u);
  if (scene->dscene.tri_shader.size() == 1u) {
    EXPECT_EQ(static_cast<int>(scene->dscene.tri_shader[0] & SHADER_MASK), mat_z_id_f1);
  }
  EXPECT_EQ(static_cast<int>(scene->dscene.data.background.surface_shader & SHADER_MASK),
            dome_id_f1);
  EXPECT_EQ(scene->dscene.data.background.object_index, dome_z.object->index);
  bool found_pt_f1 = false;
  for (size_t i = 0; i < scene->dscene.lights.size(); ++i) {
    if (scene->dscene.lights[i].type == LIGHT_POINT) {
      EXPECT_EQ(static_cast<int>(scene->dscene.lights[i].shader_id & SHADER_MASK), pt_id_f1);
      found_pt_f1 = true;
    }
  }
  EXPECT_TRUE(found_pt_f1);

  /* Frame 2: add a new shader that sorts BEFORE all three existing shaders, WITHOUT touching
   * mesh_z, pt_light, dome_z, or scene->background directly. */
  {
    const HdCycles::SceneLock lock(&hd_session);
    Shader *mat_a = make_diffuse_shader(scene, "/World/A_NewEarlyShader", make_float3(0.1f, 0.9f, 0.1f));
    mat_a->tag_used(scene);
    hd_session.MarkSceneOrderDirty();
    hd_session.UpdateScene();
    scene->device_update(hd_session.session->device.get(), progress);
  }

  /* All three existing shader IDs must have shifted by +1. */
  EXPECT_EQ(mat_z->id, mat_z_id_f1 + 1);
  EXPECT_EQ(pt_shader->id, pt_id_f1 + 1);
  EXPECT_EQ(dome_z.shader->id, dome_id_f1 + 1);

  /* Every downstream device table must reflect the NEW shifted shader IDs! */
  EXPECT_EQ(scene->dscene.tri_shader.size(), 1u);
  if (scene->dscene.tri_shader.size() == 1u) {
    EXPECT_EQ(static_cast<int>(scene->dscene.tri_shader[0] & SHADER_MASK), mat_z->id);
  }
  EXPECT_EQ(static_cast<int>(scene->dscene.data.background.surface_shader & SHADER_MASK),
            dome_z.shader->id);
  EXPECT_EQ(scene->dscene.data.background.object_index, dome_z.object->index);
  bool found_pt_f2 = false;
  for (size_t i = 0; i < scene->dscene.lights.size(); ++i) {
    if (scene->dscene.lights[i].type == LIGHT_POINT) {
      EXPECT_EQ(static_cast<int>(scene->dscene.lights[i].shader_id & SHADER_MASK), pt_shader->id);
      found_pt_f2 = true;
    }
  }
  EXPECT_TRUE(found_pt_f2);
}

TEST(HydraDeterminism, UpdateSceneSkipsCanonicalizeWhenSceneOrderClean)
{
  const SessionParams params = make_cpu_headless_params();
  if (params.device.type == DEVICE_NONE) {
    return;
  }

  HdCycles::HdCyclesSession hd_session(params);
  Scene *scene = hd_session.session->scene.get();

  /* Insert two shaders in reverse order without marking scene order dirty. */
  {
    const HdCycles::SceneLock lock(&hd_session);
    make_diffuse_shader(scene, "/World/Shader_Z", make_float3(1.0f, 0.0f, 0.0f));
    make_diffuse_shader(scene, "/World/Shader_A", make_float3(0.0f, 1.0f, 0.0f));
    EXPECT_FALSE(hd_session.IsSceneOrderDirty());

    /* UpdateScene() when _sceneOrderDirty is false must NOT scan/sort scene->shaders. */
    hd_session.MarkLightsDirty();
    hd_session.UpdateScene();
    EXPECT_EQ(std::string(scene->shaders[6]->name.c_str()), std::string("/World/Shader_Z"));
    EXPECT_EQ(std::string(scene->shaders[7]->name.c_str()), std::string("/World/Shader_A"));

    /* Once marked dirty, UpdateScene() canonicalizes them. */
    hd_session.MarkSceneOrderDirty();
    hd_session.UpdateScene();
    EXPECT_FALSE(hd_session.IsSceneOrderDirty());
    EXPECT_EQ(std::string(scene->shaders[6]->name.c_str()), std::string("/World/Shader_A"));
    EXPECT_EQ(std::string(scene->shaders[7]->name.c_str()), std::string("/World/Shader_Z"));
  }
}

TEST(HydraDeterminism, InvisibleDomeNotResurrectedByHdrDomeOnFrame2ShaderReorder)
{
  const SessionParams params = make_cpu_headless_params();
  EXPECT_NE(params.device.type, DEVICE_NONE);
  if (params.device.type == DEVICE_NONE) {
    return;
  }

  HdCycles::HdCyclesSession hd_session(params);
  Scene *scene = hd_session.session->scene.get();

  /* ALab pattern: invisible dome "/Lights/lgt_LightDome" (strength=0, use_mis=true) sorts
   * lexicographically BEFORE active HDR dome "/Lights/lgt_env_dome" ('L' < 'e'). */
  DomeNodes invisible_dome = add_dome_light(
      scene, "/Lights/lgt_LightDome", make_float3(0.0f, 0.0f, 0.0f), ~0ULL, false, true);

  DomeNodes active_hdr_dome;
  active_hdr_dome.shader = make_spatial_bg_shader(scene, "/Lights/lgt_env_dome");
  active_hdr_dome.light = scene->create_node<BackgroundLight>();
  active_hdr_dome.light->name = ustring("/Lights/lgt_env_dome");
  active_hdr_dome.light->set_strength(one_float3());
  active_hdr_dome.light->set_is_enabled(true);
  active_hdr_dome.light->set_use_mis(true);
  {
    array<Node *> used_shaders(1);
    used_shaders[0] = active_hdr_dome.shader;
    active_hdr_dome.shader->tag_used(scene);
    active_hdr_dome.light->set_used_shaders(used_shaders);
  }
  active_hdr_dome.light->tag_update(scene);

  active_hdr_dome.object = scene->create_node<Object>();
  active_hdr_dome.object->name = ustring("/Lights/lgt_env_dome");
  active_hdr_dome.object->set_geometry(active_hdr_dome.light);
  active_hdr_dome.object->set_light_set_membership(~0ULL);
  active_hdr_dome.object->set_random_id(hash_uint2(hash_string("/Lights/lgt_env_dome"), 0));
  active_hdr_dome.object->tag_update(scene);
  scene->light_manager->tag_update(scene, LightManager::UPDATE_ALL);

  /* Also add a mesh/shader so Frame 2 can trigger canonicalize_shaders(). */
  Shader *mat_z = make_diffuse_shader(scene, "/World/Z_Mat", make_float3(0.5f, 0.5f, 0.5f));
  Mesh *mesh_z = make_triangle_mesh(scene, "/World/Z_Mesh", mat_z);
  Object *mesh_obj = scene->create_node<Object>();
  mesh_obj->name = ustring("/World/Z_Mesh");
  mesh_obj->set_geometry(mesh_z);
  mesh_obj->set_random_id(1u);
  mesh_obj->tag_update(scene);

  Progress progress;
  {
    const HdCycles::SceneLock lock(&hd_session);
    hd_session.MarkSceneOrderDirty();
    hd_session.UpdateScene();
    scene->device_update(hd_session.session->device.get(), progress);
  }

  /* Frame 1: active HDR dome selected, invisible dome NOT resurrected by test_enabled_lights(). */
  EXPECT_TRUE(active_hdr_dome.shader->has_surface_spatial_varying);
  EXPECT_FALSE(invisible_dome.light->get_is_enabled());
  EXPECT_TRUE(active_hdr_dome.light->get_is_enabled());
  EXPECT_EQ(scene->background->get_shader(scene), active_hdr_dome.shader);
  EXPECT_EQ(scene->dscene.data.background.object_index, active_hdr_dome.object->index);
  EXPECT_EQ(static_cast<int>(scene->dscene.data.background.surface_shader & SHADER_MASK),
            active_hdr_dome.shader->id);

  /* Frame 2: insert a new early-sorting shader to trigger canonicalize_shaders() + light_manager
   * UPDATE_ALL; UpdateScene() must keep active_hdr_dome and never hijack background with
   * invisible_dome. */
  const int hdr_id_f1 = active_hdr_dome.shader->id;
  {
    const HdCycles::SceneLock lock(&hd_session);
    Shader *mat_a = make_diffuse_shader(
        scene, "/A_EarlyShader", make_float3(0.2f, 0.8f, 0.2f));
    mat_a->tag_used(scene);
    hd_session.MarkSceneOrderDirty();
    hd_session.UpdateScene();
    scene->device_update(hd_session.session->device.get(), progress);
  }

  EXPECT_EQ(active_hdr_dome.shader->id, hdr_id_f1 + 1);
  EXPECT_FALSE(invisible_dome.light->get_is_enabled());
  EXPECT_TRUE(active_hdr_dome.light->get_is_enabled());
  EXPECT_EQ(scene->background->get_shader(scene), active_hdr_dome.shader);
  EXPECT_EQ(scene->dscene.data.background.object_index, active_hdr_dome.object->index);
  EXPECT_EQ(static_cast<int>(scene->dscene.data.background.surface_shader & SHADER_MASK),
            active_hdr_dome.shader->id);
}

#endif /* CYCLES_HAS_HYDRA_SESSION */

CCL_NAMESPACE_END

#ifdef CYCLES_HYDRA_DETERMINISM_STANDALONE_MAIN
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
    std::printf("cycles_hydra_determinism_test: all tests passed\n");
    return 0;
  }
  std::printf("[  FAILED  ] %d assertion failures.\n", failures);
  return 1;
}
#endif
