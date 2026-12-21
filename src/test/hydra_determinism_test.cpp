/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef CYCLES_HYDRA_DETERMINISM_STANDALONE_MAIN
#  include <atomic>
#  include <cmath>
#  include <cstdio>
#  include <cstring>
#  include <iostream>
#  include <sstream>
#  include <stdexcept>
#  include <string>
#  include <thread>
#  include <vector>
#else
#  include <atomic>
#  include <stdexcept>
#  include <thread>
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
#  include "hydra/instancer.h"
#  include "hydra/material.h"
#  include "hydra/mesh.h"
#  include "hydra/render_buffer.h"
#  include "hydra/render_delegate.h"
#  include "hydra/render_pass.h"
#  include "hydra/session.h"

#  include <pxr/base/gf/matrix4d.h>
#  include <pxr/base/gf/vec2f.h>
#  include <pxr/base/gf/vec3f.h>
#  include <pxr/imaging/hd/geomSubsetSchema.h>
#  include <pxr/imaging/hd/instancedBySchema.h>
#  include <pxr/imaging/hd/instancerTopologySchema.h>
#  include <pxr/imaging/hd/legacyDisplayStyleSchema.h>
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
#  include <pxr/imaging/hd/renderPassState.h>
#  include <pxr/imaging/hd/retainedDataSource.h>
#  include <pxr/imaging/hd/retainedSceneIndex.h>
#  include <pxr/imaging/hd/rprimCollection.h>
#  include <pxr/imaging/hd/task.h>
#  include <pxr/imaging/hd/tokens.h>
#  include <pxr/imaging/hd/xformSchema.h>
#  include <pxr/imaging/pxOsd/tokens.h>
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

namespace {

class TestSyncTask : public PXR_NS::HdTask {
 public:
  TestSyncTask(PXR_NS::HdSceneDelegate * /*delegate*/, const PXR_NS::SdfPath &id)
      : PXR_NS::HdTask(id),
        _tags({PXR_NS::HdRenderTagTokens->geometry, PXR_NS::HdRenderTagTokens->render})
  {
  }

  void Sync(PXR_NS::HdSceneDelegate * /*delegate*/,
            PXR_NS::HdTaskContext * /*ctx*/,
            PXR_NS::HdDirtyBits * /*dirtyBits*/) override
  {
  }
  void Prepare(PXR_NS::HdTaskContext * /*ctx*/, PXR_NS::HdRenderIndex * /*ri*/) override {}
  void Execute(PXR_NS::HdTaskContext * /*ctx*/) override {}

  const PXR_NS::TfTokenVector &GetRenderTags() const override
  {
    return _tags;
  }

 private:
  PXR_NS::TfTokenVector _tags;
};

struct RetainedHydraHarness {
  std::unique_ptr<HdCycles::HdCyclesDelegate> delegate;
  std::unique_ptr<PXR_NS::HdRenderIndex> render_index;
  PXR_NS::HdRetainedSceneIndexRefPtr scene_index;
  PXR_NS::HdRprimCollection collection;
  PXR_NS::SdfPath task_path;

  RetainedHydraHarness()
      : collection(PXR_NS::HdTokens->geometry,
                   PXR_NS::HdReprSelector(PXR_NS::HdReprTokens->smoothHull)),
        task_path("/_test/SyncTask")
  {
    PXR_NS::HdRenderSettingsMap settings;
    settings[HdCycles::HdCyclesRenderSettingsTokens->device] = PXR_NS::VtValue(std::string("CPU"));
    settings[HdCycles::HdCyclesRenderSettingsTokens->threads] = PXR_NS::VtValue(2);
    delegate = std::make_unique<HdCycles::HdCyclesDelegate>(settings);
    render_index.reset(PXR_NS::HdRenderIndex::New(delegate.get(), {}));
    scene_index = PXR_NS::HdRetainedSceneIndex::New();

    const PXR_NS::TfTokenVector render_tags = {
        PXR_NS::HdRenderTagTokens->geometry, PXR_NS::HdRenderTagTokens->render};
    PXR_NS::HdContainerDataSourceHandle task_ds =
        PXR_NS::HdLegacyTaskSchema::Builder()
            .SetFactory(
                PXR_NS::HdRetainedTypedSampledDataSource<PXR_NS::HdLegacyTaskFactorySharedPtr>::New(
                    PXR_NS::HdMakeLegacyTaskFactory<TestSyncTask>()))
            .SetCollection(
                PXR_NS::HdRetainedTypedSampledDataSource<PXR_NS::HdRprimCollection>::New(
                    collection))
            .SetRenderTags(
                PXR_NS::HdRetainedTypedSampledDataSource<PXR_NS::TfTokenVector>::New(render_tags))
            .Build();
    scene_index->AddPrims(
        {{task_path,
          PXR_NS::HdPrimTypeTokens->task,
          PXR_NS::HdRetainedContainerDataSource::New(
              PXR_NS::HdLegacyTaskSchema::GetSchemaToken(), task_ds)}});

    render_index->InsertSceneIndex(scene_index, PXR_NS::SdfPath::AbsoluteRootPath(), false);
  }

  HdCycles::HdCyclesSession *hd_session() const
  {
    return static_cast<HdCycles::HdCyclesSession *>(delegate->GetRenderParam());
  }

  Scene *scene() const
  {
    return hd_session()->session->scene.get();
  }

  void sync_all()
  {
    render_index->EnqueueCollectionToSync(collection);
    PXR_NS::HdTaskContext ctx;
    PXR_NS::HdTaskSharedPtrVector tasks;
    if (PXR_NS::HdTaskSharedPtr const &task = render_index->GetTask(task_path)) {
      tasks.push_back(task);
    }
    render_index->SyncAll(&tasks, &ctx);
    delegate->CommitResources(&render_index->GetChangeTracker());
  }
};

PXR_NS::HdContainerDataSourceHandle make_preview_material_ds(const PXR_NS::GfVec3f &diffuse_color,
                                                             const float displacement = 0.0f)
{
  using namespace PXR_NS;
  std::vector<TfToken> param_names;
  std::vector<HdDataSourceBaseHandle> param_values;
  param_names.push_back(TfToken("diffuseColor"));
  param_values.push_back(
      HdMaterialNodeParameterSchema::Builder()
          .SetValue(HdRetainedTypedSampledDataSource<GfVec3f>::New(diffuse_color))
          .Build());
  if (displacement != 0.0f) {
    param_names.push_back(TfToken("displacement"));
    param_values.push_back(
        HdMaterialNodeParameterSchema::Builder()
            .SetValue(HdRetainedTypedSampledDataSource<float>::New(displacement))
            .Build());
  }

  HdContainerDataSourceHandle params_ds = HdRetainedContainerDataSource::New(
      param_names.size(), param_names.data(), param_values.data());

  HdContainerDataSourceHandle node_ds =
      HdMaterialNodeSchema::Builder()
          .SetNodeIdentifier(HdRetainedTypedSampledDataSource<TfToken>::New(
              TfToken("UsdPreviewSurface")))
          .SetParameters(params_ds)
          .Build();

  const TfToken node_key("/Surface");
  HdDataSourceBaseHandle node_val = node_ds;
  HdContainerDataSourceHandle nodes_ds =
      HdRetainedContainerDataSource::New(1, &node_key, &node_val);

  std::vector<TfToken> term_names;
  std::vector<HdDataSourceBaseHandle> term_vals;
  term_names.push_back(HdMaterialTerminalTokens->surface);
  term_vals.push_back(
      HdMaterialConnectionSchema::Builder()
          .SetUpstreamNodePath(HdRetainedTypedSampledDataSource<TfToken>::New(node_key))
          .SetUpstreamNodeOutputName(HdRetainedTypedSampledDataSource<TfToken>::New(
              TfToken("surface")))
          .Build());
  if (displacement != 0.0f) {
    term_names.push_back(HdMaterialTerminalTokens->displacement);
    term_vals.push_back(
        HdMaterialConnectionSchema::Builder()
            .SetUpstreamNodePath(HdRetainedTypedSampledDataSource<TfToken>::New(node_key))
            .SetUpstreamNodeOutputName(HdRetainedTypedSampledDataSource<TfToken>::New(
                TfToken("displacement")))
            .Build());
  }
  HdContainerDataSourceHandle terminals_ds = HdRetainedContainerDataSource::New(
      term_names.size(), term_names.data(), term_vals.data());

  HdContainerDataSourceHandle network_ds =
      HdMaterialNetworkSchema::Builder()
          .SetNodes(nodes_ds)
          .SetTerminals(terminals_ds)
          .Build();

  const TfToken ctx_key = HdMaterialSchemaTokens->universalRenderContext;
  HdDataSourceBaseHandle ctx_val = network_ds;
  HdContainerDataSourceHandle mat_ds =
      HdRetainedContainerDataSource::New(1, &ctx_key, &ctx_val);

  return HdRetainedContainerDataSource::New(HdMaterialSchema::GetSchemaToken(), mat_ds);
}

PXR_NS::HdContainerDataSourceHandle make_material_bindings_ds(const PXR_NS::SdfPath &mat_path)
{
  using namespace PXR_NS;
  HdContainerDataSourceHandle binding =
      HdMaterialBindingSchema::Builder()
          .SetPath(HdRetainedTypedSampledDataSource<SdfPath>::New(mat_path))
          .Build();
  const TfToken purpose = HdMaterialBindingsSchemaTokens->allPurpose;
  HdDataSourceBaseHandle val = binding;
  return HdRetainedContainerDataSource::New(1, &purpose, &val);
}

class MutableVec3fArrayDataSource final : public PXR_NS::HdTypedSampledDataSource<PXR_NS::VtVec3fArray> {
 public:
  HD_DECLARE_DATASOURCE(MutableVec3fArrayDataSource);

  explicit MutableVec3fArrayDataSource(PXR_NS::VtVec3fArray value) : _value(std::move(value)) {}

  void SetValue(PXR_NS::VtVec3fArray value)
  {
    _value = std::move(value);
  }

  PXR_NS::VtValue GetValue(Time /*shutterOffset*/) override
  {
    return PXR_NS::VtValue(_value);
  }

  PXR_NS::VtVec3fArray GetTypedValue(Time /*shutterOffset*/) override
  {
    return _value;
  }

  bool GetContributingSampleTimesForInterval(Time /*startTime*/,
                                             Time /*endTime*/,
                                             std::vector<Time> * /*outSampleTimes*/) override
  {
    return false;
  }

 private:
  PXR_NS::VtVec3fArray _value;
};

PXR_NS::HdContainerDataSourceHandle make_cube_mesh_ds(
    const PXR_NS::SdfPath &mat_path,
    const PXR_NS::TfToken &subdiv_scheme,
    const int refine_level,
    const PXR_NS::GfVec3f &display_color,
    MutableVec3fArrayDataSource::Handle *out_color_ds = nullptr)
{
  using namespace PXR_NS;
  const VtIntArray counts = {4, 4, 4, 4, 4, 4};
  const VtIntArray indices = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 5, 4,
                              1, 2, 6, 5, 2, 3, 7, 6, 3, 0, 4, 7};
  const VtVec3fArray points = {
      GfVec3f(-0.5f, -0.5f, -0.5f), GfVec3f(0.5f, -0.5f, -0.5f),
      GfVec3f(0.5f, 0.5f, -0.5f),   GfVec3f(-0.5f, 0.5f, -0.5f),
      GfVec3f(-0.5f, -0.5f, 0.5f),  GfVec3f(0.5f, -0.5f, 0.5f),
      GfVec3f(0.5f, 0.5f, 0.5f),    GfVec3f(-0.5f, 0.5f, 0.5f),
  };

  HdContainerDataSourceHandle topo_ds =
      HdMeshTopologySchema::Builder()
          .SetFaceVertexCounts(HdRetainedTypedSampledDataSource<VtIntArray>::New(counts))
          .SetFaceVertexIndices(HdRetainedTypedSampledDataSource<VtIntArray>::New(indices))
          .SetOrientation(HdRetainedTypedSampledDataSource<TfToken>::New(HdTokens->rightHanded))
          .Build();

  HdContainerDataSourceHandle mesh_ds =
      HdMeshSchema::Builder()
          .SetTopology(topo_ds)
          .SetSubdivisionScheme(HdRetainedTypedSampledDataSource<TfToken>::New(subdiv_scheme))
          .Build();

  HdContainerDataSourceHandle display_style_ds =
      HdLegacyDisplayStyleSchema::Builder()
          .SetRefineLevel(HdRetainedTypedSampledDataSource<int>::New(refine_level))
          .Build();

  HdContainerDataSourceHandle points_pv =
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(points))
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->vertex))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->point))
          .Build();

  VtVec3fArray colors = {display_color};
  auto color_ds = MutableVec3fArrayDataSource::New(colors);
  if (out_color_ds) {
    *out_color_ds = color_ds;
  }
  HdContainerDataSourceHandle color_pv =
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(color_ds)
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->constant))
          .SetRole(HdRetainedTypedSampledDataSource<TfToken>::New(HdPrimvarRoleTokens->color))
          .Build();

  const TfToken pv_names[2] = {HdTokens->points, HdTokens->displayColor};
  HdDataSourceBaseHandle pv_vals[2] = {points_pv, color_pv};
  HdContainerDataSourceHandle primvars_ds =
      HdRetainedContainerDataSource::New(2, pv_names, pv_vals);

  HdContainerDataSourceHandle xform_ds =
      HdXformSchema::Builder()
          .SetMatrix(HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))
          .Build();

  std::vector<TfToken> names = {
      HdMeshSchema::GetSchemaToken(),
      HdLegacyDisplayStyleSchema::GetSchemaToken(),
      HdPrimvarsSchema::GetSchemaToken(),
      HdXformSchema::GetSchemaToken(),
  };
  std::vector<HdDataSourceBaseHandle> vals = {
      mesh_ds,
      display_style_ds,
      primvars_ds,
      xform_ds,
  };
  if (!mat_path.IsEmpty()) {
    names.push_back(HdMaterialBindingsSchema::GetSchemaToken());
    vals.push_back(make_material_bindings_ds(mat_path));
  }
  return HdRetainedContainerDataSource::New(names.size(), names.data(), vals.data());
}

PXR_NS::HdContainerDataSourceHandle make_geom_subset_ds(const PXR_NS::VtIntArray &face_indices,
                                                        const PXR_NS::SdfPath &mat_path)
{
  using namespace PXR_NS;
  HdContainerDataSourceHandle subset_ds =
      HdGeomSubsetSchema::Builder()
          .SetType(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdGeomSubsetSchemaTokens->typeFaceSet))
          .SetIndices(HdRetainedTypedSampledDataSource<VtIntArray>::New(face_indices))
          .Build();
  const TfToken names[2] = {
      HdGeomSubsetSchema::GetSchemaToken(),
      HdMaterialBindingsSchema::GetSchemaToken(),
  };
  HdDataSourceBaseHandle vals[2] = {subset_ds, make_material_bindings_ds(mat_path)};
  return HdRetainedContainerDataSource::New(2, names, vals);
}

PXR_NS::HdContainerDataSourceHandle make_instancer_ds(
    const PXR_NS::SdfPath &proto_path,
    const PXR_NS::VtVec3fArray &translations,
    const PXR_NS::VtVec3fArray *scales,
    const PXR_NS::SdfPath &instanced_by_path = PXR_NS::SdfPath())
{
  using namespace PXR_NS;
  VtArray<SdfPath> protos = {proto_path};
  VtIntArray proto_indices;
  for (size_t i = 0; i < translations.size(); ++i) {
    proto_indices.push_back(static_cast<int>(i));
  }
  HdDataSourceBaseHandle idx_elem =
      HdRetainedTypedSampledDataSource<VtIntArray>::New(proto_indices);
  HdVectorDataSourceHandle indices_vec = HdRetainedSmallVectorDataSource::New(1, &idx_elem);

  HdContainerDataSourceHandle topo_ds =
      HdInstancerTopologySchema::Builder()
          .SetPrototypes(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(protos))
          .SetInstanceIndices(indices_vec)
          .Build();

  std::vector<TfToken> pv_names;
  std::vector<HdDataSourceBaseHandle> pv_vals;
  pv_names.push_back(HdInstancerTokens->instanceTranslations);
  pv_vals.push_back(
      HdPrimvarSchema::Builder()
          .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(translations))
          .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
              HdPrimvarSchemaTokens->instance))
          .Build());
  if (scales) {
    pv_names.push_back(HdInstancerTokens->instanceScales);
    pv_vals.push_back(
        HdPrimvarSchema::Builder()
            .SetPrimvarValue(HdRetainedTypedSampledDataSource<VtVec3fArray>::New(*scales))
            .SetInterpolation(HdRetainedTypedSampledDataSource<TfToken>::New(
                HdPrimvarSchemaTokens->instance))
            .Build());
  }
  HdContainerDataSourceHandle primvars_ds =
      HdRetainedContainerDataSource::New(pv_names.size(), pv_names.data(), pv_vals.data());

  HdContainerDataSourceHandle xform_ds =
      HdXformSchema::Builder()
          .SetMatrix(HdRetainedTypedSampledDataSource<GfMatrix4d>::New(GfMatrix4d(1.0)))
          .Build();

  std::vector<TfToken> names = {
      HdInstancerTopologySchema::GetSchemaToken(),
      HdPrimvarsSchema::GetSchemaToken(),
      HdXformSchema::GetSchemaToken(),
  };
  std::vector<HdDataSourceBaseHandle> vals = {topo_ds, primvars_ds, xform_ds};
  if (!instanced_by_path.IsEmpty()) {
    VtArray<SdfPath> parent_paths = {instanced_by_path};
    HdContainerDataSourceHandle instanced_by_ds =
        HdInstancedBySchema::Builder()
            .SetPaths(HdRetainedTypedSampledDataSource<VtArray<SdfPath>>::New(parent_paths))
            .Build();
    names.push_back(HdInstancedBySchema::GetSchemaToken());
    vals.push_back(instanced_by_ds);
  }
  return HdRetainedContainerDataSource::New(names.size(), names.data(), vals.data());
}

}  // namespace

TEST(HydraDeterminism, GeomSubsetsShaderRefCountAndConcurrentSync)
{
  using namespace PXR_NS;
  RetainedHydraHarness h;

  const SdfPath mat_base("/Mat/Base");
  const SdfPath mat_sub_a("/Mat/SubA");
  const SdfPath mat_sub_b("/Mat/SubB");
  const SdfPath mesh_path("/World/SubsetMesh");
  const SdfPath subset_path("/World/SubsetMesh/Sub0");

  h.scene_index->AddPrims({
      {mat_base, HdPrimTypeTokens->material, make_preview_material_ds(GfVec3f(0.8f, 0.2f, 0.1f))},
      {mat_sub_a, HdPrimTypeTokens->material, make_preview_material_ds(GfVec3f(0.1f, 0.8f, 0.2f))},
      {mat_sub_b, HdPrimTypeTokens->material, make_preview_material_ds(GfVec3f(0.1f, 0.2f, 0.9f))},
  });
  h.sync_all();

  auto *sprim_base = static_cast<const HdCycles::HdCyclesMaterial *>(
      h.render_index->GetSprim(HdPrimTypeTokens->material, mat_base));
  auto *sprim_a = static_cast<const HdCycles::HdCyclesMaterial *>(
      h.render_index->GetSprim(HdPrimTypeTokens->material, mat_sub_a));
  auto *sprim_b = static_cast<const HdCycles::HdCyclesMaterial *>(
      h.render_index->GetSprim(HdPrimTypeTokens->material, mat_sub_b));
  EXPECT_TRUE(sprim_base && sprim_a && sprim_b);
  if (!sprim_base || !sprim_a || !sprim_b) {
    return;
  }

  Shader *shader_base = sprim_base->GetCyclesShader();
  Shader *shader_a = sprim_a->GetCyclesShader();
  Shader *shader_b = sprim_b->GetCyclesShader();
  EXPECT_TRUE(shader_base && shader_a && shader_b);
  EXPECT_NE(shader_base, shader_a);
  EXPECT_NE(shader_a, shader_b);

  const int base_rc0 = shader_base->reference_count();
  const int sub_a_rc0 = shader_a->reference_count();
  const int sub_b_rc0 = shader_b->reference_count();
  EXPECT_EQ(base_rc0, 0);
  EXPECT_EQ(sub_a_rc0, 0);
  EXPECT_EQ(sub_b_rc0, 0);

  /* Sync 1: single mesh with geomSubset bound to Mat/SubA. */
  h.scene_index->AddPrims({
      {mesh_path,
       HdPrimTypeTokens->mesh,
       make_cube_mesh_ds(mat_base, PxOsdOpenSubdivTokens->none, 0, GfVec3f(1, 1, 1))},
      {subset_path, HdPrimTypeTokens->geomSubset, make_geom_subset_ds({0, 1, 2}, mat_sub_a)},
  });
  h.sync_all();

  EXPECT_EQ(shader_base->reference_count(), base_rc0 + 1);
  EXPECT_EQ(shader_a->reference_count(), sub_a_rc0 + 1);
  EXPECT_EQ(shader_b->reference_count(), sub_b_rc0);

  /* Sync 2: rebind geomSubset from Mat/SubA -> Mat/SubB and dirty topology. */
  h.scene_index->AddPrims({
      {subset_path, HdPrimTypeTokens->geomSubset, make_geom_subset_ds({0, 1, 2}, mat_sub_b)},
  });
  h.scene_index->DirtyPrims({{mesh_path, HdDataSourceLocatorSet(HdMeshSchema::GetTopologyLocator())}});
  h.sync_all();

  EXPECT_EQ(shader_base->reference_count(), base_rc0 + 1);
  EXPECT_EQ(shader_a->reference_count(), sub_a_rc0);
  EXPECT_EQ(shader_b->reference_count(), sub_b_rc0 + 1);

  /* Remove mesh + flush deferred nodes: refcounts must return to exact baseline. */
  h.scene_index->RemovePrims({subset_path, mesh_path});
  h.sync_all();

  EXPECT_EQ(shader_base->reference_count(), base_rc0);
  EXPECT_EQ(shader_a->reference_count(), sub_a_rc0);
  EXPECT_EQ(shader_b->reference_count(), sub_b_rc0);

  /* Concurrent multi-mesh sync sharing subset shaders across TBB workers. */
  constexpr int kNumMeshes = 16;
  HdRetainedSceneIndex::AddedPrimEntries add_entries;
  for (int i = 0; i < kNumMeshes; ++i) {
    const SdfPath mp("/World/ParMesh_" + std::to_string(i));
    const SdfPath sp = mp.AppendChild(TfToken("Sub0"));
    add_entries.push_back(
        {mp,
         HdPrimTypeTokens->mesh,
         make_cube_mesh_ds(mat_base, PxOsdOpenSubdivTokens->none, 0, GfVec3f(1, 1, 1))});
    add_entries.push_back(
        {sp, HdPrimTypeTokens->geomSubset, make_geom_subset_ds({0, 1}, (i % 2 == 0) ? mat_sub_a : mat_sub_b)});
  }
  h.scene_index->AddPrims(add_entries);
  h.sync_all();

  EXPECT_EQ(shader_base->reference_count(), base_rc0 + kNumMeshes);
  EXPECT_EQ(shader_a->reference_count(), sub_a_rc0 + kNumMeshes / 2);
  EXPECT_EQ(shader_b->reference_count(), sub_b_rc0 + kNumMeshes / 2);

  /* Swap every mesh's subset material concurrently. */
  HdRetainedSceneIndex::AddedPrimEntries swap_entries;
  HdSceneIndexObserver::DirtiedPrimEntries dirty_entries;
  for (int i = 0; i < kNumMeshes; ++i) {
    const SdfPath mp("/World/ParMesh_" + std::to_string(i));
    const SdfPath sp = mp.AppendChild(TfToken("Sub0"));
    swap_entries.push_back(
        {sp, HdPrimTypeTokens->geomSubset, make_geom_subset_ds({0, 1}, (i % 2 == 0) ? mat_sub_b : mat_sub_a)});
    dirty_entries.push_back({mp, HdDataSourceLocatorSet(HdMeshSchema::GetTopologyLocator())});
  }
  h.scene_index->AddPrims(swap_entries);
  h.scene_index->DirtyPrims(dirty_entries);
  h.sync_all();

  EXPECT_EQ(shader_base->reference_count(), base_rc0 + kNumMeshes);
  EXPECT_EQ(shader_a->reference_count(), sub_a_rc0 + kNumMeshes / 2);
  EXPECT_EQ(shader_b->reference_count(), sub_b_rc0 + kNumMeshes / 2);

  /* Remove all parallel meshes and verify zero leaked refcounts. */
  HdSceneIndexObserver::RemovedPrimEntries rem_entries;
  for (int i = 0; i < kNumMeshes; ++i) {
    rem_entries.push_back({SdfPath("/World/ParMesh_" + std::to_string(i))});
  }
  h.scene_index->RemovePrims(rem_entries);
  h.sync_all();

  EXPECT_EQ(shader_base->reference_count(), base_rc0);
  EXPECT_EQ(shader_a->reference_count(), sub_a_rc0);
  EXPECT_EQ(shader_b->reference_count(), sub_b_rc0);
}

TEST(HydraDeterminism, InstancerSyncPrimvarsClearsRemovedPrimvars)
{
  using namespace PXR_NS;
  RetainedHydraHarness h;

  const SdfPath inst_path("/World/Inst");
  const SdfPath proto_path("/World/Proto");

  const VtVec3fArray translations = {GfVec3f(10.0f, 0.0f, 0.0f)};
  const VtVec3fArray scales = {GfVec3f(2.0f, 3.0f, 4.0f)};

  h.scene_index->AddPrims({
      {inst_path, HdPrimTypeTokens->instancer, make_instancer_ds(proto_path, translations, &scales)},
  });
  HdInstancer::_SyncInstancerAndParents(*h.render_index, inst_path);

  auto *instancer = static_cast<HdCycles::HdCyclesInstancer *>(
      h.render_index->GetInstancer(inst_path));
  EXPECT_NE(instancer, nullptr);
  if (!instancer) {
    return;
  }

  const VtMatrix4dArray xf1 = instancer->ComputeInstanceTransforms(proto_path);
  EXPECT_EQ(xf1.size(), 1u);
  if (xf1.size() == 1u) {
    EXPECT_NEAR(xf1[0][0][0], 2.0, 1e-5);
    EXPECT_NEAR(xf1[0][1][1], 3.0, 1e-5);
    EXPECT_NEAR(xf1[0][2][2], 4.0, 1e-5);
    EXPECT_NEAR(xf1[0][3][0], 10.0, 1e-5);
  }

  /* Remove instanceScales primvar and re-sync. */
  h.scene_index->AddPrims({
      {inst_path, HdPrimTypeTokens->instancer, make_instancer_ds(proto_path, translations, nullptr)},
  });
  h.scene_index->DirtyPrims({{inst_path, HdDataSourceLocatorSet(HdPrimvarsSchema::GetDefaultLocator())}});
  HdInstancer::_SyncInstancerAndParents(*h.render_index, inst_path);

  const VtMatrix4dArray xf2 = instancer->ComputeInstanceTransforms(proto_path);
  EXPECT_EQ(xf2.size(), 1u);
  if (xf2.size() == 1u) {
    EXPECT_NEAR(xf2[0][0][0], 1.0, 1e-5);
    EXPECT_NEAR(xf2[0][1][1], 1.0, 1e-5);
    EXPECT_NEAR(xf2[0][2][2], 1.0, 1e-5);
    EXPECT_NEAR(xf2[0][3][0], 10.0, 1e-5);
  }
}

TEST(HydraDeterminism, InstancerParentSyncedViaInstancedBySchema)
{
  using namespace PXR_NS;
  RetainedHydraHarness h;

  const SdfPath parent_path("/World/ParentInst");
  const SdfPath child_path("/World/ChildInst");
  const SdfPath proto_path("/World/Proto");

  const VtVec3fArray parent_translations = {GfVec3f(100.0f, 0.0f, 0.0f)};
  const VtVec3fArray child_translations = {GfVec3f(5.0f, 0.0f, 0.0f)};

  /* Add child initially without instancedBy and sync it so GetParentId() is empty;
   * then publish HdInstancedBySchema pointing to the unsynced parent instancer. */
  h.scene_index->AddPrims({
      {parent_path,
       HdPrimTypeTokens->instancer,
       make_instancer_ds(child_path, parent_translations, nullptr)},
      {child_path,
       HdPrimTypeTokens->instancer,
       make_instancer_ds(proto_path, child_translations, nullptr)},
  });
  HdInstancer::_SyncInstancerAndParents(*h.render_index, child_path);

  auto *child_instancer = static_cast<HdCycles::HdCyclesInstancer *>(
      h.render_index->GetInstancer(child_path));
  EXPECT_NE(child_instancer, nullptr);
  if (!child_instancer) {
    return;
  }
  EXPECT_TRUE(child_instancer->GetParentId().IsEmpty());

  /* Now attach HdInstancedBySchema on child pointing to parent (parent still unsynced). */
  h.scene_index->AddPrims({
      {child_path,
       HdPrimTypeTokens->instancer,
       make_instancer_ds(proto_path, child_translations, nullptr, parent_path)},
  });

  const VtMatrix4dArray xf = child_instancer->ComputeInstanceTransforms(proto_path);
  EXPECT_EQ(xf.size(), 1u);
  if (xf.size() == 1u) {
    /* Composed world transform must include parent's +100 translation + child's +5 = +105. */
    EXPECT_NEAR(xf[0][3][0], 105.0, 1e-5);
  }
}

TEST(HydraDeterminism, SubdivisionAndDisplacementPrimvarOnlyDirtyRetainsGeometry)
{
  using namespace PXR_NS;
  RetainedHydraHarness h;

  const SdfPath subd_path("/World/SubdCube");
  MutableVec3fArrayDataSource::Handle subd_color_ds;
  h.scene_index->AddPrims({
      {subd_path,
       HdPrimTypeTokens->mesh,
       make_cube_mesh_ds(SdfPath(),
                         PxOsdOpenSubdivTokens->catmullClark,
                         2,
                         GfVec3f(0.8f, 0.2f, 0.2f),
                         &subd_color_ds)},
  });
  h.sync_all();

  Mesh *subd_mesh = nullptr;
  for (Geometry *g : h.scene()->geometry) {
    if (g->is_mesh() && g->name == ustring(subd_path.GetString())) {
      subd_mesh = static_cast<Mesh *>(g);
      break;
    }
  }
  EXPECT_NE(subd_mesh, nullptr);
  if (!subd_mesh) {
    return;
  }
  EXPECT_EQ(subd_mesh->get_subdivision_type(), Mesh::SUBDIVISION_CATMULL_CLARK);
  EXPECT_EQ(subd_mesh->get_num_subd_faces(), 6u);
  Attribute *subd_p_before = subd_mesh->subd_attributes.find(ATTR_STD_POSITION);
  EXPECT_TRUE(subd_p_before && subd_p_before->size == 8);

  /* Sync 2: edit ONLY displayColor primvar and dirty ONLY displayColor (DirtyPrimvar, NOT topology/points). */
  subd_color_ds->SetValue({GfVec3f(0.2f, 0.9f, 0.3f)});
  h.scene_index->DirtyPrims(
      {{subd_path,
        HdDataSourceLocatorSet(HdPrimvarsSchema::GetDefaultLocator().Append(HdTokens->displayColor))}});
  h.sync_all();

  EXPECT_EQ(subd_mesh->get_subdivision_type(), Mesh::SUBDIVISION_CATMULL_CLARK);
  EXPECT_EQ(subd_mesh->get_num_subd_faces(), 6u);
  Attribute *subd_p_after = subd_mesh->subd_attributes.find(ATTR_STD_POSITION);
  EXPECT_TRUE(subd_p_after && subd_p_after->size == 8);
  if (subd_p_after && subd_p_after->size == 8) {
    const packed_float3 *verts = subd_p_after->data<packed_float3>();
    EXPECT_NEAR(verts[0].x, -0.5f, 1e-5f);
    EXPECT_NEAR(verts[0].y, -0.5f, 1e-5f);
    EXPECT_NEAR(verts[0].z, -0.5f, 1e-5f);
  }

  /* Also verify non-subdivided mesh with true displacement shader. */
  const SdfPath disp_mat_path("/Mat/TrueDisp");
  const SdfPath disp_mesh_path("/World/DispCube");
  h.scene_index->AddPrims({
      {disp_mat_path,
       HdPrimTypeTokens->material,
       make_preview_material_ds(GfVec3f(0.5f, 0.5f, 0.5f), 0.25f)},
  });
  h.sync_all();
  auto *disp_mat = static_cast<const HdCycles::HdCyclesMaterial *>(
      h.render_index->GetSprim(HdPrimTypeTokens->material, disp_mat_path));
  EXPECT_TRUE(disp_mat && disp_mat->GetCyclesShader());
  if (disp_mat && disp_mat->GetCyclesShader()) {
    const HdCycles::SceneLock lock(h.hd_session());
    disp_mat->GetCyclesShader()->set_displacement_method(DISPLACE_TRUE);
    disp_mat->GetCyclesShader()->tag_update(lock.scene);
  }

  MutableVec3fArrayDataSource::Handle disp_color_ds;
  h.scene_index->AddPrims({
      {disp_mesh_path,
       HdPrimTypeTokens->mesh,
       make_cube_mesh_ds(disp_mat_path,
                         PxOsdOpenSubdivTokens->none,
                         0,
                         GfVec3f(0.5f, 0.5f, 0.5f),
                         &disp_color_ds)},
  });
  h.sync_all();

  Mesh *disp_mesh = nullptr;
  for (Geometry *g : h.scene()->geometry) {
    if (g->is_mesh() && g->name == ustring(disp_mesh_path.GetString())) {
      disp_mesh = static_cast<Mesh *>(g);
      break;
    }
  }
  EXPECT_NE(disp_mesh, nullptr);
  if (!disp_mesh) {
    return;
  }
  EXPECT_TRUE(disp_mesh->has_true_displacement());
  EXPECT_EQ(disp_mesh->num_triangles(), 12u);
  EXPECT_EQ(disp_mesh->num_verts(), 8u);

  /* Dirty ONLY displayColor (DirtyPrimvar) on the true-displacement mesh. */
  disp_color_ds->SetValue({GfVec3f(0.9f, 0.1f, 0.9f)});
  h.scene_index->DirtyPrims(
      {{disp_mesh_path,
        HdDataSourceLocatorSet(HdPrimvarsSchema::GetDefaultLocator().Append(HdTokens->displayColor))}});
  h.sync_all();

  EXPECT_EQ(disp_mesh->num_triangles(), 12u);
  EXPECT_EQ(disp_mesh->num_verts(), 8u);
}

TEST(HydraDeterminism, KernelLoadGuardAndRenderPassSkipsResetDuringKernelLoad)
{
  using namespace PXR_NS;
  RetainedHydraHarness h;
  Scene *scene = h.scene();
  Session *session = h.hd_session()->session;

  EXPECT_FALSE(scene->is_loading_kernels());

  HdRenderPassSharedPtr render_pass =
      h.delegate->CreateRenderPass(h.render_index.get(), h.collection);
  EXPECT_TRUE(render_pass != nullptr);
  if (!render_pass) {
    return;
  }

  HdRenderPassStateSharedPtr pass_state = std::make_shared<HdRenderPassState>();
  pass_state->SetViewport(GfVec4d(0.0, 0.0, 64.0, 64.0));

  /* 1. Normal scope: loading_kernels_ is true and mutex is unlocked inside guard;
   * HdCyclesRenderPass::_Execute must NOT trigger a full reset during this window. */
  unsigned int cam_before = 0;
  unsigned int full_before = 0;
  HdCycles::GetResetCounts(cam_before, full_before);

  scene->mutex.lock();
  {
    const Scene::ScopedKernelLoadGuard guard(scene);
    EXPECT_TRUE(scene->is_loading_kernels());

    /* Mutex must be unlocked during load_kernels(). */
    const bool locked_during_guard = scene->mutex.try_lock();
    EXPECT_TRUE(locked_during_guard);
    if (locked_during_guard) {
      scene->mutex.unlock();
    }

    /* Execute render pass during the load_kernels() unlock window. */
    render_pass->Execute(pass_state, {});

    unsigned int cam_during = 0;
    unsigned int full_during = 0;
    HdCycles::GetResetCounts(cam_during, full_during);
    EXPECT_EQ(full_during, full_before);
    EXPECT_EQ(cam_during, cam_before);
  }
  /* After guard exits: loading_kernels_ is false and mutex is held again. */
  EXPECT_FALSE(scene->is_loading_kernels());
  scene->mutex.unlock();

  /* 2. Early-return unwind resets loading_kernels_ to false and re-locks mutex. */
  auto early_return_fn = [scene]() {
    const Scene::ScopedKernelLoadGuard guard(scene);
    EXPECT_TRUE(scene->is_loading_kernels());
    return;
  };
  scene->mutex.lock();
  early_return_fn();
  EXPECT_FALSE(scene->is_loading_kernels());
  scene->mutex.unlock();

  /* 3. Exception unwind resets loading_kernels_ to false and re-locks mutex. */
  scene->mutex.lock();
  bool caught = false;
  try {
    const Scene::ScopedKernelLoadGuard guard(scene);
    EXPECT_TRUE(scene->is_loading_kernels());
    throw std::runtime_error("simulated kernel load failure");
  }
  catch (const std::runtime_error &) {
    caught = true;
  }
  EXPECT_TRUE(caught);
  EXPECT_FALSE(scene->is_loading_kernels());
  scene->mutex.unlock();

  /* 4. Attribution control: once loading_kernels_ is false, _Execute on the dirty
   * scene DOES trigger the expected full reset. */
  render_pass->Execute(pass_state, {});
  unsigned int cam_after = 0;
  unsigned int full_after = 0;
  HdCycles::GetResetCounts(cam_after, full_after);
  EXPECT_EQ(full_after, full_before + 1);
  session->cancel(true);
}

TEST(HydraDeterminism, ThreadSafeNeedAttributeForGeometrySnapshot)
{
  const SessionParams params = make_cpu_headless_params();
  if (params.device.type == DEVICE_NONE) {
    return;
  }

  HdCycles::HdCyclesSession hd_session(params);
  Scene *scene = hd_session.session->scene.get();

  Shader *mesh_shader = nullptr;
  Shader *global_shader = nullptr;
  Mesh *mesh = nullptr;
  {
    const HdCycles::SceneLock lock(&hd_session);
    mesh_shader = make_diffuse_shader(scene, "/World/MeshShader", make_float3(0.5f, 0.5f, 0.5f));
    mesh_shader->attributes.add(ATTR_STD_UV);
    mesh_shader->attributes.add(ustring("custom_mesh_attr"));

    global_shader = make_constant_bg_shader(
        scene, "/World/GlobalShader", make_float3(0.2f, 0.2f, 0.2f));
    global_shader->global_attributes.add(ustring("global_raycast_attr"));

    mesh = make_triangle_mesh(scene, "/World/AttrMesh", mesh_shader);
    hd_session.RefreshGlobalAttributesLocked(scene);
  }

  /* Query geometry shader attributes and global shader attributes via snapshot. */
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(mesh, ATTR_STD_NONE));
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(mesh, ustring()));
  EXPECT_TRUE(hd_session.NeedAttributeForGeometry(mesh, ATTR_STD_UV));
  EXPECT_TRUE(hd_session.NeedAttributeForGeometry(mesh, ustring("custom_mesh_attr")));
  EXPECT_TRUE(hd_session.NeedAttributeForGeometry(mesh, ustring("global_raycast_attr")));
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(mesh, ustring("nonexistent_attr")));

  /* Verify PASS_UV global standard attribute even when geom's own shader drops ATTR_STD_UV. */
  {
    const HdCycles::SceneLock lock(&hd_session);
    mesh_shader->attributes.clear();
    mesh_shader->attributes.add(ustring("custom_mesh_attr"));
    hd_session.RefreshGlobalAttributesLocked(scene);
  }
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(mesh, ATTR_STD_UV));
  {
    const HdCycles::SceneLock lock(&hd_session);
    Pass *uv_pass = scene->create_node<Pass>();
    uv_pass->set_type(PASS_UV);
    uv_pass->set_name(ustring("uv"));
    hd_session.MarkGlobalAttributesDirty();
    hd_session.EnsureGlobalAttributesLocked(scene);
  }
  EXPECT_TRUE(hd_session.NeedAttributeForGeometry(mesh, ATTR_STD_UV));

  /* Verify snapshot updates when a global shader's global_attributes change. */
  {
    const HdCycles::SceneLock lock(&hd_session);
    global_shader->global_attributes.clear();
    global_shader->global_attributes.add(ustring("global_raycast_attr_v2"));
    hd_session.MarkGlobalAttributesDirty();
    hd_session.EnsureGlobalAttributesLocked(scene);
  }
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(mesh, ustring("global_raycast_attr")));
  EXPECT_TRUE(hd_session.NeedAttributeForGeometry(mesh, ustring("global_raycast_attr_v2")));

  /* Concurrency check: parallel Phase-2 readers query NeedAttributeForGeometry while
   * a writer mutates scene->shaders under SceneLock and refreshes the snapshot. */
  std::atomic<bool> stop{false};
  std::atomic<int> reader_errors{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&]() {
      while (!stop.load(std::memory_order_acquire)) {
        if (!hd_session.NeedAttributeForGeometry(mesh, ustring("custom_mesh_attr"))) {
          reader_errors.fetch_add(1, std::memory_order_relaxed);
        }
        if (!hd_session.NeedAttributeForGeometry(mesh, ATTR_STD_UV)) {
          reader_errors.fetch_add(1, std::memory_order_relaxed);
        }
        if (hd_session.NeedAttributeForGeometry(mesh, ustring("never_requested"))) {
          reader_errors.fetch_add(1, std::memory_order_relaxed);
        }
        (void)hd_session.NeedAttributeForGeometry(mesh, ustring("global_raycast_attr_v2"));
      }
    });
  }

  for (int iter = 0; iter < 64; ++iter) {
    const HdCycles::SceneLock lock(&hd_session);
    Shader *extra = make_diffuse_shader(
        scene, ("/World/ChurnShader_" + std::to_string(iter)).c_str(), make_float3(0.1f, 0.1f, 0.1f));
    extra->global_attributes.add(ustring("churn_attr_" + std::to_string(iter % 4)));
    hd_session.RefreshGlobalAttributesLocked(scene);
  }
  stop.store(true, std::memory_order_release);
  for (std::thread &th : readers) {
    th.join();
  }
  EXPECT_EQ(reader_errors.load(), 0);
}

TEST(HydraDeterminism, GlobalAttrSnapshotRefreshesViaShaderRevisionAndIsolatesPerShaderReads)
{
  const SessionParams params = make_cpu_headless_params();
  if (params.device.type == DEVICE_NONE) {
    return;
  }

  HdCycles::HdCyclesSession hd_session(params);
  Scene *scene = hd_session.session->scene.get();

  Shader *mesh_shader = nullptr;
  Shader *other_shader = nullptr;
  Shader *raycast_shader = nullptr;
  Mesh *mesh = nullptr;
  Mesh *other_mesh = nullptr;

  /* Frame 1: create plain shaders, attach to meshes, and snapshot via EnsureGlobalAttributesLocked. */
  {
    const HdCycles::SceneLock lock(&hd_session);
    mesh_shader = make_diffuse_shader(scene, "/World/RevMeshShader", make_float3(0.5f, 0.5f, 0.5f));
    other_shader = make_diffuse_shader(
        scene, "/World/RevOtherShader", make_float3(0.2f, 0.2f, 0.2f));
    raycast_shader = make_diffuse_shader(
        scene, "/World/RevRaycastShader", make_float3(0.3f, 0.3f, 0.3f));
    mesh = make_triangle_mesh(scene, "/World/RevMesh", mesh_shader);
    other_mesh = make_triangle_mesh(scene, "/World/RevOtherMesh", other_shader);
    hd_session.MarkGlobalAttributesDirty();
    hd_session.EnsureGlobalAttributesLocked(scene);
  }

  EXPECT_FALSE(hd_session.AreGlobalAttributesDirty());
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(mesh, ustring("raycast_global_attr")));
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(mesh, ustring("per_shader_attr")));
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(mesh, ATTR_STD_UV));
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(other_mesh, ustring("raycast_global_attr")));
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(other_mesh, ustring("per_shader_attr")));

  /* Mutate shaders via Shader::tag_update() + Scene::device_update() WITHOUT calling
   * HdCyclesSession::MarkGlobalAttributesDirty():
   * - raycast_shader adds a RaycastNode requesting global attribute "raycast_global_attr"
   * - mesh_shader adds an AttributeNode ("per_shader_attr") and TextureCoordinateNode (ATTR_STD_UV) */
  uint64_t rev_before = 0;
  uint64_t rev_after_tag = 0;
  uint64_t rev_after_device_update = 0;
  Progress progress;
  {
    const HdCycles::SceneLock lock(&hd_session);
    rev_before = scene->shader_manager->attributes_revision();

    {
      unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
      RaycastNode *raycast = graph->create_node<RaycastNode>();
      raycast->add_output_attribute_socket(
          ustring("raycast_global_attr"), RaycastNode::ATTR_OUTPUT_FLOAT, ustring("hit_attr"));
      DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
      graph->connect(raycast->output("hit_attr"), bsdf->input("Roughness"));
      graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
      raycast_shader->set_graph(std::move(graph));
      raycast_shader->tag_update(scene);
    }

    {
      unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
      AttributeNode *attr_node = graph->create_node<AttributeNode>();
      attr_node->set_attribute(ustring("per_shader_attr"));
      TextureCoordinateNode *texcoord = graph->create_node<TextureCoordinateNode>();
      DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
      graph->connect(attr_node->output("Color"), bsdf->input("Color"));
      graph->connect(texcoord->output("UV"), bsdf->input("Normal"));
      graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
      mesh_shader->set_graph(std::move(graph));
      mesh_shader->tag_update(scene);
    }

    rev_after_tag = scene->shader_manager->attributes_revision();
    EXPECT_TRUE(rev_after_tag > rev_before);

    scene->device_update(hd_session.session->device.get(), progress);
    rev_after_device_update = scene->shader_manager->attributes_revision();
    EXPECT_TRUE(rev_after_device_update > rev_after_tag);

    /* MarkGlobalAttributesDirty() was intentionally NOT called. */
    EXPECT_FALSE(hd_session.AreGlobalAttributesDirty());

    /* Frame 2: EnsureGlobalAttributesLocked() must auto-refresh via attributes_revision(). */
    hd_session.EnsureGlobalAttributesLocked(scene);
  }

  /* Both the global attribute and per-shader attributes must now be visible; per-shader
   * attributes must remain isolated to mesh (not other_mesh). */
  EXPECT_TRUE(hd_session.NeedAttributeForGeometry(mesh, ustring("raycast_global_attr")));
  EXPECT_TRUE(hd_session.NeedAttributeForGeometry(mesh, ustring("per_shader_attr")));
  EXPECT_TRUE(hd_session.NeedAttributeForGeometry(mesh, ATTR_STD_UV));
  EXPECT_TRUE(hd_session.NeedAttributeForGeometry(other_mesh, ustring("raycast_global_attr")));
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(other_mesh, ustring("per_shader_attr")));
  EXPECT_FALSE(hd_session.NeedAttributeForGeometry(other_mesh, ATTR_STD_UV));

  /* Concurrency check: Phase-2 workers query NeedAttributeForGeometry() without SceneLock
   * while writer clears and repopulates mesh_shader->attributes via Shader::tag_update() under
   * SceneLock. Because Phase-2 reads only the immutable GlobalAttrSnapshot::per_shader map,
   * shader->attributes is never accessed unlocked. */
  std::atomic<bool> stop{false};
  std::atomic<int> reader_errors{0};
  std::vector<std::thread> readers;
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([&]() {
      while (!stop.load(std::memory_order_acquire)) {
        if (!hd_session.NeedAttributeForGeometry(mesh, ustring("raycast_global_attr"))) {
          reader_errors.fetch_add(1, std::memory_order_relaxed);
        }
        if (hd_session.NeedAttributeForGeometry(other_mesh, ustring("per_shader_attr"))) {
          reader_errors.fetch_add(1, std::memory_order_relaxed);
        }
        (void)hd_session.NeedAttributeForGeometry(mesh, ustring("per_shader_attr"));
        (void)hd_session.NeedAttributeForGeometry(mesh, ATTR_STD_UV);
        (void)hd_session.NeedAttributeForGeometry(mesh, ustring("toggle_attr"));
      }
    });
  }

  for (int iter = 0; iter < 64; ++iter) {
    const HdCycles::SceneLock lock(&hd_session);
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    AttributeNode *attr_node = graph->create_node<AttributeNode>();
    attr_node->set_attribute(ustring((iter & 1) ? "per_shader_attr" : "toggle_attr"));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(attr_node->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    mesh_shader->set_graph(std::move(graph));
    /* Directly clears and repopulates mesh_shader->attributes while readers are active. */
    mesh_shader->tag_update(scene);
    hd_session.EnsureGlobalAttributesLocked(scene);
  }
  stop.store(true, std::memory_order_release);
  for (std::thread &th : readers) {
    th.join();
  }
  EXPECT_EQ(reader_errors.load(), 0);
}

TEST(HydraDeterminism, RenderPassConvergesOnFatalSessionErrorButNotOnPause)
{
  using namespace PXR_NS;
  RetainedHydraHarness h;
  HdCycles::HdCyclesSession *hd_session = h.hd_session();
  Session *session = hd_session->session;

  const SdfPath buf_path("/_test/colorBuffer");
  HdCycles::HdCyclesRenderBuffer color_buf(buf_path);
  color_buf.Allocate(GfVec3i(16, 16, 1), HdFormatFloat32Vec4, false);
  color_buf.SetConverged(false);
  EXPECT_FALSE(color_buf.IsConverged());

  HdRenderPassAovBinding aov_binding;
  aov_binding.aovName = HdAovTokens->color;
  aov_binding.renderBufferId = buf_path;
  aov_binding.renderBuffer = &color_buf;
  hd_session->SyncAovBindings({aov_binding});

  HdRenderPassSharedPtr render_pass =
      h.delegate->CreateRenderPass(h.render_index.get(), h.collection);
  EXPECT_TRUE(render_pass != nullptr);
  if (!render_pass) {
    hd_session->RemoveAovBinding(&color_buf);
    return;
  }

  HdRenderPassStateSharedPtr pass_state = std::make_shared<HdRenderPassState>();
  pass_state->SetViewport(GfVec4d(0.0, 0.0, 16.0, 16.0));
  pass_state->SetAovBindings({aov_binding});

  /* Initially unconverged. */
  EXPECT_FALSE(render_pass->IsConverged());
  EXPECT_FALSE(color_buf.IsConverged());

  /* Pausing must NOT falsely converge. */
  session->set_pause(true);
  EXPECT_FALSE(render_pass->IsConverged());
  EXPECT_FALSE(color_buf.IsConverged());
  session->set_pause(false);
  EXPECT_FALSE(render_pass->IsConverged());

  /* Non-error cancel (e.g. Stop) must NOT falsely converge. */
  session->progress.set_cancel("user stop");
  render_pass->Execute(pass_state, {});
  EXPECT_FALSE(render_pass->IsConverged());
  EXPECT_FALSE(color_buf.IsConverged());
  session->progress.reset();

  /* Fatal progress error must converge both render pass and AOV render buffers. */
  session->progress.set_error("simulated GPU watchdog error");
  EXPECT_TRUE(render_pass->IsConverged());
  render_pass->Execute(pass_state, {});
  EXPECT_TRUE(color_buf.IsConverged());
  EXPECT_TRUE(render_pass->IsConverged());

  /* Reset progress + buffer, then verify fatal device->have_error() also converges cleanly. */
  session->progress.reset();
  color_buf.SetConverged(false);
  EXPECT_FALSE(render_pass->IsConverged());
  EXPECT_FALSE(color_buf.IsConverged());

  session->device->set_error("simulated Metal device error");
  EXPECT_FALSE(session->progress.get_error());
  EXPECT_TRUE(render_pass->IsConverged());
  render_pass->Execute(pass_state, {});
  EXPECT_TRUE(color_buf.IsConverged());
  EXPECT_TRUE(render_pass->IsConverged());

  hd_session->RemoveAovBinding(&color_buf);
}

TEST(HydraDeterminism, DeviceAndMultiDeviceHaveErrorLockFreeConstAndThreadSafe)
{
  Stats stats;
  Profiler profiler;

  /* DummyDevice initialized with an error must report have_error() == true via const pointer. */
  {
    unique_ptr<Device> err_dummy = Device::create(
        Device::dummy_device("init error"), stats, profiler, /*headless=*/true);
    const Device *const_err_dummy = err_dummy.get();
    EXPECT_TRUE(const_err_dummy->have_error());
    EXPECT_EQ(std::string(err_dummy->error_message().c_str()), std::string("init error"));
  }

  /* Single device transitions false -> true on set_error(), ignoring empty string. */
  {
    unique_ptr<Device> single = Device::create(
        Device::dummy_device(), stats, profiler, /*headless=*/true);
    const Device *const_single = single.get();
    EXPECT_FALSE(const_single->have_error());
    single->set_error("");
    EXPECT_FALSE(const_single->have_error());
    single->set_error("fatal single error");
    EXPECT_TRUE(const_single->have_error());
    EXPECT_EQ(std::string(single->error_message().c_str()), std::string("fatal single error"));
  }

  /* MultiDevice detects subdevice error via lock-free const have_error() without mutating
   * error_msg, safe under concurrent polling threads. */
  {
    DeviceInfo multi_info;
    multi_info.type = DEVICE_MULTI;
    multi_info.id = "MULTI_TEST";
    multi_info.multi_devices.push_back(Device::dummy_device());
    multi_info.multi_devices.push_back(Device::dummy_device());

    unique_ptr<Device> multi = Device::create(multi_info, stats, profiler, /*headless=*/true);
    const Device *const_multi = multi.get();

    std::vector<Device *> subdevices;
    multi->foreach_device([&](Device *sub) { subdevices.push_back(sub); });
    EXPECT_EQ(subdevices.size(), 2u);
    EXPECT_FALSE(const_multi->have_error());

    std::atomic<bool> start_error{false};
    std::atomic<int> observed_true{0};
    std::vector<std::thread> pollers;
    for (int t = 0; t < 4; ++t) {
      pollers.emplace_back([&]() {
        while (!start_error.load(std::memory_order_acquire)) {
          (void)const_multi->have_error();
        }
        /* Spin until subdevice error is observed via lock-free const have_error(). */
        while (!const_multi->have_error()) {
        }
        observed_true.fetch_add(1, std::memory_order_relaxed);
      });
    }

    start_error.store(true, std::memory_order_release);
    if (subdevices.size() == 2u) {
      subdevices[1]->set_error("simulated subdevice error");
    }

    for (std::thread &th : pollers) {
      th.join();
    }
    EXPECT_EQ(observed_true.load(), 4);
    EXPECT_TRUE(const_multi->have_error());
    EXPECT_EQ(std::string(multi->error_message().c_str()),
              std::string("simulated subdevice error"));
  }

  /* Direct MultiDevice::set_error() is also detected and preserved by error_message(). */
  {
    DeviceInfo multi_info;
    multi_info.type = DEVICE_MULTI;
    multi_info.id = "MULTI_DIRECT_TEST";
    multi_info.multi_devices.push_back(Device::dummy_device());

    unique_ptr<Device> multi = Device::create(multi_info, stats, profiler, /*headless=*/true);
    const Device *const_multi = multi.get();
    EXPECT_FALSE(const_multi->have_error());
    multi->set_error("direct multi error");
    EXPECT_TRUE(const_multi->have_error());
    EXPECT_EQ(std::string(multi->error_message().c_str()), std::string("direct multi error"));
  }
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
