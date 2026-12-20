/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/session.h"
#include "scene/geometry.h"
#include "scene/object.h"
#include "scene/shader.h"
// Have to include shader.h before background.h so that 'set_shader' uses the correct 'set'
// overload taking a 'Node *', rather than the one taking a 'bool'
#include "scene/background.h"
#include "scene/light.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "session/session.h"

HDCYCLES_NAMESPACE_OPEN_SCOPE

namespace {

const std::unordered_map<TfToken, PassType, TfToken::HashFunctor> kAovToPass = {
    {HdAovTokens->color, PASS_COMBINED},
    {HdAovTokens->depth, PASS_DEPTH},
    {HdAovTokens->normal, PASS_NORMAL},
    {HdAovTokens->primId, PASS_OBJECT_ID},
    {HdAovTokens->instanceId, PASS_AOV_VALUE},
    {TfToken("sampleCount"), PASS_SAMPLE_COUNT},
    {TfToken("denoisingAlbedo"), PASS_DENOISING_ALBEDO},
};

SceneParams make_hydra_scene_params(const SessionParams &params)
{
  SceneParams scene_params;
  scene_params.background = params.background;
  scene_params.bvh_type = params.background ? BVH_TYPE_STATIC : BVH_TYPE_DYNAMIC;
  return scene_params;
}

}  // namespace

SceneLock::SceneLock(const HdRenderParam *renderParam)
    : scene(static_cast<const HdCyclesSession *>(renderParam)->session->scene.get()),
      sceneLock(scene->mutex)
{
}

SceneLock::~SceneLock() = default;

HdCyclesSession::HdCyclesSession(Session *session_, const bool keep_nodes)
    : session(session_), keep_nodes(keep_nodes), _ownCyclesSession(false)
{
}

HdCyclesSession::HdCyclesSession(const SessionParams &params)
    : session(new Session(params, make_hydra_scene_params(params))),
      keep_nodes(false),
      _ownCyclesSession(true)
{
  Scene *const scene = session->scene.get();

  // Create background with ambient light
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    BackgroundNode *bgNode = graph->create_node<BackgroundNode>();
    bgNode->set_color(one_float3());

    graph->connect(bgNode->output("Background"), graph->output()->input("Surface"));

    scene->default_background->set_graph(std::move(graph));
    scene->default_background->tag_update(scene);
  }

  // Wire up object color in default surface material
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    ObjectInfoNode *objectNode = graph->create_node<ObjectInfoNode>();

    DiffuseBsdfNode *diffuseNode = graph->create_node<DiffuseBsdfNode>();

    graph->connect(objectNode->output("Color"), diffuseNode->input("Color"));
    graph->connect(diffuseNode->output("BSDF"), graph->output()->input("Surface"));

    // Create the instanceId AOV output
    const ustring instanceId(HdAovTokens->instanceId.GetString());

    OutputAOVNode *aovNode = graph->create_node<OutputAOVNode>();
    aovNode->set_name(instanceId);

    AttributeNode *instanceIdNode = graph->create_node<AttributeNode>();
    instanceIdNode->set_attribute(instanceId);

    graph->connect(instanceIdNode->output("Fac"), aovNode->input("Value"));

    scene->default_surface->set_graph(std::move(graph));
    scene->default_surface->tag_update(scene);
  }
}

HdCyclesSession::~HdCyclesSession()
{
  if (_ownCyclesSession) {
    /* Scene destruction releases all remaining nodes in dependency order. */
    delete session;
  }
  else {
    const SceneLock lock(this);
    FlushDeletedNodes();
    FlushRemovedNodes();
  }
}

void HdCyclesSession::DeleteNode(Object *node)
{
  _deletedObjects.insert(node);
}

void HdCyclesSession::DeleteNode(Geometry *node)
{
  _deletedGeometry.insert(node);
}

void HdCyclesSession::DeleteNode(Shader *node)
{
  _deletedShaders.insert(node);
}

void HdCyclesSession::FlushDeletedNodes()
{
  Scene *const scene = session->scene.get();

  /* Batch deletion to avoid quadratic cost, in dependency order: objects reference
   * geometry, geometry references shaders. */
  if (!_deletedObjects.empty()) {
    scene->delete_nodes(_deletedObjects);
    _deletedObjects.clear();
  }
  if (!_deletedGeometry.empty()) {
    scene->delete_nodes(_deletedGeometry);
    _deletedGeometry.clear();
  }
  if (!_deletedShaders.empty()) {
    scene->delete_nodes(_deletedShaders);
    _deletedShaders.clear();
  }
}

void HdCyclesSession::DeferRemove(std::set<Object *> &&objects,
                                  std::set<Geometry *> &&geometry)
{
  std::lock_guard<std::mutex> lock(_removedMutex);
  _removedObjects.merge(std::move(objects));
  _removedGeometry.merge(std::move(geometry));
}

void HdCyclesSession::FlushRemovedNodes()
{
  std::set<Object *> objects;
  std::set<Geometry *> geometry;
  {
    std::lock_guard<std::mutex> lock(_removedMutex);
    if (_removedObjects.empty() && _removedGeometry.empty()) {
      return;
    }
    objects = std::move(_removedObjects);
    geometry = std::move(_removedGeometry);
    _removedObjects.clear();
    _removedGeometry.clear();
  }
  Scene *const scene = session->scene.get();
  if (!objects.empty()) {
    scene->delete_nodes(objects);
  }
  if (!geometry.empty()) {
    scene->delete_nodes(geometry);
  }
}

bool HdCyclesSession::HasPendingRemovedNodes() const
{
  std::lock_guard<std::mutex> lock(_removedMutex);
  return !_removedObjects.empty() || !_removedGeometry.empty();
}

Shader *HdCyclesSession::AcquireSharedShader(const std::string &digest)
{
  auto it = _sharedShaders.find(digest);
  if (it == _sharedShaders.end()) {
    return nullptr;
  }
  it->second.refCount++;
  return it->second.shader;
}

void HdCyclesSession::RegisterSharedShader(const std::string &digest, Shader *shader)
{
  auto &entry = _sharedShaders[digest];
  entry.shader = shader;
  entry.refCount++;
}

bool HdCyclesSession::ReleaseSharedShader(const std::string &digest, Shader *shader)
{
  auto it = _sharedShaders.find(digest);
  if (it == _sharedShaders.end() || it->second.shader != shader) {
    return true;
  }
  if (it->second.refCount > 1) {
    it->second.refCount--;
    return false;
  }
  _sharedShaders.erase(it);
  return true;
}

size_t HdCyclesSession::SharedShaderRefCount(const std::string &digest) const
{
  auto it = _sharedShaders.find(digest);
  return it != _sharedShaders.end() ? it->second.refCount : 0;
}

void HdCyclesSession::TrackMaterialBinding(Geometry *geom, const SdfPath &materialId)
{
  if (!geom) {
    return;
  }
  std::lock_guard<std::mutex> lock(_materialBindingsMutex);
  auto prev = _geometryMaterial.find(geom);
  if (prev != _geometryMaterial.end()) {
    if (prev->second == materialId) {
      return;
    }
    auto matIt = _materialGeometries.find(prev->second);
    if (matIt != _materialGeometries.end()) {
      matIt->second.erase(geom);
      if (matIt->second.empty()) {
        _materialGeometries.erase(matIt);
      }
    }
    if (materialId.IsEmpty()) {
      _geometryMaterial.erase(prev);
      return;
    }
    prev->second = materialId;
  }
  else {
    if (materialId.IsEmpty()) {
      return;
    }
    _geometryMaterial.emplace(geom, materialId);
  }
  _materialGeometries[materialId].insert(geom);
}

void HdCyclesSession::UntrackMaterialBinding(Geometry *geom)
{
  if (!geom) {
    return;
  }
  std::lock_guard<std::mutex> lock(_materialBindingsMutex);
  auto prev = _geometryMaterial.find(geom);
  if (prev == _geometryMaterial.end()) {
    return;
  }
  auto matIt = _materialGeometries.find(prev->second);
  if (matIt != _materialGeometries.end()) {
    matIt->second.erase(geom);
    if (matIt->second.empty()) {
      _materialGeometries.erase(matIt);
    }
  }
  _geometryMaterial.erase(prev);
}

void HdCyclesSession::RebindMaterialGeometries(const SdfPath &materialId,
                                               Shader *oldShader,
                                               Shader *newShader)
{
  if (materialId.IsEmpty() || oldShader == newShader || !newShader) {
    return;
  }
  std::vector<Geometry *> geoms;
  {
    std::lock_guard<std::mutex> lock(_materialBindingsMutex);
    auto matIt = _materialGeometries.find(materialId);
    if (matIt == _materialGeometries.end()) {
      return;
    }
    geoms.assign(matIt->second.begin(), matIt->second.end());
  }
  Scene *const scene = session->scene.get();
  for (Geometry *geom : geoms) {
    array<Node *> shaders = geom->get_used_shaders();
    bool changed = false;
    for (size_t i = 0; i < shaders.size(); ++i) {
      if (shaders[i] == oldShader) {
        shaders[i] = newShader;
        changed = true;
      }
    }
    if (changed) {
      newShader->tag_used(scene);
      geom->set_used_shaders(shaders);
      geom->tag_update(scene, false);
    }
  }
}

void HdCyclesSession::UpdateScene()
{
  _lightsDirty.store(false, std::memory_order_release);
  Scene *const scene = session->scene.get();

  FlushDeletedNodes();

  // Update background depending on presence of a background light
  if (scene->light_manager->need_update()) {
    /* Atelier patch: skip disabled/invisible lights (e.g. ALab's invisible
     * lgt_LightDome must not shadow the active lgt_env_dome), and support
     * the production dual-dome pattern (e.g. Moana's sky_dome_env_llc +
     * sky_dome_cam_llc where the camera dome excludes the scene via
     * collection:lightLink:excludes and therefore has light_set_membership==0).
     * When both an env dome and a camera-only dome are enabled, mix them
     * via LightPath::Is Camera Ray so env lights the scene while cam fills
     * the visible sky. */
    Light *env_dome = nullptr;
    Light *cam_dome = nullptr;
    bool have_lights = false;
    for (Object *object : scene->objects) {
      if (!object->get_geometry()->is_light()) {
        continue;
      }

      Light *light = static_cast<Light *>(object->get_geometry());
      if (!light->get_is_enabled()) {
        continue;
      }

      have_lights = true;

      if (light->is_background_light()) {
        if (object->get_light_set_membership() == 0) {
          if (!cam_dome) {
            cam_dome = light;
          }
        }
        else if (!env_dome) {
          env_dome = light;
        }
      }
    }

    if (!env_dome && !cam_dome) {
      scene->background->set_shader(scene->default_background);
      scene->background->set_transparent(true);

      /* Set background color depending to non-zero value if there are no
       * lights in the scene, to match behavior of other renderers. */
      for (ShaderNode *node : scene->default_background->graph->nodes) {
        if (node->is_a(BackgroundNode::get_node_type())) {
          BackgroundNode *bgNode = static_cast<BackgroundNode *>(node);
          bgNode->set_color((have_lights) ? zero_float3() : make_float3(0.5f));
        }
      }
    }
    else if (env_dome && cam_dome && env_dome->get_shader() && cam_dome->get_shader() &&
             env_dome->get_shader()->graph && cam_dome->get_shader()->graph)
    {
      unique_ptr<ShaderGraph> combined = make_unique<ShaderGraph>();
      auto copy_surface = [&](ShaderGraph *src) -> ShaderOutput * {
        ShaderInput *surf_in = src->output()->input("Surface");
        if (!surf_in || !surf_in->link) {
          return nullptr;
        }
        ShaderNodeMap nmap;
        for (ShaderNode *n : src->nodes) {
          if (n != src->output()) {
            ShaderNode *cloned = n->clone(combined.get());
            nmap[n] = cloned;
          }
        }
        for (const auto &[orig, cloned] : nmap) {
          for (ShaderInput *in : orig->inputs) {
            if (in->link) {
              auto it = nmap.find(in->link->parent);
              if (it != nmap.end()) {
                ShaderOutput *from = it->second->output(in->link->name());
                ShaderInput *to = cloned->input(in->name());
                if (from && to) {
                  combined->connect(from, to);
                }
              }
            }
          }
        }
        auto it = nmap.find(surf_in->link->parent);
        return (it != nmap.end()) ? it->second->output(surf_in->link->name()) : nullptr;
      };

      ShaderOutput *env_out = copy_surface(env_dome->get_shader()->graph.get());
      ShaderOutput *cam_out = copy_surface(cam_dome->get_shader()->graph.get());
      if (env_out && cam_out) {
        if (!_combinedBackgroundShader) {
          _combinedBackgroundShader = scene->create_node<Shader>();
          _combinedBackgroundShader->name = "hdcycles_combined_background";
        }
        LightPathNode *lp = combined->create_node<LightPathNode>();
        MixClosureNode *mix = combined->create_node<MixClosureNode>();
        combined->connect(lp->output("Is Camera Ray"), mix->input("Fac"));
        combined->connect(env_out, mix->input("Closure1"));
        combined->connect(cam_out, mix->input("Closure2"));
        combined->connect(mix->output("Closure"), combined->output()->input("Surface"));
        _combinedBackgroundShader->set_graph(std::move(combined));
        _combinedBackgroundShader->tag_update(scene);
        scene->background->set_shader(_combinedBackgroundShader);
        scene->background->set_transparent(false);
      }
      else {
        scene->background->set_shader(env_dome->get_shader());
        scene->background->set_transparent(false);
      }
    }
    else {
      Light *background_light = env_dome ? env_dome : cam_dome;
      scene->background->set_shader(background_light->get_shader());
      scene->background->set_transparent(false);
    }

    scene->background->tag_update(scene);
  }
}

void HdCyclesSession::SyncAovBindings(const HdRenderPassAovBindingVector &aovBindings)
{
  Scene *const scene = session->scene.get();

  // Delete all existing passes
  const vector<Pass *> &scene_passes = scene->passes;
  scene->delete_nodes(set<Pass *>(scene_passes.begin(), scene_passes.end()));

  // Update passes with requested AOV bindings
  {
    std::lock_guard<std::mutex> lock(_aovMutex);
    _aovBindings = aovBindings;
  }
  for (const HdRenderPassAovBinding &aovBinding : aovBindings) {
    const auto cyclesAov = kAovToPass.find(aovBinding.aovName);
    if (cyclesAov == kAovToPass.end()) {
      // Standard Hydra AOVs Cycles has no pass for (e.g. elementId, which
      // HdxTaskControllerSceneIndex appends to every color request for
      // picking support) are unsupported here, not errors: skip them
      // silently rather than warn on every sync.
      continue;
    }

    const PassType type = cyclesAov->second;
    const PassMode mode = (type == PASS_SAMPLE_COUNT || type == PASS_DENOISING_ALBEDO) ?
                              PassMode::NOISY :
                              PassMode::DENOISED;

    Pass *pass = scene->create_node<Pass>();
    pass->set_type(type);
    pass->set_mode(mode);
    pass->set_name(ustring(aovBinding.aovName.GetString()));
  }
}

void HdCyclesSession::RemoveAovBinding(HdRenderBuffer *renderBuffer)
{
  std::lock_guard<std::mutex> lock(_aovMutex);

  for (HdRenderPassAovBinding &aovBinding : _aovBindings) {
    if (renderBuffer == aovBinding.renderBuffer) {
      aovBinding.renderBuffer = nullptr;
      break;
    }
  }

  if (renderBuffer == _displayAovBinding.renderBuffer) {
    _displayAovBinding.renderBuffer = nullptr;
  }
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
