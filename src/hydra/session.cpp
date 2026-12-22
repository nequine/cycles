/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/session.h"
#include "hydra/instancer.h"
#include "scene/geometry.h"
#include "scene/instance_group.h"
#include "scene/object.h"
#include "scene/shader.h"
// Have to include shader.h before background.h so that 'set_shader' uses the correct 'set'
// overload taking a 'Node *', rather than the one taking a 'bool'
#include "scene/background.h"
#include "scene/light.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/volume.h"
#include "session/session.h"

#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>

#include <algorithm>
#include <bitset>
#include <cstring>
#include <functional>

HDCYCLES_NAMESPACE_OPEN_SCOPE

struct HdCyclesSession::GlobalAttrSnapshot {
  struct ShaderAttrEntry {
    std::bitset<ATTR_STD_NUM> std_attrs;
    unordered_set<ustring> named_attrs;
  };

  std::bitset<ATTR_STD_NUM> std_attrs;
  unordered_set<ustring> named_attrs;
  unordered_map<const Shader *, ShaderAttrEntry> per_shader;
  unordered_map<const Geometry *, ShaderAttrEntry> per_geom_overrides;
};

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

/* Lexicographical ustring comparison: independent of OIIO interned pointer addresses / ASLR. */
int compare_ustring_lex(const ustring &a, const ustring &b)
{
  if (a == b) {
    return 0;
  }
  const char *ca = a.c_str();
  const char *cb = b.c_str();
  return std::strcmp(ca ? ca : "", cb ? cb : "");
}

void canonicalize_shaders(Scene *scene)
{
  auto shader_rank = [scene](const Shader *s) -> int {
    if (s == scene->default_surface) {
      return 0;
    }
    if (s == scene->default_volume) {
      return 1;
    }
    if (s == scene->default_light) {
      return 2;
    }
    if (s == scene->default_background) {
      return 3;
    }
    if (s == scene->default_empty) {
      return 4;
    }
    if (s == scene->default_gsplat) {
      return 5;
    }
    return 6;
  };

  auto shader_less = [&](const Shader *a, const Shader *b) -> bool {
    const int ra = shader_rank(a);
    const int rb = shader_rank(b);
    if (ra != rb) {
      return ra < rb;
    }
    if (ra < 6) {
      return false;
    }
    return compare_ustring_lex(a->name, b->name) < 0;
  };

  if (!std::is_sorted(scene->shaders.begin(), scene->shaders.end(), shader_less)) {
    scene->shaders.stable_sort(shader_less);
    scene->shader_manager->tag_update(scene, ShaderManager::UPDATE_ALL);
    /* Reordering scene->shaders shifts shader->id for existing shaders; invalidate every
     * downstream consumer that bakes shader->id into device tables (tri_shader, curves,
     * points_shader, background.surface_shader/volume_shader, klights[].shader_id, and
     * volume octree roots). */
    scene->geometry_manager->tag_update(scene, GeometryManager::UPDATE_ALL);
    scene->background->tag_modified();
    scene->light_manager->tag_update(scene, LightManager::UPDATE_ALL);
    scene->volume_manager->tag_update();
  }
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

  RefreshGlobalAttributesLocked(scene);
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
  _hasDeletedNodes.store(true, std::memory_order_release);
}

void HdCyclesSession::DeleteNode(Geometry *node)
{
  _deletedGeometry.insert(node);
  _hasDeletedNodes.store(true, std::memory_order_release);
}

void HdCyclesSession::DeleteNode(Shader *node)
{
  _deletedShaders.insert(node);
  _hasDeletedNodes.store(true, std::memory_order_release);
}

void HdCyclesSession::FlushDeletedNodes()
{
  Scene *const scene = session->scene.get();
  bool deleted_any = false;

  /* Batch deletion to avoid quadratic cost, in dependency order: objects reference
   * geometry, geometry references shaders. */
  if (!_deletedObjects.empty()) {
    scene->delete_nodes(_deletedObjects);
    _deletedObjects.clear();
    deleted_any = true;
  }
  if (!_deletedGeometry.empty()) {
    scene->delete_nodes(_deletedGeometry);
    _deletedGeometry.clear();
    deleted_any = true;
  }
  if (!_deletedShaders.empty()) {
    scene->delete_nodes(_deletedShaders);
    _deletedShaders.clear();
    deleted_any = true;
    _globalAttrsDirty.store(true, std::memory_order_release);
  }
  _hasDeletedNodes.store(false, std::memory_order_release);
  if (deleted_any) {
    /* Scene::delete_nodes uses swap-with-last erase, which can disturb canonical order. */
    _sceneOrderDirty.store(true, std::memory_order_release);
  }
}

void HdCyclesSession::DeferRemove(std::set<Object *> &&objects,
                                  std::set<Geometry *> &&geometry)
{
  std::lock_guard<std::mutex> lock(_removedMutex);
  _removedObjects.merge(std::move(objects));
  _removedGeometry.merge(std::move(geometry));
}

void HdCyclesSession::DeferRemove(std::set<InstanceGroup *> &&instanceGroups)
{
  std::lock_guard<std::mutex> lock(_removedMutex);
  _removedInstanceGroups.merge(std::move(instanceGroups));
}

void HdCyclesSession::TrackInstanceGroupOwner(InstanceGroup *group, HdCyclesInstancer *owner)
{
  if (!group) {
    return;
  }
  std::lock_guard<std::mutex> lock(_instanceGroupOwnersMutex);
  if (owner) {
    _instanceGroupOwners[group] = owner;
  }
  else {
    _instanceGroupOwners.erase(group);
  }
}

void HdCyclesSession::UntrackInstanceGroupOwner(InstanceGroup *group)
{
  if (!group) {
    return;
  }
  std::lock_guard<std::mutex> lock(_instanceGroupOwnersMutex);
  _instanceGroupOwners.erase(group);
}

void HdCyclesSession::FlushRemovedNodes()
{
  std::set<InstanceGroup *> instanceGroups;
  std::set<Object *> objects;
  std::set<Geometry *> geometry;
  {
    std::lock_guard<std::mutex> lock(_removedMutex);
    if (_removedInstanceGroups.empty() && _removedObjects.empty() && _removedGeometry.empty()) {
      return;
    }
    instanceGroups = std::move(_removedInstanceGroups);
    objects = std::move(_removedObjects);
    geometry = std::move(_removedGeometry);
    _removedInstanceGroups.clear();
    _removedObjects.clear();
    _removedGeometry.clear();
  }
  Scene *const scene = session->scene.get();

  /* Detach deleted children from any surviving InstanceGroups before freeing nodes. */
  if (!instanceGroups.empty() || !objects.empty()) {
    std::unordered_map<InstanceGroup *, HdCyclesInstancer *> owners;
    {
      std::lock_guard<std::mutex> lock(_instanceGroupOwnersMutex);
      owners = _instanceGroupOwners;
    }
    for (InstanceGroup *group : scene->instance_groups) {
      if (!group || instanceGroups.count(group) != 0) {
        continue;
      }
      std::unordered_set<Node *> dead_children;
      for (const InstanceEntry &entry : group->entries) {
        const bool dead_group = (entry.child_type == InstanceEntry::CHILD_INSTANCE_GROUP &&
                                 instanceGroups.count(static_cast<InstanceGroup *>(entry.child)) !=
                                     0);
        const bool dead_object = (entry.child_type == InstanceEntry::CHILD_OBJECT &&
                                  objects.count(static_cast<Object *>(entry.child)) != 0);
        if (dead_group || dead_object) {
          dead_children.insert(entry.child);
        }
      }
      if (!dead_children.empty()) {
        auto owner_it = owners.find(group);
        if (owner_it != owners.end() && owner_it->second) {
          for (Node *dead_child : dead_children) {
            owner_it->second->RemoveStaleEntryLocked(dead_child);
          }
        }
        else {
          vector<InstanceEntry> kept;
          kept.reserve(group->entries.size());
          for (InstanceEntry &entry : group->entries) {
            if (dead_children.count(entry.child) == 0) {
              kept.push_back(std::move(entry));
            }
          }
          group->entries.swap(kept);
        }
        group->tag_update(scene, TOPOLOGY_MODIFIED);
        _globalAttrsDirty.store(true, std::memory_order_release);
      }
    }
  }

  if (!instanceGroups.empty()) {
    scene->delete_nodes(instanceGroups);
  }
  if (!objects.empty()) {
    scene->delete_nodes(objects);
  }
  if (!geometry.empty()) {
    scene->delete_nodes(geometry);
  }
  if (!instanceGroups.empty() || !objects.empty() || !geometry.empty()) {
    _sceneOrderDirty.store(true, std::memory_order_release);
  }
}

bool HdCyclesSession::HasPendingRemovedNodes() const
{
  std::lock_guard<std::mutex> lock(_removedMutex);
  return !_removedInstanceGroups.empty() || !_removedObjects.empty() || !_removedGeometry.empty();
}

namespace {

int clamp_motion_steps(int steps)
{
  steps = std::max(3, std::min(steps, int(Object::MAX_MOTION_STEPS)));
  if ((steps & 1) == 0) {
    steps = (steps < int(Object::MAX_MOTION_STEPS)) ? (steps + 1) : (steps - 1);
  }
  return steps;
}

}  // namespace

HdCyclesSession::ShutterConfig HdCyclesSession::GetShutterConfig() const
{
  std::lock_guard<std::mutex> lock(_shutterMutex);
  return _shutterConfig;
}

bool HdCyclesSession::SetMotionBlur(bool enabled)
{
  std::lock_guard<std::mutex> lock(_shutterMutex);
  if (_shutterConfig.motionBlur == enabled) {
    return false;
  }
  _shutterConfig.motionBlur = enabled;
  _shutterConfig.revision++;
  return true;
}

bool HdCyclesSession::SetShutterOpen(float shutterOpen)
{
  std::lock_guard<std::mutex> lock(_shutterMutex);
  if (_shutterConfig.shutterOpen == shutterOpen) {
    return false;
  }
  _shutterConfig.shutterOpen = shutterOpen;
  _shutterConfig.revision++;
  return true;
}

bool HdCyclesSession::SetShutterClose(float shutterClose)
{
  std::lock_guard<std::mutex> lock(_shutterMutex);
  if (_shutterConfig.shutterClose == shutterClose) {
    return false;
  }
  _shutterConfig.shutterClose = shutterClose;
  _shutterConfig.revision++;
  return true;
}

bool HdCyclesSession::SetMotionSteps(int motionSteps)
{
  const int clamped = clamp_motion_steps(motionSteps);
  std::lock_guard<std::mutex> lock(_shutterMutex);
  if (_shutterConfig.motionSteps == clamped) {
    return false;
  }
  _shutterConfig.motionSteps = clamped;
  _shutterConfig.revision++;
  return true;
}

void HdCyclesSession::RegisterInstancer(HdCyclesInstancer *instancer)
{
  if (!instancer) {
    return;
  }
  std::lock_guard<std::mutex> lock(_motionRegistryMutex);
  _activeInstancers.insert(instancer);
}

void HdCyclesSession::UnregisterInstancer(HdCyclesInstancer *instancer)
{
  if (!instancer) {
    return;
  }
  std::lock_guard<std::mutex> lock(_motionRegistryMutex);
  _activeInstancers.erase(instancer);
}

void HdCyclesSession::RegisterMotionRprim(HdRprim *rprim,
                                          HdRenderIndex *renderIndex,
                                          const SdfPath &id)
{
  if (!rprim || !renderIndex || id.IsEmpty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(_motionRegistryMutex);
  _activeMotionRprims[rprim] = MotionRprimEntry{renderIndex, id};
}

void HdCyclesSession::UnregisterMotionRprim(HdRprim *rprim)
{
  if (!rprim) {
    return;
  }
  std::lock_guard<std::mutex> lock(_motionRegistryMutex);
  _activeMotionRprims.erase(rprim);
}

void HdCyclesSession::DirtyMotionDependents()
{
  std::vector<std::pair<HdRenderIndex *, SdfPath>> instancers;
  std::vector<MotionRprimEntry> rprims;
  {
    std::lock_guard<std::mutex> lock(_motionRegistryMutex);
    instancers.reserve(_activeInstancers.size());
    for (HdCyclesInstancer *inst : _activeInstancers) {
      if (inst && inst->GetDelegate()) {
        instancers.emplace_back(&inst->GetDelegate()->GetRenderIndex(), inst->GetId());
      }
    }
    rprims.reserve(_activeMotionRprims.size());
    for (const auto &[rprim, entry] : _activeMotionRprims) {
      (void)rprim;
      if (entry.renderIndex) {
        rprims.push_back(entry);
      }
    }
  }
  for (const auto &[ri, id] : instancers) {
    ri->GetChangeTracker().MarkInstancerDirty(
        id, HdChangeTracker::DirtyTransform | HdChangeTracker::DirtyPrimvar);
  }
  for (const MotionRprimEntry &entry : rprims) {
    entry.renderIndex->GetChangeTracker().MarkRprimDirty(
        entry.id, HdChangeTracker::DirtyTransform | HdChangeTracker::DirtyInstancer);
  }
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
  if (shader) {
    shader->name = ustring("shared:" + digest);
  }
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

void HdCyclesSession::TrackMaterialBinding(InstanceGroup *group,
                                           const std::vector<SdfPath> &materialIds)
{
  if (!group) {
    return;
  }
  std::vector<SdfPath> uniqueIds;
  uniqueIds.reserve(materialIds.size());
  for (const SdfPath &path : materialIds) {
    if (path.IsEmpty()) {
      continue;
    }
    if (std::find(uniqueIds.begin(), uniqueIds.end(), path) == uniqueIds.end()) {
      uniqueIds.push_back(path);
    }
  }

  std::lock_guard<std::mutex> lock(_materialBindingsMutex);
  auto prev = _instanceGroupMaterials.find(group);
  if (prev != _instanceGroupMaterials.end()) {
    if (prev->second == uniqueIds) {
      return;
    }
    for (const SdfPath &oldPath : prev->second) {
      auto matIt = _materialInstanceGroups.find(oldPath);
      if (matIt != _materialInstanceGroups.end()) {
        matIt->second.erase(group);
        if (matIt->second.empty()) {
          _materialInstanceGroups.erase(matIt);
        }
      }
    }
    if (uniqueIds.empty()) {
      _instanceGroupMaterials.erase(prev);
      return;
    }
    prev->second = uniqueIds;
  }
  else {
    if (uniqueIds.empty()) {
      return;
    }
    _instanceGroupMaterials.emplace(group, uniqueIds);
  }
  for (const SdfPath &path : uniqueIds) {
    _materialInstanceGroups[path].insert(group);
  }
}

void HdCyclesSession::TrackGeometryOverrideShaders(const Geometry *geom,
                                                     const std::vector<const Shader *> &shaders)
{
  if (!geom) {
    return;
  }
  std::vector<const Shader *> uniqueShaders;
  uniqueShaders.reserve(shaders.size());
  for (const Shader *sh : shaders) {
    if (!sh) {
      continue;
    }
    if (std::find(uniqueShaders.begin(), uniqueShaders.end(), sh) == uniqueShaders.end()) {
      uniqueShaders.push_back(sh);
    }
  }
  if (uniqueShaders.empty()) {
    UntrackGeometryOverrideShaders(geom);
    return;
  }
  bool changed = false;
  {
    std::lock_guard<std::mutex> lock(_materialBindingsMutex);
    auto it = _geometryOverrideShaders.find(geom);
    if (it == _geometryOverrideShaders.end() || it->second != uniqueShaders) {
      _geometryOverrideShaders[geom] = std::move(uniqueShaders);
      changed = true;
    }
  }
  if (changed) {
    MarkGlobalAttributesDirty();
  }
}

void HdCyclesSession::UntrackGeometryOverrideShaders(const Geometry *geom)
{
  if (!geom) {
    return;
  }
  bool erased = false;
  {
    std::lock_guard<std::mutex> lock(_materialBindingsMutex);
    erased = (_geometryOverrideShaders.erase(geom) > 0);
  }
  if (erased) {
    MarkGlobalAttributesDirty();
  }
}

void HdCyclesSession::UntrackMaterialBinding(InstanceGroup *group)
{
  if (!group) {
    return;
  }
  std::lock_guard<std::mutex> lock(_materialBindingsMutex);
  auto prev = _instanceGroupMaterials.find(group);
  if (prev == _instanceGroupMaterials.end()) {
    return;
  }
  for (const SdfPath &oldPath : prev->second) {
    auto matIt = _materialInstanceGroups.find(oldPath);
    if (matIt != _materialInstanceGroups.end()) {
      matIt->second.erase(group);
      if (matIt->second.empty()) {
        _materialInstanceGroups.erase(matIt);
      }
    }
  }
  _instanceGroupMaterials.erase(prev);
}

void HdCyclesSession::NotifyMaterialModified(const SdfPath &materialId)
{
  if (materialId.IsEmpty()) {
    return;
  }
  std::vector<InstanceGroup *> groups;
  {
    std::lock_guard<std::mutex> lock(_materialBindingsMutex);
    auto matIt = _materialInstanceGroups.find(materialId);
    if (matIt == _materialInstanceGroups.end()) {
      return;
    }
    groups.assign(matIt->second.begin(), matIt->second.end());
  }
  Scene *const scene = session->scene.get();
  for (InstanceGroup *group : groups) {
    if (group) {
      group->tag_update(scene, OVERRIDES_MODIFIED);
    }
  }
}

void HdCyclesSession::RebindMaterialGeometries(const SdfPath &materialId,
                                               Shader *oldShader,
                                               Shader *newShader)
{
  if (materialId.IsEmpty() || oldShader == newShader || !newShader) {
    return;
  }
  std::vector<Geometry *> geoms;
  std::vector<InstanceGroup *> groups;
  {
    std::lock_guard<std::mutex> lock(_materialBindingsMutex);
    auto matIt = _materialGeometries.find(materialId);
    if (matIt != _materialGeometries.end()) {
      geoms.assign(matIt->second.begin(), matIt->second.end());
    }
    auto grpIt = _materialInstanceGroups.find(materialId);
    if (grpIt != _materialInstanceGroups.end()) {
      groups.assign(grpIt->second.begin(), grpIt->second.end());
    }
  }
  if (geoms.empty() && groups.empty()) {
    return;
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
  for (InstanceGroup *group : groups) {
    if (!group) {
      continue;
    }
    bool changed = false;
    for (InstanceEntry &entry : group->entries) {
      if (entry.group_shader_override == oldShader) {
        entry.group_shader_override = newShader;
        changed = true;
      }
      for (size_t i = 0; i < entry.instance_shader_overrides.size(); ++i) {
        if (entry.instance_shader_overrides[i] == oldShader) {
          entry.instance_shader_overrides[i] = newShader;
          changed = true;
        }
      }
    }
    if (changed) {
      newShader->tag_used(scene);
      group->tag_update(scene, OVERRIDES_MODIFIED);
      _globalAttrsDirty.store(true, std::memory_order_release);
    }
  }
}

void HdCyclesSession::CanonicalizeSceneOrder()
{
  _sceneOrderDirty.store(false, std::memory_order_release);
  Scene *const scene = session->scene.get();

  canonicalize_shaders(scene);

  auto geom_less = [](const Geometry *a, const Geometry *b) -> bool {
    return compare_ustring_lex(a->name, b->name) < 0;
  };
  if (!std::is_sorted(scene->geometry.begin(), scene->geometry.end(), geom_less)) {
    scene->geometry.stable_sort(geom_less);
    scene->geometry_manager->tag_update(scene, GeometryManager::UPDATE_ALL);
  }

  auto object_less = [](const Object *a, const Object *b) -> bool {
    const int name_cmp = compare_ustring_lex(a->name, b->name);
    if (name_cmp != 0) {
      return name_cmp < 0;
    }
    const Geometry *ga = a->get_geometry();
    const Geometry *gb = b->get_geometry();
    const int geom_cmp = compare_ustring_lex(ga ? ga->name : ustring(), gb ? gb->name : ustring());
    if (geom_cmp != 0) {
      return geom_cmp < 0;
    }
    return a->get_random_id() < b->get_random_id();
  };
  if (!std::is_sorted(scene->objects.begin(), scene->objects.end(), object_less)) {
    scene->objects.stable_sort(object_less);
    scene->object_manager->tag_update(scene, ObjectManager::UPDATE_ALL);
    /* GeometryManager::UPDATE_ALL guarantees a full top-level BVH rebuild in sync with the new
     * object->index values even when no separate OBJECT_ADDED/REMOVED tag accompanied the sort. */
    scene->geometry_manager->tag_update(scene, GeometryManager::UPDATE_ALL);
    scene->light_manager->tag_update(scene, LightManager::UPDATE_ALL);
  }

  auto group_less = [](const InstanceGroup *a, const InstanceGroup *b) -> bool {
    return compare_ustring_lex(a->name, b->name) < 0;
  };
  if (!std::is_sorted(
          scene->instance_groups.begin(), scene->instance_groups.end(), group_less))
  {
    scene->instance_groups.stable_sort(group_less);
    scene->object_manager->tag_update(scene, ObjectManager::UPDATE_ALL);
    scene->geometry_manager->tag_update(scene, GeometryManager::UPDATE_ALL);
  }
}

void HdCyclesSession::UpdateScene()
{
  _lightsDirty.store(false, std::memory_order_release);
  Scene *const scene = session->scene.get();

  FlushDeletedNodes();
  if (IsSceneOrderDirty()) {
    CanonicalizeSceneOrder();
  }

  // Update background depending on presence of a background light
  if (scene->light_manager->need_update()) {
    /* Atelier patch: skip disabled/invisible lights (e.g. ALab's invisible
     * lgt_LightDome must not shadow the active lgt_env_dome), and support
     * the production dual-dome pattern (e.g. Moana's sky_dome_env_llc +
     * sky_dome_cam_llc where the camera dome excludes the scene via
     * collection:lightLink:excludes and therefore has light_set_membership==0).
     * Because CanonicalizeSceneOrder() has already sorted scene->objects into
     * canonical SdfPath order, the first enabled env dome and camera dome are
     * deterministic across parallel Hydra sync arrival orders. */
    Light *env_dome = nullptr;
    Light *cam_dome = nullptr;
    bool have_lights = false;
    for (Object *object : scene->objects) {
      if (!object->get_geometry() || !object->get_geometry()->is_light()) {
        continue;
      }

      Light *light = static_cast<Light *>(object->get_geometry());
      /* LightManager::test_enabled_lights() repurposes BackgroundLight::is_enabled to track
       * whether a background MIS map is needed (clearing it to false for solid-color domes after
       * the first device_update). Hydra encodes dome light activity via strength (zero_float3()
       * when invisible/disabled, one_float3() when active — see hydra/light.cpp), matching
       * Light::has_contribution(). */
      const bool light_active = light->is_background_light() ?
                                    !is_zero(light->get_strength()) :
                                    light->get_is_enabled();
      if (!light_active) {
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
          canonicalize_shaders(scene);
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
    _globalAttrsDirty.store(true, std::memory_order_release);
  }

  EnsureGlobalAttributesLocked(scene);
}

void HdCyclesSession::EnsureGlobalAttributesLocked(const Scene *scene)
{
  const uint64_t current_rev =
      (scene && scene->shader_manager) ? scene->shader_manager->attributes_revision() : 0;
  if (_globalAttrsDirty.load(std::memory_order_acquire) ||
      current_rev != _lastShaderAttrsRevision.load(std::memory_order_acquire))
  {
    RefreshGlobalAttributesLocked(scene);
  }
}

void HdCyclesSession::RefreshGlobalAttributesLocked(const Scene *scene)
{
  const uint64_t current_rev =
      (scene && scene->shader_manager) ? scene->shader_manager->attributes_revision() : 0;
  auto snap = std::make_shared<GlobalAttrSnapshot>();
  if (scene) {
    for (int s = ATTR_STD_NONE + 1; s < ATTR_STD_NUM; ++s) {
      if (scene->need_global_attribute(static_cast<AttributeStandard>(s))) {
        snap->std_attrs.set(static_cast<size_t>(s));
      }
    }
    snap->per_shader.reserve(scene->shaders.size());
    for (const Shader *shader : scene->shaders) {
      if (!shader) {
        continue;
      }
      for (const AttributeRequest &req : shader->global_attributes.requests) {
        if (req.std != ATTR_STD_NONE && req.std < ATTR_STD_NUM) {
          snap->std_attrs.set(static_cast<size_t>(req.std));
        }
        if (!req.name.empty()) {
          snap->named_attrs.insert(req.name);
        }
      }
      if (!shader->attributes.requests.empty()) {
        GlobalAttrSnapshot::ShaderAttrEntry &entry = snap->per_shader[shader];
        for (const AttributeRequest &req : shader->attributes.requests) {
          if (req.std != ATTR_STD_NONE && req.std < ATTR_STD_NUM) {
            entry.std_attrs.set(static_cast<size_t>(req.std));
          }
          if (!req.name.empty()) {
            entry.named_attrs.insert(req.name);
          }
        }
      }
    }

    /* Merge AttributeRequestSets from all InstanceGroup override shaders onto
     * every reachable leaf prototype Geometry so Phase-2 PopulatePrimvars()
     * populates UVs/primvars needed by overriding materials. */
    if (!scene->instance_groups.empty()) {
      unordered_map<const InstanceGroup *, vector<const Geometry *>> group_geoms;
      std::function<const vector<const Geometry *> &(const InstanceGroup *,
                                                     unordered_set<const InstanceGroup *> &)>
          collect_group_geoms = [&](const InstanceGroup *group,
                                    unordered_set<const InstanceGroup *> &visiting)
          -> const vector<const Geometry *> & {
        auto cached = group_geoms.find(group);
        if (cached != group_geoms.end()) {
          return cached->second;
        }
        vector<const Geometry *> &out = group_geoms[group];
        if (!group || !visiting.insert(group).second) {
          return out;
        }
        unordered_set<const Geometry *> unique_geoms;
        for (const InstanceEntry &entry : group->entries) {
          if (!entry.child) {
            continue;
          }
          if (entry.child_type == InstanceEntry::CHILD_OBJECT) {
            const Geometry *geom = static_cast<const Object *>(entry.child)->get_geometry();
            if (geom) {
              unique_geoms.insert(geom);
            }
          }
          else {
            const InstanceGroup *child_group = static_cast<const InstanceGroup *>(entry.child);
            const vector<const Geometry *> &child_geoms = collect_group_geoms(
                child_group, visiting);
            unique_geoms.insert(child_geoms.begin(), child_geoms.end());
          }
        }
        visiting.erase(group);
        out.assign(unique_geoms.begin(), unique_geoms.end());
        return out;
      };

      for (const InstanceGroup *group : scene->instance_groups) {
        if (!group) {
          continue;
        }
        for (const InstanceEntry &entry : group->entries) {
          if (!entry.child) {
            continue;
          }
          vector<const Shader *> overrides;
          if (entry.group_shader_override != nullptr) {
            overrides.push_back(entry.group_shader_override);
          }
          for (const Shader *sh : entry.instance_shader_overrides) {
            if (sh != nullptr) {
              overrides.push_back(sh);
            }
          }
          if (overrides.empty()) {
            continue;
          }

          auto merge_onto_geom = [&](const Geometry *geom) {
            if (!geom) {
              return;
            }
            GlobalAttrSnapshot::ShaderAttrEntry &dst = snap->per_geom_overrides[geom];
            for (const Shader *sh : overrides) {
              const auto it = snap->per_shader.find(sh);
              if (it == snap->per_shader.end()) {
                continue;
              }
              dst.std_attrs |= it->second.std_attrs;
              for (const ustring &attr_name : it->second.named_attrs) {
                dst.named_attrs.insert(attr_name);
              }
            }
          };

          if (entry.child_type == InstanceEntry::CHILD_OBJECT) {
            merge_onto_geom(static_cast<const Object *>(entry.child)->get_geometry());
          }
          else {
            unordered_set<const InstanceGroup *> visiting;
            visiting.insert(group);
            const vector<const Geometry *> &geoms = collect_group_geoms(
                static_cast<const InstanceGroup *>(entry.child), visiting);
            for (const Geometry *geom : geoms) {
              merge_onto_geom(geom);
            }
          }
        }
      }
    }

    /* Merge AttributeRequestSets from flattened-fallback per-instance override shaders
     * onto their prototype Geometry before Phase-2 Populate(). */
    {
      std::lock_guard<std::mutex> lock(_materialBindingsMutex);
      for (const auto &kv : _geometryOverrideShaders) {
        const Geometry *geom = kv.first;
        if (!geom || kv.second.empty()) {
          continue;
        }
        GlobalAttrSnapshot::ShaderAttrEntry &dst = snap->per_geom_overrides[geom];
        for (const Shader *sh : kv.second) {
          const auto it = snap->per_shader.find(sh);
          if (it == snap->per_shader.end()) {
            continue;
          }
          dst.std_attrs |= it->second.std_attrs;
          for (const ustring &attr_name : it->second.named_attrs) {
            dst.named_attrs.insert(attr_name);
          }
        }
      }
    }
  }

  {
    std::lock_guard<std::mutex> lock(_globalAttrsMutex);
    _globalAttrSnapshot = std::move(snap);
  }
  _lastShaderAttrsRevision.store(current_rev, std::memory_order_release);
  _globalAttrsDirty.store(false, std::memory_order_release);
}

bool HdCyclesSession::NeedAttributeForGeometry(const Geometry *geom, AttributeStandard std) const
{
  if (std == ATTR_STD_NONE || static_cast<size_t>(std) >= ATTR_STD_NUM) {
    return false;
  }

  std::shared_ptr<const GlobalAttrSnapshot> snap;
  {
    std::lock_guard<std::mutex> lock(_globalAttrsMutex);
    snap = _globalAttrSnapshot;
  }
  if (!snap) {
    return false;
  }
  if (snap->std_attrs.test(static_cast<size_t>(std))) {
    return true;
  }

  if (geom) {
    for (const Node *node : geom->get_used_shaders()) {
      const Shader *shader = static_cast<const Shader *>(node);
      if (!shader) {
        continue;
      }
      const auto it = snap->per_shader.find(shader);
      if (it != snap->per_shader.end() && it->second.std_attrs.test(static_cast<size_t>(std))) {
        return true;
      }
    }
    const auto ovIt = snap->per_geom_overrides.find(geom);
    if (ovIt != snap->per_geom_overrides.end() &&
        ovIt->second.std_attrs.test(static_cast<size_t>(std)))
    {
      return true;
    }
  }

  return false;
}

bool HdCyclesSession::NeedAttributeForGeometry(const Geometry *geom, ustring name) const
{
  if (name.empty()) {
    return false;
  }

  std::shared_ptr<const GlobalAttrSnapshot> snap;
  {
    std::lock_guard<std::mutex> lock(_globalAttrsMutex);
    snap = _globalAttrSnapshot;
  }
  if (!snap) {
    return false;
  }
  if (snap->named_attrs.find(name) != snap->named_attrs.end()) {
    return true;
  }

  if (geom) {
    for (const Node *node : geom->get_used_shaders()) {
      const Shader *shader = static_cast<const Shader *>(node);
      if (!shader) {
        continue;
      }
      const auto it = snap->per_shader.find(shader);
      if (it != snap->per_shader.end() &&
          it->second.named_attrs.find(name) != it->second.named_attrs.end())
      {
        return true;
      }
    }
    const auto ovIt = snap->per_geom_overrides.find(geom);
    if (ovIt != snap->per_geom_overrides.end() &&
        ovIt->second.named_attrs.find(name) != ovIt->second.named_attrs.end())
    {
      return true;
    }
  }

  return false;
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

  RefreshGlobalAttributesLocked(scene);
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

bool HdCyclesSession::HasAovBinding(const TfToken &aovName) const
{
  std::lock_guard<std::mutex> lock(_aovMutex);
  for (const HdRenderPassAovBinding &binding : _aovBindings) {
    if (binding.aovName == aovName) {
      return true;
    }
  }
  return false;
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
