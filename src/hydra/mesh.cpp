/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/mesh.h"
#include "hydra/geometry.inl"
#include "hydra/util.h"
#include "scene/mesh.h"

#include <pxr/base/gf/vec2f.h>
#include <pxr/imaging/hd/geomSubsetSchema.h>
#include <pxr/imaging/hd/legacyDisplayStyleSchema.h>
#include <pxr/imaging/hd/materialBindingSchema.h>
#include <pxr/imaging/hd/materialBindingsSchema.h>
#include <pxr/imaging/hd/meshSchema.h>
#include <pxr/imaging/hd/meshTopologySchema.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/subdivisionTagsSchema.h>

HDCYCLES_NAMESPACE_OPEN_SCOPE

namespace {

void RemoveUVTangents(AttributeSet &attributes, const ustring &name)
{
  for (const char *suffix :
       {".tangent", ".tangent_sign", ".undisplaced_tangent", ".undisplaced_tangent_sign"})
  {
    attributes.remove(ustring(name.string() + suffix));
  }
}

VtValue ComputeFaceVaryingUVPrimvar(VtValue value,
                                    const HdInterpolation interpolation,
                                    const HdMeshTopology &topology)
{
  if (!value.IsHolding<VtVec2fArray>()) {
    return VtValue();
  }

  const VtVec2fArray &uvs = value.UncheckedGet<VtVec2fArray>();
  const VtIntArray &counts = topology.GetFaceVertexCounts();
  const VtIntArray &indices = topology.GetFaceVertexIndices();
  size_t numCorners = 0;
  for (const int count : counts) {
    if (count < 0 || size_t(count) > indices.size() - numCorners) {
      return VtValue();
    }
    numCorners += count;
  }
  if (numCorners != indices.size() || uvs.empty()) {
    return VtValue();
  }

  if (interpolation == HdInterpolationFaceVarying) {
    if (uvs.size() < numCorners) {
      return VtValue();
    }
    /* Ignore values past the last corner, as triangulation does. */
    return uvs.size() == numCorners ?
               value :
               VtValue(VtVec2fArray(uvs.cbegin(), uvs.cbegin() + numCorners));
  }

  if (interpolation == HdInterpolationUniform && uvs.size() < counts.size()) {
    return VtValue();
  }

  VtVec2fArray cornerUVs;
  cornerUVs.reserve(numCorners);
  size_t corner = 0;
  for (size_t face = 0; face < counts.size(); ++face) {
    for (int i = 0; i < counts[face]; ++i, ++corner) {
      size_t index = 0;
      if (interpolation == HdInterpolationUniform) {
        index = face;
      }
      else if (interpolation == HdInterpolationVertex || interpolation == HdInterpolationVarying) {
        if (indices[corner] < 0 || size_t(indices[corner]) >= uvs.size()) {
          return VtValue();
        }
        index = indices[corner];
      }
      cornerUVs.push_back(uvs[index]);
    }
  }
  return VtValue(std::move(cornerUVs));
}

template<typename T>
VtValue ComputeTriangulatedUniformPrimvar(VtValue value, const VtIntArray &primitiveParams)
{
  T output;
  output.reserve(primitiveParams.size());
  const T &input = value.Get<T>();

  for (size_t i = 0; i < primitiveParams.size(); ++i) {
    const int faceIndex = HdMeshUtil::DecodeFaceIndexFromCoarseFaceParam(primitiveParams[i]);

    output.push_back(input[faceIndex]);
  }

  return VtValue(output);
}

VtValue ComputeTriangulatedUniformPrimvar(VtValue value,
                                          const HdType valueType,
                                          const VtIntArray &primitiveParams)
{
  switch (valueType) {
    case HdTypeFloat:
      return ComputeTriangulatedUniformPrimvar<VtFloatArray>(value, primitiveParams);
    case HdTypeFloatVec2:
      return ComputeTriangulatedUniformPrimvar<VtVec2fArray>(value, primitiveParams);
    case HdTypeFloatVec3:
      return ComputeTriangulatedUniformPrimvar<VtVec3fArray>(value, primitiveParams);
    case HdTypeFloatVec4:
      return ComputeTriangulatedUniformPrimvar<VtVec4fArray>(value, primitiveParams);
    default:
      TF_RUNTIME_ERROR("Unsupported attribute type %d", static_cast<int>(valueType));
      return VtValue();
  }
}

VtValue ComputeTriangulatedFaceVaryingPrimvar(VtValue value,
                                              const HdType valueType,
                                              HdMeshUtil &meshUtil)
{
  if (meshUtil.ComputeTriangulatedFaceVaryingPrimvar(
          HdGetValueData(value), value.GetArraySize(), valueType, &value)
#if PXR_VERSION >= 2511
      != HdMeshComputationResult::Error
#endif
  )
  {
    return value;
  }

  return VtValue();
}

}  // namespace

Transform convert_transform(const GfMatrix4d &matrix)
{
  return make_transform(matrix[0][0],
                        matrix[1][0],
                        matrix[2][0],
                        matrix[3][0],
                        matrix[0][1],
                        matrix[1][1],
                        matrix[2][1],
                        matrix[3][1],
                        matrix[0][2],
                        matrix[1][2],
                        matrix[2][2],
                        matrix[3][2]);
}

HdCyclesMesh::HdCyclesMesh(const SdfPath &rprimId)
    : HdCyclesGeometry(rprimId), _util(&_topology, rprimId)
{
}

HdCyclesMesh::~HdCyclesMesh() = default;

HdDirtyBits HdCyclesMesh::GetInitialDirtyBitsMask() const
{
  HdDirtyBits bits = HdCyclesGeometry::GetInitialDirtyBitsMask();
  bits |= HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyNormals |
          HdChangeTracker::DirtyPrimvar | HdChangeTracker::DirtyTopology |
          HdChangeTracker::DirtyDisplayStyle | HdChangeTracker::DirtySubdivTags;
  return bits;
}

HdDirtyBits HdCyclesMesh::_PropagateDirtyBits(HdDirtyBits bits) const
{
  if (bits & (HdChangeTracker::DirtyMaterialId)) {
    // Update used shaders from geometry subsets if any exist in the topology
    bits |= HdChangeTracker::DirtyTopology;
  }

  if (bits & (HdChangeTracker::DirtyTopology | HdChangeTracker::DirtyDisplayStyle |
              HdChangeTracker::DirtySubdivTags))
  {
    // Do full topology update when display style or subdivision changes
    bits |= HdChangeTracker::DirtyTopology | HdChangeTracker::DirtyDisplayStyle |
            HdChangeTracker::DirtySubdivTags;
  }

  if (bits & (HdChangeTracker::DirtyTopology)) {
    // Changing topology clears the geometry, so need to populate everything again
    bits |= HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyNormals |
            HdChangeTracker::DirtyPrimvar;
  }

  return bits;
}


/* W6 gather/commit split (docs/performance-plan.md): USD runs per-prim
 * Sync in parallel across its worker pool, but the scene mutex serializes
 * everything that used to happen inside it — including the scene-index
 * reads. Gather does those reads here (no lock): topology and subdiv
 * tags, the implicit-to-mesh resolution they trigger, points, normals,
 * primvar values, and the triangulation of the topology. The commit
 * (Populate* below) writes the Cycles mesh under the mutex the Sync
 * caller holds, reading only what Gather stashed in _gathered. */

void HdCyclesMesh::Gather(HdSceneDelegate *sceneDelegate, HdDirtyBits dirtyBits)
{
  _gathered = Gathered();

  /* Match Populate(): when primvars change on a subdivided or true-displacement
   * mesh, topology/points/normals must be re-gathered so Populate() does not
   * clear the mesh and read empty _gathered arrays. */
  if (_geom && (dirtyBits & HdChangeTracker::DirtyPrimvar) &&
      (_geom->get_subdivision_type() != Mesh::SUBDIVISION_NONE || _geom->has_true_displacement()))
  {
    dirtyBits |= HdChangeTracker::DirtyTopology | HdChangeTracker::DirtyPoints |
                 HdChangeTracker::DirtyNormals;
  }

  const HdSceneIndexPrim prim = GetPrim(sceneDelegate, GetId());

  if (HdChangeTracker::IsTopologyDirty(dirtyBits, GetId())) {
    _gathered.topology = true;

    const HdLegacyDisplayStyleSchema displayStyleSchema =
        HdLegacyDisplayStyleSchema::GetFromParent(prim.dataSource);

    _gathered.refineLevel = 0;
    if (auto ds = displayStyleSchema.GetRefineLevel()) {
      _gathered.refineLevel = ds->GetTypedValue(0.0f);
    }
    _gathered.flatShading = false;
    if (auto ds = displayStyleSchema.GetFlatShadingEnabled()) {
      _gathered.flatShading = ds->GetTypedValue(0.0f);
    }

    const HdMeshSchema meshSchema = HdMeshSchema::GetFromParent(prim.dataSource);
    const HdMeshTopologySchema topoSchema = meshSchema.GetTopology();

    TfToken scheme = PxOsdOpenSubdivTokens->none;
    if (auto ds = meshSchema.GetSubdivisionScheme()) {
      scheme = ds->GetTypedValue(0.0f);
    }
    TfToken orientation = HdTokens->rightHanded;
    if (auto ds = topoSchema.GetOrientation()) {
      orientation = ds->GetTypedValue(0.0f);
    }
    VtIntArray faceVertexCounts;
    if (auto ds = topoSchema.GetFaceVertexCounts()) {
      faceVertexCounts = ds->GetTypedValue(0.0f);
    }
    VtIntArray faceVertexIndices;
    if (auto ds = topoSchema.GetFaceVertexIndices()) {
      faceVertexIndices = ds->GetTypedValue(0.0f);
    }
    VtIntArray holeIndices;
    if (auto ds = topoSchema.GetHoleIndices()) {
      holeIndices = ds->GetTypedValue(0.0f);
    }

    _topology = HdMeshTopology(scheme, orientation, faceVertexCounts,
                              faceVertexIndices, holeIndices, _gathered.refineLevel);

    /* Geom subsets are published as child prims of the mesh in the scene index. */
    HdGeomSubsets geomSubsetsList;
    if (HdSceneIndexBaseRefPtr si = sceneDelegate->GetRenderIndex().GetTerminalSceneIndex()) {
      for (const SdfPath &childPath : si->GetChildPrimPaths(GetId())) {
        const HdSceneIndexPrim childPrim = si->GetPrim(childPath);
        if (childPrim.primType != HdPrimTypeTokens->geomSubset) {
          continue;
        }
        const HdGeomSubsetSchema subsetSchema = HdGeomSubsetSchema::GetFromParent(
            childPrim.dataSource);
        /* Only face subsets supported here, not point or curve subsets. */
        if (auto typeDs = subsetSchema.GetType()) {
          if (typeDs->GetTypedValue(0.0f) != HdGeomSubsetSchemaTokens->typeFaceSet) {
            continue;
          }
        }
        HdGeomSubset subset;
        subset.type = HdGeomSubset::TypeFaceSet;
        if (auto ds = subsetSchema.GetIndices()) {
          subset.indices = ds->GetTypedValue(0.0f);
        }
        if (auto pathDs = HdMaterialBindingsSchema::GetFromParent(childPrim.dataSource)
                              .GetMaterialBinding()
                              .GetPath())
        {
          subset.materialId = pathDs->GetTypedValue(0.0f);
        }
        geomSubsetsList.push_back(subset);
      }
    }
    _topology.SetGeomSubsets(geomSubsetsList);

    /* Resolve geomSubset material Sprims unlocked during Gather so Phase-1
     * PopulateShadersLocked() only binds shaders under SceneLock. */
    _gathered.subsetMaterials.reserve(geomSubsetsList.size());
    for (const HdGeomSubset &subset : geomSubsetsList) {
      const auto *const mat = static_cast<const HdCyclesMaterial *>(
          sceneDelegate->GetRenderIndex().GetSprim(HdPrimTypeTokens->material, subset.materialId));
      _gathered.subsetMaterials.push_back(mat);
    }

    /* The same predicate the commit uses to pick the subdivision type —
     * it decides whether subdiv tags are gathered (and whether the
     * commit will triangulate). */
    const bool subdivision =
        ((scheme == PxOsdOpenSubdivTokens->bilinear ||
          scheme == PxOsdOpenSubdivTokens->catmullClark) &&
         _gathered.refineLevel > 0);

    if (subdivision) {
      /* l'Atelier patch 0034: UsdImaging's scene-index layout nests
       * subdivisionTags UNDER the mesh schema container
       * (usdImaging/dataSourceMesh.cpp publishes it as
       * HdMeshSchemaTokens->subdivisionTags), so the prim-level read this
       * line used to be found nothing in a UsdImaging chain: creases and
       * corners authored on ingested meshes never reached the OSD registry
       * (measured: the prim-level schema is null end to end, and a
       * fully-creased cube rendered as a smooth disc). The mesh-schema
       * read hits UsdImaging's layout; the prim-level read stays as the
       * fallback for flat (HAPD-style) chains. */
      const HdSubdivisionTagsSchema subdivSchema =
          meshSchema ? meshSchema.GetSubdivisionTags()
                     : HdSubdivisionTagsSchema::GetFromParent(prim.dataSource);
      PxOsdSubdivTags subdivTags;
      if (auto ds = subdivSchema.GetInterpolateBoundary()) {
        subdivTags.SetVertexInterpolationRule(ds->GetTypedValue(0.0f));
      }
      if (auto ds = subdivSchema.GetFaceVaryingLinearInterpolation()) {
        subdivTags.SetFaceVaryingInterpolationRule(ds->GetTypedValue(0.0f));
      }
      if (auto ds = subdivSchema.GetTriangleSubdivisionRule()) {
        subdivTags.SetTriangleSubdivision(ds->GetTypedValue(0.0f));
      }
      if (auto ds = subdivSchema.GetCornerIndices()) {
        subdivTags.SetCornerIndices(ds->GetTypedValue(0.0f));
      }
      if (auto ds = subdivSchema.GetCornerSharpnesses()) {
        subdivTags.SetCornerWeights(ds->GetTypedValue(0.0f));
      }
      if (auto ds = subdivSchema.GetCreaseIndices()) {
        subdivTags.SetCreaseIndices(ds->GetTypedValue(0.0f));
      }
      if (auto ds = subdivSchema.GetCreaseLengths()) {
        subdivTags.SetCreaseLengths(ds->GetTypedValue(0.0f));
      }
      if (auto ds = subdivSchema.GetCreaseSharpnesses()) {
        subdivTags.SetCreaseWeights(ds->GetTypedValue(0.0f));
      }
      _topology.SetSubdivTags(subdivTags);
    }
    else {
      _util.ComputeTriangleIndices(&_gathered.triangles, &_primitiveParams);
    }
  }

  const HdPrimvarsSchema primvars = HdPrimvarsSchema::GetFromParent(prim.dataSource);

  /* l'Atelier subdivision controls (docs/subdivision-plan.md SB5): the
   * renderer-family dicing knobs ride constant primvars authored on the
   * mesh (renderer-neutral levels ride legacy displayStyle, which this
   * delegate already reads as refineLevel). Read on every gather so a
   * primvar-only resync picks up changes; PopulateTopology applies them
   * on topology syncs. Absent primvars keep the engine defaults. */
  {
    const VtValue rate =
        ReadPrimvar(primvars, TfToken("cycles:subdivision:dicingRate"));
    if (rate.IsHolding<float>()) {
      _gathered.subdDicingRate = rate.Get<float>();
    }
    const VtValue space =
        ReadPrimvar(primvars, TfToken("cycles:subdivision:adaptiveSpace"));
    if (space.IsHolding<TfToken>()) {
      const TfToken spaceToken = space.Get<TfToken>();
      if (spaceToken == TfToken("object")) {
        _gathered.subdAdaptiveSpace = Mesh::SUBDIVISION_ADAPTIVE_SPACE_OBJECT;
      }
      else if (spaceToken == TfToken("pixel")) {
        _gathered.subdAdaptiveSpace = Mesh::SUBDIVISION_ADAPTIVE_SPACE_PIXEL;
      }
      else {
        TF_WARN("Unknown cycles:subdivision:adaptiveSpace token '%s' on %s "
                "(expected pixel or object), keeping the current value",
                spaceToken.GetText(), GetId().GetText());
      }
    }
  }

  if (dirtyBits & HdChangeTracker::DirtyPoints) {
    const VtValue value = ReadPrimvar(primvars, HdTokens->points);
    if (value.IsHolding<VtVec3fArray>()) {
      _gathered.pointsData = value.UncheckedGet<VtVec3fArray>();
      _gathered.points = true;
    }
    else {
      TF_WARN("Invalid points data for %s", GetId().GetText());
      _gathered.points = false;
    }
  }

  // Must be gathered after topology, so that normals attribute size can be calculated
  if (dirtyBits & HdChangeTracker::DirtyNormals) {
    _gathered.normals = false;
    const HdInterpolation interpolation = ReadPrimvarInterpolation(primvars, HdTokens->normals);
    if (interpolation != HdInterpolationCount) {
      const VtValue value = ReadPrimvar(primvars, HdTokens->normals);
      if (value.IsHolding<VtVec3fArray>()) {
        _gathered.normalsData = value.UncheckedGet<VtVec3fArray>();
        _gathered.normalsInterpolation = interpolation;
        _gathered.normals = true;
      }
      else {
        TF_WARN("Invalid normals data for %s", GetId().GetText());
      }
    }
  }

  // Must be gathered after topology, so that appropriate attribute set can be selected
  if (dirtyBits & HdChangeTracker::DirtyPrimvar) {
    _gathered.primvars.clear();

    static const HdInterpolation interpolations[] = {
        HdInterpolationFaceVarying,
        HdInterpolationUniform,
        HdInterpolationVertex,
        HdInterpolationVarying,
        HdInterpolationConstant,
    };

    for (const HdInterpolation interpolation : interpolations) {
      for (const TfToken &primvarName : PrimvarNamesAtInterpolation(primvars, interpolation)) {
        // Skip special primvars that are handled separately
        if (primvarName == HdTokens->points || primvarName == HdTokens->normals ||
            primvarName == TfToken("cycles:sss_group_id") ||
            primvarName == TfToken("cycles:sss_priority"))
        {
          continue;
        }

        VtValue value = ReadPrimvar(primvars, primvarName);
        if (value.IsEmpty()) {
          continue;
        }

        GatheredPrimvar gathered;
        gathered.name = primvarName;
        gathered.role = ReadPrimvarRole(primvars, primvarName);
        gathered.value = std::move(value);
        gathered.interpolation = interpolation;
        _gathered.primvars.push_back(std::move(gathered));
      }
    }
  }
}

void HdCyclesMesh::PopulateShadersLocked(HdSceneDelegate *sceneDelegate,
                                         HdDirtyBits /*dirtyBits*/,
                                         Scene *scene)
{
  if (!_gathered.topology) {
    return;
  }

  const HdGeomSubsets &geomSubsets = _topology.GetGeomSubsets();
  _gathered.subsetShaderIndices.clear();

  /* Copy (never std::move!) _geom->get_used_shaders() so set_used_shaders()
   * properly dereferences all old shaders and references the new ones under
   * SceneLock without leaking Shader::ref_count. */
  array<Node *> usedShaders = _geom->get_used_shaders();
  if (usedShaders.empty()) {
    usedShaders.push_back_slow(scene->default_surface);
  }
  const size_t prevCount = usedShaders.size();
  usedShaders.resize(1);

  if (!geomSubsets.empty()) {
    _gathered.subsetShaderIndices.reserve(geomSubsets.size());
    std::unordered_map<SdfPath, int, SdfPath::Hash> materials;

    for (size_t i = 0; i < geomSubsets.size(); ++i) {
      const HdGeomSubset &geomSubset = geomSubsets[i];
      TF_VERIFY(geomSubset.type == HdGeomSubset::TypeFaceSet);

      int shaderIdx = 0;
      const auto it = materials.find(geomSubset.materialId);
      if (it != materials.end()) {
        shaderIdx = it->second;
      }
      else {
        const HdCyclesMaterial *material = (i < _gathered.subsetMaterials.size()) ?
                                               _gathered.subsetMaterials[i] :
                                               static_cast<const HdCyclesMaterial *>(
                                                   sceneDelegate->GetRenderIndex().GetSprim(
                                                       HdPrimTypeTokens->material,
                                                       geomSubset.materialId));
        if (material && material->GetCyclesShader()) {
          Shader *subsetShader = material->GetCyclesShader();
          subsetShader->tag_used(scene);
          shaderIdx = static_cast<int>(usedShaders.size());
          usedShaders.push_back_slow(subsetShader);
          materials.emplace(geomSubset.materialId, shaderIdx);
        }
      }
      _gathered.subsetShaderIndices.push_back(shaderIdx);
    }
  }

  if (!geomSubsets.empty() || prevCount > 1) {
    _geom->set_used_shaders(usedShaders);
  }
}

void HdCyclesMesh::Populate(HdSceneDelegate * /*sceneDelegate*/,
                            HdCyclesSession *session,
                            HdDirtyBits dirtyBits,
                            bool &rebuild)
{
  _needsAttrTagUpdate = false;

  /* Rebuild subdivision and displacement from the authored geometry when primvars change.
   * Gather() applied the exact same condition so _gathered holds fresh topology/points/normals. */
  if ((dirtyBits & HdChangeTracker::DirtyPrimvar) &&
      (_geom->get_subdivision_type() != Mesh::SUBDIVISION_NONE || _geom->has_true_displacement()))
  {
    dirtyBits |= HdChangeTracker::DirtyTopology | HdChangeTracker::DirtyPoints |
                 HdChangeTracker::DirtyNormals;
  }

  if (HdChangeTracker::IsTopologyDirty(dirtyBits, GetId())) {
    PopulateTopology();
  }

  if (dirtyBits & HdChangeTracker::DirtyPoints) {
    PopulatePoints();
  }

  // Must happen after topology update, so that normals attribute size can be calculated
  if (dirtyBits & HdChangeTracker::DirtyNormals) {
    PopulateNormals();
  }

  // Must happen after topology update, so that appropriate attribute set can be selected
  if (dirtyBits & HdChangeTracker::DirtyPrimvar) {
    PopulatePrimvars(session);
  }

  rebuild = (_geom->triangles_is_modified()) || (_geom->subd_start_corner_is_modified()) ||
            (_geom->subd_num_corners_is_modified()) || (_geom->subd_shader_is_modified()) ||
            (_geom->subd_smooth_is_modified()) || (_geom->subd_ptex_offset_is_modified()) ||
            (_geom->subd_face_corners_is_modified());

  /* Release transient gather buffers once committed to Cycles' Mesh so
   * large stages do not retain duplicate triangulated index arrays and
   * primvar VtValues across all HdCyclesMesh instances. */
  _gathered.triangles = VtVec3iArray();
  _gathered.pointsData = VtVec3fArray();
  _gathered.normalsData = VtVec3fArray();
  _gathered.primvars.clear();
  _gathered.primvars.shrink_to_fit();
  _gathered.subsetMaterials.clear();
  _gathered.subsetMaterials.shrink_to_fit();
  _gathered.subsetShaderIndices.clear();
  _gathered.subsetShaderIndices.shrink_to_fit();
}

void HdCyclesMesh::PopulatePostLocked(Scene *scene)
{
  if (_needsAttrTagUpdate) {
    _needsAttrTagUpdate = false;
    /* An attribute-only edit does not need a BVH update; tangent computation
     * queries need_attribute(scene, ...) and tag_update touches geometry_manager,
     * so both run under Phase-3 SceneLock. */
    _geom->add_vertex_normals();
    _geom->update_tangents(scene, true);
    _geom->update_tangents(scene, false);
    _geom->tag_update(scene, false);
  }
}

void HdCyclesMesh::PopulatePoints()
{
  if (!_gathered.points) {
    return;
  }

  TF_VERIFY(_gathered.pointsData.size() >= static_cast<size_t>(_topology.GetNumPoints()));

  const bool subdivision = _geom->get_subdivision_type() != Mesh::SUBDIVISION_NONE;
  AttributeSet &attributes = (subdivision) ? _geom->subd_attributes : _geom->attributes;
  Attribute *attr_P = attributes.add(ATTR_STD_POSITION);
  packed_float3 *verts = attr_P->data_for_write<packed_float3>();

  std::copy_n(reinterpret_cast<const packed_float3 *>(_gathered.pointsData.data()),
              _topology.GetNumPoints(), verts);
  _geom->tag_position_modified();
}

void HdCyclesMesh::PopulateNormals()
{
  _geom->attributes.remove(ATTR_STD_VERTEX_NORMAL);

  // Authored normals should only exist on triangle meshes
  if (_geom->get_subdivision_type() != Mesh::SUBDIVISION_NONE) {
    return;
  }

  if (!_gathered.normals) {
    return;  // Ignore missing normals
  }

  const auto &normals = _gathered.normalsData;
  const HdInterpolation interpolation = _gathered.normalsInterpolation;

  if (interpolation == HdInterpolationConstant) {
    TF_VERIFY(normals.size() == 1);

    const GfVec3f constantNormal = normals[0];

    packed_normal *const N =
        _geom->attributes.add(ATTR_STD_VERTEX_NORMAL)->data_for_write<packed_normal>();
    for (size_t i = 0; i < _geom->num_verts(); ++i) {
      N[i] = packed_normal(make_float3(constantNormal[0], constantNormal[1], constantNormal[2]));
    }
  }
  else if (interpolation == HdInterpolationUniform) {
    TF_VERIFY(normals.size() == static_cast<size_t>(_topology.GetNumFaces()));
    /* Nothing to do, face normals are computed on demand in the kernel. */
  }
  else if (interpolation == HdInterpolationVertex || interpolation == HdInterpolationVarying) {
    TF_VERIFY(normals.size() == static_cast<size_t>(_topology.GetNumPoints()) &&
              static_cast<size_t>(_topology.GetNumPoints()) == _geom->num_verts());

    packed_normal *const N =
        _geom->attributes.add(ATTR_STD_VERTEX_NORMAL)->data_for_write<packed_normal>();
    for (size_t i = 0; i < _geom->num_verts(); ++i) {
      N[i] = packed_normal(make_float3(normals[i][0], normals[i][1], normals[i][2]));
    }
  }
  else if (interpolation == HdInterpolationFaceVarying) {
    TF_VERIFY(normals.size() == static_cast<size_t>(_topology.GetNumFaceVaryings()));

    // TODO: Cycles has no per-corner normals, so ignore until supported.
  }
}

void HdCyclesMesh::PopulatePrimvars(HdCyclesSession *session)
{
  const bool subdivision = _geom->get_subdivision_type() != Mesh::SUBDIVISION_NONE;
  AttributeSet &attributes = subdivision ? _geom->subd_attributes : _geom->attributes;

  /* Remove UVs before reading them again. */
  while (const Attribute *previous = attributes.find(ATTR_STD_UV)) {
    RemoveUVTangents(_geom->attributes, previous->name);
    attributes.remove(previous->name);
  }

  for (const GatheredPrimvar &primvar : _gathered.primvars) {
    const TfToken &primvarName = primvar.name;
    const HdInterpolation interpolation = primvar.interpolation;
    const TfToken &role = primvar.role;
    VtValue value = primvar.value;
    const ustring name(primvarName.GetString());
    const HdType valueType = HdGetValueTupleType(value).type;

    /* Remove previous attribute to recreate, in case type, role or interpolation changed. */
    if (Attribute *previous = attributes.find(name)) {
      if (previous->std == ATTR_STD_NONE || previous->std == ATTR_STD_UV ||
          previous->std == ATTR_STD_VERTEX_COLOR)
      {
        RemoveUVTangents(_geom->attributes, name);
        attributes.remove(name);
      }
    }

    AttributeStandard std = ATTR_STD_NONE;
    if (role == HdPrimvarRoleTokens->textureCoordinate && valueType == HdTypeFloatVec2) {
      std = ATTR_STD_UV;
    }
    else if (interpolation == HdInterpolationVertex) {
      if (primvarName == HdTokens->displayColor || role == HdPrimvarRoleTokens->color) {
        std = ATTR_STD_VERTEX_COLOR;
      }
      else if (primvarName == HdTokens->normals) {
        std = ATTR_STD_VERTEX_NORMAL;
      }
    }
    else if (primvarName == HdTokens->displayColor &&
             interpolation == HdInterpolationConstant)
    {
      if (value.IsHolding<VtVec3fArray>() && value.GetArraySize() == 1) {
        SetDisplayColor(value.UncheckedGet<VtVec3fArray>()[0]);
      }
    }

    // Skip attributes that are not needed
    if ((std != ATTR_STD_NONE && session->NeedAttributeForGeometry(_geom, std)) ||
        session->NeedAttributeForGeometry(_geom, name))
    {
      /* Constant texture coordinates may be scalars; attribute storage uses arrays. */
      if (role == HdPrimvarRoleTokens->textureCoordinate &&
          interpolation == HdInterpolationConstant)
      {
        if (value.IsHolding<GfVec2f>()) {
          value = VtVec2fArray{value.UncheckedGet<GfVec2f>()};
        }
        else if (value.IsHolding<GfVec3f>()) {
          value = VtVec3fArray{value.UncheckedGet<GfVec3f>()};
        }
        else if (value.IsHolding<GfVec4f>()) {
          value = VtVec4fArray{value.UncheckedGet<GfVec4f>()};
        }
      }

      HdInterpolation primvarInterpolation = interpolation;
      AttributeElement element = ATTR_ELEMENT_OBJECT;
      switch (interpolation) {
        case HdInterpolationFaceVarying:
          element = ATTR_ELEMENT_CORNER;
          break;
        case HdInterpolationUniform:
          element = ATTR_ELEMENT_FACE;
          break;
        case HdInterpolationVertex:
        case HdInterpolationVarying:
          element = ATTR_ELEMENT_VERTEX;
          break;
        case HdInterpolationConstant:
          element = ATTR_ELEMENT_OBJECT;
          break;
        default:
          continue;
      }

      /* Expand UVs to corners for Cycles tangent generation. Do this before
       * triangulation so the face-varying conversion handles polygons. */
      if (std == ATTR_STD_UV) {
        value = ComputeFaceVaryingUVPrimvar(value, primvarInterpolation, _topology);
        if (value.IsEmpty()) {
          TF_WARN("Invalid UV data for %s: %s", GetId().GetText(), primvarName.GetText());
          continue;
        }
        primvarInterpolation = HdInterpolationFaceVarying;
        element = ATTR_ELEMENT_CORNER;
      }

      if (!subdivision) {
        // Adjust attributes for polygons that were triangulated
        if (primvarInterpolation == HdInterpolationUniform) {
          value = ComputeTriangulatedUniformPrimvar(value, valueType, _primitiveParams);
          if (value.IsEmpty()) {
            continue;
          }
        }
        else if (primvarInterpolation == HdInterpolationFaceVarying) {
          value = ComputeTriangulatedFaceVaryingPrimvar(value, valueType, _util);
          if (value.IsEmpty() || !TF_VERIFY(value.GetArraySize() == _geom->num_triangles() * 3)) {
            continue;
          }
        }
      }

      ApplyPrimvars(attributes, name, value, element, std);
      if (subdivision && std == ATTR_STD_UV && interpolation != HdInterpolationFaceVarying) {
        /* Other domains used linear subdivision before corner conversion. */
        attributes.find(name)->flags |= ATTR_SUBDIVIDE_LINEAR_FVAR;
      }
    }
  }

  /* Tangents are derived from UVs and may include named or fallback maps. */
  for (const AttributeStandard std : {ATTR_STD_UV_TANGENT,
                                      ATTR_STD_UV_TANGENT_SIGN,
                                      ATTR_STD_UV_TANGENT_UNDISPLACED,
                                      ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED})
  {
    while (_geom->attributes.find(std)) {
      _geom->attributes.remove(std);
    }
  }

  if (!subdivision && !_geom->is_modified()) {
    /* An attribute-only edit does not need a BVH update; defer tangent
     * generation and tag_update(scene, false) to Phase-3 PopulatePostLocked(). */
    _needsAttrTagUpdate = true;
  }
}

void HdCyclesMesh::PopulateTopology()
{
  // Clear geometry before populating it again with updated topology
  _geom->clear(true);

  const TfToken subdivScheme = _topology.GetScheme();
  if (subdivScheme == PxOsdOpenSubdivTokens->bilinear && _topology.GetRefineLevel() > 0) {
    _geom->set_subdivision_type(Mesh::SUBDIVISION_LINEAR);
  }
  else if (subdivScheme == PxOsdOpenSubdivTokens->catmullClark && _topology.GetRefineLevel() > 0) {
    _geom->set_subdivision_type(Mesh::SUBDIVISION_CATMULL_CLARK);
  }
  else {
    _geom->set_subdivision_type(Mesh::SUBDIVISION_NONE);
  }

  const bool smooth = !_gathered.flatShading;
  const bool subdivision = _geom->get_subdivision_type() != Mesh::SUBDIVISION_NONE;

  // Initialize lookup table from polygon face to material shader index
  // (subset shader bindings were already applied under Phase-1 SceneLock).
  VtIntArray faceShaders(_topology.GetNumFaces(), 0);

  const HdGeomSubsets &geomSubsets = _topology.GetGeomSubsets();
  for (size_t i = 0; i < geomSubsets.size(); ++i) {
    const HdGeomSubset &geomSubset = geomSubsets[i];
    const int shaderIdx = (i < _gathered.subsetShaderIndices.size()) ?
                              _gathered.subsetShaderIndices[i] :
                              0;
    for (const int face : geomSubset.indices) {
      if (face >= 0 && static_cast<size_t>(face) < faceShaders.size()) {
        faceShaders[face] = shaderIdx;
      }
    }
  }

  const VtIntArray vertIndx = _topology.GetFaceVertexIndices();
  const VtIntArray vertCounts = _topology.GetFaceVertexCounts();

  if (!subdivision) {
    const VtVec3iArray &triangles = _gathered.triangles;

    _geom->resize_mesh(_topology.GetNumPoints(), triangles.size());

    int *geom_indices = _geom->get_triangles().data();
    for (size_t i = 0; i < _primitiveParams.size(); ++i) {
      const GfVec3i triangle = triangles[i];
      geom_indices[i * 3 + 0] = triangle[0];
      geom_indices[i * 3 + 1] = triangle[1];
      geom_indices[i * 3 + 2] = triangle[2];
    }

    int *shader = _geom->get_shader().data();
    for (size_t i = 0; i < _primitiveParams.size(); ++i) {
      const int faceIndex = HdMeshUtil::DecodeFaceIndexFromCoarseFaceParam(_primitiveParams[i]);
      shader[i] = faceShaders[faceIndex];
    }

    std::ranges::fill(_geom->get_smooth(), smooth);

    _geom->tag_triangles_modified();
    _geom->tag_shader_modified();
    _geom->tag_smooth_modified();
  }
  else {
    const PxOsdSubdivTags subdivTags = _topology.GetSubdivTags();

    size_t numCorners = 0;
    for (const int vertCount : vertCounts) {
      numCorners += vertCount;
    }

    _geom->resize_subd_faces(_topology.GetNumFaces(), numCorners);
    _geom->resize_mesh(_topology.GetNumPoints(), 0);
    Attribute *subd_attr_P = _geom->subd_attributes.add(ATTR_STD_POSITION);
    subd_attr_P->resize(_topology.GetNumPoints());

    std::copy_n(vertIndx.data(), vertIndx.size(), _geom->get_subd_face_corners().data());

    int *subd_start_corner = _geom->get_subd_start_corner().data();
    int *subd_num_corners = _geom->get_subd_num_corners().data();
    int *subd_ptex_offset = _geom->get_subd_ptex_offset().data();

    // TODO: Handle hole indices
    int ptex_offset = 0;
    size_t faceIndex = 0;
    size_t indexOffset = 0;
    for (const int vertCount : vertCounts) {
      subd_start_corner[faceIndex] = indexOffset;
      subd_num_corners[faceIndex] = vertCount;
      subd_ptex_offset[faceIndex] = ptex_offset;
      const int num_ptex = (vertCount == 4) ? 1 : vertCount;
      ptex_offset += num_ptex;

      faceIndex++;
      indexOffset += vertCount;
    }

    std::copy_n(faceShaders.data(), faceShaders.size(), _geom->get_subd_shader().data());
    std::ranges::fill(_geom->get_subd_smooth(), smooth);

    _geom->tag_subd_face_corners_modified();
    _geom->tag_subd_start_corner_modified();
    _geom->tag_subd_num_corners_modified();
    _geom->tag_subd_shader_modified();
    _geom->tag_subd_smooth_modified();
    _geom->tag_subd_ptex_offset_modified();

    const VtIntArray creaseLengths = subdivTags.GetCreaseLengths();
    if (!creaseLengths.empty()) {
      size_t numCreases = 0;
      for (const int creaseLength : creaseLengths) {
        numCreases += creaseLength - 1;
      }

      _geom->reserve_subd_creases(numCreases);

      const VtIntArray creaseIndices = subdivTags.GetCreaseIndices();
      const VtFloatArray creaseWeights = subdivTags.GetCreaseWeights();

      indexOffset = 0;
      size_t creaseLengthOffset = 0;
      size_t createWeightOffset = 0;
      for (const int creaseLength : creaseLengths) {
        for (int j = 0; j < creaseLength - 1; ++j, ++createWeightOffset) {
          const int v0 = creaseIndices[indexOffset + j];
          const int v1 = creaseIndices[indexOffset + j + 1];

          const float weight = creaseWeights.size() == creaseLengths.size() ?
                                   creaseWeights[creaseLengthOffset] :
                                   creaseWeights[createWeightOffset];

          _geom->add_edge_crease(v0, v1, weight);
        }

        indexOffset += creaseLength;
        creaseLengthOffset++;
      }

      const VtIntArray cornerIndices = subdivTags.GetCornerIndices();
      const VtFloatArray cornerWeights = subdivTags.GetCornerWeights();

      for (size_t i = 0; i < cornerIndices.size(); ++i) {
        _geom->add_vertex_crease(cornerIndices[i], cornerWeights[i]);
      }
    }

    /* The hardcoded 1.0 was the only value the delegate ever produced;
     * the gathered value keeps that default for meshes that author no
     * primvar (patch 0034, docs/subdivision-plan.md). */
    _geom->set_subd_dicing_rate(_gathered.subdDicingRate);
    _geom->set_subd_adaptive_space(
        static_cast<Mesh::SubdivisionAdaptiveSpace>(_gathered.subdAdaptiveSpace));
    _geom->set_subd_max_level(_topology.GetRefineLevel());
    if (!_instances.empty()) {
      _geom->set_subd_objecttoworld(_instances[0]->get_tfm());
    }
  }
}


void HdCyclesMesh::Finalize(PXR_NS::HdRenderParam *renderParam)
{
  _topology = HdMeshTopology();
  _primitiveParams.clear();

  HdCyclesGeometry<PXR_NS::HdMesh, Mesh>::Finalize(renderParam);
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
