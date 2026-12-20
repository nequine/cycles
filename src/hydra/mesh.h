/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"
#include "hydra/geometry.h"

#include <pxr/imaging/hd/mesh.h>
#include <pxr/imaging/hd/meshUtil.h>

HDCYCLES_NAMESPACE_OPEN_SCOPE

class HdCyclesMaterial;

class HdCyclesMesh final : public HdCyclesGeometry<PXR_NS::HdMesh, CCL_NS::Mesh> {
 public:
  HdCyclesMesh(const PXR_NS::SdfPath &rprimId);
  ~HdCyclesMesh() override;

  PXR_NS::HdDirtyBits GetInitialDirtyBitsMask() const override;

  void Finalize(PXR_NS::HdRenderParam *renderParam) override;

 private:
  PXR_NS::HdDirtyBits _PropagateDirtyBits(PXR_NS::HdDirtyBits bits) const override;

  /* W6 gather/commit split (docs/performance-plan.md): USD calls per-prim
   * Sync in parallel; the reads that used to run under the scene mutex now
   * run in Gather (parallel), and only the Cycles-state writes run in
   * Populate (the commit, scene mutex held by the caller). Everything
   * Gather read is stashed in _gathered. */
  void Gather(PXR_NS::HdSceneDelegate *sceneDelegate,
              PXR_NS::HdDirtyBits dirtyBits) override;

  void PopulateShadersLocked(PXR_NS::HdSceneDelegate *sceneDelegate,
                             PXR_NS::HdDirtyBits dirtyBits,
                             CCL_NS::Scene *scene) override;

  void Populate(PXR_NS::HdSceneDelegate *sceneDelegate,
                HdCyclesSession *session,
                PXR_NS::HdDirtyBits dirtyBits,
                bool &rebuild) override;

  void PopulatePostLocked(CCL_NS::Scene *scene) override;

  void PopulatePoints();
  void PopulateNormals();

  void PopulatePrimvars(HdCyclesSession *session);

  void PopulateTopology();

  struct GatheredPrimvar {
    PXR_NS::TfToken name;
    PXR_NS::TfToken role;
    PXR_NS::VtValue value;
    PXR_NS::HdInterpolation interpolation;
  };

  /* Everything read from the scene index during Gather. */
  struct Gathered {
    bool topology = false;
    int refineLevel = 0;
    bool flatShading = false;
    /* Triangulated indices for non-subdivision meshes (gather computes
     * them from the topology; the commit writes them into the Cycles
     * mesh). */
    PXR_NS::VtVec3iArray triangles;

    bool points = false;
    PXR_NS::VtVec3fArray pointsData;

    bool normals = false;
    PXR_NS::HdInterpolation normalsInterpolation = PXR_NS::HdInterpolationCount;
    PXR_NS::VtVec3fArray normalsData;

    /* l'Atelier subdivision controls (docs/subdivision-plan.md SB5): the
     * constant primvars cycles:subdivision:dicingRate (Float) and
     * cycles:subdivision:adaptiveSpace (Token, pixel|object) authored by
     * UsdGeoSettings. Defaults are the Cycles engine defaults, so meshes
     * that author nothing render exactly as before the patch.
     *
     * The space is stored as the int mirror of ccl
     * Mesh::SubdivisionAdaptiveSpace (0 pixel, 1 object — the declaration
     * order in scene/mesh.h): this header sees ccl::Mesh forward-declared
     * only (hydra/config.h), and including scene/mesh.h here pulls the
     * whole scene header chain into every includer — measured: the
     * include-order discipline of the hydra headers collapses. */
    float subdDicingRate = 1.0f;
    int subdAdaptiveSpace = 0;

    std::vector<GatheredPrimvar> primvars;
    std::vector<const HdCyclesMaterial *> subsetMaterials;
    std::vector<int> subsetShaderIndices;
  };

  Gathered _gathered;
  bool _needsAttrTagUpdate = false;

  PXR_NS::HdMeshUtil _util;
  PXR_NS::HdMeshTopology _topology;
  PXR_NS::VtIntArray _primitiveParams;
};

HDCYCLES_NAMESPACE_CLOSE_SCOPE
