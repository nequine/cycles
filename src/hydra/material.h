/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "hydra/config.h"

#include "util/unique_ptr.h"

#include <map>
#include <string>
#include <unordered_set>

#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/materialNetworkSchema.h>
#include <pxr/imaging/hd/materialNodeParameterSchema.h>
#include <pxr/imaging/hd/materialNodeSchema.h>

/* Cycles shader types are only used as pointers here. */
CCL_NAMESPACE_BEGIN
class DisplacementNode;
class MathNode;
class ShaderOutput;
class VectorMathNode;
CCL_NAMESPACE_END

HDCYCLES_NAMESPACE_OPEN_SCOPE

class HdCyclesMaterial final : public PXR_NS::HdMaterial {
 public:
  HdCyclesMaterial(const PXR_NS::SdfPath &sprimId);
  ~HdCyclesMaterial() override;

  PXR_NS::HdDirtyBits GetInitialDirtyBitsMask() const override;

  void Sync(PXR_NS::HdSceneDelegate *sceneDelegate,
            PXR_NS::HdRenderParam *renderParam,
            PXR_NS::HdDirtyBits *dirtyBits) override;

  void Finalize(PXR_NS::HdRenderParam *renderParam) override;

  CCL_NS::Shader *GetCyclesShader() const
  {
    return _shader;
  }

 private:
  struct NodeDesc {
    CCL_NS::ShaderNode *node;
    const class UsdToCyclesMapping *mapping;
    /* Atelier patch 0027: a node translated from Houdini VEX sourceCode
     * becomes a subgraph rather than a single Cycles node; `node` stays
     * null and its USD outputs resolve through `translatedOutputs`, keyed
     * by the USD output name (e.g. "base"). */
    std::map<PXR_NS::TfToken, CCL_NS::ShaderOutput *> translatedOutputs;
    /* Atelier patch 0029: digest of the node's inputs recorded at
     * translation time; a params-only sync compares against it to detect
     * that the translation is stale and needs a rebuild. */
    std::string paramDigest;
    /* Atelier patch 0050: optional companion nodes owned by the shader graph:
     * - scaleBiasColorNode / scaleBiasAlphaNode: multiply-add nodes for
     *   non-identity UsdUVTexture inputs:scale / inputs:bias.
     * - displacementNode: DisplacementNode synthesized for UsdPreviewSurface
     *   inputs:displacement / outputs:displacement. */
    CCL_NS::VectorMathNode *scaleBiasColorNode = nullptr;
    CCL_NS::MathNode *scaleBiasAlphaNode = nullptr;
    CCL_NS::DisplacementNode *displacementNode = nullptr;
  };

  /* Atelier patch 0027: translate a shader prim with info:sourceCode
   * authored by Houdini's USD-native VOP codegen into Cycles nodes. */
  bool TranslateSourceCodeNode(PXR_NS::HdMaterialNodeSchema nodeSchema,
                               const PXR_NS::SdfPath &nodePath,
                               CCL_NS::ShaderGraph *shaderGraph,
                               NodeDesc &nodeDesc);

  /* Returns false when a parameter update requires synthesizing a new helper
   * node (e.g. scale/bias or displacement) on a params-only sync where
   * shaderGraph is null, telling the caller to rebuild the graph. */
  bool UpdateParameters(NodeDesc &nodeDesc,
                        PXR_NS::HdMaterialNodeParameterContainerSchema params,
                        const PXR_NS::SdfPath &nodePath,
                        CCL_NS::ShaderGraph *shaderGraph = nullptr);

  /* Returns false when a sourceCode-translated node's inputs changed and
   * the caller must rebuild the graph (retranslate) instead of applying
   * the params-only update. */
  bool UpdateParameters(PXR_NS::HdMaterialNetworkSchema network);

  void UpdateConnections(NodeDesc &nodeDesc,
                         PXR_NS::HdMaterialNodeSchema nodeSchema,
                         const PXR_NS::SdfPath &nodePath,
                         CCL_NS::ShaderGraph *shaderGraph);

  unique_ptr<CCL_NS::ShaderGraph> BuildShaderGraph(PXR_NS::HdMaterialNetworkSchema network);

  CCL_NS::Shader *_shader = nullptr;
  /* Atelier patch 0053: content digest of the currently-bound shader in
   * HdCyclesSession's shared shader cache, and whether _shader is tracked
   * in that cache. */
  std::string _shaderDigest;
  bool _shaderShared = false;
  std::unordered_map<PXR_NS::SdfPath, NodeDesc, PXR_NS::SdfPath::Hash> _nodes;
  /* Node paths skipped because their shader could not be translated (no
   * identifier, unsupported type, failed sourceCode translation). Used to
   * keep the connection pass quiet about the same nodes. */
  std::unordered_set<PXR_NS::SdfPath, PXR_NS::SdfPath::Hash> _untranslatedNodes;
};

/* USD property names cannot contain '.', so replace '.' with '_'. */
std::string SanitizeName(const std::string &name);

HDCYCLES_NAMESPACE_CLOSE_SCOPE
