/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/volume.h"
#include "hydra/field.h"
#include "hydra/geometry.inl"
#include "hydra/util.h"
#include "scene/volume.h"

#include <pxr/imaging/hd/volumeFieldBindingSchema.h>

HDCYCLES_NAMESPACE_OPEN_SCOPE

// clang-format off
TF_DEFINE_PRIVATE_TOKENS(_tokens,
   (openvdbAsset)
);
// clang-format on

HdCyclesVolume::HdCyclesVolume(const SdfPath &rprimId) : HdCyclesGeometry(rprimId) {}

HdCyclesVolume::~HdCyclesVolume() = default;

HdDirtyBits HdCyclesVolume::GetInitialDirtyBitsMask() const
{
  HdDirtyBits bits = HdCyclesGeometry::GetInitialDirtyBitsMask();
  bits |= HdChangeTracker::DirtyVolumeField;
  return bits;
}

void HdCyclesVolume::Populate(HdSceneDelegate *sceneDelegate,
                              HdCyclesSession * /*session*/,
                              HdDirtyBits dirtyBits,
                              bool &rebuild)
{
  _needsMergeGrids = false;

  /* USD/Hydra convention is that volume density is in object space. */
  _geom->set_object_space(true);

  if (dirtyBits & HdChangeTracker::DirtyVolumeField) {
    const HdSceneIndexPrim prim = GetPrim(sceneDelegate, GetId());
    HdVolumeFieldBindingSchema bindings = HdVolumeFieldBindingSchema::GetFromParent(
        prim.dataSource);

    for (const TfToken &fieldName : bindings.GetVolumeFieldBindingNames()) {
      auto pathDs = bindings.GetVolumeFieldBinding(fieldName);
      if (!pathDs) {
        continue;
      }
      const SdfPath fieldId = pathDs->GetTypedValue(0.0f);

      if (auto *const openvdbAsset = static_cast<HdCyclesField *>(
              sceneDelegate->GetRenderIndex().GetBprim(_tokens->openvdbAsset, fieldId)))
      {
        const ustring name(fieldName.GetString());

        const AttributeStandard std = Attribute::name_volume_standard(name);

        /* Always attach explicitly bound USD volume fields: during initial
         * Hydra Sync, ShaderGraph::finalize() has not yet populated
         * shader->attributes, so Geometry::need_attribute() returns false and
         * drops every OpenVDB grid on the first render. */
        Attribute *const attr = (std != ATTR_STD_NONE) ?
                                    _geom->attributes.add(std) :
                                    _geom->attributes.add(name, TypeFloat, ATTR_ELEMENT_VOXEL);
        attr->data_voxel_for_write() = openvdbAsset->GetImageHandle();
      }
    }

    /* Defer merge_grids(scene) (which registers merged velocity grids with
     * scene->image_manager) to Phase-3 PopulatePostLocked() under SceneLock. */
    _needsMergeGrids = true;

    rebuild = true;
  }
}

void HdCyclesVolume::PopulatePostLocked(Scene *scene)
{
  if (_needsMergeGrids) {
    _needsMergeGrids = false;
    _geom->merge_grids(scene);
  }
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
