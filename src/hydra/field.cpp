/* SPDX-FileCopyrightText: 2022 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "hydra/field.h"
#include "hydra/util.h"

#include "util/log.h"

#include <exception>

#ifdef WITH_OPENVDB
#  include "hydra/session.h"
#  include "scene/image_vdb.h"
#  include "scene/scene.h"
#endif

#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/volumeFieldSchema.h>
#include <pxr/usd/sdf/assetPath.h>

HDCYCLES_NAMESPACE_OPEN_SCOPE

#ifdef WITH_OPENVDB
class HdCyclesVolumeLoader : public VDBImageLoader {
 public:
  HdCyclesVolumeLoader(const std::string &filePath, const std::string &gridName)
      : VDBImageLoader(gridName), _filePath(filePath)
  {
  }

  bool equals(const ImageLoader &other) const override
  {
    const auto &other_loader = static_cast<const HdCyclesVolumeLoader &>(other);
    return _filePath == other_loader._filePath && VDBImageLoader::equals(other);
  }

 protected:
  void load_grid() override
  {
    if (grid) {
      return;
    }
    /* Disable delay loading and file copying, this has poor performance on network drives. */
    try {
      openvdb::initialize();
      openvdb::io::File file(_filePath);
#  ifdef OPENVDB_USE_DELAYED_LOADING
      file.setCopyMaxBytes(0);
#  endif
#  if OPENVDB_LIBRARY_MAJOR_VERSION_NUMBER >= 14
      const bool file_opened = file.open();
#  else
      const bool file_opened = file.open(false);
#  endif
      if (file_opened) {
        grid = file.readGrid(grid_name);
      }
    }
    catch (const std::exception &e) {
      LOG_ERROR << "Error loading OpenVDB file '" << _filePath << "', grid '" << grid_name
                << "': " << e.what();
    }
    catch (...) {
      LOG_ERROR << "Error loading OpenVDB file '" << _filePath << "', grid '" << grid_name
                << "': Unknown non-standard exception";
    }
  }

 private:
  std::string _filePath;
};
#endif

HdCyclesField::HdCyclesField(const SdfPath &bprimId, const TfToken & /*typeId*/) : HdField(bprimId)
{
}

HdCyclesField::~HdCyclesField() = default;

HdDirtyBits HdCyclesField::GetInitialDirtyBitsMask() const
{
  return DirtyBits::DirtyParams;
}

void HdCyclesField::Sync(HdSceneDelegate *sceneDelegate,
                         HdRenderParam *renderParam,
                         HdDirtyBits *dirtyBits)
{
#ifdef WITH_OPENVDB
  const SdfPath &id = GetId();

  if (*dirtyBits & DirtyBits::DirtyParams) {
    const HdSceneIndexPrim prim = GetPrim(sceneDelegate, id);
    HdVolumeFieldSchema schema = HdVolumeFieldSchema::GetFromParent(prim.dataSource);

    SdfAssetPath assetPath;
    if (auto ds = schema.GetFilePath()) {
      assetPath = ds->GetTypedValue(0.0f);
    }

    std::string filename = assetPath.GetResolvedPath();
    if (filename.empty()) {
      filename = assetPath.GetAssetPath();
    }

    if (!filename.empty()) {
      TfToken fieldName;
      if (auto ds = schema.GetFieldName()) {
        fieldName = ds->GetTypedValue(0.0f);
      }

      if (!fieldName.IsEmpty()) {
        unique_ptr<ImageLoader> loader = make_unique<HdCyclesVolumeLoader>(filename,
                                                                           fieldName.GetString());

        const SceneLock lock(renderParam);

        ImageParams params;
        params.frame = 0.0f;

        _handle = lock.scene->image_manager->add_image(std::move(loader), params, false);
      }
    }
  }
#else
  (void)sceneDelegate;
  (void)renderParam;
#endif

  *dirtyBits = DirtyBits::Clean;
}

HDCYCLES_NAMESPACE_CLOSE_SCOPE
