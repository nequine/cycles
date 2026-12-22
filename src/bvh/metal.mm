/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_METAL

#  include "bvh/metal.h"
#  include "device/metal/bvh.h"

#  include "util/unique_ptr.h"

CCL_NAMESPACE_BEGIN

unique_ptr<BVH> bvh_metal_create(const BVHParams &params,
                                 const vector<Geometry *> &geometry,
                                 const vector<Object *> &objects,
                                 Device *device)
{
  return make_unique<BVHMetal>(params, geometry, objects, device);
}

void bvh_metal_set_instance_plan(BVH *bvh, const CompiledInstancePlan *plan)
{
  if (bvh != nullptr) {
    static_cast<BVHMetal *>(bvh)->set_instance_plan(plan);
  }
}

void bvh_metal_set_instance_group(BVH *bvh, const CompiledInstanceGroup *group)
{
  if (bvh != nullptr) {
    static_cast<BVHMetal *>(bvh)->set_instance_group(group);
  }
}

bool bvh_metal_has_accel_struct(const BVH *bvh)
{
  return (bvh != nullptr) && (static_cast<const BVHMetal *>(bvh)->accel_struct != nil);
}

bool bvh_metal_group_attach_set_matches(const BVH *bvh, const CompiledInstanceGroup &group)
{
  return (bvh != nullptr) && static_cast<const BVHMetal *>(bvh)->group_attach_set_matches(group);
}

bool bvh_metal_entry_structure_matches(const BVH *bvh, const CompiledInstanceGroup &group)
{
  return (bvh != nullptr) && static_cast<const BVHMetal *>(bvh)->entry_structure_matches(group);
}

bool bvh_metal_root_entry_structure_matches(const BVH *bvh, const CompiledInstancePlan &plan)
{
  return (bvh != nullptr) &&
         static_cast<const BVHMetal *>(bvh)->root_entry_structure_matches(plan);
}

const vector<std::pair<uint32_t, uint32_t>> &bvh_metal_root_entry_ias_bases(const BVH *bvh)
{
  static const vector<std::pair<uint32_t, uint32_t>> kEmpty;
  return (bvh != nullptr) ? static_cast<const BVHMetal *>(bvh)->root_entry_ias_bases : kEmpty;
}

CCL_NAMESPACE_END

#endif /* WITH_METAL */
