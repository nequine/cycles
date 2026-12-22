/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_METAL

#  include "bvh/bvh.h"

#  include "util/unique_ptr.h"
#  include "util/vector.h"

#  include <utility>

CCL_NAMESPACE_BEGIN

struct CompiledInstanceGroup;
struct CompiledInstancePlan;

unique_ptr<BVH> bvh_metal_create(const BVHParams &params,
                                 const vector<Geometry *> &geometry,
                                 const vector<Object *> &objects,
                                 Device *device);

void bvh_metal_set_instance_plan(BVH *bvh, const CompiledInstancePlan *plan);
void bvh_metal_set_instance_group(BVH *bvh, const CompiledInstanceGroup *group);
bool bvh_metal_has_accel_struct(const BVH *bvh);
bool bvh_metal_group_attach_set_matches(const BVH *bvh, const CompiledInstanceGroup &group);
bool bvh_metal_entry_structure_matches(const BVH *bvh, const CompiledInstanceGroup &group);
bool bvh_metal_root_entry_structure_matches(const BVH *bvh, const CompiledInstancePlan &plan);
const vector<std::pair<uint32_t, uint32_t>> &bvh_metal_root_entry_ias_bases(const BVH *bvh);

CCL_NAMESPACE_END

#endif /* WITH_METAL */
