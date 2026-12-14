/* SPDX-FileCopyrightText: 2020-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "bvh/bvh.h"
#include "bvh/params.h"

#include <util/unique_ptr.h>
#include <util/vector.h>

CCL_NAMESPACE_BEGIN

class BVHMulti : public BVH {
 public:
  vector<unique_ptr<BVH>> sub_bvhs;

  BVHMulti(const BVHParams &params,
           const vector<Geometry *> &geometry,
           const vector<Object *> &objects);

  /* Atelier patch: a multi-device top level is a wrapper, so the attach-set
   * question has to reach the sub-BVHs — otherwise the default (no opinion)
   * would let a multi-GPU Embree layout refit past the check. */
  bool attach_set_matches(const vector<Object *> &objects) const override;

 protected:
  void replace_geometry(const vector<Geometry *> &geometry,
                        const vector<Object *> &objects) override;
};

CCL_NAMESPACE_END
