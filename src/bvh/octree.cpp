/* SPDX-FileCopyrightText: 2025 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "bvh/octree.h"

#include "scene/object.h"
#include "scene/volume.h"

#include "integrator/shader_eval.h"

#include "util/log.h"
#include "util/progress.h"

#ifdef WITH_OPENVDB
#  include <openvdb/tools/FindActiveValues.h>
#endif

#include <fstream>

CCL_NAMESPACE_BEGIN

__forceinline int Octree::flatten_index(int x, int y, int z) const
{
  return x + resolution_ * (y + z * resolution_);
}

Extrema<float3> Octree::get_extrema(const int3 index_min, const int3 index_max) const
{
  const blocked_range3d<int> range(
      index_min.x, index_max.x, 32, index_min.y, index_max.y, 32, index_min.z, index_max.z, 32);

  const Extrema<float3> identity = {make_float3(FLT_MAX), make_float3(-FLT_MAX)};

  auto reduction_func = [&](const blocked_range3d<int> &r,
                            Extrema<float3> init) -> Extrema<float3> {
    for (int z = r.cols().begin(); z < r.cols().end(); ++z) {
      for (int y = r.rows().begin(); y < r.rows().end(); ++y) {
        for (int x = r.pages().begin(); x < r.pages().end(); ++x) {
          init = merge(init, sigmas_[flatten_index(x, y, z)]);
        }
      }
    }
    return init;
  };

  auto join_func = [](Extrema<float3> a, Extrema<float3> b) -> Extrema<float3> {
    return merge(a, b);
  };

  return parallel_reduce(range, identity, reduction_func, join_func);
}

__forceinline float3 Octree::position_to_index(const float3 p) const
{
  return (p - bbox_min) * position_to_index_scale_;
}

int3 Octree::position_to_floor_index(const float3 p) const
{
  const float3 index = round(position_to_index(p));
  return clamp(make_int3(int(index.x), int(index.y), int(index.z)), 0, resolution_ - 1);
}

int3 Octree::position_to_ceil_index(const float3 p) const
{
  if (any_zero(position_to_index_scale_)) {
    /* Octree with degenerate shape, force max index. */
    return make_int3(resolution_);
  }
  const float3 index = round(position_to_index(p));
  return clamp(make_int3(int(index.x), int(index.y), int(index.z)), 1, resolution_);
}

__forceinline float3 Octree::index_to_position(int x, int y, int z) const
{
  return bbox_min + make_float3(x, y, z) * index_to_position_scale_;
}

__forceinline float3 Octree::voxel_size() const
{
  return index_to_position_scale_;
}

bool Octree::should_split(std::shared_ptr<OctreeNode> &node) const
{
  const int3 index_min = position_to_floor_index(node->bbox.min);
  const int3 index_max = position_to_ceil_index(node->bbox.max);
  node->sigma = get_extrema(index_min, index_max);

  const float3 bbox_size = node->bbox.size();
  if (any_zero(bbox_size)) {
    /* Octree with degenerate shape, can happen for implicit volume. */
    return false;
  }

  /* In progressive procedural mode, guarantee at least 8^3 spatial granularity inside the volume
   * domain so runtime atomic-max updates on initially empty-probed regions stay localized. */
  if (progressive_procedural_ && node->depth < 3 && !is_zero(node->sigma.max)) {
    return true;
  }

  /* The threshold is set so that ideally only one sample needs to be taken per node. Value taken
   * from "Volume Rendering for Pixar's Elemental". */
  const int max_depth = progressive_procedural_ ? (VOLUME_OCTREE_PROGRESSIVE_DEPTH + 1) :
                                                  VOLUME_OCTREE_MAX_DEPTH;
  return (reduce_max(node->sigma.range()) * len(bbox_size) * scale_ > 1.442f &&
          node->depth < max_depth);
}

#ifdef WITH_OPENVDB
/* Check if a interior mask grid intersects with a bounding box defined by `p_min` and `p_max`. */
static bool vdb_voxel_intersect(const float3 p_min,
                                const float3 p_max,
                                openvdb::BoolGrid::ConstPtr &grid,
                                const openvdb::tools::FindActiveValues<openvdb::BoolTree> &find)
{
  if (grid->empty()) {
    /* Non-mesh volume or open mesh. */
    return true;
  }

  const openvdb::math::CoordBBox coord_bbox(
      openvdb::Coord::floor(grid->worldToIndex({p_min.x, p_min.y, p_min.z})),
      openvdb::Coord::ceil(grid->worldToIndex({p_max.x, p_max.y, p_max.z})));

  /* Check if the bounding box lies inside or partially overlaps the mesh.
   * For interior mask grids, all the interior voxels are active. */
  return find.anyActiveValues(coord_bbox, true);
}
#endif

/* Fill in coordinates for shading the volume density. */
static void fill_shader_input(device_vector<KernelShaderEvalInput> &d_input,
                              const Octree *octree,
                              const Object *object,
                              const Shader *shader,
#ifdef WITH_OPENVDB
                              openvdb::BoolGrid::ConstPtr &interior_mask,
#endif
                              const int resolution,
                              const bool coarse_probe,
                              vector<uint8_t> *active_mask)
{
  const int object_id = object->get_device_index();
  const uint shader_id = coarse_probe ? (uint(shader->id) | VOLUME_DENSITY_EVAL_COARSE) :
                                        uint(shader->id);

  KernelShaderEvalInput *d_input_data = d_input.data();
  uint8_t *active_data = active_mask ? active_mask->data() : nullptr;

  const float3 voxel_size = octree->voxel_size();
  /* Dilate the voxel in case we miss features at the boundary. */
  const float3 pad = 0.2f * voxel_size;
  const float3 padded_size = voxel_size + pad * 2.0f;

  const blocked_range3d<int> range(0, resolution, 8, 0, resolution, 8, 0, resolution, 8);
  parallel_for(range, [&](const blocked_range3d<int> &r) {
#ifdef WITH_OPENVDB
    /* One accessor per thread is important for cached access. */
    const auto find = openvdb::tools::FindActiveValues(interior_mask->tree());
#endif

    for (int z = r.cols().begin(); z < r.cols().end(); ++z) {
      for (int y = r.rows().begin(); y < r.rows().end(); ++y) {
        for (int x = r.pages().begin(); x < r.pages().end(); ++x) {
          const int offset = octree->flatten_index(x, y, z);
          const float3 p = octree->index_to_position(x, y, z);

#ifdef WITH_OPENVDB
          /* Zero density for cells outside of the mesh. */
          if (!vdb_voxel_intersect(p, p + voxel_size, interior_mask, find)) {
            d_input_data[offset * 2].object = OBJECT_NONE;
            d_input_data[offset * 2 + 1].object = SHADER_NONE;
            if (active_data) {
              active_data[offset] = 0;
            }
            continue;
          }
#endif
          if (active_data) {
            active_data[offset] = 1;
          }

          KernelShaderEvalInput in;
          in.object = object_id;
          in.prim = __float_as_int(p.x - pad.x);
          in.u = p.y - pad.y;
          in.v = p.z - pad.z;
          d_input_data[offset * 2] = in;

          in.object = int(shader_id);
          in.prim = __float_as_int(padded_size.x);
          in.u = padded_size.y;
          in.v = padded_size.z;
          d_input_data[offset * 2 + 1] = in;
        }
      }
    }
  });
}

/* Read back the volume density. */
static void read_shader_output(const device_vector<float> &d_output,
                               const Octree *octree,
                               const int num_channels,
                               const int resolution,
                               vector<Extrema<float3>> &sigmas)
{
  const float *d_output_data = d_output.data();
  const blocked_range3d<int> range(0, resolution, 32, 0, resolution, 32, 0, resolution, 32);

  parallel_for(range, [&](const blocked_range3d<int> &r) {
    for (int z = r.cols().begin(); z < r.cols().end(); ++z) {
      for (int y = r.rows().begin(); y < r.rows().end(); ++y) {
        for (int x = r.pages().begin(); x < r.pages().end(); ++x) {
          const int index = octree->flatten_index(x, y, z);
          const float *src = d_output_data + index * num_channels;
          sigmas[index].min = make_float3(src[0], src[1], src[2]);
          sigmas[index].max = make_float3(src[3], src[4], src[5]);
        }
      }
    }
  });
}

/* Separable 3x3x3 minimum erosion on sigma.min for conservative P1.3 control cores across both
 * progressive procedural and OpenVDB octrees (prevents sub-voxel gradients from producing
 * negative residual scattering sigma_s - sigma_s_c < 0). */
static void erode_volume_sigmas_3x3x3(const int res, vector<Extrema<float3>> &sigmas)
{
  if (res <= 1) {
    return;
  }

  const int size = res * res * res;
  vector<float3> tmp_a(size);
  vector<float3> tmp_b(size);

  parallel_for(0, res * res, [&](int yz) {
    const int y = yz % res;
    const int z = yz / res;
    const int row = res * (y + z * res);
    for (int x = 0; x < res; ++x) {
      float3 m = sigmas[row + x].min;
      if (x > 0) {
        m = min(m, sigmas[row + x - 1].min);
      }
      if (x + 1 < res) {
        m = min(m, sigmas[row + x + 1].min);
      }
      tmp_a[row + x] = m;
    }
  });
  parallel_for(0, res * res, [&](int xz) {
    const int x = xz % res;
    const int z = xz / res;
    const int slice = z * res * res;
    for (int y = 0; y < res; ++y) {
      float3 m = tmp_a[slice + y * res + x];
      if (y > 0) {
        m = min(m, tmp_a[slice + (y - 1) * res + x]);
      }
      if (y + 1 < res) {
        m = min(m, tmp_a[slice + (y + 1) * res + x]);
      }
      tmp_b[slice + y * res + x] = m;
    }
  });
  parallel_for(0, res * res, [&](int xy) {
    const int x = xy % res;
    const int y = xy / res;
    const int col = x + res * y;
    const int stride = res * res;
    for (int z = 0; z < res; ++z) {
      float3 m = tmp_b[col + z * stride];
      if (z > 0) {
        m = min(m, tmp_b[col + (z - 1) * stride]);
      }
      if (z + 1 < res) {
        m = min(m, tmp_b[col + (z + 1) * stride]);
      }
      sigmas[col + z * stride].min = m;
    }
  });
}

void Octree::evaluate_volume_density_progressive(Device *device,
                                                 Progress &progress,
#ifdef WITH_OPENVDB
                                                 openvdb::BoolGrid::ConstPtr &interior_mask,
#endif
                                                 const Object *object,
                                                 const Shader *shader)
{
  /* 2-pass adaptive coarse-to-fine sparse probe for procedural volumes (Misso et al. 2023):
   * - Pass 1 probes the domain on a coarse 32^3 grid (4 Sobol taps/cell = 131k evals).
   * - Pass 2 refines ONLY heterogeneous boundary/transition cells to 64^3 (4 taps/cell),
   *   skipping empty space and uniform cores completely (~100x fewer evals than 128^3 x 16).
   * - A soft 6-face neighbor bleed (0.25x) plus a small interior exploration floor eliminates
   *   first-sample boundary overshoot spikes without bloating empty air halos. */
  const int coarse_res = power_of_2(VOLUME_OCTREE_PROGRESSIVE_DEPTH);      /* 32 */
  const int fine_res = power_of_2(VOLUME_OCTREE_PROGRESSIVE_DEPTH + 1);    /* 64 */
  const int coarse_size = coarse_res * coarse_res * coarse_res;
  const int fine_size = fine_res * fine_res * fine_res;

  const float3 bbox_size = root_->bbox.size();
  const float3 coarse_voxel = bbox_size / float(coarse_res);
  const float3 fine_voxel = bbox_size / float(fine_res);

  resolution_ = fine_res;
  index_to_position_scale_ = fine_voxel;
  position_to_index_scale_ = safe_divide(one_float3(), index_to_position_scale_);

  const int object_id = object->get_device_index();
  const int coarse_shader_id = int(uint(shader->id) | VOLUME_DENSITY_EVAL_COARSE);
  const int num_channels = 6;

  /* Pass 1: Coarse 32^3 x 4 probe. */
  vector<Extrema<float3>> coarse_sigmas(coarse_size, {zero_float3(), zero_float3()});
  vector<uint8_t> coarse_active(coarse_size, 1);

  {
    const float3 pad = 0.2f * coarse_voxel;
    const float3 padded_size = coarse_voxel + pad * 2.0f;

    ShaderEval shader_eval(device, progress);
    shader_eval.eval(
        SHADER_EVAL_VOLUME_DENSITY,
        coarse_size * 2,
        num_channels,
        [&](device_vector<KernelShaderEvalInput> &d_input) {
          KernelShaderEvalInput *d_input_data = d_input.data();
          const blocked_range3d<int> range(0, coarse_res, 8, 0, coarse_res, 8, 0, coarse_res, 8);
          parallel_for(range, [&](const blocked_range3d<int> &r) {
#ifdef WITH_OPENVDB
            const auto find = openvdb::tools::FindActiveValues(interior_mask->tree());
#endif
            for (int z = r.cols().begin(); z < r.cols().end(); ++z) {
              for (int y = r.rows().begin(); y < r.rows().end(); ++y) {
                for (int x = r.pages().begin(); x < r.pages().end(); ++x) {
                  const int offset = x + coarse_res * (y + z * coarse_res);
                  const float3 p = bbox_min + make_float3(x, y, z) * coarse_voxel;
#ifdef WITH_OPENVDB
                  if (!vdb_voxel_intersect(p, p + coarse_voxel, interior_mask, find)) {
                    d_input_data[offset * 2].object = OBJECT_NONE;
                    d_input_data[offset * 2 + 1].object = SHADER_NONE;
                    coarse_active[offset] = 0;
                    continue;
                  }
#endif
                  KernelShaderEvalInput in;
                  in.object = object_id;
                  in.prim = __float_as_int(p.x - pad.x);
                  in.u = p.y - pad.y;
                  in.v = p.z - pad.z;
                  d_input_data[offset * 2] = in;

                  in.object = coarse_shader_id;
                  in.prim = __float_as_int(padded_size.x);
                  in.u = padded_size.y;
                  in.v = padded_size.z;
                  d_input_data[offset * 2 + 1] = in;
                }
              }
            }
          });
          return coarse_size;
        },
        [&](device_vector<float> &d_output) {
          const float *out = d_output.data();
          parallel_for(0, coarse_size, [&](int i) {
            const float *src = out + i * num_channels;
            coarse_sigmas[i].min = make_float3(src[0], src[1], src[2]);
            coarse_sigmas[i].max = make_float3(src[3], src[4], src[5]);
          });
        });
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Populate fine 64^3 grid from coarse pass and collect transition cells for sparse Pass 2. */
  sigmas_.resize(fine_size);
  vector<uint8_t> fine_active(fine_size, 0);
  vector<int3> refine_coords;
  refine_coords.reserve(coarse_size);

  const float coarse_diag_scale = len(coarse_voxel) * scale_;
  auto coarse_idx = [&](int x, int y, int z) { return x + coarse_res * (y + z * coarse_res); };

  for (int cz = 0; cz < coarse_res; ++cz) {
    for (int cy = 0; cy < coarse_res; ++cy) {
      for (int cx = 0; cx < coarse_res; ++cx) {
        const int cidx = coarse_idx(cx, cy, cz);
        const uint8_t act = coarse_active[cidx];
        const Extrema<float3> cs = coarse_sigmas[cidx];

        bool need_refine = false;
        if (act) {
          if (reduce_max(cs.range()) * coarse_diag_scale > 0.72f) {
            need_refine = true;
          }
          else if (reduce_min(cs.min) == 0.0f) {
            /* Also refine empty/boundary coarse cells directly adjacent to non-empty cells so
             * volume silhouettes get crisp 64^3 tightness. */
            const int dx[6] = {-1, 1, 0, 0, 0, 0};
            const int dy[6] = {0, 0, -1, 1, 0, 0};
            const int dz[6] = {0, 0, 0, 0, -1, 1};
            for (int n = 0; n < 6; ++n) {
              const int nx = cx + dx[n], ny = cy + dy[n], nz = cz + dz[n];
              if (nx >= 0 && nx < coarse_res && ny >= 0 && ny < coarse_res && nz >= 0 &&
                  nz < coarse_res)
              {
                if (reduce_max(coarse_sigmas[coarse_idx(nx, ny, nz)].max) * coarse_diag_scale >
                    0.72f)
                {
                  need_refine = true;
                  break;
                }
              }
            }
          }
        }

        for (int fz = 0; fz < 2; ++fz) {
          for (int fy = 0; fy < 2; ++fy) {
            for (int fx = 0; fx < 2; ++fx) {
              const int gx = cx * 2 + fx;
              const int gy = cy * 2 + fy;
              const int gz = cz * 2 + fz;
              const int fidx = flatten_index(gx, gy, gz);
              sigmas_[fidx] = cs;
              fine_active[fidx] = act;
              if (need_refine) {
                refine_coords.push_back(make_int3(gx, gy, gz));
              }
            }
          }
        }
      }
    }
  }

  /* Pass 2: Sparse 64^3 x 4 refinement on transition/boundary cells only. */
  const int num_refine = int(refine_coords.size());
  if (num_refine > 0) {
    const float3 pad = 0.2f * fine_voxel;
    const float3 padded_size = fine_voxel + pad * 2.0f;

    ShaderEval shader_eval(device, progress);
    shader_eval.eval(
        SHADER_EVAL_VOLUME_DENSITY,
        num_refine * 2,
        num_channels,
        [&](device_vector<KernelShaderEvalInput> &d_input) {
          KernelShaderEvalInput *d_input_data = d_input.data();
          parallel_for(0, num_refine, [&](int i) {
            const int3 c = refine_coords[i];
            const float3 p = index_to_position(c.x, c.y, c.z);
            KernelShaderEvalInput in;
            in.object = object_id;
            in.prim = __float_as_int(p.x - pad.x);
            in.u = p.y - pad.y;
            in.v = p.z - pad.z;
            d_input_data[i * 2] = in;

            in.object = coarse_shader_id;
            in.prim = __float_as_int(padded_size.x);
            in.u = padded_size.y;
            in.v = padded_size.z;
            d_input_data[i * 2 + 1] = in;
          });
          return num_refine;
        },
        [&](device_vector<float> &d_output) {
          const float *out = d_output.data();
          parallel_for(0, num_refine, [&](int i) {
            const int3 c = refine_coords[i];
            const int fidx = flatten_index(c.x, c.y, c.z);
            const float *src = out + i * num_channels;
            sigmas_[fidx].min = make_float3(src[0], src[1], src[2]);
            sigmas_[fidx].max = make_float3(src[3], src[4], src[5]);
          });
        });
  }

  /* Separable 3x3x3 minimum erosion on sigma.min for conservative P1.3 control cores, plus a
   * soft 26-neighbor bleed (0.75x) and positive exploration floor on sigma.max. */
  const int res = fine_res;
  erode_volume_sigmas_3x3x3(res, sigmas_);

  vector<float3> tmp_a(fine_size);
  vector<float3> tmp_b(fine_size);

  float global_max_sigma = 0.0f;
  for (int i = 0; i < fine_size; ++i) {
    global_max_sigma = fmaxf(global_max_sigma, reduce_max(sigmas_[i].max));
    tmp_a[i] = sigmas_[i].max;
  }
  const float world_diag = len(bbox_size) * scale_;
  const float floor_sigma = fmaxf(0.25f / fmaxf(world_diag, 1e-4f), 0.005f * global_max_sigma);
  const float3 floor_v = make_float3(floor_sigma);

  /* Separable 3x3x3 max dilation on sigma.max (0.75x bleed across all 26 neighbors) plus a small
   * interior exploration floor eliminates first-sample boundary overshoot spikes on sharp fBM
   * lobes without bloating empty air further than 1 fine voxel away. */
  parallel_for(0, res * res, [&](int yz) {
    const int y = yz % res;
    const int z = yz / res;
    const int row = res * (y + z * res);
    for (int x = 0; x < res; ++x) {
      float3 m = tmp_a[row + x];
      if (x > 0) {
        m = max(m, tmp_a[row + x - 1]);
      }
      if (x + 1 < res) {
        m = max(m, tmp_a[row + x + 1]);
      }
      tmp_b[row + x] = m;
    }
  });
  vector<float3> tmp_c(fine_size);
  parallel_for(0, res * res, [&](int xz) {
    const int x = xz % res;
    const int z = xz / res;
    const int slice = z * res * res;
    for (int y = 0; y < res; ++y) {
      float3 m = tmp_b[slice + y * res + x];
      if (y > 0) {
        m = max(m, tmp_b[slice + (y - 1) * res + x]);
      }
      if (y + 1 < res) {
        m = max(m, tmp_b[slice + (y + 1) * res + x]);
      }
      tmp_c[slice + y * res + x] = m;
    }
  });
  parallel_for(0, res * res, [&](int xy) {
    const int x = xy % res;
    const int y = xy / res;
    const int col = x + res * y;
    const int stride = res * res;
    for (int z = 0; z < res; ++z) {
      const int idx = col + z * stride;
      if (fine_active[idx] == 0) {
        sigmas_[idx].max = zero_float3();
        continue;
      }
      float3 m = tmp_c[idx];
      if (z > 0) {
        m = max(m, tmp_c[idx - stride]);
      }
      if (z + 1 < res) {
        m = max(m, tmp_c[idx + stride]);
      }
      sigmas_[idx].max = max(max(tmp_a[idx], m * 0.75f), floor_v);
    }
  });
}

void Octree::evaluate_volume_density(Device *device,
                                     Progress &progress,
#ifdef WITH_OPENVDB
                                     openvdb::BoolGrid::ConstPtr &interior_mask,
#endif
                                     const Object *object,
                                     const Shader *shader)
{
  if (progressive_procedural_ && !VolumeManager::is_homogeneous_volume(object, shader)) {
#ifdef WITH_OPENVDB
    evaluate_volume_density_progressive(device, progress, interior_mask, object, shader);
#else
    evaluate_volume_density_progressive(device, progress, object, shader);
#endif
    return;
  }

  /* For heterogeneous volume, the grid resolution is 2^max_depth in each 3D dimension;
   * for homogeneous volume, only one grid is needed. */
  resolution_ = VolumeManager::is_homogeneous_volume(object, shader) ?
                    1 :
                    power_of_2(VOLUME_OCTREE_MAX_DEPTH);
  index_to_position_scale_ = root_->bbox.size() / float(resolution_);
  position_to_index_scale_ = safe_divide(one_float3(), index_to_position_scale_);

  /* Initialize density field. */
  /* TODO(weizhen): maybe lower the resolution depending on the object size. */
  const int size = resolution_ * resolution_ * resolution_;
  sigmas_.resize(size);
  parallel_for(0, size, [&](int i) { sigmas_[i] = {zero_float3(), zero_float3()}; });

  /* Per-channel RGB min and max. */
  const int num_channels = 6;

  /* Need the size of two `KernelShaderEvalInput`s per voxel for evaluating the shader. */
  const int num_inputs = size * 2;

  /* Evaluate shader on device. */
  ShaderEval shader_eval(device, progress);
  shader_eval.eval(
      SHADER_EVAL_VOLUME_DENSITY,
      num_inputs,
      num_channels,
      [&](device_vector<KernelShaderEvalInput> &d_input) {
#ifdef WITH_OPENVDB
        fill_shader_input(d_input, this, object, shader, interior_mask, resolution_, false, nullptr);
#else
        fill_shader_input(d_input, this, object, shader, resolution_, false, nullptr);
#endif
        return size;
      },
      [&](device_vector<float> &d_output) {
        read_shader_output(d_output, this, num_channels, resolution_, sigmas_);
      });

  if (resolution_ > 1) {
    erode_volume_sigmas_3x3x3(resolution_, sigmas_);
  }
}

float Octree::volume_scale(const Object *object) const
{
  const Geometry *geom = object->get_geometry();
  if (geom->is_volume()) {
    const Volume *volume = static_cast<const Volume *>(geom);
    if (volume->get_object_space()) {
      /* The density changes with object scale, we scale the density accordingly in the final
       * render. */
      if (volume->transform_applied) {
        const float3 unit = normalize(one_float3());
        return 1.0f / len(transform_direction(&object->get_tfm(), unit));
      }
    }
    else {
      /* The density does not change with object scale, we scale the node in the viewport to it's
       * true size. */
      if (!volume->transform_applied) {
        const float3 unit = normalize(one_float3());
        return len(transform_direction(&object->get_tfm(), unit));
      }
    }
  }
  else {
    /* TODO(weizhen): use the maximal scale of all instances. */
    if (!geom->transform_applied) {
      const float3 unit = normalize(one_float3());
      return len(transform_direction(&object->get_tfm(), unit));
    }
  }

  return 1.0f;
}

std::shared_ptr<OctreeInternalNode> Octree::make_internal(std::shared_ptr<OctreeNode> &node)
{
  num_nodes_ += 8;
  auto internal = std::make_shared<OctreeInternalNode>(*node);

  /* Create bounding boxes for children. */
  const float3 center = internal->bbox.center();
  for (int i = 0; i < 8; i++) {
    const float3 t = make_float3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
    const BoundBox bbox(mix(internal->bbox.min, center, t), mix(center, internal->bbox.max, t));
    internal->children_[i] = std::make_shared<OctreeNode>(bbox, internal->depth + 1);
  }

  return internal;
}

void Octree::recursive_build(std::shared_ptr<OctreeNode> &octree_node)
{
  if (!should_split(octree_node)) {
    return;
  }

  /* Make the current node an internal node. */
  auto internal = make_internal(octree_node);

  for (auto &child : internal->children_) {
    task_pool_.push([&] { recursive_build(child); });
  }

  octree_node = internal;
}

void Octree::flatten(KernelOctreeNode *knodes,
                     KernelOctreeSpectralNode *kspectral,
                     const int root_node_index,
                     const int current_index,
                     const std::shared_ptr<OctreeNode> &node,
                     int &child_index) const
{
  KernelOctreeNode &knode = knodes[current_index];
  knode.sigma_min = reduce_max(node->sigma.min);
  knode.sigma_max = reduce_max(node->sigma.max);

  if (kspectral != nullptr) {
    KernelOctreeSpectralNode &kspec = kspectral[current_index - root_node_index];
    kspec.sigma_min[0] = node->sigma.min.x;
    kspec.sigma_min[1] = node->sigma.min.y;
    kspec.sigma_min[2] = node->sigma.min.z;
    kspec.sigma_max[0] = node->sigma.max.x;
    kspec.sigma_max[1] = node->sigma.max.y;
    kspec.sigma_max[2] = node->sigma.max.z;
  }

  if (auto internal_ptr = std::dynamic_pointer_cast<OctreeInternalNode>(node)) {
    knode.first_child = child_index;
    child_index += 8;
    /* Loop through all the children and flatten in breadth-first manner, so that children are
     * stored in contiguous indices. */
    for (int i = 0; i < 8; i++) {
      knodes[knode.first_child + i].parent = current_index;
      flatten(knodes,
              kspectral,
              root_node_index,
              knode.first_child + i,
              internal_ptr->children_[i],
              child_index);
    }
  }
  else {
    knode.first_child = -1;
  }
}

void Octree::set_flattened(const bool flattened)
{
  is_flattened_ = flattened;
}

bool Octree::is_flattened() const
{
  return is_flattened_;
}

void Octree::build(Device *device,
                   Progress &progress,
#ifdef WITH_OPENVDB
                   openvdb::BoolGrid::ConstPtr &interior_mask,
#endif
                   const Object *object,
                   const Shader *shader,
                   const bool progressive_procedural)
{
  const char *name = object->get_asset_name().c_str();
  progress.set_substatus(string_printf("Evaluating density for %s", name));

  progressive_procedural_ = progressive_procedural;
  scale_ = volume_scale(object);

#ifdef WITH_OPENVDB
  evaluate_volume_density(device, progress, interior_mask, object, shader);
#else
  evaluate_volume_density(device, progress, object, shader);
#endif
  if (progress.get_cancel()) {
    return;
  }

  is_chromatic_ = false;
  for (const Extrema<float3> &e : sigmas_) {
    const float max_hi = reduce_max(e.max);
    const float max_lo = reduce_min(e.max);
    const float min_hi = reduce_max(e.min);
    const float min_lo = reduce_min(e.min);
    if ((max_hi - max_lo) > 1e-5f * fmaxf(max_hi, 1e-6f) ||
        (min_hi - min_lo) > 1e-5f * fmaxf(min_hi, 1e-6f))
    {
      is_chromatic_ = true;
      break;
    }
  }

  progress.set_substatus(string_printf("Building octree for %s", name));

  recursive_build(root_);

  task_pool_.wait_work();

  is_built_ = true;
  sigmas_.clear();
}

Octree::Octree(const BoundBox &bbox)
{
  bbox_min = bbox.min;
  root_ = std::make_shared<OctreeNode>(bbox, 0);
  is_built_ = false;
  is_flattened_ = false;
  progressive_procedural_ = false;
  is_chromatic_ = false;
}

bool Octree::is_built() const
{
  return is_built_;
}

bool Octree::is_progressive_procedural() const
{
  return progressive_procedural_;
}

bool Octree::is_chromatic() const
{
  return is_chromatic_;
}

int Octree::get_num_nodes() const
{
  return num_nodes_;
}

std::shared_ptr<OctreeNode> Octree::get_root() const
{
  return root_;
}

void OctreeNode::visualize(std::string &str) const
{
  const auto *internal = dynamic_cast<const OctreeInternalNode *>(this);

  if (!internal) {
    /* Skip leaf nodes. */
    return;
  }

  /* Create three orthogonal faces for inner nodes. */
  const float3 mid = bbox.center();
  const float3 max = bbox.max;
  const float3 min = bbox.min;
  const std::string mid_x = to_string(mid.x), mid_y = to_string(mid.y), mid_z = to_string(mid.z),
                    min_x = to_string(min.x), min_y = to_string(min.y), min_z = to_string(min.z),
                    max_x = to_string(max.x), max_y = to_string(max.y), max_z = to_string(max.z);
  // clang-format off
  str += "(" + mid_x + "," + mid_y + "," + min_z + "), "
         "(" + mid_x + "," + mid_y + "," + max_z + "), "
         "(" + mid_x + "," + max_y + "," + max_z + "), "
         "(" + mid_x + "," + max_y + "," + min_z + "), "
         "(" + mid_x + "," + min_y + "," + min_z + "), "
         "(" + mid_x + "," + min_y + "," + max_z + "), ";
  str += "(" + min_x + "," + mid_y + "," + mid_z + "), "
         "(" + max_x + "," + mid_y + "," + mid_z + "), "
         "(" + max_x + "," + mid_y + "," + max_z + "), "
         "(" + min_x + "," + mid_y + "," + max_z + "), "
         "(" + min_x + "," + mid_y + "," + min_z + "), "
         "(" + max_x + "," + mid_y + "," + min_z + "), ";
  str += "(" + mid_x + "," + min_y + "," + mid_z + "), "
         "(" + mid_x + "," + max_y + "," + mid_z + "), "
         "(" + max_x + "," + max_y + "," + mid_z + "), "
         "(" + max_x + "," + min_y + "," + mid_z + "), "
         "(" + min_x + "," + min_y + "," + mid_z + "), "
         "(" + min_x + "," + max_y + "," + mid_z + "), ";
  // clang-format on
  for (const auto &child : internal->children_) {
    child->visualize(str);
  }
}

void Octree::visualize(std::ofstream &file, const std::string object_name) const
{
  std::string str = "vertices = [";
  root_->visualize(str);
  str +=
      "]\nr = range(len(vertices))\n"
      "edges = [(i, i+1 if i%6<5 else i-4) for i in r]\n"
      "mesh = bpy.data.meshes.new('Octree')\n"
      "mesh.from_pydata(vertices, edges, [])\n"
      "mesh.update()\n"
      "obj = bpy.data.objects.new('" +
      object_name +
      "', mesh)\n"
      "octree.objects.link(obj)\n"
      "bpy.context.view_layer.objects.active = obj\n"
      "bpy.ops.object.mode_set(mode='EDIT')\n";
  file << str;

  const float3 center = root_->bbox.center();
  const float3 size = root_->bbox.size() * 0.5f;
  file << "bpy.ops.mesh.primitive_cube_add(location = " << center << ", scale = " << size << ")\n";
  file << "bpy.ops.mesh.delete(type='ONLY_FACE')\n"
          "bpy.ops.object.mode_set(mode='OBJECT')\n"
          "obj.select_set(True)\n";
}

CCL_NAMESPACE_END
