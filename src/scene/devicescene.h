/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/types.h"

#include "util/types_image.h"

#include "device/device.h"
#include "device/memory.h"

CCL_NAMESPACE_BEGIN

class DeviceScene {
 public:
  /* BVH */
  device_vector<int4> bvh_nodes;
  device_vector<int4> bvh_leaf_nodes;
  device_vector<int> object_node;
  device_vector<int> prim_type;
  device_vector<uint> prim_visibility;
  device_vector<int> prim_index;
  device_vector<int> prim_object;
  device_vector<float2> prim_time;

  /* mesh */
  device_vector<uint> tri_shader;
  device_vector<packed_uint3> tri_vindex;
  device_vector<packed_float3> tri_verts;

  device_vector<KernelCurve> curves;
  device_vector<float4> curve_keys;
  device_vector<KernelCurveSegment> curve_segments;

  /* point-cloud */
  device_vector<float4> points;
  device_vector<uint> points_shader;

  /* objects */
  device_vector<KernelObject> objects;
  device_vector<Transform> object_motion_pass;
  device_vector<DecomposedTransform> object_motion;
  device_vector<uint> object_flag;
  device_vector<uint> object_prim_offset;
  device_vector<KernelSubsurfaceProxy> object_sss_proxy;
  device_vector<KernelSubsurfaceProxy> shader_sss_proxy;
  device_vector<int> sss_group_geom_offset;
  device_vector<int> sss_group_geom_object;
  /* Atelier packed instances: per-instance transforms of prototype objects
   * (docs/cycles-instancing.md), indexed by KernelObject::instance_offset
   * plus the hit's instance id. */
  device_vector<Transform> instance_tfm;
  device_vector<Transform> instance_itfm;
  /* Multi-level instancing tables (0 B when inactive). */
  device_vector<KernelInstanceEntry> instance_entries;
  device_vector<DecomposedTransform> instance_motion;
  device_vector<Transform> instance_motion_pass;
  device_vector<int> instance_shader_overrides;

  /* cameras */
  device_vector<DecomposedTransform> camera_motion;

  /* attributes */
  device_vector<AttributeMap> attributes_map;
  device_vector<float> attributes_float;
  device_vector<float2> attributes_float2;
  device_vector<packed_float3> attributes_float3;
  device_vector<float4> attributes_float4;
  device_vector<uchar4> attributes_uchar4;
  device_vector<packed_normal> attributes_normal;
  device_vector<Quaternion> attributes_quaternion;
  device_vector<PackedSphericalHarmonicsRest> attributes_spherical_harmonics_rest;

  /* lights */
  device_vector<KernelLightDistribution> light_distribution;
  device_vector<KernelLight> lights;
  device_vector<float2> light_background_marginal_cdf;
  device_vector<float2> light_background_conditional_cdf;

  /* light tree */
  device_vector<KernelLightTreeNode> light_tree_nodes;
  device_vector<KernelLightTreeEmitter> light_tree_emitters;
  device_vector<uint> light_to_tree;
  device_vector<uint> object_lookup_offset;
  device_vector<uint> triangle_to_tree;

  /* particles */
  device_vector<KernelParticle> particles;

  /* shaders */
  device_vector<int> svm_nodes;
  device_vector<KernelShader> shaders;

  /* lookup tables */
  device_vector<float> lookup_table;

  /* integrator */
  device_vector<float> sample_pattern_lut;

  /* IES lights */
  device_vector<float> ies_lights;

  /* Volume. */
  device_vector<KernelOctreeNode> volume_tree_nodes;
  device_vector<KernelOctreeSpectralNode> volume_tree_nodes_spectral;
  device_vector<KernelOctreeRoot> volume_tree_roots;
  device_vector<int> volume_tree_root_ids;
  device_vector<float> volume_step_size;

  /* Cross-platform 2-tier spatial-hash vMF path guiding. */
  device_vector<GuidingCoarseCell> guiding_coarse_read;
  device_vector<GuidingCoarseStats> guiding_coarse_write;
  device_vector<GuidingReadCell> guiding_cells_read;
  device_vector<GuidingWriteStats> guiding_cells_write;
  device_vector<GuidingVisStats> guiding_vis_stats;
  device_vector<GuidingVisRead> guiding_vis_read;
  device_vector<uint> guiding_em_summary;
  device_vector<uint> guiding_active_coarse;
  device_vector<uint> guiding_active_fine;
  device_vector<uint> guiding_active_counts;

  /* Image textures */
  device_vector<KernelImageTexture> image_textures;
  device_vector<KernelTileDescriptor> image_texture_tile_descriptors;
  device_vector<uint8_t> image_texture_tile_access_state;
  device_vector<KernelImageUDIM> image_texture_udims;

  KernelData data;

  DeviceScene(Device *device);
};

CCL_NAMESPACE_END
