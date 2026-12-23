/* SPDX-FileCopyrightText: 2026 Blender Foundation / Atelier
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef CYCLES_MULTILEVEL_INSTANCE_GROUP_STANDALONE_MAIN
#  include <cmath>
#  include <cstdio>
#  include <iostream>
#  include <sstream>
#  include <vector>
#else
#  include <gtest/gtest.h>
#endif

#include "device/device.h"
#include "kernel/features.h"
#include "kernel/geom/attribute.h"
#include "kernel/types.h"
#include "scene/camera.h"
#include "scene/instance_group.h"
#include "scene/integrator.h"
#include "scene/light_tree.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "util/boundbox.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"
#include "util/transform.h"
#include "util/unique_ptr.h"

#ifdef CYCLES_MULTILEVEL_INSTANCE_GROUP_STANDALONE_MAIN
namespace {

struct StandaloneTestEntry {
  const char *suite;
  const char *name;
  void (*fn)();
};

inline std::vector<StandaloneTestEntry> &standalone_tests()
{
  static std::vector<StandaloneTestEntry> tests;
  return tests;
}

inline int &standalone_failures()
{
  static int failures = 0;
  return failures;
}

struct StandaloneTestRegistrar {
  StandaloneTestRegistrar(const char *suite, const char *name, void (*fn)())
  {
    standalone_tests().push_back({suite, name, fn});
  }
};

struct StandaloneAssertStream {
  bool failed;
  std::ostringstream oss;

  StandaloneAssertStream(bool failed, const char *file, int line, const char *expr)
      : failed(failed)
  {
    if (failed) {
      oss << "FAIL " << file << ":" << line << ": " << expr;
    }
  }

  ~StandaloneAssertStream()
  {
    if (failed) {
      std::cerr << oss.str() << "\n";
      standalone_failures()++;
    }
  }

  template<typename T> StandaloneAssertStream &operator<<(const T &val)
  {
    if (failed) {
      oss << val;
    }
    return *this;
  }
};

}  // namespace

#  define TEST(suite, name) \
    static void test_##suite##_##name(); \
    static StandaloneTestRegistrar reg_##suite##_##name(#suite, #name, &test_##suite##_##name); \
    static void test_##suite##_##name()

#  define EXPECT_TRUE(cond) StandaloneAssertStream(!(cond), __FILE__, __LINE__, #cond)
#  define EXPECT_FALSE(cond) StandaloneAssertStream((cond), __FILE__, __LINE__, "!(" #cond ")")
#  define EXPECT_EQ(a, b) StandaloneAssertStream(!((a) == (b)), __FILE__, __LINE__, #a " == " #b)
#  define EXPECT_NE(a, b) StandaloneAssertStream(!((a) != (b)), __FILE__, __LINE__, #a " != " #b)
#  define EXPECT_LT(a, b) StandaloneAssertStream(!((a) < (b)), __FILE__, __LINE__, #a " < " #b)
#  define EXPECT_NEAR(a, b, tol) \
    StandaloneAssertStream( \
        !(std::fabs(double(a) - double(b)) <= double(tol)), __FILE__, __LINE__, #a " ~= " #b)
#endif

CCL_NAMESPACE_BEGIN

namespace {

unique_ptr<Object> make_leaf_object(const float3 box_min = make_float3(0.0f, 0.0f, 0.0f),
                                    const float3 box_max = make_float3(1.0f, 1.0f, 1.0f))
{
  auto ob = make_unique<Object>();
  ob->attach_to_root = false;
  ob->has_explicit_material_binding = false;
  ob->set_tfm(transform_identity());
  ob->bounds = BoundBox(box_min, box_max);
  return ob;
}

InstanceEntry make_object_entry(Object *ob, const std::vector<Transform> &tfms)
{
  InstanceEntry entry;
  entry.child_type = InstanceEntry::CHILD_OBJECT;
  entry.child = ob;
  entry.transforms.resize(tfms.size());
  for (size_t i = 0; i < tfms.size(); ++i) {
    entry.transforms[i] = tfms[i];
  }
  entry.num_motion_steps = 1;
  return entry;
}

InstanceEntry make_group_entry(InstanceGroup *group, const std::vector<Transform> &tfms)
{
  InstanceEntry entry;
  entry.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
  entry.child = group;
  entry.transforms.resize(tfms.size());
  for (size_t i = 0; i < tfms.size(); ++i) {
    entry.transforms[i] = tfms[i];
  }
  entry.num_motion_steps = 1;
  return entry;
}

void verify_sequential_entry_ids(const CompiledInstancePlan &plan)
{
  uint32_t expected_entry_id = 0;
  for (size_t gi = 0; gi < plan.groups.size(); ++gi) {
    const CompiledInstanceGroup &cg = plan.groups[gi];
    EXPECT_EQ(cg.group_index, int(gi));
    EXPECT_EQ(plan.topo_order[gi], cg.source);
    uint32_t expected_ias_base = 0;
    for (const CompiledInstanceEntry &ce : cg.entries) {
      EXPECT_EQ(ce.entry_id, expected_entry_id);
      EXPECT_EQ(ce.ias_instance_base, expected_ias_base);
      expected_entry_id++;
      expected_ias_base += ce.instance_count;
      if (ce.child_type == InstanceEntry::CHILD_INSTANCE_GROUP) {
        EXPECT_LT(ce.compiled_child_group_index, int(gi));
      }
    }
    EXPECT_EQ(cg.total_ias_instances, expected_ias_base);
  }
  EXPECT_EQ(plan.total_entry_count, expected_entry_id);
}

int find_compiled_index(const CompiledInstancePlan &plan, const InstanceGroup *group)
{
  for (size_t i = 0; i < plan.topo_order.size(); ++i) {
    if (plan.topo_order[i] == group) {
      return int(i);
    }
  }
  return -1;
}

}  // namespace

TEST(InstanceGroupCompiler, TopologicalOrderAndSharedDAG)
{
  /* Verify Object default flags match non-destructive root-attachment contract. */
  Object default_ob;
  EXPECT_TRUE(default_ob.attach_to_root);
  EXPECT_TRUE(default_ob.has_explicit_material_binding);

  unique_ptr<Object> leaf = make_leaf_object(make_float3(0.0f, 0.0f, 0.0f),
                                             make_float3(1.0f, 2.0f, 3.0f));
  EXPECT_FALSE(leaf->attach_to_root);
  EXPECT_FALSE(leaf->has_explicit_material_binding);

  /* TreeGroup: 2 entries referencing LeafObj (also exercise AttributeSet move semantics). */
  InstanceGroup tree_group;
  {
    InstanceEntry e0 = make_object_entry(leaf.get(), {transform_translate(0.0f, 0.0f, 0.0f)});
    e0.attributes.add(ustring("displayColor"), TypeColor, ATTR_ELEMENT_OBJECT);
    InstanceEntry e1 = make_object_entry(leaf.get(), {transform_translate(5.0f, 0.0f, 0.0f)});
    tree_group.entries.push_back(std::move(e0));
    tree_group.entries.push_back(std::move(e1));
  }

  /* ForestA & ForestB share TreeGroup. */
  InstanceGroup forest_a;
  forest_a.entries.push_back(
      make_group_entry(&tree_group, {transform_translate(10.0f, 0.0f, 0.0f)}));

  InstanceGroup forest_b;
  forest_b.entries.push_back(
      make_group_entry(&tree_group, {transform_translate(20.0f, 0.0f, 0.0f)}));

  /* Root references ForestA & ForestB. */
  InstanceGroup root;
  root.is_root_attached = true;
  root.entries.push_back(make_group_entry(&forest_a, {transform_translate(1.0f, 0.0f, 0.0f)}));
  root.entries.push_back(make_group_entry(&forest_b, {transform_translate(2.0f, 0.0f, 0.0f)}));

  vector<InstanceGroup *> authored = {&root, &forest_a, &forest_b, &tree_group};
  InstanceCompilePolicy policy;
  CompiledInstancePlan plan;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));

  EXPECT_EQ(plan.groups.size(), size_t(4));
  EXPECT_EQ(plan.topo_order.size(), size_t(4));
  EXPECT_EQ(int(plan.max_depth), 3);
  EXPECT_TRUE(plan.has_multilevel);
  EXPECT_FALSE(plan.has_multilevel_motion);
  EXPECT_FALSE(plan.has_shadow_linking_overrides);

  const int tree_idx = find_compiled_index(plan, &tree_group);
  const int forest_a_idx = find_compiled_index(plan, &forest_a);
  const int forest_b_idx = find_compiled_index(plan, &forest_b);
  const int root_idx = find_compiled_index(plan, &root);

  EXPECT_NE(tree_idx, -1);
  EXPECT_NE(forest_a_idx, -1);
  EXPECT_NE(forest_b_idx, -1);
  EXPECT_NE(root_idx, -1);
  EXPECT_LT(tree_idx, forest_a_idx);
  EXPECT_LT(tree_idx, forest_b_idx);
  EXPECT_LT(forest_a_idx, root_idx);
  EXPECT_LT(forest_b_idx, root_idx);

  verify_sequential_entry_ids(plan);

  /* Root total effective leaf instances: 2 forests * 2 tree entries = 4. */
  EXPECT_EQ(plan.groups[root_idx].active_leaf_instances, size_t(4));
  EXPECT_EQ(plan.groups[root_idx].total_ias_instances, uint32_t(2));
  EXPECT_EQ(plan.groups[tree_idx].total_ias_instances, uint32_t(2));

  /* Bottom-up bounds check:
   * TreeGroup: [0,0,0]..[6,2,3]
   * ForestA:   [10,0,0]..[16,2,3] -> under Root(+1): [11,0,0]..[17,2,3]
   * ForestB:   [20,0,0]..[26,2,3] -> under Root(+2): [22,0,0]..[28,2,3]
   * Root:      [11,0,0]..[28,2,3] */
  const BoundBox &rb = plan.groups[root_idx].bounds;
  EXPECT_TRUE(rb.valid());
  EXPECT_NEAR(rb.min.x, 11.0f, 1e-5f);
  EXPECT_NEAR(rb.min.y, 0.0f, 1e-5f);
  EXPECT_NEAR(rb.min.z, 0.0f, 1e-5f);
  EXPECT_NEAR(rb.max.x, 28.0f, 1e-5f);
  EXPECT_NEAR(rb.max.y, 2.0f, 1e-5f);
  EXPECT_NEAR(rb.max.z, 3.0f, 1e-5f);
}

TEST(InstanceGroupCompiler, DepthExceedingMaxLevelsTailFlattensNonDestructively)
{
  unique_ptr<Object> leaf = make_leaf_object();

  /* Build 6-level chain G0 -> G1 -> G2 -> G3 -> G4 -> G5 -> LeafObj.
   * Each level places 2 instances with distinct binary-weighted X translations
   * so all 64 composed leaf positions are unique: 0, 1, 2, ..., 63. */
  InstanceGroup groups[6];
  for (int level = 5; level >= 0; --level) {
    const float dx = float(1 << (5 - level));
    const std::vector<Transform> tfms = {transform_translate(0.0f, 0.0f, 0.0f),
                                         transform_translate(dx, 0.0f, 0.0f)};
    if (level == 5) {
      groups[level].entries.push_back(make_object_entry(leaf.get(), tfms));
    }
    else {
      groups[level].entries.push_back(make_group_entry(&groups[level + 1], tfms));
    }
  }
  groups[0].is_root_attached = true;

  vector<InstanceGroup *> authored;
  for (int i = 0; i < 6; ++i) {
    authored.push_back(&groups[i]);
  }

  InstanceCompilePolicy policy;
  CompiledInstancePlan plan;
  EXPECT_TRUE(compile_instance_groups(authored, policy, plan));

  EXPECT_EQ(int(plan.max_depth), MAX_INSTANCE_LEVELS);
  EXPECT_EQ(MAX_INSTANCE_LEVELS, 4);
  EXPECT_TRUE(plan.has_multilevel);

  /* Only G0..G3 should remain as nested groups; G4 and G5 are tail-flattened into G3. */
  const int g0_idx = find_compiled_index(plan, &groups[0]);
  const int g3_idx = find_compiled_index(plan, &groups[3]);
  EXPECT_NE(g0_idx, -1);
  EXPECT_NE(g3_idx, -1);
  EXPECT_EQ(find_compiled_index(plan, &groups[4]), -1);
  EXPECT_EQ(find_compiled_index(plan, &groups[5]), -1);
  EXPECT_EQ(plan.groups.size(), size_t(4));

  verify_sequential_entry_ids(plan);

  /* G0 has 64 effective leaf instances; G3 holds 8 flattened leaf transforms. */
  EXPECT_EQ(plan.groups[g0_idx].active_leaf_instances, size_t(64));
  EXPECT_EQ(plan.groups[g3_idx].active_leaf_instances, size_t(8));
  EXPECT_EQ(plan.groups[g3_idx].total_ias_instances, uint32_t(8));
  EXPECT_EQ(int(plan.groups[g3_idx].level_depth), 1);

  /* Check G3's flattened translations cover 0..7 exactly and verify flattened provenance:
   * source_instance_indices maps all 8 compiled instances back into G5's 2 authored slots,
   * and source_groups records G3, intermediate G4, and leaf-most G5. */
  bool seen[8] = {};
  for (const CompiledInstanceEntry &ce : plan.groups[g3_idx].entries) {
    EXPECT_EQ(ce.child_type, InstanceEntry::CHILD_OBJECT);
    EXPECT_TRUE(ce.is_flattened);
    EXPECT_EQ(ce.source_group, &groups[5]);
    EXPECT_EQ(ce.source_entry_index, 0);
    const size_t authored_count = ce.source_group->entries[ce.source_entry_index].instance_count();
    EXPECT_EQ(authored_count, size_t(2));
    EXPECT_EQ(ce.source_instance_indices.size(), size_t(ce.instance_count));
    EXPECT_EQ(ce.source_groups.size(), size_t(3));
    EXPECT_EQ(ce.source_groups[0], &groups[3]);
    EXPECT_EQ(ce.source_groups[1], &groups[4]);
    EXPECT_EQ(ce.source_groups[2], &groups[5]);
    for (uint32_t i = 0; i < ce.instance_count; ++i) {
      const uint32_t src_idx = ce.source_instance_index(i);
      EXPECT_LT(size_t(src_idx), authored_count);
      const float tx = ce.transforms[i].x.w;
      const int bucket = int(std::lround(tx));
      EXPECT_NEAR(tx, float(bucket), 1e-5f);
      /* G5 carries the LSB (0 or 1), matching src_idx exactly. */
      EXPECT_EQ(bucket & 1, int(src_idx));
      if (bucket >= 0 && bucket < 8) {
        seen[bucket] = true;
      }
    }
  }
  for (int b = 0; b < 8; ++b) {
    EXPECT_TRUE(seen[b]);
  }
  EXPECT_EQ(plan.groups[g3_idx].source_groups.size(), size_t(3));
  EXPECT_EQ(plan.groups[g3_idx].source_groups[0], &groups[3]);
  EXPECT_EQ(plan.groups[g3_idx].source_groups[1], &groups[4]);
  EXPECT_EQ(plan.groups[g3_idx].source_groups[2], &groups[5]);
  EXPECT_EQ(plan.groups[g0_idx].source_groups.size(), size_t(1));
  EXPECT_EQ(plan.groups[g0_idx].source_groups[0], &groups[0]);

  /* Verify authored G0..G5 remain completely untouched (non-destructive). */
  for (int level = 0; level < 6; ++level) {
    EXPECT_EQ(groups[level].entries.size(), size_t(1));
    EXPECT_EQ(groups[level].entries[0].transforms.size(), size_t(2));
    if (level == 5) {
      EXPECT_EQ(groups[level].entries[0].child_type, InstanceEntry::CHILD_OBJECT);
      EXPECT_EQ(groups[level].entries[0].child, static_cast<Node *>(leaf.get()));
    }
    else {
      EXPECT_EQ(groups[level].entries[0].child_type, InstanceEntry::CHILD_INSTANCE_GROUP);
      EXPECT_EQ(groups[level].entries[0].child, static_cast<Node *>(&groups[level + 1]));
    }
  }

  /* Also verify motion step composition across flattened tail levels (mixed 2-step & 3-step). */
  InstanceGroup m[5];
  InstanceEntry e4;
  e4.child_type = InstanceEntry::CHILD_OBJECT;
  e4.child = leaf.get();
  e4.num_motion_steps = 3;
  e4.transforms.resize(3);
  e4.transforms[0] = transform_translate(0.0f, 0.0f, 0.0f);
  e4.transforms[1] = transform_translate(1.0f, 0.0f, 0.0f);
  e4.transforms[2] = transform_translate(2.0f, 0.0f, 0.0f);
  m[4].entries.push_back(std::move(e4));

  InstanceEntry e3;
  e3.child_type = InstanceEntry::CHILD_INSTANCE_GROUP;
  e3.child = &m[4];
  e3.num_motion_steps = 2;
  e3.transforms.resize(2);
  e3.transforms[0] = transform_translate(0.0f, 10.0f, 0.0f);
  e3.transforms[1] = transform_translate(0.0f, 20.0f, 0.0f);
  m[3].entries.push_back(std::move(e3));

  for (int level = 2; level >= 0; --level) {
    m[level].entries.push_back(make_group_entry(&m[level + 1], {transform_identity()}));
  }
  m[0].is_root_attached = true;

  vector<InstanceGroup *> m_authored = {&m[0], &m[1], &m[2], &m[3], &m[4]};
  CompiledInstancePlan m_plan;
  EXPECT_TRUE(compile_instance_groups(m_authored, policy, m_plan));
  EXPECT_EQ(int(m_plan.max_depth), MAX_INSTANCE_LEVELS);
  EXPECT_TRUE(m_plan.has_multilevel_motion);

  const int m3_idx = find_compiled_index(m_plan, &m[3]);
  EXPECT_NE(m3_idx, -1);
  EXPECT_EQ(m_plan.groups[m3_idx].entries.size(), size_t(1));
  const CompiledInstanceEntry &flat_motion = m_plan.groups[m3_idx].entries[0];
  EXPECT_EQ(flat_motion.num_motion_steps, uint16_t(3));
  EXPECT_EQ(flat_motion.instance_count, uint32_t(1));
  EXPECT_EQ(flat_motion.transforms.size(), size_t(3));
  EXPECT_NEAR(flat_motion.transforms[0].x.w, 0.0f, 1e-4f);
  EXPECT_NEAR(flat_motion.transforms[0].y.w, 10.0f, 1e-4f);
  EXPECT_NEAR(flat_motion.transforms[1].x.w, 1.0f, 1e-4f);
  EXPECT_NEAR(flat_motion.transforms[1].y.w, 15.0f, 1e-4f);
  EXPECT_NEAR(flat_motion.transforms[2].x.w, 2.0f, 1e-4f);
  EXPECT_NEAR(flat_motion.transforms[2].y.w, 20.0f, 1e-4f);
}

TEST(InstanceGroupCompiler, CycleDetectionAndEmptySubgroupSafeCompilation)
{
  /* 1) A -> B -> A cycle must fail cleanly without infinite recursion. */
  InstanceGroup cycle_a;
  InstanceGroup cycle_b;
  cycle_a.entries.push_back(make_group_entry(&cycle_b, {transform_identity()}));
  cycle_b.entries.push_back(make_group_entry(&cycle_a, {transform_identity()}));

  vector<InstanceGroup *> cycle_authored = {&cycle_a, &cycle_b};
  InstanceCompilePolicy policy;
  CompiledInstancePlan cycle_plan;
  EXPECT_FALSE(compile_instance_groups(cycle_authored, policy, cycle_plan));
  EXPECT_TRUE(cycle_plan.groups.empty());
  EXPECT_TRUE(cycle_plan.topo_order.empty());

  /* Self-cycle S -> S must also fail cleanly. */
  InstanceGroup self_cycle;
  self_cycle.entries.push_back(make_group_entry(&self_cycle, {transform_identity()}));
  CompiledInstancePlan self_plan;
  EXPECT_FALSE(compile_instance_groups({&self_cycle}, policy, self_plan));

  /* 2) Empty group, all-zero-visibility group, and parent referencing empty subgroup. */
  unique_ptr<Object> leaf = make_leaf_object();

  InstanceGroup empty_group;

  InstanceGroup zero_vis_group;
  {
    InstanceEntry e_zero_mask = make_object_entry(leaf.get(), {transform_identity()});
    e_zero_mask.visibility = PATH_RAY_VISIBILITY_NONE;
    zero_vis_group.entries.push_back(std::move(e_zero_mask));

    InstanceEntry e_zero_array =
        make_object_entry(leaf.get(), {transform_identity(), transform_translate(1.0f, 0.0f, 0.0f)});
    e_zero_array.instance_visibility.resize(2);
    e_zero_array.instance_visibility[0] = PATH_RAY_VISIBILITY_NONE;
    e_zero_array.instance_visibility[1] = PATH_RAY_VISIBILITY_NONE;
    zero_vis_group.entries.push_back(std::move(e_zero_array));
  }

  InstanceGroup parent_of_empty;
  parent_of_empty.is_root_attached = true;
  parent_of_empty.entries.push_back(make_group_entry(&empty_group, {transform_identity()}));
  parent_of_empty.entries.push_back(make_group_entry(&zero_vis_group, {transform_identity()}));

  CompiledInstancePlan empty_plan;
  EXPECT_TRUE(
      compile_instance_groups({&parent_of_empty, &empty_group, &zero_vis_group}, policy, empty_plan));
  EXPECT_EQ(int(empty_plan.max_depth), 0);
  EXPECT_FALSE(empty_plan.has_multilevel);
  verify_sequential_entry_ids(empty_plan);
  for (const CompiledInstanceGroup &cg : empty_plan.groups) {
    EXPECT_EQ(cg.total_ias_instances, uint32_t(0));
    EXPECT_EQ(cg.active_leaf_instances, size_t(0));
    EXPECT_FALSE(cg.bounds.valid());
  }

  /* 3) Null child & partial visibility compaction. */
  InstanceGroup mixed_group;
  {
    InstanceEntry null_entry;
    null_entry.child_type = InstanceEntry::CHILD_OBJECT;
    null_entry.child = nullptr;
    null_entry.transforms.resize(1);
    null_entry.transforms[0] = transform_identity();
    mixed_group.entries.push_back(std::move(null_entry));

    InstanceEntry partial = make_object_entry(
        leaf.get(),
        {transform_translate(1.0f, 0.0f, 0.0f),
         transform_translate(2.0f, 0.0f, 0.0f),
         transform_translate(3.0f, 0.0f, 0.0f)});
    partial.instance_visibility.resize(3);
    partial.instance_visibility[0] = PATH_RAY_VISIBILITY_ALL;
    partial.instance_visibility[1] = PATH_RAY_VISIBILITY_NONE;
    partial.instance_visibility[2] = PATH_RAY_VISIBILITY_ALL;
    mixed_group.entries.push_back(std::move(partial));
  }
  CompiledInstancePlan mixed_plan;
  EXPECT_TRUE(compile_instance_groups({&mixed_group}, policy, mixed_plan));
  EXPECT_EQ(mixed_plan.groups.size(), size_t(1));
  EXPECT_EQ(mixed_plan.groups[0].total_ias_instances, uint32_t(2));
  EXPECT_EQ(mixed_plan.groups[0].active_leaf_instances, size_t(2));
  EXPECT_NEAR(mixed_plan.groups[0].entries[0].transforms[0].x.w, 1.0f, 1e-5f);
  EXPECT_NEAR(mixed_plan.groups[0].entries[0].transforms[1].x.w, 3.0f, 1e-5f);
  EXPECT_EQ(mixed_plan.groups[0].entries[0].source_instance_indices.size(), size_t(2));
  EXPECT_EQ(mixed_plan.groups[0].entries[0].source_instance_index(0), uint32_t(0));
  EXPECT_EQ(mixed_plan.groups[0].entries[0].source_instance_index(1), uint32_t(2));
  verify_sequential_entry_ids(mixed_plan);
}

TEST(InstanceGroupCompiler, HybridPolicyFlattensTinySparseGroupKeepsDenseSharedGroup)
{
  unique_ptr<Object> leaf = make_leaf_object();

  /* Tiny sparse group: 2 leaves, used once. */
  InstanceGroup tiny_group;
  tiny_group.entries.push_back(
      make_object_entry(leaf.get(), {transform_identity(), transform_translate(1.0f, 0.0f, 0.0f)}));

  /* Dense shared group: 16 leaves, used twice (by ParentA and ParentB). */
  std::vector<Transform> sixteen_tfms;
  for (int i = 0; i < 16; ++i) {
    sixteen_tfms.push_back(transform_translate(float(i), 0.0f, 0.0f));
  }
  InstanceGroup dense_group;
  InstanceEntry dense_entry = make_object_entry(leaf.get(), sixteen_tfms);
  dense_entry.blocker_shadow_set = 3;
  dense_entry.has_blocker_shadow_set_override = true;
  dense_group.entries.push_back(std::move(dense_entry));

  InstanceGroup parent_a;
  parent_a.is_root_attached = true;
  parent_a.entries.push_back(
      make_group_entry(&tiny_group, {transform_translate(0.0f, 10.0f, 0.0f)}));
  parent_a.entries.push_back(
      make_group_entry(&dense_group, {transform_translate(0.0f, 20.0f, 0.0f)}));

  InstanceGroup parent_b;
  parent_b.is_root_attached = true;
  parent_b.entries.push_back(
      make_group_entry(&dense_group, {transform_translate(0.0f, 30.0f, 0.0f)}));

  InstanceCompilePolicy policy;
  policy.max_depth = MAX_INSTANCE_LEVELS;
  policy.min_fanout = 4;
  policy.min_parent_uses = 2;
  policy.enable_multilevel = true;

  CompiledInstancePlan plan;
  EXPECT_TRUE(
      compile_instance_groups({&parent_a, &parent_b, &tiny_group, &dense_group}, policy, plan));

  /* TinyGroup must be flattened away; DenseGroup must stay nested and shared. */
  EXPECT_EQ(find_compiled_index(plan, &tiny_group), -1);
  const int dense_idx = find_compiled_index(plan, &dense_group);
  const int pa_idx = find_compiled_index(plan, &parent_a);
  const int pb_idx = find_compiled_index(plan, &parent_b);
  EXPECT_NE(dense_idx, -1);
  EXPECT_NE(pa_idx, -1);
  EXPECT_NE(pb_idx, -1);
  EXPECT_LT(dense_idx, pa_idx);
  EXPECT_LT(dense_idx, pb_idx);

  EXPECT_EQ(int(plan.max_depth), 2);
  EXPECT_TRUE(plan.has_multilevel);
  EXPECT_TRUE(plan.has_shadow_linking_overrides);
  verify_sequential_entry_ids(plan);

  /* ParentA has 2 flattened leaf instances (tiny) + 1 nested instance (dense = 16 leaves) = 18. */
  EXPECT_EQ(plan.groups[pa_idx].active_leaf_instances, size_t(18));
  EXPECT_EQ(plan.groups[pa_idx].total_ias_instances, uint32_t(3));
  EXPECT_EQ(plan.groups[pb_idx].active_leaf_instances, size_t(16));
  EXPECT_EQ(plan.groups[pb_idx].total_ias_instances, uint32_t(1));

  bool saw_flattened_tiny = false;
  bool saw_nested_dense_a = false;
  for (const CompiledInstanceEntry &ce : plan.groups[pa_idx].entries) {
    if (ce.child_type == InstanceEntry::CHILD_OBJECT && ce.is_flattened) {
      EXPECT_EQ(ce.instance_count, uint32_t(2));
      EXPECT_EQ(ce.source_groups.size(), size_t(2));
      EXPECT_EQ(ce.source_groups[0], &parent_a);
      EXPECT_EQ(ce.source_groups[1], &tiny_group);
      saw_flattened_tiny = true;
    }
    if (ce.child_type == InstanceEntry::CHILD_INSTANCE_GROUP &&
        ce.compiled_child_group_index == dense_idx)
    {
      EXPECT_TRUE(ce.source_instance_indices.empty());
      saw_nested_dense_a = true;
    }
  }
  EXPECT_EQ(plan.groups[pa_idx].source_groups.size(), size_t(2));
  EXPECT_EQ(plan.groups[pa_idx].source_groups[0], &parent_a);
  EXPECT_EQ(plan.groups[pa_idx].source_groups[1], &tiny_group);
  EXPECT_TRUE(saw_flattened_tiny);
  EXPECT_TRUE(saw_nested_dense_a);

  /* Disabling multilevel flattens everything to max_depth == 1. */
  policy.enable_multilevel = false;
  CompiledInstancePlan flat_plan;
  EXPECT_TRUE(
      compile_instance_groups({&parent_a, &parent_b, &tiny_group, &dense_group}, policy, flat_plan));
  EXPECT_EQ(int(flat_plan.max_depth), 1);
  EXPECT_FALSE(flat_plan.has_multilevel);
  EXPECT_TRUE(flat_plan.has_shadow_linking_overrides);
  EXPECT_EQ(flat_plan.groups[find_compiled_index(flat_plan, &parent_a)].active_leaf_instances,
            size_t(18));
  verify_sequential_entry_ids(flat_plan);
}

namespace {

unique_ptr<Device> make_test_cpu_device(Stats &stats, Profiler &profiler)
{
  const vector<DeviceInfo> cpu_devices = Device::available_devices(DEVICE_MASK_CPU);
  if (cpu_devices.empty()) {
    return nullptr;
  }
  DeviceInfo info = cpu_devices.front();
  info.cpu_threads = 1;
  return Device::create(info, stats, profiler, /*headless=*/true);
}

Mesh *make_unit_triangle_mesh(Scene *scene, Shader *shader)
{
  Mesh *mesh = scene->create_node<Mesh>();
  mesh->name = ustring("unit_tri");
  array<Node *> used_shaders;
  used_shaders.push_back_slow(shader);
  mesh->set_used_shaders(used_shaders);
  mesh->resize_mesh(3, 1);
  packed_float3 *verts = mesh->get_position_for_write();
  verts[0] = packed_float3(make_float3(0.0f, 0.0f, 0.0f));
  verts[1] = packed_float3(make_float3(1.0f, 0.0f, 0.0f));
  verts[2] = packed_float3(make_float3(0.0f, 1.0f, 0.0f));
  array<int> tris(3);
  tris[0] = 0;
  tris[1] = 1;
  tris[2] = 2;
  array<int> tri_shader(1);
  tri_shader[0] = 0;
  array<bool> tri_smooth(1);
  tri_smooth[0] = false;
  mesh->set_triangles(tris);
  mesh->set_shader(tri_shader);
  mesh->set_smooth(tri_smooth);
  mesh->tag_update(scene, true);
  return mesh;
}

}  // namespace

TEST(InstanceGroupDeviceUpload, PacksStaticMotionAttributesAndOverrides)
{
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = make_test_cpu_device(stats, profiler);
  EXPECT_TRUE(device != nullptr);
  if (!device) {
    return;
  }

  SceneParams params;
  params.background = true;
  params.bvh_type = BVH_TYPE_DYNAMIC;
  params.bvh_layout = BVH_LAYOUT_BVH2;
  Scene scene(params, device.get());
  scene.integrator->set_motion_blur(true);

  /* Override shader uses PrincipledHairBsdfNode so KERNEL_FEATURE_NODE_PRINCIPLED_HAIR
   * proves shader feature propagation from InstanceEntry::group_shader_override
   * (default_surface does not request it). */
  Shader *override_shader = scene.create_node<Shader>();
  override_shader->name = ustring("override_hair");
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledHairBsdfNode *hair = graph->create_node<PrincipledHairBsdfNode>();
    graph->connect(hair->output("BSDF"), graph->output()->input("Surface"));
    override_shader->set_graph(std::move(graph));
    override_shader->tag_update(&scene);
  }
  EXPECT_EQ(override_shader->reference_count(), 0);

  Mesh *mesh = make_unit_triangle_mesh(&scene, scene.default_surface);
  Object *leaf_ob = scene.create_node<Object>();
  leaf_ob->set_geometry(mesh);
  leaf_ob->attach_to_root = false;
  leaf_ob->has_explicit_material_binding = false;
  leaf_ob->set_tfm(transform_identity());
  leaf_ob->tag_update(&scene);

  constexpr uint32_t count0 = 2;
  constexpr uint16_t steps0 = 3;

  InstanceGroup *level0 = scene.create_node<InstanceGroup>();
  {
    InstanceEntry e0;
    e0.child_type = InstanceEntry::CHILD_OBJECT;
    e0.child = leaf_ob;
    e0.num_motion_steps = steps0;
    e0.transforms.resize(size_t(count0) * steps0);
    for (uint32_t i = 0; i < count0; ++i) {
      for (uint16_t s = 0; s < steps0; ++s) {
        e0.transforms[size_t(i) * steps0 + s] = transform_translate(
            float(i) * 10.0f + float(s), 0.0f, 0.0f);
      }
    }
    e0.group_shader_override = override_shader;
    e0.shader_override_strength = 1;
    Attribute *color_attr = e0.attributes.add(
        ustring("displayColor"), TypeColor, ATTR_ELEMENT_INSTANCE_ARRAY);
    color_attr->resize(count0);
    packed_float3 *colors = color_attr->data_for_write<packed_float3>();
    colors[0] = packed_float3(make_float3(1.0f, 0.25f, 0.0f));
    colors[1] = packed_float3(make_float3(0.0f, 0.5f, 1.0f));
    level0->entries.push_back(std::move(e0));
  }

  InstanceGroup *level1 = scene.create_node<InstanceGroup>();
  level1->is_root_attached = true;
  {
    InstanceEntry e1 = make_group_entry(
        level0, {transform_translate(0.0f, 2.0f, 0.0f), transform_translate(0.0f, 5.0f, 0.0f)});
    e1.receiver_light_set = 3;
    e1.has_receiver_light_set_override = true;
    e1.blocker_shadow_set = 2;
    e1.has_blocker_shadow_set_override = true;
    level1->entries.push_back(std::move(e1));
  }

  Progress progress;
  scene.device_update(device.get(), progress);

  EXPECT_NE(scene.dscene.data.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING, uint64_t(0));
  EXPECT_NE(scene.dscene.data.kernel_features & KERNEL_FEATURE_NODE_PRINCIPLED_HAIR, uint64_t(0));
  EXPECT_EQ(scene.dscene.instance_entries.size(), size_t(2));
  EXPECT_EQ(scene.dscene.instance_motion.size(), size_t(count0 * steps0));
  EXPECT_EQ(scene.dscene.instance_tfm.size(), size_t(2));
  EXPECT_EQ(scene.dscene.instance_itfm.size(), size_t(2));
  EXPECT_EQ(scene.dscene.data.bvh.have_multilevel_shadow_linking, 1);
  EXPECT_EQ(scene.dscene.data.bvh.max_instance_depth, 2);
  EXPECT_TRUE(override_shader->reference_count() > 0);
  EXPECT_NE(scene.dscene.object_flag[leaf_ob->index] & SD_OBJECT_DEFAULT_SURFACE, uint(0));

  const KernelInstanceEntry &k0 = scene.dscene.instance_entries[0];
  const KernelInstanceEntry &k1 = scene.dscene.instance_entries[1];
  EXPECT_EQ(k0.num_motion_steps, steps0);
  EXPECT_EQ(k0.instance_count, count0);
  EXPECT_EQ(k0.ias_instance_base, uint(0));
  EXPECT_EQ(k0.tfm_offset, uint(0));
  EXPECT_EQ(k0.leaf_object_index, leaf_ob->index);
  EXPECT_EQ(k0.shader_override_index, int(override_shader->id));
  EXPECT_NE(k0.flags & INSTANCE_ENTRY_STRONGER_SHADER, uint16_t(0));
  EXPECT_NE(k0.attribute_map_offset, uint(ATTR_STD_NOT_FOUND));

  /* Verify decomposed instance_motion entries reconstruct authored step translations. */
  for (uint32_t inst = 0; inst < count0; ++inst) {
    const DecomposedTransform *decomp = &scene.dscene.instance_motion[k0.tfm_offset +
                                                                      inst * steps0];
    for (uint16_t s = 0; s < steps0; ++s) {
      Transform eval_tfm;
      transform_motion_array_interpolate(&eval_tfm, decomp, steps0, float(s) / float(steps0 - 1));
      EXPECT_NEAR(eval_tfm.x.w, float(inst) * 10.0f + float(s), 1e-4f);
      EXPECT_NEAR(eval_tfm.y.w, 0.0f, 1e-4f);
      EXPECT_NEAR(eval_tfm.z.w, 0.0f, 1e-4f);
    }
  }

  const uint64_t display_color_id = scene.shader_manager->get_attribute_id(
      ustring("displayColor"));
  const AttributeDescriptor color_desc = find_attribute(
      scene.dscene.attributes_map.data(), k0.attribute_map_offset, 0, display_color_id);
  EXPECT_EQ(color_desc.element, ATTR_ELEMENT_INSTANCE_ARRAY);
  EXPECT_NE(color_desc.offset, int(ATTR_STD_NOT_FOUND));
  if (color_desc.offset != int(ATTR_STD_NOT_FOUND)) {
    const packed_float3 c0 = scene.dscene.attributes_float3[color_desc.offset + 0];
    const packed_float3 c1 = scene.dscene.attributes_float3[color_desc.offset + 1];
    EXPECT_NEAR(c0.x, 1.0f, 1e-5f);
    EXPECT_NEAR(c0.y, 0.25f, 1e-5f);
    EXPECT_NEAR(c1.z, 1.0f, 1e-5f);
  }

  EXPECT_EQ(k1.num_motion_steps, uint16_t(1));
  EXPECT_EQ(k1.instance_count, uint(2));
  EXPECT_EQ(k1.ias_instance_base, uint(0));
  EXPECT_EQ(k1.tfm_offset, uint(0));
  EXPECT_EQ(k1.leaf_object_index, OBJECT_NONE);
  EXPECT_NE(k1.flags & INSTANCE_ENTRY_OVERRIDE_LIGHT_SET, uint16_t(0));
  EXPECT_EQ(k1.receiver_light_set, uint(3));
  EXPECT_NE(k1.flags & INSTANCE_ENTRY_OVERRIDE_SHADOW_SET, uint16_t(0));
  EXPECT_EQ(k1.blocker_shadow_set, uint(2));

  EXPECT_NEAR(scene.dscene.instance_tfm[k1.tfm_offset + 0].y.w, 2.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_tfm[k1.tfm_offset + 1].y.w, 5.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_itfm[k1.tfm_offset + 0].y.w, -2.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_itfm[k1.tfm_offset + 1].y.w, -5.0f, 1e-5f);

  LightTree light_tree(&scene, &scene.dscene, progress, 1);
  EXPECT_NE(light_tree.light_link_receiver_used & (uint64_t(1) << 3), uint64_t(0));

  /* Also verify instance_motion_pass population when PASS_MOTION is active. */
  scene.integrator->set_motion_blur(false);
  Pass *motion_pass = scene.create_node<Pass>();
  motion_pass->set_type(PASS_MOTION);
  scene.object_manager->tag_update(&scene, ObjectManager::MOTION_BLUR_MODIFIED);
  scene.device_update(device.get(), progress);
  EXPECT_EQ(scene.dscene.instance_motion_pass.size(), size_t(count0 * 2));
  EXPECT_EQ(scene.dscene.instance_entries[0].motion_pass_offset, uint(0));
  EXPECT_NEAR(scene.dscene.instance_motion_pass[0].x.w, 0.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_motion_pass[1].x.w, 2.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_motion_pass[2].x.w, 10.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_motion_pass[3].x.w, 12.0f, 1e-5f);
  EXPECT_NE(scene.dscene.instance_entries[0].attribute_map_offset, uint(ATTR_STD_NOT_FOUND));
}

TEST(InstanceGroupDeviceUpload, CoexistenceOverridesAttributesAndInteractiveSwaps)
{
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = make_test_cpu_device(stats, profiler);
  EXPECT_TRUE(device != nullptr);
  if (!device) {
    return;
  }

  SceneParams params;
  params.background = true;
  params.bvh_type = BVH_TYPE_DYNAMIC;
  params.bvh_layout = BVH_LAYOUT_BVH2;
  Scene scene(params, device.get());

  auto make_diffuse_shader = [&](const char *name) -> Shader * {
    Shader *sh = scene.create_node<Shader>();
    sh->name = ustring(name);
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    sh->set_graph(std::move(graph));
    sh->tag_update(&scene);
    return sh;
  };

  Shader *shader_a = make_diffuse_shader("override_a");
  Shader *shader_b = make_diffuse_shader("override_b");
  Shader *shader_d = scene.create_node<Shader>();
  shader_d->name = ustring("override_portal");
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    RayPortalBsdfNode *portal = graph->create_node<RayPortalBsdfNode>();
    graph->connect(portal->output("BSDF"), graph->output()->input("Surface"));
    shader_d->set_graph(std::move(graph));
    shader_d->tag_update(&scene);
  }

  Mesh *mesh = make_unit_triangle_mesh(&scene, scene.default_surface);

  /* Single-level Atelier packed instance prototype with 3 transforms. */
  Object *packed_ob = scene.create_node<Object>();
  packed_ob->set_geometry(mesh);
  packed_ob->set_tfm(transform_identity());
  packed_ob->instance_tfm.resize(3);
  packed_ob->instance_tfm[0] = transform_translate(100.0f, 0.0f, 0.0f);
  packed_ob->instance_tfm[1] = transform_translate(101.0f, 0.0f, 0.0f);
  packed_ob->instance_tfm[2] = transform_translate(102.0f, 0.0f, 0.0f);
  packed_ob->tag_update(&scene);

  /* Leaf object referenced by multi-level InstanceGroup. */
  Object *leaf_ob = scene.create_node<Object>();
  leaf_ob->set_geometry(mesh);
  leaf_ob->attach_to_root = false;
  leaf_ob->set_tfm(transform_identity());
  leaf_ob->tag_update(&scene);

  InstanceGroup *group = scene.create_node<InstanceGroup>();
  group->is_root_attached = true;

  /* Entry 0: 4 authored instances with slot 1 masked out (active source indices: 0, 2, 3),
   * per-instance override falling back to group_shader_override (shader_a), pass_id = 42,
   * ATTR_ELEMENT_INSTANCE_ARRAY float "weight" + TypeMatrix "instMat", and
   * ATTR_ELEMENT_OBJECT color "groupTint". */
  {
    InstanceEntry e0 = make_object_entry(leaf_ob,
                                         {transform_translate(200.0f, 0.0f, 0.0f),
                                          transform_translate(201.0f, 0.0f, 0.0f),
                                          transform_translate(202.0f, 0.0f, 0.0f),
                                          transform_translate(203.0f, 0.0f, 0.0f)});
    e0.instance_visibility.resize(4);
    e0.instance_visibility[0] = PATH_RAY_VISIBILITY_ALL;
    e0.instance_visibility[1] = PATH_RAY_VISIBILITY_NONE;
    e0.instance_visibility[2] = PATH_RAY_VISIBILITY_ALL;
    e0.instance_visibility[3] = PATH_RAY_VISIBILITY_ALL;
    e0.group_shader_override = shader_a;
    e0.instance_shader_overrides.resize(4);
    e0.instance_shader_overrides[0] = shader_b;
    e0.instance_shader_overrides[1] = nullptr;
    e0.instance_shader_overrides[2] = nullptr;
    e0.instance_shader_overrides[3] = nullptr;
    e0.pass_id = 42;

    Attribute *weight_attr = e0.attributes.add(
        ustring("weight"), TypeFloat, ATTR_ELEMENT_INSTANCE_ARRAY);
    weight_attr->resize(4);
    float *weights = weight_attr->data_for_write<float>();
    weights[0] = 1.0f;
    weights[1] = 2.0f;
    weights[2] = 3.0f;
    weights[3] = 4.0f;

    Attribute *tint_attr = e0.attributes.add(
        ustring("groupTint"), TypeColor, ATTR_ELEMENT_OBJECT);
    packed_float3 *tint = tint_attr->data_for_write<packed_float3>();
    tint[0] = packed_float3(make_float3(0.2f, 0.4f, 0.6f));

    Attribute *mat_attr = e0.attributes.add(
        ustring("instMat"), TypeMatrix, ATTR_ELEMENT_INSTANCE_ARRAY);
    mat_attr->resize(4);
    Transform *mats = mat_attr->data_for_write<Transform>();
    mats[0] = transform_translate(10.0f, 0.0f, 0.0f);
    mats[1] = transform_translate(20.0f, 0.0f, 0.0f);
    mats[2] = transform_translate(30.0f, 0.0f, 0.0f);
    mats[3] = transform_translate(40.0f, 0.0f, 0.0f);

    group->entries.push_back(std::move(e0));
  }

  /* Entry 1: per-instance override with group_shader_override == nullptr so slot 1 encodes -1. */
  {
    InstanceEntry e1 = make_object_entry(
        leaf_ob, {transform_translate(300.0f, 0.0f, 0.0f), transform_translate(301.0f, 0.0f, 0.0f)});
    e1.instance_shader_overrides.resize(2);
    e1.instance_shader_overrides[0] = shader_b;
    e1.instance_shader_overrides[1] = nullptr;
    group->entries.push_back(std::move(e1));
  }

  Progress progress;
  scene.device_update(device.get(), progress);

  /* Packed [0..2] + Entry 0 [3..5] + Entry 1 [6..7] = 8 static transforms. */
  EXPECT_EQ(packed_ob->instance_offset, size_t(0));
  EXPECT_EQ(scene.dscene.instance_tfm.size(), size_t(8));
  EXPECT_EQ(scene.dscene.instance_itfm.size(), size_t(8));
  EXPECT_NEAR(scene.dscene.instance_tfm[0].x.w, 100.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_tfm[1].x.w, 101.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_tfm[2].x.w, 102.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_itfm[0].x.w, -100.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_itfm[2].x.w, -102.0f, 1e-5f);

  EXPECT_EQ(scene.dscene.instance_entries.size(), size_t(2));
  const KernelInstanceEntry &k0 = scene.dscene.instance_entries[0];
  const KernelInstanceEntry &k1 = scene.dscene.instance_entries[1];
  EXPECT_EQ(k0.tfm_offset, uint(3));
  EXPECT_EQ(k0.instance_count, uint(3));
  EXPECT_NEAR(scene.dscene.instance_tfm[3].x.w, 200.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_tfm[4].x.w, 202.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_tfm[5].x.w, 203.0f, 1e-5f);
  EXPECT_NEAR(scene.dscene.instance_itfm[4].x.w, -202.0f, 1e-5f);
  EXPECT_NE(k0.flags & INSTANCE_ENTRY_OVERRIDE_PASS_ID, uint16_t(0));
  EXPECT_EQ(k0.pass_id, 42);

  /* Per-instance shader override tables and fallback behavior. */
  EXPECT_EQ(scene.dscene.instance_shader_overrides.size(), size_t(5));
  EXPECT_EQ(k0.shader_override_index, -2);
  EXPECT_EQ(k0.shader_override_offset, uint(0));
  EXPECT_EQ(scene.dscene.instance_shader_overrides[0], int(shader_b->id));
  EXPECT_EQ(scene.dscene.instance_shader_overrides[1], int(shader_a->id));
  EXPECT_EQ(scene.dscene.instance_shader_overrides[2], int(shader_a->id));
  EXPECT_EQ(k1.shader_override_index, -2);
  EXPECT_EQ(k1.shader_override_offset, uint(3));
  EXPECT_EQ(scene.dscene.instance_shader_overrides[3], int(shader_b->id));
  EXPECT_EQ(scene.dscene.instance_shader_overrides[4], -1);

  EXPECT_TRUE(shader_a->reference_count() > 0);
  EXPECT_TRUE(shader_b->reference_count() > 0);
  EXPECT_EQ(shader_d->reference_count(), 0);
  EXPECT_EQ(scene.dscene.data.kernel_features & KERNEL_FEATURE_NODE_PORTAL, uint64_t(0));

  /* Verify remapped float, ATTR_ELEMENT_OBJECT color, and remapped TypeMatrix attributes. */
  EXPECT_NE(k0.attribute_map_offset, uint(ATTR_STD_NOT_FOUND));
  const uint64_t weight_id = scene.shader_manager->get_attribute_id(ustring("weight"));
  const uint64_t tint_id = scene.shader_manager->get_attribute_id(ustring("groupTint"));
  const uint64_t mat_id = scene.shader_manager->get_attribute_id(ustring("instMat"));

  const AttributeDescriptor weight_desc = find_attribute(
      scene.dscene.attributes_map.data(), k0.attribute_map_offset, 0, weight_id);
  EXPECT_EQ(weight_desc.element, ATTR_ELEMENT_INSTANCE_ARRAY);
  EXPECT_NE(weight_desc.offset, int(ATTR_STD_NOT_FOUND));
  if (weight_desc.offset != int(ATTR_STD_NOT_FOUND)) {
    EXPECT_NEAR(scene.dscene.attributes_float[weight_desc.offset + 0], 1.0f, 1e-5f);
    EXPECT_NEAR(scene.dscene.attributes_float[weight_desc.offset + 1], 3.0f, 1e-5f);
    EXPECT_NEAR(scene.dscene.attributes_float[weight_desc.offset + 2], 4.0f, 1e-5f);
  }

  const AttributeDescriptor tint_desc = find_attribute(
      scene.dscene.attributes_map.data(), k0.attribute_map_offset, 0, tint_id);
  EXPECT_EQ(tint_desc.element, ATTR_ELEMENT_OBJECT);
  EXPECT_NE(tint_desc.offset, int(ATTR_STD_NOT_FOUND));
  if (tint_desc.offset != int(ATTR_STD_NOT_FOUND)) {
    const packed_float3 t = scene.dscene.attributes_float3[tint_desc.offset];
    EXPECT_NEAR(t.x, 0.2f, 1e-5f);
    EXPECT_NEAR(t.y, 0.4f, 1e-5f);
    EXPECT_NEAR(t.z, 0.6f, 1e-5f);
  }

  const AttributeDescriptor mat_desc = find_attribute(
      scene.dscene.attributes_map.data(), k0.attribute_map_offset, 0, mat_id);
  EXPECT_EQ(mat_desc.element, ATTR_ELEMENT_INSTANCE_ARRAY);
  EXPECT_NE(mat_desc.offset, int(ATTR_STD_NOT_FOUND));
  if (mat_desc.offset != int(ATTR_STD_NOT_FOUND)) {
    EXPECT_NEAR(scene.dscene.attributes_float4[mat_desc.offset + 0].w, 10.0f, 1e-5f);
    EXPECT_NEAR(scene.dscene.attributes_float4[mat_desc.offset + 3].w, 30.0f, 1e-5f);
    EXPECT_NEAR(scene.dscene.attributes_float4[mat_desc.offset + 6].w, 40.0f, 1e-5f);
  }

  /* Interactive override swap using ONLY InstanceGroup::tag_update(OVERRIDES_MODIFIED). */
  group->entries[0].group_shader_override = shader_d;
  group->tag_update(&scene, OVERRIDES_MODIFIED);
  scene.device_update(device.get(), progress);
  EXPECT_EQ(shader_a->reference_count(), 0);
  EXPECT_TRUE(shader_d->reference_count() > 0);
  EXPECT_NE(scene.dscene.data.kernel_features & KERNEL_FEATURE_NODE_PORTAL, uint64_t(0));
  EXPECT_EQ(scene.dscene.instance_shader_overrides[1], int(shader_d->id));
  EXPECT_EQ(scene.dscene.instance_shader_overrides[2], int(shader_d->id));

  /* Interactive transform + attribute update preserves attribute_map_offset and refreshes data. */
  group->entries[0].transforms[0] = transform_translate(250.0f, 0.0f, 0.0f);
  Attribute *weight_attr = group->entries[0].attributes.find(ustring("weight"));
  EXPECT_TRUE(weight_attr != nullptr);
  if (weight_attr) {
    float *w = weight_attr->data_for_write<float>();
    w[0] = 11.0f;
    w[1] = 22.0f;
    w[2] = 33.0f;
    w[3] = 44.0f;
  }
  group->tag_update(&scene, TRANSFORMS_MODIFIED | ATTRIBUTES_MODIFIED);
  scene.device_update(device.get(), progress);
  const KernelInstanceEntry &k0_updated = scene.dscene.instance_entries[0];
  EXPECT_NEAR(scene.dscene.instance_tfm[k0_updated.tfm_offset + 0].x.w, 250.0f, 1e-5f);
  EXPECT_NE(k0_updated.attribute_map_offset, uint(ATTR_STD_NOT_FOUND));
  const AttributeDescriptor weight_desc_2 = find_attribute(
      scene.dscene.attributes_map.data(), k0_updated.attribute_map_offset, 0, weight_id);
  EXPECT_NE(weight_desc_2.offset, int(ATTR_STD_NOT_FOUND));
  if (weight_desc_2.offset != int(ATTR_STD_NOT_FOUND)) {
    EXPECT_NEAR(scene.dscene.attributes_float[weight_desc_2.offset + 0], 11.0f, 1e-5f);
    EXPECT_NEAR(scene.dscene.attributes_float[weight_desc_2.offset + 1], 33.0f, 1e-5f);
    EXPECT_NEAR(scene.dscene.attributes_float[weight_desc_2.offset + 2], 44.0f, 1e-5f);
  }

  /* Removing override shader via OVERRIDES_MODIFIED dereferences shader_d to 0. */
  group->entries[0].group_shader_override = nullptr;
  group->tag_update(&scene, OVERRIDES_MODIFIED);
  scene.device_update(device.get(), progress);
  EXPECT_EQ(shader_d->reference_count(), 0);
  EXPECT_EQ(scene.dscene.instance_shader_overrides[1], -1);
}

TEST(InstanceGroupDeviceUpload, ZeroOverheadWhenNoInstanceGroups)
{
  Stats stats;
  Profiler profiler;
  unique_ptr<Device> device = make_test_cpu_device(stats, profiler);
  EXPECT_TRUE(device != nullptr);
  if (!device) {
    return;
  }

  SceneParams params;
  params.background = true;
  params.bvh_type = BVH_TYPE_DYNAMIC;
  Scene scene(params, device.get());

  Mesh *mesh = make_unit_triangle_mesh(&scene, scene.default_surface);
  Object *ob = scene.create_node<Object>();
  ob->set_geometry(mesh);
  ob->set_tfm(transform_identity());
  ob->tag_update(&scene);

  Progress progress;
  scene.device_update(device.get(), progress);

  EXPECT_EQ(scene.dscene.data.kernel_features & KERNEL_FEATURE_MULTILEVEL_INSTANCING, uint64_t(0));
  EXPECT_EQ(scene.dscene.instance_entries.size(), size_t(0));
  EXPECT_EQ(scene.dscene.instance_motion.size(), size_t(0));
  EXPECT_EQ(scene.dscene.instance_motion_pass.size(), size_t(0));
  EXPECT_EQ(scene.dscene.instance_shader_overrides.size(), size_t(0));
  EXPECT_EQ(scene.dscene.data.bvh.have_multilevel_shadow_linking, 0);
  EXPECT_EQ(scene.dscene.data.bvh.max_instance_depth, 0);
  EXPECT_EQ(scene.dscene.object_flag[ob->index] & SD_OBJECT_DEFAULT_SURFACE, uint(0));
}

CCL_NAMESPACE_END

#ifdef CYCLES_MULTILEVEL_INSTANCE_GROUP_STANDALONE_MAIN
int main()
{
  int passed = 0;
  for (const auto &entry : standalone_tests()) {
    const int before = standalone_failures();
    std::printf("[ RUN      ] %s.%s\n", entry.suite, entry.name);
    entry.fn();
    if (standalone_failures() == before) {
      std::printf("[       OK ] %s.%s\n", entry.suite, entry.name);
      passed++;
    }
    else {
      std::printf("[  FAILED  ] %s.%s\n", entry.suite, entry.name);
    }
  }
  const int failures = standalone_failures();
  if (failures == 0) {
    std::printf("[  PASSED  ] %d tests.\n", passed);
    std::printf("cycles_multilevel_instance_group_test: all tests passed\n");
    return 0;
  }
  std::printf("[  FAILED  ] %d assertion failures.\n", failures);
  return 1;
}
#endif
