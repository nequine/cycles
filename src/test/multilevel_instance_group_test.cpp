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

#include "scene/instance_group.h"
#include "scene/object.h"
#include "util/boundbox.h"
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
