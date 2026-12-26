/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <stddef.h>
#include <string.h>
#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/hash_table.h"
#include "util/ralloc.h"

/*
 * Unrolling a loop over an array of accumulators can leave several identical
 * reductions in the surrounding loop. Ordinary CSE cannot break the cycle:
 * the phis have different back edges and the updates have different phi inputs.
 *
 * Within one loop, equal initial values and identical deterministic updates on
 * the same paths give equal values at the next iteration, including multi-step
 * unrolled update chains, compound post-ops (e.g. clamp/saturate), and skipped
 * or reset updates (whether represented via an if-join phi or a flattened
 * bcsel). Represent each step of the recurrence canonically to compare the two
 * recurrences.
 */

#define AGX_ACC_MAX_STEPS      8u
#define AGX_ACC_REACH_BUDGET   64u

enum accumulator_operand_kind {
   ACC_OP_NONE = 0,
   ACC_OP_PHI,
   ACC_OP_PREV,
   ACC_OP_CONST,
   ACC_OP_SSA,
};

struct accumulator_operand {
   nir_def *def;
   uint64_t const_val;
   uint8_t kind;
   uint8_t comp;
   uint8_t bit_size;
   uint8_t pad[5];
};

struct accumulator_step {
   struct accumulator_operand select_cond;
   struct accumulator_operand src[4];
   nir_block *join;
   nir_block *skip;
   nir_op op;
   uint32_t fp_math_ctrl;
   uint8_t select_mode;
   uint8_t skip_span;
   uint8_t no_signed_wrap;
   uint8_t no_unsigned_wrap;
};

struct accumulator_key {
   struct accumulator_operand initial;
   uint8_t bit_size;
   uint8_t num_steps;
   uint8_t pad[6];
   struct accumulator_step steps[AGX_ACC_MAX_STEPS];
};

static size_t
accumulator_key_size(const struct accumulator_key *key)
{
   return offsetof(struct accumulator_key, steps) +
          (size_t)key->num_steps * sizeof(struct accumulator_step);
}

static uint32_t
accumulator_key_hash(const void *p)
{
   const struct accumulator_key *key = p;
   return _mesa_hash_data(key, accumulator_key_size(key));
}

static bool
accumulator_key_equal(const void *pa, const void *pb)
{
   const struct accumulator_key *a = pa;
   const struct accumulator_key *b = pb;
   if (a->num_steps != b->num_steps)
      return false;
   return memcmp(a, b, accumulator_key_size(a)) == 0;
}

static bool
accumulator_op_supported(nir_op op)
{
   switch (op) {
   case nir_op_fadd:
   case nir_op_fsub:
   case nir_op_fmul:
   case nir_op_ffma:
   case nir_op_ffmaz:
   case nir_op_fmin:
   case nir_op_fmax:
   case nir_op_fmin_agx:
   case nir_op_fmax_agx:
   case nir_op_fsat:
   case nir_op_fabs:
   case nir_op_fneg:
   case nir_op_iadd:
   case nir_op_iadd3:
   case nir_op_isub:
   case nir_op_imul:
   case nir_op_imadshl_agx:
   case nir_op_imsubshl_agx:
   case nir_op_imin:
   case nir_op_imax:
   case nir_op_umin:
   case nir_op_umax:
   case nir_op_iabs:
   case nir_op_ineg:
   case nir_op_inot:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
   case nir_op_uadd_sat:
   case nir_op_iadd_sat:
   case nir_op_usub_sat:
   case nir_op_isub_sat:
   case nir_op_bcsel:
      return true;
   default:
      return false;
   }
}

static bool
block_is_if_join(nir_block *block)
{
   if (nir_block_num_preds(block) != 2)
      return false;

   nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
   return prev && prev->type == nir_cf_node_if;
}

static void
encode_operand(struct accumulator_operand *out, nir_scalar s,
               nir_phi_instr *phi, nir_scalar prev)
{
   out->bit_size = s.def->bit_size;

   if (phi && s.def == &phi->def) {
      out->kind = ACC_OP_PHI;
   } else if (prev.def && (!phi || prev.def != &phi->def) &&
              nir_scalar_equal(s, prev)) {
      out->kind = ACC_OP_PREV;
   } else if (nir_scalar_is_const(s)) {
      out->kind = ACC_OP_CONST;
      out->const_val = nir_scalar_as_uint(s);
   } else {
      out->kind = ACC_OP_SSA;
      out->def = s.def;
      out->comp = s.comp;
   }
}

static int
compare_operand(const struct accumulator_operand *a,
                const struct accumulator_operand *b)
{
   if (a->kind != b->kind)
      return (int)a->kind - (int)b->kind;
   if (a->bit_size != b->bit_size)
      return (int)a->bit_size - (int)b->bit_size;
   if (a->comp != b->comp)
      return (int)a->comp - (int)b->comp;
   if (a->const_val != b->const_val)
      return a->const_val < b->const_val ? -1 : 1;
   if (a->def != b->def)
      return (uintptr_t)a->def < (uintptr_t)b->def ? -1 : 1;
   return 0;
}

static void
sort_operands(struct accumulator_operand *a, struct accumulator_operand *b)
{
   if (compare_operand(b, a) < 0) {
      struct accumulator_operand tmp = *a;
      *a = *b;
      *b = tmp;
   }
}

enum reach_result {
   REACH_NO = 0,
   REACH_YES,
   REACH_BAIL,
};

/* Check whether `s` reaches `target` within `max_depth` supported ALU or
 * if-join PHI hops. Because loop headers are rejected by block_is_if_join(),
 * traversal is strictly acyclic and bounded by `*budget`.
 */
static enum reach_result
scalar_reaches_target(nir_scalar s, nir_scalar target, unsigned max_depth,
                      unsigned *budget)
{
   if (nir_scalar_equal(s, target))
      return REACH_YES;

   if (max_depth == 0 || nir_scalar_is_const(s) || nir_def_is_undef(s.def))
      return REACH_NO;

   if (*budget == 0)
      return REACH_BAIL;
   (*budget)--;

   if (s.def->num_components == 1 && nir_def_is_phi(s.def)) {
      nir_phi_instr *p = nir_def_as_phi(s.def);
      if (!block_is_if_join(p->instr.block))
         return REACH_NO;

      bool saw_bail = false;
      nir_foreach_phi_src(src, p) {
         nir_scalar sub = nir_scalar_resolved(src->src.ssa, 0);
         enum reach_result r =
            scalar_reaches_target(sub, target, max_depth - 1, budget);
         if (r == REACH_YES)
            return REACH_YES;
         if (r == REACH_BAIL)
            saw_bail = true;
      }
      return saw_bail ? REACH_BAIL : REACH_NO;
   }

   if (!nir_scalar_is_alu(s))
      return REACH_NO;

   nir_op op = nir_scalar_alu_op(s);
   if (!accumulator_op_supported(op))
      return REACH_NO;

   unsigned num_inputs = nir_op_infos[op].num_inputs;
   assert(num_inputs <= 4);
   nir_scalar seen_srcs[4];
   unsigned num_seen = 0;
   bool saw_bail = false;

   for (unsigned i = 0; i < num_inputs; ++i) {
      nir_scalar sub = nir_scalar_chase_alu_src(s, i);
      bool dup = false;
      for (unsigned j = 0; j < num_seen; ++j) {
         if (nir_scalar_equal(seen_srcs[j], sub)) {
            dup = true;
            break;
         }
      }
      if (dup)
         continue;
      seen_srcs[num_seen++] = sub;

      enum reach_result r =
         scalar_reaches_target(sub, target, max_depth - 1, budget);
      if (r == REACH_YES)
         return REACH_YES;
      if (r == REACH_BAIL)
         saw_bail = true;
   }

   return saw_bail ? REACH_BAIL : REACH_NO;
}

static enum reach_result
check_reaches(nir_scalar s, nir_scalar target, unsigned max_depth)
{
   unsigned budget = AGX_ACC_REACH_BUDGET;
   return scalar_reaches_target(s, target, max_depth, &budget);
}

/* Given two arms (s0, s1) of an if-join or bcsel, determine whether one arm
 * is the unchanged previous accumulator state (skip arm) and the other is the
 * updated value (either deriving from the skip arm, or a non-phi direct latch).
 * Returns 0 if s0 is the skip arm, 1 if s1 is the skip arm, or -1 otherwise.
 */
static int
classify_skip_arms(nir_scalar s0, nir_scalar s1, nir_scalar phi_s,
                   unsigned rem_steps)
{
   if (nir_def_is_undef(s0.def) || nir_def_is_undef(s1.def) ||
       nir_scalar_equal(s0, s1))
      return -1;

   if (nir_scalar_equal(s0, phi_s))
      return 0;
   if (nir_scalar_equal(s1, phi_s))
      return 1;

   enum reach_result r0 = check_reaches(s0, phi_s, rem_steps * 2);
   enum reach_result r1 = check_reaches(s1, phi_s, rem_steps * 2);
   if (r0 == REACH_BAIL || r1 == REACH_BAIL)
      return -1;

   if (r0 == REACH_YES && r1 == REACH_NO)
      return 0;
   if (r1 == REACH_YES && r0 == REACH_NO)
      return 1;

   if (r0 == REACH_YES && r1 == REACH_YES) {
      enum reach_result u1_from_0 = check_reaches(s1, s0, rem_steps * 2);
      enum reach_result u0_from_1 = check_reaches(s0, s1, rem_steps * 2);
      if (u1_from_0 == REACH_YES && u0_from_1 == REACH_NO)
         return 0;
      if (u0_from_1 == REACH_YES && u1_from_0 == REACH_NO)
         return 1;
   }

   return -1;
}

static bool
match_accumulator(nir_phi_instr *phi, nir_block *preheader,
                  struct accumulator_key *key)
{
   if (phi->def.num_components != 1)
      return false;

   nir_def *init = NULL;
   nir_def *next = NULL;
   nir_foreach_phi_src(src, phi) {
      if (src->pred == preheader)
         init = src->src.ssa;
      else
         next = src->src.ssa;
   }

   if (!next || !init)
      return false;

   nir_scalar init_s = nir_scalar_resolved(init, 0);
   if (nir_def_is_undef(init_s.def))
      return false;

   memset(key, 0, offsetof(struct accumulator_key, steps));
   encode_operand(&key->initial, init_s, NULL, (nir_scalar){NULL, 0});
   key->bit_size = phi->def.bit_size;

   nir_scalar phi_s = nir_get_scalar(&phi->def, 0);
   nir_scalar cur = nir_scalar_resolved(next, 0);
   if (nir_scalar_equal(cur, phi_s))
      return false;

   nir_scalar active_skip = {NULL, 0};
   unsigned guard_step_idx = 0;

   while (key->num_steps < AGX_ACC_MAX_STEPS) {
      struct accumulator_step *step = &key->steps[key->num_steps];
      memset(step, 0, sizeof(*step));

      unsigned rem_steps = AGX_ACC_MAX_STEPS - key->num_steps;
      bool step_has_guard = false;

      if (!active_skip.def) {
         /* Optionally, one edge of an if-join carries the accumulator state
          * unchanged while the other updates (or latches) it.
          */
         if (cur.def->num_components == 1 && nir_def_is_phi(cur.def)) {
            nir_phi_instr *join = nir_def_as_phi(cur.def);
            if (join->instr.block == phi->instr.block ||
                !block_is_if_join(join->instr.block))
               return false;

            nir_block *preds[2] = {NULL, NULL};
            nir_scalar vals[2];
            unsigned idx = 0;
            nir_foreach_phi_src(src, join) {
               if (idx >= 2)
                  return false;
               preds[idx] = src->pred;
               vals[idx] = nir_scalar_resolved(src->src.ssa, 0);
               idx++;
            }
            if (idx != 2)
               return false;

            int skip_idx = classify_skip_arms(vals[0], vals[1], phi_s, rem_steps);
            if (skip_idx < 0)
               return false;

            step->join = join->instr.block;
            step->skip = preds[skip_idx];
            active_skip = vals[skip_idx];
            guard_step_idx = key->num_steps;
            step_has_guard = true;
            cur = vals[1 - skip_idx];
         }

         /* Optionally, a flattened bcsel carries the accumulator state
          * unchanged on one arm: bcsel(cond, updated, prev) or swapped.
          */
         if (nir_scalar_is_alu(cur) &&
             nir_scalar_alu_op(cur) == nir_op_bcsel) {
            nir_scalar s1 = nir_scalar_chase_alu_src(cur, 1);
            nir_scalar s2 = nir_scalar_chase_alu_src(cur, 2);
            int skip_idx = -1;

            if (active_skip.def) {
               if (nir_scalar_equal(s2, active_skip) &&
                   !nir_scalar_equal(s1, active_skip))
                  skip_idx = 1;
               else if (nir_scalar_equal(s1, active_skip) &&
                        !nir_scalar_equal(s2, active_skip))
                  skip_idx = 0;
            } else {
               skip_idx = classify_skip_arms(s1, s2, phi_s, rem_steps);
            }

            if (skip_idx >= 0) {
               bool on_true = (skip_idx == 1);
               nir_scalar skip_val = on_true ? s2 : s1;
               nir_scalar updated = on_true ? s1 : s2;
               nir_scalar cond = nir_scalar_chase_alu_src(cur, 0);

               while (cond.def->bit_size == 1 && nir_scalar_is_alu(cond) &&
                      nir_scalar_alu_op(cond) == nir_op_inot) {
                  cond = nir_scalar_chase_alu_src(cond, 0);
                  on_true = !on_true;
               }

               if (nir_def_is_undef(cond.def))
                  return false;

               step->select_mode = on_true ? 1 : 2;
               encode_operand(&step->select_cond, cond, phi, skip_val);
               active_skip = skip_val;
               guard_step_idx = key->num_steps;
               step_has_guard = true;
               cur = updated;
            }
         }
      }

      if (nir_def_is_undef(cur.def))
         return false;

      nir_scalar target = active_skip.def ? active_skip : phi_s;
      bool matched_alu = false;
      nir_scalar next_cur = {NULL, 0};

      if (nir_scalar_is_alu(cur) &&
          accumulator_op_supported(nir_scalar_alu_op(cur))) {
         nir_alu_instr *alu = nir_scalar_as_alu(cur);
         unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
         assert(num_inputs <= 4);

         nir_scalar srcs[4];
         for (unsigned i = 0; i < num_inputs; ++i) {
            srcs[i] = nir_scalar_chase_alu_src(cur, i);
            if (nir_def_is_undef(srcs[i].def))
               return false;
         }

         if (alu->op == nir_op_bcsel) {
            while (srcs[0].def->bit_size == 1 && nir_scalar_is_alu(srcs[0]) &&
                   nir_scalar_alu_op(srcs[0]) == nir_op_inot) {
               srcs[0] = nir_scalar_chase_alu_src(srcs[0], 0);
               nir_scalar tmp = srcs[1];
               srcs[1] = srcs[2];
               srcs[2] = tmp;
            }
            if (nir_def_is_undef(srcs[0].def))
               return false;
         }

         bool found_target_direct = false;
         nir_scalar cand_prev = {NULL, 0};
         bool ambiguous = false;
         unsigned inner_depth = rem_steps > 1 ? (rem_steps - 1) : 0;

         for (unsigned i = 0; i < num_inputs; ++i) {
            if (nir_scalar_equal(srcs[i], target)) {
               found_target_direct = true;
               continue;
            }
            if (inner_depth == 0)
               continue;

            enum reach_result r = check_reaches(srcs[i], target, inner_depth);
            if (r == REACH_BAIL)
               return false;
            if (r == REACH_YES) {
               if (!cand_prev.def) {
                  cand_prev = srcs[i];
               } else if (!nir_scalar_equal(cand_prev, srcs[i])) {
                  ambiguous = true;
                  break;
               }
            }
         }

         if (!ambiguous && (cand_prev.def || found_target_direct)) {
            next_cur = cand_prev.def ? cand_prev : target;

            for (unsigned i = 0; i < num_inputs; ++i)
               encode_operand(&step->src[i], srcs[i], phi, next_cur);

            step->op = alu->op;
            step->fp_math_ctrl = alu->fp_math_ctrl;
            step->no_signed_wrap = alu->no_signed_wrap;
            step->no_unsigned_wrap = alu->no_unsigned_wrap;

            if (alu->op == nir_op_iadd3) {
               sort_operands(&step->src[0], &step->src[1]);
               sort_operands(&step->src[1], &step->src[2]);
               sort_operands(&step->src[0], &step->src[1]);
            } else if ((nir_op_infos[alu->op].algebraic_properties &
                        NIR_OP_IS_2SRC_COMMUTATIVE) ||
                       alu->op == nir_op_imadshl_agx ||
                       alu->op == nir_op_imsubshl_agx) {
               sort_operands(&step->src[0], &step->src[1]);
            }

            matched_alu = true;
         }
      }

      if (!matched_alu) {
         /* Direct conditional latch: next = cond ? val : prev (join or bcsel). */
         if (!step_has_guard || !active_skip.def ||
             nir_scalar_equal(cur, active_skip) ||
             nir_scalar_equal(cur, phi_s))
            return false;

         step->op = nir_num_opcodes;
         encode_operand(&step->src[0], cur, phi, active_skip);
         next_cur = active_skip;
      }

      key->num_steps++;

      if (active_skip.def && nir_scalar_equal(next_cur, active_skip)) {
         key->steps[guard_step_idx].skip_span =
            (uint8_t)(key->num_steps - guard_step_idx);
         active_skip = (nir_scalar){NULL, 0};
      }

      if (nir_scalar_equal(next_cur, phi_s))
         return !active_skip.def;

      cur = next_cur;
   }

   return false;
}

static bool
merge_accumulators(nir_loop *loop)
{
   nir_block *header = nir_loop_first_block(loop);
   if (nir_block_num_preds(header) != 2)
      return false;

   /* Cannot merge fewer than two header phis; avoid scanning or allocating on
    * single-IV loops.
    */
   nir_instr *first_instr = nir_block_first_instr(header);
   if (!first_instr || first_instr->type != nir_instr_type_phi)
      return false;
   nir_instr *second_instr = nir_instr_next(first_instr);
   if (!second_instr || second_instr->type != nir_instr_type_phi)
      return false;

   bool progress = false;
   bool have_first = false;
   struct accumulator_key first_key;
   nir_def *first_def = NULL;
   struct hash_table *seen = NULL;
   nir_block *preheader = nir_loop_predecessor_block(loop);

   nir_foreach_phi_safe(phi, header) {
      struct accumulator_key key;
      if (!match_accumulator(phi, preheader, &key))
         continue;

      if (!have_first) {
         memcpy(&first_key, &key, accumulator_key_size(&key));
         first_def = &phi->def;
         have_first = true;
         continue;
      }

      if (!seen) {
         if (accumulator_key_equal(&first_key, &key)) {
            nir_def_rewrite_uses(&phi->def, first_def);
            nir_instr_remove(&phi->instr);
            progress = true;
            continue;
         }

         seen = _mesa_hash_table_create(NULL, accumulator_key_hash,
                                        accumulator_key_equal);
         size_t fsz = accumulator_key_size(&first_key);
         _mesa_hash_table_insert(seen, ralloc_memdup(seen, &first_key, fsz),
                                 first_def);
      }

      struct hash_entry *entry = _mesa_hash_table_search(seen, &key);
      if (entry) {
         nir_def_rewrite_uses(&phi->def, entry->data);
         nir_instr_remove(&phi->instr);
         progress = true;
      } else {
         size_t sz = accumulator_key_size(&key);
         _mesa_hash_table_insert(seen, ralloc_memdup(seen, &key, sz),
                                 &phi->def);
      }
   }

   if (seen)
      _mesa_hash_table_destroy(seen, NULL);

   return progress;
}

static bool
block_in_loop(const nir_block *blk, const nir_loop *loop)
{
   for (const nir_cf_node *n = blk->cf_node.parent; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }
   return false;
}

static bool
block_nearest_loop_is(const nir_block *blk, const nir_loop *loop)
{
   for (const nir_cf_node *n = blk->cf_node.parent; n; n = n->parent) {
      if (n->type == nir_cf_node_loop)
         return n == &loop->cf_node;
   }
   return false;
}

static bool
fp_sum_merge_allowed(const nir_shader *shader, unsigned bit_size)
{
   const unsigned mode = shader->info.float_controls_execution_mode;
   return !nir_is_rounding_mode_rtz(mode, bit_size) &&
          !nir_is_denorm_preserve(mode, bit_size) &&
          !nir_is_denorm_flush_to_zero(mode, bit_size);
}

static bool
instr_precedes_in_block(nir_instr *a, nir_instr *b)
{
   assert(a->block == b->block);
   if (a == b)
      return false;
   for (nir_instr *cur = nir_instr_next(a); cur; cur = nir_instr_next(cur)) {
      if (cur == b)
         return true;
   }
   return false;
}

/* Require that combining deltas at the latest update in the block does not
 * stretch live ranges across textures, memory operations, barriers, or a large
 * span of intervening instructions. */
static bool
pure_short_span_between(nir_instr *first, nir_instr *last)
{
   assert(first->block == last->block);
   unsigned steps = 0;
   for (nir_instr *cur = nir_instr_next(first); cur && cur != last;
        cur = nir_instr_next(cur)) {
      if (++steps > 32u)
         return false;
      if (cur->type != nir_instr_type_alu &&
          cur->type != nir_instr_type_load_const &&
          cur->type != nir_instr_type_undef)
         return false;
   }
   return true;
}

static bool
is_matching_sum_alu(const nir_instr *instr, nir_op op, unsigned bit_size)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   const nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != op || alu->def.num_components != 1 ||
       alu->def.bit_size != bit_size)
      return false;
   if (op == nir_op_fadd && alu->fp_math_ctrl != nir_fp_fast_math)
      return false;
   return true;
}

static nir_def *
build_sum_op(nir_builder *b, nir_op op, nir_def *x, nir_def *y)
{
   if (op == nir_op_fadd) {
      nir_def *res = nir_fadd(b, x, y);
      if (nir_def_instr(res)->type == nir_instr_type_alu)
         nir_def_as_alu(res)->fp_math_ctrl = nir_fp_fast_math;
      return res;
   }
   nir_def *res = nir_iadd(b, x, y);
   if (nir_def_instr(res)->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_def_as_alu(res);
      alu->no_signed_wrap = false;
      alu->no_unsigned_wrap = false;
   }
   return res;
}

static nir_def *
build_balanced_sum(nir_builder *b, nir_op op, nir_def **vals, unsigned count)
{
   assert(count >= 1);
   if (count == 1)
      return vals[0];
   nir_def *tmp[64];
   assert(count <= ARRAY_SIZE(tmp));
   for (unsigned i = 0; i < count; ++i)
      tmp[i] = vals[i];
   while (count > 1) {
      unsigned out = 0;
      for (unsigned i = 0; i + 1 < count; i += 2)
         tmp[out++] = build_sum_op(b, op, tmp[i], tmp[i + 1]);
      if (count & 1)
         tmp[out++] = tmp[count - 1];
      count = out;
   }
   return tmp[0];
}

struct sum_acc_cand {
   nir_phi_instr *phi;
   nir_alu_instr *upd;
   nir_alu_instr *root;
   nir_block *upd_blk;
   nir_block *sum_blk;
   nir_def *init;
   nir_scalar delta;
   nir_op op;
   uint8_t bit_size;
   bool used;
};

static bool
collect_sum_tree_leaves(nir_alu_instr *node, nir_block *sum_blk, nir_op op,
                        unsigned bit_size, nir_def *const *group_phis,
                        unsigned group_len, unsigned *matched_mask,
                        nir_def **other_leaves, unsigned *num_other,
                        unsigned max_other, nir_instr **dead_nodes,
                        unsigned *num_dead, unsigned max_dead)
{
   if (*num_dead >= max_dead)
      return false;
   dead_nodes[(*num_dead)++] = &node->instr;

   for (unsigned s = 0; s < 2; ++s) {
      nir_scalar sc = nir_get_scalar(node->src[s].src.ssa, node->src[s].swizzle[0]);
      nir_def *d = sc.def;

      bool is_group = false;
      if (d->num_components == 1) {
         for (unsigned g = 0; g < group_len; ++g) {
            if (d == group_phis[g]) {
               if (*matched_mask & (1u << g))
                  return false;
               *matched_mask |= (1u << g);
               is_group = true;
               break;
            }
         }
      }
      if (is_group)
         continue;

      nir_instr *di = nir_def_instr(d);
      if (d->num_components == 1 && di->block == sum_blk &&
          list_is_singular(&d->uses) &&
          is_matching_sum_alu(di, op, bit_size)) {
         if (!collect_sum_tree_leaves(nir_instr_as_alu(di), sum_blk, op,
                                      bit_size, group_phis, group_len,
                                      matched_mask, other_leaves, num_other,
                                      max_other, dead_nodes, num_dead,
                                      max_dead))
            return false;
      } else {
         if (d->num_components != 1 || *num_other >= max_other)
            return false;
         other_leaves[(*num_other)++] = d;
      }
   }
   return true;
}

static bool
def_is_additive_zero(nir_def *def, nir_op op)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   if (!nir_scalar_is_const(s))
      return false;
   if (op == nir_op_iadd)
      return nir_scalar_as_uint(s) == 0;
   /* +0.0f / +0.0h has all-zero bit pattern. */
   return nir_scalar_as_uint(s) == 0;
}

/*
 * Merge distinct loop-carried additive accumulators (`fadd` under fast-math or
 * exact modular `iadd`) whose only post-loop consumption is a shared sum tree:
 *
 *   a = init_a; b = init_b;
 *   for (...) { a += da; b += db; }
 *   sum = a + b;
 * ->
 *   ab = init_a + init_b;
 *   for (...) { ab += (da + db); }
 *   sum = ab;
 *
 * Summing the deltas independently before adding into the single accumulator
 * keeps the loop-carried dependency chain at one op per iteration and the
 * in-loop ALU count unchanged, while cutting live-across-loop register
 * pressure by (k - 1) full accumulators and removing (k - 1) post-loop adds.
 */
static bool
merge_summed_accumulators(nir_shader *shader, nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   nir_block *hdr = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   nir_block *exit_blk = nir_loop_successor_block(loop);
   if (nir_block_num_preds(hdr) != 2 ||
       nir_block_is_unreachable(pre) || nir_block_ends_in_jump(pre) ||
       nir_block_is_unreachable(latch) || nir_block_ends_in_jump(latch) ||
       nir_block_is_unreachable(exit_blk))
      return false;

   nir_instr *first_instr = nir_block_first_instr(hdr);
   if (!first_instr || first_instr->type != nir_instr_type_phi)
      return false;
   nir_instr *second_instr = nir_instr_next(first_instr);
   if (!second_instr || second_instr->type != nir_instr_type_phi)
      return false;

   struct sum_acc_cand cands[64];
   unsigned ncands = 0;

   nir_foreach_phi(phi, hdr) {
      if (ncands >= ARRAY_SIZE(cands))
         break;
      const unsigned bit_size = phi->def.bit_size;
      if (phi->def.num_components != 1 || (bit_size != 16 && bit_size != 32))
         continue;

      nir_phi_src *ps_pre = nir_phi_get_src_from_block(phi, pre);
      nir_phi_src *ps_latch = nir_phi_get_src_from_block(phi, latch);
      if (!ps_pre || !ps_latch)
         continue;

      nir_def *upd_def = ps_latch->src.ssa;
      if (!list_is_singular(&upd_def->uses))
         continue;

      nir_instr *upd_instr = nir_def_instr(upd_def);
      if (upd_instr->type != nir_instr_type_alu ||
          !block_nearest_loop_is(upd_instr->block, loop) ||
          !nir_block_dominates(upd_instr->block, latch))
         continue;

      nir_alu_instr *upd = nir_instr_as_alu(upd_instr);
      if (upd->def.num_components != 1 || upd->def.bit_size != bit_size)
         continue;

      const nir_op op = upd->op;
      if (op == nir_op_fadd) {
         if (upd->fp_math_ctrl != nir_fp_fast_math ||
             !fp_sum_merge_allowed(shader, bit_size))
            continue;
         nir_scalar init_s = nir_scalar_chase_movs(nir_get_scalar(ps_pre->src.ssa, 0));
         if (nir_scalar_is_const(init_s) && !isfinite(nir_scalar_as_float(init_s)))
            continue;
      } else if (op != nir_op_iadd) {
         continue;
      }

      nir_scalar s0 = nir_get_scalar(upd->src[0].src.ssa, upd->src[0].swizzle[0]);
      nir_scalar s1 = nir_get_scalar(upd->src[1].src.ssa, upd->src[1].swizzle[0]);
      nir_scalar delta;
      if (s0.def == &phi->def && s1.def != &phi->def)
         delta = s1;
      else if (s1.def == &phi->def && s0.def != &phi->def)
         delta = s0;
      else
         continue;

      /* Require exactly 2 uses of phi: `upd` inside loop and 1 matching sum
       * ALU outside the loop (dominated by exit_blk). */
      nir_alu_instr *out_alu = NULL;
      unsigned in_uses = 0, out_uses = 0;
      bool uses_ok = true;
      nir_foreach_use_including_if(src, &phi->def) {
         if (nir_src_is_if(src)) {
            uses_ok = false;
            break;
         }
         nir_instr *u = nir_src_use_instr(src);
         if (block_in_loop(u->block, loop)) {
            if (u != upd_instr || ++in_uses > 1) {
               uses_ok = false;
               break;
            }
         } else {
            if (++out_uses > 1 || !nir_block_dominates(exit_blk, u->block) ||
                !is_matching_sum_alu(u, op, bit_size)) {
               uses_ok = false;
               break;
            }
            out_alu = nir_instr_as_alu(u);
         }
      }
      if (!uses_ok || in_uses != 1 || out_uses != 1 || !out_alu)
         continue;

      /* Walk up single-use matching sum nodes in out_alu->instr.block to the
       * root of this post-loop sum tree. */
      nir_block *sum_blk = out_alu->instr.block;
      nir_alu_instr *root = out_alu;
      while (list_is_singular(&root->def.uses)) {
         nir_src *us = list_first_entry(&root->def.uses, nir_src, use_link);
         if (nir_src_is_if(us))
            break;
         nir_instr *ui = nir_src_use_instr(us);
         if (ui->block != sum_blk || !is_matching_sum_alu(ui, op, bit_size))
            break;
         root = nir_instr_as_alu(ui);
      }

      cands[ncands++] = (struct sum_acc_cand){
         .phi = phi,
         .upd = upd,
         .root = root,
         .upd_blk = upd_instr->block,
         .sum_blk = sum_blk,
         .init = ps_pre->src.ssa,
         .delta = delta,
         .op = op,
         .bit_size = (uint8_t)bit_size,
         .used = false,
      };
   }

   if (ncands < 2)
      return false;

   bool progress = false;

   for (unsigned i = 0; i < ncands; ++i) {
      if (cands[i].used)
         continue;

      unsigned grp[32];
      unsigned ngrp = 0;
      for (unsigned j = i; j < ncands && ngrp < ARRAY_SIZE(grp); ++j) {
         if (cands[j].used)
            continue;
         if (cands[j].root == cands[i].root &&
             cands[j].upd_blk == cands[i].upd_blk &&
             cands[j].op == cands[i].op &&
             cands[j].bit_size == cands[i].bit_size) {
            grp[ngrp++] = j;
         }
      }
      if (ngrp < 2)
         continue;

      /* Sort group members in program order of their in-loop updates. */
      for (unsigned a = 1; a < ngrp; ++a) {
         unsigned key = grp[a];
         unsigned b = a;
         while (b > 0 && instr_precedes_in_block(&cands[key].upd->instr,
                                                 &cands[grp[b - 1]].upd->instr)) {
            grp[b] = grp[b - 1];
            b--;
         }
         grp[b] = key;
      }

      /* Partition into contiguous clusters with no mem/tex/long gaps between
       * updates, merging any cluster of size >= 2. */
      unsigned start = 0;
      while (start < ngrp) {
         unsigned end = start + 1;
         while (end < ngrp &&
                pure_short_span_between(&cands[grp[start]].upd->instr,
                                        &cands[grp[end]].upd->instr)) {
            end++;
         }
         const unsigned clen = end - start;
         if (clen < 2) {
            start = end;
            continue;
         }

         nir_def *group_phis[32];
         for (unsigned k = 0; k < clen; ++k)
            group_phis[k] = &cands[grp[start + k]].phi->def;

         nir_alu_instr *root = cands[grp[start]].root;
         nir_block *sum_blk = cands[grp[start]].sum_blk;
         const nir_op op = cands[grp[start]].op;
         const unsigned bit_size = cands[grp[start]].bit_size;

         unsigned matched_mask = 0;
         nir_def *other_leaves[64];
         unsigned num_other = 0;
         nir_instr *dead_nodes[96];
         unsigned num_dead = 0;
         if (!collect_sum_tree_leaves(root, sum_blk, op, bit_size, group_phis,
                                      clen, &matched_mask, other_leaves,
                                      &num_other, ARRAY_SIZE(other_leaves),
                                      dead_nodes, &num_dead,
                                      ARRAY_SIZE(dead_nodes)) ||
             matched_mask != ((1u << clen) - 1u)) {
            start = end;
            continue;
         }

         /* Mark used before rewriting. */
         for (unsigned k = 0; k < clen; ++k)
            cands[grp[start + k]].used = true;

         struct sum_acc_cand *keep = &cands[grp[start]];
         struct sum_acc_cand *last = &cands[grp[end - 1]];

         /* 1. Combine preheader initializers. */
         nir_builder b_pre = nir_builder_at(nir_after_block_before_jump(pre));
         nir_def *nonzero_inits[32];
         unsigned n_nz = 0;
         for (unsigned k = 0; k < clen; ++k) {
            nir_def *ini = cands[grp[start + k]].init;
            if (!def_is_additive_zero(ini, op))
               nonzero_inits[n_nz++] = ini;
         }
         nir_def *init_sum =
            n_nz == 0 ? keep->init
                      : build_balanced_sum(&b_pre, op, nonzero_inits, n_nz);
         nir_phi_src *keep_pre = nir_phi_get_src_from_block(keep->phi, pre);
         nir_src_rewrite(&keep_pre->src, init_sum);

         /* 2. Sum deltas independently before adding once into keep->phi. */
         nir_builder b_upd = nir_builder_at(nir_before_instr(&last->upd->instr));
         nir_def *deltas[32];
         for (unsigned k = 0; k < clen; ++k) {
            nir_scalar ds = cands[grp[start + k]].delta;
            deltas[k] = ds.def->num_components == 1
                           ? ds.def
                           : nir_channel(&b_upd, ds.def, ds.comp);
         }
         nir_def *delta_sum = build_balanced_sum(&b_upd, op, deltas, clen);
         nir_def *merged_next =
            build_sum_op(&b_upd, op, &keep->phi->def, delta_sum);
         nir_phi_src *keep_latch = nir_phi_get_src_from_block(keep->phi, latch);
         nir_src_rewrite(&keep_latch->src, merged_next);

         /* 3. Replace post-loop sum tree with keep->phi (+ other_leaves). */
         nir_builder b_sum = nir_builder_at(nir_before_instr(&root->instr));
         nir_def *sum_terms[65];
         unsigned n_terms = 0;
         sum_terms[n_terms++] = &keep->phi->def;
         for (unsigned k = 0; k < num_other; ++k)
            sum_terms[n_terms++] = other_leaves[k];
         nir_def *new_root = build_balanced_sum(&b_sum, op, sum_terms, n_terms);
         nir_def_rewrite_uses(&root->def, new_root);

         /* 4. Remove dead post-loop sum nodes top-down, then old updates and
          *    merged phis so NIR remains immediately valid without DCE. */
         for (unsigned d = 0; d < num_dead; ++d)
            nir_instr_remove(dead_nodes[d]);
         for (unsigned k = 0; k < clen; ++k)
            nir_instr_remove(&cands[grp[start + k]].upd->instr);
         for (unsigned k = 1; k < clen; ++k)
            nir_instr_remove(&cands[grp[start + k]].phi->instr);

         progress = true;
         /* Only rewrite one cluster per root per pass iteration so root
          * remains valid for any remaining clusters on the next iteration. */
         break;
      }
   }

   return progress;
}

bool
agx_nir_opt_loop_accumulators(nir_shader *shader)
{
   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      bool changed = false;
      unsigned iter = 0;
      bool iter_changed;
      do {
         iter_changed = false;
         nir_foreach_loop(loop, impl)
            iter_changed |= merge_accumulators(loop);
         changed |= iter_changed;
      } while (iter_changed && ++iter < 8);

      /* Also check for distinct additive accumulators summed after the loop. */
      bool has_multi_phi_loop = false;
      nir_foreach_loop(loop, impl) {
         nir_block *hdr = nir_loop_first_block(loop);
         nir_instr *i0 = nir_block_first_instr(hdr);
         if (i0 && i0->type == nir_instr_type_phi) {
            nir_instr *i1 = nir_instr_next(i0);
            if (i1 && i1->type == nir_instr_type_phi) {
               has_multi_phi_loop = true;
               break;
            }
         }
      }
      if (has_multi_phi_loop) {
         nir_metadata_require(impl, nir_metadata_dominance);
         unsigned sum_iter = 0;
         bool sum_changed;
         do {
            sum_changed = false;
            nir_foreach_loop(loop, impl)
               sum_changed |= merge_summed_accumulators(shader, loop);
            changed |= sum_changed;
         } while (sum_changed && ++sum_iter < 4);
      }

      progress |= nir_progress(changed, impl, nir_metadata_control_flow);
   }

   return progress;
}
