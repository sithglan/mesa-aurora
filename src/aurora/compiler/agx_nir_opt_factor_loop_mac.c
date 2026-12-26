/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "agx_nir.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"

/*
 * Loop-invariant additive splitting and integer multiply-accumulate (MAC)
 * reduction factoring for inner loops:
 *
 * 1. Additive invariant splitting:
 *    Flattens single-use in-loop 32-bit `iadd` / `imadshl_agx(..., 0)` trees
 *    into loop-invariant and loop-variant summands, hoisting the combined
 *    invariant sum to the loop preheader so loop-invariant address terms like
 *    `(y * stride + border + x) + v * stride + u` collapse to a single
 *    in-loop `iadd(row_base, u)`.
 *
 * 2. Loop-invariant MAC & shift reduction factoring (16- and 32-bit):
 *    In a single-body top-tested loop, rewrites
 *
 *      acc = acc0;
 *      for (...) { acc +/-= inv * val; }   (or `acc +/-= val << k`)
 *
 *    into
 *
 *      sum = 0;                            (or reuses a companion sum +/-= val)
 *      for (...) { sum += val; }
 *      acc = acc0 +/- inv * delta_sum;     (or `acc0 +/- (delta_sum << k)`)
 *
 *    In modular two's-complement integer arithmetic (mod 2^B), multiplication
 *    and constant/invariant left shifts distribute over addition and
 *    subtraction exactly regardless of signedness or wraparound.
 *
 * 3. Linear-IV MAC strength reduction (when a companion `sum +/-= val` exists):
 *    For a loop-invariant-stepped induction variable `iv` (`iv_next = iv +/- step`)
 *    in the same single-body top-tested loop (16- or 32-bit), rewrites
 *
 *      m = m0;
 *      for (iv = iv0; cond(iv); iv += step) { m +/-= iv * val; sum +/-= val; }
 *
 *    using the exact modular Abel prefix-sum identity:
 *      w_0 = 0, s_0 = sum_0;
 *      w_{i+1} = w_i + s_i, s_{i+1} = s_i + sigma * val_i;  (sigma in {+1, -1})
 *      sum_{i=0}^{N-1} (iv0 + i * step) * val_i
 *        == (iv_exit - step) * delta_N - step * w_delta_N   (mod 2^B)
 *
 *    where delta_N = sigma * (s_N - sum_0), and w_delta_N = sigma * w_N when
 *    sum_0 == 0 (valid for any loop-invariant `step`), or
 *    w_delta_N = sigma * (w_N - N * sum_0) when step == +/-1 (where N is exact
 *    mod 2^B from iv_exit - iv_0). Multiple linear-IV MACs over the same
 *    companion `sum_phi` share a single prefix accumulator `w_phi`.
 *
 *    This eliminates the per-iteration multiply on `m` and replaces it with
 *    `w += s` scheduled at the top of the loop body with zero dependency on
 *    `val` (hiding memory load latency). Exact for all N >= 0, including N = 0
 *    (where delta_0 = w_delta_0 = 0).
 */

#define MAX_ADD_TERMS 16u

static bool
def_dominates_block(nir_def *def, nir_block *blk)
{
   return nir_block_dominates(nir_def_block(def), blk);
}

static bool
expr_is_pure_loop_inv(nir_def *def, nir_block *pre, struct hash_table *memo)
{
   if (def_dominates_block(def, pre))
      return true;

   struct hash_entry *he = _mesa_hash_table_search(memo, def);
   if (he)
      return he->data != NULL;

   nir_instr *instr = nir_def_instr(def);
   bool ok = false;

   switch (instr->type) {
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      ok = true;
      break;

   case nir_instr_type_intrinsic: {
      nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
      ok = intr->intrinsic == nir_intrinsic_load_preamble;
      break;
   }

   case nir_instr_type_alu: {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      if (alu->def.num_components != 1)
         break;
      switch (alu->op) {
      case nir_op_iadd:
      case nir_op_isub:
      case nir_op_imul:
      case nir_op_ineg:
      case nir_op_ishl:
      case nir_op_ushr:
      case nir_op_ishr:
      case nir_op_iand:
      case nir_op_ior:
      case nir_op_ixor:
      case nir_op_imadshl_agx:
      case nir_op_imsubshl_agx:
      case nir_op_mov:
      case nir_op_u2u32:
      case nir_op_i2i32:
         ok = true;
         break;
      default:
         ok = false;
         break;
      }
      if (ok) {
         unsigned nsrc = nir_op_infos[alu->op].num_inputs;
         for (unsigned i = 0; i < nsrc; i++) {
            if (!expr_is_pure_loop_inv(alu->src[i].src.ssa, pre, memo)) {
               ok = false;
               break;
            }
         }
      }
      break;
   }

   default:
      ok = false;
      break;
   }

   _mesa_hash_table_insert(memo, def, ok ? (void *)1 : NULL);
   return ok;
}

static nir_def *
materialize_inv_in_pre(nir_builder *b_pre, nir_def *def, nir_block *pre,
                       struct hash_table *remap)
{
   if (def_dominates_block(def, pre))
      return def;

   struct hash_entry *he = _mesa_hash_table_search(remap, def);
   if (he)
      return he->data;

   nir_instr *instr = nir_def_instr(def);
   nir_def *out = NULL;

   if (instr->type == nir_instr_type_load_const) {
      nir_instr *clone = nir_instr_clone(b_pre->shader, instr);
      nir_builder_instr_insert(b_pre, clone);
      out = nir_instr_def(clone);
   } else if (instr->type == nir_instr_type_undef) {
      nir_instr *clone = nir_instr_clone(b_pre->shader, instr);
      nir_builder_instr_insert(b_pre, clone);
      out = nir_instr_def(clone);
   } else if (instr->type == nir_instr_type_intrinsic) {
      nir_instr *clone = nir_instr_clone(b_pre->shader, instr);
      nir_builder_instr_insert(b_pre, clone);
      out = nir_instr_def(clone);
   } else if (instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      nir_def *srcs[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < nsrc; i++) {
         nir_def *base =
            materialize_inv_in_pre(b_pre, alu->src[i].src.ssa, pre, remap);
         unsigned comps = nir_ssa_alu_instr_src_components(alu, i);
         if (comps == 1) {
            srcs[i] = nir_channel(b_pre, base, alu->src[i].swizzle[0]);
         } else {
            srcs[i] = base;
         }
      }
      out = nir_build_alu_src_arr(b_pre, alu->op, srcs);
   } else {
      UNREACHABLE("unexpected invariant instr");
   }

   _mesa_hash_table_insert(remap, def, out);
   return out;
}

static bool
is_scalar_iadd32_or_imad0(const nir_instr *instr, nir_alu_instr **out_alu)
{
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.num_components != 1 || alu->def.bit_size != 32)
      return false;
   if (alu->op == nir_op_iadd) {
      *out_alu = alu;
      return true;
   }
   if (alu->op == nir_op_imadshl_agx &&
       nir_src_is_const(alu->src[3].src) &&
       nir_src_comp_as_uint(alu->src[3].src, alu->src[3].swizzle[0]) == 0) {
      *out_alu = alu;
      return true;
   }
   return false;
}

struct add_term {
   bool is_prod;
   nir_def *a;
   uint8_t swiz_a;
   nir_def *b;
   uint8_t swiz_b;
   bool is_inv;
   bool is_compound_in_loop;
};

static bool
collect_add_terms(nir_def *def, uint8_t swiz, nir_block *blk, nir_block *pre,
                  struct util_dynarray *terms, bool is_root)
{
   if (util_dynarray_num_elements(terms, struct add_term) >= MAX_ADD_TERMS)
      return false;

   nir_instr *instr = nir_def_instr(def);
   nir_alu_instr *alu = NULL;

   if (swiz == 0 && !def_dominates_block(def, pre) &&
       instr->block == blk &&
       (is_root || list_is_singular(&def->uses)) &&
       is_scalar_iadd32_or_imad0(instr, &alu)) {
      if (alu->op == nir_op_iadd) {
         /* nir_opt_reassociate() builds root = iadd(last, ((t0 + t1) + ...)),
          * placing the final operand in src[0] and the left-leaning interior
          * chain in src[1]. Visit the interior chain before the leaf so variant
          * terms keep their canonical order and a subsequent
          * nir_opt_reassociate_loop() (as in the preoptimized PSO fast path) is
          * a fixed point. */
         nir_alu_instr *s0_alu = NULL, *s1_alu = NULL;
         const bool s0_inner =
            alu->src[0].swizzle[0] == 0 &&
            !def_dominates_block(alu->src[0].src.ssa, pre) &&
            nir_def_instr(alu->src[0].src.ssa)->block == blk &&
            list_is_singular(&alu->src[0].src.ssa->uses) &&
            is_scalar_iadd32_or_imad0(nir_def_instr(alu->src[0].src.ssa),
                                      &s0_alu);
         const bool s1_inner =
            alu->src[1].swizzle[0] == 0 &&
            !def_dominates_block(alu->src[1].src.ssa, pre) &&
            nir_def_instr(alu->src[1].src.ssa)->block == blk &&
            list_is_singular(&alu->src[1].src.ssa->uses) &&
            is_scalar_iadd32_or_imad0(nir_def_instr(alu->src[1].src.ssa),
                                      &s1_alu);
         const unsigned first = (!s0_inner && s1_inner) ? 1 : 0;
         const unsigned second = 1 - first;
         return collect_add_terms(alu->src[first].src.ssa,
                                  alu->src[first].swizzle[0],
                                  blk, pre, terms, false) &&
                collect_add_terms(alu->src[second].src.ssa,
                                  alu->src[second].swizzle[0],
                                  blk, pre, terms, false);
      } else {
         /* imadshl_agx(a, b, c, 0) == (a * b) + c */
         if (util_dynarray_num_elements(terms, struct add_term) + 1 >= MAX_ADD_TERMS)
            return false;
         struct add_term prod = {
            .is_prod = true,
            .a = alu->src[0].src.ssa,
            .swiz_a = alu->src[0].swizzle[0],
            .b = alu->src[1].src.ssa,
            .swiz_b = alu->src[1].swizzle[0],
            .is_compound_in_loop = true,
         };
         util_dynarray_append(terms, prod);
         return collect_add_terms(alu->src[2].src.ssa, alu->src[2].swizzle[0],
                                  blk, pre, terms, false);
      }
   }

   struct add_term t = {
      .is_prod = false,
      .a = def,
      .swiz_a = swiz,
      .is_compound_in_loop =
         !def_dominates_block(def, pre) && instr->type == nir_instr_type_alu,
   };
   util_dynarray_append(terms, t);
   return true;
}

static bool
hoist_loop_invariant_iadd_terms(nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   if (nir_block_ends_in_jump(pre) || nir_block_is_unreachable(pre))
      return false;
   void *mem_ctx = NULL;
   struct hash_table *inv_memo = NULL;
   struct hash_table *remap = NULL;
   struct add_term terms_stack[MAX_ADD_TERMS];
   struct util_dynarray terms;
   util_dynarray_init_from_stack(&terms, terms_stack, sizeof(terms_stack));
   bool progress = false;

   nir_builder b_pre = nir_builder_at(nir_before_cf_node(&loop->cf_node));

   nir_foreach_block_in_cf_node(blk, &loop->cf_node) {
      /* Only rewrite in reachable blocks that directly belong to this loop
       * (inner loops were already processed bottom-up). */
      if (blk->cf_node.parent != &loop->cf_node ||
          nir_block_is_unreachable(blk))
         continue;

      nir_foreach_instr_safe(instr, blk) {
         nir_alu_instr *root = NULL;
         if (!is_scalar_iadd32_or_imad0(instr, &root))
            continue;

         /* Skip non-root nodes whose sole use is another additive op in `blk`. */
         if (list_is_singular(&root->def.uses)) {
            nir_src *only = list_first_entry(&root->def.uses, nir_src, use_link);
            if (!nir_src_is_if(only)) {
               nir_instr *u = nir_src_use_instr(only);
               nir_alu_instr *ualu = NULL;
               if (u->block == blk && is_scalar_iadd32_or_imad0(u, &ualu)) {
                  if (ualu->op == nir_op_iadd ||
                      only == &ualu->src[2].src)
                     continue;
               }
            }
         }

         util_dynarray_clear(&terms);
         if (!collect_add_terms(&root->def, 0, blk, pre, &terms, true))
            continue;

         unsigned n = util_dynarray_num_elements(&terms, struct add_term);
         if (n < 3)
            continue;

         if (!mem_ctx) {
            mem_ctx = ralloc_context(NULL);
            inv_memo = _mesa_pointer_hash_table_create(mem_ctx);
         }

         unsigned inv_count = 0, var_count = 0;
         bool has_compound_inv = false;
         struct add_term *arr = terms.data;
         for (unsigned i = 0; i < n; i++) {
            if (arr[i].is_prod) {
               arr[i].is_inv =
                  expr_is_pure_loop_inv(arr[i].a, pre, inv_memo) &&
                  expr_is_pure_loop_inv(arr[i].b, pre, inv_memo);
            } else {
               arr[i].is_inv =
                  expr_is_pure_loop_inv(arr[i].a, pre, inv_memo);
            }
            if (arr[i].is_inv) {
               inv_count++;
               if (arr[i].is_compound_in_loop)
                  has_compound_inv = true;
            } else {
               var_count++;
            }
         }

         /* Profitable when we collapse >=2 loop-invariant summands into one
          * preheader value (or hoist an in-loop invariant product) while at
          * least one variant summand remains in the loop. */
         if (var_count == 0 || (inv_count < 2 && !has_compound_inv))
            continue;

         /* Materialize invariant sum in loop preheader. */
         if (!remap)
            remap = _mesa_pointer_hash_table_create(mem_ctx);
         nir_def *inv_sum = NULL;
         for (unsigned i = 0; i < n; i++) {
            if (!arr[i].is_inv)
               continue;
            nir_def *val;
            if (arr[i].is_prod) {
               nir_def *ma =
                  materialize_inv_in_pre(&b_pre, arr[i].a, pre, remap);
               nir_def *mb =
                  materialize_inv_in_pre(&b_pre, arr[i].b, pre, remap);
               val = nir_imul(&b_pre, nir_channel(&b_pre, ma, arr[i].swiz_a),
                              nir_channel(&b_pre, mb, arr[i].swiz_b));
            } else {
               nir_def *ma =
                  materialize_inv_in_pre(&b_pre, arr[i].a, pre, remap);
               val = nir_channel(&b_pre, ma, arr[i].swiz_a);
            }
            inv_sum = inv_sum ? nir_iadd(&b_pre, inv_sum, val) : val;
         }

         /* Rebuild variant terms + inv_sum at the root instruction, matching
          * nir_opt_reassociate()'s canonical shape iadd(last_var, ((inv + v0) + ...))
          * so re-running nir_opt_reassociate_loop() stays bit-identical. */
         nir_builder b = nir_builder_at(nir_before_instr(&root->instr));
         nir_def *cur = inv_sum;
         unsigned remaining_vars = var_count;
         for (unsigned i = 0; i < n; i++) {
            if (arr[i].is_inv)
               continue;
            nir_def *val;
            if (arr[i].is_prod) {
               val = nir_imul(&b, nir_channel(&b, arr[i].a, arr[i].swiz_a),
                              nir_channel(&b, arr[i].b, arr[i].swiz_b));
            } else {
               val = nir_channel(&b, arr[i].a, arr[i].swiz_a);
            }
            remaining_vars--;
            if (remaining_vars == 0)
               cur = nir_iadd(&b, val, cur);
            else
               cur = nir_iadd(&b, cur, val);
         }

         nir_def_replace(&root->def, cur);
         progress = true;
      }
   }

   util_dynarray_fini(&terms);
   if (mem_ctx)
      ralloc_free(mem_ctx);
   return progress;
}

static bool
block_in_loop(nir_block *blk, nir_loop *loop)
{
   for (nir_cf_node *n = blk->cf_node.parent; n; n = n->parent) {
      if (n == &loop->cf_node)
         return true;
   }
   return false;
}

static bool
block_has_pred(nir_block *blk, nir_block *pred)
{
   util_dynarray_foreach(&blk->predecessors, nir_block *, p) {
      if (*p == pred)
         return true;
   }
   return false;
}

/* Dominance-free structural check for a canonical single-body top-tested loop:
 *   header -> if (exit) { break } else { empty } -> straight_line_body
 * with a single exit block. */
static bool
match_simple_top_tested_loop_structural(nir_loop *loop, nir_block **out_hdr,
                                        nir_block **out_body,
                                        nir_block **out_exit)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   struct exec_node *n0 = exec_list_get_head_raw(&loop->body);
   if (exec_node_is_tail_sentinel(n0))
      return false;
   struct exec_node *n1 = n0->next;
   if (exec_node_is_tail_sentinel(n1))
      return false;
   struct exec_node *n2 = n1->next;
   if (exec_node_is_tail_sentinel(n2) || !exec_node_is_tail_sentinel(n2->next))
      return false;

   nir_cf_node *c0 = exec_node_data(nir_cf_node, n0, node);
   nir_cf_node *c1 = exec_node_data(nir_cf_node, n1, node);
   nir_cf_node *c2 = exec_node_data(nir_cf_node, n2, node);

   if (c0->type != nir_cf_node_block || c1->type != nir_cf_node_if ||
       c2->type != nir_cf_node_block)
      return false;

   nir_block *hdr = nir_cf_node_as_block(c0);
   nir_if *brk_if = nir_cf_node_as_if(c1);
   nir_block *body = nir_cf_node_as_block(c2);

   if (nir_block_ends_in_jump(hdr) || nir_block_ends_in_jump(body))
      return false;

   /* Both arms of brk_if must be single blocks; one ends in break (with no
    * other instructions) and the other is completely empty. */
   nir_cf_node *t0 = exec_node_data(nir_cf_node, exec_list_get_head(&brk_if->then_list), node);
   nir_cf_node *t_last = exec_node_data(nir_cf_node, exec_list_get_tail(&brk_if->then_list), node);
   nir_cf_node *e0 = exec_node_data(nir_cf_node, exec_list_get_head(&brk_if->else_list), node);
   nir_cf_node *e_last = exec_node_data(nir_cf_node, exec_list_get_tail(&brk_if->else_list), node);
   if (t0 != t_last || e0 != e_last ||
       t0->type != nir_cf_node_block || e0->type != nir_cf_node_block)
      return false;

   nir_block *tb = nir_cf_node_as_block(t0);
   nir_block *eb = nir_cf_node_as_block(e0);

   nir_block *brk_blk = NULL;
   nir_block *cont_blk = NULL;
   if (nir_block_ends_in_break(tb) && exec_list_is_empty(&eb->instr_list)) {
      brk_blk = tb;
      cont_blk = eb;
   } else if (nir_block_ends_in_break(eb) && exec_list_is_empty(&tb->instr_list)) {
      brk_blk = eb;
      cont_blk = tb;
   } else {
      return false;
   }
   (void)cont_blk;

   /* Break block must contain only the break jump itself. */
   if (exec_list_get_head(&brk_blk->instr_list) !=
       exec_list_get_tail(&brk_blk->instr_list))
      return false;

   nir_block *exit_blk = nir_loop_successor_block(loop);
   if (util_dynarray_num_elements(&exit_blk->predecessors, nir_block *) != 1 ||
       !block_has_pred(exit_blk, brk_blk))
      return false;

   /* Header must have exactly 2 predecessors: non-jumping preheader and body. */
   nir_block *pre = nir_loop_predecessor_block(loop);
   if (nir_block_ends_in_jump(pre) ||
       util_dynarray_num_elements(&hdr->predecessors, nir_block *) != 2 ||
       !block_has_pred(hdr, pre) || !block_has_pred(hdr, body))
      return false;

   *out_hdr = hdr;
   *out_body = body;
   *out_exit = exit_blk;
   return true;
}

/* Verify that `loop` is a canonical single-body top-tested loop:
 *   header -> if (exit) { break } else { empty } -> straight_line_body
 * with a single exit block dominated by header. */
static bool
match_simple_top_tested_loop(nir_loop *loop, nir_block **out_hdr,
                             nir_block **out_body, nir_block **out_exit)
{
   nir_block *hdr, *body, *exit_blk;
   if (!match_simple_top_tested_loop_structural(loop, &hdr, &body, &exit_blk))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   if (nir_block_is_unreachable(pre) || nir_block_is_unreachable(hdr) ||
       nir_block_is_unreachable(body))
      return false;

   *out_hdr = hdr;
   *out_body = body;
   *out_exit = exit_blk;
   return true;
}

enum mac_kind {
   MAC_KIND_NONE = 0,
   MAC_KIND_MUL,
   MAC_KIND_SHL,
};

struct mac_update {
   enum mac_kind kind;
   bool is_sub;
   nir_scalar a; /* MAC_KIND_MUL: factor a; MAC_KIND_SHL: shifted value */
   nir_scalar b; /* MAC_KIND_MUL: factor b; MAC_KIND_SHL: shift amount */
};

static bool
scalar_is_def(nir_scalar s, const nir_def *def)
{
   return s.def == def && s.comp == 0;
}

static bool
scalar_is_const_val(nir_scalar s, uint64_t val, unsigned bit_size)
{
   s = nir_scalar_chase_movs(s);
   return nir_scalar_is_const(s) &&
          (nir_scalar_as_uint(s) & BITFIELD64_MASK(bit_size)) == val;
}

/* Match `acc_next = acc_phi +/- a * b` or `acc_phi +/- (a << b)` in `body`:
 *   - `imadshl_agx(a, b, acc_phi, 0)`
 *   - `imadshl_agx(acc_phi, 1, val, k)` / `imsubshl_agx(acc_phi, 1, val, k)`
 *   - `iadd(acc_phi, imul(a, b))` / `isub(acc_phi, imul(a, b))`
 *   - `iadd(acc_phi, ineg(imul(a, b)))`
 *   - `iadd(acc_phi, ishl(val, k))` / `isub(acc_phi, ishl(val, k))`
 *   - `iadd(acc_phi, ineg(ishl(val, k)))`
 */
static bool
match_mac_update(nir_def *acc_next, nir_def *acc_phi, nir_block *body,
                 struct mac_update *out)
{
   nir_instr *instr = nir_def_instr(acc_next);
   if (instr->block != body || instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   const unsigned bit_size = alu->def.bit_size;
   if (alu->def.num_components != 1 || (bit_size != 16 && bit_size != 32))
      return false;

   if (alu->op == nir_op_imadshl_agx || alu->op == nir_op_imsubshl_agx) {
      nir_scalar s0 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
      nir_scalar s1 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
      nir_scalar s2 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]));
      nir_scalar s3 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[3].src.ssa, alu->src[3].swizzle[0]));

      /* imadshl_agx(a, b, acc_phi, 0) == a * b + acc_phi.
       * Do not match imsubshl_agx(a, b, acc_phi, 0) == a * b - acc_phi. */
      if (alu->op == nir_op_imadshl_agx && scalar_is_def(s2, acc_phi) &&
          scalar_is_const_val(s3, 0, s3.def->bit_size) &&
          s0.def->bit_size == bit_size && s1.def->bit_size == bit_size) {
         *out = (struct mac_update){
            .kind = MAC_KIND_MUL,
            .is_sub = false,
            .a = s0,
            .b = s1,
         };
         return true;
      }

      /* imadshl_agx(acc_phi, 1, val, k) == acc_phi + (val << k)
       * imsubshl_agx(acc_phi, 1, val, k) == acc_phi - (val << k) */
      if (((scalar_is_def(s0, acc_phi) && scalar_is_const_val(s1, 1, bit_size)) ||
           (scalar_is_def(s1, acc_phi) && scalar_is_const_val(s0, 1, bit_size))) &&
          s2.def->bit_size == bit_size) {
         *out = (struct mac_update){
            .kind = MAC_KIND_SHL,
            .is_sub = (alu->op == nir_op_imsubshl_agx),
            .a = s2,
            .b = s3,
         };
         return true;
      }

      return false;
   }

   if (alu->op == nir_op_iadd || alu->op == nir_op_isub) {
      nir_scalar s0 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
      nir_scalar s1 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
      nir_scalar other;
      bool is_sub;

      if (scalar_is_def(s0, acc_phi)) {
         other = s1;
         is_sub = (alu->op == nir_op_isub);
      } else if (alu->op == nir_op_iadd && scalar_is_def(s1, acc_phi)) {
         other = s0;
         is_sub = false;
      } else {
         return false;
      }

      if (nir_scalar_is_alu(other) && nir_scalar_alu_op(other) == nir_op_ineg) {
         other = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 0));
         is_sub = !is_sub;
      }

      if (!nir_scalar_is_alu(other))
         return false;

      nir_op oop = nir_scalar_alu_op(other);
      if (oop == nir_op_imul) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 1));
         if (a.def->bit_size != bit_size || b.def->bit_size != bit_size)
            return false;
         *out = (struct mac_update){
            .kind = MAC_KIND_MUL,
            .is_sub = is_sub,
            .a = a,
            .b = b,
         };
         return true;
      }

      if (oop == nir_op_ishl) {
         nir_scalar a = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 0));
         nir_scalar b = nir_scalar_chase_movs(nir_scalar_chase_alu_src(other, 1));
         if (a.def->bit_size != bit_size)
            return false;
         *out = (struct mac_update){
            .kind = MAC_KIND_SHL,
            .is_sub = is_sub,
            .a = a,
            .b = b,
         };
         return true;
      }
   }

   return false;
}

static bool
phi_only_used_by_update_and_outside(nir_phi_instr *phi, nir_instr *update,
                                    nir_loop *loop, nir_block *exit_blk)
{
   bool saw_update = false;
   nir_foreach_use_including_if(src, &phi->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *u = nir_src_use_instr(src);
      if (u == update) {
         if (saw_update)
            return false;
         saw_update = true;
      } else if (block_in_loop(u->block, loop)) {
         return false;
      } else if (u->type == nir_instr_type_phi && u->block == exit_blk) {
         return false;
      }
   }
   return saw_update;
}

static bool
def_only_used_by_phi(nir_def *def, nir_phi_instr *phi)
{
   bool saw = false;
   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src) || nir_src_use_instr(src) != &phi->instr)
         return false;
      saw = true;
   }
   return saw;
}

/* Match a linear induction variable `iv_next = iv +/- step` where `step` is
 * loop-invariant (dominates `pre`) and not statically zero. */
static bool
match_linear_iv(nir_phi_instr *phi, nir_block *body, nir_block *pre,
                nir_scalar *out_step, bool *out_step_neg)
{
   const unsigned bit_size = phi->def.bit_size;
   if (phi->def.num_components != 1 || (bit_size != 16 && bit_size != 32))
      return false;
   if (!nir_phi_get_src_from_block(phi, pre))
      return false;
   nir_phi_src *ls = nir_phi_get_src_from_block(phi, body);
   if (!ls)
      return false;
   nir_instr *ni = nir_def_instr(ls->src.ssa);
   if (ni->block != body || ni->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(ni);
   if ((alu->op != nir_op_iadd && alu->op != nir_op_isub) ||
       alu->def.num_components != 1)
      return false;

   nir_scalar s0 = nir_scalar_chase_movs(
      nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
   nir_scalar s1 = nir_scalar_chase_movs(
      nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
   nir_scalar step;
   bool step_neg;

   if (scalar_is_def(s0, &phi->def)) {
      step = s1;
      step_neg = (alu->op == nir_op_isub);
   } else if (alu->op == nir_op_iadd && scalar_is_def(s1, &phi->def)) {
      step = s0;
      step_neg = false;
   } else {
      return false;
   }

   if (step.def->bit_size != bit_size ||
       (!nir_scalar_is_const(step) && !def_dominates_block(step.def, pre)))
      return false;

   if (nir_scalar_is_const(step) &&
       (nir_scalar_as_uint(step) & BITFIELD64_MASK(bit_size)) == 0)
      return false;

   *out_step = step;
   *out_step_neg = step_neg;
   return true;
}

static bool
is_trivial_const_factor(nir_scalar s, unsigned bit_size)
{
   s = nir_scalar_chase_movs(s);
   if (!nir_scalar_is_const(s))
      return false;
   uint64_t v = nir_scalar_as_uint(s) & BITFIELD64_MASK(bit_size);
   return v == 0 || v == 1;
}

struct sum_rec {
   nir_scalar val;
   nir_phi_instr *sum_phi;
   nir_def *sum_init;    /* preheader value, or NULL when statically 0 */
   bool is_sub;          /* true if loop does `sum -= val` */
   nir_phi_instr *w_phi; /* optional shared prefix accumulator `w += sum_phi` */
};

static nir_phi_instr *
create_zero_init_phi(nir_shader *shader, nir_block *pre, nir_block *hdr,
                     unsigned bit_size)
{
   nir_builder b_pre = nir_builder_at(nir_after_block_before_jump(pre));
   nir_def *zero = nir_imm_intN_t(&b_pre, 0, bit_size);

   nir_phi_instr *phi = nir_phi_instr_create(shader);
   nir_def_init(&phi->instr, &phi->def, 1, bit_size);
   nir_phi_instr_add_src(phi, pre, zero);
   nir_instr_insert(nir_before_block(hdr), &phi->instr);
   return phi;
}

static void
add_phi_latch_src(nir_phi_instr *phi, nir_block *body, nir_def *val)
{
   nir_phi_src *ps = nir_phi_instr_add_src(phi, body, val);
   list_addtail(&ps->src.use_link, &val->uses);
}

static void
invalidate_sum_phi(struct util_dynarray *sums, const nir_phi_instr *phi)
{
   util_dynarray_foreach(sums, struct sum_rec, rec) {
      if (rec->sum_phi == phi) {
         rec->sum_phi = NULL;
         rec->w_phi = NULL;
      }
   }
}

/* Pick the best companion `sum +/-= val` record matching `val` and `bit_size`.
 * When `allow_nonzero_init` is false, only zero-initialized sums qualify.
 * Prefers records that already have `w_phi` (when `prefer_w_phi`), then
 * zero-initialized additive sums to minimize exit reconstruction ALU. */
static struct sum_rec *
find_best_sum_rec(struct util_dynarray *sums, nir_scalar val,
                  unsigned bit_size, const nir_phi_instr *exclude_phi,
                  bool allow_nonzero_init, bool prefer_w_phi)
{
   struct sum_rec *best = NULL;
   int best_score = -1;

   util_dynarray_foreach(sums, struct sum_rec, rec) {
      if (!rec->sum_phi || rec->sum_phi == exclude_phi ||
          rec->sum_phi->def.bit_size != bit_size ||
          !nir_scalar_equal(rec->val, val))
         continue;
      if (!allow_nonzero_init && rec->sum_init != NULL)
         continue;

      int score = 0;
      if (prefer_w_phi && rec->w_phi != NULL)
         score += 8;
      if (rec->sum_init == NULL)
         score += 4;
      if (!rec->is_sub)
         score += 2;
      if (score > best_score) {
         best_score = score;
         best = rec;
      }
   }

   return best;
}

static nir_def *
emit_sum_delta(nir_builder *b_exit, const struct sum_rec *rec)
{
   nir_def *sum_exit = &rec->sum_phi->def;
   if (!rec->is_sub) {
      return rec->sum_init ? nir_isub(b_exit, sum_exit, rec->sum_init)
                           : sum_exit;
   } else {
      return rec->sum_init ? nir_isub(b_exit, rec->sum_init, sum_exit)
                           : nir_ineg(b_exit, sum_exit);
   }
}

static bool
factor_loop_mac_reductions(nir_shader *shader, nir_loop *loop)
{
   nir_block *hdr = NULL, *body = NULL, *exit_blk = NULL;
   if (!match_simple_top_tested_loop(loop, &hdr, &body, &exit_blk))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   bool progress = false;

   struct util_dynarray sums;
   util_dynarray_init(&sums, NULL);

   /* Record pre-existing 16/32-bit `sum += val` and `sum -= val` reductions
    * (with zero or non-zero preheader initializers). */
   nir_foreach_phi(phi, hdr) {
      const unsigned bit_size = phi->def.bit_size;
      if (phi->def.num_components != 1 || (bit_size != 16 && bit_size != 32))
         continue;
      nir_phi_src *ps_pre = nir_phi_get_src_from_block(phi, pre);
      nir_phi_src *ps_body = nir_phi_get_src_from_block(phi, body);
      if (!ps_pre || !ps_body)
         continue;
      nir_instr *ni = nir_def_instr(ps_body->src.ssa);
      if (ni->block != body || ni->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(ni);
      if ((alu->op != nir_op_iadd && alu->op != nir_op_isub) ||
          alu->def.num_components != 1)
         continue;

      nir_scalar s0 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
      nir_scalar s1 = nir_scalar_chase_movs(
         nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
      nir_scalar val;
      bool is_sub;

      if (scalar_is_def(s0, &phi->def)) {
         val = s1;
         is_sub = (alu->op == nir_op_isub);
      } else if (alu->op == nir_op_iadd && scalar_is_def(s1, &phi->def)) {
         val = s0;
         is_sub = false;
      } else {
         continue;
      }

      if (val.def->bit_size != bit_size)
         continue;

      nir_def *sum_init = ps_pre->src.ssa;
      bool init_is_zero =
         nir_src_is_const(ps_pre->src) &&
         (nir_src_as_uint(ps_pre->src) & BITFIELD64_MASK(bit_size)) == 0;

      struct sum_rec rec = {
         .val = val,
         .sum_phi = phi,
         .sum_init = init_is_zero ? NULL : sum_init,
         .is_sub = is_sub,
         .w_phi = NULL,
      };
      util_dynarray_append(&sums, rec);
   }

   /* Step 1: Factor loop-invariant MAC (`acc +/-= inv * val`) and invariant
    * shift (`acc +/-= val << k`) reductions. */
   nir_foreach_phi_safe(acc_phi, hdr) {
      const unsigned bit_size = acc_phi->def.bit_size;
      if (acc_phi->def.num_components != 1 ||
          (bit_size != 16 && bit_size != 32))
         continue;

      nir_phi_src *ps_pre = nir_phi_get_src_from_block(acc_phi, pre);
      nir_phi_src *ps_body = nir_phi_get_src_from_block(acc_phi, body);
      if (!ps_pre || !ps_body)
         continue;

      nir_def *acc_init = ps_pre->src.ssa;
      nir_def *acc_next = ps_body->src.ssa;

      struct mac_update upd;
      if (!match_mac_update(acc_next, &acc_phi->def, body, &upd))
         continue;
      if (!def_only_used_by_phi(acc_next, acc_phi) ||
          !phi_only_used_by_update_and_outside(acc_phi, nir_def_instr(acc_next),
                                               loop, exit_blk))
         continue;

      nir_scalar inv = {0}, val = {0};
      bool is_shift = (upd.kind == MAC_KIND_SHL);

      if (!is_shift) {
         bool a_inv =
            nir_scalar_is_const(upd.a) || def_dominates_block(upd.a.def, pre);
         bool b_inv =
            nir_scalar_is_const(upd.b) || def_dominates_block(upd.b.def, pre);
         if (a_inv == b_inv)
            continue;

         inv = a_inv ? upd.a : upd.b;
         val = a_inv ? upd.b : upd.a;
         if (is_trivial_const_factor(inv, bit_size))
            continue;
      } else {
         if (nir_scalar_is_const(upd.a) ||
             def_dominates_block(upd.a.def, pre) ||
             (!nir_scalar_is_const(upd.b) &&
              !def_dominates_block(upd.b.def, pre)))
            continue;
         val = upd.a;
         inv = upd.b;
         if (nir_scalar_is_const(inv)) {
            unsigned k = nir_scalar_as_uint(inv) & (bit_size - 1);
            if (k == 0)
               continue;
         }
      }

      /* Reuse an existing sum_phi for `val` if available, else create one. */
      struct sum_rec *rec =
         find_best_sum_rec(&sums, val, bit_size, acc_phi, true, false);

      /* Small constant shifts (1..4) already fuse into single-instruction
       * imadshl_agx/imsubshl_agx, so only factor them when reusing an
       * existing companion `sum_phi` (eliminating a phi and in-loop op). */
      if (is_shift && !rec && nir_scalar_is_const(inv)) {
         unsigned k = nir_scalar_as_uint(inv) & (bit_size - 1);
         if (k <= 4)
            continue;
      }

      if (!rec) {
         nir_phi_instr *sum_phi =
            create_zero_init_phi(shader, pre, hdr, bit_size);
         nir_builder b_upd =
            nir_builder_at(nir_before_instr(nir_def_instr(acc_next)));
         nir_def *val_def = nir_channel(&b_upd, val.def, val.comp);
         nir_def *sum_next = nir_iadd(&b_upd, &sum_phi->def, val_def);
         add_phi_latch_src(sum_phi, body, sum_next);
         struct sum_rec new_rec = {
            .val = val,
            .sum_phi = sum_phi,
            .sum_init = NULL,
            .is_sub = false,
            .w_phi = NULL,
         };
         util_dynarray_append(&sums, new_rec);
         rec = util_dynarray_top_ptr(&sums, struct sum_rec);
      }

      nir_builder b_exit = nir_builder_at(nir_before_block_after_phis(exit_blk));
      nir_def *delta = emit_sum_delta(&b_exit, rec);
      nir_def *term;
      if (is_shift) {
         nir_def *sh_def =
            nir_scalar_is_const(inv)
               ? nir_imm_int(&b_exit, (uint32_t)nir_scalar_as_uint(inv))
               : nir_channel(&b_exit, inv.def, inv.comp);
         if (sh_def->bit_size != 32)
            sh_def = nir_u2u32(&b_exit, sh_def);
         term = nir_ishl(&b_exit, delta, sh_def);
      } else {
         nir_def *inv_def =
            nir_scalar_is_const(inv)
               ? nir_imm_intN_t(&b_exit, nir_scalar_as_uint(inv),
                                inv.def->bit_size)
               : nir_channel(&b_exit, inv.def, inv.comp);
         term = nir_imul(&b_exit, inv_def, delta);
      }
      nir_def *acc_out = upd.is_sub ? nir_isub(&b_exit, acc_init, term)
                                    : nir_iadd(&b_exit, acc_init, term);

      nir_foreach_use_including_if_safe(u, &acc_phi->def) {
         if (!nir_src_is_if(u) &&
             nir_src_use_instr(u) == nir_def_instr(acc_next))
            continue;
         nir_src_rewrite(u, acc_out);
      }

      invalidate_sum_phi(&sums, acc_phi);
      nir_instr_remove(nir_def_instr(acc_next));
      nir_instr_remove(&acc_phi->instr);
      progress = true;
   }

   /* Step 2: Strength-reduce linear-IV MAC reductions `m +/-= iv * val`
    * (with arbitrary loop-invariant step `iv +/-= step`) when a companion
    * `sum +/-= val` exists in `sums`. */
   if (util_dynarray_num_elements(&sums, struct sum_rec) > 0) {
      nir_foreach_phi_safe(m_phi, hdr) {
         const unsigned bit_size = m_phi->def.bit_size;
         if (m_phi->def.num_components != 1 ||
             (bit_size != 16 && bit_size != 32))
            continue;

         nir_phi_src *ps_pre = nir_phi_get_src_from_block(m_phi, pre);
         nir_phi_src *ps_body = nir_phi_get_src_from_block(m_phi, body);
         if (!ps_pre || !ps_body)
            continue;

         nir_def *m_init = ps_pre->src.ssa;
         nir_def *m_next = ps_body->src.ssa;

         struct mac_update upd;
         if (!match_mac_update(m_next, &m_phi->def, body, &upd) ||
             upd.kind != MAC_KIND_MUL)
            continue;
         if (!def_only_used_by_phi(m_next, m_phi) ||
             !phi_only_used_by_update_and_outside(m_phi, nir_def_instr(m_next),
                                                  loop, exit_blk))
            continue;

         const uint64_t mask = BITFIELD64_MASK(bit_size);
         nir_phi_instr *iv_phi = NULL;
         nir_scalar step = {0};
         bool step_neg = false;
         bool step_is_const = false;
         uint64_t eff_step_u = 0;
         bool step_is_pos_one = false;
         bool step_is_neg_one = false;
         struct sum_rec *rec = NULL;

         nir_scalar factors[2] = { upd.a, upd.b };
         for (unsigned side = 0; side < 2; ++side) {
            nir_scalar iv_cand = factors[side];
            nir_scalar val_cand = factors[1 - side];
            if (iv_cand.comp != 0 ||
                nir_def_instr(iv_cand.def)->type != nir_instr_type_phi ||
                nir_def_block(iv_cand.def) != hdr)
               continue;

            nir_phi_instr *cand_phi = nir_instr_as_phi(nir_def_instr(iv_cand.def));
            nir_scalar cand_step;
            bool cand_step_neg;
            if (!match_linear_iv(cand_phi, body, pre, &cand_step,
                                 &cand_step_neg))
               continue;

            bool cand_const = nir_scalar_is_const(cand_step);
            uint64_t cand_eff_u = 0;
            bool cand_pos_one = false;
            bool cand_neg_one = false;
            if (cand_const) {
               uint64_t su = nir_scalar_as_uint(cand_step) & mask;
               cand_eff_u = cand_step_neg ? ((-su) & mask) : su;
               cand_pos_one = (cand_eff_u == 1);
               cand_neg_one = (cand_eff_u == mask);
            }

            /* Non-zero sum_init requires knowing trip count N mod 2^B, which
             * is exact from (iv_exit - iv_init) when eff_step == +/-1. */
            const bool allow_nonzero = cand_pos_one || cand_neg_one;
            struct sum_rec *cand_rec = find_best_sum_rec(
               &sums, val_cand, bit_size, m_phi, allow_nonzero, true);
            if (!cand_rec)
               continue;

            iv_phi = cand_phi;
            step = cand_step;
            step_neg = cand_step_neg;
            step_is_const = cand_const;
            eff_step_u = cand_eff_u;
            step_is_pos_one = cand_pos_one;
            step_is_neg_one = cand_neg_one;
            rec = cand_rec;
            break;
         }

         if (!iv_phi || !rec)
            continue;

         /* Reuse or add prefix accumulator `w += sum_phi` at the TOP of body
          * (before the load of `val`), then reconstruct:
          *   M = (iv_exit - eff_step) * delta_N - eff_step * w_delta_N
          *   m_out = m_init +/- M. */
         nir_phi_instr *w_phi = rec->w_phi;
         if (!w_phi) {
            w_phi = create_zero_init_phi(shader, pre, hdr, bit_size);
            nir_builder b_top =
               nir_builder_at(nir_before_block_after_phis(body));
            nir_def *w_next = nir_iadd(&b_top, &w_phi->def, &rec->sum_phi->def);
            add_phi_latch_src(w_phi, body, w_next);
            rec->w_phi = w_phi;
         }

         nir_builder b_exit =
            nir_builder_at(nir_before_block_after_phis(exit_blk));
         nir_def *delta = emit_sum_delta(&b_exit, rec);

         nir_def *w_zero = &w_phi->def;
         if (rec->sum_init) {
            nir_def *iv_init = nir_phi_get_src_from_block(iv_phi, pre)->src.ssa;
            nir_def *trip = step_is_pos_one
                               ? nir_isub(&b_exit, &iv_phi->def, iv_init)
                               : nir_isub(&b_exit, iv_init, &iv_phi->def);
            w_zero =
               nir_isub(&b_exit, w_zero, nir_imul(&b_exit, trip, rec->sum_init));
         }
         nir_def *w_delta = rec->is_sub ? nir_ineg(&b_exit, w_zero) : w_zero;

         nir_def *last_iv;
         nir_def *step_def = NULL;
         if (step_is_const) {
            last_iv = nir_iadd(&b_exit, &iv_phi->def,
                               nir_imm_intN_t(&b_exit, (-eff_step_u) & mask,
                                              bit_size));
         } else {
            step_def = nir_channel(&b_exit, step.def, step.comp);
            last_iv = step_neg ? nir_iadd(&b_exit, &iv_phi->def, step_def)
                               : nir_isub(&b_exit, &iv_phi->def, step_def);
         }

         nir_def *prod = nir_imul(&b_exit, last_iv, delta);
         nir_def *m_sum;
         if (step_is_pos_one) {
            m_sum = nir_isub(&b_exit, prod, w_delta);
         } else if (step_is_neg_one) {
            m_sum = nir_iadd(&b_exit, prod, w_delta);
         } else if (step_is_const) {
            nir_def *scaled = nir_imul(
               &b_exit, w_delta, nir_imm_intN_t(&b_exit, eff_step_u, bit_size));
            m_sum = nir_isub(&b_exit, prod, scaled);
         } else {
            nir_def *scaled = nir_imul(&b_exit, step_def, w_delta);
            m_sum = step_neg ? nir_iadd(&b_exit, prod, scaled)
                             : nir_isub(&b_exit, prod, scaled);
         }

         nir_def *m_out = upd.is_sub ? nir_isub(&b_exit, m_init, m_sum)
                                     : nir_iadd(&b_exit, m_init, m_sum);

         nir_foreach_use_including_if_safe(u, &m_phi->def) {
            if (!nir_src_is_if(u) &&
                nir_src_use_instr(u) == nir_def_instr(m_next))
               continue;
            nir_src_rewrite(u, m_out);
         }

         invalidate_sum_phi(&sums, m_phi);
         nir_instr_remove(nir_def_instr(m_next));
         nir_instr_remove(&m_phi->instr);
         progress = true;
      }
   }

   util_dynarray_fini(&sums);
   return progress;
}

/*
 * After an Abel prefix-sum loop (`w += s; s += v`) is unrolled by N in {2, 4, 8},
 * the unrolled body contains a 2N-deep serial `iadd` recurrence:
 *   w_{k+1} = w_k + s_k, s_{k+1} = s_k + v_k   (k = 0 .. N - 1)
 *
 * Rewrite this exact modular (mod 2^B, B in {16, 32}) chain into a balanced tree:
 *   s_N = s_0 + sum_{k=0}^{N-1} v_k
 *   w_N = w_0 + N * s_0 + sum_{k=0}^{N-1} (N - 1 - k) * v_k
 *
 * This reduces the loop-carried critical path from 2N+1 serial adds to 1 add on
 * `s` and 2 adds on `w` (using single-instruction shifted adds on AGX/AGX3).
 */
static bool
is_scalar_iadd_in_block(nir_def *def, nir_block *blk, unsigned bit_size,
                        nir_scalar *s0, nir_scalar *s1)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->block != blk || instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->op != nir_op_iadd || alu->def.num_components != 1 ||
       alu->def.bit_size != bit_size)
      return false;
   *s0 = nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]);
   *s1 = nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]);
   return true;
}

static bool
def_used_only_by(nir_def *def, nir_instr *u0, nir_instr *u1)
{
   nir_foreach_use_including_if(u, def) {
      if (nir_src_is_if(u))
         return false;
      nir_instr *ui = nir_src_use_instr(u);
      if (ui != u0 && ui != u1)
         return false;
   }
   return true;
}

static bool
def_in_loop_used_only_by(nir_def *def, nir_loop *loop, nir_instr *allowed)
{
   nir_foreach_use_including_if(u, def) {
      nir_block *ub = nir_src_is_if(u)
                         ? nir_cf_node_as_block(
                              nir_cf_node_prev(&nir_src_use_if(u)->cf_node))
                         : nir_src_use_instr(u)->block;
      bool in_loop = false;
      for (nir_cf_node *n = ub->cf_node.parent; n; n = n->parent) {
         if (n == &loop->cf_node) {
            in_loop = true;
            break;
         }
      }
      if (!in_loop)
         continue;
      if (nir_src_is_if(u) || nir_src_use_instr(u) != allowed)
         return false;
   }
   return true;
}

static bool
reassoc_unrolled_abel_chain(nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   if (nir_block_num_preds(header) != 2 || nir_block_ends_in_jump(latch) ||
       nir_block_is_unreachable(header) || nir_block_is_unreachable(latch))
      return false;

   bool progress = false;
   nir_builder b = nir_builder_create(nir_cf_node_get_function(&loop->cf_node));

   nir_foreach_phi(w_phi, header) {
      const unsigned bit_size = w_phi->def.bit_size;
      if (w_phi->def.num_components != 1 || (bit_size != 16 && bit_size != 32))
         continue;
      nir_phi_src *w_bs = nir_phi_get_src_from_block(w_phi, latch);
      if (!w_bs)
         continue;
      nir_def *w_back = w_bs->src.ssa;
      nir_block *blk = nir_def_block(w_back);
      if (blk != latch)
         continue;

      nir_scalar wa, wb;
      if (!is_scalar_iadd_in_block(w_back, blk, bit_size, &wa, &wb))
         continue;

      /* Find companion `s_phi` whose back-edge `s_back` shares `s_{N-1}` with
       * `w_back`. */
      nir_phi_instr *matched_s = NULL;
      nir_def *s_back = NULL;
      nir_scalar vals[8];
      unsigned steps = 0;

      nir_foreach_phi(s_phi, header) {
         if (s_phi == w_phi || s_phi->def.num_components != 1 ||
             s_phi->def.bit_size != bit_size)
            continue;
         nir_phi_src *s_bs = nir_phi_get_src_from_block(s_phi, latch);
         if (!s_bs)
            continue;
         nir_def *sb = s_bs->src.ssa;
         if (nir_def_block(sb) != blk)
            continue;

         nir_def *cur_w = w_back;
         nir_def *cur_s = sb;
         nir_scalar rev_vals[8];
         unsigned n = 0;
         bool ok = true;

         while (n < 8 && (cur_w != &w_phi->def || cur_s != &s_phi->def)) {
            nir_scalar w0, w1, s0, s1;
            if (!is_scalar_iadd_in_block(cur_w, blk, bit_size, &w0, &w1) ||
                !is_scalar_iadd_in_block(cur_s, blk, bit_size, &s0, &s1)) {
               ok = false;
               break;
            }
            /* Identify the shared `prev_s` operand between cur_w and cur_s. */
            nir_scalar prev_w, prev_s, v;
            if (nir_scalar_equal(w1, s0)) {
               prev_w = w0;
               prev_s = s0;
               v = s1;
            } else if (nir_scalar_equal(w1, s1)) {
               prev_w = w0;
               prev_s = s1;
               v = s0;
            } else if (nir_scalar_equal(w0, s0)) {
               prev_w = w1;
               prev_s = s0;
               v = s1;
            } else if (nir_scalar_equal(w0, s1)) {
               prev_w = w1;
               prev_s = s1;
               v = s0;
            } else {
               ok = false;
               break;
            }

            if (prev_w.def->num_components != 1 || prev_w.comp != 0 ||
                prev_s.def->num_components != 1 || prev_s.comp != 0) {
               ok = false;
               break;
            }

            /* Intermediate `prev_w` and `prev_s` must not escape unless they
             * are the header phis themselves. */
            if (prev_w.def != &w_phi->def &&
                !def_used_only_by(prev_w.def, nir_def_instr(cur_w), NULL)) {
               ok = false;
               break;
            }
            if (prev_s.def != &s_phi->def &&
                !def_used_only_by(prev_s.def, nir_def_instr(cur_w),
                                  nir_def_instr(cur_s))) {
               ok = false;
               break;
            }

            rev_vals[n++] = v;
            cur_w = prev_w.def;
            cur_s = prev_s.def;
         }

         if (ok && (n == 2 || n == 4 || n == 8) && cur_w == &w_phi->def &&
             cur_s == &s_phi->def &&
             def_in_loop_used_only_by(w_back, loop, &w_phi->instr) &&
             def_in_loop_used_only_by(sb, loop, &s_phi->instr)) {
            for (unsigned k = 0; k < n; ++k)
               vals[k] = rev_vals[n - 1 - k];
            matched_s = s_phi;
            s_back = sb;
            steps = n;
            break;
         }
      }

      if (!matched_s)
         continue;

      /* Place balanced tree at the end of `blk` (dominated by all vals[]). */
      b.cursor = nir_after_block_before_jump(blk);

      nir_def *v[8];
      for (unsigned k = 0; k < steps; ++k)
         v[k] = nir_channel(&b, vals[k].def, vals[k].comp);

      nir_def *s_chunk, *w_chunk;
      unsigned shift;
      if (steps == 2) {
         s_chunk = nir_iadd(&b, v[0], v[1]);
         w_chunk = v[0];
         shift = 1;
      } else {
         nir_def *a01 = nir_iadd(&b, v[0], v[1]);
         nir_def *a23 = nir_iadd(&b, v[2], v[3]);
         nir_def *sa = nir_iadd(&b, a01, a23);
         nir_def *w_a =
            nir_iadd(&b, nir_iadd(&b, v[0], v[2]), nir_ishl_imm(&b, a01, 1));

         if (steps == 4) {
            s_chunk = sa;
            w_chunk = w_a;
            shift = 2;
         } else {
            nir_def *b45 = nir_iadd(&b, v[4], v[5]);
            nir_def *b67 = nir_iadd(&b, v[6], v[7]);
            nir_def *sb = nir_iadd(&b, b45, b67);
            nir_def *w_b = nir_iadd(&b, nir_iadd(&b, v[4], v[6]),
                                    nir_ishl_imm(&b, b45, 1));
            s_chunk = nir_iadd(&b, sa, sb);
            w_chunk =
               nir_iadd(&b, nir_iadd(&b, w_a, w_b), nir_ishl_imm(&b, sa, 2));
            shift = 3;
         }
      }

      nir_def *w_new = nir_iadd(
         &b, nir_iadd(&b, &w_phi->def, nir_ishl_imm(&b, &matched_s->def, shift)),
         w_chunk);
      nir_def *s_new = nir_iadd(&b, &matched_s->def, s_chunk);

      nir_def_replace(w_back, w_new);
      nir_def_replace(s_back, s_new);
      progress = true;
   }

   return progress;
}

static bool
cf_list_has_any_loop(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop)
         return true;
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_any_loop(&nif->then_list) ||
             cf_list_has_any_loop(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
fp_mac_allowed_for_shader(const nir_shader *shader)
{
   unsigned mode = shader->info.float_controls_execution_mode;
   return !nir_is_rounding_mode_rtz(mode, 32) &&
          !nir_is_denorm_preserve(mode, 32) &&
          !nir_is_denorm_flush_to_zero(mode, 32);
}

static bool
fp_phi_only_used_by_update_join_and_outside(nir_phi_instr *phi,
                                            nir_instr *update,
                                            nir_phi_instr *join_phi,
                                            nir_loop *loop,
                                            nir_block *exit_blk)
{
   bool saw_update = false;
   bool saw_join = (join_phi == NULL);
   bool saw_outside = false;
   nir_foreach_use_including_if(src, &phi->def) {
      if (nir_src_is_if(src))
         return false;
      nir_instr *u = nir_src_use_instr(src);
      if (u == update) {
         if (saw_update)
            return false;
         saw_update = true;
      } else if (join_phi && u == &join_phi->instr) {
         if (saw_join)
            return false;
         saw_join = true;
      } else if (block_in_loop(u->block, loop)) {
         return false;
      } else if (u->type == nir_instr_type_phi && u->block == exit_blk) {
         return false;
      } else if (!nir_block_dominates(exit_blk, u->block)) {
         return false;
      } else {
         saw_outside = true;
      }
   }
   return saw_update && saw_join && saw_outside;
}

static bool
def_is_const_pos_zero_f32(nir_def *def)
{
   nir_scalar s = nir_scalar_chase_movs(nir_get_scalar(def, 0));
   return nir_scalar_is_const(s) && s.def->bit_size == 32 &&
          (uint32_t)nir_scalar_as_uint(s) == 0u;
}

struct fp_mac_cand {
   nir_phi_instr *phi;
   nir_phi_instr *join_phi;
   nir_instr *upd_instr;
   nir_instr *mul_instr;
   nir_def *init;
   nir_block *update_blk;
   nir_block *join_blk;
   nir_block *upd_pred;
   nir_block *skip_blk;
   nir_scalar inv;
   nir_scalar val;
   bool is_companion;
   bool grouped;
};

static bool
same_fp_mac_group(const struct fp_mac_cand *a, const struct fp_mac_cand *b)
{
   return a->update_blk == b->update_blk &&
          a->join_blk == b->join_blk &&
          a->upd_pred == b->upd_pred &&
          a->skip_blk == b->skip_blk &&
          nir_scalar_equal(a->val, b->val);
}

/* Factor fast-math FP32 loop-invariant MAC reductions sharing a loop-variant
 * summand:
 *   acc_k = init_k;
 *   for (...) { [if (c)] acc_k = ffma(inv_k, val, acc_k); }
 * ->
 *   sum = 0.0f;  (or reuse an existing zero-init companion `sum += val`)
 *   for (...) { [if (c)] sum += val; }
 *   acc_k = ffma(inv_k, sum, init_k);  (or inv_k * sum when init_k == +0.0f)
 *
 * Strictly gated on full fast-math (nir_fp_fast_math, no RTZ/denorm modes)
 * and >= 2 scaled MACs (or >= 1 with an existing companion sum) sharing the
 * same (val, update_blk, join_blk, upd_pred, skip_blk) so loop phis and
 * in-loop ALU strictly decrease. */
static bool
factor_fp_loop_mac_reductions(nir_shader *shader, nir_loop *loop)
{
   if (!fp_mac_allowed_for_shader(shader))
      return false;
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop) ||
       cf_list_has_any_loop(&loop->body))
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

   struct fp_mac_cand cands[128];
   unsigned ncands = 0;

   nir_foreach_phi(phi, hdr) {
      if (ncands >= ARRAY_SIZE(cands))
         break;
      if (phi->def.num_components != 1 || phi->def.bit_size != 32)
         continue;

      nir_phi_src *ps_pre = nir_phi_get_src_from_block(phi, pre);
      nir_phi_src *ps_latch = nir_phi_get_src_from_block(phi, latch);
      if (!ps_pre || !ps_latch)
         continue;

      nir_def *latch_def = ps_latch->src.ssa;
      nir_instr *latch_instr = nir_def_instr(latch_def);
      nir_phi_instr *join_phi = NULL;
      nir_block *join_blk = NULL;
      nir_block *upd_pred = NULL;
      nir_block *skip_blk = NULL;
      nir_def *upd_def = latch_def;

      if (latch_instr->type == nir_instr_type_phi) {
         join_phi = nir_instr_as_phi(latch_instr);
         join_blk = join_phi->instr.block;
         if (join_blk == hdr || !block_in_loop(join_blk, loop) ||
             nir_block_num_preds(join_blk) != 2 ||
             !def_only_used_by_phi(&join_phi->def, phi))
            continue;

         nir_phi_src *s0 = NULL, *s1 = NULL;
         nir_foreach_phi_src(ps, join_phi) {
            if (!s0)
               s0 = ps;
            else if (!s1)
               s1 = ps;
            else {
               s0 = NULL;
               break;
            }
         }
         if (!s0 || !s1)
            continue;

         if (s0->src.ssa == &phi->def && s1->src.ssa != &phi->def) {
            skip_blk = s0->pred;
            upd_pred = s1->pred;
            upd_def = s1->src.ssa;
         } else if (s1->src.ssa == &phi->def && s0->src.ssa != &phi->def) {
            skip_blk = s1->pred;
            upd_pred = s0->pred;
            upd_def = s0->src.ssa;
         } else {
            continue;
         }

         if (!def_only_used_by_phi(upd_def, join_phi))
            continue;
      } else {
         if (!def_only_used_by_phi(upd_def, phi))
            continue;
      }

      nir_instr *upd_instr = nir_def_instr(upd_def);
      if (upd_instr->type != nir_instr_type_alu)
         continue;
      nir_block *update_blk = upd_instr->block;
      if (!block_in_loop(update_blk, loop))
         continue;
      if (join_phi) {
         if (!nir_block_dominates(update_blk, upd_pred))
            continue;
      } else {
         if (!nir_block_dominates(update_blk, latch))
            continue;
      }

      nir_alu_instr *alu = nir_instr_as_alu(upd_instr);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          alu->fp_math_ctrl != nir_fp_fast_math)
         continue;

      bool is_companion = false;
      nir_instr *mul_instr = NULL;
      nir_scalar inv = {0}, val = {0};

      if (alu->op == nir_op_ffma) {
         nir_scalar s0 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
         nir_scalar s1 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
         nir_scalar s2 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]));
         if (!scalar_is_def(s2, &phi->def))
            continue;

         bool inv0 = nir_scalar_is_const(s0) || def_dominates_block(s0.def, pre);
         bool inv1 = nir_scalar_is_const(s1) || def_dominates_block(s1.def, pre);
         if (inv0 == inv1)
            continue;
         inv = inv0 ? s0 : s1;
         val = inv0 ? s1 : s0;
      } else if (alu->op == nir_op_fadd) {
         nir_scalar s0 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
         nir_scalar s1 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
         nir_scalar term;
         if (scalar_is_def(s0, &phi->def) && !scalar_is_def(s1, &phi->def))
            term = s1;
         else if (scalar_is_def(s1, &phi->def) && !scalar_is_def(s0, &phi->def))
            term = s0;
         else
            continue;

         if (nir_scalar_is_const(term) || def_dominates_block(term.def, pre))
            continue;

         /* Check if `term` is `fmul(inv, val)` (scaled MAC; group commit below
          * verifies all uses of `term` belong to the factored group so the
          * in-loop `fmul` becomes dead) or a direct loop-variant summand
          * (zero-init companion sum). */
         bool matched_mul = false;
         if (nir_scalar_is_alu(term) &&
             nir_scalar_alu_op(term) == nir_op_fmul &&
             term.def->num_components == 1) {
            nir_alu_instr *mul = nir_def_as_alu(term.def);
            if (mul->fp_math_ctrl == nir_fp_fast_math) {
               nir_scalar m0 = nir_scalar_chase_movs(
                  nir_get_scalar(mul->src[0].src.ssa, mul->src[0].swizzle[0]));
               nir_scalar m1 = nir_scalar_chase_movs(
                  nir_get_scalar(mul->src[1].src.ssa, mul->src[1].swizzle[0]));
               bool inv0 =
                  nir_scalar_is_const(m0) || def_dominates_block(m0.def, pre);
               bool inv1 =
                  nir_scalar_is_const(m1) || def_dominates_block(m1.def, pre);
               if (inv0 != inv1) {
                  inv = inv0 ? m0 : m1;
                  val = inv0 ? m1 : m0;
                  mul_instr = &mul->instr;
                  matched_mul = true;
               }
            }
         }
         if (!matched_mul) {
            if (!def_is_const_pos_zero_f32(ps_pre->src.ssa))
               continue;
            is_companion = true;
            val = term;
         }
      } else {
         continue;
      }

      if (val.def == &phi->def)
         continue;
      if (!is_companion) {
         if (nir_scalar_is_const(inv) && !isfinite(nir_scalar_as_float(inv)))
            continue;
         if (!fp_phi_only_used_by_update_join_and_outside(phi, upd_instr,
                                                          join_phi, loop,
                                                          exit_blk))
            continue;
      }

      cands[ncands++] = (struct fp_mac_cand){
         .phi = phi,
         .join_phi = join_phi,
         .upd_instr = upd_instr,
         .mul_instr = mul_instr,
         .init = ps_pre->src.ssa,
         .update_blk = update_blk,
         .join_blk = join_blk,
         .upd_pred = upd_pred,
         .skip_blk = skip_blk,
         .inv = inv,
         .val = val,
         .is_companion = is_companion,
         .grouped = false,
      };
   }

   if (ncands < 2)
      return false;

   bool progress = false;
   nir_builder b_exit = nir_builder_at(nir_after_phis(exit_blk));

   for (unsigned i = 0; i < ncands; ++i) {
      if (cands[i].grouped || cands[i].is_companion)
         continue;

      unsigned members[128];
      unsigned n_scaled = 0;
      nir_phi_instr *companion_phi = NULL;

      for (unsigned j = 0; j < ncands; ++j) {
         if (cands[j].grouped || !same_fp_mac_group(&cands[i], &cands[j]))
            continue;
         if (cands[j].is_companion) {
            if (!companion_phi)
               companion_phi = cands[j].phi;
         } else {
            members[n_scaled++] = j;
         }
      }

      /* Drop any `fadd(phi, fmul(inv, val))` candidate whose `fmul` has uses
       * outside this group, so every factored `fmul` is guaranteed dead in-loop. */
      unsigned kept = 0;
      for (unsigned m = 0; m < n_scaled; ++m) {
         struct fp_mac_cand *cm = &cands[members[m]];
         bool mul_dead = true;
         if (cm->mul_instr) {
            nir_def *mdef = &nir_instr_as_alu(cm->mul_instr)->def;
            nir_foreach_use_including_if(usrc, mdef) {
               if (nir_src_is_if(usrc)) {
                  mul_dead = false;
                  break;
               }
               nir_instr *ui = nir_src_use_instr(usrc);
               bool in_grp = false;
               for (unsigned k = 0; k < n_scaled; ++k) {
                  if (cands[members[k]].upd_instr == ui) {
                     in_grp = true;
                     break;
                  }
               }
               if (!in_grp) {
                  mul_dead = false;
                  break;
               }
            }
         }
         if (mul_dead)
            members[kept++] = members[m];
      }
      n_scaled = kept;

      if (n_scaled == 0 || (!companion_phi && n_scaled < 2))
         continue;

      const struct fp_mac_cand *rep = &cands[members[0]];

      /* Ensure `val` does not depend on any scaled phi we are about to remove. */
      bool val_ok = true;
      for (unsigned m = 0; m < n_scaled; ++m) {
         if (cands[members[m]].phi->def.index == rep->val.def->index) {
            val_ok = false;
            break;
         }
      }
      if (!val_ok)
         continue;

      nir_phi_instr *sum_phi = companion_phi;
      if (!sum_phi) {
         nir_builder b_pre = nir_builder_at(nir_after_block_before_jump(pre));
         nir_def *zero_f = nir_imm_float(&b_pre, 0.0f);

         sum_phi = nir_phi_instr_create(shader);
         nir_def_init(&sum_phi->instr, &sum_phi->def, 1, 32);
         nir_phi_instr_add_src(sum_phi, pre, zero_f);
         nir_instr_insert(nir_before_block(hdr), &sum_phi->instr);

         nir_builder b_upd =
            nir_builder_at(nir_after_block_before_jump(rep->update_blk));
         nir_def *val_def =
            rep->val.def->num_components == 1
               ? rep->val.def
               : nir_channel(&b_upd, rep->val.def, rep->val.comp);
         nir_def *sum_upd = nir_fadd(&b_upd, &sum_phi->def, val_def);
         nir_def_as_alu(sum_upd)->fp_math_ctrl = nir_fp_fast_math;

         nir_def *sum_latch = sum_upd;
         if (rep->join_blk) {
            nir_phi_instr *sum_join = nir_phi_instr_create(shader);
            nir_def_init(&sum_join->instr, &sum_join->def, 1, 32);
            nir_phi_instr_add_src(sum_join, rep->upd_pred, sum_upd);
            nir_phi_instr_add_src(sum_join, rep->skip_blk, &sum_phi->def);
            nir_instr_insert(nir_before_block(rep->join_blk),
                             &sum_join->instr);
            sum_latch = &sum_join->def;
         }
         add_phi_latch_src(sum_phi, latch, sum_latch);
      }

      for (unsigned m = 0; m < n_scaled; ++m) {
         struct fp_mac_cand *c = &cands[members[m]];
         c->grouped = true;

         nir_def *inv_def =
            nir_scalar_is_const(c->inv)
               ? nir_imm_float(&b_exit, nir_scalar_as_float(c->inv))
               : (c->inv.def->num_components == 1
                     ? c->inv.def
                     : nir_channel(&b_exit, c->inv.def, c->inv.comp));
         nir_def *res =
            def_is_const_pos_zero_f32(c->init)
               ? nir_fmul(&b_exit, inv_def, &sum_phi->def)
               : nir_ffma(&b_exit, inv_def, &sum_phi->def, c->init);
         if (nir_def_instr(res)->type == nir_instr_type_alu)
            nir_def_as_alu(res)->fp_math_ctrl = nir_fp_fast_math;

         nir_foreach_use_including_if_safe(src, &c->phi->def) {
            if (!nir_src_is_if(src)) {
               nir_instr *u = nir_src_use_instr(src);
               if (u == c->upd_instr ||
                   (c->join_phi && u == &c->join_phi->instr))
                  continue;
            }
            nir_src_rewrite(src, res);
         }

         nir_instr_remove(&c->phi->instr);
         if (c->join_phi)
            nir_instr_remove(&c->join_phi->instr);
         nir_instr_remove(c->upd_instr);
         progress = true;
      }
   }

   return progress;
}

static bool
def_is_free_or_used_outside_loop(nir_def *def, nir_loop *loop,
                                  nir_phi_instr *ignore_phi)
{
   nir_instr *di = nir_def_instr(def);
   if (di->type == nir_instr_type_load_const)
      return true;
   if (di->type == nir_instr_type_intrinsic &&
       nir_instr_as_intrinsic(di)->intrinsic == nir_intrinsic_load_preamble)
      return true;

   nir_foreach_use_including_if(src, def) {
      if (nir_src_is_if(src)) {
         if (!block_in_loop(nir_src_get_block(src), loop))
            return true;
         continue;
      }
      nir_instr *u = nir_src_use_instr(src);
      if (u == &ignore_phi->instr)
         continue;
      if (!block_in_loop(u->block, loop))
         return true;
   }
   return false;
}

/* Factor a loop-invariant multiplier out of a fast-math FP32 accumulator whose
 * FFMA multiplicand is a single-use in-loop `fmul(inv, x)`:
 *   acc = init;
 *   for (...) { [if (c)] acc = ffma(y, fmul(inv, x), acc); }
 * ->
 *   acc = base;   (0.0f when init == +0.0f, or `base` when init == inv * base)
 *   for (...) { [if (c)] acc = ffma(y, x, acc); }
 *   res = inv * acc;  (or ffma(inv, acc, init) when init is free/live-out)
 *
 * Eliminates one in-loop `fmul` per iteration per channel (e.g. PBR lighting
 * loops `lit += albedo * light_color * atten`) without adding loop phis or
 * extending register live ranges across the loop. */
static bool
factor_fp_loop_ffma_inv_mul(nir_shader *shader, nir_loop *loop)
{
   if (!fp_mac_allowed_for_shader(shader))
      return false;
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop) ||
       cf_list_has_any_loop(&loop->body))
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

   bool progress = false;
   nir_builder b_pre = nir_builder_at(nir_after_block_before_jump(pre));
   nir_builder b_exit = nir_builder_at(nir_after_phis(exit_blk));

   nir_foreach_phi(phi, hdr) {
      if (phi->def.num_components != 1 || phi->def.bit_size != 32)
         continue;

      nir_phi_src *ps_pre = nir_phi_get_src_from_block(phi, pre);
      nir_phi_src *ps_latch = nir_phi_get_src_from_block(phi, latch);
      if (!ps_pre || !ps_latch)
         continue;

      nir_def *latch_def = ps_latch->src.ssa;
      nir_instr *latch_instr = nir_def_instr(latch_def);
      nir_phi_instr *join_phi = NULL;
      nir_block *upd_pred = NULL;
      nir_def *upd_def = latch_def;

      if (latch_instr->type == nir_instr_type_phi) {
         join_phi = nir_instr_as_phi(latch_instr);
         nir_block *join_blk = join_phi->instr.block;
         if (join_blk == hdr || !block_in_loop(join_blk, loop) ||
             nir_block_num_preds(join_blk) != 2 ||
             !def_only_used_by_phi(&join_phi->def, phi))
            continue;

         nir_phi_src *s0 = NULL, *s1 = NULL;
         nir_foreach_phi_src(ps, join_phi) {
            if (!s0)
               s0 = ps;
            else if (!s1)
               s1 = ps;
            else {
               s0 = NULL;
               break;
            }
         }
         if (!s0 || !s1)
            continue;

         if (s0->src.ssa == &phi->def && s1->src.ssa != &phi->def) {
            upd_pred = s1->pred;
            upd_def = s1->src.ssa;
         } else if (s1->src.ssa == &phi->def && s0->src.ssa != &phi->def) {
            upd_pred = s0->pred;
            upd_def = s0->src.ssa;
         } else {
            continue;
         }

         if (!def_only_used_by_phi(upd_def, join_phi))
            continue;
      } else {
         if (!def_only_used_by_phi(upd_def, phi))
            continue;
      }

      nir_instr *upd_instr = nir_def_instr(upd_def);
      if (upd_instr->type != nir_instr_type_alu)
         continue;
      nir_block *update_blk = upd_instr->block;
      if (!block_in_loop(update_blk, loop))
         continue;
      if (join_phi) {
         if (!nir_block_dominates(update_blk, upd_pred))
            continue;
      } else {
         if (!nir_block_dominates(update_blk, latch))
            continue;
      }

      nir_alu_instr *alu = nir_instr_as_alu(upd_instr);
      if (alu->def.num_components != 1 || alu->def.bit_size != 32 ||
          alu->fp_math_ctrl != nir_fp_fast_math)
         continue;

      /* Match either:
       *  1. ffma(a, b, phi)
       *  2. fadd(phi, fmul(a, b))  (pre-FMA form before algebraic_late)
       * where one of (a, b) is a single-use in-loop fmul(inv, x). */
      nir_alu_instr *prod_alu = NULL;
      if (alu->op == nir_op_ffma) {
         nir_scalar s2 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[2].src.ssa, alu->src[2].swizzle[0]));
         if (!scalar_is_def(s2, &phi->def))
            continue;
         prod_alu = alu;
      } else if (alu->op == nir_op_fadd) {
         nir_scalar s0 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]));
         nir_scalar s1 = nir_scalar_chase_movs(
            nir_get_scalar(alu->src[1].src.ssa, alu->src[1].swizzle[0]));
         nir_def *term_def = NULL;
         if (scalar_is_def(s0, &phi->def) && !scalar_is_def(s1, &phi->def))
            term_def = alu->src[1].src.ssa;
         else if (scalar_is_def(s1, &phi->def) && !scalar_is_def(s0, &phi->def))
            term_def = alu->src[0].src.ssa;
         else
            continue;
         if (term_def->num_components != 1 || term_def->bit_size != 32 ||
             !list_is_singular(&term_def->uses))
            continue;
         nir_instr *ti = nir_def_instr(term_def);
         if (ti->type != nir_instr_type_alu || !block_in_loop(ti->block, loop))
            continue;
         nir_alu_instr *talu = nir_instr_as_alu(ti);
         if (talu->op != nir_op_fmul || talu->fp_math_ctrl != nir_fp_fast_math)
            continue;
         prod_alu = talu;
      } else {
         continue;
      }

      if (!fp_phi_only_used_by_update_join_and_outside(phi, upd_instr,
                                                       join_phi, loop,
                                                       exit_blk))
         continue;

      unsigned mul_src_idx = 2;
      nir_alu_instr *mul_alu = NULL;
      nir_scalar inv = {0}, var_x = {0};

      for (unsigned k = 0; k < 2; ++k) {
         nir_def *cand_def = prod_alu->src[k].src.ssa;
         if (cand_def == &phi->def)
            continue;
         nir_def *other_def = prod_alu->src[1 - k].src.ssa;
         if (other_def == &phi->def)
            continue;
         if (cand_def->num_components != 1 || cand_def->bit_size != 32 ||
             !list_is_singular(&cand_def->uses))
            continue;
         nir_instr *ci = nir_def_instr(cand_def);
         if (ci->type != nir_instr_type_alu || !block_in_loop(ci->block, loop))
            continue;
         nir_alu_instr *calu = nir_instr_as_alu(ci);
         if (calu->op != nir_op_fmul || calu->fp_math_ctrl != nir_fp_fast_math)
            continue;

         nir_scalar m0 = nir_scalar_chase_movs(
            nir_get_scalar(calu->src[0].src.ssa, calu->src[0].swizzle[0]));
         nir_scalar m1 = nir_scalar_chase_movs(
            nir_get_scalar(calu->src[1].src.ssa, calu->src[1].swizzle[0]));
         bool inv0 = nir_scalar_is_const(m0) || def_dominates_block(m0.def, pre);
         bool inv1 = nir_scalar_is_const(m1) || def_dominates_block(m1.def, pre);
         if (inv0 == inv1)
            continue;

         nir_scalar cand_inv = inv0 ? m0 : m1;
         nir_scalar cand_x = inv0 ? m1 : m0;
         if (cand_x.def == &phi->def)
            continue;
         if (nir_scalar_is_const(cand_inv) &&
             !isfinite(nir_scalar_as_float(cand_inv)))
            continue;

         mul_src_idx = k;
         mul_alu = calu;
         inv = cand_inv;
         var_x = cand_x;
         break;
      }

      if (!mul_alu)
         continue;

      /* Verify init handling without extending live ranges across the loop:
       *  A) init == +0.0f -> keep 0.0f, exit = inv * phi
       *  B) init == fmul(inv, base) -> init becomes base, exit = inv * phi
       *  C) init is const/preamble or already live past the loop ->
       *     init becomes 0.0f, exit = ffma(inv, phi, init) */
      nir_def *init_def = ps_pre->src.ssa;
      bool exit_adds_init = false;
      bool replace_init = false;
      nir_def *new_init_def = NULL;

      if (def_is_const_pos_zero_f32(init_def)) {
         exit_adds_init = false;
      } else {
         nir_scalar init_s = nir_scalar_chase_movs(nir_get_scalar(init_def, 0));
         bool matched_init_mul = false;
         if (nir_scalar_is_alu(init_s) &&
             nir_scalar_alu_op(init_s) == nir_op_fmul &&
             init_s.def->num_components == 1 &&
             nir_def_as_alu(init_s.def)->fp_math_ctrl == nir_fp_fast_math) {
            nir_alu_instr *ialu = nir_def_as_alu(init_s.def);
            nir_scalar im0 = nir_scalar_chase_movs(
               nir_get_scalar(ialu->src[0].src.ssa, ialu->src[0].swizzle[0]));
            nir_scalar im1 = nir_scalar_chase_movs(
               nir_get_scalar(ialu->src[1].src.ssa, ialu->src[1].swizzle[0]));
            nir_scalar base = {0};
            if (nir_scalar_equal(im0, inv)) {
               base = im1;
               matched_init_mul = true;
            } else if (nir_scalar_equal(im1, inv)) {
               base = im0;
               matched_init_mul = true;
            }
            if (matched_init_mul &&
                (nir_scalar_is_const(base) ||
                 def_dominates_block(base.def, pre))) {
               new_init_def =
                  nir_scalar_is_const(base)
                     ? nir_imm_float(&b_pre, nir_scalar_as_float(base))
                     : (base.def->num_components == 1
                           ? base.def
                           : nir_channel(&b_pre, base.def, base.comp));
               replace_init = true;
               exit_adds_init = false;
            } else {
               matched_init_mul = false;
            }
         }
         if (!matched_init_mul) {
            if (!def_is_free_or_used_outside_loop(init_def, loop, phi))
               continue;
            new_init_def = nir_imm_float(&b_pre, 0.0f);
            replace_init = true;
            exit_adds_init = true;
         }
      }

      if (replace_init)
         nir_src_rewrite(&ps_pre->src, new_init_def);

      nir_src_rewrite(&prod_alu->src[mul_src_idx].src, var_x.def);
      prod_alu->src[mul_src_idx].swizzle[0] = var_x.comp;

      nir_def *inv_def =
         nir_scalar_is_const(inv)
            ? nir_imm_float(&b_exit, nir_scalar_as_float(inv))
            : (inv.def->num_components == 1
                  ? inv.def
                  : nir_channel(&b_exit, inv.def, inv.comp));
      nir_def *res =
         exit_adds_init ? nir_ffma(&b_exit, inv_def, &phi->def, init_def)
                        : nir_fmul(&b_exit, inv_def, &phi->def);
      if (nir_def_instr(res)->type == nir_instr_type_alu)
         nir_def_as_alu(res)->fp_math_ctrl = nir_fp_fast_math;

      nir_instr *res_instr = nir_def_instr(res);
      nir_foreach_use_including_if_safe(src, &phi->def) {
         if (!nir_src_is_if(src)) {
            nir_instr *u = nir_src_use_instr(src);
            if (u == upd_instr || u == res_instr ||
                (join_phi && u == &join_phi->instr))
               continue;
         }
         nir_src_rewrite(src, res);
      }

      nir_instr_remove(&mul_alu->instr);
      progress = true;
   }

   return progress;
}

static bool
phi_only_used_by_single_in_loop_and_outside(nir_phi_instr *phi,
                                             nir_instr *in_user,
                                             nir_loop *loop,
                                             nir_block *exit_blk)
{
   unsigned in_uses = 0, out_uses = 0;
   nir_foreach_use_including_if(src, &phi->def) {
      if (nir_src_is_if(src)) {
         if (block_in_loop(nir_src_get_block(src), loop))
            return false;
         if (!nir_block_dominates(exit_blk, nir_src_get_block(src)))
            return false;
         out_uses++;
         continue;
      }
      nir_instr *u = nir_src_use_instr(src);
      if (block_in_loop(u->block, loop)) {
         if (u != in_user || ++in_uses > 1)
            return false;
      } else {
         if (!nir_block_dominates(exit_blk, u->block))
            return false;
         out_uses++;
      }
   }
   return in_uses == 1 && out_uses >= 1;
}

static nir_def *
find_top_tested_unit_trip_count(nir_loop *loop, nir_block *pre, nir_block *hdr,
                                nir_block *body)
{
   /* Match brk_if from match_simple_top_tested_loop_structural(). */
   struct exec_node *n0 = exec_list_get_head_raw(&loop->body);
   nir_if *brk_if = nir_cf_node_as_if(exec_node_data(nir_cf_node, n0->next, node));
   nir_block *tb = nir_cf_node_as_block(
      exec_node_data(nir_cf_node, exec_list_get_head(&brk_if->then_list), node));
   const bool then_breaks = nir_block_ends_in_break(tb);

   nir_def *fallback_iv = NULL;

   nir_foreach_phi(phi, hdr) {
      if (phi->def.num_components != 1 || phi->def.bit_size != 32)
         continue;
      nir_phi_src *ps_pre = nir_phi_get_src_from_block(phi, pre);
      nir_phi_src *ps_body = nir_phi_get_src_from_block(phi, body);
      if (!ps_pre || !ps_body)
         continue;

      /* Require iv starts at 0 and increments by +1 unconditionally in body. */
      if (!scalar_is_const_val(nir_get_scalar(ps_pre->src.ssa, 0), 0, 32))
         continue;

      nir_instr *ni = nir_def_instr(ps_body->src.ssa);
      if (ni->block != body || ni->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *nalu = nir_instr_as_alu(ni);
      if (nalu->op != nir_op_iadd || nalu->def.num_components != 1 ||
          nalu->def.bit_size != 32)
         continue;

      nir_scalar s0 = nir_scalar_chase_movs(
         nir_get_scalar(nalu->src[0].src.ssa, nalu->src[0].swizzle[0]));
      nir_scalar s1 = nir_scalar_chase_movs(
         nir_get_scalar(nalu->src[1].src.ssa, nalu->src[1].swizzle[0]));
      bool step_one =
         (scalar_is_def(s0, &phi->def) && scalar_is_const_val(s1, 1, 32)) ||
         (scalar_is_def(s1, &phi->def) && scalar_is_const_val(s0, 1, 32));
      if (!step_one)
         continue;

      if (!fallback_iv)
         fallback_iv = &phi->def;

      /* Prefer the loop-invariant unsigned limit directly when exit condition
       * is `iv >= limit` (breaks when then_breaks) or `iv < limit` (breaks in
       * else arm), avoiding any live-range extension of `iv` and enabling CSE
       * with post-loop `u2f32(limit)`. */
      nir_scalar cond = nir_scalar_chase_movs(
         nir_get_scalar(brk_if->condition.ssa, 0));
      if (nir_scalar_is_alu(cond) && cond.def->num_components == 1) {
         nir_alu_instr *calu = nir_def_as_alu(cond.def);
         if ((then_breaks && calu->op == nir_op_uge) ||
             (!then_breaks && calu->op == nir_op_ult)) {
            nir_scalar c0 = nir_scalar_chase_movs(
               nir_get_scalar(calu->src[0].src.ssa, calu->src[0].swizzle[0]));
            nir_scalar c1 = nir_scalar_chase_movs(
               nir_get_scalar(calu->src[1].src.ssa, calu->src[1].swizzle[0]));
            if (scalar_is_def(c0, &phi->def) && c1.def->num_components == 1 &&
                (nir_scalar_is_const(c1) || def_dominates_block(c1.def, pre)))
               return c1.def;
         }
      }
   }

   return fallback_iv;
}

/* Hoist an unconditional loop-invariant additive bias out of a counted
 * top-tested fast-math FP32 reduction:
 *
 *   for (uint i = 0; i < N; i++) {
 *      acc += fma(a, b, inv_c);   // or acc = fma(a, b, acc + inv_c)
 *                                 // or acc += x + inv_c
 *   }
 * ->
 *   for (uint i = 0; i < N; i++) {
 *      acc = fma(a, b, acc);      // or acc += x
 *   }
 *   acc_out = fma(float(iters), inv_c, acc);
 *
 * Eliminates 1 FP32 add per iteration with zero new loop phis and zero
 * register-pressure growth. */
static bool
hoist_fp_loop_add_bias(nir_shader *shader, nir_loop *loop)
{
   if (!fp_mac_allowed_for_shader(shader))
      return false;

   nir_block *hdr = NULL, *body = NULL, *exit_blk = NULL;
   if (!match_simple_top_tested_loop(loop, &hdr, &body, &exit_blk))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   if (nir_block_ends_in_jump(pre) || nir_block_is_unreachable(exit_blk))
      return false;

   nir_def *iters_def = find_top_tested_unit_trip_count(loop, pre, hdr, body);
   if (!iters_def)
      return false;

   bool progress = false;
   nir_def *iters_f = NULL;
   nir_builder b_exit = nir_builder_at(nir_after_phis(exit_blk));

   nir_foreach_phi(phi, hdr) {
      if (phi->def.num_components != 1 || phi->def.bit_size != 32)
         continue;

      nir_phi_src *ps_pre = nir_phi_get_src_from_block(phi, pre);
      nir_phi_src *ps_body = nir_phi_get_src_from_block(phi, body);
      if (!ps_pre || !ps_body)
         continue;

      nir_def *upd_def = ps_body->src.ssa;
      if (!list_is_singular(&upd_def->uses))
         continue;

      nir_instr *upd_instr = nir_def_instr(upd_def);
      if (upd_instr->block != body || upd_instr->type != nir_instr_type_alu)
         continue;

      nir_alu_instr *upd = nir_instr_as_alu(upd_instr);
      if (upd->def.num_components != 1 || upd->def.bit_size != 32 ||
          upd->fp_math_ctrl != nir_fp_fast_math)
         continue;

      nir_alu_instr *inner = NULL;
      nir_instr *phi_in_user = NULL;
      nir_scalar inv_c = {0};
      nir_scalar fa = {0}, fb = {0}, var = {0};
      bool is_fma = false;

      if (upd->op == nir_op_fadd) {
         nir_scalar u0 = nir_scalar_chase_movs(
            nir_get_scalar(upd->src[0].src.ssa, upd->src[0].swizzle[0]));
         nir_scalar u1 = nir_scalar_chase_movs(
            nir_get_scalar(upd->src[1].src.ssa, upd->src[1].swizzle[0]));

         if (scalar_is_def(u0, &phi->def) || scalar_is_def(u1, &phi->def)) {
            /* Shape 1: fadd(phi, ffma(a, b, inv_c))
             * Shape 3a: fadd(phi, fadd(var, inv_c)) */
            nir_scalar other = scalar_is_def(u0, &phi->def) ? u1 : u0;
            if (!nir_scalar_is_alu(other) || other.def->num_components != 1 ||
                other.def->bit_size != 32 || !list_is_singular(&other.def->uses))
               continue;
            nir_alu_instr *in_alu = nir_def_as_alu(other.def);
            if (in_alu->instr.block != body ||
                in_alu->fp_math_ctrl != nir_fp_fast_math)
               continue;

            if (in_alu->op == nir_op_ffma) {
               nir_scalar a = nir_scalar_chase_movs(
                  nir_get_scalar(in_alu->src[0].src.ssa, in_alu->src[0].swizzle[0]));
               nir_scalar b = nir_scalar_chase_movs(
                  nir_get_scalar(in_alu->src[1].src.ssa, in_alu->src[1].swizzle[0]));
               nir_scalar c = nir_scalar_chase_movs(
                  nir_get_scalar(in_alu->src[2].src.ssa, in_alu->src[2].swizzle[0]));
               if (scalar_is_def(a, &phi->def) || scalar_is_def(b, &phi->def) ||
                   scalar_is_def(c, &phi->def))
                  continue;
               if (!nir_scalar_is_const(c) && !def_dominates_block(c.def, pre))
                  continue;
               inner = in_alu;
               phi_in_user = &upd->instr;
               inv_c = c;
               fa = a;
               fb = b;
               is_fma = true;
            } else if (in_alu->op == nir_op_fadd) {
               nir_scalar a = nir_scalar_chase_movs(
                  nir_get_scalar(in_alu->src[0].src.ssa, in_alu->src[0].swizzle[0]));
               nir_scalar b = nir_scalar_chase_movs(
                  nir_get_scalar(in_alu->src[1].src.ssa, in_alu->src[1].swizzle[0]));
               if (scalar_is_def(a, &phi->def) || scalar_is_def(b, &phi->def))
                  continue;
               bool inv0 = nir_scalar_is_const(a) || def_dominates_block(a.def, pre);
               bool inv1 = nir_scalar_is_const(b) || def_dominates_block(b.def, pre);
               if (inv0 == inv1)
                  continue;
               inner = in_alu;
               phi_in_user = &upd->instr;
               inv_c = inv0 ? a : b;
               var = inv0 ? b : a;
               is_fma = false;
            } else {
               continue;
            }
         } else {
            /* Shape 3b: fadd(fadd(phi, inv_c), var) */
            for (unsigned s = 0; s < 2 && !inner; ++s) {
               nir_scalar cand = s == 0 ? u0 : u1;
               nir_scalar rem = s == 0 ? u1 : u0;
               if (!nir_scalar_is_alu(cand) || cand.def->num_components != 1 ||
                   cand.def->bit_size != 32 || !list_is_singular(&cand.def->uses))
                  continue;
               nir_alu_instr *in_alu = nir_def_as_alu(cand.def);
               if (in_alu->instr.block != body || in_alu->op != nir_op_fadd ||
                   in_alu->fp_math_ctrl != nir_fp_fast_math)
                  continue;
               nir_scalar a = nir_scalar_chase_movs(
                  nir_get_scalar(in_alu->src[0].src.ssa, in_alu->src[0].swizzle[0]));
               nir_scalar b = nir_scalar_chase_movs(
                  nir_get_scalar(in_alu->src[1].src.ssa, in_alu->src[1].swizzle[0]));
               nir_scalar c = {0};
               if (scalar_is_def(a, &phi->def) && !scalar_is_def(b, &phi->def))
                  c = b;
               else if (scalar_is_def(b, &phi->def) && !scalar_is_def(a, &phi->def))
                  c = a;
               else
                  continue;
               if (!nir_scalar_is_const(c) && !def_dominates_block(c.def, pre))
                  continue;
               if (nir_scalar_is_const(rem) || def_dominates_block(rem.def, pre) ||
                   scalar_is_def(rem, &phi->def))
                  continue;
               inner = in_alu;
               phi_in_user = &in_alu->instr;
               inv_c = c;
               var = rem;
               is_fma = false;
            }
            if (!inner)
               continue;
         }
      } else if (upd->op == nir_op_ffma) {
         /* Shape 2: ffma(a, b, fadd(phi, inv_c)) */
         nir_scalar a = nir_scalar_chase_movs(
            nir_get_scalar(upd->src[0].src.ssa, upd->src[0].swizzle[0]));
         nir_scalar b = nir_scalar_chase_movs(
            nir_get_scalar(upd->src[1].src.ssa, upd->src[1].swizzle[0]));
         nir_scalar c = nir_scalar_chase_movs(
            nir_get_scalar(upd->src[2].src.ssa, upd->src[2].swizzle[0]));
         if (scalar_is_def(a, &phi->def) || scalar_is_def(b, &phi->def))
            continue;
         if (!nir_scalar_is_alu(c) || c.def->num_components != 1 ||
             c.def->bit_size != 32 || !list_is_singular(&c.def->uses))
            continue;
         nir_alu_instr *in_alu = nir_def_as_alu(c.def);
         if (in_alu->instr.block != body || in_alu->op != nir_op_fadd ||
             in_alu->fp_math_ctrl != nir_fp_fast_math)
            continue;
         nir_scalar ia = nir_scalar_chase_movs(
            nir_get_scalar(in_alu->src[0].src.ssa, in_alu->src[0].swizzle[0]));
         nir_scalar ib = nir_scalar_chase_movs(
            nir_get_scalar(in_alu->src[1].src.ssa, in_alu->src[1].swizzle[0]));
         nir_scalar bias = {0};
         if (scalar_is_def(ia, &phi->def) && !scalar_is_def(ib, &phi->def))
            bias = ib;
         else if (scalar_is_def(ib, &phi->def) && !scalar_is_def(ia, &phi->def))
            bias = ia;
         else
            continue;
         if (!nir_scalar_is_const(bias) && !def_dominates_block(bias.def, pre))
            continue;
         inner = in_alu;
         phi_in_user = &in_alu->instr;
         inv_c = bias;
         fa = a;
         fb = b;
         is_fma = true;
      } else {
         continue;
      }

      if (nir_scalar_is_const(inv_c)) {
         float fv = nir_scalar_as_float(inv_c);
         if (!isfinite(fv) || fv == 0.0f)
            continue;
      }

      if (!phi_only_used_by_single_in_loop_and_outside(phi, phi_in_user, loop,
                                                       exit_blk))
         continue;

      /* Emit replacement update in `body` right before `upd`. */
      nir_builder b_upd = nir_builder_at(nir_before_instr(&upd->instr));
      nir_def *new_upd = NULL;
      if (is_fma) {
         nir_def *ad =
            nir_scalar_is_const(fa)
               ? nir_imm_float(&b_upd, nir_scalar_as_float(fa))
               : (fa.def->num_components == 1
                     ? fa.def
                     : nir_channel(&b_upd, fa.def, fa.comp));
         nir_def *bd =
            nir_scalar_is_const(fb)
               ? nir_imm_float(&b_upd, nir_scalar_as_float(fb))
               : (fb.def->num_components == 1
                     ? fb.def
                     : nir_channel(&b_upd, fb.def, fb.comp));
         new_upd = nir_ffma(&b_upd, ad, bd, &phi->def);
      } else {
         nir_def *vd = var.def->num_components == 1
                          ? var.def
                          : nir_channel(&b_upd, var.def, var.comp);
         new_upd = nir_fadd(&b_upd, &phi->def, vd);
      }
      if (nir_def_instr(new_upd)->type == nir_instr_type_alu)
         nir_def_as_alu(new_upd)->fp_math_ctrl = nir_fp_fast_math;

      /* Emit post-loop bias addition `ffma(u2f32(iters), inv_c, phi)` once. */
      if (!iters_f)
         iters_f = nir_u2f32(&b_exit, iters_def);
      nir_def *inv_def =
         nir_scalar_is_const(inv_c)
            ? nir_imm_float(&b_exit, nir_scalar_as_float(inv_c))
            : (inv_c.def->num_components == 1
                  ? inv_c.def
                  : nir_channel(&b_exit, inv_c.def, inv_c.comp));
      nir_def *res = nir_ffma(&b_exit, iters_f, inv_def, &phi->def);
      if (nir_def_instr(res)->type == nir_instr_type_alu)
         nir_def_as_alu(res)->fp_math_ctrl = nir_fp_fast_math;

      /* Rewrite outside-loop uses of `phi` to `res`, keeping `new_upd` and
       * `res` themselves pointing at `phi`. */
      nir_instr *res_instr = nir_def_instr(res);
      nir_instr *new_upd_instr = nir_def_instr(new_upd);
      nir_foreach_use_including_if_safe(src, &phi->def) {
         if (!nir_src_is_if(src)) {
            nir_instr *u = nir_src_use_instr(src);
            if (u == new_upd_instr || u == res_instr || u == phi_in_user)
               continue;
         }
         nir_src_rewrite(src, res);
      }

      nir_src_rewrite(&ps_body->src, new_upd);
      nir_instr_remove(&upd->instr);
      nir_instr_remove(&inner->instr);
      progress = true;
   }

   return progress;
}

static bool
scalar_comp_used_elsewhere_in_loop(nir_scalar s, nir_instr *ignore_instr,
                                   nir_loop *loop)
{
   if (nir_scalar_is_const(s))
      return false;

   nir_foreach_use_including_if(src, s.def) {
      if (nir_src_is_if(src)) {
         if (block_in_loop(nir_src_get_block(src), loop))
            return true;
         continue;
      }
      nir_instr *u = nir_src_use_instr(src);
      if (u == ignore_instr || !block_in_loop(u->block, loop))
         continue;
      if (u->type != nir_instr_type_alu)
         return true;
      nir_alu_instr *ualu = nir_instr_as_alu(u);
      nir_alu_src *asrc = container_of(src, nir_alu_src, src);
      unsigned src_idx = asrc - ualu->src;
      unsigned ncomp = nir_ssa_alu_instr_src_components(ualu, src_idx);
      for (unsigned c = 0; c < ncomp; ++c) {
         if (asrc->swizzle[c] == s.comp)
            return true;
      }
   }
   return false;
}

static bool
is_uniform_reg_def(nir_def *def)
{
   nir_instr *instr = nir_def_instr(def);
   if (instr->type != nir_instr_type_intrinsic)
      return false;
   switch (nir_instr_as_intrinsic(instr)->intrinsic) {
   case nir_intrinsic_load_preamble:
   case nir_intrinsic_load_push_constant:
   case nir_intrinsic_load_ubo:
      return true;
   default:
      return false;
   }
}

static nir_scalar
chase_in_loop_movs(nir_scalar s, nir_loop *loop, nir_instr **user)
{
   while (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_mov &&
          s.def->num_components == 1 && list_is_singular(&s.def->uses) &&
          block_in_loop(nir_def_instr(s.def)->block, loop)) {
      nir_alu_instr *mov = nir_def_as_alu(s.def);
      *user = &mov->instr;
      s = nir_get_scalar(mov->src[0].src.ssa, mov->src[0].swizzle[s.comp]);
   }
   return s;
}

/* Unwrap optional single-use in-loop movs and fast-math fneg on an fadd
 * operand so both `(inv_a - var) * inv_w` and `(var - inv_a) * inv_w` work. */
static bool
match_inv_addend(nir_scalar s, nir_block *pre, nir_loop *loop,
                 nir_instr *add_instr, nir_scalar *out_inv,
                 nir_instr **out_user, nir_alu_instr **out_fneg)
{
   nir_instr *user = add_instr;
   s = chase_in_loop_movs(s, loop, &user);
   if (nir_scalar_is_const(s) || def_dominates_block(s.def, pre)) {
      *out_inv = s;
      *out_user = user;
      *out_fneg = NULL;
      return true;
   }
   if (nir_scalar_is_alu(s) && nir_scalar_alu_op(s) == nir_op_fneg &&
       s.def->num_components == 1 && s.def->bit_size == 32 &&
       list_is_singular(&s.def->uses)) {
      nir_alu_instr *fneg = nir_def_as_alu(s.def);
      if (fneg->fp_math_ctrl == nir_fp_fast_math &&
          block_in_loop(fneg->instr.block, loop)) {
         nir_instr *fneg_user = &fneg->instr;
         nir_scalar inner = chase_in_loop_movs(
            nir_get_scalar(fneg->src[0].src.ssa, fneg->src[0].swizzle[0]),
            loop, &fneg_user);
         if (nir_scalar_is_const(inner) || def_dominates_block(inner.def, pre)) {
            *out_inv = inner;
            *out_user = fneg_user;
            *out_fneg = fneg;
            return true;
         }
      }
   }
   return false;
}

static bool
hoist_affine_scale_in_block(nir_shader *shader, nir_loop *loop,
                            nir_block *pre, nir_block *blk)
{
   bool progress = false;

   nir_foreach_instr_safe(instr, blk) {
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *mul = nir_instr_as_alu(instr);
      if (mul->op != nir_op_fmul || mul->def.num_components != 1 ||
          mul->def.bit_size != 32 || mul->fp_math_ctrl != nir_fp_fast_math)
         continue;

      nir_scalar ms0 = nir_scalar_chase_movs(
         nir_get_scalar(mul->src[0].src.ssa, mul->src[0].swizzle[0]));
      nir_scalar ms1 = nir_scalar_chase_movs(
         nir_get_scalar(mul->src[1].src.ssa, mul->src[1].swizzle[0]));

      bool inv0 = nir_scalar_is_const(ms0) || def_dominates_block(ms0.def, pre);
      bool inv1 = nir_scalar_is_const(ms1) || def_dominates_block(ms1.def, pre);
      if (inv0 == inv1)
         continue;

      nir_scalar inv_w = inv0 ? ms0 : ms1;
      nir_scalar other = inv0 ? ms1 : ms0;
      if (nir_scalar_is_const(inv_w) && !isfinite(nir_scalar_as_float(inv_w)))
         continue;

      if (!nir_scalar_is_alu(other) || nir_scalar_alu_op(other) != nir_op_fadd)
         continue;

      nir_alu_instr *add = nir_def_as_alu(other.def);
      if (add->def.num_components != 1 || add->def.bit_size != 32 ||
          add->fp_math_ctrl != nir_fp_fast_math ||
          !list_is_singular(&add->def.uses) ||
          !block_in_loop(add->instr.block, loop))
         continue;

      nir_scalar as0 =
         nir_get_scalar(add->src[0].src.ssa, add->src[0].swizzle[0]);
      nir_scalar as1 =
         nir_get_scalar(add->src[1].src.ssa, add->src[1].swizzle[0]);

      nir_scalar inv_a0, inv_a1;
      nir_instr *user0 = NULL, *user1 = NULL;
      nir_alu_instr *fneg0 = NULL, *fneg1 = NULL;
      bool ainv0 = match_inv_addend(as0, pre, loop, &add->instr, &inv_a0,
                                    &user0, &fneg0);
      bool ainv1 = match_inv_addend(as1, pre, loop, &add->instr, &inv_a1,
                                    &user1, &fneg1);
      if (ainv0 == ainv1)
         continue;

      nir_scalar inv_a = ainv0 ? inv_a0 : inv_a1;
      nir_instr *inv_a_user = ainv0 ? user0 : user1;
      nir_alu_instr *inv_a_fneg = ainv0 ? fneg0 : fneg1;
      nir_scalar var = nir_scalar_chase_movs(ainv0 ? as1 : as0);

      /* Require zero net GPR live-in growth and no new loop-live mov_imm:
       * `inv_a` must be a non-constant, non-uniform-reg value with no other
       * uses of its component inside the loop so `inv_a * inv_w` replaces
       * `inv_a` 1-for-1 across the loop live-in set. Constant `inv_a` (even
       * with constant `inv_w`) can turn inline immediates into a loop-live
       * `mov_imm` GPR in `ffma`. */
      if (nir_scalar_is_const(inv_a) || is_uniform_reg_def(inv_a.def) ||
          scalar_comp_used_elsewhere_in_loop(inv_a, inv_a_user, loop))
         continue;

      /* Hoist out of directly enclosing parent loops as well when both
       * `inv_a` and `inv_w` remain invariant and `inv_a` stays exclusive. */
      nir_block *target_pre = pre;
      for (nir_cf_node *p = loop->cf_node.parent;
           p && p->type == nir_cf_node_loop; p = p->parent) {
         nir_loop *outer = nir_cf_node_as_loop(p);
         if (!nir_loop_has_back_edge(outer) ||
             nir_loop_has_continue_construct(outer))
            break;
         nir_block *opre = nir_loop_predecessor_block(outer);
         if (nir_block_is_unreachable(opre) || nir_block_ends_in_jump(opre))
            break;
         bool w_ok =
            nir_scalar_is_const(inv_w) || def_dominates_block(inv_w.def, opre);
         bool a_ok = def_dominates_block(inv_a.def, opre);
         if (!w_ok || !a_ok ||
             scalar_comp_used_elsewhere_in_loop(inv_a, inv_a_user, outer))
            break;
         target_pre = opre;
      }

      nir_builder b_pre =
         nir_builder_at(nir_after_block_before_jump(target_pre));
      nir_def *a_pre =
         inv_a.def->num_components == 1
            ? inv_a.def
            : nir_channel(&b_pre, inv_a.def, inv_a.comp);
      if (inv_a_fneg) {
         a_pre = nir_fneg(&b_pre, a_pre);
         if (nir_def_instr(a_pre)->type == nir_instr_type_alu)
            nir_def_as_alu(a_pre)->fp_math_ctrl = nir_fp_fast_math;
      }
      nir_def *w_pre =
         nir_scalar_is_const(inv_w)
            ? nir_imm_float(&b_pre, nir_scalar_as_float(inv_w))
            : (inv_w.def->num_components == 1
                  ? inv_w.def
                  : nir_channel(&b_pre, inv_w.def, inv_w.comp));
      nir_def *pre_prod = nir_fmul(&b_pre, a_pre, w_pre);
      if (nir_def_instr(pre_prod)->type == nir_instr_type_alu)
         nir_def_as_alu(pre_prod)->fp_math_ctrl = nir_fp_fast_math;

      nir_builder b_mul = nir_builder_at(nir_before_instr(&mul->instr));
      nir_def *var_def =
         var.def->num_components == 1
            ? var.def
            : nir_channel(&b_mul, var.def, var.comp);
      nir_def *w_def =
         nir_scalar_is_const(inv_w)
            ? nir_imm_float(&b_mul, nir_scalar_as_float(inv_w))
            : (inv_w.def->num_components == 1
                  ? inv_w.def
                  : nir_channel(&b_mul, inv_w.def, inv_w.comp));
      nir_def *fma = nir_ffma(&b_mul, var_def, w_def, pre_prod);
      if (nir_def_instr(fma)->type == nir_instr_type_alu)
         nir_def_as_alu(fma)->fp_math_ctrl = nir_fp_fast_math;

      nir_def_rewrite_uses(&mul->def, fma);
      nir_instr_remove(&mul->instr);
      if (list_is_empty(&add->def.uses))
         nir_instr_remove(&add->instr);
      if (inv_a_fneg && list_is_empty(&inv_a_fneg->def.uses))
         nir_instr_remove(&inv_a_fneg->instr);
      progress = true;
   }

   return progress;
}

static bool
hoist_affine_scale_in_cf_list(nir_shader *shader, nir_loop *loop,
                              nir_block *pre, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         progress |= hoist_affine_scale_in_block(shader, loop, pre,
                                                 nir_cf_node_as_block(node));
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= hoist_affine_scale_in_cf_list(shader, loop, pre,
                                                   &nif->then_list);
         progress |= hoist_affine_scale_in_cf_list(shader, loop, pre,
                                                   &nif->else_list);
      }
   }
   return progress;
}

/* Distribute fast-math FP32 loop-invariant scaling over a single-use
 * loop-invariant addend inside loops:
 *   fmul(fadd(inv_a, var), inv_w)  ->  ffma(var, inv_w, inv_a * inv_w)
 * hoisting `inv_a * inv_w` to the outermost enclosing loop preheader where
 * both operands are invariant and `inv_a` has no other in-loop uses (zero
 * net register-pressure growth, strictly -1 FP ALU op per loop iteration). */
static bool
hoist_loop_invariant_affine_scale(nir_shader *shader, nir_loop *loop)
{
   if (!fp_mac_allowed_for_shader(shader))
      return false;
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);
   if (nir_block_is_unreachable(pre) || nir_block_ends_in_jump(pre))
      return false;

   return hoist_affine_scale_in_cf_list(shader, loop, pre, &loop->body);
}

static bool
cf_list_has_affine_scale_cand(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            if (instr->type != nir_instr_type_alu)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (alu->op != nir_op_fmul || alu->def.num_components != 1 ||
                alu->def.bit_size != 32 ||
                alu->fp_math_ctrl != nir_fp_fast_math)
               continue;
            for (unsigned s = 0; s < 2; ++s) {
               nir_scalar sc = nir_scalar_chase_movs(
                  nir_get_scalar(alu->src[s].src.ssa, alu->src[s].swizzle[0]));
               if (nir_scalar_is_alu(sc) &&
                   nir_scalar_alu_op(sc) == nir_op_fadd &&
                   sc.def->num_components == 1 && sc.def->bit_size == 32 &&
                   nir_def_as_alu(sc.def)->fp_math_ctrl == nir_fp_fast_math &&
                   list_is_singular(&sc.def->uses))
                  return true;
            }
         }
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_affine_scale_cand(&nif->then_list) ||
             cf_list_has_affine_scale_cand(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
is_same_block_add_child(const nir_alu_src *src, const nir_block *blk)
{
   if (src->swizzle[0] != 0)
      return false;
   nir_def *def = src->src.ssa;
   nir_instr *instr = nir_def_instr(def);
   nir_alu_instr *child = NULL;
   return instr->block == blk && list_is_singular(&def->uses) &&
          is_scalar_iadd32_or_imad0(instr, &child);
}

static bool
loop_has_mac_or_add_candidate(nir_loop *loop)
{
   if (!nir_loop_has_back_edge(loop) || nir_loop_has_continue_construct(loop))
      return false;

   nir_block *pre = nir_loop_predecessor_block(loop);

   /* 1. Candidate for hoist_loop_invariant_iadd_terms(): reaching >= 3 terms
    *    requires a direct-block scalar 32-bit iadd/imad0 with at least one
    *    single-use same-block iadd/imad0 child operand. */
   if (!nir_block_ends_in_jump(pre)) {
      foreach_list_typed(nir_cf_node, node, node, &loop->body) {
         if (node->type != nir_cf_node_block)
            continue;
         nir_block *blk = nir_cf_node_as_block(node);
         nir_foreach_instr(instr, blk) {
            nir_alu_instr *alu = NULL;
            if (!is_scalar_iadd32_or_imad0(instr, &alu))
               continue;
            if (alu->op == nir_op_iadd) {
               if (is_same_block_add_child(&alu->src[0], blk) ||
                   is_same_block_add_child(&alu->src[1], blk))
                  return true;
            } else if (is_same_block_add_child(&alu->src[2], blk)) {
               return true;
            }
         }
      }
   }

   /* 2. Candidate for factor_loop_mac_reductions(): simple top-tested loop
    *    with a scalar 16/32-bit header phi matching match_mac_update(). */
   nir_block *hdr = NULL, *body = NULL, *exit_blk = NULL;
   if (match_simple_top_tested_loop_structural(loop, &hdr, &body, &exit_blk)) {
      nir_foreach_phi(phi, hdr) {
         const unsigned bit_size = phi->def.bit_size;
         if (phi->def.num_components != 1 ||
             (bit_size != 16 && bit_size != 32))
            continue;
         nir_phi_src *ps_pre = nir_phi_get_src_from_block(phi, pre);
         nir_phi_src *ps_body = nir_phi_get_src_from_block(phi, body);
         if (!ps_pre || !ps_body)
            continue;
         struct mac_update upd;
         if (match_mac_update(ps_body->src.ssa, &phi->def, body, &upd))
            return true;
      }
   }

   /* 3. Candidate for reassoc_unrolled_abel_chain(): header with 2 preds,
    *    non-jumping latch, and a scalar 16/32-bit header phi whose latch iadd
    *    takes two same-bit-size scalar latch iadds (required for steps >= 2). */
   nir_block *header = nir_loop_first_block(loop);
   nir_block *latch = nir_loop_last_block(loop);
   if (nir_block_num_preds(header) == 2 && !nir_block_ends_in_jump(latch)) {
      nir_foreach_phi(phi, header) {
         const unsigned bit_size = phi->def.bit_size;
         if (phi->def.num_components != 1 ||
             (bit_size != 16 && bit_size != 32))
            continue;
         nir_phi_src *bs = nir_phi_get_src_from_block(phi, latch);
         if (!bs)
            continue;
         nir_scalar wa, wb, tmp0, tmp1;
         if (is_scalar_iadd_in_block(bs->src.ssa, latch, bit_size, &wa, &wb) &&
             wa.comp == 0 && wb.comp == 0 &&
             is_scalar_iadd_in_block(wa.def, latch, bit_size, &tmp0, &tmp1) &&
             is_scalar_iadd_in_block(wb.def, latch, bit_size, &tmp0, &tmp1))
            return true;
      }
   }

   /* 4. Candidate for factor_fp_loop_mac_reductions(): >= 2 scalar 32-bit
    *    header phis with fast-math ffma/fadd updates (direct or via join phi). */
   if (nir_block_num_preds(header) == 2 && !nir_block_ends_in_jump(latch) &&
       !nir_block_ends_in_jump(pre)) {
      unsigned fp_phis = 0;
      nir_foreach_phi(phi, header) {
         if (phi->def.num_components != 1 || phi->def.bit_size != 32)
            continue;
         nir_phi_src *bs = nir_phi_get_src_from_block(phi, latch);
         if (!bs)
            continue;
         nir_instr *li = nir_def_instr(bs->src.ssa);
         if (li->type == nir_instr_type_phi) {
            nir_phi_instr *jp = nir_instr_as_phi(li);
            nir_instr *upd = NULL;
            nir_foreach_phi_src(jps, jp) {
               if (jps->src.ssa != &phi->def)
                  upd = nir_def_instr(jps->src.ssa);
            }
            li = upd;
         }
         if (li && li->type == nir_instr_type_alu) {
            nir_alu_instr *alu = nir_instr_as_alu(li);
            if ((alu->op == nir_op_ffma || alu->op == nir_op_fadd) &&
                alu->fp_math_ctrl == nir_fp_fast_math) {
               unsigned nsrc = alu->op == nir_op_ffma ? 3u : 2u;
               for (unsigned k = 0; k < nsrc; ++k) {
                  nir_instr *si = nir_def_instr(alu->src[k].src.ssa);
                  if (si->type == nir_instr_type_alu) {
                     nir_op sop = nir_instr_as_alu(si)->op;
                     if (sop == nir_op_fmul || sop == nir_op_fadd ||
                         sop == nir_op_ffma)
                        return true;
                  }
               }
               if (++fp_phis >= 2)
                  return true;
            }
         }
      }
   }

   return false;
}

static bool
cf_list_has_loop_candidate(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (loop_has_mac_or_add_candidate(loop) ||
             cf_list_has_loop_candidate(&loop->body))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_loop_candidate(&nif->then_list) ||
             cf_list_has_loop_candidate(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
process_cf_list(nir_shader *shader, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      switch (node->type) {
      case nir_cf_node_if: {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= process_cf_list(shader, &nif->then_list);
         progress |= process_cf_list(shader, &nif->else_list);
         break;
      }
      case nir_cf_node_loop: {
         nir_loop *loop = nir_cf_node_as_loop(node);
         /* Process inner loops first so hoisted invariant address terms
          * cascade cleanly out to enclosing loops. */
         progress |= process_cf_list(shader, &loop->body);
         progress |= hoist_loop_invariant_iadd_terms(loop);
         progress |= factor_loop_mac_reductions(shader, loop);
         progress |= factor_fp_loop_mac_reductions(shader, loop);
         progress |= factor_fp_loop_ffma_inv_mul(shader, loop);
         progress |= hoist_fp_loop_add_bias(shader, loop);
         progress |= reassoc_unrolled_abel_chain(loop);
         break;
      }
      default:
         break;
      }
   }
   return progress;
}

bool
agx_nir_opt_factor_loop_mac(nir_shader *shader)
{
   bool progress = false;

   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_loop_candidate(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }

      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);
      if (process_cf_list(shader, &impl->body)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }

   return progress;
}

static bool
cf_list_has_affine_scale_loop(struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         if (nir_loop_has_back_edge(loop) &&
             !nir_loop_has_continue_construct(loop) &&
             !nir_block_ends_in_jump(nir_loop_predecessor_block(loop)) &&
             cf_list_has_affine_scale_cand(&loop->body))
            return true;
         if (cf_list_has_affine_scale_loop(&loop->body))
            return true;
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         if (cf_list_has_affine_scale_loop(&nif->then_list) ||
             cf_list_has_affine_scale_loop(&nif->else_list))
            return true;
      }
   }
   return false;
}

static bool
process_affine_scale_cf_list(nir_shader *shader, struct exec_list *list)
{
   bool progress = false;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_loop) {
         nir_loop *loop = nir_cf_node_as_loop(node);
         progress |= process_affine_scale_cf_list(shader, &loop->body);
         progress |= hoist_loop_invariant_affine_scale(shader, loop);
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         progress |= process_affine_scale_cf_list(shader, &nif->then_list);
         progress |= process_affine_scale_cf_list(shader, &nif->else_list);
      }
   }
   return progress;
}

bool
agx_nir_opt_hoist_loop_affine_scale(nir_shader *shader)
{
   if (!fp_mac_allowed_for_shader(shader))
      return false;

   bool progress = false;
   nir_foreach_function_impl(impl, shader) {
      if (!cf_list_has_affine_scale_loop(&impl->body)) {
         nir_no_progress(impl);
         continue;
      }
      nir_metadata_require(impl, nir_metadata_block_index |
                                    nir_metadata_dominance);
      if (process_affine_scale_cf_list(shader, &impl->body)) {
         nir_progress(true, impl, nir_metadata_control_flow);
         progress = true;
      } else {
         nir_no_progress(impl);
      }
   }
   return progress;
}
