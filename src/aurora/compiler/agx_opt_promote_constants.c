/*
 * Copyright 2023 Valve Corporation
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>
#include <string.h>
#include "util/bitset.h"
#include "agx_compiler.h"
#include "util/half_float.h"
#include <math.h>
#include "agx_debug.h"
#include "agx3_alu_core.h"
#include "agx3_uniform_integer_instr.h"
#include "util/u_debug.h"
#include "agx_opcodes.h"

/*
 * Information about a constant, indexed by its 64-bit value. This describes the
 * value, not the move that generated it. If there are multiple moves in the
 * shader with the same immediate value, they resolve to the same constant.
 */
struct constant_info {
   uint64_t value;

   /* Loop-weighted count of uses of the constant that could be promoted */
   uint64_t weighted_uses;

   /* Order of the constant's first promotable use in the shader */
   unsigned first_use;

   /* If we push, the uniform used */
   uint16_t uniform;

   /* Alignment in 16-bit units needed for the constant */
   uint8_t align_16;

   /* True if the constant was promoted to a uniform */
   bool promoted;

   /* True if some use can only be promoted by the ordinary round */
   bool ordinary_only;

   /* True if the constant leaves the last slots to the late round */
   bool can_wait;
};

/*
 * Choosing constants to promote is similar to the 0-1 knapsack problem. We use
 * a well-known heuristic: sort by benefit divided by size. We approximate
 * benefit by loop-weighted use count so hot loop constants take priority over
 * cold outside-loop constants when the uniform file fills up (and land in the
 * low half of the uniform file where more forms can read them directly).
 */
static uint64_t
constant_priority(const struct constant_info *const info)
{
   unsigned size = info->align_16;
   assert(size == 1 || size == 2 || size == 4);
   uint64_t inverse_size = (size == 1) ? 4 : (size == 2) ? 2 : 1;

   return info->weighted_uses * inverse_size;
}

static int
priority_compare(const void *A_, const void *B_)
{
   const struct constant_info *const *A = A_;
   const struct constant_info *const *B = B_;

   /* This is backwards from qsort's documentation, because we want descending
    * order and qsort returns ascending.
    */
   uint64_t pa = constant_priority(*A);
   uint64_t pb = constant_priority(*B);
   if (pa != pb)
      return pb > pa ? 1 : -1;

   if ((*A)->can_wait != (*B)->can_wait)
      return (*A)->can_wait ? 1 : -1;

   /* Break ties by first use. The array is gathered from a hash table whose
    * iteration order depends on the host's pointer width and qsort is not
    * stable, so without this the uniform assignment, and therefore the
    * shader binary, would depend on the host the compiler runs on.
    */
   return (int)(*A)->first_use - (int)(*B)->first_use;
}

#define CONST_TABLE_INLINE_CAP   256u
#define CONST_TABLE_INLINE_SLOTS 512u
#define CONST_TABLE_EMPTY        UINT32_MAX

#define SSA_ENTRY_UNRESOLVED (-1)
#define SSA_ENTRY_ABSENT     (-2)

/* Stack-backed flat constant pool with an open-addressed u64 -> index hash
 * table (load factor <= 0.5). Avoids per-shader ralloc/hash_table allocations
 * for shaders with <= 256 unique constants and grows seamlessly on the heap
 * beyond that threshold. */
struct const_table {
   struct constant_info *entries;
   uint32_t *slots;
   uint32_t count;
   uint32_t cap;
   uint32_t slot_mask;
   uint8_t shift;
   struct constant_info inline_entries[CONST_TABLE_INLINE_CAP];
   uint32_t inline_slots[CONST_TABLE_INLINE_SLOTS];
};

static void
const_table_init(struct const_table *t)
{
   t->entries = t->inline_entries;
   t->slots = t->inline_slots;
   t->count = 0;
   t->cap = CONST_TABLE_INLINE_CAP;
   t->slot_mask = CONST_TABLE_INLINE_SLOTS - 1;
   t->shift = 64 - 9; /* log2(CONST_TABLE_INLINE_SLOTS) == 9 */
   memset(t->inline_slots, 0xff, sizeof(t->inline_slots));
}

static void
const_table_finish(struct const_table *t)
{
   if (t->entries != t->inline_entries)
      free(t->entries);
   if (t->slots != t->inline_slots)
      free(t->slots);
}

static inline uint32_t
const_table_slot(const struct const_table *t, uint64_t key)
{
   return (uint32_t)(((key ^ (key >> 32)) * UINT64_C(0x9e3779b97f4a7c15)) >>
                     t->shift) &
          t->slot_mask;
}

static void
const_table_grow(struct const_table *t)
{
   const uint32_t new_cap = t->cap * 2;
   const uint32_t new_slots_count = new_cap * 2;
   const uint32_t new_mask = new_slots_count - 1;
   const uint8_t new_shift = t->shift - 1;

   struct constant_info *new_entries = malloc(new_cap * sizeof(*new_entries));
   memcpy(new_entries, t->entries, t->count * sizeof(*new_entries));
   if (t->entries != t->inline_entries)
      free(t->entries);
   t->entries = new_entries;
   t->cap = new_cap;

   uint32_t *new_slots = malloc(new_slots_count * sizeof(*new_slots));
   memset(new_slots, 0xff, new_slots_count * sizeof(*new_slots));
   if (t->slots != t->inline_slots)
      free(t->slots);
   t->slots = new_slots;
   t->slot_mask = new_mask;
   t->shift = new_shift;

   for (uint32_t i = 0; i < t->count; ++i) {
      uint32_t slot = const_table_slot(t, t->entries[i].value);
      while (t->slots[slot] != CONST_TABLE_EMPTY)
         slot = (slot + 1) & t->slot_mask;
      t->slots[slot] = i;
   }
}

static inline int32_t
const_table_find_idx(const struct const_table *t, uint64_t key)
{
   uint32_t slot = const_table_slot(t, key);
   for (;;) {
      uint32_t idx = t->slots[slot];
      if (idx == CONST_TABLE_EMPTY)
         return -1;
      if (t->entries[idx].value == key)
         return (int32_t)idx;
      slot = (slot + 1) & t->slot_mask;
   }
}

static inline struct constant_info *
const_table_find(struct const_table *t, uint64_t key)
{
   int32_t idx = const_table_find_idx(t, key);
   return idx >= 0 ? &t->entries[idx] : NULL;
}

static inline uint32_t
const_table_get_or_add(struct const_table *t, uint64_t key)
{
   uint32_t slot = const_table_slot(t, key);
   for (;;) {
      uint32_t idx = t->slots[slot];
      if (idx == CONST_TABLE_EMPTY) {
         if (unlikely(t->count == t->cap)) {
            const_table_grow(t);
            slot = const_table_slot(t, key);
            while (t->slots[slot] != CONST_TABLE_EMPTY)
               slot = (slot + 1) & t->slot_mask;
         }
         idx = t->count++;
         t->slots[slot] = idx;
         t->entries[idx] = (struct constant_info){
            .value = key,
            .first_use = idx,
         };
         return idx;
      }
      if (t->entries[idx].value == key)
         return idx;
      slot = (slot + 1) & t->slot_mask;
   }
}

static inline void
record_use_val(struct const_table *constants, uint64_t imm, enum agx_size size,
               uint32_t weight)
{
   uint32_t idx = const_table_get_or_add(constants, imm);
   struct constant_info *info = &constants->entries[idx];
   info->weighted_uses += weight;
   info->align_16 = MAX2(info->align_16, agx_size_align_16(size));
}

static inline void
record_ssa_use(struct const_table *constants, int32_t *ssa_to_entry,
               const uint64_t *values, uint32_t ssa, enum agx_size size,
               uint32_t weight)
{
   int32_t idx = ssa_to_entry[ssa];
   if (idx < 0) {
      idx = (int32_t)const_table_get_or_add(constants, values[ssa]);
      ssa_to_entry[ssa] = idx;
   }
   struct constant_info *info = &constants->entries[idx];
   info->weighted_uses += weight;
   info->align_16 = MAX2(info->align_16, agx_size_align_16(size));
}

static inline struct constant_info *
lookup_ssa_const(struct const_table *constants, int32_t *ssa_to_entry,
                 const uint64_t *values, uint32_t ssa)
{
   int32_t idx = ssa_to_entry[ssa];
   if (likely(idx >= 0))
      return &constants->entries[idx];
   if (idx == SSA_ENTRY_ABSENT)
      return NULL;
   idx = const_table_find_idx(constants, values[ssa]);
   ssa_to_entry[ssa] = idx >= 0 ? idx : SSA_ENTRY_ABSENT;
   return idx >= 0 ? &constants->entries[idx] : NULL;
}

static inline bool
const_info_valid_for_size(const struct constant_info *info, enum agx_size size)
{
   return info && info->promoted && info->align_16 >= agx_size_align_16(size);
}

/*
 * On AGX3B, a 16-bit float ALU operand read from the uniform file inside a
 * loop runs slower than reading it from a register (matching
 * agx_nir_opt_preamble's keep_half_loop_operand_in_registers). Keep 16-bit
 * constants in GPRs for in-loop half-float ALU uses so late compiler passes
 * such as agx_opt_agx3_normflt_byte_pairs do not re-introduce uniform-file
 * half-float reads inside hot loops.
 */
static bool
agx3b_avoids_half_float_uniform_in_loop(const agx_context *ctx,
                                        const agx_instr *I, enum agx_size size,
                                        bool block_in_loop)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || !block_in_loop ||
       size != AGX_SIZE_16)
      return false;

   switch (I->op) {
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
      return true;
   default:
      return false;
   }
}

static bool
shader_has_mov_imm(const agx_context *ctx)
{
   if (!ctx->alloc)
      return false;

   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_MOV_IMM)
         return true;
   }
   return false;
}

static uint8_t *
build_loop_depth_map(agx_context *ctx, uint8_t *stack_depth,
                     unsigned stack_cap, unsigned *nr_blocks_out)
{
   unsigned nr_blocks = 0;
   bool any_loop_header = false;
   agx_foreach_block(ctx, block) {
      nr_blocks = MAX2(nr_blocks, block->index + 1);
      any_loop_header |= block->loop_header;
   }

   if (!any_loop_header) {
      *nr_blocks_out = 0;
      return NULL;
   }

   *nr_blocks_out = nr_blocks;
   const unsigned sz = MAX2(nr_blocks, 1u);
   uint8_t *loop_depth = sz <= stack_cap
                            ? stack_depth
                            : calloc(sz, sizeof(*loop_depth));
   if (loop_depth == stack_depth)
      memset(stack_depth, 0, sz * sizeof(*loop_depth));

   unsigned stack_back[128];
   unsigned *max_back = sz <= ARRAY_SIZE(stack_back)
                           ? stack_back
                           : calloc(sz, sizeof(*max_back));
   if (max_back == stack_back)
      memset(stack_back, 0, sz * sizeof(*max_back));
   agx_foreach_block(ctx, block) {
      agx_foreach_successor(block, succ) {
         if (succ->loop_header && succ->index <= block->index)
            max_back[succ->index] = MAX2(max_back[succ->index], block->index + 1);
      }
      if (block->loop_header)
         max_back[block->index] = MAX2(max_back[block->index], block->index + 1);
   }

   for (unsigned h = 0; h < nr_blocks; ++h) {
      if (!max_back[h])
         continue;
      for (unsigned i = h; i < max_back[h]; ++i) {
         if (loop_depth[i] < 4)
            loop_depth[i]++;
      }
   }

   if (max_back != stack_back)
      free(max_back);
   return loop_depth;
}

static bool
m5_isel_reverse_icond(enum agx_icond in, enum agx_icond *rev)
{
   switch (in) {
   case AGX_ICOND_UEQ:
   case AGX_ICOND_SEQ:
      *rev = in;
      return true;
   case AGX_ICOND_ULT:
      *rev = AGX_ICOND_UGT;
      return true;
   case AGX_ICOND_UGT:
      *rev = AGX_ICOND_ULT;
      return true;
   case AGX_ICOND_SLT:
      *rev = AGX_ICOND_SGT;
      return true;
   case AGX_ICOND_SGT:
      *rev = AGX_ICOND_SLT;
      return true;
   default:
      return false;
   }
}

static bool
m5_isel_mask_encodes(const agx_context *ctx, const agx_instr *I, unsigned mask,
                     const unsigned uniforms[4], bool *swap_out,
                     enum agx_icond *rev_out)
{
   if (!mask)
      return false;
   /* Never partially promote an SSA constant that still appears unpromoted in
    * another slot of the same ICMPSEL (e.g. tied min/max `icmpsel(u, c, u, c)`
    * where `c` cannot become uniform in the comparand slot because `u` is
    * already uniform): replacing only the select arm saves no mov_imm or GPR
    * and breaks tied encoding and register coalescing. */
   for (unsigned s = 0; s < 4; ++s) {
      if (!(mask & (1u << s)) || I->src[s].type != AGX_INDEX_NORMAL)
         continue;
      for (unsigned t = 0; t < 4; ++t) {
         if (!(mask & (1u << t)) && I->src[t].type == AGX_INDEX_NORMAL &&
             I->src[t].value == I->src[s].value)
            return false;
      }
   }
   const bool swap_cmp = (mask & 1u) != 0 && I->src[1].type == AGX_INDEX_NORMAL;
   enum agx_icond rev = I->icond;
   if (swap_cmp && !m5_isel_reverse_icond(I->icond, &rev))
      return false;

   agx_instr candidate = *I;
   agx_index sources[4];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   for (unsigned s = 0; s < 4; ++s) {
      if (mask & (1u << s)) {
         if ((I->src[s].size != AGX_SIZE_32 && I->src[s].size != AGX_SIZE_16) ||
             (I->src[s].size == AGX_SIZE_32 && (uniforms[s] & 1u)) ||
             uniforms[s] >= 512)
            return false;
         sources[s] = agx_replace_index(
            sources[s], agx_uniform(uniforms[s], I->src[s].size));
      }
   }
   if (swap_cmp) {
      agx_index tmp = sources[0];
      sources[0] = sources[1];
      sources[1] = tmp;
      candidate.icond = rev;
   }
   if (!agx3c_isel_native_uniform(ctx, &candidate))
      return false;
   if (swap_out)
      *swap_out = swap_cmp;
   if (rev_out)
      *rev_out = rev;
   return true;
}

static unsigned
m5_isel_best_mask(const agx_context *ctx, const agx_instr *I, unsigned avail,
                  const unsigned uniforms[4], bool *swap_out,
                  enum agx_icond *rev_out)
{
   /* Never promote both cmp0 and cmp1 at once (M5 ISEL needs one reg cmp0). */
   if ((avail & 3u) == 3u)
      avail &= ~1u;

   unsigned best = 0;
   unsigned best_cnt = 0;
   for (unsigned sub = avail; sub; sub = (sub - 1) & avail) {
      unsigned cnt = util_bitcount(sub);
      if (cnt <= best_cnt)
         continue;
      if (m5_isel_mask_encodes(ctx, I, sub, uniforms, swap_out, rev_out)) {
         best = sub;
         best_cnt = cnt;
      }
   }
   if (best)
      m5_isel_mask_encodes(ctx, I, best, uniforms, swap_out, rev_out);
   return best;
}

static unsigned
agx3b_isel_best_mask(const agx_context *ctx, const agx_instr *I,
                     unsigned avail, const unsigned uniforms[4])
{
   const bool is_icmp = I->op == AGX_OPCODE_ICMP && I->nr_srcs == 2;
   const bool is_icmpsel = I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4;
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || ctx->is_preamble ||
       (!is_icmp && !is_icmpsel) || I->nr_dests != 1 || I->saturate ||
       (I->dest[0].size != AGX_SIZE_32 && I->dest[0].size != AGX_SIZE_16) ||
       agx_channels(I->dest[0]) != 1 || I->src[0].size != AGX_SIZE_32 ||
       !avail)
      return 0;

   const bool dest32 = I->dest[0].size == AGX_SIZE_32;
   const bool imm1_ok =
      I->src[1].type == AGX_INDEX_IMMEDIATE && I->src[1].value <= UINT8_MAX &&
      !I->src[1].abs && !I->src[1].neg && !I->src[1].memory;
   if (!imm1_ok && I->src[1].size != AGX_SIZE_32)
      return 0;

   bool cand_ok[4] = {false}, existing_u[4] = {false};
   bool reg32[2] = {false}, sel_ok[4] = {false};
   for (unsigned j = 0; j < I->nr_srcs; ++j) {
      const agx_index x = I->src[j];
      const bool arm16 = j >= 2 && !dest32;
      cand_ok[j] = (avail & (1u << j)) &&
                   x.size == (arm16 ? AGX_SIZE_16 : AGX_SIZE_32) &&
                   !x.abs && !x.neg && !x.memory &&
                   (arm16 ? uniforms[j] < 512
                          : (!(uniforms[j] & 1u) && uniforms[j] + 2 <= 512));
      existing_u[j] = x.type == AGX_INDEX_UNIFORM;
      if (j < 2) {
         reg32[j] = x.type == AGX_INDEX_NORMAL && x.size == AGX_SIZE_32 &&
                    !x.abs && !x.neg && agx_channels(x) == 1;
      } else {
         sel_ok[j] = ((x.type == AGX_INDEX_NORMAL ||
                       x.type == AGX_INDEX_UNIFORM) &&
                      x.size == I->dest[0].size && !x.abs && !x.neg &&
                      !x.memory && agx_channels(x) == 1) ||
                     (x.type == AGX_INDEX_IMMEDIATE && x.value <= UINT8_MAX &&
                      !x.abs && !x.neg && !x.memory);
      }
   }
   if (is_icmp)
      sel_ok[2] = sel_ok[3] = true;
   if (!sel_ok[2] || !sel_ok[3])
      return 0;

   unsigned mask = 0;
   if (is_icmpsel) {
      if (cand_ok[2])
         mask |= 4u;
      if (cand_ok[3])
         mask |= 8u;
   }
   if (!existing_u[0] && !existing_u[1]) {
      if (imm1_ok) {
         if (cand_ok[0])
            mask |= 1u;
      } else if (cand_ok[1] && reg32[0]) {
         mask |= 2u;
      } else if (cand_ok[0] && reg32[1]) {
         mask |= 1u;
      }
   }
   return mask;
}

static bool
m5_fcmpsel_normal_f32(uint64_t val)
{
   uint32_t exp = (uint32_t)val & 0x7f800000u;
   return exp != 0 && exp != 0x7f800000u;
}

/* agx_opt_agx3_fsel_immediates() folds plain 32-bit normal exact minifloat
 * thresholds into zero-cost inline immediates after the late round. Do not
 * turn those into uniform reads in late non-loop FCMPSEL promotion. */
static bool
m5_fcmpsel_prefer_inline_minifloat(const agx_instr *I, unsigned s, uint64_t val)
{
   if (I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4 || I->nr_dests != 1 ||
       I->dest[0].size != AGX_SIZE_32 || agx_channels(I->dest[0]) != 1 ||
       I->saturate || s >= 2)
      return false;
   if (!(I->fcond == AGX_FCOND_EQ || I->fcond == AGX_FCOND_LT ||
         I->fcond == AGX_FCOND_GT || I->fcond == AGX_FCOND_LE ||
         I->fcond == AGX_FCOND_GE || agx_fcmpsel_is_tied_minmax(I)))
      return false;
   agx_foreach_src(I, k) {
      const agx_index x = I->src[k];
      if (x.type != AGX_INDEX_NORMAL || x.size != AGX_SIZE_32 || x.memory ||
          x.abs || x.neg || agx_channels(x) != 1)
         return false;
   }
   const float f = uif((uint32_t)val);
   return isnormal(f) && agx_minifloat_exact(f);
}

static bool
m5_fcmpsel_mask_encodes(const agx_context *ctx, const agx_instr *I,
                        unsigned mask, const unsigned uniforms[4])
{
   if (!mask)
      return false;
   agx_instr candidate = *I;
   agx_index sources[4];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   for (unsigned s = 0; s < 4; ++s) {
      if (mask & (1u << s)) {
         if (uniforms[s] >= 512 ||
             (I->src[s].size == AGX_SIZE_32 && (uniforms[s] & 1u)))
            return false;
         sources[s] = agx_replace_index(
            sources[s], agx_uniform(uniforms[s], I->src[s].size));
      }
   }
   /* Two constants of one value share a uniform. That must not turn an
    * unordered select into a tied min/max, which treats NaN differently. */
   return agx_fcmpsel_is_tied_minmax(&candidate) ==
             agx_fcmpsel_is_tied_minmax(I) &&
          agx3c_fcmpsel_native_uniform(ctx, &candidate);
}

static unsigned
m5_fcmpsel_best_mask(const agx_context *ctx, const agx_instr *I,
                     unsigned avail, const unsigned uniforms[4])
{
   unsigned best = 0;
   unsigned best_cnt = 0;
   for (unsigned sub = avail; sub; sub = (sub - 1) & avail) {
      unsigned cnt = util_bitcount(sub);
      if (cnt <= best_cnt)
         continue;
      if (m5_fcmpsel_mask_encodes(ctx, I, sub, uniforms)) {
         best = sub;
         best_cnt = cnt;
      }
   }
   return best;
}

/* Native AGX3 FMA admits R*U+U and R.neg*U+U (agx3_uniform_float_encode).
 * Probing either constant alone fails for R.neg*C1+C2, so probe the pair
 * together just like agx3_constant_mad_pair(). */
static bool has_late_round(const agx_context *ctx);

static bool
m5_constant_fma_pair(agx_context *ctx, const agx_instr *I,
                     const BITSET_WORD *is_immediate, unsigned uniform,
                     bool block_in_loop, bool late_round, unsigned *multiplier)
{
   if (!agx_isa_is_agx3(ctx->key->dev.encoding) || ctx->is_preamble ||
       I->op != AGX_OPCODE_FFMA || I->nr_srcs != 3 || uniform > 508 ||
       I->src[0].type != AGX_INDEX_NORMAL ||
       I->src[1].type != AGX_INDEX_NORMAL ||
       I->src[2].type != AGX_INDEX_NORMAL ||
       !BITSET_TEST(is_immediate, I->src[2].value))
      return false;
   const bool a = BITSET_TEST(is_immediate, I->src[0].value);
   const bool b = BITSET_TEST(is_immediate, I->src[1].value);
   if (a == b)
      return false;
   *multiplier = a ? 0 : 1;
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C && !late_round &&
       has_late_round(ctx) && I->src[1 - *multiplier].size == AGX_SIZE_16)
      return false;
   if (agx3b_avoids_half_float_uniform_in_loop(
          ctx, I, I->src[*multiplier].size, block_in_loop) ||
       agx3b_avoids_half_float_uniform_in_loop(ctx, I, I->src[2].size,
                                                block_in_loop))
      return false;
   agx_instr candidate = *I;
   agx_index sources[3];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   sources[*multiplier] = agx_replace_index(
      sources[*multiplier], agx_uniform(uniform, I->src[*multiplier].size));
   sources[2] = agx_replace_index(sources[2],
                                  agx_uniform(uniform + 2, I->src[2].size));
   return agx3_float_native_uniform(ctx, &candidate);
}

/* Reuse the packer's full instruction-domain proof for AGX3 integer operands.
 * Do not broaden the opcode-only predicate: modifiers, operand position and
 * the opposite source's type are part of the native instruction contract.
 */
static bool
agx3_integer_accepts_uniform(const agx_context *ctx, const agx_instr *I,
                            unsigned s, unsigned uniform, enum agx_size size)
{
   if (I->nr_srcs > 3 || uniform >= AGX_NUM_UNIFORMS)
      return false;

   agx_instr candidate = *I;
   agx_index sources[3];
   memcpy(sources, I->src, I->nr_srcs * sizeof(*sources));
   candidate.src = sources;
   sources[s] = agx_replace_index(sources[s], agx_uniform(uniform, size));
   struct agx3_uniform_integer_desc desc;
   return agx3_uniform_integer_for_encoding(ctx->key->dev.encoding,
                                            &candidate, false, &desc) ||
          agx3b_uniform_shift_instruction(ctx, &candidate, false, NULL);
}


static bool
constant_use_accepts_uniform(agx_context *ctx, const agx_instr *I, unsigned s,
                             unsigned uniform, enum agx_size size,
                             bool block_in_loop)
{
   if (agx3b_avoids_half_float_uniform_in_loop(ctx, I, size, block_in_loop))
      return false;

   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       ctx->stage == MESA_SHADER_FRAGMENT && uniform >= 256) {
      /* Check the assigned slot as well as the probe. Only the register
       * comparison can use fsel's wide second comparand (after swapping if
       * needed). Leave tied min/max operands together. Texture heaps and
       * state stores require low uniforms even when probing a candidate.
       */
      switch (I->op) {
      case AGX_OPCODE_FCMPSEL:
         if (I->fcond == AGX_FCOND_LTN || I->fcond == AGX_FCOND_GTN ||
             I->saturate)
            return false;
         if (s < 2) {
            const agx_index other = I->src[1 - s];
            const bool reg_other = other.type == AGX_INDEX_NORMAL;
            const bool zero_other =
               other.type == AGX_INDEX_IMMEDIATE && other.value == 0 &&
               !other.abs && !other.neg;
            const bool imm_sel_nz =
               (I->src[2].type == AGX_INDEX_IMMEDIATE && I->src[2].value != 0) ||
               (I->src[3].type == AGX_INDEX_IMMEDIATE && I->src[3].value != 0);
            if ((!reg_other && !zero_other) || imm_sel_nz)
               return false;
         } else {
            if (I->nr_dests != 1 || size != I->dest[0].size ||
                (I->src[0].type == AGX_INDEX_IMMEDIATE &&
                 I->src[1].type == AGX_INDEX_IMMEDIATE))
               return false;
         }
         break;
      case AGX_OPCODE_TEXTURE_SAMPLE:
      case AGX_OPCODE_TEXTURE_LOAD:
      case AGX_OPCODE_IMAGE_LOAD:
      case AGX_OPCODE_TEX_STATE_STORE:
      case AGX_OPCODE_SAMPLER_STATE_STORE:
         return false;
      default:
         break;
      }
   }

   if (agx_isa_is_agx3(ctx->key->dev.encoding) &&
       (I->op == AGX_OPCODE_IF_FCMP || I->op == AGX_OPCODE_WHILE_FCMP ||
        I->op == AGX_OPCODE_BREAK_IF_FCMP)) {
      if (ctx->is_preamble || I->nr_srcs != 2 || s != 1 ||
          I->src[0].type != AGX_INDEX_NORMAL ||
          I->src[0].size != AGX_SIZE_32 || I->src[0].abs || I->src[0].neg ||
          I->src[0].memory || agx_channels(I->src[0]) != 1 ||
          I->src[1].abs || I->src[1].neg || I->src[1].memory)
         return false;
      /* On AGX3C, leave IF_FCMP constant promotion to the late round so it
       * does not displace <256 uniforms ahead of agx_lower_uniform_sources(). */
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C)
         return false;
   }

   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
       (I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_WHILE_ICMP ||
        I->op == AGX_OPCODE_BREAK_IF_ICMP) &&
       uniform >= 256)
      return false;

   if (((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
         ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) &&
        I->op == AGX_OPCODE_ST_VARY && s == 1) ||
       ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
         (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
          !ctx->key->dev.emit_agx3d)) &&
        I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3)) {
      /* Direct immediate staging (`clr` for 0, `ldimm` for non-zero)
       * stages constant vertex outputs and scalar texture publications with
       * zero GPRs and zero uniform slots. */
      return false;
   }

   if (agx_isa_is_agx3(ctx->key->dev.encoding) &&
       agx3b_is_unary_float_op(I->op)) {
      if (s != 0 || I->nr_srcs != 1 || uniform >= AGX_NUM_UNIFORMS)
         return false;
      agx_instr candidate = *I;
      agx_index src0 = agx_replace_index(I->src[0], agx_uniform(uniform, size));
      candidate.src = &src0;
      return agx3b_uniform_unary_float_instruction(ctx, &candidate, false, NULL);
   }

   if (agx_instr_accepts_uniform(ctx->key->dev.encoding, I->op, s, uniform, size))
      return true;

   /* M5 floating-point operations read a uniform where the native
    * uniform-operand encoder admits it. Leave half-float (HADD/HMUL/HFMA) and
    * mixed-width f16-GPR FADD/FMUL/FFMA constant promotion to the late round
    * so they do not displace <256 uniforms ahead of
    * agx_lower_uniform_sources(). */
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
       (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
        I->op == AGX_OPCODE_FFMA) &&
       agx3c_float_accepts_uniform(ctx, I, s, uniform, size)) {
      bool has_other_half_gpr = false;
      agx_foreach_src(I, k) {
         if (k != s && I->src[k].type == AGX_INDEX_NORMAL &&
             I->src[k].size == AGX_SIZE_16)
            has_other_half_gpr = true;
      }
      if (!has_other_half_gpr || !has_late_round(ctx))
         return true;
   }

   /* On AGX3C (M5/M6), leave BITOP and newly enabled 16-bit/shifted/U-R/
    * R*R+U/R*U+#0 integer constant promotion to the late round so they do not
    * displace low (<256) uniform slots ahead of agx_lower_uniform_sources().
    * Also skip constant promotion for AGX3C integer shifts (measured net
    * regression in CS shaders when shift constants lose GPR sharing), while
    * real UBO/push uniforms still stay native. */
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
       ((I->op == AGX_OPCODE_BITOP && has_late_round(ctx)) ||
        I->op == AGX_OPCODE_BFI || I->op == AGX_OPCODE_BFEIL ||
        I->op == AGX_OPCODE_ASR ||
        ((I->op == AGX_OPCODE_IADD || I->op == AGX_OPCODE_IMAD) &&
         (size == AGX_SIZE_16 || I->shift ||
          (I->op == AGX_OPCODE_IADD &&
           ((I->src[1].neg && s == 0) ||
            (has_late_round(ctx) &&
             (I->src[0].type == AGX_INDEX_IMMEDIATE ||
              I->src[1].type == AGX_INDEX_IMMEDIATE)))) ||
          (I->op == AGX_OPCODE_IMAD &&
           (s == 2 ||
            (I->nr_srcs == 3 &&
             (I->src[0].type == AGX_INDEX_IMMEDIATE ||
              I->src[1].type == AGX_INDEX_IMMEDIATE ||
              I->src[2].type == AGX_INDEX_IMMEDIATE))))))))
      return false;

   return agx3_integer_accepts_uniform(ctx, I, s, uniform, size);
}

/* The native R/U/U (AGX3C) and U/R/U (AGX3B) IMADD endpoints can promote two
 * constants together. */
static bool
agx3_constant_mad_pair(agx_context *ctx, const agx_instr *I,
                       const BITSET_WORD *is_immediate, unsigned uniform,
                       unsigned *multiplier)
{
   if (!agx_encoding_is_agx3(ctx->key->dev.encoding) || ctx->is_preamble ||
       I->op != AGX_OPCODE_IMAD || I->nr_srcs != 3 || uniform > 508 ||
       (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
        I->dest[0].size == AGX_SIZE_16) ||
       I->src[0].type != AGX_INDEX_NORMAL ||
       I->src[1].type != AGX_INDEX_NORMAL ||
       I->src[2].type != AGX_INDEX_NORMAL ||
       !BITSET_TEST(is_immediate, I->src[2].value))
      return false;
   const bool a = BITSET_TEST(is_immediate, I->src[0].value);
   const bool b = BITSET_TEST(is_immediate, I->src[1].value);
   if (a == b)
      return false;
   *multiplier = a ? 0 : 1;
   agx_instr candidate = *I;
   agx_index sources[3];
   memcpy(sources, I->src, sizeof(sources));
   candidate.src = sources;
   sources[*multiplier] = agx_replace_index(
      sources[*multiplier], agx_uniform(uniform, I->src[*multiplier].size));
   sources[2] = agx_replace_index(sources[2],
                                agx_uniform(uniform + 2, I->src[2].size));
   struct agx3_uniform_integer_desc desc;
   return agx3_uniform_integer_for_encoding(ctx->key->dev.encoding,
                                            &candidate, false, &desc);
}

/* On AGX3, agx_opt_compact_constants() narrows exact-f16 float constants to
 * 16 bits before constant promotion. M5 (AGX3C) uniform-operand FADD/FMUL and
 * FFMA addends read only aligned 32-bit uniforms, and modified constants
 * (.abs/.neg) cannot promote directly into uniform slots that forbid
 * modifiers. Compute the exact effective f32 value on demand so promotion only
 * widens or strips modifiers when a uniform slot is actually assigned, leaving
 * unpromoted constants untouched in their shared mov_imm. */
static bool
agx3_effective_float_const(const agx_context *ctx, const agx_instr *I,
                           unsigned s, uint64_t raw_imm, bool block_in_loop,
                           uint64_t *val_out, enum agx_size *size_out,
                           bool *clear_mod_out)
{
   *val_out = raw_imm;
   *size_out = I->src[s].size;
   *clear_mod_out = false;

   if (!agx_isa_is_agx3(ctx->key->dev.encoding) || I->nr_dests != 1 ||
       I->dest[0].size != AGX_SIZE_32 || agx_channels(I->dest[0]) != 1)
      return false;

   const bool falu = I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
                     I->op == AGX_OPCODE_FFMA;
   const bool fcmp = I->op == AGX_OPCODE_FCMPSEL && I->nr_srcs == 4 &&
                     s < 2 && !agx_fcmpsel_is_tied_minmax(I);
   if (!falu && !fcmp)
      return false;

   const agx_index op = I->src[s];
   const bool is_h16 = op.size == AGX_SIZE_16;
   const bool has_mod = op.abs || op.neg;

   const bool widen_m5 =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C && is_h16 &&
      (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
       (I->op == AGX_OPCODE_FFMA && (s == 2 || has_mod)) ||
       (fcmp && has_mod));
   const bool widen_agx3b =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B && is_h16 &&
      ((falu && (block_in_loop || has_mod)) || (fcmp && has_mod));
   if (!widen_m5 && !widen_agx3b && !(op.size == AGX_SIZE_32 && has_mod))
      return false;

   float fval = is_h16 ? _mesa_half_to_float((uint16_t)raw_imm)
                       : uif((uint32_t)raw_imm);
   if (op.abs)
      fval = fabsf(fval);
   if (op.neg)
      fval = -fval;

   *val_out = fui(fval);
   *size_out = AGX_SIZE_32;
   *clear_mod_out = has_mod;
   return true;
}

static bool
constant_use_accepts_uniform_effective(agx_context *ctx, const agx_instr *I,
                                       unsigned s, unsigned uniform,
                                       enum agx_size size, bool clear_mod,
                                       bool block_in_loop)
{
   if (!clear_mod)
      return constant_use_accepts_uniform(ctx, I, s, uniform, size,
                                          block_in_loop);
   if (I->nr_srcs > 4)
      return false;
   agx_instr candidate = *I;
   agx_index sources[4];
   memcpy(sources, I->src, I->nr_srcs * sizeof(*sources));
   sources[s].abs = false;
   sources[s].neg = false;
   candidate.src = sources;
   return constant_use_accepts_uniform(ctx, &candidate, s, uniform, size,
                                       block_in_loop);
}

static enum agx_fcond
agx3b_reverse_fcond(enum agx_fcond cond)
{
   switch (cond) {
   case AGX_FCOND_LT: return AGX_FCOND_GT;
   case AGX_FCOND_GT: return AGX_FCOND_LT;
   case AGX_FCOND_LE: return AGX_FCOND_GE;
   case AGX_FCOND_GE: return AGX_FCOND_LE;
   default: return cond;
   }
}

/* Exact AGX3B native FCMPSEL uniform legality verified directly against
 * agx3_alu_fcmp_select() (mirroring agx3_pack_binary.c), including s0<->s1
 * canonicalization because late promotion runs after
 * agx_lower_uniform_sources(). */
static bool
agx3b_fcmpsel_late_mask_encodes(const agx_context *ctx, const agx_instr *I,
                                unsigned mask, const unsigned uniforms[4],
                                bool block_in_loop, bool *swap_cmp_out)
{
   if (!mask || ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       ctx->is_preamble || I->op != AGX_OPCODE_FCMPSEL || I->nr_dests != 1 ||
       I->nr_srcs != 4 || I->saturate ||
       (I->dest[0].size != AGX_SIZE_16 && I->dest[0].size != AGX_SIZE_32) ||
       agx_channels(I->dest[0]) != 1 || agx_fcmpsel_is_tied_minmax(I))
      return false;

   if (I->fcond != AGX_FCOND_EQ && I->fcond != AGX_FCOND_LT &&
       I->fcond != AGX_FCOND_GT && I->fcond != AGX_FCOND_LE &&
       I->fcond != AGX_FCOND_GE)
      return false;

   agx_index src[4];
   memcpy(src, I->src, sizeof(src));
   for (unsigned s = 0; s < 4; ++s) {
      if (!(mask & (1u << s)))
         continue;
      const enum agx_size sz = src[s].size;
      if (uniforms[s] >= 512 || src[s].memory || src[s].abs || src[s].neg ||
          (sz != AGX_SIZE_16 && !(sz == AGX_SIZE_32 && !(uniforms[s] & 1u))) ||
          (sz == AGX_SIZE_16 && block_in_loop && uniforms[s] >= 256) ||
          (s >= 2 && sz != I->dest[0].size))
         return false;
      src[s] = agx_replace_index(src[s], agx_uniform(uniforms[s], sz));
   }

   /* Mirror agx_lower_uniform_sources(): slot-0 uniform beside a plain
    * register swaps into slot 1 so agx3_pack_binary's uniform_ok accepts it. */
   bool swap_cmp = false;
   unsigned condition = I->fcond;
   if (src[0].type == AGX_INDEX_UNIFORM && src[1].type == AGX_INDEX_NORMAL) {
      agx_index tmp = src[0];
      src[0] = src[1];
      src[1] = tmp;
      condition = agx3b_reverse_fcond(I->fcond);
      swap_cmp = true;
   }

   const agx_index c0 = src[0], c1 = src[1];
   const bool c0_imm = c0.type == AGX_INDEX_IMMEDIATE;
   const bool c1_imm = c1.type == AGX_INDEX_IMMEDIATE;
   const bool c0_uni = c0.type == AGX_INDEX_UNIFORM;
   const bool c1_uni = c1.type == AGX_INDEX_UNIFORM;
   const bool c0_reg = c0.type == AGX_INDEX_NORMAL && !c0.memory &&
                       agx_channels(c0) == 1 &&
                       (c0.size == AGX_SIZE_16 || c0.size == AGX_SIZE_32);
   const bool c1_reg = c1.type == AGX_INDEX_NORMAL && !c1.memory &&
                       agx_channels(c1) == 1 &&
                       (c1.size == AGX_SIZE_16 || c1.size == AGX_SIZE_32);
   const bool c0_uni_ok =
      c0_uni && !c0.memory && !c0.abs && !c0.neg && c0.value < 512 &&
      (c0.size == AGX_SIZE_16 || (c0.size == AGX_SIZE_32 && !(c0.value & 1u)));
   const bool c1_uni_ok =
      c1_uni && !c1.memory && !c1.abs && !c1.neg && c1.value < 512 &&
      (c1.size == AGX_SIZE_16 || (c1.size == AGX_SIZE_32 && !(c1.value & 1u)));
   const bool c0_imm_ok = c0_imm && !c0.memory && !c0.abs && !c0.neg &&
                          c0.value <= 0xff;
   const bool c1_imm_ok = c1_imm && !c1.memory && !c1.abs && !c1.neg &&
                          c1.value <= 0xff;

   if ((c0_imm && c1_imm) || (c0_imm && !c0_imm_ok) || (c1_imm && !c1_imm_ok) ||
       (!c0_imm && !c0_uni && !c0_reg) || (!c1_imm && !c1_uni && !c1_reg))
      return false;

   const bool uniform_ok =
      (!c0_uni && !c1_uni) ||
      (c0_uni != c1_uni && (c0_uni ? c1_imm_ok : c0_imm_ok) &&
       (c0_uni ? c1 : c0).value == 0 && (c0_uni ? c0_uni_ok : c1_uni_ok)) ||
      (c1_uni_ok && !c0_uni && !c0_imm && c0_reg && !c0.neg);
   if (!uniform_ok)
      return false;

   const bool reverse = c0_imm;
   const agx_index cmp0 = reverse ? c1 : c0;
   const agx_index cmp1 = reverse ? c0 : c1;
   if (reverse)
      condition = agx3b_reverse_fcond((enum agx_fcond)condition);

   const agx_index tv = I->invert_cond ? src[3] : src[2];
   const agx_index fv = I->invert_cond ? src[2] : src[3];
   const bool tv_imm = tv.type == AGX_INDEX_IMMEDIATE;
   const bool fv_imm = fv.type == AGX_INDEX_IMMEDIATE;
   const bool tv_uni = tv.type == AGX_INDEX_UNIFORM;
   const bool fv_uni = fv.type == AGX_INDEX_UNIFORM;
   const bool tv_reg = tv.type == AGX_INDEX_NORMAL && !tv.memory &&
                       agx_channels(tv) == 1 && tv.size == I->dest[0].size;
   const bool fv_reg = fv.type == AGX_INDEX_NORMAL && !fv.memory &&
                       agx_channels(fv) == 1 && fv.size == I->dest[0].size;

   if (tv.neg || fv.neg || tv.abs || fv.abs || tv.memory || fv.memory ||
       (tv_imm && tv.value > 0xff) || (fv_imm && fv.value > 0xff) ||
       (tv_uni &&
        (tv.value >= 512 || tv.size != I->dest[0].size ||
         (tv.size == AGX_SIZE_32 && (tv.value & 1u)))) ||
       (fv_uni &&
        (fv.value >= 512 || fv.size != I->dest[0].size ||
         (fv.size == AGX_SIZE_32 && (fv.value & 1u)))) ||
       (!tv_imm && !tv_uni && !tv_reg) || (!fv_imm && !fv_uni && !fv_reg))
      return false;

   /* Do not turn a non-tied select into a tied min/max by sharing a uniform. */
   agx_instr trial = *I;
   trial.src = src;
   if (agx_fcmpsel_is_tied_minmax(&trial))
      return false;

   const struct agx3_fsel_desc d = {
      .dest = 0,
      .dest_16 = I->dest[0].size == AGX_SIZE_16,
      .cmp0 = (cmp0.type == AGX_INDEX_UNIFORM || cmp0.type == AGX_INDEX_IMMEDIATE)
                 ? cmp0.value
                 : 2,
      .cmp0_uniform = cmp0.type == AGX_INDEX_UNIFORM,
      .cmp0_abs = cmp0.abs,
      .cmp0_neg = cmp0.neg,
      .cmp0_16 = cmp0.size == AGX_SIZE_16,
      .cmp1_is_immediate = cmp1.type == AGX_INDEX_IMMEDIATE,
      .cmp1_uniform = cmp1.type == AGX_INDEX_UNIFORM,
      .cmp1 = (cmp1.type == AGX_INDEX_UNIFORM || cmp1.type == AGX_INDEX_IMMEDIATE)
                 ? cmp1.value
                 : 4,
      .cmp1_abs = cmp1.abs,
      .cmp1_neg = cmp1.neg,
      .cmp1_16 = cmp1.size == AGX_SIZE_16,
      .sel0_kind = tv_imm   ? AGX3_FSEL_SEL_IMMEDIATE
                   : tv_uni ? AGX3_FSEL_SEL_UNIFORM
                            : AGX3_FSEL_SEL_REGISTER,
      .sel1_kind = fv_imm   ? AGX3_FSEL_SEL_IMMEDIATE
                   : fv_uni ? AGX3_FSEL_SEL_UNIFORM
                            : AGX3_FSEL_SEL_REGISTER,
      .sel0 = (tv_imm || tv_uni) ? tv.value : 6,
      .sel1 = (fv_imm || fv_uni) ? fv.value : 8,
      .sel_16 = I->dest[0].size == AGX_SIZE_16,
      .condition = condition,
      .wait_mask = 0,
   };

   uint8_t bytes[AGX3_ALU_MAX_LENGTH];
   uint8_t len = 0;
   if (!agx3_alu_fcmp_select(AGX_ISA_ENCODING_AGX3B, &d, bytes, &len))
      return false;

   if (swap_cmp_out)
      *swap_cmp_out = swap_cmp;
   return true;
}

static unsigned
agx3b_fcmpsel_late_best_mask(const agx_context *ctx, const agx_instr *I,
                             unsigned avail, const unsigned uniforms[4],
                             bool block_in_loop, bool *swap_cmp_out)
{
   unsigned best = 0;
   unsigned best_cnt = 0;
   bool best_swap = false;
   for (unsigned sub = avail; sub; sub = (sub - 1) & avail) {
      unsigned cnt = util_bitcount(sub);
      if (cnt <= best_cnt)
         continue;
      bool swap_cmp = false;
      if (agx3b_fcmpsel_late_mask_encodes(ctx, I, sub, uniforms, block_in_loop,
                                          &swap_cmp)) {
         best = sub;
         best_cnt = cnt;
         best_swap = swap_cmp;
      }
   }
   if (swap_cmp_out)
      *swap_cmp_out = best_swap;
   return best;
}

static bool
agx3b_fcmpsel_late_record_uses(const agx_context *ctx, const agx_instr *I,
                               const BITSET_WORD *is_immediate,
                               const uint64_t *values, int32_t *ssa_to_entry,
                               unsigned probe_uniform, bool block_in_loop,
                               uint32_t weight, struct const_table *constants)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || ctx->is_preamble ||
       I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4 || probe_uniform >= 512 ||
       agx_fcmpsel_is_tied_minmax(I))
      return false;

   unsigned avail = 0;
   unsigned uniforms[4] = {probe_uniform, probe_uniform, probe_uniform,
                           probe_uniform};
   agx_foreach_ssa_src(I, s) {
      if (BITSET_TEST(is_immediate, I->src[s].value))
         avail |= 1u << s;
   }
   if (!avail)
      return false;

   unsigned best = agx3b_fcmpsel_late_best_mask(ctx, I, avail, uniforms,
                                                block_in_loop, NULL);
   if (!best)
      return false;

   u_foreach_bit(s, best) {
      record_ssa_use(constants, ssa_to_entry, values, I->src[s].value,
                     I->src[s].size, weight);
   }
   return true;
}

static bool
agx3b_fcmpsel_late_apply_uniforms(const agx_context *ctx, agx_instr *I,
                                  const BITSET_WORD *is_immediate,
                                  const uint64_t *values, int32_t *ssa_to_entry,
                                  bool block_in_loop,
                                  struct const_table *constants)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || ctx->is_preamble ||
       I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4 ||
       agx_fcmpsel_is_tied_minmax(I))
      return false;

   unsigned avail = 0;
   unsigned uniforms[4] = {0};
   agx_foreach_ssa_src(I, s) {
      if (!BITSET_TEST(is_immediate, I->src[s].value))
         continue;
      struct constant_info *info =
         lookup_ssa_const(constants, ssa_to_entry, values, I->src[s].value);
      if (const_info_valid_for_size(info, I->src[s].size)) {
         avail |= 1u << s;
         uniforms[s] = info->uniform;
      }
   }
   if (!avail)
      return false;

   bool swap_cmp = false;
   unsigned best = agx3b_fcmpsel_late_best_mask(ctx, I, avail, uniforms,
                                                block_in_loop, &swap_cmp);
   if (!best)
      return false;

   u_foreach_bit(s, best) {
      agx_replace_src(I, s, agx_uniform(uniforms[s], I->src[s].size));
   }
   if (swap_cmp) {
      agx_index tmp = I->src[0];
      I->src[0] = I->src[1];
      I->src[1] = tmp;
      I->fcond = agx3b_reverse_fcond(I->fcond);
   }
   return true;
}

static bool
agx3b_isel_record_uses(const agx_context *ctx, const agx_instr *I,
                       const BITSET_WORD *is_immediate, const uint64_t *values,
                       int32_t *ssa_to_entry, unsigned probe_uniform,
                       uint32_t weight, struct const_table *constants)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || ctx->is_preamble ||
       !((I->op == AGX_OPCODE_ICMP && I->nr_srcs == 2) ||
         (I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4)) ||
       probe_uniform + 2 > 512)
      return false;

   unsigned avail = 0;
   unsigned uniforms[4] = {probe_uniform, probe_uniform, probe_uniform,
                           probe_uniform};
   agx_foreach_ssa_src(I, s) {
      if (BITSET_TEST(is_immediate, I->src[s].value))
         avail |= 1u << s;
   }
   unsigned best = agx3b_isel_best_mask(ctx, I, avail, uniforms);
   if (!best)
      return false;

   u_foreach_bit(s, best) {
      record_ssa_use(constants, ssa_to_entry, values, I->src[s].value,
                     I->src[s].size, weight);
   }
   return true;
}

static bool
agx3b_isel_apply_uniforms(const agx_context *ctx, agx_instr *I,
                          const BITSET_WORD *is_immediate,
                          const uint64_t *values, int32_t *ssa_to_entry,
                          struct const_table *constants)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || ctx->is_preamble ||
       !((I->op == AGX_OPCODE_ICMP && I->nr_srcs == 2) ||
         (I->op == AGX_OPCODE_ICMPSEL && I->nr_srcs == 4)))
      return false;

   unsigned avail = 0;
   unsigned uniforms[4] = {0};
   agx_foreach_ssa_src(I, s) {
      if (!BITSET_TEST(is_immediate, I->src[s].value))
         continue;
      struct constant_info *info =
         lookup_ssa_const(constants, ssa_to_entry, values, I->src[s].value);
      if (const_info_valid_for_size(info, I->src[s].size)) {
         avail |= 1u << s;
         uniforms[s] = info->uniform;
      }
   }
   unsigned best = agx3b_isel_best_mask(ctx, I, avail, uniforms);
   if (!best)
      return false;

   u_foreach_bit(s, best) {
      agx_replace_src(I, s, agx_uniform(uniforms[s], I->src[s].size));
   }
   return true;
}

/* The late AGX3 round promotes constants that AGX3 constant materialization
 * and CF/modifier lowering (e.g. 0x7fffffff/0x80000000 bitops and materialized
 * IADD/IMAD/float/FCMPSEL/ICMPSEL constants) left in GPRs for native
 * uniform-operand forms. */
static bool
late_agx3_float_use(agx_context *ctx, const agx_instr *I, unsigned s,
                    unsigned uniform, enum agx_size size, bool block_in_loop)
{
   if (I->op == AGX_OPCODE_BITOP || I->op == AGX_OPCODE_IADD ||
       (I->op == AGX_OPCODE_IMAD &&
        (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C || s == 2)) ||
       (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
        (I->op == AGX_OPCODE_BFI || I->op == AGX_OPCODE_BFEIL ||
         I->op == AGX_OPCODE_ASR)))
      return agx3_integer_accepts_uniform(ctx, I, s, uniform, size);

   if (agx_isa_is_agx3(ctx->key->dev.encoding) &&
       agx3b_is_unary_float_op(I->op)) {
      if (s != 0 || I->nr_srcs != 1 || uniform >= AGX_NUM_UNIFORMS ||
          agx3b_avoids_half_float_uniform_in_loop(ctx, I, size,
                                                  block_in_loop))
         return false;
      agx_instr candidate = *I;
      agx_index src0 = agx_replace_index(I->src[0], agx_uniform(uniform, size));
      candidate.src = &src0;
      return agx3b_uniform_unary_float_instruction(ctx, &candidate, false,
                                                   NULL);
   }

   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B) {
      if (agx3b_avoids_half_float_uniform_in_loop(ctx, I, size, block_in_loop))
         return false;
      return (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
              I->op == AGX_OPCODE_FFMA || I->op == AGX_OPCODE_HADD ||
              I->op == AGX_OPCODE_HMUL || I->op == AGX_OPCODE_HFMA) &&
             agx3b_float_accepts_uniform(ctx, I, s, uniform, size);
   }

   if (I->op == AGX_OPCODE_IF_FCMP || I->op == AGX_OPCODE_WHILE_FCMP ||
       I->op == AGX_OPCODE_BREAK_IF_FCMP) {
      return !ctx->is_preamble && I->nr_srcs == 2 && s == 1 &&
             I->src[0].type == AGX_INDEX_NORMAL &&
             I->src[0].size == AGX_SIZE_32 && !I->src[0].abs &&
             !I->src[0].neg && !I->src[0].memory &&
             agx_channels(I->src[0]) == 1 && !I->src[1].abs &&
             !I->src[1].neg && !I->src[1].memory &&
             agx_instr_accepts_uniform(ctx->key->dev.encoding, I->op, s,
                                       uniform, size);
   }

   if ((I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_WHILE_ICMP ||
        I->op == AGX_OPCODE_BREAK_IF_ICMP) &&
       uniform >= 256) {
      return !ctx->is_preamble && I->nr_srcs == 2 && s == 1 &&
             I->src[0].type == AGX_INDEX_NORMAL &&
             I->src[0].size == AGX_SIZE_32 && !I->src[0].abs &&
             !I->src[0].neg && !I->src[0].memory &&
             agx_channels(I->src[0]) == 1 && !I->src[1].abs &&
             !I->src[1].neg && !I->src[1].memory &&
             agx_instr_accepts_uniform(ctx->key->dev.encoding, I->op, s,
                                       uniform, size);
   }

   return (I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL ||
           I->op == AGX_OPCODE_FFMA || I->op == AGX_OPCODE_HADD ||
           I->op == AGX_OPCODE_HMUL || I->op == AGX_OPCODE_HFMA) &&
          agx3c_float_accepts_uniform(ctx, I, s, uniform, size);
}

static bool
m5_isel_record_uses(const agx_context *ctx, const agx_instr *I,
                    const BITSET_WORD *is_immediate, const uint64_t *values,
                    int32_t *ssa_to_entry, unsigned probe_uniform,
                    uint32_t weight, struct const_table *constants)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C || ctx->is_preamble ||
       I->op != AGX_OPCODE_ICMPSEL || I->nr_srcs != 4 || probe_uniform >= 512)
      return false;

   unsigned avail = 0;
   unsigned uniforms[4] = {probe_uniform, probe_uniform, probe_uniform,
                           probe_uniform};
   agx_foreach_ssa_src(I, s) {
      if (BITSET_TEST(is_immediate, I->src[s].value))
         avail |= 1u << s;
   }
   unsigned best = m5_isel_best_mask(ctx, I, avail, uniforms, NULL, NULL);
   if (!best)
      return false;

   u_foreach_bit(s, best) {
      record_ssa_use(constants, ssa_to_entry, values, I->src[s].value,
                     I->src[s].size, weight);
   }
   return true;
}

static bool
m5_isel_apply_uniforms(const agx_context *ctx, agx_instr *I,
                       const BITSET_WORD *is_immediate, const uint64_t *values,
                       int32_t *ssa_to_entry, struct const_table *constants)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C || ctx->is_preamble ||
       I->op != AGX_OPCODE_ICMPSEL || I->nr_srcs != 4)
      return false;

   unsigned avail = 0;
   unsigned uniforms[4] = {0};
   agx_foreach_ssa_src(I, s) {
      if (!BITSET_TEST(is_immediate, I->src[s].value))
         continue;
      struct constant_info *info =
         lookup_ssa_const(constants, ssa_to_entry, values, I->src[s].value);
      if (const_info_valid_for_size(info, I->src[s].size)) {
         avail |= 1u << s;
         uniforms[s] = info->uniform;
      }
   }
   bool swap_cmp = false;
   enum agx_icond rev = I->icond;
   unsigned best = m5_isel_best_mask(ctx, I, avail, uniforms, &swap_cmp, &rev);
   if (!best)
      return false;

   u_foreach_bit(s, best) {
      agx_replace_src(I, s, agx_uniform(uniforms[s], I->src[s].size));
   }
   if (swap_cmp) {
      agx_index tmp = I->src[0];
      I->src[0] = I->src[1];
      I->src[1] = tmp;
      I->icond = rev;
   }
   return true;
}

static unsigned
m5_fcmpsel_candidate_mask(const agx_context *ctx, const agx_instr *I,
                          const BITSET_WORD *is_immediate,
                          const uint64_t *values, unsigned probe_uniform,
                          bool skip_minifloat)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->is_preamble ||
       I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4 || probe_uniform >= 512)
      return 0;

   if (agx_fcmpsel_is_tied_minmax(I)) {
      const bool imm0 = I->src[0].type == AGX_INDEX_NORMAL &&
                        BITSET_TEST(is_immediate, I->src[0].value);
      const bool imm1 = I->src[1].type == AGX_INDEX_NORMAL &&
                        BITSET_TEST(is_immediate, I->src[1].value);
      if (imm1 && !imm0) {
         if (skip_minifloat &&
             m5_fcmpsel_prefer_inline_minifloat(I, 1, values[I->src[1].value]))
            return 0;
         unsigned uniforms[4] = {0, probe_uniform, 0, probe_uniform};
         return m5_fcmpsel_mask_encodes(ctx, I, 0xa, uniforms) ? 0xa : 0;
      } else if (imm0 && !imm1 && I->src[0].size == AGX_SIZE_32 &&
                 !I->src[0].abs && !I->src[0].neg &&
                 I->src[1].type == AGX_INDEX_NORMAL &&
                 m5_fcmpsel_normal_f32(values[I->src[0].value])) {
         if (skip_minifloat &&
             m5_fcmpsel_prefer_inline_minifloat(I, 0, values[I->src[0].value]))
            return 0;
         agx_instr swapped = *I;
         agx_index ssrc[4] = {I->src[1], I->src[0], I->src[3], I->src[2]};
         swapped.src = ssrc;
         unsigned uniforms[4] = {0, probe_uniform, 0, probe_uniform};
         return m5_fcmpsel_mask_encodes(ctx, &swapped, 0xa, uniforms) ? 0x5 : 0;
      }
      return 0;
   }

   unsigned avail = 0;
   unsigned uniforms[4] = {probe_uniform, probe_uniform, probe_uniform,
                           probe_uniform};
   agx_foreach_ssa_src(I, s) {
      if (BITSET_TEST(is_immediate, I->src[s].value) &&
          !(skip_minifloat &&
            m5_fcmpsel_prefer_inline_minifloat(I, s, values[I->src[s].value])))
         avail |= 1u << s;
   }
   return m5_fcmpsel_best_mask(ctx, I, avail, uniforms);
}

static bool
m5_fcmpsel_record_uses(const agx_context *ctx, const agx_instr *I,
                       const BITSET_WORD *is_immediate, const uint64_t *values,
                       int32_t *ssa_to_entry, unsigned probe_uniform,
                       bool skip_minifloat, uint32_t weight,
                       struct const_table *constants)
{
   unsigned best = m5_fcmpsel_candidate_mask(ctx, I, is_immediate, values,
                                             probe_uniform, skip_minifloat);
   if (!best)
      return false;

   if (agx_fcmpsel_is_tied_minmax(I)) {
      const unsigned s = (best == 0xa) ? 1 : 0;
      record_ssa_use(constants, ssa_to_entry, values, I->src[s].value,
                     I->src[s].size, weight);
      return true;
   }

   u_foreach_bit(s, best) {
      record_ssa_use(constants, ssa_to_entry, values, I->src[s].value,
                     I->src[s].size, weight);
   }
   return true;
}

static bool
m5_fcmpsel_apply_uniforms(const agx_context *ctx, agx_instr *I,
                          const BITSET_WORD *is_immediate,
                          const uint64_t *values, int32_t *ssa_to_entry,
                          bool skip_minifloat, struct const_table *constants)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3C ||
       ctx->is_preamble ||
       I->op != AGX_OPCODE_FCMPSEL || I->nr_srcs != 4)
      return false;

   if (agx_fcmpsel_is_tied_minmax(I)) {
      const bool imm0 = I->src[0].type == AGX_INDEX_NORMAL &&
                        BITSET_TEST(is_immediate, I->src[0].value);
      const bool imm1 = I->src[1].type == AGX_INDEX_NORMAL &&
                        BITSET_TEST(is_immediate, I->src[1].value);
      if (imm1 && !imm0) {
         if (skip_minifloat &&
             m5_fcmpsel_prefer_inline_minifloat(I, 1, values[I->src[1].value]))
            return false;
         struct constant_info *info =
            lookup_ssa_const(constants, ssa_to_entry, values, I->src[1].value);
         if (const_info_valid_for_size(info, I->src[1].size) &&
             const_info_valid_for_size(info, I->src[3].size)) {
            unsigned uniforms[4] = {0, info->uniform, 0, info->uniform};
            if (m5_fcmpsel_mask_encodes(ctx, I, 0xa, uniforms)) {
               agx_replace_src(I, 1,
                               agx_uniform(info->uniform, I->src[1].size));
               agx_replace_src(I, 3,
                               agx_uniform(info->uniform, I->src[3].size));
               return true;
            }
         }
      } else if (imm0 && !imm1 && I->src[0].size == AGX_SIZE_32 &&
                 !I->src[0].abs && !I->src[0].neg &&
                 I->src[1].type == AGX_INDEX_NORMAL &&
                 m5_fcmpsel_normal_f32(values[I->src[0].value])) {
         if (skip_minifloat &&
             m5_fcmpsel_prefer_inline_minifloat(I, 0, values[I->src[0].value]))
            return false;
         struct constant_info *info =
            lookup_ssa_const(constants, ssa_to_entry, values, I->src[0].value);
         if (const_info_valid_for_size(info, I->src[0].size) &&
             const_info_valid_for_size(info, I->src[2].size)) {
            agx_instr swapped = *I;
            agx_index ssrc[4] = {I->src[1], I->src[0], I->src[3], I->src[2]};
            swapped.src = ssrc;
            unsigned uniforms[4] = {0, info->uniform, 0, info->uniform};
            if (m5_fcmpsel_mask_encodes(ctx, &swapped, 0xa, uniforms)) {
               agx_index tmp0 = I->src[0], tmp2 = I->src[2];
               I->src[0] = I->src[1];
               I->src[1] = tmp0;
               I->src[2] = I->src[3];
               I->src[3] = tmp2;
               agx_replace_src(I, 1,
                               agx_uniform(info->uniform, I->src[1].size));
               agx_replace_src(I, 3,
                               agx_uniform(info->uniform, I->src[3].size));
               return true;
            }
         }
      }
      return false;
   }

   unsigned avail = 0;
   unsigned uniforms[4] = {0};
   agx_foreach_ssa_src(I, s) {
      if (!BITSET_TEST(is_immediate, I->src[s].value))
         continue;
      if (skip_minifloat &&
          m5_fcmpsel_prefer_inline_minifloat(I, s, values[I->src[s].value]))
         continue;
      struct constant_info *info =
         lookup_ssa_const(constants, ssa_to_entry, values, I->src[s].value);
      if (const_info_valid_for_size(info, I->src[s].size)) {
         avail |= 1u << s;
         uniforms[s] = info->uniform;
      }
   }
   unsigned best = m5_fcmpsel_best_mask(ctx, I, avail, uniforms);
   if (best) {
      u_foreach_bit(s, best) {
         agx_replace_src(I, s, agx_uniform(uniforms[s], I->src[s].size));
      }
      return true;
   }
   return false;
}

static bool
agx3b_tied_minmax_candidate(const agx_context *ctx, const agx_instr *I,
                            const BITSET_WORD *is_immediate, unsigned *u_out)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B || ctx->is_preamble ||
       I->op != AGX_OPCODE_FCMPSEL || I->nr_dests != 1 || I->nr_srcs != 4 ||
       I->saturate || I->invert_cond ||
       (I->fcond != AGX_FCOND_LTN && I->fcond != AGX_FCOND_GTN) ||
       (I->dest[0].size != AGX_SIZE_32 && I->dest[0].size != AGX_SIZE_16) ||
       agx_channels(I->dest[0]) != 1 || !agx_fcmpsel_is_tied_minmax(I))
      return false;

   for (unsigned i = 0; i < 4; ++i) {
      if (I->src[i].type != AGX_INDEX_NORMAL ||
          I->src[i].size != I->dest[0].size ||
          agx_channels(I->src[i]) != 1 || I->src[i].memory ||
          I->src[i].abs || I->src[i].neg)
         return false;
   }

   const bool imm0 = BITSET_TEST(is_immediate, I->src[0].value);
   const bool imm1 = BITSET_TEST(is_immediate, I->src[1].value);
   if (imm0 == imm1)
      return false;

   *u_out = imm1 ? 1u : 0u;
   return true;
}

static bool
agx3b_tied_minmax_uniform_ok(enum agx_size size, unsigned uniform,
                             unsigned max_uniforms, bool block_in_loop)
{
   const unsigned limit = MIN2(max_uniforms, 512u);
   if (uniform + agx_size_align_16(size) > limit)
      return false;
   if (size == AGX_SIZE_32 && (uniform & 1u))
      return false;
   if (size == AGX_SIZE_16 && block_in_loop && uniform >= 256)
      return false;
   return true;
}

static bool
agx3b_tied_minmax_record_uses(const agx_context *ctx, const agx_instr *I,
                              const BITSET_WORD *is_immediate,
                              const uint64_t *values, int32_t *ssa_to_entry,
                              unsigned probe_uniform, unsigned max_uniforms,
                              bool block_in_loop, uint32_t weight,
                              struct const_table *constants)
{
   unsigned u;
   if (!agx3b_tied_minmax_candidate(ctx, I, is_immediate, &u))
      return false;

   if (agx3b_tied_minmax_uniform_ok(I->src[u].size, probe_uniform,
                                    max_uniforms, block_in_loop))
      record_ssa_use(constants, ssa_to_entry, values, I->src[u].value,
                     I->src[u].size, weight);
   return true;
}

static bool
agx3b_tied_minmax_apply_uniforms(const agx_context *ctx, agx_instr *I,
                                 const BITSET_WORD *is_immediate,
                                 const uint64_t *values, int32_t *ssa_to_entry,
                                 unsigned max_uniforms, bool block_in_loop,
                                 struct const_table *constants)
{
   unsigned u;
   if (!agx3b_tied_minmax_candidate(ctx, I, is_immediate, &u))
      return false;

   struct constant_info *info =
      lookup_ssa_const(constants, ssa_to_entry, values, I->src[u].value);
   if (const_info_valid_for_size(info, I->src[u].size) &&
       const_info_valid_for_size(info, I->src[u + 2].size) &&
       agx3b_tied_minmax_uniform_ok(I->src[u].size, info->uniform,
                                    max_uniforms, block_in_loop)) {
      agx_replace_src(I, u, agx_uniform(info->uniform, I->src[u].size));
      agx_replace_src(I, u + 2,
                      agx_uniform(info->uniform, I->src[u + 2].size));
   }
   return true;
}

/* The late round runs last but sees some of the hottest constants: the sign
 * masks, zeros and ones that legalization materializes at every use, loops
 * included. If the ordinary round has more constants than fit, it fills the
 * uniform file down to constants used once outside any loop, which leaves those
 * no slot. Keep single-use constants that the late round could promote as well
 * out of the last few slots. The late round still promotes them, after anything
 * hotter, if there is room; otherwise they cost one move each. */
#define LATE_ROUND_RESERVE_16 8

static bool
has_late_round(const agx_context *ctx)
{
   return (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
           ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) &&
          !ctx->is_preamble && !ctx->key->g17p_rodata_hint &&
          !(agx_compiler_debug & AGX_DBG_NOOPT);
}

static bool
late_round_takes_use(agx_context *ctx, const agx_instr *I, unsigned s,
                     unsigned uniform, bool block_in_loop)
{
   const unsigned uniforms[4] = {uniform, uniform, uniform, uniform};
   return late_agx3_float_use(ctx, I, s, uniform, I->src[s].size,
                              block_in_loop) ||
          (I->op == AGX_OPCODE_FCMPSEL &&
           agx3b_fcmpsel_late_mask_encodes(ctx, I, 1u << s, uniforms,
                                           block_in_loop, NULL));
}

/* The late round has no form for the constants this instruction reads. */
static void
mark_ordinary_only(struct const_table *constants, const agx_instr *I,
                   const BITSET_WORD *is_immediate, const int32_t *ssa_to_entry)
{
   agx_foreach_ssa_src(I, s) {
      const uint32_t v = I->src[s].value;
      if (BITSET_TEST(is_immediate, v) && ssa_to_entry[v] >= 0)
         constants->entries[ssa_to_entry[v]].ordinary_only = true;
   }
}

static bool
rodata_range_overlaps_hole(unsigned start, unsigned len,
                           const uint16_t *half_holes, unsigned hole_head,
                           unsigned hole_tail)
{
   const unsigned end = start + len;
   for (unsigned h = hole_head; h < hole_tail; ++h) {
      if (half_holes[h] >= end)
         break;
      if (half_holes[h] >= start)
         return true;
   }
   return false;
}

static void
pass(agx_context *ctx, bool late_m5_float)
{
   /* Flat stack-backed pool + open-addressed u64 -> entry index table */
   struct const_table constants;
   const_table_init(&constants);

   /* Map from SSA indices to immediate values and const_table indices.
    * Entries are only accessed when is_immediate[v] is set, and are
    * initialized lazily when visiting MOV_IMM definitions. */
   uint64_t stack_values[1024];
   uint64_t *values = ctx->alloc <= ARRAY_SIZE(stack_values)
                         ? stack_values
                         : malloc(ctx->alloc * sizeof(*values));

   int32_t stack_ssa_to_entry[1024];
   int32_t *ssa_to_entry = ctx->alloc <= ARRAY_SIZE(stack_ssa_to_entry)
                              ? stack_ssa_to_entry
                              : malloc(ctx->alloc * sizeof(*ssa_to_entry));

   /* Set of SSA indices that map to immediate values */
   BITSET_DECLARE(stack_is_immediate, 1024);
   BITSET_WORD *is_immediate =
      ctx->alloc <= 1024
         ? stack_is_immediate
         : calloc(BITSET_WORDS(ctx->alloc), sizeof(BITSET_WORD));
   if (is_immediate == stack_is_immediate)
      memset(stack_is_immediate, 0, BITSET_BYTES(ctx->alloc));

   /* On G18G, late-round loop FCMPSEL promotion only targets MOV_IMM
    * definitions that themselves live inside a loop: promoting a loop-invariant
    * constant hoisted before the loop saves zero loop-body ldimms while turning
    * fast register fcmpsels into slower uniform-operand selects (measured
    * +3.44% slower on compute.tiled_lighting on Apple M6 G18G B1). */
   BITSET_DECLARE(stack_is_loop_immediate, 1024);
   BITSET_WORD *is_loop_immediate = NULL;
   if (late_m5_float && ctx->key->dev.emit_agx3d) {
      is_loop_immediate =
         ctx->alloc <= 1024
            ? stack_is_loop_immediate
            : calloc(BITSET_WORDS(ctx->alloc), sizeof(BITSET_WORD));
      if (is_loop_immediate == stack_is_loop_immediate)
         memset(stack_is_loop_immediate, 0, BITSET_BYTES(ctx->alloc));
   }
   const BITSET_WORD *fcmpsel_imm =
      is_loop_immediate ? is_loop_immediate : is_immediate;

   struct constant_info *stack_flat[CONST_TABLE_INLINE_CAP];
   struct constant_info **flat = stack_flat;

   /* AGX3 image writes can address a four-half-aligned PBE heap across
    * the full file. Reserve its pointer and eight blend halves for a
    * spilling epilog, independently of the low uniform DMA limit.
    */
   const unsigned max_uniforms =
      agx_isa_is_agx3(ctx->key->dev.encoding) &&
            ctx->stage == MESA_SHADER_FRAGMENT
         ? AGX_NUM_UNIFORMS - 4 - 8
         : AGX_NUM_UNIFORMS;

   /* Probe uniform acceptance where the first promoted constant will land:
    * the range starts 32-bit aligned on AGX3, and aligned f32 operands
    * (FFMA, FADD, FMUL, FCMPSEL) refuse an odd index. Probing the raw count
    * after a preamble that ends on a 16-bit export refused every such use.
    */
   unsigned probe_uniform =
      ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2
         ? ALIGN_POT(ctx->out->push_count, 2)
         : ctx->out->push_count;
   if (late_m5_float && probe_uniform >= max_uniforms &&
       ctx->out->rodata.size_16 >= 2)
      probe_uniform = ctx->out->rodata.base_uniform;
   const unsigned pair_probe =
      late_m5_float && ctx->out->rodata.size_16 >= 2 && probe_uniform > 508
         ? MIN2(ctx->out->rodata.base_uniform, 508u)
         : probe_uniform;
   const unsigned push_before = ctx->out->push_count;

   unsigned nr_blocks = 0;
   uint8_t stack_loop_depth[128];
   uint8_t *loop_depth =
      build_loop_depth_map(ctx, stack_loop_depth, ARRAY_SIZE(stack_loop_depth),
                           &nr_blocks);

   /* Gather constant definitions and use */
   agx_foreach_block(ctx, block) {
      const uint8_t depth =
         block->index < nr_blocks ? loop_depth[block->index] : 0;
      const bool block_in_loop = depth > 0;
      const uint32_t weight = 1u << (3u * depth);
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_MOV_IMM) {
            assert(I->dest[0].type == AGX_INDEX_NORMAL);
            const uint32_t v = I->dest[0].value;
            BITSET_SET(is_immediate, v);
            if (is_loop_immediate && block_in_loop)
               BITSET_SET(is_loop_immediate, v);
            values[v] = I->imm;
            ssa_to_entry[v] = SSA_ENTRY_UNRESOLVED;
         } else if (late_m5_float) {
            unsigned multiplier;
            if (m5_constant_fma_pair(ctx, I, is_immediate, pair_probe,
                                     block_in_loop, true, &multiplier)) {
               record_ssa_use(&constants, ssa_to_entry, values,
                              I->src[multiplier].value, I->src[multiplier].size,
                              weight);
               record_ssa_use(&constants, ssa_to_entry, values, I->src[2].value,
                              I->src[2].size, weight);
               continue;
            }
            if (agx3b_isel_record_uses(ctx, I, is_immediate, values,
                                       ssa_to_entry, probe_uniform, weight,
                                       &constants))
               continue;
            if (m5_isel_record_uses(ctx, I, is_immediate, values, ssa_to_entry,
                                    probe_uniform, weight, &constants))
               continue;
            if (m5_fcmpsel_record_uses(
                   ctx, I, block_in_loop ? fcmpsel_imm : is_immediate, values,
                   ssa_to_entry, probe_uniform, !block_in_loop, weight,
                   &constants))
               continue;
            if (agx3b_tied_minmax_record_uses(ctx, I, is_immediate, values,
                                              ssa_to_entry, probe_uniform,
                                              max_uniforms, block_in_loop,
                                              weight, &constants))
               continue;
            if (agx3b_fcmpsel_late_record_uses(ctx, I, is_immediate, values,
                                               ssa_to_entry, probe_uniform,
                                               block_in_loop, weight,
                                               &constants))
               continue;
            agx_foreach_ssa_src(I, s) {
               if (BITSET_TEST(is_immediate, I->src[s].value) &&
                   late_agx3_float_use(ctx, I, s, probe_uniform, I->src[s].size,
                                       block_in_loop))
                  record_ssa_use(&constants, ssa_to_entry, values,
                                 I->src[s].value, I->src[s].size, weight);
            }
         } else {
            unsigned multiplier;
            const bool mad_pair = agx3_constant_mad_pair(
               ctx, I, is_immediate, probe_uniform, &multiplier);
            if (mad_pair ||
                m5_constant_fma_pair(ctx, I, is_immediate, probe_uniform,
                                     block_in_loop, false, &multiplier)) {
               record_ssa_use(&constants, ssa_to_entry, values,
                              I->src[multiplier].value, I->src[multiplier].size,
                              weight);
               record_ssa_use(&constants, ssa_to_entry, values, I->src[2].value,
                              I->src[2].size, weight);
               if (mad_pair)
                  mark_ordinary_only(&constants, I, is_immediate, ssa_to_entry);
               continue;
            }
            if (agx3b_isel_record_uses(ctx, I, is_immediate, values,
                                       ssa_to_entry, probe_uniform, weight,
                                       &constants))
               continue;
            if (m5_isel_record_uses(ctx, I, is_immediate, values, ssa_to_entry,
                                    probe_uniform, weight, &constants))
               continue;
            /* Ordinary-round FCMPSEL promotion stays disabled for AGX3D compute
             * so FCMPSEL constants do not displace <256 float/int uniform slots
             * before agx_lower_uniform_sources; AGX3D compute promotes them in
             * the late round instead (keeping loop-body FCMPSELs restricted to
             * loop-defined immediates). */
            if (!(ctx->key->dev.emit_agx3d &&
                  ctx->stage == MESA_SHADER_COMPUTE) &&
                m5_fcmpsel_record_uses(ctx, I, is_immediate, values,
                                       ssa_to_entry, probe_uniform, false,
                                       weight, &constants))
               continue;
            if (agx3b_tied_minmax_record_uses(ctx, I, is_immediate, values,
                                              ssa_to_entry, probe_uniform,
                                              max_uniforms, block_in_loop,
                                              weight, &constants))
               continue;
            agx_foreach_ssa_src(I, s) {
               if (!BITSET_TEST(is_immediate, I->src[s].value))
                  continue;
               const uint32_t v = I->src[s].value;
               uint64_t val = values[v];
               enum agx_size sz = I->src[s].size;
               bool clear_mod = false;
               const unsigned use_probe =
                  ALIGN_POT(probe_uniform, agx_size_align_16(sz));
               if (constant_use_accepts_uniform(ctx, I, s, use_probe, sz,
                                                block_in_loop)) {
                  record_ssa_use(&constants, ssa_to_entry, values, v, sz,
                                 weight);
                  constants.entries[ssa_to_entry[v]].ordinary_only |=
                     !late_round_takes_use(ctx, I, s, use_probe,
                                           block_in_loop);
               } else if (agx3_effective_float_const(ctx, I, s, val,
                                                     block_in_loop, &val, &sz,
                                                     &clear_mod)) {
                  const unsigned eff_probe =
                     ALIGN_POT(probe_uniform, agx_size_align_16(sz));
                  if (constant_use_accepts_uniform_effective(
                         ctx, I, s, eff_probe, sz, clear_mod, block_in_loop))
                     record_use_val(&constants, val, sz, weight);
               }
            }
         }
      }
   }

   /* Early exit if there were no constants */
   const unsigned flat_count = constants.count;
   if (flat_count == 0)
      goto out;

   /* Collect nodes that are promotable (flat pool is already dense). */
   if (flat_count > ARRAY_SIZE(stack_flat))
      flat = malloc(flat_count * sizeof(*flat));

   for (unsigned i = 0; i < flat_count; ++i)
      flat[i] = &constants.entries[i];

   if (!late_m5_float && has_late_round(ctx)) {
      unsigned size_16 = 0;
      for (unsigned i = 0; i < flat_count; ++i)
         size_16 += flat[i]->align_16;

      if (push_before + size_16 > max_uniforms) {
         for (unsigned i = 0; i < flat_count; ++i)
            flat[i]->can_wait =
               flat[i]->weighted_uses == 1 && !flat[i]->ordinary_only;
      }
   }

   /* Select constants. Even when we can promote everything, sorting keeps hot
    * constants in lower uniforms, required by some instructions.
    */
   qsort(flat, flat_count, sizeof(*flat), priority_compare);

   /* Promote as many constants as we can. Track 16-bit alignment padding holes
    * left inside rodata when aligning wider constants so subsequent 16-bit
    * constants pack into them instead of wasting uniform slots and rodata. */
   const bool had_initial_rodata = late_m5_float && ctx->out->rodata.size_16;
   bool has_rodata = had_initial_rodata;
   unsigned placed_width_mask = 0;
   bool placed_upper_bits = false;
   uint16_t half_holes[32];
   unsigned hole_head = 0, hole_tail = 0;
   for (unsigned i = 0; i < flat_count; ++i) {
      struct constant_info *info = flat[i];
      assert(info->weighted_uses > 0);

      const bool info_upper_bits =
         (info->align_16 == 1 && (info->value >> 16) != 0) ||
         (info->align_16 == 2 && (info->value >> 32) != 0);

      /* Reuse aligned sub-words or cross-width matches already placed in
       * rodata before allocating new uniform slots (both in the ordinary round
       * across AGX2..AGX3 and in the late AGX3 round). When rodata started
       * empty and every entry placed so far shares info->align_16 (with no
       * upper-bit truncation), unique 64-bit table keys cannot match any
       * aligned slot, so skip the O(N) scan. Never alias an active unfilled
       * alignment hole that a later constant may overwrite. */
      const bool skip_reuse_scan =
         !had_initial_rodata && !placed_upper_bits && !info_upper_bits &&
         placed_width_mask == (1u << info->align_16);
      if (ctx->out->rodata.size_16 && !skip_reuse_scan) {
         const unsigned base = ctx->out->rodata.base_uniform;
         const unsigned size_16 = ctx->out->rodata.size_16;
         const unsigned align = info->align_16;
         const unsigned k_start = ALIGN_POT(base, align) - base;
         bool reused = false;
         for (unsigned k = k_start; k + align <= size_16; k += align) {
            if (!rodata_range_overlaps_hole(base + k, align, half_holes,
                                            hole_head, hole_tail) &&
                memcmp(&ctx->rodata[k], &info->value, align * 2) == 0) {
               info->uniform = base + k;
               info->promoted = true;
               reused = true;
               break;
            }
         }
         if (reused)
            continue;
      }

      if (has_rodata && info->align_16 == 1 && hole_head < hole_tail) {
         unsigned uniform = half_holes[hole_head++];
         if (hole_head == hole_tail)
            hole_head = hole_tail = 0;
         info->uniform = uniform;
         info->promoted = true;
         unsigned uniform_offs = uniform - ctx->out->rodata.base_uniform;
         assert(uniform_offs < ARRAY_SIZE(ctx->rodata));
         memcpy(&ctx->rodata[uniform_offs], &info->value, 2);
         placed_width_mask |= 1u << info->align_16;
         placed_upper_bits |= info_upper_bits;
         continue;
      }

      if (has_rodata && info->align_16 == 2 && hole_head + 1 < hole_tail) {
         bool packed = false;
         for (unsigned h = hole_head; h + 1 < hole_tail; ++h) {
            if ((half_holes[h] & 1u) == 0 &&
                half_holes[h + 1] == half_holes[h] + 1u) {
               unsigned uniform = half_holes[h];
               if (h + 2 < hole_tail) {
                  memmove(&half_holes[h], &half_holes[h + 2],
                          (hole_tail - h - 2) * sizeof(half_holes[0]));
               }
               hole_tail -= 2;
               if (hole_head == hole_tail)
                  hole_head = hole_tail = 0;
               info->uniform = uniform;
               info->promoted = true;
               unsigned uniform_offs = uniform - ctx->out->rodata.base_uniform;
               assert(uniform_offs + 2 <= ARRAY_SIZE(ctx->rodata));
               memcpy(&ctx->rodata[uniform_offs], &info->value, 4);
               placed_width_mask |= 1u << info->align_16;
               placed_upper_bits |= info_upper_bits;
               packed = true;
               break;
            }
         }
         if (packed)
            continue;
      }

      /* Try to assign a uniform */
      /* Native Ioto publishes 32-bit uniform words. Align the beginning of
       * the constant range even when its first constant is only 16 bits. */
      unsigned range_align = ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2 &&
                             !has_rodata ? MAX2(info->align_16, 2) : info->align_16;
      unsigned prev_count = ctx->out->push_count;
      unsigned uniform = ALIGN_POT(prev_count, range_align);
      unsigned new_count = uniform + info->align_16;
      if (new_count >
          max_uniforms - (info->can_wait ? LATE_ROUND_RESERVE_16 : 0))
         continue;

      /* Set the base for the first constant. This avoids uploading an extra
       * zero if we needed to pad, compared to doing this before the loop. Same
       * shader code, but slightly more efficient USC record.
       */
      if (!has_rodata) {
         ctx->out->rodata.base_uniform = uniform;
         has_rodata = true;
      } else {
         for (unsigned h = prev_count; h < uniform; ++h) {
            ctx->rodata[h - ctx->out->rodata.base_uniform] = 0;
            if (hole_tail < ARRAY_SIZE(half_holes))
               half_holes[hole_tail++] = (uint16_t)h;
         }
      }

      info->uniform = uniform;
      info->promoted = true;
      ctx->out->push_count = new_count;

      unsigned size_B = info->align_16 * 2;
      unsigned uniform_offs = uniform - ctx->out->rodata.base_uniform;
      assert(uniform_offs < ARRAY_SIZE(ctx->rodata));
      memcpy(&ctx->rodata[uniform_offs], &info->value, size_B);

      ctx->out->rodata.size_16 = new_count - ctx->out->rodata.base_uniform;
      placed_width_mask |= 1u << info->align_16;
      placed_upper_bits |= info_upper_bits;
   }

   /* Keep the trailing half inside the owned constant blob and uniform
    * allocation; the native uploader cannot load half of a 32-bit word. */
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2 &&
       (ctx->out->rodata.size_16 & 1)) {
      ctx->rodata[ctx->out->rodata.size_16++] = 0;
      ctx->out->push_count++;
   }

   /* An inline-blend recompile must leave its constants where the split
    * main program has them (see agx_shader_key::g17p_rodata_hint). Keep the
    * ordinary placement whenever it already does; otherwise take each
    * constant's slot from the main's table. */
   const uint16_t *hint = ctx->key->g17p_rodata_hint;
   const unsigned hint_base = ctx->key->g17p_rodata_hint_base;
   const unsigned hint_size = ctx->key->g17p_rodata_hint_size_16;
   if (hint && hint_size && ctx->out->rodata.size_16 &&
       !(ctx->out->rodata.base_uniform == hint_base &&
         ctx->out->rodata.size_16 <= hint_size &&
         !memcmp(ctx->rodata, hint, ctx->out->rodata.size_16 * 2)) &&
       push_before <= hint_base) {
      unsigned end = 0;
      for (unsigned i = 0; i < flat_count; ++i) {
         struct constant_info *info = flat[i];
         info->promoted = false;
         const unsigned align = info->align_16;
         for (unsigned k = 0; k + align <= hint_size; ++k) {
            if ((hint_base + k) % align ||
                memcmp(&hint[k], &info->value, align * 2))
               continue;
            info->uniform = hint_base + k;
            info->promoted = true;
            end = MAX2(end, k + align);
            break;
         }
      }

      /* Whole 32-bit words, as above, taken from the main's table. */
      if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX2 && (end & 1))
         end++;
      assert(end <= hint_size && end <= ARRAY_SIZE(ctx->rodata));
      memcpy(ctx->rodata, hint, end * 2);
      ctx->out->rodata.base_uniform = end ? hint_base : 0;
      ctx->out->rodata.size_16 = end;
      ctx->out->push_count = end ? hint_base + end : push_before;
   }

   /* Promote in the IR */
   agx_foreach_block(ctx, block) {
      const bool block_in_loop =
         block->index < nr_blocks && loop_depth[block->index] > 0;
      agx_foreach_instr_in_block(block, I) {
         if (late_m5_float) {
            unsigned multiplier;
            if (m5_constant_fma_pair(ctx, I, is_immediate, pair_probe,
                                     block_in_loop, true, &multiplier)) {
               struct constant_info *m = lookup_ssa_const(
                  &constants, ssa_to_entry, values, I->src[multiplier].value);
               struct constant_info *c = lookup_ssa_const(
                  &constants, ssa_to_entry, values, I->src[2].value);
               if (const_info_valid_for_size(m, I->src[multiplier].size) &&
                   const_info_valid_for_size(c, I->src[2].size)) {
                  agx_instr candidate = *I;
                  agx_index sources[3];
                  memcpy(sources, I->src, sizeof(sources));
                  candidate.src = sources;
                  sources[multiplier] = agx_replace_index(
                     sources[multiplier],
                     agx_uniform(m->uniform, I->src[multiplier].size));
                  sources[2] = agx_replace_index(
                     sources[2], agx_uniform(c->uniform, I->src[2].size));
                  if (agx3_float_native_uniform(ctx, &candidate)) {
                     agx_replace_src(
                        I, multiplier,
                        agx_uniform(m->uniform, I->src[multiplier].size));
                     agx_replace_src(I, 2,
                                     agx_uniform(c->uniform, I->src[2].size));
                     continue;
                  }
               }
            }
            if (agx3b_isel_apply_uniforms(ctx, I, is_immediate, values,
                                          ssa_to_entry, &constants))
               continue;
            if (m5_isel_apply_uniforms(ctx, I, is_immediate, values,
                                       ssa_to_entry, &constants))
               continue;
            if (m5_fcmpsel_apply_uniforms(
                   ctx, I, block_in_loop ? fcmpsel_imm : is_immediate, values,
                   ssa_to_entry, !block_in_loop, &constants))
               continue;
            if (agx3b_tied_minmax_apply_uniforms(ctx, I, is_immediate, values,
                                                 ssa_to_entry, max_uniforms,
                                                 block_in_loop, &constants))
               continue;
            if (agx3b_fcmpsel_late_apply_uniforms(ctx, I, is_immediate, values,
                                                  ssa_to_entry, block_in_loop,
                                                  &constants))
               continue;
            agx_foreach_ssa_src(I, s) {
               if (!BITSET_TEST(is_immediate, I->src[s].value))
                  continue;
               struct constant_info *info = lookup_ssa_const(
                  &constants, ssa_to_entry, values, I->src[s].value);
               if (const_info_valid_for_size(info, I->src[s].size) &&
                   late_agx3_float_use(ctx, I, s, info->uniform, I->src[s].size,
                                       block_in_loop))
                  agx_replace_src(I, s,
                                  agx_uniform(info->uniform, I->src[s].size));
            }
            continue;
         }
         unsigned multiplier;
         if (agx3_constant_mad_pair(ctx, I, is_immediate, probe_uniform,
                                    &multiplier)) {
            struct constant_info *m = lookup_ssa_const(
               &constants, ssa_to_entry, values, I->src[multiplier].value);
            struct constant_info *c = lookup_ssa_const(
               &constants, ssa_to_entry, values, I->src[2].value);
            if (const_info_valid_for_size(m, I->src[multiplier].size) &&
                const_info_valid_for_size(c, I->src[2].size)) {
               agx_instr candidate = *I;
               agx_index sources[3];
               memcpy(sources, I->src, sizeof(sources));
               candidate.src = sources;
               sources[multiplier] = agx_replace_index(
                  sources[multiplier],
                  agx_uniform(m->uniform, I->src[multiplier].size));
               sources[2] = agx_replace_index(
                  sources[2], agx_uniform(c->uniform, I->src[2].size));
               struct agx3_uniform_integer_desc desc;
               if (agx3_uniform_integer_for_encoding(ctx->key->dev.encoding,
                                                     &candidate, false,
                                                     &desc)) {
                  /* Both values own valid uniforms before either source changes. */
                  agx_replace_src(
                     I, multiplier,
                     agx_uniform(m->uniform, I->src[multiplier].size));
                  agx_replace_src(I, 2,
                                  agx_uniform(c->uniform, I->src[2].size));
                  continue;
               }
            }
         }
         if (agx3b_isel_apply_uniforms(ctx, I, is_immediate, values,
                                       ssa_to_entry, &constants))
            continue;
         if (m5_constant_fma_pair(ctx, I, is_immediate, probe_uniform,
                                  block_in_loop, false, &multiplier)) {
            struct constant_info *m = lookup_ssa_const(
               &constants, ssa_to_entry, values, I->src[multiplier].value);
            struct constant_info *c = lookup_ssa_const(
               &constants, ssa_to_entry, values, I->src[2].value);
            if (const_info_valid_for_size(m, I->src[multiplier].size) &&
                const_info_valid_for_size(c, I->src[2].size)) {
               agx_instr candidate = *I;
               agx_index sources[3];
               memcpy(sources, I->src, sizeof(sources));
               candidate.src = sources;
               sources[multiplier] = agx_replace_index(
                  sources[multiplier],
                  agx_uniform(m->uniform, I->src[multiplier].size));
               sources[2] = agx_replace_index(
                  sources[2], agx_uniform(c->uniform, I->src[2].size));
               if (agx3_float_native_uniform(ctx, &candidate)) {
                  agx_replace_src(
                     I, multiplier,
                     agx_uniform(m->uniform, I->src[multiplier].size));
                  agx_replace_src(I, 2,
                                  agx_uniform(c->uniform, I->src[2].size));
                  continue;
               }
            }
         }
         if (m5_isel_apply_uniforms(ctx, I, is_immediate, values, ssa_to_entry,
                                    &constants))
            continue;
         if (!(ctx->key->dev.emit_agx3d &&
               ctx->stage == MESA_SHADER_COMPUTE) &&
             m5_fcmpsel_apply_uniforms(ctx, I, is_immediate, values,
                                       ssa_to_entry, false, &constants))
            continue;
         if (agx3b_tied_minmax_apply_uniforms(ctx, I, is_immediate, values,
                                              ssa_to_entry, max_uniforms,
                                              block_in_loop, &constants))
            continue;
         agx_foreach_ssa_src(I, s) {
            if (!BITSET_TEST(is_immediate, I->src[s].value))
               continue;

            const uint32_t v = I->src[s].value;
            uint64_t raw_val = values[v];
            struct constant_info *info =
               lookup_ssa_const(&constants, ssa_to_entry, values, v);

            if (const_info_valid_for_size(info, I->src[s].size) &&
                constant_use_accepts_uniform(ctx, I, s,
                                             info->uniform, I->src[s].size,
                                             block_in_loop)) {
               agx_replace_src(I, s, agx_uniform(info->uniform, I->src[s].size));
               continue;
            }

            uint64_t eff_val;
            enum agx_size eff_sz;
            bool clear_mod;
            if (agx3_effective_float_const(ctx, I, s, raw_val, block_in_loop,
                                           &eff_val, &eff_sz, &clear_mod)) {
               struct constant_info *einfo =
                  const_table_find(&constants, eff_val);
               if (const_info_valid_for_size(einfo, eff_sz) &&
                   constant_use_accepts_uniform_effective(
                      ctx, I, s, einfo->uniform, eff_sz, clear_mod,
                      block_in_loop)) {
                  if (clear_mod) {
                     I->src[s].abs = false;
                     I->src[s].neg = false;
                  }
                  agx_replace_src(I, s, agx_uniform(einfo->uniform, eff_sz));
               }
            }
         }
      }
   }

out:
   if (flat != stack_flat)
      free(flat);
   if (loop_depth && loop_depth != stack_loop_depth)
      free(loop_depth);
   if (is_loop_immediate && is_loop_immediate != stack_is_loop_immediate)
      free(is_loop_immediate);
   if (is_immediate != stack_is_immediate)
      free(is_immediate);
   if (ssa_to_entry != stack_ssa_to_entry)
      free(ssa_to_entry);
   if (values != stack_values)
      free(values);
   const_table_finish(&constants);
}

void
agx_opt_promote_constants(agx_context *ctx)
{
   /* We do not promote constants in preambles since it's pointless and wastes
    * uniform slots.
    */
   if (ctx->is_preamble || !shader_has_mov_imm(ctx))
      return;

   pass(ctx, false);
}

/*
 * AGX3 constant materialization (agx_materialize_agx3_alu_constants) runs after
 * the ordinary round and moves immediates that no native form can read into
 * GPRs, e.g. the 0.25 multiplicand of Minecraft's RGSS fma(x, 0.25, -y). Apple
 * keeps such constants in uniforms. Promote those feeding a native AGX3B/AGX3C
 * float uniform-operand form, appending to the ordinary round's constant range
 * so the program keeps one contiguous rodata upload.
 */
void
agx_opt_promote_m5_float_constants(agx_context *ctx)
{
   const struct agx_rodata *rodata = &ctx->out->rodata;
   if (!has_late_round(ctx) ||
       (rodata->size_16 &&
        ctx->out->push_count != rodata->base_uniform + rodata->size_16) ||
       !shader_has_mov_imm(ctx))
      return;

   pass(ctx, true);
}
