/* SPDX-License-Identifier: MIT */
#include <array>
#include <cstring>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "agx3_binder.h"
#include "agx3_alu_core.h"
#include "agx3_cf_core.h"
#include "agx3_uniform_alu.h"
#include "agx3_falu_mod_core.h"
#include "agx3_stage_core.h"
#include "agx3_isel_core.h"
#include "agx3_tex_core.h"
#include "agx3_compose/agx3_decode.h"
#include "agx3_native_stats.h"
#include "agx3_pack.h"
#include "agx_test.h"
#include "agx_test_check.h"
extern "C" {
#include "agx3_transcode.h"
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "aurora/isa/disasm.h"
}

TEST(AGX3UniformALU, PackedUniformLoadPointerBoundaries)
{
   struct test_case {
      enum agx_isa_encoding encoding;
      unsigned low, high;
      bool modified, admitted;
   };
   const test_case cases[] = {
      {AGX_ISA_ENCODING_AGX3C, 252, 254, false, true},
      {AGX_ISA_ENCODING_AGX3C, 256, 258, false, true},
      {AGX_ISA_ENCODING_AGX3C, 448, 450, false, true},
      {AGX_ISA_ENCODING_AGX3C, 476, 478, false, true},
      {AGX_ISA_ENCODING_AGX3C, 508, 510, false, true},
      {AGX_ISA_ENCODING_AGX3C, 512, 514, false, false},
      {AGX_ISA_ENCODING_AGX3C, 250, 252, false, false},
      {AGX_ISA_ENCODING_AGX3C, 448, 452, false, false},
      {AGX_ISA_ENCODING_AGX3C, 450, 448, false, false},
      {AGX_ISA_ENCODING_AGX3C, 448, 450, true, false},
      {AGX_ISA_ENCODING_AGX3B, 256, 258, false, true},
      {AGX_ISA_ENCODING_AGX3B, 448, 450, false, true},
      {AGX_ISA_ENCODING_AGX3B, 508, 510, false, true},
      {AGX_ISA_ENCODING_AGX3B, 512, 514, false, false},
      {AGX_ISA_ENCODING_AGX3B, 250, 252, false, false},
   };
   for (const auto &t : cases) {
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      agx_shader_key key = {};
      key.dev.encoding = t.encoding;
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_index pointer = agx_temp(b->shader, AGX_SIZE_64);
      agx_instr *collect = agx_collect_to(b, pointer, 2);
      /* Include out-of-domain indices to test rejection by the optimizer.
       * The checked production constructor correctly rejects those inputs. */
      collect->src[0] = agx_uniform(0, AGX_SIZE_32);
      collect->src[0].value = t.low;
      collect->src[0].neg = t.modified;
      collect->src[1] = agx_uniform(0, AGX_SIZE_32);
      collect->src[1].value = t.high;
      agx_instr *load = agx_device_load_to(
         b, agx_temp(b->shader, AGX_SIZE_32), pointer, agx_immediate(0),
         AGX_FORMAT_I32, 1, 0, false);
      agx_optimizer_forward(b->shader);
      if (t.admitted) {
         EXPECT_EQ(load->src[0].type, AGX_INDEX_UNIFORM);
         EXPECT_EQ(load->src[0].value, t.low);
         EXPECT_EQ(load->src[0].size, AGX_SIZE_64);
      } else {
         EXPECT_EQ(load->src[0].type, AGX_INDEX_NORMAL);
         EXPECT_EQ(load->src[0].value, pointer.value);
      }
      ralloc_free(mem);
   }
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C,
      AGX_OPCODE_DEVICE_STORE, 1, 448, AGX_SIZE_64));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C,
      AGX_OPCODE_ATOMIC, 1, 448, AGX_SIZE_64));
}

static uint32_t
uniform_difference_zero_bits(bool relax)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   agx_index input = agx_temp(b->shader, AGX_SIZE_32);
   agx_index multiplier = agx_temp(b->shader, AGX_SIZE_32);
   agx_index difference = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *sub = agx_fadd_to(b, difference, agx_uniform(12, AGX_SIZE_32),
                               agx_neg(input));
   sub->no_signed_zero = relax;
   agx_index product = agx_fmul(b, difference, multiplier);
   agx_lower_uniform_sources(b->shader);

   std::vector<float> values(b->shader->alloc, 0.0f);
   values[input.value] = values[multiplier.value] = 1.0f;
   auto read = [&](agx_index x) {
      float f = x.type == AGX_INDEX_UNIFORM ? 1.0f : values[x.value];
      uint32_t bits;
      std::memcpy(&bits, &f, sizeof(bits));
      if (x.abs) bits &= 0x7fffffff;
      if (x.neg) bits ^= 0x80000000;
      std::memcpy(&f, &bits, sizeof(f));
      return f;
   };
   agx_foreach_instr_global(b->shader, I) {
      volatile float a = read(I->src[0]);
      volatile float result;
      if (I->op == AGX_OPCODE_MOV) {
         result = a;
      } else {
         volatile float c = read(I->src[1]);
         CHECK(I->op == AGX_OPCODE_FADD || I->op == AGX_OPCODE_FMUL);
         result = I->op == AGX_OPCODE_FADD ? a + c : a * c;
      }
      values[I->dest[0].value] = result;
   }
   uint32_t bits;
   std::memcpy(&bits, &values[product.value], sizeof(bits));
   ralloc_free(mem);
   return bits;
}

/* u0 - u1 on M5: copying u0 leaves the native R + -U addition, so u1 stays a
 * uniform operand instead of being copied as well. */
TEST(AGX3UniformALU, M5UniformDifferenceCopiesOneUniform)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   agx_instr *sub = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                agx_uniform(12, AGX_SIZE_32),
                                agx_neg(agx_uniform(14, AGX_SIZE_32)));
   agx_unit_test(b, sub->dest[0]);
   agx_lower_uniform_sources(b->shader);

   unsigned copies = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV && I->src[0].type == AGX_INDEX_UNIFORM) {
         EXPECT_EQ(I->src[0].value, 12u);
         ++copies;
      }
   }
   EXPECT_EQ(copies, 1u);
   EXPECT_EQ(sub->src[0].type, AGX_INDEX_NORMAL);
   EXPECT_FALSE(sub->src[0].neg);
   EXPECT_EQ(sub->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(sub->src[1].value, 14u);
   EXPECT_TRUE(sub->src[1].neg);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, UniformDifferencePreservesPositiveZero)
{
   EXPECT_EQ(uniform_difference_zero_bits(false), 0u);
}

TEST(AGX3UniformALU, UniformDifferenceMayNegateRelaxedZero)
{
   /* AGX3C encodes f32add(u, -r) natively, so even relaxed signed-zero keeps
    * the exact difference (+0.0) without rewriting to -(r - u). */
   EXPECT_EQ(uniform_difference_zero_bits(true), 0u);
}

TEST(AGX3UniformALU, CSEKeepsDifferentSignedZeroContracts)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   agx_index input = agx_temp(b->shader, AGX_SIZE_32);
   agx_index strict = agx_temp(b->shader, AGX_SIZE_32);
   agx_index relaxed = agx_temp(b->shader, AGX_SIZE_32);
   agx_fadd_to(b, strict, agx_uniform(12, AGX_SIZE_32), agx_neg(input));
   agx_fadd_to(b, relaxed, agx_uniform(12, AGX_SIZE_32),
               agx_neg(input))->no_signed_zero = true;
   agx_instr *use = agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32),
                               strict, relaxed);
   agx_opt_cse(b->shader);
   EXPECT_NE(use->src[0].value, use->src[1].value);
   ralloc_free(mem);
}

/* Back-to-back M5 reads of four channels each; the second writes r0..r3.
 * Returns how often the packed program carries an identity wait on r0 and on
 * the last read's coordinates, the carrier a retirement of a recycled operand
 * bank must use: the r0 carrier waits only for the first read, while the
 * second still writes r0. That was the stencil resolve of
 * dEQP-VK.renderpasses.renderpass2.depth_stencil_resolve.*.stencil_min.
 */
static void
retirement_carriers(bool multisample, unsigned reads, unsigned *r0,
                    unsigned *coords)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->max_reg = 125;
   const unsigned destinations[] = {8, 0, 16, 24, 32, 40, 48, 56, 64};
   const unsigned stride = multisample ? 6 : 4;
   ASSERT_LE(reads, ARRAY_SIZE(destinations));
   for (unsigned i = 0; i < reads; ++i) {
      agx_index coord = agx_register(72 + stride * i, AGX_SIZE_32);
      coord.channels_m1 = multisample ? 2 : 1;
      agx_index dest = agx_register(destinations[i], AGX_SIZE_32);
      dest.channels_m1 = 3;
      if (multisample) {
         agx_texture_load_to(b, dest, coord, agx_immediate(0),
                             agx_immediate(0), agx_immediate(i),
                             agx_immediate(0), agx_null(), AGX_DIM_2D_MS,
                             AGX_LOD_MODE_AUTO_LOD, 15, false, false);
      } else {
         agx_image_load_to(b, dest, coord, agx_immediate(0),
                           agx_immediate(0), agx_immediate(i),
                           agx_immediate(0), agx_null(), AGX_DIM_2D,
                           AGX_LOD_MODE_AUTO_LOD, 15, false, false, false);
      }
   }
   agx_stop(b);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   ASSERT_TRUE(agx3_pack_binary(b->shader, &binary));
   const uint8_t *bytes = static_cast<const uint8_t *>(binary.data);
   const unsigned carriers[2] = {0, 72 + stride * (reads - 1)};
   unsigned *counts[2] = {r0, coords};
   for (unsigned c = 0; c < 2; ++c) {
      uint8_t expected[AGX3_ALU_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_alu_band_identity_wait(AGX_ISA_ENCODING_AGX3C,
                                            carriers[c], 1, expected, &length));
      *counts[c] = 0;
      for (unsigned i = 0; i + length <= binary.size; ++i)
         *counts[c] += std::memcmp(bytes + i, expected, length) == 0;
   }
   util_dynarray_fini(&binary);
   ralloc_free(mem);
}

TEST(AGX3FetchBanks, MultisampleRetirementPreservesPendingR0)
{
   /* Non-array multisample reads take eight operand banks, one per
    * scoreboard slot: the ninth read takes the first read's slot and bank
    * once that read retires, and nothing waits on r0. */
   unsigned r0 = ~0u, coords = ~0u;
   retirement_carriers(true, 9, &r0, &coords);
   EXPECT_EQ(r0, 0u);
}

TEST(AGX3FetchBanks, ImageRetirementPreservesPendingR0)
{
   /* Image reads stage from half 16 and have six operand banks: the seventh
    * read recycles the first bank while the second read's r0 is in flight.
    * On AGX3C (M5), the bank retirement folds onto the seventh read's first
    * staging COPY directly without touching r0 or emitting a wait carrier. */
   unsigned r0 = ~0u, coords = ~0u;
   retirement_carriers(false, 7, &r0, &coords);
   EXPECT_EQ(r0, 0u);
   EXPECT_EQ(coords, 0u);
}

static agx_instr *
split_test_fetch(agx_builder *b, agx_index dest, agx_index coords,
                 enum agx_dim dim, agx_index lod = agx_immediate(0))
{
   const bool ms = dim == AGX_DIM_2D_MS;
   return agx_texture_load_to(
      b, dest, coords, lod, agx_immediate(0), agx_immediate(0),
      agx_immediate(0), agx_null(), dim,
      ms ? AGX_LOD_MODE_AUTO_LOD : AGX_LOD_MODE_LOD_MIN, 15, false, false);
}

/* Rebuild a fetch with split coordinates, as agx3_split_texture_coordinates()
 * does, from physical registers. */
static void
split_test_registers(agx_builder *b, agx_instr *I, unsigned x, unsigned y,
                     unsigned sample)
{
   agx_instr *fetch = agx_alloc_instr(b, I->op, 1, 8);
   memcpy(&fetch->op, &I->op, sizeof(*I) - offsetof(agx_instr, op));
   fetch->nr_srcs = 8;
   fetch->dest[0] = I->dest[0];
   memcpy(fetch->src, I->src, 6 * sizeof(agx_index));
   auto raw_reg = [](unsigned val) {
      agx_index r = agx_register(0, AGX_SIZE_32);
      r.value = val;
      return r;
   };
   fetch->src[0] = raw_reg(x);
   fetch->src[6] = raw_reg(y);
   fetch->src[7] = I->dim != AGX_DIM_2D ? raw_reg(sample) : agx_null();
   fetch->agx3_split_coords = true;
   agx_cursor cursor = agx_before_instr(I);
   agx_builder_insert(&cursor, fetch);
   agx_remove_instruction(I);
   b->cursor = agx_after_instr(fetch);
}

static std::vector<uint8_t>
split_test_pack(enum agx_dim dim, int split_x, unsigned y, unsigned sample,
                bool register_lod = false,
                enum agx_isa_encoding encoding = AGX_ISA_ENCODING_AGX3C)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = encoding;
   key.dev.chip = encoding == AGX_ISA_ENCODING_AGX3C ? AGX_CHIP_G17S
                                                     : AGX_CHIP_G16G;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->max_reg = 95;
   agx_index coords = agx_register(20, AGX_SIZE_32);
   coords.channels_m1 = dim == AGX_DIM_2D ? 1 : 2;
   agx_index dest = agx_register(0, AGX_SIZE_32);
   dest.channels_m1 = 3;
   agx_instr *I = split_test_fetch(
      b, dest, coords, dim,
      register_lod ? agx_register(100, AGX_SIZE_32) : agx_immediate(0));
   if (split_x >= 0)
      split_test_registers(b, I, split_x, y, sample);
   agx_stop(b);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   std::vector<uint8_t> out;
   if (agx3_pack_binary(b->shader, &binary)) {
      const uint8_t *data = static_cast<const uint8_t *>(binary.data);
      out.assign(data, data + binary.size);
   }
   util_dynarray_fini(&binary);
   ralloc_free(mem);
   return out;
}

/* Split coordinates in the registers a contiguous vector would occupy stage
 * exactly like the vector, and scattered ones still encode. */
TEST(AGX3FetchBanks, SplitCoordinatesStageLikeVector)
{
   for (enum agx_dim dim : {AGX_DIM_2D, AGX_DIM_2D_MS, AGX_DIM_2D_ARRAY}) {
      SCOPED_TRACE(dim);
      const std::vector<uint8_t> vector = split_test_pack(dim, -1, 0, 0);
      ASSERT_FALSE(vector.empty());
      EXPECT_EQ(split_test_pack(dim, 20, 22, 24), vector);
      const std::vector<uint8_t> scattered = split_test_pack(dim, 40, 20, 60);
      ASSERT_FALSE(scattered.empty());
      EXPECT_EQ(scattered.size(), vector.size());
      EXPECT_NE(scattered, vector);
      /* The same register for two components still encodes. */
      EXPECT_FALSE(split_test_pack(dim, 40, 40, 40).empty());
      /* x and y may live above the seven-bit COPY range; the sample index
       * or layer may not. */
      EXPECT_FALSE(split_test_pack(dim, 200, 150, 60).empty());
      if (dim != AGX_DIM_2D) {
         EXPECT_TRUE(split_test_pack(dim, 20, 22, 200).empty());
      }
   }
   /* A register level stages beside the layer (2D array) or after the
    * coordinates (2D). */
   for (enum agx_dim dim : {AGX_DIM_2D, AGX_DIM_2D_ARRAY}) {
      SCOPED_TRACE(dim);
      const std::vector<uint8_t> vector = split_test_pack(dim, -1, 0, 0, true);
      ASSERT_FALSE(vector.empty());
      EXPECT_EQ(split_test_pack(dim, 20, 22, 24, true), vector);
      EXPECT_FALSE(split_test_pack(dim, 40, 20, 60, true).empty());
      EXPECT_FALSE(split_test_pack(dim, 60, 20, 60, true).empty());
   }
}

TEST(AGX3FetchBanks, SplitCoordinatesReplaceCollects)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   agx_index x = agx_mov_imm(b, 32, 5), y = agx_mov_imm(b, 32, 7);
   agx_index samples[2] = {agx_mov_imm(b, 32, 0), agx_mov_imm(b, 32, 1)};
   for (unsigned i = 0; i < 2; ++i) {
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_instr *collect = agx_collect_to(b, coords, 3);
      collect->src[0] = x;
      collect->src[1] = y;
      collect->src[2] = samples[i];
      split_test_fetch(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coords,
                       AGX_DIM_2D_MS);
   }
   /* A uniform component cannot be staged in place: keep the vector. */
   agx_index uniform_coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *collect = agx_collect_to(b, uniform_coords, 2);
   collect->src[0] = x;
   collect->src[1] = agx_uniform(8, AGX_SIZE_32);
   split_test_fetch(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), uniform_coords,
                    AGX_DIM_2D);

   EXPECT_TRUE(agx3_split_texture_coordinates(b->shader));
   unsigned split = 0, vector = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op != AGX_OPCODE_TEXTURE_LOAD)
         continue;
      if (!I->agx3_split_coords) {
         EXPECT_EQ(I->nr_srcs, 6);
         EXPECT_EQ(I->src[0].value, uniform_coords.value);
         ++vector;
         continue;
      }
      ASSERT_EQ(I->nr_srcs, 8);
      EXPECT_EQ(I->src[0].value, x.value);
      EXPECT_EQ(I->src[6].value, y.value);
      EXPECT_EQ(I->src[7].value, samples[split].value);
      EXPECT_EQ(I->src[3].type, AGX_INDEX_IMMEDIATE);
      ++split;
   }
   EXPECT_EQ(split, 2u);
   EXPECT_EQ(vector, 1u);

   /* Other encodings keep their coordinate vectors. */
   key.dev.encoding = AGX_ISA_ENCODING_AGX2;
   EXPECT_FALSE(agx3_split_texture_coordinates(b->shader));
   ralloc_free(mem);
}

static agx_index
split_write_vector(agx_builder *b, std::vector<agx_index> components)
{
   agx_index vector = agx_vec_temp(b->shader, AGX_SIZE_32, components.size());
   agx_instr *collect = agx_collect_to(b, vector, components.size());
   for (unsigned c = 0; c < components.size(); ++c)
      collect->src[c] = components[c];
   return vector;
}

static agx_instr *
split_write_nth(agx_context *ctx, unsigned n)
{
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_IMAGE_WRITE && n-- == 0)
         return I;
   }
   return NULL;
}

TEST(AGX3ImageWrite, SplitReadsScalarsAndUniformIndex)
{
   for (enum agx_isa_encoding encoding :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C,
         AGX_ISA_ENCODING_AGX2}) {
      SCOPED_TRACE(encoding);
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = encoding;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      const agx_index heap = agx_uniform(20, AGX_SIZE_64);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index z = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index v = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index low = agx_mov(b, agx_uniform(12, AGX_SIZE_32));
      agx_index high = agx_mov(b, agx_uniform(300, AGX_SIZE_32));
      auto store = [&](agx_index data, agx_index coords, agx_index index,
                       enum agx_dim dim) {
         agx_image_write(b, data, coords, agx_immediate(0), heap, index, dim,
                         false);
      };

      /* 0: a splat with a missing component, 3D, uniform index. */
      store(split_write_vector(b, {v, v, agx_undef(AGX_SIZE_32), v}),
            split_write_vector(b, {x, y, z}), low, AGX_DIM_3D);
      /* 1: data that is a vector already, and an index out of range. */
      agx_index whole = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      split_test_fetch(b, whole, split_write_vector(b, {x, y}), AGX_DIM_2D);
      store(whole, split_write_vector(b, {y, x}), high, AGX_DIM_2D);
      /* 2: vectors that something else needs, or that hold an unaligned
       * uniform. */
      agx_index shared = split_write_vector(b, {x, y});
      split_test_fetch(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), shared,
                       AGX_DIM_2D);
      store(split_write_vector(b, {v, v, v, agx_uniform(9, AGX_SIZE_32)}),
            shared, z, AGX_DIM_2D);

      const bool agx3 = encoding != AGX_ISA_ENCODING_AGX2;
      EXPECT_EQ(agx3_split_image_writes(b->shader), agx3);

      agx_instr *I = split_write_nth(b->shader, 0);
      if (!agx3) {
         EXPECT_EQ(I->nr_srcs, 5);
         EXPECT_EQ(I->src[4].value, low.value);
         ralloc_free(mem);
         continue;
      }
      ASSERT_EQ(I->nr_srcs, AGX3_SPLIT_WRITE_SRCS);
      EXPECT_TRUE(I->agx3_split_write_data && I->agx3_split_write_coords);
      EXPECT_EQ(I->dim, AGX_DIM_3D);
      for (unsigned c = 0; c < 4; ++c) {
         const agx_index expected = c == 2 ? agx_immediate32(0) : v;
         EXPECT_TRUE(agx_is_equiv(agx3_image_write_data(I, c), expected)) << c;
      }
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_coord(I, 0), x));
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_coord(I, 1), y));
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_coord(I, 2), z));
      EXPECT_EQ(I->src[3].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(I->src[4].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(I->src[4].value, 12u);

      I = split_write_nth(b->shader, 1);
      ASSERT_EQ(I->nr_srcs, AGX3_SPLIT_WRITE_SRCS);
      EXPECT_FALSE(I->agx3_split_write_data);
      EXPECT_TRUE(I->agx3_split_write_coords);
      EXPECT_EQ(I->src[0].value, whole.value);
      EXPECT_EQ(agx_channels(I->src[0]), 4u);
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_coord(I, 0), y));
      EXPECT_TRUE(agx_is_null(I->src[9]));
      EXPECT_EQ(I->src[4].value, high.value);

      I = split_write_nth(b->shader, 2);
      EXPECT_EQ(I->nr_srcs, 5);
      EXPECT_EQ(I->src[1].value, shared.value);
      EXPECT_EQ(I->src[4].value, z.value);

      /* Nothing is left to do. */
      EXPECT_FALSE(agx3_split_image_writes(b->shader));
      ralloc_free(mem);
   }
}

/* Copy-propagation can fold a uniform or immediate directly into a COLLECT
 * before agx3_split_image_writes() runs. Split those vectors directly when
 * the component slot supports direct scalar staging, while rejecting 2D_ARRAY
 * layer slots, unaligned uniforms, and mutable uniforms. */
TEST(AGX3ImageWrite, SplitCollectWithDirectUniformAndImmediate)
{
   struct cfg {
      enum agx_isa_encoding encoding;
      enum agx_chip chip;
      bool emit_agx3d;
   };
   const cfg cfgs[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };

   for (const cfg &c : cfgs) {
      SCOPED_TRACE(c.chip);
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = c.encoding;
      key.dev.chip = c.chip;
      key.dev.emit_agx3d = c.emit_agx3d;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      const agx_index heap = agx_uniform(20, AGX_SIZE_64);
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index v = agx_preload(b, agx_register(6, AGX_SIZE_32));
      const agx_index u12 = agx_uniform(12, AGX_SIZE_32);
      const agx_index u14 = agx_uniform(14, AGX_SIZE_32);
      const agx_index one = agx_immediate32(0x3f800000);
      const agx_index three = agx_immediate32(3);

      /* 0: 3D write with folded uniform, immediate, and undef components. */
      agx_image_write(b,
                      split_write_vector(b, {v, u12, one, agx_undef(AGX_SIZE_32)}),
                      split_write_vector(b, {x, u14, three}), agx_immediate(0),
                      heap, agx_immediate(0), AGX_DIM_3D, false);
      /* 1: 2D_ARRAY write with immediate layer (c=2 >= coord_direct) stays
       * unsplit for coords, while data still splits. */
      agx_image_write(b, split_write_vector(b, {v, v, v, one}),
                      split_write_vector(b, {x, y, three}), agx_immediate(0),
                      heap, agx_immediate(0), AGX_DIM_2D_ARRAY, false);
      /* 2: 2D_ARRAY write with undef layer (c=2 >= coord_direct) stays
       * unsplit for coords. */
      agx_image_write(
         b, split_write_vector(b, {v, v, v, v}),
         split_write_vector(b, {u12, y, agx_undef(AGX_SIZE_32)}),
         agx_immediate(0), heap, agx_immediate(0), AGX_DIM_2D_ARRAY, false);
      /* 3: Unaligned uniform in data and negated uniform in coords stay
       * unsplit. */
      agx_image_write(
         b, split_write_vector(b, {v, agx_uniform(9, AGX_SIZE_32), v, v}),
         split_write_vector(b, {x, agx_neg(u12)}),
         agx_immediate(0), heap, agx_immediate(0), AGX_DIM_2D, false);

      EXPECT_TRUE(agx3_split_image_writes(b->shader));

      agx_instr *I = split_write_nth(b->shader, 0);
      ASSERT_EQ(I->nr_srcs, AGX3_SPLIT_WRITE_SRCS);
      EXPECT_TRUE(I->agx3_split_write_data && I->agx3_split_write_coords);
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_data(I, 0), v));
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_data(I, 1), u12));
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_data(I, 2), one));
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_data(I, 3), agx_immediate32(0)));
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_coord(I, 0), x));
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_coord(I, 1), u14));
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_coord(I, 2), three));

      I = split_write_nth(b->shader, 1);
      ASSERT_EQ(I->nr_srcs, AGX3_SPLIT_WRITE_SRCS);
      EXPECT_TRUE(I->agx3_split_write_data);
      EXPECT_FALSE(I->agx3_split_write_coords);

      I = split_write_nth(b->shader, 2);
      ASSERT_EQ(I->nr_srcs, AGX3_SPLIT_WRITE_SRCS);
      EXPECT_TRUE(I->agx3_split_write_data);
      EXPECT_FALSE(I->agx3_split_write_coords);

      I = split_write_nth(b->shader, 3);
      EXPECT_EQ(I->nr_srcs, 5);
      EXPECT_FALSE(I->agx3_split_write_data);
      EXPECT_FALSE(I->agx3_split_write_coords);

      ralloc_free(mem);

      /* Mutable uniforms forbid uniform staging, while immediates stay valid. */
      mem = ralloc_context(NULL);
      b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      y = agx_preload(b, agx_register(2, AGX_SIZE_32));
      v = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_uniform_store(b, v, agx_immediate(12), 1);
      agx_image_write(b, split_write_vector(b, {v, u12, v, v}),
                      split_write_vector(b, {x, three}), agx_immediate(0),
                      heap, agx_immediate(0), AGX_DIM_2D, false);

      EXPECT_TRUE(agx3_split_image_writes(b->shader));
      I = split_write_nth(b->shader, 0);
      ASSERT_EQ(I->nr_srcs, AGX3_SPLIT_WRITE_SRCS);
      EXPECT_FALSE(I->agx3_split_write_data);
      EXPECT_TRUE(I->agx3_split_write_coords);
      EXPECT_TRUE(agx_is_equiv(agx3_image_write_coord(I, 1), three));
      ralloc_free(mem);
   }
}

/* Sample coordinate COLLECTs whose components were already copy-propagated to
 * direct uniforms or immediates split cleanly on M4, M5 and M6, while 2D_ARRAY
 * layer components and texel fetches reject direct uniform/immediate coords. */
TEST(AGX3FetchBanks, SplitSampleCollectWithDirectUniformAndImmediate)
{
   struct cfg {
      enum agx_isa_encoding encoding;
      enum agx_chip chip;
      bool emit_agx3d;
   };
   const cfg cfgs[] = {
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G18G, true},
   };

   for (const cfg &c : cfgs) {
      SCOPED_TRACE(c.chip);
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = c.encoding;
      key.dev.chip = c.chip;
      key.dev.emit_agx3d = c.emit_agx3d;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
      const agx_index u12 = agx_uniform(12, AGX_SIZE_32);
      const agx_index half = agx_immediate32(0x3f000000);
      const agx_index tex = agx_uniform(24, AGX_SIZE_64);
      const agx_index smp = agx_uniform(28, AGX_SIZE_64);

      /* 0: 3D sample with direct uniform y and immediate z splits cleanly. */
      agx_instr *s3d = agx_texture_sample_to(
         b, agx_vec_temp(b->shader, AGX_SIZE_32, 4),
         split_write_vector(b, {x, u12, half}), agx_immediate(0),
         agx_immediate(0), tex, smp, agx_null(), AGX_DIM_3D,
         AGX_LOD_MODE_AUTO_LOD, 15, false, false, false, AGX_GATHER_NONE,
         false);
      (void)s3d;

      /* 1: 2D_ARRAY sample with uniform layer (c=2 >= direct_count) stays
       * unsplit. */
      agx_texture_sample_to(
         b, agx_vec_temp(b->shader, AGX_SIZE_32, 4),
         split_write_vector(b, {x, y, u12}), agx_immediate(0),
         agx_immediate(0), tex, smp, agx_null(), AGX_DIM_2D_ARRAY,
         AGX_LOD_MODE_AUTO_LOD, 15, false, false, false, AGX_GATHER_NONE,
         false);

      /* 2: 2D texel fetch with uniform coord stays unsplit. */
      split_test_fetch(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4),
                       split_write_vector(b, {x, u12}), AGX_DIM_2D);

      EXPECT_TRUE(agx3_split_texture_coordinates(b->shader));

      unsigned idx = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op != AGX_OPCODE_TEXTURE_SAMPLE &&
             I->op != AGX_OPCODE_TEXTURE_LOAD)
            continue;
         if (idx == 0) {
            ASSERT_TRUE(I->agx3_split_coords);
            ASSERT_EQ(I->nr_srcs, 8);
            EXPECT_TRUE(agx_is_equiv(I->src[0], x));
            EXPECT_TRUE(agx_is_equiv(I->src[6], u12));
            EXPECT_TRUE(agx_is_equiv(I->src[7], half));
         } else {
            EXPECT_FALSE(I->agx3_split_coords) << idx;
         }
         ++idx;
      }
      EXPECT_EQ(idx, 3u);
      ralloc_free(mem);
   }
}

/* The shorter program has to win without costing anything else. */
TEST(AGX3ImageWrite, SplitIsKeptOnlyWhenNothingRegresses)
{
   struct agx_shader_info base = {};
   base.nr_gprs = 112;
   base.stats.instrs = 1000;
   base.stats.native = 1200;
   base.stats.spills = base.stats.fills = 2;
   base.stats.carriers = 4;
   base.device_loads = 8;
   base.nonloop_sample_overlaps = 5;
   EXPECT_FALSE(agx3_image_write_split_better(&base, &base));

   struct agx_shader_info better = base;
   better.stats.instrs -= 3;
   better.stats.native -= 3;
   EXPECT_TRUE(agx3_image_write_split_better(&base, &better));

   struct agx_shader_info worse = better;
   worse.nr_gprs = 120;
   EXPECT_FALSE(agx3_image_write_split_better(&base, &worse));
   worse = better;
   worse.stats.fills++;
   EXPECT_FALSE(agx3_image_write_split_better(&base, &worse));
   worse = better;
   worse.scratch_size = 16;
   EXPECT_FALSE(agx3_image_write_split_better(&base, &worse));
   worse = better;
   worse.stats.carriers++;
   EXPECT_FALSE(agx3_image_write_split_better(&base, &worse));
   worse = better;
   worse.device_loads++;
   EXPECT_FALSE(agx3_image_write_split_better(&base, &worse));
   worse = better;
   worse.nonloop_sample_overlaps--;
   EXPECT_FALSE(agx3_image_write_split_better(&base, &worse));
}

TEST(AGX3FetchBanks, SplitCoordinatesAGX3B)
{
   for (enum agx_dim dim : {AGX_DIM_2D, AGX_DIM_2D_MS, AGX_DIM_2D_ARRAY}) {
      SCOPED_TRACE(dim);
      const std::vector<uint8_t> vector =
         split_test_pack(dim, -1, 0, 0, false, AGX_ISA_ENCODING_AGX3B);
      ASSERT_FALSE(vector.empty());
      const std::vector<uint8_t> scattered =
         split_test_pack(dim, 40, 20, 60, false, AGX_ISA_ENCODING_AGX3B);
      ASSERT_FALSE(scattered.empty());
      EXPECT_NE(scattered, vector);
      EXPECT_FALSE(
         split_test_pack(dim, 40, 40, 40, false, AGX_ISA_ENCODING_AGX3B).empty());
      /* AGX3B stages split x/y with eight-bit COPY (0..254, >= 256 refuses)
       * and 2D_MS/2D_ARRAY third coords with PACK_SMPIR (0..190, >= 192
       * refuses). */
      EXPECT_FALSE(
         split_test_pack(dim, 128, 20, 60, false, AGX_ISA_ENCODING_AGX3B).empty());
      EXPECT_FALSE(
         split_test_pack(dim, 254, 252, 60, false, AGX_ISA_ENCODING_AGX3B).empty());
      EXPECT_TRUE(
         split_test_pack(dim, 256, 20, 60, false, AGX_ISA_ENCODING_AGX3B).empty());
      EXPECT_TRUE(
         split_test_pack(dim, 20, 256, 60, false, AGX_ISA_ENCODING_AGX3B).empty());
      if (dim != AGX_DIM_2D) {
         EXPECT_FALSE(
            split_test_pack(dim, 20, 22, 128, false, AGX_ISA_ENCODING_AGX3B)
               .empty());
         EXPECT_FALSE(
            split_test_pack(dim, 20, 22, 190, false, AGX_ISA_ENCODING_AGX3B)
               .empty());
         EXPECT_TRUE(
            split_test_pack(dim, 20, 22, 192, false, AGX_ISA_ENCODING_AGX3B)
               .empty());
      }
   }

   for (mesa_shader_stage stage :
        {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT, MESA_SHADER_TASK}) {
      SCOPED_TRACE(stage);
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G16G;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = stage;
      agx_index x = agx_mov_imm(b, 32, 5), y = agx_mov_imm(b, 32, 7);
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *collect = agx_collect_to(b, coords, 2);
      collect->src[0] = x;
      collect->src[1] = y;
      split_test_fetch(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coords,
                       AGX_DIM_2D);

      const bool changed = agx3_split_texture_coordinates(b->shader);
      EXPECT_EQ(changed, stage != MESA_SHADER_TASK);
      ralloc_free(mem);
   }
}

static agx_instr *
split_test_sample(agx_builder *b, agx_index dest, agx_index coords,
                  agx_index reference)
{
   const bool shadow = !agx_is_null(reference);
   return agx_texture_sample_to(
      b, dest, coords, agx_immediate(0), agx_immediate(0), agx_immediate(0),
      agx_immediate(0), reference, AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN,
      shadow ? 1 : 15, false, shadow, false, AGX_GATHER_NONE, false);
}

/* A compute 2D sample at level zero, with vector coordinates in r10..r11 or
 * split ones in r<x>/r<y> (word numbers), and a comparison reference in
 * r<reference> when that is not negative. */
static std::vector<uint8_t>
split_test_pack_sample(int split_x, unsigned y, int reference,
                       bool discard = false,
                       enum agx_isa_encoding encoding = AGX_ISA_ENCODING_AGX3C)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = encoding;
   key.dev.chip = encoding == AGX_ISA_ENCODING_AGX3C ? AGX_CHIP_G17S
                                                     : AGX_CHIP_G16G;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->max_reg = 127;
   agx_index coords = agx_register(20, AGX_SIZE_32);
   coords.channels_m1 = 1;
   agx_index dest = agx_register(0, AGX_SIZE_32);
   dest.channels_m1 = 3;
   agx_instr *I = split_test_sample(
      b, dest, coords,
      reference >= 0 ? agx_register(2 * reference, AGX_SIZE_32) : agx_null());
   if (split_x >= 0) {
      split_test_registers(b, I, 2 * split_x, 2 * y, 0);
      agx_foreach_instr_global(b->shader, split) {
         if (split->agx3_split_coords)
            split->src[0].discard = split->src[6].discard = discard;
      }
   }
   agx_stop(b);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   std::vector<uint8_t> out;
   if (agx3_pack_binary(b->shader, &binary)) {
      const uint8_t *data = static_cast<const uint8_t *>(binary.data);
      out.assign(data, data + binary.size);
   }
   util_dynarray_fini(&binary);
   ralloc_free(mem);
   return out;
}

/* Split 2D sample coordinates stage byte for byte like the vector in the same
 * registers, with or without a comparison reference; scattered and high
 * coordinates still encode. */
TEST(AGX3FetchBanks, SplitSampleCoordinatesStageLikeVector)
{
   for (int reference : {-1, 30}) {
      SCOPED_TRACE(reference);
      const std::vector<uint8_t> vector =
         split_test_pack_sample(-1, 0, reference);
      ASSERT_FALSE(vector.empty());
      EXPECT_EQ(split_test_pack_sample(10, 11, reference), vector);
      const std::vector<uint8_t> scattered =
         split_test_pack_sample(21, 9, reference);
      ASSERT_FALSE(scattered.empty());
      EXPECT_EQ(scattered.size(), vector.size());
      EXPECT_NE(scattered, vector);
      EXPECT_FALSE(split_test_pack_sample(21, 21, reference).empty());
      /* x and y may live above the seven-bit COPY range. */
      EXPECT_FALSE(split_test_pack_sample(100, 75, reference).empty());
   }
   /* A coordinate in the reference's register is refused, not staged after
    * the reference may have discarded it. */
   EXPECT_TRUE(split_test_pack_sample(30, 11, 30).empty());

   /* AGX3B split 2D samples stage with eight-bit COPY (0..254) and refuse >= 256. */
   for (int reference : {-1, 30}) {
      SCOPED_TRACE(reference);
      const std::vector<uint8_t> vector =
         split_test_pack_sample(-1, 0, reference, false, AGX_ISA_ENCODING_AGX3B);
      ASSERT_FALSE(vector.empty());
      const std::vector<uint8_t> scattered =
         split_test_pack_sample(21, 9, reference, false, AGX_ISA_ENCODING_AGX3B);
      ASSERT_FALSE(scattered.empty());
      EXPECT_NE(scattered, vector);
      EXPECT_FALSE(
         split_test_pack_sample(21, 21, reference, true, AGX_ISA_ENCODING_AGX3B)
            .empty());
      EXPECT_FALSE(
         split_test_pack_sample(64, 11, reference, false, AGX_ISA_ENCODING_AGX3B)
            .empty());
      EXPECT_FALSE(
         split_test_pack_sample(127, 126, reference, false,
                                AGX_ISA_ENCODING_AGX3B)
            .empty());
      EXPECT_TRUE(
         split_test_pack_sample(128, 11, reference, false,
                                AGX_ISA_ENCODING_AGX3B)
            .empty());
   }
   EXPECT_TRUE(
      split_test_pack_sample(30, 11, 30, false, AGX_ISA_ENCODING_AGX3B).empty());
}

/* x and y in one register: only the second COPY may discard it. */
TEST(AGX3FetchBanks, SplitSampleSharedRegisterDiscardsOnce)
{
   const std::vector<uint8_t> binary = split_test_pack_sample(21, 21, -1, true);
   ASSERT_FALSE(binary.empty());
   bool found = false;
   for (unsigned slot = 1; slot <= 8 && !found; ++slot) {
      for (unsigned bank = 0; bank < 64 && !found; bank += 4) {
         uint8_t x[AGX3_TEX_COPY_MAX_LENGTH], y[AGX3_TEX_COPY_MAX_LENGTH];
         uint8_t x_len = 0, y_len = 0;
         ASSERT_TRUE(agx3_tex_stage_copy_scalar_m5(bank, 42, slot, 0, true,
                                                   false, x, &x_len));
         ASSERT_TRUE(agx3_tex_stage_copy_scalar_m5(bank + 2, 42, slot, 0,
                                                   false, true, y, &y_len));
         for (unsigned i = 0; i + x_len + y_len <= binary.size(); ++i) {
            found |= std::memcmp(binary.data() + i, x, x_len) == 0 &&
                     std::memcmp(binary.data() + i + x_len, y, y_len) == 0;
         }
      }
   }
   EXPECT_TRUE(found);
}

TEST(AGX3FetchBanks, SplitSampleCoordinatesReplaceCollects)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index reference = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *collect = agx_collect_to(b, coords, 2);
   collect->src[0] = x;
   collect->src[1] = y;
   /* One coordinate pair, three filtered taps: a plain, a comparison and a
    * comparison whose reference is also its x coordinate. */
   split_test_sample(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coords,
                     agx_null());
   split_test_sample(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coords,
                     reference);
   split_test_sample(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coords, x);

   EXPECT_TRUE(agx3_split_texture_coordinates(b->shader));
   unsigned split = 0, vector = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op != AGX_OPCODE_TEXTURE_SAMPLE)
         continue;
      if (!I->agx3_split_coords) {
         EXPECT_EQ(I->nr_srcs, 6);
         EXPECT_EQ(I->src[0].value, coords.value);
         EXPECT_EQ(I->src[5].value, x.value);
         ++vector;
         continue;
      }
      ASSERT_EQ(I->nr_srcs, 8);
      EXPECT_EQ(I->src[0].value, x.value);
      EXPECT_EQ(I->src[6].value, y.value);
      EXPECT_TRUE(agx_is_null(I->src[7]));
      ++split;
   }
   EXPECT_EQ(split, 2u);
   EXPECT_EQ(vector, 1u);
   ralloc_free(mem);
}

static std::vector<uint8_t>
split_test_pack_sample3(enum agx_dim dim, int split_x, unsigned y, unsigned z,
                        int reference, int reg_lod = -1,
                        enum agx_lod_mode lod_mode = AGX_LOD_MODE_LOD_MIN,
                        bool discard = false,
                        enum agx_isa_encoding encoding = AGX_ISA_ENCODING_AGX3C,
                        mesa_shader_stage stage = MESA_SHADER_COMPUTE,
                        bool gather_reg_offset = false)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = encoding;
   key.dev.chip = encoding == AGX_ISA_ENCODING_AGX3C ? AGX_CHIP_G17S
                                                     : AGX_CHIP_G16G;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = stage;
   b->shader->max_reg = 127;
   agx_index coords = agx_register(20, AGX_SIZE_32);
   coords.channels_m1 = 2;
   coords.discard = discard;
   agx_index dest = agx_register(0, AGX_SIZE_32);
   dest.channels_m1 = 3;
   agx_index lod = agx_immediate(0);
   if (lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN) {
      lod = agx_register(2 * reg_lod, AGX_SIZE_32);
      lod.discard = discard;
   } else if (lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN) {
      lod = agx_register(2 * reg_lod, AGX_SIZE_32);
      lod.channels_m1 = (dim == AGX_DIM_3D ? 6 : 4);
      lod.discard = discard;
   } else if (reg_lod >= 0) {
      lod = agx_register(2 * reg_lod, AGX_SIZE_16);
      lod.discard = discard;
   }
   const bool shadow = reference >= 0;
   agx_index src5 = agx_null();
   if (gather_reg_offset) {
      src5 = agx_register(2 * 30, AGX_SIZE_32);
      src5.discard = discard;
   } else if (shadow) {
      src5 = agx_register(2 * reference, AGX_SIZE_32);
      src5.discard = discard;
   }
   agx_instr *I = agx_texture_sample_to(
      b, dest, coords, lod, agx_immediate(0), agx_immediate(0),
      agx_immediate(0), src5, dim, lod_mode,
      gather_reg_offset ? 15 : (shadow ? 1 : 15), gather_reg_offset, shadow,
      false, gather_reg_offset ? AGX_GATHER_R : AGX_GATHER_NONE, false);
   if (split_x >= 0) {
      split_test_registers(b, I, 2 * split_x, 2 * y, 2 * z);
      agx_foreach_instr_global(b->shader, split) {
         if (split->agx3_split_coords) {
            split->src[0].discard = split->src[6].discard =
               split->src[7].discard = discard;
         }
      }
   }
   agx_stop(b);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   std::vector<uint8_t> out;
   if (agx3_pack_binary(b->shader, &binary)) {
      const uint8_t *data = static_cast<const uint8_t *>(binary.data);
      out.assign(data, data + binary.size);
   }
   util_dynarray_fini(&binary);
   ralloc_free(mem);
   return out;
}

TEST(AGX3FetchBanks, SplitSample3DAnd2DArrayStageLikeVector)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      for (enum agx_dim dim : {AGX_DIM_2D_ARRAY, AGX_DIM_3D}) {
         SCOPED_TRACE(dim);
         /* Plain immediate-LOD and register-LOD forms. */
         for (int reg_lod : {-1, 25}) {
            SCOPED_TRACE(reg_lod);
            const std::vector<uint8_t> vector = split_test_pack_sample3(
               dim, -1, 0, 0, -1, reg_lod, AGX_LOD_MODE_LOD_MIN, true, enc);
            ASSERT_FALSE(vector.empty());
            EXPECT_EQ(split_test_pack_sample3(dim, 10, 11, 12, -1, reg_lod,
                                              AGX_LOD_MODE_LOD_MIN, true, enc),
                      vector);
            const std::vector<uint8_t> scattered = split_test_pack_sample3(
               dim, 21, 9, 15, -1, reg_lod, AGX_LOD_MODE_LOD_MIN, true, enc);
            ASSERT_FALSE(scattered.empty());
            EXPECT_EQ(scattered.size(), vector.size());
            EXPECT_NE(scattered, vector);

            /* Third coordinate (layer / z) stays below 128 on AGX3C; on AGX3B
             * 3D z uses eight-bit COPY (< 256) and 2D_ARRAY layer uses
             * PACK_SMPIR (< 192). x and y reach the upper bank on both. */
            if (enc == AGX_ISA_ENCODING_AGX3C) {
               EXPECT_TRUE(split_test_pack_sample3(dim, 21, 9, 64, -1, reg_lod,
                                                   AGX_LOD_MODE_LOD_MIN, false,
                                                   enc)
                              .empty());
            } else {
               const unsigned max_z_word = dim == AGX_DIM_3D ? 127u : 95u;
               EXPECT_FALSE(split_test_pack_sample3(dim, 21, 9, 64, -1, reg_lod,
                                                    AGX_LOD_MODE_LOD_MIN, false,
                                                    enc)
                               .empty());
               EXPECT_FALSE(split_test_pack_sample3(dim, 21, 9, max_z_word, -1,
                                                    reg_lod,
                                                    AGX_LOD_MODE_LOD_MIN, false,
                                                    enc)
                               .empty());
               EXPECT_TRUE(split_test_pack_sample3(dim, 21, 9, max_z_word + 1,
                                                   -1, reg_lod,
                                                   AGX_LOD_MODE_LOD_MIN, false,
                                                   enc)
                              .empty());
            }
            const std::vector<uint8_t> high_xy = split_test_pack_sample3(
               dim, 100, 75, 15, -1, reg_lod, AGX_LOD_MODE_LOD_MIN, true, enc);
            EXPECT_FALSE(high_xy.empty());

            /* Overlap between a split coordinate and register LOD refuses. */
            if (reg_lod >= 0) {
               EXPECT_TRUE(split_test_pack_sample3(
                              dim, 21, 9, reg_lod, -1, reg_lod,
                              AGX_LOD_MODE_LOD_MIN, true, enc)
                              .empty());
            }
         }
      }

      /* 2D-array shadow comparison (immediate LOD 0) and fragment bias_min /
       * grad_min forms. */
      const std::vector<uint8_t> shadow_vec = split_test_pack_sample3(
         AGX_DIM_2D_ARRAY, -1, 0, 0, 30, -1, AGX_LOD_MODE_LOD_MIN, true, enc);
      ASSERT_FALSE(shadow_vec.empty());
      EXPECT_EQ(split_test_pack_sample3(AGX_DIM_2D_ARRAY, 10, 11, 12, 30, -1,
                                        AGX_LOD_MODE_LOD_MIN, true, enc),
                shadow_vec);
      EXPECT_FALSE(split_test_pack_sample3(AGX_DIM_2D_ARRAY, 21, 9, 15, 30, -1,
                                           AGX_LOD_MODE_LOD_MIN, true, enc)
                      .empty());
      EXPECT_TRUE(split_test_pack_sample3(AGX_DIM_2D_ARRAY, 21, 9, 30, 30, -1,
                                          AGX_LOD_MODE_LOD_MIN, true, enc)
                     .empty());

      const std::vector<uint8_t> bias_min_vec = split_test_pack_sample3(
         AGX_DIM_2D_ARRAY, -1, 0, 0, -1, 25, AGX_LOD_MODE_AUTO_LOD_BIAS_MIN,
         true, enc, MESA_SHADER_FRAGMENT);
      ASSERT_FALSE(bias_min_vec.empty());
      EXPECT_FALSE(split_test_pack_sample3(
                      AGX_DIM_2D_ARRAY, 21, 9, 15, -1, 25,
                      AGX_LOD_MODE_AUTO_LOD_BIAS_MIN, true, enc,
                      MESA_SHADER_FRAGMENT)
                      .empty());

      const std::vector<uint8_t> grad_min_vec = split_test_pack_sample3(
         AGX_DIM_2D_ARRAY, -1, 0, 0, -1, 25, AGX_LOD_MODE_LOD_GRAD_MIN, true,
         enc, MESA_SHADER_FRAGMENT);
      ASSERT_FALSE(grad_min_vec.empty());
      EXPECT_EQ(split_test_pack_sample3(AGX_DIM_2D_ARRAY, 10, 11, 12, -1, 25,
                                        AGX_LOD_MODE_LOD_GRAD_MIN, true, enc,
                                        MESA_SHADER_FRAGMENT),
                grad_min_vec);
      EXPECT_FALSE(split_test_pack_sample3(AGX_DIM_2D_ARRAY, 21, 9, 15, -1, 25,
                                           AGX_LOD_MODE_LOD_GRAD_MIN, true, enc,
                                           MESA_SHADER_FRAGMENT)
                      .empty());
   }

   /* AGX3B 2D-array gather with register offset packs layer after x and y. */
   const std::vector<uint8_t> gather_vec = split_test_pack_sample3(
      AGX_DIM_2D_ARRAY, -1, 0, 0, -1, -1, AGX_LOD_MODE_AUTO_LOD, true,
      AGX_ISA_ENCODING_AGX3B, MESA_SHADER_FRAGMENT, true);
   ASSERT_FALSE(gather_vec.empty());
   EXPECT_EQ(split_test_pack_sample3(AGX_DIM_2D_ARRAY, 10, 11, 12, -1, -1,
                                     AGX_LOD_MODE_AUTO_LOD, true,
                                     AGX_ISA_ENCODING_AGX3B,
                                     MESA_SHADER_FRAGMENT, true),
             gather_vec);
   EXPECT_FALSE(split_test_pack_sample3(AGX_DIM_2D_ARRAY, 21, 9, 15, -1, -1,
                                        AGX_LOD_MODE_AUTO_LOD, true,
                                        AGX_ISA_ENCODING_AGX3B,
                                        MESA_SHADER_FRAGMENT, true)
                   .empty());
}

/* When x/y shares a register with z or a 2D-array layer, only the final read
 * in staging order may discard it: c2 when staged after x/y, and x/y when c2
 * is staged before x/y (combined_array_lod). */
TEST(AGX3FetchBanks, SplitSample3DAnd2DArraySharedRegisterDiscardsOnce)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      const bool m5 = enc == AGX_ISA_ENCODING_AGX3C;
      const unsigned max_slot = m5 ? 8 : 6;

      /* Case 1: 3D plain (c2 staged AFTER x and y), x == z == r21 (half 42). */
      {
         const std::vector<uint8_t> bin = split_test_pack_sample3(
            AGX_DIM_3D, 21, 9, 21, -1, -1, AGX_LOD_MODE_LOD_MIN, true, enc);
         ASSERT_FALSE(bin.empty());
         bool found = false;
         for (unsigned slot = 1; slot <= max_slot && !found; ++slot) {
            for (unsigned bank = 0; bank < 64 && !found; bank += 8) {
               uint8_t x[AGX3_TEX_MAX_LENGTH], y[AGX3_TEX_MAX_LENGTH],
                  z[AGX3_TEX_MAX_LENGTH];
               uint8_t xl = 0, yl = 0, zl = 0;
               const bool ok =
                  (m5 ? agx3_tex_stage_copy_scalar_m5(bank, 42, slot, 0, true,
                                                      false, x, &xl)
                      : agx3_tex_stage_copy_hints(enc, bank, 42, slot, 0, false,
                                                  false, x, &xl)) &&
                  (m5 ? agx3_tex_stage_copy_scalar_m5(bank + 2, 18, slot, 0,
                                                      false, true, y, &yl)
                      : agx3_tex_stage_copy_hints(enc, bank + 2, 18, slot, 0,
                                                  false, true, y, &yl)) &&
                  agx3_tex_stage_copy_hints(enc, bank + 4, 42, slot, 0, false,
                                            true, z, &zl);
               if (!ok)
                  continue;
               for (size_t i = 0; i + xl + yl + zl <= bin.size(); ++i) {
                  found |= std::memcmp(bin.data() + i, x, xl) == 0 &&
                           std::memcmp(bin.data() + i + xl, y, yl) == 0 &&
                           std::memcmp(bin.data() + i + xl + yl, z, zl) == 0;
               }
            }
         }
         EXPECT_TRUE(found);
      }

      /* Case 2: 2D-array register LOD (c2 staged BEFORE x and y),
       * x == layer == r21 (half 42), lod == r25 (half 50). */
      {
         const std::vector<uint8_t> bin = split_test_pack_sample3(
            AGX_DIM_2D_ARRAY, 21, 9, 21, -1, 25, AGX_LOD_MODE_LOD_MIN, true,
            enc);
         ASSERT_FALSE(bin.empty());
         bool found = false;
         for (unsigned slot = 1; slot <= max_slot && !found; ++slot) {
            for (unsigned bank = 0; bank < 64 && !found; bank += 8) {
               uint8_t lay[AGX3_TEX_MAX_LENGTH], x[AGX3_TEX_MAX_LENGTH],
                  y[AGX3_TEX_MAX_LENGTH];
               uint8_t ll = 0, xl = 0, yl = 0;
               const bool ok =
                  agx3_tex_stage_array_lod_at(enc, bank, 42, 50, slot, 0,
                                              m5 ? true : false, false, false,
                                              true, lay, &ll) &&
                  (m5 ? agx3_tex_stage_copy_scalar_m5(bank, 42, slot, 0, false,
                                                      true, x, &xl)
                      : agx3_tex_stage_copy_hints(enc, bank, 42, slot, 0, false,
                                                  true, x, &xl)) &&
                  (m5 ? agx3_tex_stage_copy_scalar_m5(bank + 2, 18, slot, 0,
                                                      false, true, y, &yl)
                      : agx3_tex_stage_copy_hints(enc, bank + 2, 18, slot, 0,
                                                  false, true, y, &yl));
               if (!ok)
                  continue;
               for (size_t i = 0; i + ll + xl + yl <= bin.size(); ++i) {
                  found |= std::memcmp(bin.data() + i, lay, ll) == 0 &&
                           std::memcmp(bin.data() + i + ll, x, xl) == 0 &&
                           std::memcmp(bin.data() + i + ll + xl, y, yl) == 0;
               }
            }
         }
         EXPECT_TRUE(found);
      }
   }
}

TEST(AGX3FetchBanks, OnlyStandaloneM5ArrayZeroIsLiteral)
{
   enum shape { FETCH, IMAGE, SAMPLE, GRAD, BIAS, OFFSET, MINIMUM, DYNAMIC,
                REGISTER_LOD, NONZERO, MULTISAMPLE, SHARED,
                SHARED_CS, G18G, AGX3B };
   for (auto op : {FETCH, IMAGE, SAMPLE, GRAD, BIAS, OFFSET, MINIMUM, DYNAMIC,
                   REGISTER_LOD, NONZERO, MULTISAMPLE, SHARED,
                   SHARED_CS, G18G, AGX3B}) {
      SCOPED_TRACE(op);
      void *mem = ralloc_context(nullptr);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev,
                                op == G18G ? AGX_CHIP_G18G :
                                op == AGX3B ? AGX_CHIP_G17P : AGX_CHIP_G17C);
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = op == SHARED_CS ? MESA_SHADER_COMPUTE
                                         : MESA_SHADER_FRAGMENT;
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_index x = agx_mov_imm(b, 32, 1), y = agx_mov_imm(b, 32, 2);
      agx_index layer = agx_mov_imm(b, 32, op == NONZERO ? 1 : 0);
      auto *collect = agx_collect_to(b, coords, 3);
      collect->src[0] = x;
      collect->src[1] = y;
      collect->src[2] = layer;
      auto dest = [&]() { return agx_vec_temp(b->shader, AGX_SIZE_32, 4); };
      if (op >= SAMPLE && op <= DYNAMIC) {
         auto *I = split_test_sample(b, dest(), coords, agx_null());
         I->dim = AGX_DIM_2D_ARRAY;
         if (op == GRAD) {
            I->lod_mode = AGX_LOD_MODE_LOD_GRAD;
            I->src[1] = dest();
         } else if (op == BIAS) {
            I->lod_mode = AGX_LOD_MODE_AUTO_LOD_BIAS;
            I->src[1] = agx_immediate(0x30);
         } else if (op == MINIMUM) {
            I->lod_mode = AGX_LOD_MODE_AUTO_LOD_BIAS_MIN;
            I->src[1] = agx_temp(b->shader, AGX_SIZE_32);
         } else if (op == OFFSET || op == DYNAMIC) {
            I->offset = true;
            I->offset_xyz = op == OFFSET ? 0x21 : 0;
         }
      } else {
         auto lod = op == REGISTER_LOD ? agx_temp(b->shader, AGX_SIZE_32)
                                       : agx_zero();
         auto *I = split_test_fetch(b, dest(), coords,
            op == MULTISAMPLE ? AGX_DIM_2D_MS : AGX_DIM_2D_ARRAY, lod);
         if (op == IMAGE)
            I->op = AGX_OPCODE_IMAGE_LOAD;
         if (op == SHARED || op == SHARED_CS)
            split_test_fetch(b, dest(), coords, AGX_DIM_2D_ARRAY);
      }

      const bool folded = op <= OFFSET || op == SHARED_CS || op == AGX3B;
      EXPECT_EQ(agx3_fold_m5_zero_layers(b->shader), folded);
      if (op == FETCH || op == SHARED_CS)
         agx_validate(b->shader, "split array fetch with zero layer");
      agx_foreach_instr_global(b->shader, I) {
         if (I->op != AGX_OPCODE_TEXTURE_SAMPLE &&
             I->op != AGX_OPCODE_TEXTURE_LOAD && I->op != AGX_OPCODE_IMAGE_LOAD)
            continue;
         ASSERT_EQ(I->agx3_split_coords, folded);
         if (folded) {
            EXPECT_EQ(I->dim, AGX_DIM_2D_ARRAY);
            EXPECT_TRUE(agx_is_equiv(I->src[7], agx_zero()));
            EXPECT_EQ(I->src[7].size, AGX_SIZE_16);
            EXPECT_TRUE(agx_is_equiv(I->src[0], x));
            EXPECT_TRUE(agx_is_equiv(I->src[6], y));
         }
      }
      ralloc_free(mem);
   }
}

TEST(AGX3FetchBanks, SplitSample3DAnd2DArrayReplaceCollects)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip = enc == AGX_ISA_ENCODING_AGX3C ? AGX_CHIP_G17S
                                                   : AGX_CHIP_G16G;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
      agx_index z = agx_preload(b, agx_register(4, AGX_SIZE_32));
      agx_index ref = agx_preload(b, agx_register(6, AGX_SIZE_32));
      agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_instr *collect = agx_collect_to(b, coords, 3);
      collect->src[0] = x;
      collect->src[1] = y;
      collect->src[2] = z;

      /* 2D-array shadow, 3D plain, and a 2D-array shadow whose layer aliases
       * its comparison reference (must stay a vector). */
      agx_texture_sample_to(
         b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coords, agx_immediate(0),
         agx_immediate(0), agx_immediate(0), agx_immediate(0), ref,
         AGX_DIM_2D_ARRAY, AGX_LOD_MODE_AUTO_LOD, 1, false, true, false,
         AGX_GATHER_NONE, false);
      agx_texture_sample_to(
         b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coords, agx_immediate(0),
         agx_immediate(0), agx_immediate(0), agx_immediate(0), agx_null(),
         AGX_DIM_3D, AGX_LOD_MODE_AUTO_LOD, 15, false, false, false,
         AGX_GATHER_NONE, false);
      agx_texture_sample_to(
         b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), coords, agx_immediate(0),
         agx_immediate(0), agx_immediate(0), agx_immediate(0), z,
         AGX_DIM_2D_ARRAY, AGX_LOD_MODE_AUTO_LOD, 1, false, true, false,
         AGX_GATHER_NONE, false);

      EXPECT_TRUE(agx3_split_texture_coordinates(b->shader));
      unsigned split = 0, vector = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op != AGX_OPCODE_TEXTURE_SAMPLE)
            continue;
         if (!I->agx3_split_coords) {
            EXPECT_EQ(I->nr_srcs, 6);
            EXPECT_EQ(I->src[0].value, coords.value);
            EXPECT_EQ(I->src[5].value, z.value);
            ++vector;
            continue;
         }
         ASSERT_EQ(I->nr_srcs, 8);
         EXPECT_EQ(I->src[0].value, x.value);
         EXPECT_EQ(I->src[6].value, y.value);
         EXPECT_EQ(I->src[7].value, z.value);
         ++split;
      }
      EXPECT_EQ(split, 2u);
      EXPECT_EQ(vector, 1u);
      ralloc_free(mem);
   }
}

static std::vector<uint8_t>
split_test_pack_fetch_op(enum agx_opcode op, enum agx_dim dim, int split_x,
                         unsigned y, unsigned z, bool register_lod = false,
                         bool discard = false,
                         enum agx_isa_encoding encoding = AGX_ISA_ENCODING_AGX3C,
                         bool bindless_reg_tex = false)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = encoding;
   key.dev.chip = encoding == AGX_ISA_ENCODING_AGX3C ? AGX_CHIP_G17S
                                                     : AGX_CHIP_G16G;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->max_reg = 127;
   agx_index coords = agx_register(20, AGX_SIZE_32);
   coords.channels_m1 = dim == AGX_DIM_2D ? 1 : 2;
   coords.discard = discard;
   agx_index dest = agx_register(0, AGX_SIZE_32);
   dest.channels_m1 = 3;
   agx_index lod =
      register_lod ? agx_register(100, AGX_SIZE_32) : agx_immediate(0);
   lod.discard = discard;
   agx_index tex =
      bindless_reg_tex ? agx_register(80, AGX_SIZE_64) : agx_immediate(0);
   agx_instr *I = agx_alloc_instr(b, op, 1, 6);
   I->dest[0] = dest;
   I->src[0] = coords;
   I->src[1] = lod;
   I->src[2] = agx_immediate(0);
   I->src[3] = tex;
   I->src[4] = agx_immediate(0);
   I->src[5] = agx_null();
   I->dim = dim;
   I->lod_mode =
      dim == AGX_DIM_2D_MS ? AGX_LOD_MODE_AUTO_LOD : AGX_LOD_MODE_LOD_MIN;
   I->mask = 0xf;
   agx_builder_insert(&b->cursor, I);
   if (split_x >= 0) {
      split_test_registers(b, I, split_x, y, z);
      agx_foreach_instr_global(b->shader, split) {
         if (split->agx3_split_coords) {
            split->src[0].discard = split->src[6].discard = discard;
            if (dim != AGX_DIM_2D)
               split->src[7].discard = discard;
         }
      }
   }
   agx_stop(b);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   std::vector<uint8_t> out;
   if (agx3_pack_binary(b->shader, &binary)) {
      const uint8_t *data = static_cast<const uint8_t *>(binary.data);
      out.assign(data, data + binary.size);
   }
   util_dynarray_fini(&binary);
   ralloc_free(mem);
   return out;
}

TEST(AGX3FetchBanks, SplitImageLoadAnd3DFetchStageLikeVector)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      for (bool reg_lod : {false, true}) {
         const std::vector<uint8_t> vec = split_test_pack_fetch_op(
            AGX_OPCODE_TEXTURE_LOAD, AGX_DIM_3D, -1, 0, 0, reg_lod, true, enc);
         ASSERT_FALSE(vec.empty());
         EXPECT_EQ(split_test_pack_fetch_op(AGX_OPCODE_TEXTURE_LOAD, AGX_DIM_3D,
                                            20, 22, 24, reg_lod, true, enc),
                   vec);
         const std::vector<uint8_t> scat = split_test_pack_fetch_op(
            AGX_OPCODE_TEXTURE_LOAD, AGX_DIM_3D, 40, 20, 60, reg_lod, true, enc);
         ASSERT_FALSE(scat.empty());
         EXPECT_EQ(scat.size(), vec.size());
         EXPECT_NE(scat, vec);
         if (enc == AGX_ISA_ENCODING_AGX3C) {
            EXPECT_TRUE(split_test_pack_fetch_op(AGX_OPCODE_TEXTURE_LOAD,
                                                 AGX_DIM_3D, 20, 22, 128,
                                                 reg_lod, false, enc)
                           .empty());
         } else {
            EXPECT_FALSE(split_test_pack_fetch_op(AGX_OPCODE_TEXTURE_LOAD,
                                                  AGX_DIM_3D, 20, 22, 128,
                                                  reg_lod, false, enc)
                            .empty());
            EXPECT_FALSE(split_test_pack_fetch_op(AGX_OPCODE_TEXTURE_LOAD,
                                                  AGX_DIM_3D, 20, 22, 254,
                                                  reg_lod, false, enc)
                            .empty());
            EXPECT_TRUE(split_test_pack_fetch_op(AGX_OPCODE_TEXTURE_LOAD,
                                                 AGX_DIM_3D, 20, 22, 256,
                                                 reg_lod, false, enc)
                           .empty());
         }
         if (reg_lod) {
            EXPECT_TRUE(split_test_pack_fetch_op(AGX_OPCODE_TEXTURE_LOAD,
                                                 AGX_DIM_3D, 100, 22, 24, true,
                                                 true, enc)
                           .empty());
         }
      }

      for (enum agx_dim dim :
           {AGX_DIM_2D, AGX_DIM_2D_MS, AGX_DIM_2D_ARRAY, AGX_DIM_3D}) {
         SCOPED_TRACE(dim);
         for (bool bindless : {false, true}) {
            const std::vector<uint8_t> vec = split_test_pack_fetch_op(
               AGX_OPCODE_IMAGE_LOAD, dim, -1, 0, 0, false, true, enc, bindless);
            ASSERT_FALSE(vec.empty());
            EXPECT_EQ(split_test_pack_fetch_op(AGX_OPCODE_IMAGE_LOAD, dim, 20,
                                               22, 24, false, true, enc,
                                               bindless),
                      vec);
            const std::vector<uint8_t> scat = split_test_pack_fetch_op(
               AGX_OPCODE_IMAGE_LOAD, dim, 40, 20, 60, false, true, enc,
               bindless);
            ASSERT_FALSE(scat.empty());
            EXPECT_EQ(scat.size(), vec.size());
            EXPECT_NE(scat, vec);
            if (bindless) {
               EXPECT_TRUE(split_test_pack_fetch_op(AGX_OPCODE_IMAGE_LOAD, dim,
                                                    80, 22, 24, false, true,
                                                    enc, true)
                              .empty());
               EXPECT_TRUE(split_test_pack_fetch_op(AGX_OPCODE_IMAGE_LOAD, dim,
                                                    20, 82, 24, false, true,
                                                    enc, true)
                              .empty());
            }
         }
      }

      /* 2D-array register-LOD combined_array_lod with x == layer == half 42:
       * layer is staged first without discard, then x owns the final discard. */
      {
         const bool m5 = enc == AGX_ISA_ENCODING_AGX3C;
         const unsigned max_slot = m5 ? 8 : 6;
         const std::vector<uint8_t> bin = split_test_pack_fetch_op(
            AGX_OPCODE_TEXTURE_LOAD, AGX_DIM_2D_ARRAY, 42, 18, 42, true, true,
            enc);
         ASSERT_FALSE(bin.empty());
         bool found = false;
         for (unsigned slot = 1; slot <= max_slot && !found; ++slot) {
            uint8_t lay[AGX3_TEX_MAX_LENGTH], x[AGX3_TEX_MAX_LENGTH],
               y[AGX3_TEX_MAX_LENGTH];
            uint8_t ll = 0, xl = 0, yl = 0;
            const bool ok =
               agx3_tex_stage_array_integer_lod_at(enc, 0, 42, 100, slot, 0,
                                                   m5 ? true : false, false,
                                                   false, true, lay, &ll) &&
               (m5 ? agx3_tex_stage_copy_scalar_m5(0, 42, slot, 0, false, true,
                                                   x, &xl)
                   : agx3_tex_stage_copy_hints(enc, 0, 42, slot, 0, false, true,
                                               x, &xl)) &&
               (m5 ? agx3_tex_stage_copy_scalar_m5(2, 18, slot, 0, false, true,
                                                   y, &yl)
                   : agx3_tex_stage_copy_hints(enc, 2, 18, slot, 0, false, true,
                                               y, &yl));
            if (!ok)
               continue;
            for (size_t i = 0; i + ll + xl + yl <= bin.size(); ++i) {
               found |= std::memcmp(bin.data() + i, lay, ll) == 0 &&
                        std::memcmp(bin.data() + i + ll, x, xl) == 0 &&
                        std::memcmp(bin.data() + i + ll + xl, y, yl) == 0;
            }
         }
         EXPECT_TRUE(found);
      }
   }
}

TEST(AGX3FetchBanks, SplitImageLoadAnd3DFetchReplaceCollects)
{
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      SCOPED_TRACE(enc);
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip = enc == AGX_ISA_ENCODING_AGX3C ? AGX_CHIP_G17S
                                                   : AGX_CHIP_G16G;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      agx_index x = agx_mov_imm(b, 32, 5), y = agx_mov_imm(b, 32, 7),
                z = agx_mov_imm(b, 32, 2);
      agx_index c2 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *col2 = agx_collect_to(b, c2, 2);
      col2->src[0] = x;
      col2->src[1] = y;
      agx_index c3 = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
      agx_instr *col3 = agx_collect_to(b, c3, 3);
      col3->src[0] = x;
      col3->src[1] = y;
      col3->src[2] = z;

      agx_instr *img2d = agx_alloc_instr(b, AGX_OPCODE_IMAGE_LOAD, 1, 6);
      img2d->dest[0] = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      img2d->src[0] = c2;
      img2d->src[1] = agx_immediate(0);
      img2d->src[2] = agx_immediate(0);
      img2d->src[3] = agx_immediate(0);
      img2d->src[4] = agx_immediate(0);
      img2d->src[5] = agx_null();
      img2d->dim = AGX_DIM_2D;
      img2d->lod_mode = AGX_LOD_MODE_LOD_MIN;
      img2d->mask = 0xf;
      agx_builder_insert(&b->cursor, img2d);

      agx_instr *tex3d = agx_alloc_instr(b, AGX_OPCODE_TEXTURE_LOAD, 1, 6);
      tex3d->dest[0] = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      tex3d->src[0] = c3;
      tex3d->src[1] = agx_immediate(0);
      tex3d->src[2] = agx_immediate(0);
      tex3d->src[3] = agx_immediate(0);
      tex3d->src[4] = agx_immediate(0);
      tex3d->src[5] = agx_null();
      tex3d->dim = AGX_DIM_3D;
      tex3d->lod_mode = AGX_LOD_MODE_LOD_MIN;
      tex3d->mask = 0xf;
      agx_builder_insert(&b->cursor, tex3d);

      agx_instr *img3d = agx_alloc_instr(b, AGX_OPCODE_IMAGE_LOAD, 1, 6);
      img3d->dest[0] = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      img3d->src[0] = c3;
      img3d->src[1] = agx_immediate(0);
      img3d->src[2] = agx_immediate(0);
      img3d->src[3] = agx_immediate(0);
      img3d->src[4] = agx_immediate(0);
      img3d->src[5] = agx_null();
      img3d->dim = AGX_DIM_3D;
      img3d->lod_mode = AGX_LOD_MODE_LOD_MIN;
      img3d->mask = 0xf;
      agx_builder_insert(&b->cursor, img3d);

      EXPECT_TRUE(agx3_split_texture_coordinates(b->shader));
      unsigned split = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op != AGX_OPCODE_IMAGE_LOAD && I->op != AGX_OPCODE_TEXTURE_LOAD)
            continue;
         ASSERT_TRUE(I->agx3_split_coords);
         ASSERT_EQ(I->nr_srcs, 8);
         EXPECT_EQ(I->src[0].value, x.value);
         EXPECT_EQ(I->src[6].value, y.value);
         if (I->dim == AGX_DIM_2D)
            EXPECT_TRUE(agx_is_null(I->src[7]));
         else
            EXPECT_EQ(I->src[7].value, z.value);
         ++split;
      }
      EXPECT_EQ(split, 3u);
      ralloc_free(mem);
   }
}

/* The M5 3D publication stages its coordinates with the wide scalar COPY, so
 * it reads them where they live instead of from fresh copies. */
TEST(AGX3FetchBanks, ScalarPublicationReadsCoordinatesInPlace)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   agx_index c[3] = {agx_preload(b, agx_register(0, AGX_SIZE_32)),
                     agx_preload(b, agx_register(2, AGX_SIZE_32)),
                     agx_preload(b, agx_register(4, AGX_SIZE_32))};
   agx_index coords = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *collect = agx_collect_to(b, coords, 3);
   for (unsigned i = 0; i < 3; ++i)
      collect->src[i] = c[i];
   agx_index result = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
   agx_texture_sample_to(b, result, coords, agx_immediate(0), agx_immediate(0),
                         agx_uniform(24, AGX_SIZE_64),
                         agx_uniform(28, AGX_SIZE_64), agx_null(), AGX_DIM_3D,
                         AGX_LOD_MODE_AUTO_LOD, 15, false, false, false,
                         AGX_GATHER_NONE, false);
   agx_unit_test(b, result);

   ASSERT_TRUE(agx3_lower_scalar_texture_publications(b->shader));
   unsigned publications = 0, moves = 0;
   agx_foreach_instr_global(b->shader, I) {
      moves += I->op == AGX_OPCODE_MOV;
      if (I->op != AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3)
         continue;
      ++publications;
      for (unsigned i = 0; i < 3; ++i)
         EXPECT_EQ(I->src[i].value, c[i].value);
   }
   EXPECT_EQ(publications, 1u);
   EXPECT_EQ(moves, 0u);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, VertexTextureUniformQualification)
{
   /* Both operands name the same aligned uniform, a witnessed
    * uniform/uniform pair, so every G17P stage keeps them in the uniform
    * file; M5 keeps a 64-bit pair in fragment main programs (the witnessed
    * argument-buffer sample). */
   for (auto encoding : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (auto stage : {MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT}) {
         for (bool preamble : {false, true}) {
            for (unsigned value : {0u, 12u, 252u, 2u, 254u, 256u}) {
               for (auto size : {AGX_SIZE_16, AGX_SIZE_32, AGX_SIZE_64}) {
                  void *mem = ralloc_context(NULL);
                  agx_shader_key key = {};
                  key.dev.encoding = encoding;
                  agx_builder *b = agx_test_builder(mem);
                  b->shader->key = &key;
                  b->shader->stage = stage;
                  b->shader->is_preamble = preamble;
                  agx_index texture = agx_mov(b, agx_uniform(value, size));
                  agx_index sampler = agx_mov(b, agx_uniform(value, size));
                  agx_instr *I = agx_texture_sample_to(
                     b, agx_temp(b->shader, AGX_SIZE_32),
                     agx_register(0, AGX_SIZE_32),
                     agx_uniform(8, AGX_SIZE_32), agx_uniform(0, AGX_SIZE_64),
                     texture, sampler,
                     agx_null(), AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 0,
                     false, false, false, AGX_GATHER_NONE, false);
                  agx_optimizer_forward(b->shader);
                  agx_lower_uniform_sources(b->shader);
                  const bool keep =
                     value <= 252 && !(value & 3) &&
                     (encoding == AGX_ISA_ENCODING_AGX3B
                         ? size != AGX_SIZE_16
                         : size == AGX_SIZE_64 &&
                              stage == MESA_SHADER_FRAGMENT && !preamble);
                  EXPECT_EQ(I->src[3].type == AGX_INDEX_UNIFORM, keep);
                  EXPECT_EQ(I->src[4].type == AGX_INDEX_UNIFORM, keep);
                  EXPECT_NE(I->src[1].type, AGX_INDEX_UNIFORM);
                  ralloc_free(mem);
               }
            }
         }
      }
   }
}

TEST(AGX3UniformALU, TextureUniformOperandPairs)
{
   /* Outside cube sampling, a uniform handle stays in the uniform file beside
    * a uniform or a register, and a uniform texture also beside an immediate
    * sampler. Cubes only keep uniform/uniform. Any other uniform is copied to
    * a register. */
   enum other { OTHER_UNIFORM, OTHER_IMMEDIATE, OTHER_REGISTER };
   for (auto dim : {AGX_DIM_2D, AGX_DIM_2D_ARRAY, AGX_DIM_3D, AGX_DIM_CUBE,
                    AGX_DIM_CUBE_ARRAY}) {
      for (bool uniform_sampler : {false, true}) {
         for (auto other : {OTHER_UNIFORM, OTHER_IMMEDIATE, OTHER_REGISTER}) {
            void *mem = ralloc_context(NULL);
            agx_shader_key key = {};
            key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
            agx_builder *b = agx_test_builder(mem);
            b->shader->key = &key;
            b->shader->stage = MESA_SHADER_FRAGMENT;
            agx_index u = agx_mov(b, agx_uniform(12, AGX_SIZE_64));
            agx_index p =
               other == OTHER_UNIFORM ? agx_mov(b, agx_uniform(16, AGX_SIZE_64))
               : other == OTHER_IMMEDIATE ? agx_immediate(3)
                                          : agx_register(4, AGX_SIZE_64);
            agx_instr *I = agx_texture_sample_to(
               b, agx_temp(b->shader, AGX_SIZE_32),
               agx_register(0, AGX_SIZE_32), agx_uniform(8, AGX_SIZE_32),
               agx_uniform(0, AGX_SIZE_64), uniform_sampler ? p : u,
               uniform_sampler ? u : p, agx_null(), dim, AGX_LOD_MODE_LOD_MIN,
               0, false, false, false, AGX_GATHER_NONE, false);
            agx_optimizer_forward(b->shader);
            agx_lower_uniform_sources(b->shader);
            const bool cube = dim == AGX_DIM_CUBE || dim == AGX_DIM_CUBE_ARRAY;
            const bool keep =
               other == OTHER_UNIFORM ||
               (!cube && (other == OTHER_REGISTER || !uniform_sampler));
            EXPECT_EQ(I->src[uniform_sampler ? 4 : 3].type == AGX_INDEX_UNIFORM,
                      keep)
               << "dim " << dim << " uniform_sampler " << uniform_sampler
               << " other " << other;
            EXPECT_EQ(I->src[uniform_sampler ? 3 : 4].type == AGX_INDEX_UNIFORM,
                      other == OTHER_UNIFORM)
               << "dim " << dim << " uniform_sampler " << uniform_sampler
               << " other " << other;
            ralloc_free(mem);
         }
      }
   }
}

TEST(AGX3UniformALU, M5TextureUniformMixedOperands)
{
   /* Non-G18G AGX3C fragment/compute SMP can keep a low-file 64-bit uniform
    * texture or sampler handle alongside either a GPR or uniform partner, but
    * never alongside an immediate. G18G keeps uniform handles paired. */
   enum other { OTHER_UNIFORM, OTHER_IMMEDIATE, OTHER_REGISTER };
   for (bool g18g : {false, true}) {
      for (bool uniform_sampler : {false, true}) {
         for (auto other : {OTHER_UNIFORM, OTHER_IMMEDIATE, OTHER_REGISTER}) {
            void *mem = ralloc_context(NULL);
            agx_shader_key key = {};
            key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
            if (g18g)
               agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
            agx_builder *b = agx_test_builder(mem);
            b->shader->key = &key;
            b->shader->stage = MESA_SHADER_FRAGMENT;
            agx_index u = agx_mov(b, agx_uniform(12, AGX_SIZE_64));
            agx_index p = other == OTHER_UNIFORM
                             ? agx_mov(b, agx_uniform(16, AGX_SIZE_64))
                          : other == OTHER_IMMEDIATE
                             ? agx_immediate(3)
                             : agx_register(4, AGX_SIZE_64);
            agx_index tex = uniform_sampler ? p : u;
            agx_index smp = uniform_sampler ? u : p;
            agx_instr *I = agx_texture_sample_to(
               b, agx_temp(b->shader, AGX_SIZE_32),
               agx_register(0, AGX_SIZE_32), agx_uniform(8, AGX_SIZE_32),
               agx_uniform(0, AGX_SIZE_64), tex, smp, agx_null(), AGX_DIM_2D,
               AGX_LOD_MODE_LOD_MIN, 0, false, false, false, AGX_GATHER_NONE,
               false);
            agx_optimizer_forward(b->shader);
            agx_lower_uniform_sources(b->shader);
            const bool keep_u = other == OTHER_UNIFORM ||
                                (!g18g && other == OTHER_REGISTER);
            const unsigned u_src = uniform_sampler ? 4 : 3;
            const unsigned p_src = uniform_sampler ? 3 : 4;
            EXPECT_EQ(I->src[u_src].type == AGX_INDEX_UNIFORM, keep_u)
               << "g18g=" << g18g << " uniform_sampler=" << uniform_sampler
               << " other=" << other;
            EXPECT_EQ(I->src[p_src].type == AGX_INDEX_UNIFORM,
                      other == OTHER_UNIFORM)
               << "g18g=" << g18g << " uniform_sampler=" << uniform_sampler
               << " other=" << other;
            ralloc_free(mem);
         }
      }
   }
}

/* ICMPSEL keeps an aligned 32-bit uniform only in the native ISEL shapes
 * (agx3_isel_core.c witnesses): as a select, or as one comparand beside a
 * 32-bit register; never beside an immediate, never in a constant program. */
TEST(AGX3UniformALU, IselUniformOperands)
{
   enum shape { SEL, CMP0_REG, CMP1_REG, CMP0_IMM, CMP_SEL, PREAMBLE, ODD };
   for (unsigned shape = SEL; shape <= ODD; ++shape) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      b->shader->is_preamble = shape == PREAMBLE;
      agx_index r0 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index r1 = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(shape == ODD ? 9 : 8, AGX_SIZE_32);
      agx_index src[4] = {r0, r1, r0, r1};
      unsigned kept_mask = 0u;
      switch (shape) {
      case SEL: case PREAMBLE: case ODD: src[2] = u; kept_mask = 1u << 2; break;
      case CMP0_REG: src[0] = u; kept_mask = 1u << 0; break;
      case CMP1_REG: src[1] = u; kept_mask = 1u << 1; break;
      case CMP0_IMM: src[0] = u; src[1] = agx_immediate(0); kept_mask = 1u << 0; break;
      case CMP_SEL: src[0] = u; src[3] = u; kept_mask = (1u << 0) | (1u << 3); break;
      }
      if (shape == PREAMBLE || shape == ODD)
         kept_mask = 0u;
      agx_instr *I = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                    src[0], src[1], src[2], src[3],
                                    AGX_ICOND_ULT);
      agx_lower_uniform_sources(b->shader);
      for (unsigned s = 0; s < 4; ++s) {
         EXPECT_EQ(I->src[s].type == AGX_INDEX_UNIFORM,
                   (kept_mask & (1u << s)) != 0u)
            << "shape " << shape << " src " << s;
      }
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, AppleArithmeticWitnesses)
{
   /* Fresh applegpu_g17p output, also byte-identical on applegpu_g16g. */
   struct {
      agx3_uniform_float_op op;
      std::array<uint8_t, 8> bytes;
      unsigned length;
   } cases[] = {
      {AGX3_UNIFORM_FADD, {0x09, 0x01, 0x0c, 0x0d, 0x00, 0xc2}, 6},
      {AGX3_UNIFORM_FMUL, {0x09, 0x01, 0x0d, 0x0d, 0x00, 0xc2}, 6},
      {AGX3_UNIFORM_FMA, {0x09, 0x01, 0x0e, 0x0d, 0x21, 0x0e, 0x02, 0xc2}, 8},
   };
   agx3_uniform_float_src src[3] = {};
   src[0].kind = AGX3_FLOAT_REGISTER;
   src[0].discard = true;
   src[1].kind = src[2].kind = AGX3_FLOAT_UNIFORM;
   src[1].value = 12;
   src[2].value = 14;
   for (const auto &c : cases) {
      uint8_t bytes[16], length = 0;
      ASSERT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B, c.op, 0,
                                            src, false, false, 32, bytes,
                                            &length));
      ASSERT_EQ(length, c.length);
      EXPECT_EQ(memcmp(bytes, c.bytes.data(), length), 0);
   }
}

TEST(AGX3UniformALU, AppleImmediateUniformFma)
{
   agx3_uniform_float_src src[3] = {};
   src[0].kind = AGX3_FLOAT_REGISTER;
   src[0].discard = true;
   src[1].kind = AGX3_FLOAT_IMMEDIATE;
   src[1].value = 0x20;
   src[2].kind = AGX3_FLOAT_UNIFORM;
   src[2].value = 12;
   const uint8_t expected[] = {0x09, 0x01, 0x0e, 0xa1, 0x21, 0x0c, 0x02, 0xc2};
   uint8_t bytes[16], length = 0;
   ASSERT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B,
                                         AGX3_UNIFORM_FMA, 0, src, false, false,
                                         32, bytes, &length));
   ASSERT_EQ(length, sizeof(expected));
   EXPECT_EQ(memcmp(bytes, expected, length), 0);
}

TEST(AGX3UniformALU, AppleHalfArithmeticWitnesses)
{
   struct {
      agx3_uniform_float_op op;
      std::array<uint8_t, 8> bytes;
      unsigned length;
   } cases[] = {
      {AGX3_UNIFORM_FADD, {0x00, 0x00, 0x0c, 0x0c, 0x00, 0xc2}, 6},
      {AGX3_UNIFORM_FMUL, {0x00, 0x00, 0x0d, 0x0c, 0x00, 0xc2}, 6},
      {AGX3_UNIFORM_FMA, {0x00, 0x00, 0x0e, 0x0c, 0x21, 0x0e, 0x00, 0xc2}, 8},
   };
   agx3_uniform_float_src src[3] = {};
   src[0].kind = AGX3_FLOAT_REGISTER;
   src[0].discard = true;
   src[1].kind = src[2].kind = AGX3_FLOAT_UNIFORM;
   src[1].value = 12;
   src[2].value = 14;
   for (const auto &c : cases) {
      uint8_t bytes[16], length = 0;
      ASSERT_TRUE(agx3_uniform_half_encode(AGX_ISA_ENCODING_AGX3B, c.op, 0, src,
                                           false, false, 32, bytes, &length));
      ASSERT_EQ(length, c.length);
      EXPECT_EQ(memcmp(bytes, c.bytes.data(), length), 0);
   }
}

TEST(AGX3UniformALU, HalfParityAndDistinctDependencySets)
{
   for (unsigned value : {0u, 1u, 12u, 13u, 255u, 256u, 511u}) {
      for (unsigned reg : {0u, 1u, 126u, 127u, 254u, 255u}) {
         for (auto op :
              {AGX3_UNIFORM_FADD, AGX3_UNIFORM_FMUL, AGX3_UNIFORM_FMA}) {
            std::set<std::string> encodings;
            for (unsigned wait = 0; wait < 64; ++wait) {
               agx3_uniform_float_src src[3] = {};
               src[0].kind = AGX3_FLOAT_REGISTER;
               src[0].value = reg;
               src[1].kind = src[2].kind = AGX3_FLOAT_UNIFORM;
               src[1].value = src[2].value = value;
               uint8_t bytes[16], length;
               ASSERT_TRUE(agx3_uniform_half_encode(AGX_ISA_ENCODING_AGX3B, op,
                                                    reg ^ 1, src, false, false,
                                                    wait, bytes, &length))
                  << "op=" << op << " uniform=" << value << " reg=" << reg
                  << " wait=" << wait;
               EXPECT_TRUE(
                  encodings.insert(std::string((char *)bytes, length)).second)
                  << "dependency mask aliased at " << wait;
            }
         }
      }
   }
}

TEST(AGX3UniformALU, AppleUniformClampWitnesses)
{
   struct {
      bool half, maximum, dest_cache;
      uint16_t dest, reg, uniform;
      uint8_t wait;
      std::array<uint8_t, 6> bytes;
   } cases[] = {
      {false, true, true, 0, 0, 12, 32, {0x02, 0x01, 0x2e, 0x0d, 0x00, 0xc2}},
      {false, false, false, 0, 0, 14, 0, {0x02, 0x01, 0x0e, 0x0f, 0x01, 0x02}},
      {true, true, true, 0, 0, 12, 32, {0x02, 0x00, 0x2c, 0x0c, 0x00, 0xc2}},
      {true, true, true, 1, 1, 12, 0, {0x0a, 0x00, 0x2c, 0x0c, 0x08, 0x02}},
      {true, false, false, 0, 0, 13, 0, {0x02, 0x00, 0x0c, 0x0c, 0x11, 0x02}},
   };
   for (const auto &c : cases) {
      uint8_t bytes[16], length;
      ASSERT_TRUE(agx3_uniform_minmax_encode(
         AGX_ISA_ENCODING_AGX3B, c.dest, c.reg, c.uniform, c.half, c.maximum,
         false, true, c.dest_cache, c.wait, bytes, &length));
      ASSERT_EQ(length, c.bytes.size());
      EXPECT_EQ(memcmp(bytes, c.bytes.data(), length), 0);
   }
}

TEST(AGX3UniformALU, MinmaxBoundariesAndNoWaitAliasing)
{
   for (bool half : {false, true}) {
      for (unsigned uniform : {0u, 12u, 254u, 256u, 510u}) {
         for (unsigned reg : {0u, 126u, 254u}) {
            for (bool maximum : {false, true}) {
               std::set<std::string> encodings;
               for (unsigned wait = 0; wait < 64; ++wait) {
                  uint8_t bytes[16], length;
                  bool ok = agx3_uniform_minmax_encode(
                     AGX_ISA_ENCODING_AGX3B, reg, reg, uniform, half, maximum,
                     false, false, false, wait, bytes, &length);
                  ASSERT_EQ(ok, (wait & (wait - 1)) == 0)
                     << "half=" << half << " uniform=" << uniform
                     << " reg=" << reg;
                  if (ok) {
                     EXPECT_TRUE(
                        encodings.insert(std::string((char *)bytes, length))
                           .second);
                  }
               }
            }
         }
      }
   }
}

TEST(AGX3UniformALU, UniformBoundariesAndDependencySets)
{
   for (unsigned value : {0u, 12u, 254u, 256u, 510u}) {
      for (unsigned wait = 0; wait < 64; ++wait) {
         agx3_uniform_float_src src[3] = {};
         src[0].kind = AGX3_FLOAT_REGISTER;
         src[0].value = 2;
         src[1].kind = src[2].kind = AGX3_FLOAT_UNIFORM;
         src[1].value = src[2].value = value;
         for (auto op :
              {AGX3_UNIFORM_FADD, AGX3_UNIFORM_FMUL, AGX3_UNIFORM_FMA}) {
            uint8_t bytes[16], length;
            ASSERT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B, op, 0,
                                                  src, false, true, wait, bytes,
                                                  &length))
               << "op=" << op << " uniform=" << value << " wait=" << wait;
            EXPECT_LE(length, 16);
         }
      }
   }
}

TEST(AGX3UniformALU, RefusesInvalidInputsWithoutWriting)
{
   agx3_uniform_float_src src[3] = {};
   src[0].kind = AGX3_FLOAT_REGISTER;
   src[1].kind = AGX3_FLOAT_UNIFORM;
   for (unsigned value : {1u, 255u, 511u, 512u, 65534u}) {
      src[1].value = value;
      uint8_t bytes[16];
      memset(bytes, 0xa5, sizeof(bytes));
      uint8_t length = 99;
      EXPECT_FALSE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B,
                                             AGX3_UNIFORM_FADD, 0, src, false,
                                             false, 0, bytes, &length));
      EXPECT_EQ(length, 99);
      for (auto byte : bytes)
         EXPECT_EQ(byte, 0xa5);
   }
   src[1].value = 12;
   src[1].discard = true;
   uint8_t bytes[16], length;
   EXPECT_FALSE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B,
                                          AGX3_UNIFORM_FADD, 0, src, false,
                                          false, 0, bytes, &length));
   src[1].discard = false;
   /* M5 ADD natively supports negated registers and saturate, but still
    * requires at least one register operand. */
   src[0].neg = true;
   EXPECT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C,
                                         AGX3_UNIFORM_FADD, 0, src, false,
                                         false, 0, bytes, &length));
   src[0].neg = false;
   EXPECT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C,
                                         AGX3_UNIFORM_FADD, 0, src, true,
                                         false, 0, bytes, &length));
   src[0].kind = AGX3_FLOAT_UNIFORM;
   EXPECT_FALSE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C,
                                          AGX3_UNIFORM_FADD, 0, src, false,
                                          false, 0, bytes, &length));
}

TEST(AGX3UniformALU, LoweringKeepsF32AndCopiesMixedWidths)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   agx_instr *same =
      agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32),
                  agx_register(0, AGX_SIZE_32), agx_uniform(14, AGX_SIZE_32));
   agx_instr *mixed = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_16),
                                  agx_uniform(12, AGX_SIZE_32), agx_negzero());
   agx_lower_uniform_sources(b->shader);
   EXPECT_EQ(same->src[0].type, AGX_INDEX_REGISTER);
   EXPECT_EQ(same->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(mixed->src[0].type, AGX_INDEX_UNIFORM);
   ralloc_free(mem);
}

TEST(AGX3ArrayStaging, NativeVaryingLayerBanks)
{
   const struct {
      uint16_t bank, source;
      uint8_t slot;
      bool discard;
      std::array<uint8_t, 12> expected;
   } vectors[] = {
      {16, 50, 2, false, {0x17,0x05,0x54,0x16,0x00,0x64,0x00,0x00,0x70,0xc4,0x04,0x00}},
      {0, 1, 1, true, {0x17,0x05,0x54,0x06,0x00,0x02,0x00,0x00,0xf0,0xc0,0x04,0x00}},
      {8, 0, 3, true, {0x17,0x05,0x54,0x0e,0x00,0x00,0x00,0x00,0xf0,0xd0,0x04,0x00}},
      {24, 54, 5, false, {0x17,0x05,0x54,0x1e,0x00,0x6c,0x00,0x00,0x70,0xe0,0x04,0x00}},
   };
   for (const auto &v : vectors) {
      uint8_t bytes[AGX3_TEX_MAX_LENGTH], len = 0;
      ASSERT_TRUE(agx3_tex_stage_array_layer_at(
         AGX_ISA_ENCODING_AGX3B, v.bank, v.source, v.slot, 0,
         false, v.discard, bytes, &len));
      ASSERT_EQ(len, v.expected.size());
      EXPECT_EQ(std::memcmp(bytes, v.expected.data(), len), 0);
   }
}

TEST(AGX3ArrayStaging, OperandBounds)
{
   uint8_t bytes[AGX3_TEX_MAX_LENGTH], len = 0;
   for (uint16_t bank : {1, 2, 3, 249, 252, 256, 65535}) {
      EXPECT_FALSE(agx3_tex_stage_array_layer_at(
         AGX_ISA_ENCODING_AGX3B, bank, 0, 1, 0, false, false, bytes, &len));
   }
   EXPECT_TRUE(agx3_tex_stage_array_layer_at(
      AGX_ISA_ENCODING_AGX3B, 248, 0, 1, 0, false, false, bytes, &len));
}

TEST(AGX3ArrayStaging, ReusedCompletionSlotRetainsCoordinateConsumer)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.g17p_uniform_dma = true;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_VERTEX;
   b->shader->max_reg = 63;
   for (unsigned i = 0; i < 6; ++i) {
      agx_index value = agx_register(i * 8, AGX_SIZE_32);
      value.channels_m1 = 2;
      agx_device_load_to(b, value, agx_register(96, AGX_SIZE_64),
                        agx_immediate(i * 16), AGX_FORMAT_I32, 7, 0, false);
   }
   for (auto pair : {std::pair<unsigned, unsigned>{0, 48}, {8, 56}, {16, 64}}) {
      agx_index coords = agx_register(pair.first, AGX_SIZE_32);
      coords.channels_m1 = 2;
      agx_index result = agx_register(pair.second, AGX_SIZE_32);
      result.channels_m1 = 3;
      agx_texture_sample_to(b, result, coords, agx_immediate(0),
                           agx_immediate(0), agx_immediate(0),
                           agx_immediate(0), agx_null(), AGX_DIM_2D_ARRAY,
                           AGX_LOD_MODE_LOD_MIN, 15, false, false, false,
                           AGX_GATHER_NONE, false);
   }
   agx_stop(b);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   ASSERT_TRUE(agx3_pack_binary(b->shader, &binary));
   agx3_tex_sample_desc d = {};
   d.dest = 64;
   d.coord = 16;
   d.width = AGX3_TEX_W32;
   d.mask = 15;
   d.array = true;
   d.vertex_stage = true;
   d.lod = AGX3_TEX_LOD_LEVEL;
   d.final = true;
   const uint8_t *bytes = static_cast<const uint8_t *>(binary.data);
   bool found = false;
   for (unsigned slot = 1; slot <= 6; ++slot) {
      d.slot = slot;
      d.wait_mask = 1u << (slot - 1);
      uint8_t sample[AGX3_TEX_MAX_LENGTH], len = 0;
      ASSERT_TRUE(agx3_tex_encode_sample(AGX_ISA_ENCODING_AGX3B, &d, sample, &len));
      for (unsigned i = 0; i + len <= binary.size; ++i)
         found |= std::memcmp(bytes + i, sample, len) == 0;
   }
   EXPECT_TRUE(found);
   util_dynarray_fini(&binary);
   ralloc_free(mem);
}

static void
check_fetch_group(unsigned mode)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->max_reg = 40;
   for (unsigned i = 0; i < 3; ++i) {
      if (mode == 3 && i == 1)
         agx_mov_imm_to(b, agx_register(24, AGX_SIZE_32), 0);
      else if (mode == 4 && i == 1)
         agx_scoped_barrier_agx3(b, AGX3_BARRIER_SCOPE_DEVICE);
      else if (mode == 5 && i == 1)
         agx_device_load_to(b, agx_register(24, AGX_SIZE_32),
                            agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                            AGX_FORMAT_I32, 1, 0, false);
      else if (mode == 6 && i == 1)
         agx_device_load_to(b, agx_register(0, AGX_SIZE_32),
                            agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                            AGX_FORMAT_I32, 1, 0, false);
      agx_index coords = agx_register(mode == 1 && i ? 4 : 0, AGX_SIZE_32);
      coords.channels_m1 = 1;
      agx_index dest = agx_register(mode == 2 && !i ? 0 : 32 + i * 16,
                                    AGX_SIZE_32);
      dest.channels_m1 = 3;
      agx_texture_load_to(b, dest, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(i), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 15, false, false);
   }
   agx_stop(b);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   ASSERT_TRUE(agx3_pack_binary(b->shader, &binary));
   const uint8_t *bytes = static_cast<const uint8_t *>(binary.data);
   std::array<agx3_tex_fetch_desc, 3> fetches = {};
   unsigned found = 0;
   for (unsigned i = 0; i + 8 <= binary.size; ++i) {
      agx3_tex_fetch_desc d;
      if (agx3_tex_decode_fetch(AGX_ISA_ENCODING_AGX3C, bytes + i, 8, &d)) {
         ASSERT_LT(found, fetches.size());
         fetches[found++] = d;
         i += 7;
      }
   }
   ASSERT_EQ(found, 3u);
   const bool shares_01 = mode == 0 || mode == 3 || mode == 5;
   EXPECT_EQ(fetches[0].coord_kill, !shares_01);
   EXPECT_FALSE(fetches[1].coord_kill);
   EXPECT_TRUE(fetches[2].coord_kill);
   EXPECT_EQ(fetches[1].coord, fetches[2].coord);
   EXPECT_EQ(fetches[2].wait_mask, 0u);
   if (shares_01) {
      EXPECT_EQ(fetches[0].coord, fetches[1].coord);
      EXPECT_EQ(fetches[1].wait_mask, 0u);
   }
   util_dynarray_fini(&binary);
   ralloc_free(mem);
}

TEST(AGX3FetchGroups, SameCoordinates) { check_fetch_group(0); }
TEST(AGX3FetchGroups, ChangedCoordinates) { check_fetch_group(1); }
TEST(AGX3FetchGroups, OverwrittenCoordinates) { check_fetch_group(2); }
TEST(AGX3FetchGroups, InterveningInstruction) { check_fetch_group(3); }
TEST(AGX3FetchGroups, InterveningBarrier) { check_fetch_group(4); }
TEST(AGX3FetchGroups, InterveningDeviceLoad) { check_fetch_group(5); }
TEST(AGX3FetchGroups, InterveningClobberingDeviceLoad) { check_fetch_group(6); }

TEST(AGX3FetchBanks, EightIndependentCoordinates)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;
   b->shader->max_reg = 63;
   for (unsigned i = 0; i < 8; ++i) {
      agx_index coords = agx_register(i * 4, AGX_SIZE_32);
      coords.channels_m1 = 1;
      agx_index dest = agx_register(64 + i * 8, AGX_SIZE_32);
      dest.channels_m1 = 3;
      agx_texture_load_to(b, dest, coords, agx_immediate(0), agx_immediate(0),
                           agx_immediate(i), agx_immediate(0), agx_null(),
                           AGX_DIM_2D, AGX_LOD_MODE_LOD_MIN, 15, false, false);
   }
   agx_stop(b);
   util_dynarray binary;
   util_dynarray_init(&binary, mem);
   ASSERT_TRUE(agx3_pack_binary(b->shader, &binary));
   const uint8_t *bytes = static_cast<const uint8_t *>(binary.data);
   for (unsigned i = 0; i < 8; ++i) {
      agx3_tex_fetch_desc d = {};
      d.dest = 64 + i * 8;
      d.coord = i * 8;
      d.width = AGX3_TEX_W32;
      d.mask = 15;
      d.texture = i;
      d.slot = i + 1;
      d.wait_mask = 1u << i;
      d.coord_kill = true;
      d.final = i == 7;
      uint8_t expected[AGX3_TEX_MAX_LENGTH], len = 0;
      ASSERT_TRUE(agx3_tex_encode_fetch(AGX_ISA_ENCODING_AGX3C, &d, expected, &len));
      bool found = false;
      for (unsigned j = 0; j + len <= binary.size; ++j)
         found |= std::memcmp(bytes + j, expected, len) == 0;
      EXPECT_TRUE(found) << "bank " << i;
   }
   util_dynarray_fini(&binary);
   ralloc_free(mem);
}

TEST(AGX3PixelTests, EmptyExecutionSkipsShortTestingBlocks)
{
   for (auto encoding : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      for (unsigned mode : {0u, 2u}) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         key.dev.encoding = encoding;
         key.dev.chip = encoding == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G17P : AGX_CHIP_G17S;
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         agx_block *entry = list_first_entry(&b->shader->blocks, agx_block, link);
         agx_block *body = agx_test_block(b->shader);
         agx_block *end = agx_test_block(b->shader);
         agx_if_icmp(b, agx_register(0, AGX_SIZE_16), agx_immediate(0),
                     1, AGX_ICOND_UEQ, true, end);
         agx_builder middle = agx_init_builder(b->shader, agx_after_block(body));
         agx_sample_mask_agx3(&middle, agx_register(0, AGX_SIZE_16),
                              agx_register(2, AGX_SIZE_32), mode);
         agx_builder last = agx_init_builder(b->shader, agx_after_block(end));
         agx_stop(&last);
         agx_opt_jmp_none(b->shader);
         agx_instr *jump = agx_last_instr(entry);
         /* Every AGX3 encoding: M5 (AGX3C) stops its 3D stage on an
          * empty-EXEC testing update just as G17P does. */
         bool required = mode == 2;
         EXPECT_EQ(jump->op == AGX_OPCODE_JMP_EXEC_NONE, required);
         if (required) {
            EXPECT_EQ(jump->target, end);
         }
         ralloc_free(mem);
      }
   }
}

TEST(AGX3PixelTests, EmptyExecutionSkipsShortTestingElse)
{
   for (auto encoding : {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = encoding;
      key.dev.chip = encoding == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G17P : AGX_CHIP_G17S;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_block *body = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_instr *else_ = agx_else_fcmp(b, agx_zero(), agx_zero(), 1,
                                     AGX_FCOND_EQ, false, body);
      agx_sample_mask_agx3(b, agx_register(0, AGX_SIZE_16),
                           agx_register(2, AGX_SIZE_32), 2);
      agx_pop_exec(b, 1);
      agx_opt_jmp_none(b->shader);
      agx_instr *jump = list_entry(else_->link.next, agx_instr, link);
      EXPECT_EQ(jump->op, AGX_OPCODE_JMP_EXEC_NONE_AFTER);
      EXPECT_EQ(jump->target, body);
      ralloc_free(mem);
   }
}

TEST(AGX3PixelTests, EmptyExecutionSkipsShortAluArmOnAgx3)
{
   const struct {
      enum agx_isa_encoding encoding;
      enum agx_chip chip;
      bool emit_agx3d;
      mesa_shader_stage stage;
      bool uniform_cond;
      bool expect_jump;
   } cases[] = {
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false, MESA_SHADER_FRAGMENT, false, false},
      {AGX_ISA_ENCODING_AGX2, AGX_CHIP_G13G, false, MESA_SHADER_COMPUTE, true, false},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G15G, false, MESA_SHADER_FRAGMENT, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, MESA_SHADER_FRAGMENT, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G16G, false, MESA_SHADER_COMPUTE, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, MESA_SHADER_FRAGMENT, false, true},
      {AGX_ISA_ENCODING_AGX3B, AGX_CHIP_G17P, false, MESA_SHADER_COMPUTE, false, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, MESA_SHADER_FRAGMENT, false, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, MESA_SHADER_COMPUTE, false, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17S, false, MESA_SHADER_COMPUTE, true, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17G, true, MESA_SHADER_FRAGMENT, false, true},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17G, true, MESA_SHADER_COMPUTE, false, false},
      {AGX_ISA_ENCODING_AGX3C, AGX_CHIP_G17G, true, MESA_SHADER_COMPUTE, true, true},
   };

   for (const auto &c : cases) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = c.encoding;
      key.dev.chip = c.chip;
      key.dev.emit_agx3d = c.emit_agx3d;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = c.stage;
      agx_block *entry = list_first_entry(&b->shader->blocks, agx_block, link);
      agx_block *body = agx_test_block(b->shader);
      agx_block *end = agx_test_block(b->shader);
      agx_instr *if_ = agx_if_icmp(b, agx_register(0, AGX_SIZE_16),
                                   agx_immediate(0), 1, AGX_ICOND_UEQ, true,
                                   end);
      if_->uniform_cond = c.uniform_cond;
      agx_builder middle = agx_init_builder(b->shader, agx_after_block(body));
      for (unsigned i = 0; i < 12; ++i)
         agx_iadd_to(&middle, agx_register(2, AGX_SIZE_32),
                     agx_register(2, AGX_SIZE_32), agx_immediate(1), 0);
      agx_builder last = agx_init_builder(b->shader, agx_after_block(end));
      agx_stop(&last);
      agx_opt_jmp_none(b->shader);
      agx_instr *jump = agx_last_instr(entry);
      EXPECT_EQ(jump->op == AGX_OPCODE_JMP_EXEC_NONE, c.expect_jump);
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, M5NativeMultiplyAndFmaUniformWitnesses)
{
   const struct {
      agx3_uniform_float_op op; uint16_t dest; bool sat, cache; uint8_t wait;
      agx3_uniform_float_src src[3]; uint8_t length; uint8_t expected[16];
   } cases[] = {
      {AGX3_UNIFORM_FMA, 14, false, true, 2, {{AGX3_FLOAT_REGISTER, 20, false, false, true, false},{AGX3_FLOAT_UNIFORM, 22, false, true, false, false},{AGX3_FLOAT_REGISTER, 12, false, false, false, true}}, 8, {0x79,0x95,0x26,0x17,0x81,0x0c,0x02,0x4a}},
      {AGX3_UNIFORM_FMA, 10, false, true, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, true, false},{AGX3_FLOAT_UNIFORM, 20, false, true, false, false},{AGX3_FLOAT_REGISTER, 10, false, false, false, true}}, 8, {0x59,0x93,0x26,0x15,0x81,0x0a,0x02,0x0a}},
      {AGX3_UNIFORM_FMUL, 18, true, true, 0, {{AGX3_FLOAT_UNIFORM, 28, false, false, false, false},{AGX3_FLOAT_REGISTER, 18, false, false, false, true},{}}, 8, {0x99,0x1d,0x35,0x13,0x81,0x00,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, 10, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, false, true},{AGX3_FLOAT_UNIFORM, 36, false, false, false, false},{}}, 6, {0x59,0x01,0x2d,0x25,0x00,0x02}},
      {AGX3_UNIFORM_FMA, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, false, true},{AGX3_FLOAT_UNIFORM, 38, false, false, false, false},{AGX3_FLOAT_REGISTER, 10, false, false, false, true}}, 6, {0x19,0x03,0x2e,0x27,0xa0,0x0a}},
      {AGX3_UNIFORM_FMA, 4, false, true, 0, {{AGX3_FLOAT_REGISTER, 4, false, false, false, true},{AGX3_FLOAT_UNIFORM, 34, false, false, false, false},{AGX3_FLOAT_REGISTER, 2, false, false, false, true}}, 6, {0x29,0x05,0x2e,0x23,0xa0,0x02}},
      {AGX3_UNIFORM_FMUL, 10, false, true, 0, {{AGX3_FLOAT_REGISTER, 10, false, false, false, true},{AGX3_FLOAT_UNIFORM, 22, false, false, false, false},{}}, 6, {0x59,0x0b,0x2d,0x17,0x00,0x02}},
      {AGX3_UNIFORM_FMA, 4, false, true, 0, {{AGX3_FLOAT_REGISTER, 4, false, false, false, true},{AGX3_FLOAT_UNIFORM, 22, false, false, false, false},{AGX3_FLOAT_REGISTER, 6, false, false, false, true}}, 6, {0x29,0x05,0x2e,0x17,0xa0,0x06}},
      {AGX3_UNIFORM_FMUL, 0, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, false, true},{AGX3_FLOAT_UNIFORM, 150, false, false, false, false},{}}, 6, {0x09,0x01,0x3d,0x17,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, false, true},{AGX3_FLOAT_UNIFORM, 158, false, false, false, false},{}}, 6, {0x19,0x03,0x3d,0x1f,0x00,0x02}},
   };
   for (const auto &c : cases) {
      uint8_t bytes[16], length = 0;
      ASSERT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C, c.op,
                  c.dest, c.src, c.sat, c.cache, c.wait, bytes, &length));
      ASSERT_EQ(length, c.length);
      EXPECT_EQ(std::memcmp(bytes, c.expected, length), 0);
   }
}

/* Native G17G Minecraft 26.3 terrain, entity, cloud and
 * sky pipelines: every distinct f32 ADD/MUL/FMA with a uniform operand or a
 * uniform-file result in their mains and constant programs whose fields the
 * encoder names, re-encoded from the decoded operands; plus the R*R+U FMAs of
 * the agx3-diff-corpus native G17G r_heavy_loop fragment. */
TEST(AGX3UniformALU, M5NativeUniformOperandAndResultShapes)
{
   const struct {
      agx3_uniform_float_op op; bool uniform_dest; uint16_t dest;
      bool sat, cache; uint8_t wait; agx3_uniform_float_src src[3];
      uint8_t length; uint8_t expected[16];
   } cases[] = {
      {AGX3_UNIFORM_FMA, false, 8, false, true, 0, {{AGX3_FLOAT_REGISTER, 6, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 4, false, true, false, false, false}, {AGX3_FLOAT_IMMEDIATE, 48, false, false, false, false, false}}, 8, {0x49,0x87,0x26,0x05,0x21,0xb0,0x02,0x0a}},
      {AGX3_UNIFORM_FMUL, true, 32, false, false, 0, {{AGX3_FLOAT_IMMEDIATE, 8, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 8, false, false, true, false, false}, {}}, 6, {0x09,0x89,0x45,0x89,0xc0,0x00}},
      {AGX3_UNIFORM_FMUL, true, 36, false, false, 0, {{AGX3_FLOAT_IMMEDIATE, 24, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 8, false, false, false, true, false}, {}}, 6, {0x29,0x99,0x55,0x09,0xc0,0x00}},
      {AGX3_UNIFORM_FMUL, true, 34, false, false, 0, {{AGX3_FLOAT_IMMEDIATE, 24, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 10, false, false, true, false, false}, {}}, 6, {0x19,0x99,0x45,0x8b,0xc0,0x00}},
      {AGX3_UNIFORM_FMUL, true, 38, false, false, 0, {{AGX3_FLOAT_IMMEDIATE, 8, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 10, false, false, false, true, false}, {}}, 6, {0x39,0x89,0x55,0x0b,0xc0,0x00}},
      {AGX3_UNIFORM_FMUL, false, 12, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 30, false, false, false, false, false}, {}}, 6, {0x69,0x0d,0x2d,0x1f,0x00,0x02}},
      {AGX3_UNIFORM_FADD, false, 18, false, true, 0, {{AGX3_FLOAT_UNIFORM, 32, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {}}, 6, {0x99,0x21,0x24,0x83,0x80,0x00}},
      {AGX3_UNIFORM_FADD, false, 14, false, true, 0, {{AGX3_FLOAT_UNIFORM, 34, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {}}, 6, {0x79,0x23,0x24,0x81,0x80,0x00}},
      {AGX3_UNIFORM_FADD, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 32, false, true, false, false, false}, {}}, 6, {0x99,0x83,0x24,0x21,0x00,0x0a}},
      {AGX3_UNIFORM_FADD, false, 14, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 34, false, true, false, false, false}, {}}, 6, {0x79,0x81,0x24,0x23,0x00,0x0a}},
      {AGX3_UNIFORM_FADD, false, 18, false, true, 0, {{AGX3_FLOAT_UNIFORM, 36, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {}}, 6, {0x99,0x25,0x24,0x83,0x80,0x00}},
      {AGX3_UNIFORM_FADD, false, 14, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 38, false, true, false, false, false}, {}}, 6, {0x79,0x81,0x24,0x27,0x00,0x0a}},
      {AGX3_UNIFORM_FADD, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 36, false, true, false, false, false}, {}}, 6, {0x99,0x83,0x24,0x25,0x00,0x0a}},
      {AGX3_UNIFORM_FADD, false, 14, false, true, 0, {{AGX3_FLOAT_UNIFORM, 38, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {}}, 6, {0x79,0x27,0x24,0x81,0x80,0x00}},
      {AGX3_UNIFORM_FMUL, false, 90, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 20, false, false, false, false, false}, {}}, 6, {0xd9,0x03,0xad,0x15,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 88, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 22, false, false, false, false, false}, {}}, 6, {0xc9,0x01,0xad,0x17,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 88, false, true, 0, {{AGX3_FLOAT_REGISTER, 88, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 26, false, false, false, false, false}, {}}, 6, {0xc9,0x59,0xad,0x1b,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 90, false, true, 0, {{AGX3_FLOAT_REGISTER, 90, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 24, false, false, false, false, false}, {}}, 6, {0xd9,0x5b,0xad,0x19,0x00,0x02}},
      {AGX3_UNIFORM_FADD, false, 52, false, true, 0, {{AGX3_FLOAT_REGISTER, 62, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 28, false, true, false, false, false}, {}}, 6, {0xa9,0x3f,0x6c,0x1d,0x00,0x0a}},
      {AGX3_UNIFORM_FMUL, false, 56, true, true, 0, {{AGX3_FLOAT_REGISTER, 52, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 30, false, false, false, false, false}, {}}, 8, {0xc9,0x35,0x6d,0x1f,0x01,0x02,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 20, false, false, false, false, false}, {}}, 6, {0x99,0x83,0x25,0x15,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 16, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 22, false, false, false, false, false}, {}}, 6, {0x89,0x81,0x25,0x17,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 24, false, false, false, false, false}, {}}, 6, {0x99,0x13,0x2d,0x19,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 16, false, true, 0, {{AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 26, false, false, false, false, false}, {}}, 6, {0x89,0x11,0x2d,0x1b,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 16, false, true, 0, {{AGX3_FLOAT_UNIFORM, 62, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 14, false, false, true, false, false}, {}}, 6, {0x89,0x3f,0x25,0x8f,0x80,0x00}},
      {AGX3_UNIFORM_FADD, false, 14, false, true, 0, {{AGX3_FLOAT_REGISTER, 16, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 40, false, true, false, false, false}, {}}, 6, {0x79,0x91,0x24,0x29,0x00,0x0a}},
      {AGX3_UNIFORM_FMUL, false, 20, false, true, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 48, false, false, false, false, false}, {}}, 6, {0xa9,0x0f,0x2d,0x31,0x00,0x02}},
      {AGX3_UNIFORM_FADD, false, 14, false, true, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 44, false, true, false, false, false}, {}}, 6, {0x79,0x93,0x24,0x2d,0x00,0x0a}},
      {AGX3_UNIFORM_FMUL, false, 22, false, true, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 50, false, false, false, false, false}, {}}, 6, {0xb9,0x0f,0x2d,0x33,0x00,0x02}},
      {AGX3_UNIFORM_FMA, false, 26, false, true, 0, {{AGX3_FLOAT_UNIFORM, 56, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 12, false, true, true, false, false}, {AGX3_FLOAT_UNIFORM, 56, false, false, false, false, false}}, 8, {0xd9,0x39,0x26,0x8d,0x21,0x38,0x82,0x08}},
      {AGX3_UNIFORM_FMA, false, 20, false, true, 0, {{AGX3_FLOAT_UNIFORM, 58, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 12, false, true, true, false, false}, {AGX3_FLOAT_UNIFORM, 58, false, false, false, false, false}}, 8, {0xa9,0x3b,0x26,0x8d,0x21,0x3a,0x82,0x08}},
      {AGX3_UNIFORM_FMUL, false, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 62, false, false, false, false, false}, {}}, 6, {0x19,0x03,0x2d,0x3f,0x00,0x02}},
      /* Native G17G compile of fma(x, u, -y) in a fragment: R*U-R. */
      {AGX3_UNIFORM_FMA, false, 0, false, false, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 4, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 32, false, true, true, false, false}}, 8, {0x09,0x93,0x06,0x05,0x11,0xa0,0x02,0x02}},
      {AGX3_UNIFORM_FMA, false, 0, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 56, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}}, 6, {0x09,0x83,0x26,0x39,0xa0,0x00}},
      {AGX3_UNIFORM_FMA, false, 16, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 58, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}}, 6, {0x89,0x83,0x26,0x3b,0xa0,0x10}},
      {AGX3_UNIFORM_FMA, false, 14, false, true, 0, {{AGX3_FLOAT_UNIFORM, 60, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 12, false, true, true, false, false}, {AGX3_FLOAT_UNIFORM, 60, false, false, false, false, false}}, 8, {0x79,0x3d,0x26,0x8d,0x21,0x3c,0x82,0x08}},
      {AGX3_UNIFORM_FMA, false, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 60, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}}, 6, {0x19,0x03,0x2e,0x3d,0xa0,0x04}},
      {AGX3_UNIFORM_FADD, false, 8, false, true, 0, {{AGX3_FLOAT_REGISTER, 10, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 16, false, true, false, false, false}, {}}, 6, {0x49,0x8b,0x24,0x11,0x00,0x0a}},
      {AGX3_UNIFORM_FMUL, false, 8, false, true, 0, {{AGX3_FLOAT_REGISTER, 8, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 24, false, false, false, false, false}, {}}, 6, {0x49,0x09,0x2d,0x19,0x00,0x02}},
      {AGX3_UNIFORM_FADD, false, 10, false, true, 0, {{AGX3_FLOAT_REGISTER, 8, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 20, false, true, false, false, false}, {}}, 6, {0x59,0x89,0x24,0x15,0x00,0x0a}},
      {AGX3_UNIFORM_FMUL, false, 10, false, true, 0, {{AGX3_FLOAT_REGISTER, 10, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 26, false, false, false, false, false}, {}}, 6, {0x59,0x0b,0x2d,0x1b,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 0, false, true, 0, {{AGX3_FLOAT_UNIFORM, 36, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}, {}}, 6, {0x09,0x25,0x35,0x01,0x80,0x00}},
      {AGX3_UNIFORM_FMUL, false, 2, false, true, 0, {{AGX3_FLOAT_UNIFORM, 38, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {}}, 6, {0x19,0x27,0x35,0x03,0x80,0x00}},
      {AGX3_UNIFORM_FMUL, false, 8, false, false, 0, {{AGX3_FLOAT_REGISTER, 8, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 34, false, false, false, false, false}, {}}, 6, {0x49,0x09,0x0d,0x23,0x00,0x02}},
      {AGX3_UNIFORM_FMA, false, 0, false, true, 0, {{AGX3_FLOAT_REGISTER, 8, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 28, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}}, 6, {0x09,0x89,0x26,0x1d,0xa0,0x00}},
      {AGX3_UNIFORM_FMA, false, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 8, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 30, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 12, false, false, false, true, false}}, 6, {0x19,0x89,0x26,0x1f,0xa0,0x0c}},
      {AGX3_UNIFORM_FMUL, false, 2, false, true, 0, {{AGX3_FLOAT_UNIFORM, 40, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}, {}}, 6, {0x19,0x29,0x35,0x05,0x80,0x00}},
      {AGX3_UNIFORM_FMUL, false, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 42, false, false, false, false, false}, {}}, 6, {0x19,0x03,0x2d,0x2b,0x00,0x02}},
      {AGX3_UNIFORM_FMA, false, 4, false, true, 0, {{AGX3_FLOAT_REGISTER, 8, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 32, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}}, 6, {0x29,0x09,0x2e,0x21,0xa0,0x04}},
      {AGX3_UNIFORM_FADD, false, 14, false, true, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 40, false, true, false, false, false}, {}}, 6, {0x79,0x93,0x24,0x29,0x00,0x0a}},
      {AGX3_UNIFORM_FMUL, false, 14, false, true, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 48, false, false, false, false, false}, {}}, 6, {0x79,0x0f,0x2d,0x31,0x00,0x02}},
      {AGX3_UNIFORM_FADD, false, 16, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 44, false, true, false, false, false}, {}}, 6, {0x89,0x8d,0x24,0x2d,0x00,0x0a}},
      {AGX3_UNIFORM_FMUL, false, 16, false, true, 0, {{AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 50, false, false, false, false, false}, {}}, 6, {0x89,0x11,0x2d,0x33,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 12, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 62, false, false, false, false, false}, {}}, 6, {0x69,0x0d,0x2d,0x3f,0x00,0x02}},
      {AGX3_UNIFORM_FMA, false, 24, false, true, 0, {{AGX3_FLOAT_UNIFORM, 56, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 2, false, true, true, false, false}, {AGX3_FLOAT_UNIFORM, 56, false, false, false, false, false}}, 8, {0xc9,0x39,0x26,0x83,0x21,0x38,0x82,0x08}},
      {AGX3_UNIFORM_FMA, false, 22, false, true, 0, {{AGX3_FLOAT_UNIFORM, 58, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 2, false, true, true, false, false}, {AGX3_FLOAT_UNIFORM, 58, false, false, false, false, false}}, 8, {0xb9,0x3b,0x26,0x83,0x21,0x3a,0x82,0x08}},
      {AGX3_UNIFORM_FMA, false, 0, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 56, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}}, 6, {0x09,0x8d,0x26,0x39,0xa0,0x10}},
      {AGX3_UNIFORM_FMA, false, 14, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 58, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 14, false, false, false, true, false}}, 6, {0x79,0x8d,0x26,0x3b,0xa0,0x0e}},
      {AGX3_UNIFORM_FMA, false, 18, false, true, 0, {{AGX3_FLOAT_UNIFORM, 60, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 2, false, true, true, false, false}, {AGX3_FLOAT_UNIFORM, 60, false, false, false, false, false}}, 8, {0x99,0x3d,0x26,0x83,0x21,0x3c,0x82,0x08}},
      {AGX3_UNIFORM_FMUL, false, 10, false, true, 0, {{AGX3_FLOAT_UNIFORM, 62, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 6, false, false, true, false, false}, {}}, 6, {0x59,0x3f,0x25,0x87,0x80,0x00}},
      {AGX3_UNIFORM_FMA, false, 4, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 60, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}}, 6, {0x29,0x0d,0x2e,0x3d,0xa0,0x04}},
      {AGX3_UNIFORM_FADD, false, 4, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 20, false, true, false, false, false}, {}}, 6, {0x29,0x81,0x24,0x15,0x00,0x0a}},
      {AGX3_UNIFORM_FMUL, false, 6, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 8, false, false, false, false, false}, {}}, 6, {0x39,0x83,0x25,0x09,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 18, false, false, false, false, false}, {}}, 6, {0x19,0x01,0x2d,0x13,0x00,0x02}},
      {AGX3_UNIFORM_FMA, false, 0, false, true, 0, {{AGX3_FLOAT_UNIFORM, 24, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 2, false, true, true, false, false}, {AGX3_FLOAT_UNIFORM, 24, false, false, false, false, false}}, 8, {0x09,0x19,0x26,0x83,0x21,0x18,0x82,0x08}},
      {AGX3_UNIFORM_FMA, false, 4, false, true, 0, {{AGX3_FLOAT_UNIFORM, 26, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 2, false, true, true, false, false}, {AGX3_FLOAT_UNIFORM, 26, false, false, false, false, false}}, 8, {0x29,0x1b,0x26,0x83,0x21,0x1a,0x82,0x08}},
      {AGX3_UNIFORM_FMA, false, 0, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 12, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}}, 6, {0x09,0x83,0x26,0x0d,0xa0,0x00}},
      {AGX3_UNIFORM_FMA, false, 4, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 14, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}}, 6, {0x29,0x83,0x26,0x0f,0xa0,0x04}},
      {AGX3_UNIFORM_FMA, false, 4, false, true, 0, {{AGX3_FLOAT_UNIFORM, 28, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 2, false, true, true, false, false}, {AGX3_FLOAT_UNIFORM, 28, false, false, false, false, false}}, 8, {0x29,0x1d,0x26,0x83,0x21,0x1c,0x82,0x08}},
      {AGX3_UNIFORM_FMA, false, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 16, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}}, 6, {0x19,0x03,0x2e,0x11,0xa0,0x04}},
      {AGX3_UNIFORM_FMA, true, 24, false, false, 8, {{AGX3_FLOAT_REGISTER, 64, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 68, false, false, false, true, false}}, 8, {0xc9,0xc1,0x06,0x81,0x81,0x44,0x42,0x80}},
      {AGX3_UNIFORM_FMA, true, 26, false, false, 0, {{AGX3_FLOAT_REGISTER, 64, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 66, false, false, false, true, false}}, 8, {0xd9,0xc1,0x06,0x83,0x81,0x42,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 28, false, false, 0, {{AGX3_FLOAT_REGISTER, 64, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 48, false, false, false, true, false}}, 8, {0xe9,0xc1,0x06,0x05,0x81,0x30,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 30, false, false, 0, {{AGX3_FLOAT_REGISTER, 64, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 6, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 62, false, false, false, true, false}}, 8, {0xf9,0x41,0x0e,0x07,0x81,0x3e,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 32, false, false, 0, {{AGX3_FLOAT_REGISTER, 56, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 64, false, false, false, true, false}}, 8, {0x09,0xb9,0x46,0x81,0x81,0x40,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 34, false, false, 0, {{AGX3_FLOAT_REGISTER, 56, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 58, false, false, false, true, false}}, 8, {0x19,0xb9,0x46,0x83,0x81,0x3a,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 36, false, false, 0, {{AGX3_FLOAT_REGISTER, 56, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 48, false, false, false, true, false}}, 8, {0x29,0xb9,0x46,0x05,0x81,0x30,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 38, false, false, 0, {{AGX3_FLOAT_REGISTER, 56, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 6, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 52, false, false, false, true, false}}, 8, {0x39,0x39,0x4e,0x07,0x81,0x34,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 40, false, false, 0, {{AGX3_FLOAT_REGISTER, 46, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 50, false, false, false, true, false}}, 8, {0x49,0xaf,0x46,0x81,0x81,0x32,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 42, false, false, 0, {{AGX3_FLOAT_REGISTER, 46, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 48, false, false, false, true, false}}, 8, {0x59,0xaf,0x46,0x83,0x81,0x30,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 44, false, false, 0, {{AGX3_FLOAT_REGISTER, 46, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 42, false, false, false, true, false}}, 8, {0x69,0xaf,0x46,0x05,0x81,0x2a,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 46, false, false, 0, {{AGX3_FLOAT_REGISTER, 46, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 6, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 44, false, false, false, true, false}}, 8, {0x79,0x2f,0x4e,0x07,0x81,0x2c,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 48, false, false, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 40, false, false, false, true, false}}, 8, {0x89,0x8f,0x56,0x01,0x81,0x28,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 50, false, false, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}}, 8, {0x99,0x8f,0x56,0x03,0x81,0x10,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 52, false, false, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}}, 8, {0xa9,0x8f,0x56,0x05,0x81,0x00,0x42,0x00}},
      {AGX3_UNIFORM_FMA, false, 4, false, true, 0, {{AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 70, false, false, false, false, true}, {AGX3_FLOAT_IMMEDIATE, 2, false, false, false, false, false}}, 8, {0x29,0x05,0x2e,0x46,0x21,0x82,0x02,0x02}},
      {AGX3_UNIFORM_FMA, false, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 70, false, false, false, false, true}, {AGX3_FLOAT_IMMEDIATE, 2, false, false, false, false, false}}, 8, {0x19,0x03,0x2e,0x46,0x21,0x82,0x02,0x02}},
      {AGX3_UNIFORM_FMA, false, 40, false, true, 0, {{AGX3_FLOAT_UNIFORM, 24, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 48, false, false, false, false, false}}, 8, {0x49,0x19,0x66,0x91,0x21,0x30,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 22, false, true, 0, {{AGX3_FLOAT_UNIFORM, 26, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 50, false, false, false, false, false}}, 8, {0xb9,0x1b,0x26,0x91,0x21,0x32,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 40, false, true, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 32, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 40, false, false, false, true, false}}, 6, {0x49,0x93,0x66,0x21,0xa0,0x28}},
      {AGX3_UNIFORM_FMA, false, 22, false, true, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 34, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 22, false, false, false, true, false}}, 6, {0xb9,0x93,0x26,0x23,0xa0,0x16}},
      {AGX3_UNIFORM_FMA, false, 40, false, true, 0, {{AGX3_FLOAT_UNIFORM, 28, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 52, false, false, false, false, false}}, 8, {0x49,0x1d,0x66,0x91,0x21,0x34,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 46, false, true, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 36, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 40, false, false, false, true, false}}, 6, {0x79,0x93,0x66,0x25,0xa0,0x28}},
      {AGX3_UNIFORM_FMA, false, 16, false, true, 0, {{AGX3_FLOAT_UNIFORM, 30, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 54, false, false, false, false, false}}, 8, {0x89,0x1f,0x36,0x11,0x21,0x36,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 16, false, true, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 38, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}}, 6, {0x89,0x93,0x26,0x27,0xa0,0x10}},
      {AGX3_UNIFORM_FMUL, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 36, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 64, false, false, false, false, false}, {}}, 6, {0x99,0xa5,0x25,0x41,0x00,0x02}},
      {AGX3_UNIFORM_FMUL, false, 22, false, true, 0, {{AGX3_FLOAT_REGISTER, 36, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 56, false, false, false, false, false}, {}}, 6, {0xb9,0x25,0x2d,0x39,0x00,0x02}},
      {AGX3_UNIFORM_FMA, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 38, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 66, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 18, false, false, false, true, false}}, 6, {0x99,0xa7,0x26,0x43,0xa0,0x12}},
      {AGX3_UNIFORM_FMA, false, 22, false, true, 0, {{AGX3_FLOAT_REGISTER, 38, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 58, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 22, false, false, false, true, false}}, 6, {0xb9,0x27,0x2e,0x3b,0xa0,0x16}},
      {AGX3_UNIFORM_FMA, false, 22, false, true, 0, {{AGX3_FLOAT_REGISTER, 20, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 60, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 22, false, false, false, true, false}}, 6, {0xb9,0x95,0x26,0x3d,0xa0,0x16}},
      {AGX3_UNIFORM_FMA, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 20, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 68, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 18, false, false, false, true, false}}, 6, {0x99,0x15,0x2e,0x45,0xa0,0x12}},
      {AGX3_UNIFORM_FMA, false, 20, false, true, 0, {{AGX3_FLOAT_REGISTER, 20, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 74, false, false, false, false, false}, {AGX3_FLOAT_UNIFORM, 72, false, false, false, false, false}}, 8, {0xa9,0x15,0x2e,0x4b,0x21,0x48,0x02,0x02}},
      {AGX3_UNIFORM_FMA, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 18, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 74, false, false, false, false, false}, {AGX3_FLOAT_UNIFORM, 72, false, false, false, false, false}}, 8, {0x99,0x13,0x2e,0x4b,0x21,0x48,0x02,0x02}},
      {AGX3_UNIFORM_FMA, true, 20, false, false, 8, {{AGX3_FLOAT_REGISTER, 64, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 68, false, false, false, true, false}}, 8, {0xa9,0xc1,0x06,0x01,0x81,0x44,0x42,0x80}},
      {AGX3_UNIFORM_FMA, true, 22, false, false, 0, {{AGX3_FLOAT_REGISTER, 64, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 66, false, false, false, true, false}}, 8, {0xb9,0xc1,0x06,0x83,0x81,0x42,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 24, false, false, 0, {{AGX3_FLOAT_REGISTER, 64, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 48, false, false, false, true, false}}, 8, {0xc9,0xc1,0x06,0x05,0x81,0x30,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 26, false, false, 0, {{AGX3_FLOAT_REGISTER, 64, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 6, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 62, false, false, false, true, false}}, 8, {0xd9,0x41,0x0e,0x07,0x81,0x3e,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 28, false, false, 0, {{AGX3_FLOAT_REGISTER, 56, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 64, false, false, false, true, false}}, 8, {0xe9,0xb9,0x06,0x01,0x81,0x40,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 30, false, false, 0, {{AGX3_FLOAT_REGISTER, 56, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 58, false, false, false, true, false}}, 8, {0xf9,0xb9,0x06,0x83,0x81,0x3a,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 32, false, false, 0, {{AGX3_FLOAT_REGISTER, 56, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 48, false, false, false, true, false}}, 8, {0x09,0xb9,0x46,0x05,0x81,0x30,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 34, false, false, 0, {{AGX3_FLOAT_REGISTER, 56, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 6, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 52, false, false, false, true, false}}, 8, {0x19,0x39,0x4e,0x07,0x81,0x34,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 36, false, false, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 46, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 50, false, false, false, true, false}}, 8, {0x29,0x01,0x46,0xaf,0x81,0x32,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 38, false, false, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 46, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 48, false, false, false, true, false}}, 8, {0x39,0x83,0x46,0xaf,0x81,0x30,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 40, false, false, 0, {{AGX3_FLOAT_REGISTER, 4, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 46, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 42, false, false, false, true, false}}, 8, {0x49,0x05,0x46,0xaf,0x81,0x2a,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 42, false, false, 0, {{AGX3_FLOAT_REGISTER, 6, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 46, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 44, false, false, false, true, false}}, 8, {0x59,0x07,0x56,0x2f,0x81,0x2c,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 44, false, false, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 34, false, false, false, true, false}}, 8, {0x69,0x8f,0x56,0x01,0x81,0x22,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 46, false, false, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}}, 8, {0x79,0x8f,0x56,0x03,0x81,0x10,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 48, false, false, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 18, false, false, false, true, false}}, 8, {0x89,0x8f,0x56,0x05,0x81,0x12,0x42,0x00}},
      {AGX3_UNIFORM_FMA, false, 16, false, true, 0, {{AGX3_FLOAT_UNIFORM, 74, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 18, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 66, false, false, false, false, false}}, 8, {0x89,0x4b,0x36,0x13,0x21,0x42,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 12, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 72, false, false, false, false, false}, {AGX3_FLOAT_UNIFORM, 64, false, false, false, false, false}}, 8, {0x69,0x0d,0x2e,0x49,0x21,0x40,0x02,0x02}},
      {AGX3_UNIFORM_FMA, false, 10, false, true, 0, {{AGX3_FLOAT_REGISTER, 10, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 76, false, false, false, false, false}, {AGX3_FLOAT_UNIFORM, 68, false, false, false, false, false}}, 8, {0x59,0x0b,0x2e,0x4d,0x21,0x44,0x02,0x02}},
      {AGX3_UNIFORM_FMA, false, 20, false, true, 0, {{AGX3_FLOAT_UNIFORM, 28, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 44, false, false, false, false, false}}, 8, {0xa9,0x1d,0x26,0x91,0x21,0x2c,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 14, false, true, 0, {{AGX3_FLOAT_UNIFORM, 30, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 46, false, false, false, false, false}}, 8, {0x79,0x1f,0x26,0x91,0x21,0x2e,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 36, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 20, false, false, false, true, false}}, 6, {0x99,0x8d,0x26,0x25,0xa0,0x14}},
      {AGX3_UNIFORM_FMA, false, 14, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 38, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 14, false, false, false, true, false}}, 6, {0x79,0x8d,0x26,0x27,0xa0,0x0e}},
      {AGX3_UNIFORM_FMA, false, 14, false, true, 0, {{AGX3_FLOAT_UNIFORM, 32, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 48, false, false, false, false, false}}, 8, {0x79,0x21,0x26,0x91,0x21,0x30,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 16, false, true, 0, {{AGX3_FLOAT_UNIFORM, 34, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 50, false, false, false, false, false}}, 8, {0x89,0x23,0x36,0x11,0x21,0x32,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 14, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 40, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 14, false, false, false, true, false}}, 6, {0x79,0x8d,0x26,0x29,0xa0,0x0e}},
      {AGX3_UNIFORM_FMA, false, 12, false, true, 0, {{AGX3_FLOAT_REGISTER, 12, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 42, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}}, 6, {0x69,0x0d,0x2e,0x2b,0xa0,0x10}},
      {AGX3_UNIFORM_FMA, true, 40, false, false, 0, {{AGX3_FLOAT_REGISTER, 46, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 50, false, false, false, true, false}}, 8, {0x49,0xaf,0x46,0x01,0x81,0x32,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 48, false, false, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 34, false, false, false, true, false}}, 8, {0x89,0x8f,0x56,0x01,0x81,0x22,0x42,0x00}},
      {AGX3_UNIFORM_FMA, true, 52, false, false, 0, {{AGX3_FLOAT_REGISTER, 14, false, false, true, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 18, false, false, false, true, false}}, 8, {0xa9,0x8f,0x56,0x05,0x81,0x12,0x42,0x00}},
      {AGX3_UNIFORM_FMA, false, 0, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 70, false, false, false, false, true}, {AGX3_FLOAT_IMMEDIATE, 2, false, false, false, false, false}}, 8, {0x09,0x01,0x2e,0x46,0x21,0x82,0x02,0x02}},
      {AGX3_UNIFORM_FADD, false, 18, false, true, 0, {{AGX3_FLOAT_REGISTER, 16, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 64, false, false, false, false, false}, {}}, 6, {0x99,0x11,0x2c,0x41,0x00,0x02}},
      {AGX3_UNIFORM_FADD, false, 0, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 66, false, false, false, false, false}, {}}, 6, {0x09,0x01,0x2c,0x43,0x00,0x02}},
      {AGX3_UNIFORM_FMA, false, 20, false, true, 0, {{AGX3_FLOAT_UNIFORM, 24, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 48, false, false, false, false, false}}, 8, {0xa9,0x19,0x26,0x93,0x21,0x30,0x82,0x00}},
      {AGX3_UNIFORM_FADD, false, 16, false, true, 0, {{AGX3_FLOAT_REGISTER, 22, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 68, false, false, false, false, false}, {}}, 6, {0x89,0x17,0x2c,0x45,0x00,0x02}},
      {AGX3_UNIFORM_FMA, false, 32, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 32, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 20, false, false, false, true, false}}, 6, {0x09,0x81,0x66,0x21,0xa0,0x14}},
      {AGX3_UNIFORM_FMA, false, 20, false, true, 0, {{AGX3_FLOAT_UNIFORM, 28, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 52, false, false, false, false, false}}, 8, {0xa9,0x1d,0x26,0x93,0x21,0x34,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 20, false, false, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 36, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 20, false, false, false, true, false}}, 6, {0xa9,0x81,0x06,0x25,0xa0,0x14}},
      {AGX3_UNIFORM_FMA, false, 4, false, true, 0, {{AGX3_FLOAT_UNIFORM, 26, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 18, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 50, false, false, false, false, false}}, 8, {0x29,0x1b,0x26,0x93,0x21,0x32,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 12, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 34, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}}, 6, {0x69,0x81,0x26,0x23,0xa0,0x04}},
      {AGX3_UNIFORM_FMA, false, 14, false, true, 0, {{AGX3_FLOAT_UNIFORM, 30, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 18, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 54, false, false, false, false, false}}, 8, {0x79,0x1f,0x36,0x13,0x21,0x36,0x82,0x00}},
      {AGX3_UNIFORM_FMA, false, 12, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, false, false, false}, {AGX3_FLOAT_UNIFORM, 38, false, false, false, false, false}, {AGX3_FLOAT_REGISTER, 14, false, false, false, true, false}}, 6, {0x69,0x01,0x26,0x27,0xa0,0x0e}},

      /* agx3-diff-corpus native G17G r_heavy_loop fragment: R*R+U. */
      {AGX3_UNIFORM_FMA, false, 2, false, true, 0, {{AGX3_FLOAT_REGISTER, 2, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 4, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 6, false, false, false, false, false}}, 8, {0x19,0x03,0x2e,0x85,0x21,0x06,0x02,0x00}},
      {AGX3_UNIFORM_FMA, false, 4, false, true, 0, {{AGX3_FLOAT_REGISTER, 4, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 0, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 6, false, false, false, false, false}}, 8, {0x29,0x05,0x2e,0x81,0x21,0x06,0x02,0x00}},
      {AGX3_UNIFORM_FMA, false, 0, false, true, 0, {{AGX3_FLOAT_REGISTER, 0, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 10, false, false, true, false, false}, {AGX3_FLOAT_UNIFORM, 6, false, false, false, false, false}}, 8, {0x09,0x01,0x2e,0x8b,0x21,0x06,0x02,0x00}},
      {AGX3_UNIFORM_FMA, false, 10, false, true, 0, {{AGX3_FLOAT_REGISTER, 10, false, false, false, true, false}, {AGX3_FLOAT_REGISTER, 12, false, false, false, true, false}, {AGX3_FLOAT_UNIFORM, 6, false, false, false, false, false}}, 8, {0x59,0x0b,0x3e,0x0d,0x21,0x06,0x02,0x00}},
   };
   unsigned failed = 0;
   for (const auto &c : cases) {
      uint8_t bytes[16] = {0}, length = 0;
      const bool ok = c.uniform_dest
         ? agx3_uniform_float_store_encode(AGX_ISA_ENCODING_AGX3C, c.op,
                                           c.dest, c.src, c.wait, bytes,
                                           &length)
         : agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C, c.op, c.dest,
                                     c.src, c.sat, c.cache, c.wait, bytes,
                                     &length);
      if (!ok || length != c.length || std::memcmp(bytes, c.expected, length)) {
         ++failed;
         fprintf(stderr, "mismatch op=%u ud=%u dest=%u ok=%u len=%u/%u got=",
                 (unsigned)c.op, c.uniform_dest, c.dest, ok, length, c.length);
         for (unsigned i = 0; i < length; ++i)
            fprintf(stderr, "%02x", bytes[i]);
         fprintf(stderr, " want=");
         for (unsigned i = 0; i < c.length; ++i)
            fprintf(stderr, "%02x", c.expected[i]);
         fprintf(stderr, "\n");
      }
   }
   EXPECT_EQ(failed, 0u);
}

/* The same native M5 vertex mains write their outputs' final FMUL/FMA
 * straight into the staging file (f9=5) that UVSW reads. Every distinct
 * staged R*R MUL, U*R+R FMA and R*R+R FMA whose fields the encoder names,
 * with sources in agx3_stage_vertex_alu order (src[0] is the second
 * hardware operand, the uniform of U*R+R). */
TEST(AGX3UniformALU, M5NativeStagedVertexOutputALU)
{
   const struct {
      bool fma; uint16_t dest; uint8_t slot; uint16_t src[3]; bool uniform0;
      bool live[3], discard[3]; uint8_t wait; uint8_t length;
      uint8_t expected[16];
   } cases[] = {
      {true, 8, 1, {40, 20, 40}, true, {false, true, false}, {false, false, true}, 0, 8, {0x49,0x95,0x26,0x29,0x81,0x28,0x42,0x02}},
      {true, 10, 2, {42, 20, 22}, true, {false, true, false}, {false, false, true}, 0, 10, {0x59,0x95,0x26,0x2b,0x82,0x16,0x42,0x02,0x00,0x04}},
      {true, 12, 2, {44, 20, 46}, true, {false, true, false}, {false, false, true}, 0, 10, {0x69,0x95,0x26,0x2d,0x82,0x2e,0x42,0x02,0x00,0x04}},
      {true, 14, 2, {46, 20, 16}, true, {false, true, false}, {false, false, true}, 0, 10, {0x79,0x95,0x26,0x2f,0x82,0x10,0x42,0x02,0x00,0x04}},
      {false, 16, 8, {40, 38, 0}, false, {false, false, false}, {true, true, false}, 0, 14, {0xa1,0x02,0x05,0x30,0x22,0x70,0xa0,0x02,0x1c,0x0a,0x20,0x00,0x02,0x10}},
      {false, 18, 8, {32, 36, 0}, false, {true, true, false}, {false, false, false}, 0, 14, {0xb1,0x80,0x05,0x30,0x22,0x70,0xa0,0x02,0x18,0x08,0x10,0x00,0x02,0x10}},
      {false, 20, 8, {34, 36, 0}, false, {true, true, false}, {false, false, false}, 0, 14, {0xa1,0x80,0x05,0x30,0x22,0x70,0xa0,0x0a,0x98,0x08,0x10,0x00,0x02,0x10}},
      {false, 22, 6, {32, 18, 0}, false, {false, true, false}, {true, false, false}, 0, 8, {0xb9,0x93,0x35,0x21,0x41,0x00,0x00,0x14}},
      {false, 24, 6, {34, 18, 0}, false, {false, true, false}, {true, false, false}, 0, 8, {0xc9,0x93,0x35,0x23,0x41,0x00,0x00,0x14}},
      {false, 26, 6, {28, 36, 0}, false, {true, false, false}, {false, true, false}, 0, 8, {0xd9,0x25,0x2d,0x9d,0x41,0x00,0x00,0x14}},
      {false, 28, 3, {28, 18, 0}, false, {false, false, false}, {true, true, false}, 0, 8, {0xe9,0x13,0x3d,0x1d,0x41,0x00,0x00,0x08}},
      {false, 0, 2, {14, 18, 0}, false, {false, false, false}, {true, true, false}, 0, 8, {0x09,0x13,0x3d,0x0f,0x41,0x00,0x00,0x04}},
      {true, 2, 3, {20, 10, 18}, true, {false, true, false}, {false, false, true}, 0, 10, {0x19,0x8b,0x26,0x15,0x82,0x12,0x42,0x02,0x00,0x08}},
      {true, 4, 4, {22, 10, 14}, true, {false, true, false}, {false, false, true}, 0, 10, {0x29,0x8b,0x26,0x17,0x82,0x0e,0x42,0x02,0x00,0x0c}},
      {true, 6, 5, {24, 10, 14}, true, {false, true, false}, {false, false, true}, 0, 10, {0x39,0x8b,0x26,0x19,0x82,0x0e,0x42,0x02,0x00,0x10}},
      {true, 8, 6, {26, 10, 12}, true, {false, false, false}, {false, true, true}, 0, 10, {0x49,0x0b,0x2e,0x1b,0x82,0x0c,0x42,0x02,0x00,0x14}},
      {true, 4, 2, {40, 16, 32}, true, {false, true, false}, {false, false, true}, 0, 10, {0x29,0x91,0x26,0x29,0x82,0x20,0x42,0x02,0x00,0x04}},
      {false, 0, 3, {28, 8, 0}, false, {false, false, false}, {true, true, false}, 1, 8, {0x09,0x09,0x3d,0x1d,0x41,0x20,0x00,0x08}},
      {false, 2, 3, {30, 10, 0}, false, {false, false, false}, {true, true, false}, 0, 8, {0x19,0x0b,0x3d,0x1f,0x41,0x00,0x00,0x08}},
      {false, 6, 3, {2, 12, 0}, false, {false, false, false}, {true, true, false}, 0, 8, {0x39,0x0d,0x3d,0x03,0x41,0x00,0x00,0x08}},
      {false, 8, 3, {4, 14, 0}, false, {false, false, false}, {true, true, false}, 0, 8, {0x49,0x0f,0x3d,0x05,0x41,0x00,0x00,0x08}},
      {true, 10, 7, {42, 16, 12}, true, {false, true, false}, {false, false, true}, 0, 10, {0x59,0x91,0x26,0x2b,0x82,0x0c,0x42,0x02,0x00,0x18}},
      {true, 12, 8, {44, 16, 20}, true, {false, true, false}, {false, false, true}, 0, 16, {0x21,0x80,0x07,0x8a,0x20,0x07,0xa3,0x1a,0x18,0x0b,0x88,0x00,0x14,0x08,0x00,0x80}},
      {true, 14, 1, {46, 16, 12}, true, {false, false, false}, {false, true, true}, 0, 8, {0x79,0x11,0x2e,0x2f,0x81,0x0c,0x42,0x02}},
      {true, 16, 4, {4, 6, 8}, false, {false, false, false}, {true, true, true}, 0, 10, {0x89,0x07,0x3e,0x05,0x82,0x08,0x42,0x00,0x00,0x0c}},

   };
   unsigned failed = 0;
   for (const auto &c : cases) {
      uint8_t bytes[16] = {0}, length = 0;
      const bool ok = agx3_stage_vertex_alu(AGX_ISA_ENCODING_AGX3C, c.fma,
                                            c.dest, c.slot, c.src, c.uniform0,
                                            c.live, c.discard, c.wait, bytes,
                                            &length);
      if (!ok || length != c.length || std::memcmp(bytes, c.expected, length)) {
         ++failed;
         fprintf(stderr, "staged mismatch fma=%u dest=%u slot=%u ok=%u len=%u/%u got=",
                 c.fma, c.dest, c.slot, ok, length, c.length);
         for (unsigned i = 0; i < length; ++i)
            fprintf(stderr, "%02x", bytes[i]);
         fprintf(stderr, " want=");
         for (unsigned i = 0; i < c.length; ++i)
            fprintf(stderr, "%02x", c.expected[i]);
         fprintf(stderr, "\n");
      }
   }
   EXPECT_EQ(failed, 0u);
}

TEST(AGX3UniformALU, M5LoweringRetainsWitnessedFloatUniforms)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   agx_index value = agx_mov(b, agx_register(0, AGX_SIZE_32));
   agx_instr *mul = agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32),
                              value, agx_uniform(158, AGX_SIZE_32));
   agx_instr *add = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32),
                              value, agx_uniform(158, AGX_SIZE_32));
   /* U*R+U and R*U+imm (native terrain/sky witnesses) keep both uniforms. */
   agx_instr *fma = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                agx_uniform(56, AGX_SIZE_32), value,
                                agx_uniform(56, AGX_SIZE_32));
   agx_instr *fma_imm = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                    value, agx_uniform(70, AGX_SIZE_16),
                                    agx_immediate_f(1.0));
   /* Same-width absolute uniform is natively supported; a modified mixed-width
    * half uniform in an f32 op stays materialized. */
   agx_instr *add_abs = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                    value,
                                    agx_abs(agx_uniform(158, AGX_SIZE_32)));
   agx_instr *add_mixed_abs =
      agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), value,
                  agx_abs(agx_uniform(70, AGX_SIZE_16)));
   agx_lower_uniform_sources(b->shader);
   EXPECT_EQ(mul->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(add->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(fma->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(fma->src[2].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(fma_imm->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(add_abs->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(add_mixed_abs->src[1].type, AGX_INDEX_UNIFORM);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, M5SelectKeepsWitnessedUniformComparand)
{
   for (unsigned cond : {(unsigned)AGX_FCOND_GE, (unsigned)AGX_FCOND_LTN,
                         (unsigned)AGX_FCOND_EQ}) {
      for (bool zero : {true, false}) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_FRAGMENT;
         agx_index x = agx_mov(b, agx_register(0, AGX_SIZE_32));
         agx_index y = agx_mov(b, agx_register(2, AGX_SIZE_32));
         /* LTN normalizes to GE with the selected operands exchanged, so
          * its zero belongs in the other slot. */
         const bool exchanged = cond == AGX_FCOND_LTN;
         agx_index imm = agx_immediate(zero ? 0 : 1);
         agx_instr *I = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                       agx_uniform(40, AGX_SIZE_32), x,
                                       exchanged ? y : imm,
                                       exchanged ? imm : y,
                                       (enum agx_fcond)cond);
         agx_lower_uniform_sources(b->shader);
         /* GE/LE against a selected zero is the fself32 uniform-first form;
          * every other case packs as `x op' u ? ...` with the uniform as the
          * second comparand (agx3_m5_fcmpsel_gpu1_desc). Either way the
          * uniform is read in place. */
         EXPECT_EQ(I->src[0].type, AGX_INDEX_UNIFORM) << cond << " " << zero;
         ralloc_free(mem);
      }
   }
}

TEST(AGX3UniformALU, M5FloatUniformEightCompletionSlots)
{
   const agx3_uniform_float_src src[3] = {
      {AGX3_FLOAT_REGISTER, 26}, {AGX3_FLOAT_UNIFORM, 294},
      {AGX3_FLOAT_REGISTER, 40},
   };
   /* ADD has endpoints 0..3 only; a multi-producer wait takes its 12-byte
    * ep3, as Minecraft's terrain vertex shaders need. */
   for (auto op : {AGX3_UNIFORM_FADD, AGX3_UNIFORM_FMUL, AGX3_UNIFORM_FMA}) {
      std::set<std::string> unique;
      for (unsigned wait = 0; wait < 256; ++wait) {
         uint8_t bytes[16], length = 0;
         ASSERT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C, op,
                      26, src, false, true, wait, bytes, &length));
         unique.emplace(reinterpret_cast<char *>(bytes), length);
      }
      EXPECT_EQ(unique.size(), 256u);
   }
}

TEST(AGX3UniformALU, M5NativeIntegerUniformSelectWitnesses)
{
   {
      agx3_isel_desc d = {};
      d.dest = 6;
      d.dest_cache = true;
      d.cmp0 = 28;
      d.cmp1 = 30;
      d.cmp1_immediate = false;
      d.cmp1_uniform = true;
      d.cond = (agx3_isel_icond)1;
      d.explicit_hints = true;
      d.sel_true = 28;
      d.sel_false = 30;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.false_kind = AGX3_ISEL_UNIFORM;
      d.wait_mask = 0;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = true;
      d.discard[3] = false;
      const uint8_t expected[] = {0x32,0x1d,0x2e,0x1f,0x05,0x02};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 0;
      d.dest_cache = true;
      d.cmp0 = 26;
      d.cmp1 = 30;
      d.cmp1_immediate = false;
      d.cmp1_uniform = true;
      d.cond = (agx3_isel_icond)1;
      d.explicit_hints = true;
      d.sel_true = 26;
      d.sel_false = 30;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.false_kind = AGX3_ISEL_UNIFORM;
      d.wait_mask = 0;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = true;
      d.discard[3] = false;
      const uint8_t expected[] = {0x02,0x1b,0x2e,0x1f,0x05,0x02};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 12;
      d.dest_cache = true;
      d.cmp0 = 4;
      d.cmp1 = 16;
      d.cmp1_immediate = false;
      d.cmp1_uniform = true;
      d.cond = (agx3_isel_icond)5;
      d.explicit_hints = true;
      d.sel_true = 4;
      d.sel_false = 16;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.false_kind = AGX3_ISEL_UNIFORM;
      d.wait_mask = 0;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = true;
      d.discard[3] = false;
      const uint8_t expected[] = {0x62,0x05,0x2e,0x11,0x07,0x02};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 10;
      d.dest_cache = true;
      d.cmp0 = 6;
      d.cmp1 = 16;
      d.cmp1_immediate = false;
      d.cmp1_uniform = true;
      d.cond = (agx3_isel_icond)5;
      d.explicit_hints = true;
      d.sel_true = 6;
      d.sel_false = 16;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.false_kind = AGX3_ISEL_UNIFORM;
      d.wait_mask = 0;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = true;
      d.discard[3] = false;
      const uint8_t expected[] = {0x52,0x07,0x2e,0x11,0x07,0x02};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 6;
      d.dest_cache = true;
      d.cmp0 = 4;
      d.cmp1 = 16;
      d.cmp1_immediate = false;
      d.cmp1_uniform = true;
      d.cond = (agx3_isel_icond)5;
      d.explicit_hints = true;
      d.sel_true = 4;
      d.sel_false = 16;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.false_kind = AGX3_ISEL_UNIFORM;
      d.wait_mask = 0;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = true;
      d.discard[3] = false;
      const uint8_t expected[] = {0x32,0x05,0x2e,0x11,0x07,0x02};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 4;
      d.dest_cache = true;
      d.cmp0 = 4;
      d.cmp1 = 18;
      d.cmp1_immediate = false;
      d.cmp1_uniform = true;
      d.cond = (agx3_isel_icond)5;
      d.explicit_hints = true;
      d.sel_true = 4;
      d.sel_false = 18;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.false_kind = AGX3_ISEL_UNIFORM;
      d.wait_mask = 0;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = true;
      d.discard[3] = false;
      const uint8_t expected[] = {0x22,0x05,0x2e,0x13,0x07,0x02};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 16;
      d.dest_cache = true;
      d.cmp0 = 14;
      d.cmp1 = 18;
      d.cmp1_immediate = false;
      d.cmp1_uniform = true;
      d.cond = (agx3_isel_icond)5;
      d.explicit_hints = true;
      d.sel_true = 14;
      d.sel_false = 18;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.false_kind = AGX3_ISEL_UNIFORM;
      d.wait_mask = 0;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = true;
      d.discard[3] = false;
      const uint8_t expected[] = {0x82,0x0f,0x2e,0x13,0x07,0x02};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 14;
      d.dest_cache = true;
      d.cmp0 = 14;
      d.cmp1 = 18;
      d.cmp1_immediate = false;
      d.cmp1_uniform = true;
      d.cond = (agx3_isel_icond)5;
      d.explicit_hints = true;
      d.sel_true = 14;
      d.sel_false = 18;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.false_kind = AGX3_ISEL_UNIFORM;
      d.wait_mask = 0;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = true;
      d.discard[3] = false;
      const uint8_t expected[] = {0x72,0x0f,0x2e,0x13,0x07,0x02};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 10;
      d.dest_cache = true;
      d.cmp0 = 2;
      d.cmp1 = 154;
      d.cmp1_immediate = false;
      d.cmp1_uniform = true;
      d.cond = (agx3_isel_icond)1;
      d.explicit_hints = true;
      d.sel_true = 156;
      d.sel_false = 0;
      d.true_kind = AGX3_ISEL_UNIFORM;
      d.false_kind = AGX3_ISEL_REGISTER;
      d.wait_mask = 1;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = false;
      d.discard[3] = true;
      const uint8_t expected[] = {0x52,0x03,0x3f,0x1b,0xa2,0x1c,0x05,0x22,0x80,0x00};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 4;
      d.dest_cache = false;
      d.cmp0 = 40;
      d.cmp1 = 0;
      d.cmp1_immediate = true;
      d.cmp1_uniform = false;
      d.cond = (agx3_isel_icond)4;
      d.explicit_hints = true;
      d.sel_true = 144;
      d.sel_false = 36;
      d.true_kind = AGX3_ISEL_UNIFORM;
      d.false_kind = AGX3_ISEL_REGISTER;
      d.wait_mask = 0;
      d.cache[0] = true;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = false;
      d.discard[1] = false;
      d.discard[2] = false;
      d.discard[3] = true;
      const uint8_t expected[] = {0x22,0xa9,0x07,0x80,0xa6,0x10,0x07,0x02,0x80,0x24};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
   {
      agx3_isel_desc d = {};
      d.dest = 6;
      d.dest_cache = false;
      d.cmp0 = 40;
      d.cmp1 = 0;
      d.cmp1_immediate = true;
      d.cmp1_uniform = false;
      d.cond = (agx3_isel_icond)4;
      d.explicit_hints = true;
      d.sel_true = 144;
      d.sel_false = 14;
      d.true_kind = AGX3_ISEL_UNIFORM;
      d.false_kind = AGX3_ISEL_REGISTER;
      d.wait_mask = 1;
      d.cache[0] = false;
      d.cache[1] = false;
      d.cache[2] = false;
      d.cache[3] = false;
      d.discard[0] = true;
      d.discard[1] = false;
      d.discard[2] = false;
      d.discard[3] = true;
      const uint8_t expected[] = {0x32,0x29,0x0f,0x80,0xa6,0x10,0x07,0x22,0x80,0x0e};
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      ASSERT_EQ(length, sizeof(expected));
      EXPECT_EQ(std::memcmp(bytes, expected, length), 0);
   }
}

TEST(AGX3UniformALU, M5IntegerUniformSelectLowering)
{
   for (unsigned mode = 0; mode < 4; ++mode) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->is_preamble = mode == 1;
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index bound = agx_uniform(mode == 3 ? 379 : 378, AGX_SIZE_32);
      agx_instr *I = agx_icmpsel_to(b,
         agx_temp(b->shader, mode == 2 ? AGX_SIZE_16 : AGX_SIZE_32),
         x, bound, agx_uniform(374, AGX_SIZE_32), agx_immediate(0), AGX_ICOND_ULT);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(I->src[1].type == AGX_INDEX_UNIFORM, mode == 0);
      /* mode == 3 copies the unaligned comparand u379 while keeping the valid
       * aligned select uniform u374 in place. */
      EXPECT_EQ(I->src[2].type == AGX_INDEX_UNIFORM, mode == 0 || mode == 3);
      EXPECT_EQ(I->icond, AGX_ICOND_ULT);
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, M5IntegerUniformSelectEightCompletionSlots)
{
   agx3_isel_desc d = {};
   d.dest = 40; d.cmp0 = 36; d.cmp1 = 378; d.cmp1_uniform = true;
   d.cond = AGX3_ISEL_ICOND_ULT; d.explicit_hints = true;
   d.true_kind = AGX3_ISEL_UNIFORM; d.sel_true = 374;
   d.false_kind = AGX3_ISEL_IMMEDIATE; d.sel_false = 0;
   for (unsigned mode = 0; mode < 3; ++mode) {
      d.cmp1 = mode == 0 ? 378 : mode == 1 ? 38 : 7;
      d.cmp1_uniform = mode == 0;
      d.cmp1_immediate = mode == 2;
      d.false_kind = mode == 0 ? AGX3_ISEL_IMMEDIATE :
                     mode == 1 ? AGX3_ISEL_REGISTER : AGX3_ISEL_UNIFORM;
      d.sel_false = mode == 0 ? 0 : mode == 1 ? 42 : 376;
      std::set<std::string> unique;
      for (unsigned wait = 0; wait < 256; ++wait) {
         d.wait_mask = wait;
         uint8_t bytes[AGX3_ISEL_MAX_LENGTH], length = 0;
         ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
         unique.emplace(reinterpret_cast<char *>(bytes), length);
      }
      EXPECT_EQ(unique.size(), 256u);
   }
}

TEST(AGX3UniformALU, M5IntegerUniformSelectInvalidFormsAreTransactional)
{
   agx3_isel_desc good = {};
   good.dest = 40; good.cmp0 = 36; good.cmp1 = 378;
   good.cmp1_uniform = true; good.cond = AGX3_ISEL_ICOND_ULT;
   good.explicit_hints = true;
   good.true_kind = AGX3_ISEL_UNIFORM; good.sel_true = 374;
   good.false_kind = AGX3_ISEL_IMMEDIATE; good.sel_false = 0;
   for (unsigned mode = 0; mode < 12; ++mode) {
      agx3_isel_desc d = good;
      switch (mode) {
      case 0: d.cmp0_uniform = true; break;
      case 1: d.cmp0_uniform = true; d.cmp1_uniform = false; d.cmp0 = 379; break;
      case 2: d.cmp0_uniform = true; d.cmp1_uniform = false; d.cmp0 = 512; break;
      case 3: d.cmp_mixed_width = true; break;
      case 4: d.cmp1 = 379; break;
      case 5: d.cmp1 = 512; break;
      case 6: d.cmp1_immediate = true; break;
      case 7: d.cache[1] = true; break;
      case 8: d.discard[1] = true; break;
      case 9: d.sel_true = 375; break;
      case 10: d.sel_true = 512; break;
      case 11: d.discard[2] = true; break;
      }
      uint8_t bytes[AGX3_ISEL_MAX_LENGTH], expected[AGX3_ISEL_MAX_LENGTH];
      std::memset(bytes, 0xa5, sizeof(bytes));
      std::memset(expected, 0xa5, sizeof(expected));
      uint8_t length = 0xa5;
      EXPECT_FALSE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, bytes, &length));
      EXPECT_EQ(std::memcmp(bytes, expected, sizeof(bytes)), 0);
      EXPECT_EQ(length, 0xa5);
   }
}

TEST(AGX3UniformALU, M5NativeUniformBranchWitnesses)
{
   uint8_t out[AGX3_CF_MAX_LENGTH], length = 0;
   const uint8_t reg_uniform[] = {0x0a,0x05,0x23,0x09,0x06,0x00,0x07,0x02,0x00,0x00};
   ASSERT_TRUE(agx3_cf_icmp_reg_uniform32(AGX_ISA_ENCODING_AGX3C,
      AGX3_CF_ICOND_EQ, 0, 4, 8, {false,false}, out, &length));
   ASSERT_EQ(length, sizeof(reg_uniform));
   EXPECT_EQ(std::memcmp(out, reg_uniform, length), 0);
   const uint8_t uniform_zero[] = {0x0a,0x09,0x23,0x80,0x06,0x00,0x87,0x02,0x00,0x00};
   ASSERT_TRUE(agx3_cf_icmp_uniform_imm(AGX_ISA_ENCODING_AGX3C,
      AGX3_CF_ICOND_EQ, 0, 8, 0, out, &length));
   ASSERT_EQ(length, sizeof(uniform_zero));
   EXPECT_EQ(std::memcmp(out, uniform_zero, length), 0);
   EXPECT_FALSE(agx3_cf_icmp_uniform_imm(AGX_ISA_ENCODING_AGX3C,
      AGX3_CF_ICOND_EQ, 0, 9, 0, out, &length));
   /* AGX3C icmp encodes 9-bit uniform indices (0..510 even); 512 is out of range. */
   EXPECT_TRUE(agx3_cf_icmp_reg_uniform32(AGX_ISA_ENCODING_AGX3C,
      AGX3_CF_ICOND_EQ, 0, 4, 256, {false,false}, out, &length));
   EXPECT_TRUE(agx3_cf_icmp_reg_uniform32(AGX_ISA_ENCODING_AGX3C,
      AGX3_CF_ICOND_EQ, 0, 4, 510, {false,false}, out, &length));
   EXPECT_FALSE(agx3_cf_icmp_reg_uniform32(AGX_ISA_ENCODING_AGX3C,
      AGX3_CF_ICOND_EQ, 0, 4, 512, {false,false}, out, &length));
}

TEST(AGX3UniformALU, M5IntegerSelectPromotesConstantAndCanonicalizesUniformCmp)
{
   /* 1. Promote non-8-bit constant (#0xffffffff) into AGX3C 32-bit ICMPSEL. */
   for (unsigned g18 = 0; g18 < 2; ++g18) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      if (g18)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      key.promote_constants = true;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      b->shader->stage = MESA_SHADER_COMPUTE;
      agx_index lhs = agx_temp(b->shader, AGX_SIZE_32);
      agx_index rhs = agx_temp(b->shader, AGX_SIZE_32);
      agx_index alt = agx_temp(b->shader, AGX_SIZE_32);
      agx_index neg1 = agx_mov_imm(b, 32, 0xffffffffu);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      lhs, rhs, neg1, alt, AGX_ICOND_SLT);
      agx_opt_promote_constants(b->shader);
      ASSERT_EQ(sel->src[2].type, AGX_INDEX_UNIFORM);
      uint32_t value = 0;
      memcpy(&value,
             &b->shader->rodata[sel->src[2].value -
                                b->shader->out->rodata.base_uniform],
             sizeof(value));
      EXPECT_EQ(value, 0xffffffffu);
      ralloc_free(mem);
   }

   /* 2. Canonicalize `u op r` to `r op' u` across all six agx_icond values,
    *    then pack through agx3_pack_binary and verify byte-for-byte against
    *    agx3_isel_encode on AGX3C. */
   const struct {
      enum agx_icond in;
      enum agx_icond canonical;
      enum agx3_isel_icond hw;
   } iconds[] = {
      {AGX_ICOND_UEQ, AGX_ICOND_UEQ, AGX3_ISEL_ICOND_EQ},
      {AGX_ICOND_SEQ, AGX_ICOND_SEQ, AGX3_ISEL_ICOND_EQ},
      {AGX_ICOND_ULT, AGX_ICOND_UGT, AGX3_ISEL_ICOND_UGT},
      {AGX_ICOND_UGT, AGX_ICOND_ULT, AGX3_ISEL_ICOND_ULT},
      {AGX_ICOND_SLT, AGX_ICOND_SGT, AGX3_ISEL_ICOND_SGT},
      {AGX_ICOND_SGT, AGX_ICOND_SLT, AGX3_ISEL_ICOND_SLT},
   };
   for (const auto &c : iconds) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;
      b->shader->max_reg = 32;
      agx_index u = agx_uniform(16, AGX_SIZE_32);
      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      u, r, t, f, c.in);
      agx_lower_uniform_sources(b->shader);
      unsigned copies = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_MOV)
            copies++;
      }
      EXPECT_EQ(copies, 0u);
      EXPECT_EQ(sel->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->src[1].value, 16u);
      EXPECT_EQ(sel->icond, c.canonical);

      sel->dest[0] = agx_register(0, AGX_SIZE_32);
      sel->src[0] = agx_register(2, AGX_SIZE_32);
      sel->src[2] = agx_register(4, AGX_SIZE_32);
      sel->src[3] = agx_register(6, AGX_SIZE_32);
      agx_stop(b);

      util_dynarray binary;
      util_dynarray_init(&binary, mem);
      ASSERT_TRUE(agx3_pack_binary(b->shader, &binary));

      struct agx3_isel_desc d = {};
      d.dest = 0;
      d.cmp0 = 2;
      d.cmp1 = 16;
      d.cmp1_uniform = true;
      d.cond = c.hw;
      d.explicit_hints = true;
      d.true_kind = AGX3_ISEL_REGISTER;
      d.false_kind = AGX3_ISEL_REGISTER;
      d.sel_true = 4;
      d.sel_false = 6;
      uint8_t expected[AGX3_ISEL_MAX_LENGTH], expected_len = 0;
      ASSERT_TRUE(agx3_isel_encode(AGX_ISA_ENCODING_AGX3C, &d, expected,
                                   &expected_len));
      ASSERT_GE(binary.size, expected_len);
      EXPECT_EQ(memcmp(binary.data, expected, expected_len), 0);

      util_dynarray_fini(&binary);
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, M5HalfFcmpselPreservesSmallIntegerImmediate)
{
   /* 1. Verify AGX3C (including G18G) keeps inline 8-bit select immediates
    *    (including high bytes 0x80 and 0xff, both select slots, and reversed
    *    imm-first comparand) and packs byte-for-byte against
    *    agx3_alu_fcmp_select16_gpu1. */
   const struct {
      bool reverse_cmp;
      bool imm_true;
      uint16_t sel_byte;
   } cases[] = {
      {false, false, 0x00u},
      {false, true,  0x7fu},
      {false, true,  0x80u},
      {false, false, 0xffu},
      {true,  true,  0x80u},
      {true,  false, 0xffu},
   };
   for (const auto &tc : cases) {
      for (unsigned g18 = 0; g18 < 2; ++g18) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         agx_device_key_set_target(&key.dev,
                                   g18 ? AGX_CHIP_G18G : AGX_CHIP_G17S);
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->max_reg = 32;
         agx_index c0 = tc.reverse_cmp ? agx_immediate(0)
                                       : agx_temp(b->shader, AGX_SIZE_32);
         agx_index c1 = agx_temp(b->shader, AGX_SIZE_32);
         agx_index reg_sel = agx_temp(b->shader, AGX_SIZE_16);
         agx_index imm_sel = agx_immediate(tc.sel_byte);
         agx_instr *sel = agx_fcmpsel_to(
            b, agx_temp(b->shader, AGX_SIZE_16), c0, c1,
            tc.imm_true ? imm_sel : reg_sel,
            tc.imm_true ? reg_sel : imm_sel, AGX_FCOND_LT);
         agx_materialize_agx3_alu_constants(b->shader);
         const unsigned imm_slot = tc.imm_true ? 2u : 3u;
         ASSERT_EQ(sel->src[imm_slot].type, AGX_INDEX_IMMEDIATE);
         EXPECT_EQ(sel->src[imm_slot].value, tc.sel_byte);

         sel->dest[0] = agx_register(0, AGX_SIZE_16);
         if (tc.reverse_cmp) {
            sel->src[1] = agx_register(2, AGX_SIZE_32);
         } else {
            sel->src[0] = agx_register(2, AGX_SIZE_32);
            sel->src[1] = agx_register(4, AGX_SIZE_32);
         }
         sel->src[tc.imm_true ? 3u : 2u] = agx_register(6, AGX_SIZE_16);
         agx_stop(b);

         util_dynarray binary;
         util_dynarray_init(&binary, mem);
         ASSERT_TRUE(agx3_pack_binary(b->shader, &binary));

         struct agx3_fsel32_gpu1_desc d = {};
         d.dest = 0;
         d.cmp0 = 2;
         d.cmp1 = tc.reverse_cmp ? 0 : 4;
         d.cmp1_immediate = tc.reverse_cmp;
         d.sel_immediate[0] = tc.imm_true;
         d.sel_immediate[1] = !tc.imm_true;
         d.sel_integer = true;
         d.sel[0] = tc.imm_true ? tc.sel_byte : 6;
         d.sel[1] = tc.imm_true ? 6 : tc.sel_byte;
         d.condition = tc.reverse_cmp ? AGX_FCOND_GT : AGX_FCOND_LT;
         uint8_t expected[AGX3_ALU_MAX_LENGTH], expected_len = 0;
         ASSERT_TRUE(agx3_alu_fcmp_select16_gpu1(&d, expected,
                                                 &expected_len));
         ASSERT_GE(binary.size, expected_len);
         EXPECT_EQ(memcmp(binary.data, expected, expected_len), 0);
         util_dynarray_fini(&binary);
         ralloc_free(mem);
      }
   }

   /* 2. Packer parity with uniform comparands: a 9-bit uniform comparand with
    *    an 8-bit integer select immediate stays native via
    *    agx3_alu_fcmp_select16_gpu1() on both AGX3C and AGX3D, while a
    *    preamble shader (where uniform operands are disallowed) or an
    *    out-of-range select immediate still materializes. */
   for (bool emit_agx3d : {false, true}) {
      const struct {
         unsigned uval;
         uint16_t sel_imm;
         bool is_preamble;
         bool expect_inline;
      } ucases[] = {
         {16u,  0x80u,  false, true},
         {510u, 0x80u,  false, true},
         {16u,  0x80u,  true,  false},
         {16u,  0x100u, false, false},
      };
      for (const auto &uc : ucases) {
         void *mem = ralloc_context(NULL);
         agx_shader_key key = {};
         key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
         if (emit_agx3d)
            agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         else
            key.dev.chip = AGX_CHIP_G17S;
         agx_builder *b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->stage = MESA_SHADER_COMPUTE;
         b->shader->is_preamble = uc.is_preamble;
         agx_index u = agx_uniform(uc.uval, AGX_SIZE_32);
         agx_index c1 = agx_temp(b->shader, AGX_SIZE_32);
         agx_index reg_sel = agx_temp(b->shader, AGX_SIZE_16);
         agx_instr *sel = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_16),
                                         u, c1, agx_immediate(uc.sel_imm),
                                         reg_sel, AGX_FCOND_LT);
         agx_materialize_agx3_alu_constants(b->shader);
         EXPECT_EQ(sel->src[2].type,
                   uc.expect_inline ? AGX_INDEX_IMMEDIATE : AGX_INDEX_NORMAL)
            << "emit_agx3d=" << emit_agx3d << " uval=" << uc.uval
            << " sel_imm=" << uc.sel_imm << " is_preamble=" << uc.is_preamble;
         ralloc_free(mem);
      }
   }
}

TEST(AGX3UniformALU, OpenCodedPack4x8LowersToPack2x16)
{
   auto build_tree = [](nir_builder *b, unsigned assoc, nir_def *b0,
                        nir_def *b1, nir_def *b2, nir_def *b3,
                        nir_def **inner_out) -> nir_def * {
      nir_def *s0 = nir_u2u32(b, b0);
      nir_def *s1 = nir_ishl_imm(b, nir_u2u32(b, b1), 8);
      nir_def *s2 = nir_ishl_imm(b, nir_u2u32(b, b2), 16);
      nir_def *s3 = nir_ishl_imm(b, nir_u2u32(b, b3), 24);
      nir_def *inner = NULL;
      nir_def *packed = NULL;
      switch (assoc) {
      case 0: /* Left-associative: (((b0 | b1<<8) | b2<<16) | b3<<24) */
         inner = nir_ior(b, s0, s1);
         packed = nir_ior(b, nir_ior(b, inner, s2), s3);
         break;
      case 1: /* Balanced: (b0 | b1<<8) | (b2<<16 | b3<<24) */
         inner = nir_ior(b, s0, s1);
         packed = nir_ior(b, inner, nir_ior(b, s2, s3));
         break;
      case 2: /* Right-associative (low-inner): b3<<24 | (b2<<16 | (b1<<8 | b0)) */
         inner = nir_ior(b, s1, s0);
         packed = nir_ior(b, s3, nir_ior(b, s2, inner));
         break;
      case 3: /* Right-associative (high-inner): b0 | (b1<<8 | (b2<<16 | b3<<24)) */
         inner = nir_ior(b, s2, s3);
         packed = nir_ior(b, s0, nir_ior(b, s1, inner));
         break;
      default:
         ADD_FAILURE() << "invalid association " << assoc;
         break;
      }
      if (inner_out)
         *inner_out = inner;
      return packed;
   };

   for (unsigned assoc = 0; assoc < 4; ++assoc) {
      /* 1 & 2. Dynamic 8-bit loads lower cleanly to pack_32_2x16_split, and
       * substituting concrete bytes 0x11..0x44 into the lowered IR and
       * constant-folding produces exact 0x44332211 (catching swapped lanes
       * or missing shifts). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "pack4x8_dyn_and_fold");
         nir_def *addr = nir_imm_int64(&b, 0x1000);
         nir_def *b0 = nir_load_global(&b, 1, 8, addr, .align_mul = 1);
         nir_def *b1 = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 1), .align_mul = 1);
         nir_def *b2 = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 2), .align_mul = 1);
         nir_def *b3 = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 3), .align_mul = 1);
         nir_def *packed = build_tree(&b, assoc, b0, b1, b2, b3, NULL);
         nir_intrinsic_instr *store =
            nir_store_global(&b, packed, nir_iadd_imm(&b, addr, 16), .align_mul = 4);

         EXPECT_TRUE(agx_nir_lower_algebraic_late(b.shader));
         nir_opt_dce(b.shader);
         nir_validate_shader(b.shader, "pack4x8 lowered");

         unsigned pack2x16 = 0, u2u32_cnt = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_alu)
                     continue;
                  nir_alu_instr *alu = nir_instr_as_alu(instr);
                  if (alu->op == nir_op_pack_32_2x16_split)
                     pack2x16++;
                  if (alu->op == nir_op_u2u32)
                     u2u32_cnt++;
               }
            }
         }
         EXPECT_EQ(pack2x16, 1u);
         EXPECT_EQ(u2u32_cnt, 0u);

         b.cursor = nir_before_impl(b.impl);
         nir_def_rewrite_uses(b0, nir_imm_intN_t(&b, 0x11, 8));
         nir_def_rewrite_uses(b1, nir_imm_intN_t(&b, 0x22, 8));
         nir_def_rewrite_uses(b2, nir_imm_intN_t(&b, 0x33, 8));
         nir_def_rewrite_uses(b3, nir_imm_intN_t(&b, 0x44, 8));
         EXPECT_TRUE(nir_opt_constant_folding(b.shader));
         nir_opt_dce(b.shader);
         nir_validate_shader(b.shader, "pack4x8 folded");
         ASSERT_TRUE(nir_src_is_const(store->src[0]));
         EXPECT_EQ(nir_src_as_uint(store->src[0]), 0x44332211u);
         ralloc_free(b.shader);
      }

      /* 3. Negative control: multi-use inner ior stays untouched so the
       *    partial 32-bit word is not duplicated alongside a 16-bit chain. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "pack4x8_multiuse");
         nir_def *addr = nir_imm_int64(&b, 0x3000);
         nir_def *b0 = nir_load_global(&b, 1, 8, addr, .align_mul = 1);
         nir_def *b1 = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 1), .align_mul = 1);
         nir_def *b2 = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 2), .align_mul = 1);
         nir_def *b3 = nir_load_global(&b, 1, 8, nir_iadd_imm(&b, addr, 3), .align_mul = 1);
         nir_def *inner = NULL;
         nir_def *packed = build_tree(&b, assoc, b0, b1, b2, b3, &inner);
         nir_store_global(&b, packed, nir_iadd_imm(&b, addr, 16), .align_mul = 4);
         nir_store_global(&b, inner, nir_iadd_imm(&b, addr, 20), .align_mul = 4);

         agx_nir_lower_algebraic_late(b.shader);
         nir_opt_dce(b.shader);
         nir_validate_shader(b.shader, "pack4x8 multiuse");
         unsigned pack2x16 = 0;
         nir_foreach_function_impl(impl, b.shader) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_alu &&
                      nir_instr_as_alu(instr)->op == nir_op_pack_32_2x16_split)
                     pack2x16++;
               }
            }
         }
         EXPECT_EQ(pack2x16, 0u);
         ralloc_free(b.shader);
      }
   }
}

TEST(AGX3UniformALU, Agx3bHalfGprInF32Fma)
{
   for (unsigned slot = 0; slot < 3; ++slot) {
      for (unsigned reg : {0u, 1u, 127u, 255u}) {
         std::set<std::string> encodings;
         for (unsigned wait = 0; wait < 64; ++wait) {
            agx3_uniform_float_src src[3] = {};
            for (unsigned i = 0; i < 3; ++i) {
               if (i == slot) {
                  src[i].kind = AGX3_FLOAT_REGISTER;
                  src[i].value = reg;
                  src[i].half = true;
                  src[i].discard = (reg & 1) != 0;
               } else {
                  src[i].kind = AGX3_FLOAT_UNIFORM;
                  src[i].value = 12 + 2 * i;
               }
            }
            uint8_t bytes[16], length = 0;
            ASSERT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B,
                                                  AGX3_UNIFORM_FMA, 0, src,
                                                  false, true, wait, bytes,
                                                  &length))
               << "slot=" << slot << " reg=" << reg << " wait=" << wait;
            EXPECT_TRUE(encodings.insert(std::string((char *)bytes, length)).second);
         }
      }
   }

   /* M5 (AGX3C) also encodes mixed half-GPR uniform FMA (and saturate);
    * AGX3B still refuses combining a half GPR with a half uniform or
    * saturate. */
   agx3_uniform_float_src src[3] = {};
   src[0].kind = AGX3_FLOAT_REGISTER;
   src[0].value = 1;
   src[0].half = true;
   src[1].kind = src[2].kind = AGX3_FLOAT_UNIFORM;
   src[1].value = 12;
   src[2].value = 14;
   uint8_t bytes[16], length = 0;
   EXPECT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C,
                                         AGX3_UNIFORM_FMA, 0, src, false,
                                         false, 0, bytes, &length));
   EXPECT_GT(length, 0u);
   EXPECT_FALSE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B,
                                          AGX3_UNIFORM_FMA, 0, src, true,
                                          false, 0, bytes, &length));
   src[1].half = true;
   EXPECT_FALSE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B,
                                          AGX3_UNIFORM_FMA, 0, src, false,
                                          false, 0, bytes, &length));
   EXPECT_FALSE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C,
                                          AGX3_UNIFORM_FMA, 0, src, false,
                                          false, 0, bytes, &length));
}

TEST(AGX3UniformALU, Agx3bTwoImmFmaHalfSource)
{
   for (unsigned reg : {0u, 1u, 127u, 255u}) {
      std::set<std::string> encodings;
      for (unsigned wait = 0; wait < 64; ++wait) {
         agx3_falu_runtime rt = {};
         rt.dest_cache = true;
         rt.discard[0] = (reg & 1) != 0;
         rt.wait_mask = wait;
         uint8_t bytes[AGX3_FALU_MOD_MAX_LENGTH], len = 0;
         ASSERT_TRUE(agx3_falu_fma_two_imm_half(AGX_ISA_ENCODING_AGX3B, 0, reg,
                                                0x40, 0x30, &rt, bytes, &len))
            << "reg=" << reg << " wait=" << wait;
         EXPECT_TRUE(encodings.insert(std::string((char *)bytes, len)).second);
      }
   }
   agx3_falu_runtime rt = {};
   uint8_t bytes[AGX3_FALU_MOD_MAX_LENGTH], len = 0;
   EXPECT_FALSE(agx3_falu_fma_two_imm_half(AGX_ISA_ENCODING_AGX3C, 0, 1,
                                           0x40, 0x30, &rt, bytes, &len));
}

TEST(AGX3UniformALU, Agx3bIselImmComparandKeepsUniformSelects)
{
   void *mem_ctx = ralloc_context(NULL);
   agx_builder *bp = agx_test_builder(mem_ctx);
   agx_context *ctx = bp->shader;
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   ctx->key = &key;
   agx_builder b = *bp;

   agx_index cond = agx_preload(&b, agx_register(0, AGX_SIZE_32));
   agx_index dst = agx_temp(ctx, AGX_SIZE_32);
   agx_icmpsel_to(&b, dst, cond, agx_immediate(0), agx_uniform(4, AGX_SIZE_32),
                  agx_uniform(6, AGX_SIZE_32), AGX_ICOND_UEQ);
   agx_unit_test(&b, dst);

   agx_lower_uniform_sources(ctx);

   agx_instr *isel = NULL;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_ICMPSEL)
         isel = I;
   }
   ASSERT_NE(isel, nullptr);
   EXPECT_EQ(isel->src[2].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(isel->src[3].type, AGX_INDEX_UNIFORM);
   ralloc_free(mem_ctx);
}

TEST(AGX3UniformALU, M5LoopWeightedConstantPromotionAndRodataReuse)
{
   /* 1. With only 1 f32 uniform slot left (push_count = 510), a constant used
    *    once inside a loop beats a constant used 3 times outside the loop. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.promote_constants = true;
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->key = &key;
      ctx->out = rzalloc(mem, struct agx_shader_info);
      ctx->out->push_count = 510;
      ctx->stage = MESA_SHADER_COMPUTE;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);
      entry->index = 0;
      loop->index = 1;

      agx_index x = agx_temp(ctx, AGX_SIZE_32);
      agx_index cold = agx_mov_imm(b, 32, fui(3.1415926f));
      agx_instr *c1 = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), x, cold);
      agx_instr *c2 = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), c1->dest[0], cold);
      agx_instr *c3 = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), c2->dest[0], cold);

      b->cursor = agx_after_block(loop);
      agx_index hot = agx_mov_imm(b, 32, fui(2.7182818f));
      agx_instr *h1 = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), c3->dest[0], hot);

      agx_opt_promote_constants(ctx);
      EXPECT_EQ(h1->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(h1->src[1].value, 510u);
      EXPECT_EQ(c1->src[1].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(ctx->out->push_count, 512u);

      /* 2. Late M5 float round reuses already-uploaded rodata constants even
       *    when push_count has already reached 512, including FMA pairs. */
      agx_index hot2 = agx_mov_imm(b, 32, fui(2.7182818f));
      agx_instr *h2 = agx_fadd_to(b, agx_temp(ctx, AGX_SIZE_32), h1->dest[0], hot2);
      agx_index hot3 = agx_mov_imm(b, 32, fui(2.7182818f));
      agx_index hot4 = agx_mov_imm(b, 32, fui(2.7182818f));
      agx_instr *h3 = agx_ffma_to(b, agx_temp(ctx, AGX_SIZE_32),
                                  agx_neg(h2->dest[0]), hot3, hot4);
      agx_opt_promote_m5_float_constants(ctx);
      EXPECT_EQ(h2->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(h2->src[1].value, 510u);
      EXPECT_EQ(h3->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(h3->src[1].value, 510u);
      EXPECT_EQ(h3->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(h3->src[2].value, 510u);
      EXPECT_EQ(ctx->out->push_count, 512u);

      ralloc_free(mem);
   }
}

/* The ordinary round fills the uniform file with constants used once outside
 * any loop. The late round's 0.25, read in a loop, still finds a slot,
 * and the single-use constants take the slots it leaves. */
TEST(AGX3UniformALU, HotLateConstantBeatsSingleUseConstants)
{
   for (enum agx_isa_encoding encoding :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = encoding;
      key.dev.chip =
         encoding == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G17P : AGX_CHIP_G17S;
      key.promote_constants = true;
      agx_builder *b = agx_test_builder(mem);
      agx_context *ctx = b->shader;
      ctx->key = &key;
      ctx->out = rzalloc(mem, struct agx_shader_info);
      ctx->out->push_count = 480;
      ctx->stage = MESA_SHADER_COMPUTE;

      agx_block *entry = agx_start_block(ctx);
      agx_block *loop = agx_test_block(ctx);
      loop->loop_header = true;
      agx_block_add_successor(entry, loop);
      agx_block_add_successor(loop, loop);

      /* 20 constants of one use each for 16 slots */
      agx_index x = agx_temp(ctx, AGX_SIZE_32);
      agx_instr *cold[20];
      for (unsigned i = 0; i < ARRAY_SIZE(cold); ++i) {
         agx_index c = agx_mov_imm(b, 32, fui(3.1415926f + i));
         cold[i] = agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), x, c);
      }
      agx_opt_promote_constants(ctx);

      b->cursor = agx_after_block(loop);
      agx_index quarter = agx_mov_imm(b, 32, fui(0.25f));
      agx_instr *hot =
         agx_fmul_to(b, agx_temp(ctx, AGX_SIZE_32), x, quarter);
      agx_opt_promote_m5_float_constants(ctx);

      EXPECT_EQ(hot->src[1].type, AGX_INDEX_UNIFORM) << "encoding " << encoding;
      EXPECT_EQ(ctx->out->push_count, 512u);
      unsigned nr = 0;
      for (agx_instr *I : cold)
         nr += I->src[1].type == AGX_INDEX_UNIFORM;
      EXPECT_EQ(nr, 15u) << "encoding " << encoding;

      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, M5PromoteIselLeftConstantAndFcmpselAndFmaPair)
{
   /* 1. ICMPSEL with constant in src[0] swaps comparands and reverses icond on
    *    M5 (and leaves G18G untouched). */
   for (unsigned g18 = 0; g18 < 2; ++g18) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, g18 ? AGX_CHIP_G18G : AGX_CHIP_G17S);
      key.promote_constants = true;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index bound = agx_mov_imm(b, 32, 0x240u);
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *sel = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      bound, x, t, f, AGX_ICOND_ULT);
      agx_opt_promote_constants(b->shader);
      EXPECT_EQ(sel->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(sel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(sel->icond, AGX_ICOND_UGT);
      ralloc_free(mem);
   }

   /* 2. FCMPSEL general uniform, tied fmin/fmax in both orders, non-swap
    *    guard for ±0.0f / subnormal / NaN, and first-pass legalization. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.promote_constants = true;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_32);
      agx_index c9 = agx_mov_imm(b, 32, fui(0.9f));
      agx_index c04 = agx_mov_imm(b, 32, fui(0.04f));
      agx_index cz = agx_mov_imm(b, 32, 0u);
      agx_index csub = agx_mov_imm(b, 32, 0x00000001u);
      agx_index cnan = agx_mov_imm(b, 32, 0x7fc00000u);

      agx_instr *gen = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      x, c9, t, f, AGX_FCOND_LT);
      agx_instr *max_r = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                        x, c04, x, c04, AGX_FCOND_GTN);
      agx_instr *max_l = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                        c04, x, c04, x, AGX_FCOND_GTN);
      agx_instr *max_z = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                        cz, x, cz, x, AGX_FCOND_GTN);
      agx_instr *max_sub = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                          csub, x, csub, x, AGX_FCOND_GTN);
      agx_instr *max_nan = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                          cnan, x, cnan, x, AGX_FCOND_GTN);

      agx_opt_promote_constants(b->shader);
      EXPECT_EQ(gen->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(max_r->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(max_r->src[3].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(max_r->src[1].value, max_r->src[3].value);
      EXPECT_TRUE(agx_is_equiv(max_l->src[0], x));
      EXPECT_EQ(max_l->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(max_l->src[3].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(max_l->src[1].value, max_l->src[3].value);
      EXPECT_TRUE(agx_is_equiv(max_z->src[0], cz));
      EXPECT_TRUE(agx_is_equiv(max_z->src[1], x));
      EXPECT_TRUE(agx_is_equiv(max_sub->src[0], csub));
      EXPECT_TRUE(agx_is_equiv(max_sub->src[1], x));
      EXPECT_TRUE(agx_is_equiv(max_nan->src[0], cnan));
      EXPECT_TRUE(agx_is_equiv(max_nan->src[1], x));
      agx_lower_agx3c_unsupported_operands(b->shader);
      EXPECT_EQ(max_l->fcond, AGX_FCOND_GTN);
      EXPECT_TRUE(agx_is_equiv(max_l->src[0], x));
      EXPECT_EQ(max_l->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_TRUE(agx_is_equiv(max_l->src[0], max_l->src[2]));
      EXPECT_TRUE(agx_is_equiv(max_l->src[1], max_l->src[3]));
      ralloc_free(mem);
   }

   /* 3. Paired M5 FFMA R.neg * C1 + C2 promotes both constants, and modified
    *    FMA immediate lowering folds .neg into the literal so Round 2 promotes
    *    R * R + (-1.0f) cleanly. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.promote_constants = true;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index y = agx_temp(b->shader, AGX_SIZE_32);
      agx_index c1 = agx_mov_imm(b, 32, fui(0.107509f));
      agx_index c2 = agx_mov_imm(b, 32, fui(0.318310f));
      agx_instr *pair = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                    agx_neg(x), c1, c2);
      agx_instr *mod_imm = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                       x, y, agx_neg(agx_immediate(0x30)));

      agx_opt_promote_constants(b->shader);
      EXPECT_EQ(pair->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(pair->src[2].type, AGX_INDEX_UNIFORM);

      agx_lower_uniform_sources(b->shader);
      EXPECT_FALSE(mod_imm->src[2].neg);
      agx_opt_promote_m5_float_constants(b->shader);
      ASSERT_EQ(mod_imm->src[2].type, AGX_INDEX_UNIFORM);
      uint32_t bits = 0;
      memcpy(&bits,
             &b->shader->rodata[mod_imm->src[2].value -
                                b->shader->out->rodata.base_uniform],
             sizeof(bits));
      EXPECT_EQ(bits, fui(-1.0f));
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, M5PromotedSelectsKeepTheirMeaning)
{
   struct env {
      void *mem;
      agx_shader_key key;
      agx_builder *b;
      agx_index x, t, f;

      env(bool g18g, unsigned push_count)
      {
         mem = ralloc_context(NULL);
         key = {};
         agx_device_key_set_target(&key.dev,
                                   g18g ? AGX_CHIP_G18G : AGX_CHIP_G17S);
         key.promote_constants = true;
         b = agx_test_builder(mem);
         b->shader->key = &key;
         b->shader->out = rzalloc(mem, struct agx_shader_info);
         b->shader->out->push_count = push_count;
         b->shader->stage = MESA_SHADER_COMPUTE;
         x = agx_temp(b->shader, AGX_SIZE_32);
         t = agx_temp(b->shader, AGX_SIZE_32);
         f = agx_temp(b->shader, AGX_SIZE_32);
      }
      ~env() { ralloc_free(mem); }
      agx_index dst() { return agx_temp(b->shader, AGX_SIZE_32); }
   };

   /* c op x becomes x op' c for every condition, signed ones included. */
   const std::array<std::array<enum agx_icond, 2>, 6> conds = {{
      {AGX_ICOND_UEQ, AGX_ICOND_UEQ}, {AGX_ICOND_SEQ, AGX_ICOND_SEQ},
      {AGX_ICOND_ULT, AGX_ICOND_UGT}, {AGX_ICOND_UGT, AGX_ICOND_ULT},
      {AGX_ICOND_SLT, AGX_ICOND_SGT}, {AGX_ICOND_SGT, AGX_ICOND_SLT},
   }};
   for (const auto &c : conds) {
      env e(false, 16);
      agx_instr *I = agx_icmpsel_to(e.b, e.dst(), agx_mov_imm(e.b, 32, 0x240u),
                                    e.x, e.t, e.f, c[0]);
      agx_opt_promote_constants(e.b->shader);
      EXPECT_TRUE(agx_is_equiv(I->src[0], e.x));
      EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(I->icond, c[1]);
   }

   /* The comparand moves into the uniform file on M5 across stages and on G18G
    * fragment shaders, while G18G compute avoids promoting FCMPSEL float
    * constants (native uniform operands remain supported). */
   for (bool g18g : {false, true}) {
      env e(g18g, 16);
      agx_instr *I = agx_fcmpsel_to(e.b, e.dst(),
                                    agx_mov_imm(e.b, 32, fui(0.3f)), e.x,
                                    agx_zero(), e.f, AGX_FCOND_GE);
      agx_opt_promote_constants(e.b->shader);
      EXPECT_EQ(I->src[0].type,
                g18g ? AGX_INDEX_NORMAL : AGX_INDEX_UNIFORM);
   }
   {
      env e(true, 16);
      e.b->shader->stage = MESA_SHADER_FRAGMENT;
      agx_instr *I = agx_fcmpsel_to(e.b, e.dst(),
                                    agx_mov_imm(e.b, 32, fui(0.3f)), e.x,
                                    agx_zero(), e.f, AGX_FCOND_GE);
      agx_opt_promote_constants(e.b->shader);
      EXPECT_EQ(I->src[0].type, AGX_INDEX_UNIFORM);
   }

   /* Two constants of one value share a uniform, but (x LTN c) ? x : c' takes
    * x when x is NaN and must not become the minimum of x and c. */
   {
      env e(false, 16);
      agx_instr *I = agx_fcmpsel_to(
         e.b, e.dst(), e.x, agx_mov_imm(e.b, 32, fui(0.3f)), e.x,
         agx_mov_imm(e.b, 32, fui(0.3f)), AGX_FCOND_LTN);
      agx_opt_promote_constants(e.b->shader);
      EXPECT_FALSE(agx_fcmpsel_is_tied_minmax(I));
   }

   /* The late round reuses a constant only when the whole word matches, and
    * appends any other without moving the uploaded range. */
   {
      env e(false, 16);
      agx_instr *first = agx_fmul_to(e.b, e.dst(), e.x,
                                     agx_mov_imm(e.b, 32, 0x3fc01234u));
      agx_opt_promote_constants(e.b->shader);
      ASSERT_EQ(first->src[1].type, AGX_INDEX_UNIFORM);
      ASSERT_EQ(first->src[1].value, 16u);
      agx_instr *other = agx_fmul_to(e.b, e.dst(), e.x,
                                     agx_mov_imm(e.b, 32, 0x40001234u));
      agx_opt_promote_m5_float_constants(e.b->shader);
      EXPECT_EQ(other->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(other->src[1].value, 18u);
      EXPECT_EQ(e.b->shader->out->rodata.base_uniform, 16u);
      EXPECT_EQ(e.b->shader->out->rodata.size_16, 4u);
   }
}

TEST(AGX3UniformAlu, M5ModifiedFmaKeepsNativeMinifloatsInline)
{
   void *mem = ralloc_context(NULL);
   agx_builder *b = agx_test_builder(mem);
   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   key.dev.chip = AGX_CHIP_G17S;
   b->shader->key = &key;
   b->shader->out = rzalloc(mem, struct agx_shader_info);
   b->shader->stage = MESA_SHADER_FRAGMENT;

   agx_index x = agx_temp(b->shader, AGX_SIZE_32);
   agx_index y = agx_temp(b->shader, AGX_SIZE_32);
   agx_index z = agx_temp(b->shader, AGX_SIZE_32);

   /* 1. Negated/abs multiplier with immediate addend (1.0 - x*y) stays inline. */
   agx_instr *add_imm = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                    agx_neg(x), agx_abs(y),
                                    agx_immediate_f(1.0f));
   /* 2. Saturated modified multiplier with immediate addend stays inline. */
   agx_instr *add_imm_sat = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                        agx_neg(x), y, agx_immediate_f(0.5f));
   add_imm_sat->saturate = true;
   /* 3. Immediate multiplier with negated addend stays inline. */
   agx_instr *mul_imm = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                    x, agx_immediate_f(0.5f), agx_neg(z));
   /* 4. Two immediates with negated register folds sign into multiplier. */
   agx_instr *two_imm = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                    agx_neg(x), agx_immediate_f(0.5f),
                                    agx_immediate_f(1.0f));
   /* 5. Saturated two-immediate materializes only multiplier, keeping addend. */
   agx_instr *two_imm_sat = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                        x, agx_immediate_f(0.5f),
                                        agx_immediate_f(1.0f));
   two_imm_sat->saturate = true;

   agx_lower_uniform_sources(b->shader);

   EXPECT_EQ(add_imm->src[2].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(add_imm->src[2].value, agx_immediate_f(1.0f).value);
   EXPECT_TRUE(add_imm->src[0].neg);
   EXPECT_TRUE(add_imm->src[1].abs);

   EXPECT_EQ(add_imm_sat->src[2].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(add_imm_sat->src[2].value, agx_immediate_f(0.5f).value);

   EXPECT_EQ(mul_imm->src[1].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(mul_imm->src[1].value, agx_immediate_f(0.5f).value);
   EXPECT_TRUE(mul_imm->src[2].neg);

   EXPECT_EQ(two_imm->src[1].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(two_imm->src[1].value, agx_immediate_f(-0.5f).value);
   EXPECT_FALSE(two_imm->src[0].neg);
   EXPECT_EQ(two_imm->src[2].type, AGX_INDEX_IMMEDIATE);

   EXPECT_EQ(two_imm_sat->src[1].type, AGX_INDEX_NORMAL);
   EXPECT_EQ(two_imm_sat->src[2].type, AGX_INDEX_IMMEDIATE);

   unsigned mov_imms = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV_IMM)
         mov_imms++;
   }
   EXPECT_EQ(mov_imms, 1u);

   ralloc_free(mem);
}

TEST(AGX3UniformALU, M5PromotesCompactedHalfAndModifiedFloatConstants)
{
   /* Exact-f16 constants compacted by agx_opt_compact_constants() and modified
    * f32 constants promote directly to aligned f32 uniforms on M5 FADD/FMUL
    * and FFMA addends without leaving speculative mov_imms when the uniform
    * file is full. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.promote_constants = true;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index y = agx_temp(b->shader, AGX_SIZE_32);
      /* 100.0h = 0x5640, exact in f16; -3.25f negated */
      agx_index h100 = agx_mov_imm(b, 16, 0x5640u);
      agx_index c325 = agx_mov_imm(b, 32, fui(3.25f));

      agx_instr *mul = agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), x, h100);
      agx_instr *add = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), x, h100);
      agx_instr *fma = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32), x, y, h100);
      agx_instr *neg_mul =
         agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), x, agx_neg(c325));

      agx_opt_promote_constants(b->shader);

      ASSERT_EQ(mul->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(mul->src[1].size, AGX_SIZE_32);
      ASSERT_EQ(add->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(add->src[1].size, AGX_SIZE_32);
      ASSERT_EQ(fma->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fma->src[2].size, AGX_SIZE_32);
      EXPECT_EQ(mul->src[1].value, add->src[1].value);
      EXPECT_EQ(mul->src[1].value, fma->src[2].value);

      ASSERT_EQ(neg_mul->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(neg_mul->src[1].size, AGX_SIZE_32);
      /* AGX3C encodes .neg directly on uniform FMUL operands, so the original
       * 3.25f constant promotes directly with .neg preserved. */
      EXPECT_TRUE(neg_mul->src[1].neg);
      EXPECT_FALSE(neg_mul->src[1].abs);

      uint32_t bits100 = 0, bits_neg = 0;
      memcpy(&bits100,
             &b->shader->rodata[mul->src[1].value -
                                b->shader->out->rodata.base_uniform],
             sizeof(bits100));
      memcpy(&bits_neg,
             &b->shader->rodata[neg_mul->src[1].value -
                                b->shader->out->rodata.base_uniform],
             sizeof(bits_neg));
      EXPECT_EQ(bits100, fui(100.0f));
      EXPECT_EQ(bits_neg, fui(3.25f));
      ralloc_free(mem);
   }

   /* When the uniform file is full, compacted f16 mov_imms stay untouched. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      key.promote_constants = true;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 512;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index h100 = agx_mov_imm(b, 16, 0x5640u);
      agx_instr *mul = agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), x, h100);

      agx_opt_promote_constants(b->shader);

      EXPECT_EQ(mul->src[1].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(mul->src[1].size, AGX_SIZE_16);
      EXPECT_EQ(mul->src[1].value, h100.value);
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, AGX3SelectAndBranchUniformCopyElimination)
{
   /* 1. AGX3B ICMPSEL keeps an aligned uniform comparand even when a select arm
    *    or opposite comparand is an unaligned uniform that will be copied to a GPR. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G16G;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u_lo = agx_uniform(16, AGX_SIZE_32);
      agx_index u_bad = agx_uniform(301, AGX_SIZE_32);

      agx_instr *s1 = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                     r, u_lo, u_bad, r, AGX_ICOND_ULT);
      agx_instr *s2 = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                     u_bad, u_lo, r, agx_immediate(0),
                                     AGX_ICOND_UEQ);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(s1->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(s1->src[2].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(s2->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(s2->src[1].type, AGX_INDEX_UNIFORM);
      ralloc_free(mem);
   }

   /* 2. M5 ICMPSEL eliminates invert_cond by swapping select arms and keeps
    *    maximal uniform subsets; M5 3-uniform FCMPSEL keeps 2 uniforms. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      key.dev.chip = AGX_CHIP_G17S;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u0 = agx_uniform(16, AGX_SIZE_32);
      agx_index u1 = agx_uniform(20, AGX_SIZE_32);
      agx_index u2 = agx_uniform(24, AGX_SIZE_32);

      agx_instr *inv = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      u0, r, t, f, AGX_ICOND_ULT);
      inv->invert_cond = true;

      /* r < u0 ? u1 : u2 keeps all 3 uniforms natively on AGX3C/AGX3D. */
      agx_instr *fsel = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                       r, u0, u1, u2, AGX_FCOND_LT);
      agx_lower_uniform_sources(b->shader);

      EXPECT_FALSE(inv->invert_cond);
      EXPECT_EQ(inv->icond, AGX_ICOND_UGT);
      EXPECT_EQ(inv->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_TRUE(agx_is_equiv(inv->src[2], f));
      EXPECT_TRUE(agx_is_equiv(inv->src[3], t));

      unsigned fsel_kept = 0;
      for (unsigned i = 0; i < 4; ++i)
         fsel_kept += fsel->src[i].type == AGX_INDEX_UNIFORM;
      EXPECT_EQ(fsel_kept, 3u);
      ralloc_free(mem);
   }

   /* 3. AGX3B and AGX3C (all non-preamble stages) canonicalize `u op r` to
    *    `r op' u` on IF_ICMP and keep uniform/imm compares in place. */
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = enc;
      key.dev.chip = enc == AGX_ISA_ENCODING_AGX3B ? AGX_CHIP_G16G : AGX_CHIP_G17S;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(16, AGX_SIZE_32);
      agx_instr *br1 = agx_if_icmp(b, u, r, 1, AGX_ICOND_SLT, false, NULL);
      agx_instr *br2 = agx_if_icmp(b, u, agx_immediate(0), 1, AGX_ICOND_UEQ, false, NULL);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(br1->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(br1->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(br1->icond, AGX_ICOND_SGT);
      EXPECT_EQ(br2->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(br2->src[1].type, AGX_INDEX_IMMEDIATE);
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, M5FloatUniformNegCanonicalization)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;

   /* (-r) * u + r2 stays native directly without copying u. */
   {
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index y = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(4, AGX_SIZE_32);
      agx_instr *I = agx_ffma_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                 agx_neg(x), u, y);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(I->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_TRUE(I->src[0].neg);
      EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_FALSE(I->src[1].neg);
      EXPECT_EQ(I->src[2].type, AGX_INDEX_NORMAL);
   }

   /* (-r) * (-u) stays native directly without copying u. */
   {
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(4, AGX_SIZE_32);
      agx_instr *I = agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                 agx_neg(x), agx_neg(u));
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(I->op, AGX_OPCODE_FMUL);
      EXPECT_EQ(I->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM);
   }

   /* Unsaturated r * (-u) stays native as fmul without copying u or rewriting to ffma. */
   {
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(4, AGX_SIZE_32);
      agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), x, agx_neg(u));
      agx_lower_uniform_sources(b->shader);
      unsigned movs = 0, fmuls = 0;
      agx_foreach_instr_global(b->shader, I) {
         movs += I->op == AGX_OPCODE_MOV;
         if (I->op == AGX_OPCODE_FMUL) {
            fmuls++;
            EXPECT_EQ(I->src[0].type, AGX_INDEX_NORMAL);
            EXPECT_FALSE(I->src[0].neg);
            EXPECT_EQ(I->src[1].type, AGX_INDEX_UNIFORM);
            EXPECT_TRUE(I->src[1].neg);
         }
      }
      EXPECT_EQ(movs, 0u);
      EXPECT_EQ(fmuls, 1u);
   }

   /* Exact fadd(u, -r) stays native directly without copying u. */
   {
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(4, AGX_SIZE_32);
      agx_index d = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *add = agx_fadd_to(b, d, u, agx_neg(x));
      add->no_signed_zero = false;
      agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), agx_abs(d), agx_negzero());
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(add->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_FALSE(add->src[0].neg);
      EXPECT_EQ(add->src[1].type, AGX_INDEX_NORMAL);
      EXPECT_TRUE(add->src[1].neg);
   }

   ralloc_free(mem);
}

TEST(AGX3UniformALU, M5UniformDifferenceKeepsUnsignedAddInput)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;

   agx_index x = agx_temp(b->shader, AGX_SIZE_32);
   agx_index u = agx_uniform(4, AGX_SIZE_32);
   agx_index d = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *add = agx_fadd_to(b, d, u, agx_neg(x));
   add->no_signed_zero = true;

   /* The .abs modifier selects unsigned arithmetic for IADD.sat. */
   agx_instr *use = agx_iadd_to(b, agx_temp(b->shader, AGX_SIZE_32),
                               agx_abs(d), agx_abs(agx_immediate(1)), 0);
   use->saturate = true;
   agx_lower_uniform_sources(b->shader);

   EXPECT_TRUE(agx_is_equiv(add->src[1], x));
   EXPECT_TRUE(add->src[1].neg);
   EXPECT_TRUE(agx_is_equiv(use->src[0], d));
   EXPECT_TRUE(use->src[0].abs);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, AGX3BMultiBlockTexturePublicationFusion)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;

   /* Create a two-block CFG so list_length(&ctx->blocks) > 1. */
   agx_block *b0 = b->cursor.block;
   agx_block *b1 = agx_test_block(b->shader);
   agx_block_add_successor(b0, b1);

   b->cursor = agx_after_block(b0);
   agx_index r0 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index r1 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index r2 = agx_temp(b->shader, AGX_SIZE_32);
   agx_mov_imm_to(b, r0, 0x3f800000);
   agx_mov_imm_to(b, r1, 0x40000000);
   agx_mov_imm_to(b, r2, 0x40400000);

   /* Inside b1, fuse an FADD + PERSP_MUL_AGX3 coordinate pair into a scalar
    * texture publication without staging copies. */
   b->cursor = agx_after_block(b1);
   agx_index u = agx_temp(b->shader, AGX_SIZE_32);
   agx_index v = agx_temp(b->shader, AGX_SIZE_32);
   agx_instr *add = agx_fadd_to(b, u, r0, r1);
   agx_instr *pmul = agx_persp_mul_agx3_to(b, v, r0, r2, 2);
   agx_instr *pub =
      agx_publish_texture_scalar_agx3(b, u, v, agx_null(), 1);
   agx_index res = agx_get_vec_index(1, AGX_SIZE_32, 2);
   res.type = AGX_INDEX_RESOURCE;
   agx_texture_sample_to(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), res,
                         agx_immediate(0), agx_immediate(0), agx_immediate(0),
                         agx_immediate(0), agx_null(), AGX_DIM_2D,
                         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);

   EXPECT_TRUE(agx3_fuse_fma_texture_publications(b->shader));
   EXPECT_TRUE(add->agx3_tex_coord_stage);
   EXPECT_TRUE(add->agx3_tex_coord_start);
   EXPECT_TRUE(pmul->agx3_tex_coord_stage);
   EXPECT_TRUE(pub->agx3_tex_coords_staged);
   EXPECT_TRUE(agx_is_null(pub->src[0]));
   EXPECT_TRUE(agx_is_null(pub->src[1]));
   ralloc_free(mem);
}

TEST(AGX3UniformALU, Agx3bHighUniformStoreAtomicAndLateFloatPromotion)
{
   /* 1. AGX3B accepts four-half-aligned u0..u508 uniform bases for
    *    DEVICE_LOAD, DEVICE_STORE, and ATOMIC; rejects unaligned or >508. */
   for (unsigned u : {0u, 252u, 256u, 384u, 508u}) {
      EXPECT_TRUE(agx_instr_accepts_uniform(
         AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_DEVICE_LOAD, 0, u, AGX_SIZE_64));
      EXPECT_TRUE(agx_instr_accepts_uniform(
         AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_DEVICE_STORE, 1, u, AGX_SIZE_64));
      EXPECT_TRUE(agx_instr_accepts_uniform(
         AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_ATOMIC, 1, u, AGX_SIZE_64));
   }
   for (unsigned u : {2u, 254u, 258u, 510u, 512u}) {
      EXPECT_FALSE(agx_instr_accepts_uniform(
         AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_DEVICE_STORE, 1, u, AGX_SIZE_64));
      EXPECT_FALSE(agx_instr_accepts_uniform(
         AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_ATOMIC, 1, u, AGX_SIZE_64));
   }

   /* 2. Late AGX3B float promotion appends post-materialization float
    *    constants into contiguous rodata while retaining at least one GPR
    *    operand per instruction (agx3_uniform_alu legality). */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.promote_constants = true;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index c1 = agx_mov_imm(b, 32, fui(0.25f));
      agx_instr *mul = agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), x, c1);
      agx_opt_promote_constants(b->shader);
      ASSERT_EQ(mul->src[1].type, AGX_INDEX_UNIFORM);
      ASSERT_EQ(mul->src[1].value, 16u);

      /* Simulate post-materialization float immediates. */
      agx_index c2 = agx_mov_imm(b, 32, fui(0.125f));
      agx_instr *add = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), x, c2);
      agx_index c3 = agx_mov_imm(b, 32, fui(0.75f));
      agx_index c4 = agx_mov_imm(b, 32, fui(0.5f));
      agx_instr *both_const =
         agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), c3, c4);

      agx_opt_promote_m5_float_constants(b->shader);
      EXPECT_EQ(add->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(add->src[1].value, 18u);
      EXPECT_EQ(b->shader->out->rodata.base_uniform, 16u);
      /* All-constant FADD must keep at least one GPR operand. */
      EXPECT_TRUE(both_const->src[0].type == AGX_INDEX_NORMAL ||
                  both_const->src[1].type == AGX_INDEX_NORMAL);
      ralloc_free(mem);
   }

   /* 3. g17p_rodata_hint suppresses late AGX3B float promotion so split
    *    inline-blend recompiles never alter the main rodata layout. */
   {
      void *mem = ralloc_context(NULL);
      uint16_t hint_tbl[2] = {0, 0};
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.promote_constants = true;
      key.g17p_rodata_hint = hint_tbl;
      key.g17p_rodata_hint_base = 16;
      key.g17p_rodata_hint_size_16 = 2;
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index x = agx_temp(b->shader, AGX_SIZE_32);
      agx_index c = agx_mov_imm(b, 32, fui(0.375f));
      agx_instr *add = agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), x, c);
      agx_opt_promote_m5_float_constants(b->shader);
      EXPECT_EQ(add->src[1].type, AGX_INDEX_NORMAL);
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, G18gSelectAndBranchUniformCopyElimination)
{
   /* 1. G18G ICMPSEL eliminates invert_cond, canonicalizes u op r -> r op' u,
    *    and keeps maximal uniform subsets in place; 3-uniform FCMPSEL keeps 2
    *    uniforms; tied min/max keeps the uniform operand in place; while
    *    register-only FCMPSEL does not route through agx3_m5_fcmpsel_gpu1_desc. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_FRAGMENT;

      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index t = agx_temp(b->shader, AGX_SIZE_32);
      agx_index f = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u0 = agx_uniform(16, AGX_SIZE_32);
      agx_index u1 = agx_uniform(20, AGX_SIZE_32);
      agx_index u2 = agx_uniform(24, AGX_SIZE_32);

      agx_instr *inv = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                      u0, r, t, f, AGX_ICOND_ULT);
      inv->invert_cond = true;
      agx_instr *isel3 = agx_icmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                        r, u0, u1, u2, AGX_ICOND_ULT);
      agx_instr *fsel3 = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                        r, u0, u1, u2, AGX_FCOND_LT);
      agx_instr *fmin_u = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                         r, u0, r, u0, AGX_FCOND_LTN);
      agx_instr *reg_fsel = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                           r, t, r, f, AGX_FCOND_LT);
      agx_lower_uniform_sources(b->shader);

      EXPECT_FALSE(inv->invert_cond);
      EXPECT_EQ(inv->icond, AGX_ICOND_UGT);
      EXPECT_EQ(inv->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(inv->src[1].type, AGX_INDEX_UNIFORM);

      EXPECT_EQ(isel3->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(isel3->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(isel3->src[3].type, AGX_INDEX_UNIFORM);

      unsigned fsel_kept = 0;
      for (unsigned i = 0; i < 4; ++i)
         fsel_kept += fsel3->src[i].type == AGX_INDEX_UNIFORM;
      EXPECT_EQ(fsel_kept, 3u);

      EXPECT_EQ(fmin_u->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fmin_u->src[3].type, AGX_INDEX_UNIFORM);

      struct agx3_fsel32_gpu1_desc d = {};
      EXPECT_TRUE(agx3_m5_fcmpsel_gpu1_desc(b->shader, fsel3, true, &d));
      EXPECT_FALSE(agx3_m5_fcmpsel_gpu1_desc(b->shader, reg_fsel, true, &d));
      ralloc_free(mem);
   }

   /* 2. G18G IF_ICMP / WHILE_ICMP / BREAK_IF_ICMP keep aligned low uniform
    *    imm compares and canonicalize u op r -> r op' u across stages. */
   for (mesa_shader_stage stage :
        {MESA_SHADER_COMPUTE, MESA_SHADER_VERTEX, MESA_SHADER_FRAGMENT}) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = stage;

      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u = agx_uniform(16, AGX_SIZE_32);
      agx_block *target = agx_test_block(b->shader);
      agx_instr *if_u_imm =
         agx_if_icmp(b, u, agx_immediate(0), 1, AGX_ICOND_UEQ, false, target);
      agx_instr *while_u_r =
         agx_while_icmp(b, u, r, 1, AGX_ICOND_UGT, false, target);
      agx_instr *brk_r_u =
         agx_break_if_icmp(b, r, u, 1, 0, AGX_ICOND_ULT, target);
      agx_lower_uniform_sources(b->shader);

      EXPECT_EQ(if_u_imm->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(if_u_imm->src[1].type, AGX_INDEX_IMMEDIATE);

      EXPECT_EQ(while_u_r->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(while_u_r->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(while_u_r->icond, AGX_ICOND_ULT);

      EXPECT_EQ(brk_r_u->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(brk_r_u->src[1].type, AGX_INDEX_UNIFORM);
      ralloc_free(mem);
   }

   /* 3. G18G compute FCMPSEL keeps already-uniform operands in place even
    *    though constant promotion skips compute FCMPSEL float immediates. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index r = agx_temp(b->shader, AGX_SIZE_32);
      agx_index u0 = agx_uniform(16, AGX_SIZE_32);
      agx_instr *fmin_u = agx_fcmpsel_to(b, agx_temp(b->shader, AGX_SIZE_32),
                                         r, u0, r, u0, AGX_FCOND_LTN);
      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(fmin_u->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(fmin_u->src[3].type, AGX_INDEX_UNIFORM);
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, Agx3CollectKeepsAligned32BitUniforms)
{
   /* Constant promotion must still see AGX_OPCODE_COLLECT as false on AGX3 so
    * mov_imm constants are not newly promoted into uniform-file moves, while
    * AGX2 retains its existing !is_64 acceptance. */
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX2,
                                         AGX_OPCODE_COLLECT, 0, 16,
                                         AGX_SIZE_32));
   for (enum agx_isa_encoding enc :
        {AGX_ISA_ENCODING_AGX3B, AGX_ISA_ENCODING_AGX3C}) {
      EXPECT_FALSE(agx_instr_accepts_uniform(enc, AGX_OPCODE_COLLECT, 0, 16,
                                             AGX_SIZE_32));
      EXPECT_FALSE(agx_instr_accepts_uniform(enc, AGX_OPCODE_COLLECT, 0, 272,
                                             AGX_SIZE_32));
   }

   struct Target {
      enum agx_chip chip;
      const char *name;
   };
   const Target targets[] = {
      {AGX_CHIP_G17P, "AGX3B/G17P"},
      {AGX_CHIP_G17S, "AGX3C/G17S"},
      {AGX_CHIP_G18G, "AGX3C/G18G"},
   };

   /* 1. Aligned 32-bit uniform sources across both low and upper uniform banks
    *    stay directly on AGX_OPCODE_COLLECT across agx_lower_uniform_sources()
    *    and pack cleanly through RA + agx3_pack_binary() with zero extra temp
    *    copies before the collect. */
   for (const Target &t : targets) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, t.chip);

      agx_shader_info info = {};
      nir_shader nir = {};
      nir.info.stage = MESA_SHADER_COMPUTE;
      agx_builder *b = agx_test_builder(mem);
      b->shader->nir = &nir;
      b->shader->key = &key;
      b->shader->out = &info;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index r0 = agx_mov_imm(b, 32, 0x3f800000);
      agx_index r1 = agx_mov_imm(b, 32, 0x40000000);
      agx_index u_low = agx_uniform(16, AGX_SIZE_32);
      agx_index u_high = agx_uniform(510, AGX_SIZE_32);
      agx_index vec = agx_vec_temp(b->shader, AGX_SIZE_32, 4);
      agx_instr *col = agx_collect_to(b, vec, 4);
      col->src[0] = r0;
      col->src[1] = u_low;
      col->src[2] = r1;
      col->src[3] = u_high;
      agx_device_store(b, vec, base, agx_immediate(0), AGX_FORMAT_I32, 0xf, 0,
                       0);
      agx_stop(b);

      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(col->src[1].type, AGX_INDEX_UNIFORM) << t.name;
      EXPECT_EQ(col->src[1].value, 16u) << t.name;
      EXPECT_EQ(col->src[3].type, AGX_INDEX_UNIFORM) << t.name;
      EXPECT_EQ(col->src[3].value, 510u) << t.name;

      unsigned pre_ra_movs = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_MOV)
            pre_ra_movs++;
      }
      EXPECT_EQ(pre_ra_movs, 0u) << t.name;

      agx_dce(b->shader, true);
      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed) << t.name;
      agx_lower_pseudo(b->shader);
      agx_opt_register_cache(b->shader);

      unsigned post_ra_uniform_movs = 0;
      agx_foreach_instr_global(b->shader, I) {
         if (I->op == AGX_OPCODE_BITOP &&
             (I->truth_table & 0xfu) == 0xau &&
             I->src[0].type == AGX_INDEX_UNIFORM)
            post_ra_uniform_movs++;
      }
      EXPECT_EQ(post_ra_uniform_movs, 2u) << t.name;

      agx_lower_pseudo(b->shader);
   agx_opt_register_cache(b->shader);
   struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      EXPECT_TRUE(agx3_pack_binary(b->shader, &bin))
         << t.name << ": " << agx3_last_pack_refusal();
      util_dynarray_fini(&bin);
      ralloc_free(mem);
   }

   /* 2. 16-bit uniforms and unaligned 32-bit uniforms still materialize before
    *    the collect on AGX3B/AGX3C so half-uniform split/extract contracts are
    *    preserved. */
   for (const Target &t : targets) {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      agx_device_key_set_target(&key.dev, t.chip);

      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index h0 = agx_mov_imm(b, 16, 1);
      agx_index uh = agx_uniform(17, AGX_SIZE_16);
      agx_index hvec = agx_vec_temp(b->shader, AGX_SIZE_16, 2);
      agx_instr *hcol = agx_collect_to(b, hvec, 2);
      hcol->src[0] = h0;
      hcol->src[1] = uh;

      agx_index w0 = agx_mov_imm(b, 32, 1);
      agx_index u_odd = agx_uniform(17, AGX_SIZE_32);
      agx_index wvec = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
      agx_instr *wcol = agx_collect_to(b, wvec, 2);
      wcol->src[0] = w0;
      wcol->src[1] = u_odd;

      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(hcol->src[1].type, AGX_INDEX_NORMAL) << t.name;
      EXPECT_EQ(wcol->src[1].type, AGX_INDEX_NORMAL) << t.name;
      ralloc_free(mem);
   }
}

TEST(AGX3UniformALU, Agx3BIselAndCfIcmpHighUniforms)
{
   /* 1. AGX3B ICMPSEL keeps upper-bank 32-bit uniform select arms (256..510)
    *    in place and packs natively. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;

      agx_shader_info info = {};
      nir_shader nir = {};
      nir.info.stage = MESA_SHADER_COMPUTE;
      agx_builder *b = agx_test_builder(mem);
      b->shader->nir = &nir;
      b->shader->key = &key;
      b->shader->out = &info;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index base = agx_uniform(0, AGX_SIZE_64);
      agx_index cond_v = agx_mov_imm(b, 32, 7);
      agx_index u_hi_t = agx_uniform(260, AGX_SIZE_32);
      agx_index u_hi_f = agx_uniform(510, AGX_SIZE_32);
      agx_index sel = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *isel_I = agx_icmpsel_to(b, sel, cond_v, agx_immediate(0),
                                         u_hi_t, u_hi_f, AGX_ICOND_UEQ);
      agx_device_store(b, sel, base, agx_immediate(4), AGX_FORMAT_I32, 0x1, 0, 0);
      agx_stop(b);

      agx_lower_uniform_sources(b->shader);
      EXPECT_EQ(isel_I->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(isel_I->src[2].value, 260u);
      EXPECT_EQ(isel_I->src[3].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(isel_I->src[3].value, 510u);

      agx_dce(b->shader, true);
      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      agx_lower_pseudo(b->shader);
      agx_opt_register_cache(b->shader);

      struct util_dynarray bin = UTIL_DYNARRAY_INIT;
      EXPECT_TRUE(agx3_pack_binary(b->shader, &bin))
         << agx3_last_pack_refusal();
      util_dynarray_fini(&bin);
      ralloc_free(mem);
   }

   /* 2. AGX3B IF_ICMP keeps upper-bank 32-bit uniform comparands (256..510)
    *    for both `u op r` (canonicalized to `r op' u`) and `u op imm8`. */
   {
      void *mem = ralloc_context(NULL);
      agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;

      agx_builder *b = agx_test_builder(mem);
      b->shader->key = &key;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index r = agx_mov_imm(b, 32, 7);
      agx_instr *if1 = agx_if_icmp(b, agx_uniform(260, AGX_SIZE_32), r, 1,
                                   AGX_ICOND_ULT, false, NULL);
      agx_instr *if2 = agx_if_icmp(b, agx_uniform(510, AGX_SIZE_32),
                                   agx_immediate(3), 1, AGX_ICOND_UEQ, false,
                                   NULL);
      agx_lower_uniform_sources(b->shader);

      /* if1 canonicalized `u260 < r` -> `r > u260` without copying u260. */
      EXPECT_EQ(if1->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(if1->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(if1->src[1].value, 260u);
      EXPECT_EQ(if1->icond, AGX_ICOND_UGT);

      /* if2 kept `u510 == 3` in place. */
      EXPECT_EQ(if2->src[0].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(if2->src[0].value, 510u);
      EXPECT_EQ(if2->src[1].type, AGX_INDEX_IMMEDIATE);
      ralloc_free(mem);
   }
}


TEST(AGX3UniformALU, Agx3bHalfUniformModifiersAndSaturate)
{
   for (auto op : {AGX3_UNIFORM_FADD, AGX3_UNIFORM_FMUL, AGX3_UNIFORM_FMA}) {
      for (unsigned u : {0u, 1u, 255u, 256u, 511u}) {
         for (bool sat : {false, true}) {
            for (unsigned mod = 0; mod < 4; ++mod) {
               const bool u_abs = mod & 1;
               const bool u_neg = (mod >> 1) & 1;
               agx3_uniform_float_src src[3] = {};
               src[0].kind = AGX3_FLOAT_REGISTER;
               src[0].value = 3;
               src[0].abs = !u_abs;
               src[0].neg = !u_neg;
               src[1].kind = AGX3_FLOAT_UNIFORM;
               src[1].value = u;
               src[1].abs = u_abs;
               src[1].neg = u_neg;
               if (op == AGX3_UNIFORM_FMA) {
                  src[2].kind = AGX3_FLOAT_UNIFORM;
                  src[2].value = u ^ 1u;
                  src[2].abs = u_neg;
                  src[2].neg = u_abs;
               }
               for (unsigned wait : {0u, 1u, 32u, 63u}) {
                  uint8_t bytes[16], length = 0;
                  ASSERT_TRUE(agx3_uniform_half_encode(
                     AGX_ISA_ENCODING_AGX3B, op, 1, src, sat, true, wait, bytes,
                     &length))
                     << "op=" << op << " u=" << u << " sat=" << sat
                     << " mod=" << mod << " wait=" << wait;
                  EXPECT_GE(length, 6u);
                  EXPECT_LE(length, 12u);
               }
            }
         }
      }
   }

   /* M5 also natively encodes half uniform ALU with modifiers and saturate. */
   agx3_uniform_float_src src[3] = {};
   src[0].kind = AGX3_FLOAT_REGISTER;
   src[0].value = 2;
   src[1].kind = AGX3_FLOAT_UNIFORM;
   src[1].value = 12;
   src[1].neg = true;
   uint8_t bytes[16], length = 0;
   EXPECT_TRUE(agx3_uniform_half_encode(AGX_ISA_ENCODING_AGX3C,
                                        AGX3_UNIFORM_FADD, 0, src, true, false,
                                        0, bytes, &length));
}

TEST(AGX3UniformALU, Agx3bF32UniformAbsNegAllSlots)
{
   for (auto op : {AGX3_UNIFORM_FADD, AGX3_UNIFORM_FMUL, AGX3_UNIFORM_FMA}) {
      const unsigned nsrc = op == AGX3_UNIFORM_FMA ? 3u : 2u;
      for (unsigned uslot = 0; uslot < nsrc; ++uslot) {
         for (unsigned u : {0u, 14u, 254u, 256u, 510u}) {
            for (bool sat : {false, true}) {
               for (unsigned mod = 1; mod < 4; ++mod) {
                  agx3_uniform_float_src src[3] = {};
                  for (unsigned s = 0; s < nsrc; ++s) {
                     if (s == uslot) {
                        src[s].kind = AGX3_FLOAT_UNIFORM;
                        src[s].value = u;
                        src[s].abs = mod & 1;
                        src[s].neg = (mod >> 1) & 1;
                     } else {
                        src[s].kind = AGX3_FLOAT_REGISTER;
                        src[s].value = 2 * (s + 1);
                     }
                  }
                  uint8_t bytes[16], length = 0;
                  ASSERT_TRUE(agx3_uniform_float_encode(
                     AGX_ISA_ENCODING_AGX3B, op, 0, src, sat, false, 0, bytes,
                     &length))
                     << "op=" << op << " uslot=" << uslot << " u=" << u
                     << " sat=" << sat << " mod=" << mod;
                  EXPECT_LE(length, 12u);
               }
            }
         }
      }
   }

   /* Mixed-width half uniform inside f32 op stays plain on AGX3B. */
   agx3_uniform_float_src mixed[3] = {};
   mixed[0].kind = AGX3_FLOAT_REGISTER;
   mixed[0].value = 2;
   mixed[1].kind = AGX3_FLOAT_UNIFORM;
   mixed[1].value = 13;
   mixed[1].half = true;
   mixed[1].abs = true;
   uint8_t bytes[16], length = 0;
   EXPECT_FALSE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B,
                                          AGX3_UNIFORM_FADD, 0, mixed, false,
                                          false, 0, bytes, &length));
   mixed[1].abs = false;
   mixed[1].neg = true;
   EXPECT_FALSE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3B,
                                          AGX3_UNIFORM_FADD, 0, mixed, false,
                                          false, 0, bytes, &length));

   /* M5 also natively encodes abs on same-width uniform operands, while
    * keeping mixed-width half uniforms plain. */
   agx3_uniform_float_src m5[3] = {};
   m5[0].kind = AGX3_FLOAT_REGISTER;
   m5[0].value = 2;
   m5[1].kind = AGX3_FLOAT_UNIFORM;
   m5[1].value = 12;
   m5[1].abs = true;
   EXPECT_TRUE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C,
                                         AGX3_UNIFORM_FADD, 0, m5, false,
                                         false, 0, bytes, &length));
   EXPECT_FALSE(agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C,
                                          AGX3_UNIFORM_FADD, 0, mixed, false,
                                          false, 0, bytes, &length));
}

TEST(AGX3UniformALU, M5F32AndF16ModifiersAndAgx3dTranscode)
{
   for (bool half : {false, true}) {
      for (auto op : {AGX3_UNIFORM_FADD, AGX3_UNIFORM_FMUL, AGX3_UNIFORM_FMA}) {
         const unsigned nsrc = op == AGX3_UNIFORM_FMA ? 3u : 2u;
         const enum agx3_mnemonic mn =
            half ? (op == AGX3_UNIFORM_FMA    ? AGX3_MN_f16fma
                    : op == AGX3_UNIFORM_FMUL ? AGX3_MN_f16mul
                                              : AGX3_MN_f16add)
                 : (op == AGX3_UNIFORM_FMA    ? AGX3_MN_f32fma
                    : op == AGX3_UNIFORM_FMUL ? AGX3_MN_f32mul
                                              : AGX3_MN_f32add);
         for (unsigned uslot = 0; uslot < nsrc; ++uslot) {
            for (bool sat : {false, true}) {
               for (uint8_t wait : {(uint8_t)0x0, (uint8_t)0x80, (uint8_t)0xa5}) {
                  SCOPED_TRACE(testing::Message()
                               << "half=" << half << " op=" << op
                               << " uslot=" << uslot << " sat=" << sat
                               << " wait=0x" << std::hex << (unsigned)wait);
                  agx3_uniform_float_src src[3] = {};
                  for (unsigned s = 0; s < nsrc; ++s) {
                     if (s == uslot) {
                        src[s].kind = AGX3_FLOAT_UNIFORM;
                        src[s].value = half ? 511 : 508;
                        src[s].abs = true;
                        src[s].neg = (s & 1) != 0;
                     } else {
                        src[s].kind = AGX3_FLOAT_REGISTER;
                        src[s].value = half ? (3 + s) : (2 * (s + 1));
                        src[s].neg = true;
                     }
                  }
                  uint8_t bytes[16] = {}, length = 0;
                  bool ok =
                     half ? agx3_uniform_half_encode(AGX_ISA_ENCODING_AGX3C, op,
                                                     5, src, sat, false, wait,
                                                     bytes, &length)
                          : agx3_uniform_float_encode(AGX_ISA_ENCODING_AGX3C, op,
                                                      4, src, sat, false, wait,
                                                      bytes, &length);
                  ASSERT_TRUE(ok);
                  ASSERT_GT(length, 0u);
                  uint64_t f_c[AGX3_MAX_FIELDS] = {};
                  ASSERT_GE(agx3_decode(&agx3c_table, bytes, length, mn, f_c), 0);
                  EXPECT_EQ(f_c[14], sat ? 1u : 0u);

                  struct util_dynarray bin;
                  util_dynarray_init(&bin, NULL);
                  memcpy(util_dynarray_grow_bytes(&bin, 1, length), bytes, length);
                  const char *why = nullptr;
                  unsigned fail_offset = 0;
                  EXPECT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &fail_offset))
                     << (why ? why : "unknown");
                  uint64_t f_d[AGX3_MAX_FIELDS] = {};
                  ASSERT_GE(agx3_decode(&agx3d_table, (const uint8_t *)bin.data,
                                        bin.size, mn, f_d),
                            0);
                  EXPECT_EQ(f_d[14], sat ? 1u : 0u);
                  util_dynarray_fini(&bin);
               }
            }
         }
      }
   }
}

TEST(AGX3UniformALU, Agx3bLoweringKeepsModifiedUniformFloatAndHalf)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_COMPUTE;

   agx_index r32 = agx_temp(b->shader, AGX_SIZE_32);
   agx_index r16 = agx_temp(b->shader, AGX_SIZE_16);
   agx_mov_imm_to(b, r32, 0x3f800000);
   agx_mov_imm_to(b, r16, 0x3c00);

   agx_instr *fadd_sub =
      agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), r32,
                  agx_neg(agx_uniform(300, AGX_SIZE_32)));
   agx_instr *fadd_abs =
      agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), r32,
                  agx_abs(agx_uniform(302, AGX_SIZE_32)));
   agx_instr *fmul_abs =
      agx_fmul_to(b, agx_temp(b->shader, AGX_SIZE_32), r32,
                  agx_neg(agx_abs(agx_uniform(304, AGX_SIZE_32))));
   agx_instr *hadd_sat =
      agx_hadd_to(b, agx_temp(b->shader, AGX_SIZE_16), agx_neg(r16),
                  agx_abs(agx_uniform(307, AGX_SIZE_16)));
   hadd_sat->saturate = true;
   agx_instr *hfma_sat =
      agx_hfma_to(b, agx_temp(b->shader, AGX_SIZE_16), r16,
                  agx_neg(agx_uniform(309, AGX_SIZE_16)),
                  agx_abs(agx_uniform(311, AGX_SIZE_16)));
   hfma_sat->saturate = true;
   /* Mixed-width half uniform with abs in f32 op must still materialize. */
   agx_instr *mixed_abs =
      agx_fadd_to(b, agx_temp(b->shader, AGX_SIZE_32), r32,
                  agx_abs(agx_uniform(15, AGX_SIZE_16)));

   agx_lower_uniform_sources(b->shader);

   EXPECT_EQ(fadd_sub->op, AGX_OPCODE_FADD);
   EXPECT_EQ(fadd_sub->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_TRUE(fadd_sub->src[1].neg);
   EXPECT_EQ(fadd_abs->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_TRUE(fadd_abs->src[1].abs);
   EXPECT_EQ(fmul_abs->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_TRUE(fmul_abs->src[1].abs);
   EXPECT_TRUE(fmul_abs->src[1].neg);
   EXPECT_EQ(hadd_sat->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_TRUE(hadd_sat->saturate);
   EXPECT_EQ(hfma_sat->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(hfma_sat->src[2].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(mixed_abs->src[1].type, AGX_INDEX_UNIFORM);

   ralloc_free(mem);
}

TEST(AGX3UniformALU, Agx3bStageCopyUniformEncode)
{
   const uint16_t dests[] = {0, 2, 126, 128, 254};
   const uint16_t uniforms[] = {0, 2, 254, 256, 300, 510};
   const uint16_t waits[] = {0, 1, 0x15, 0x3f};

   for (uint16_t dest : dests) {
      for (uint16_t u : uniforms) {
         for (uint8_t slot = 1; slot <= 6; ++slot) {
            for (uint16_t wait : waits) {
               uint8_t bytes[AGX3_STAGE_MAX_LENGTH] = {0};
               uint8_t len = 0;
               ASSERT_TRUE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, dest,
                                                   u, slot, wait, bytes, &len))
                  << "dest=" << dest << " u=" << u << " slot=" << (int)slot
                  << " wait=" << wait;
               EXPECT_TRUE(len == 4 || len == 10)
                  << "dest=" << dest << " u=" << u << " slot=" << (int)slot
                  << " wait=" << wait << " len=" << (int)len;
               if (wait == 0x3f) {
                  EXPECT_EQ(len, 10u);
               }
               if (wait != 0) {
                  uint8_t b0[AGX3_STAGE_MAX_LENGTH] = {0};
                  uint8_t l0 = 0;
                  ASSERT_TRUE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B,
                                                      dest, u, slot, 0, b0,
                                                      &l0));
                  EXPECT_TRUE(len != l0 || memcmp(bytes, b0, len) != 0)
                     << "wait=" << wait << " produced identical bytes to wait=0";
               }
            }
         }
      }
   }

   /* AGX3C supports slots 1..8 and 8-bit wait masks. */
   for (uint8_t slot : {uint8_t(1), uint8_t(6), uint8_t(8)}) {
      for (uint16_t wait : {uint16_t(0), uint16_t(0x01), uint16_t(0x80),
                            uint16_t(0xa5), uint16_t(0xff)}) {
         uint8_t cbytes[AGX3_STAGE_MAX_LENGTH] = {0};
         uint8_t clen = 0;
         ASSERT_TRUE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3C, 8, 300,
                                             slot, wait, cbytes, &clen));
         uint64_t fields[AGX3_MAX_FIELDS];
         memset(fields, 0xff, sizeof(fields));
         ASSERT_GE(agx3_decode(&agx3c_table, cbytes, clen, AGX3_MN_copy, fields),
                   0);
         EXPECT_EQ(fields[9], 5u);
         EXPECT_EQ(fields[5], 8u);
         EXPECT_EQ(fields[12], slot);
         EXPECT_EQ(fields[17], 300u);
         for (unsigned i = 0; i < 8; ++i) {
            const uint64_t got =
               fields[30 + i] == UINT64_MAX ? 0u : fields[30 + i];
            EXPECT_EQ(got, (uint64_t)((wait >> i) & 1u));
         }
      }
   }

   uint8_t bytes[AGX3_STAGE_MAX_LENGTH] = {0};
   uint8_t len = 0;
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3C, 0, 0, 9, 0,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3C, 0, 0, 1, 0x100,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX2, 0, 0, 1, 0,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 1, 0, 1, 0,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 256, 0, 1, 0,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 0, 1, 1, 0,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 0, 512, 1, 0,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 0, 0, 0, 0,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 0, 0, 7, 0,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 0, 0, 1, 0x40,
                                        bytes, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 0, 0, 1, 0,
                                        NULL, &len));
   EXPECT_FALSE(agx3_stage_copy_uniform(AGX_ISA_ENCODING_AGX3B, 0, 0, 1, 0,
                                        bytes, NULL));
}

TEST(AGX3UniformALU, Agx3bStVaryUniformLoweringAndAccepts)
{
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                         AGX_OPCODE_ST_VARY, 1, 0, AGX_SIZE_32));
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                         AGX_OPCODE_ST_VARY, 1, 510,
                                         AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                          AGX_OPCODE_ST_VARY, 1, 1,
                                          AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                          AGX_OPCODE_ST_VARY, 1, 512,
                                          AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                          AGX_OPCODE_ST_VARY, 1, 0,
                                          AGX_SIZE_16));
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C,
                                         AGX_OPCODE_ST_VARY, 1, 0,
                                         AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C,
                                          AGX_OPCODE_ST_VARY, 1, 1,
                                          AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C,
                                          AGX_OPCODE_ST_VARY, 1, 512,
                                          AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX2,
                                          AGX_OPCODE_ST_VARY, 1, 0,
                                          AGX_SIZE_32));

   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_VERTEX;

   agx_instr *low_u =
      agx_st_vary(b, agx_immediate(0), agx_uniform(12, AGX_SIZE_32));
   agx_instr *high_u =
      agx_st_vary(b, agx_immediate(1), agx_uniform(508, AGX_SIZE_32));
   agx_instr *unlinked_u =
      agx_st_vary(b, agx_uniform(4, AGX_SIZE_16), agx_uniform(300, AGX_SIZE_32));
   agx_instr *neg_u =
      agx_st_vary(b, agx_immediate(2), agx_neg(agx_uniform(14, AGX_SIZE_32)));
   agx_instr *odd_u =
      agx_st_vary(b, agx_immediate(3), agx_uniform(13, AGX_SIZE_32));
   agx_index oob_idx = agx_uniform(510, AGX_SIZE_32);
   oob_idx.value = 512;
   agx_instr *oob_u = agx_st_vary(b, agx_immediate(4), oob_idx);

   agx_lower_uniform_sources(b->shader);

   EXPECT_EQ(low_u->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(low_u->src[1].value, 12u);
   EXPECT_EQ(high_u->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(high_u->src[1].value, 508u);
   EXPECT_EQ(unlinked_u->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(unlinked_u->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(neg_u->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(odd_u->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(oob_u->src[1].type, AGX_INDEX_UNIFORM);

   /* AGX3C also retains aligned ST_VARY src[1] uniforms for direct staging. */
   agx_shader_key m5_key = {};
   m5_key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   m5_key.dev.chip = AGX_CHIP_G17G;
   agx_builder *b_m5 = agx_test_builder(mem);
   b_m5->shader->key = &m5_key;
   b_m5->shader->stage = MESA_SHADER_VERTEX;
   agx_instr *m5_st =
      agx_st_vary(b_m5, agx_immediate(0), agx_uniform(12, AGX_SIZE_32));
   agx_instr *m5_neg =
      agx_st_vary(b_m5, agx_immediate(1), agx_neg(agx_uniform(14, AGX_SIZE_32)));
   agx_lower_uniform_sources(b_m5->shader);
   EXPECT_EQ(m5_st->src[1].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(m5_st->src[1].value, 12u);
   EXPECT_NE(m5_neg->src[1].type, AGX_INDEX_UNIFORM);

   ralloc_free(mem);
}

TEST(AGX3UniformALU, Agx3bStVaryUniformBinaryPack)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   /* Direct uniform staging: 6 terminal outputs (low + high bank uniforms). */
   agx_builder *b_direct = agx_test_builder(mem);
   b_direct->shader->key = &key;
   b_direct->shader->stage = MESA_SHADER_VERTEX;
   for (unsigned i = 0; i < 6; ++i) {
      uint16_t u = i < 3 ? (uint16_t)(10 + 2 * i) : (uint16_t)(300 + 2 * i);
      agx_st_vary(b_direct, agx_immediate(i), agx_uniform(u, AGX_SIZE_32));
   }
   agx_stop(b_direct);

   struct util_dynarray bin_direct = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_direct->shader, &bin_direct));
   EXPECT_GT(bin_direct.size, 0u);

   /* Baseline GPR staging: mov rK, uN + st_vary i, rK. */
   agx_builder *b_gpr = agx_test_builder(mem);
   b_gpr->shader->key = &key;
   b_gpr->shader->stage = MESA_SHADER_VERTEX;
   for (unsigned i = 0; i < 6; ++i) {
      uint16_t u = i < 3 ? (uint16_t)(10 + 2 * i) : (uint16_t)(300 + 2 * i);
      agx_bitop_to(b_gpr, agx_register(2 * i, AGX_SIZE_32),
                   agx_uniform(u, AGX_SIZE_32), agx_zero(), 0xa);
   }
   for (unsigned i = 0; i < 6; ++i) {
      agx_st_vary(b_gpr, agx_immediate(i), agx_register(2 * i, AGX_SIZE_32));
   }
   agx_stop(b_gpr);

   struct util_dynarray bin_gpr = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_gpr->shader, &bin_gpr));
   EXPECT_LT(bin_direct.size, bin_gpr.size);

   /* Unlinked vertex output: uniform 16-bit index + high-bank uniform value. */
   agx_builder *b_unlinked = agx_test_builder(mem);
   b_unlinked->shader->key = &key;
   b_unlinked->shader->stage = MESA_SHADER_VERTEX;
   agx_st_vary(b_unlinked, agx_uniform(4, AGX_SIZE_16),
               agx_uniform(508, AGX_SIZE_32));
   agx_stop(b_unlinked);

   struct util_dynarray bin_unlinked = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_unlinked->shader, &bin_unlinked));
   EXPECT_GT(bin_unlinked.size, 0u);

   util_dynarray_fini(&bin_direct);
   util_dynarray_fini(&bin_gpr);
   util_dynarray_fini(&bin_unlinked);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, Agx3bStageClrEncode)
{
   const uint16_t dests[] = {0, 2, 126, 128, 254, 4096, 8190};
   const uint16_t waits[] = {0, 1, 2, 3, 4, 8, 16, 32, 0x05, 0x15, 0x3f};

   for (uint16_t dest : dests) {
      for (uint8_t slot = 0; slot <= 6; ++slot) {
         for (bool kill : {false, true}) {
            for (uint16_t wait : waits) {
               uint8_t bytes[AGX3_STAGE_MAX_LENGTH] = {0};
               uint8_t len = 0;
               ASSERT_TRUE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3B, dest, kill,
                                          slot, wait, bytes, &len))
                  << "dest=" << dest << " slot=" << (int)slot
                  << " kill=" << kill << " wait=" << wait;

               const bool compact_wait =
                  wait == 0 || wait == 3 || (wait & (wait - 1)) == 0;
               const bool expect_ep0 =
                  dest < 128 && slot == 1 && !kill && compact_wait;
               EXPECT_EQ(len, expect_ep0 ? 4u : 10u)
                  << "dest=" << dest << " slot=" << (int)slot
                  << " kill=" << kill << " wait=" << wait;

               uint64_t fields[AGX3_MAX_FIELDS] = {0};
               int32_t form = agx3_decode(&agx3b_table, bytes, len, AGX3_MN_clr,
                                          fields);
               ASSERT_GE(form, 0);
               EXPECT_EQ(agx3b_table.forms[form].ep, expect_ep0 ? 0u : 1u);
               EXPECT_EQ(fields[9], 5u);
               EXPECT_EQ(fields[10], 2u);
               EXPECT_EQ(fields[5], dest);
               EXPECT_EQ(fields[12], slot);
               EXPECT_EQ(fields[13], kill ? 1u : 0u);
               for (unsigned i = 0; i < 6; ++i)
                  EXPECT_EQ(fields[16 + i], (wait >> i) & 1u);
            }
         }
      }
   }

   /* AGX3C supports slots 1..8 and 8-bit wait masks. */
   for (uint8_t slot : {uint8_t(1), uint8_t(6), uint8_t(8)}) {
      for (uint16_t wait : {uint16_t(0), uint16_t(0x01), uint16_t(0x80),
                            uint16_t(0xff)}) {
         uint8_t cbytes[AGX3_STAGE_MAX_LENGTH] = {0};
         uint8_t clen = 0;
         ASSERT_TRUE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3C, 6, false, slot,
                                    wait, cbytes, &clen));
         uint64_t fields[AGX3_MAX_FIELDS];
         memset(fields, 0xff, sizeof(fields));
         ASSERT_GE(agx3_decode(&agx3c_table, cbytes, clen, AGX3_MN_clr, fields),
                   0);
         EXPECT_EQ(fields[9], 5u);
         EXPECT_EQ(fields[5], 6u);
         EXPECT_EQ(fields[12], slot);
         for (unsigned i = 0; i < 8; ++i) {
            const uint64_t got =
               fields[16 + i] == UINT64_MAX ? 0u : fields[16 + i];
            EXPECT_EQ(got, (uint64_t)((wait >> i) & 1u));
         }
      }
   }

   uint8_t bytes[AGX3_STAGE_MAX_LENGTH] = {0};
   uint8_t len = 0;
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3C, 0, false, 0, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3C, 0, false, 9, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3C, 0, false, 1, 0x100, bytes, &len));
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX2, 0, false, 1, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3B, 1, false, 1, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3B, 8192, false, 1, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3B, 0, false, 7, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3B, 0, false, 1, 0x40, bytes, &len));
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3B, 0, false, 1, 0, NULL, &len));
   EXPECT_FALSE(agx3_stage_clr(AGX_ISA_ENCODING_AGX3B, 0, false, 1, 0, bytes, NULL));
}

TEST(AGX3UniformALU, Agx3bStageLdimmEncode)
{
   const uint16_t dests[] = {0, 2, 126, 128, 254, 4096, 8190};
   const uint32_t values[] = {
      0x3f800000u, /* 1.0f */
      0xbf800000u, /* -1.0f */
      0x3f000000u, /* 0.5f */
      0xdeadbeefu,
      0x00000001u,
      0xffffffffu,
   };
   const uint16_t waits[] = {0, 1, 0x15, 0x3f};

   for (uint16_t dest : dests) {
      for (uint32_t val : values) {
         for (uint8_t slot = 0; slot <= 6; ++slot) {
            for (bool kill : {false, true}) {
               for (uint16_t wait : waits) {
                  uint8_t bytes[AGX3_STAGE_MAX_LENGTH] = {0};
                  uint8_t len = 0;
                  ASSERT_TRUE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3B, dest,
                                               val, kill, slot, wait, bytes,
                                               &len))
                     << "dest=" << dest << " val=" << std::hex << val
                     << std::dec << " slot=" << (int)slot << " kill=" << kill
                     << " wait=" << wait;
                  EXPECT_EQ(len, 10u);

                  uint64_t fields[AGX3_MAX_FIELDS] = {0};
                  int32_t form = agx3_decode(&agx3b_table, bytes, len,
                                             AGX3_MN_ldimm, fields);
                  ASSERT_GE(form, 0);
                  EXPECT_EQ(agx3b_table.forms[form].ep, 2u);
                  EXPECT_EQ(fields[9], 5u);
                  EXPECT_EQ(fields[10], 2u);
                  EXPECT_EQ(fields[5], dest);
                  EXPECT_EQ(fields[12], slot);
                  EXPECT_EQ(fields[13], kill ? 1u : 0u);
                  EXPECT_EQ(fields[14], val);
                  for (unsigned i = 0; i < 6; ++i)
                     EXPECT_EQ(fields[17 + i], (wait >> i) & 1u);
               }
            }
         }
      }
   }

   /* AGX3C ldimm.ep3 supports slots 1..8 and 8-bit wait masks. */
   for (uint8_t slot : {uint8_t(1), uint8_t(6), uint8_t(8)}) {
      for (uint16_t wait : {uint16_t(0), uint16_t(0x01), uint16_t(0x80),
                            uint16_t(0xff)}) {
         uint8_t cbytes[AGX3_STAGE_MAX_LENGTH] = {0};
         uint8_t clen = 0;
         ASSERT_TRUE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3C, 8, 0x3f800000u,
                                      false, slot, wait, cbytes, &clen));
         uint64_t fields[AGX3_MAX_FIELDS];
         memset(fields, 0xff, sizeof(fields));
         int32_t form = agx3_decode(&agx3c_table, cbytes, clen, AGX3_MN_ldimm,
                                    fields);
         ASSERT_GE(form, 0);
         EXPECT_EQ(agx3c_table.forms[form].ep, 3u);
         EXPECT_EQ(fields[9], 5u);
         EXPECT_EQ(fields[5], 8u);
         EXPECT_EQ(fields[12], slot);
         EXPECT_EQ(fields[14], 0x3f800000u);
         for (unsigned i = 0; i < 8; ++i) {
            const uint64_t got =
               fields[17 + i] == UINT64_MAX ? 0u : fields[17 + i];
            EXPECT_EQ(got, (uint64_t)((wait >> i) & 1u));
         }
      }
   }

   uint8_t bytes[AGX3_STAGE_MAX_LENGTH] = {0};
   uint8_t len = 0;
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3C, 0, 0x3f800000u, false,
                                 0, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3C, 0, 0x3f800000u, false,
                                 9, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3C, 0, 0x3f800000u, false,
                                 1, 0x100, bytes, &len));
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX2, 0, 0x3f800000u, false,
                                 1, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3B, 1, 0x3f800000u, false,
                                 1, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3B, 8192, 0x3f800000u,
                                 false, 1, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3B, 0, 0x3f800000u, false,
                                 7, 0, bytes, &len));
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3B, 0, 0x3f800000u, false,
                                 1, 0x40, bytes, &len));
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3B, 0, 0x3f800000u, false,
                                 1, 0, NULL, &len));
   EXPECT_FALSE(agx3_stage_ldimm(AGX_ISA_ENCODING_AGX3B, 0, 0x3f800000u, false,
                                 1, 0, bytes, NULL));
}

TEST(AGX3UniformALU, Agx3bStVaryImmediateBinaryPack)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   const uint32_t vals[6] = {
      0u, 0x3f800000u, 0xbf800000u, 0u, 0x3f000000u, 0xdeadbeefu,
   };

   /* Direct immediate staging: 6 terminal outputs, zero GPRs. */
   agx_builder *b_direct = agx_test_builder(mem);
   b_direct->shader->key = &key;
   b_direct->shader->stage = MESA_SHADER_VERTEX;
   for (unsigned i = 0; i < 6; ++i)
      agx_st_vary(b_direct, agx_immediate(i), agx_immediate32(vals[i]));
   agx_stop(b_direct);

   struct util_dynarray bin_direct = UTIL_DYNARRAY_INIT;
   memset(&agx3_native_stats, 0, sizeof(agx3_native_stats));
   ASSERT_TRUE(agx3_pack_binary(b_direct->shader, &bin_direct));
   EXPECT_EQ(agx3_native_stats.staging_copies, 0u);

   unsigned stage_clr_cnt = 0, stage_ldimm_cnt = 0, gpr_imm_cnt = 0;
   const uint8_t *code = (const uint8_t *)bin_direct.data;
   for (size_t off = 0; off < bin_direct.size;) {
      signed n = agx3b_instr_length(code + off, bin_direct.size - off, NULL);
      ASSERT_GT(n, 0);
      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      int32_t form = agx3_decode(&agx3b_table, code + off, (unsigned)n,
                                 AGX3_MN_NONE, fields);
      ASSERT_GE(form, 0);
      enum agx3_mnemonic mn = (enum agx3_mnemonic)agx3b_table.forms[form].mnemonic;
      if (mn == AGX3_MN_clr && fields[9] == 5)
         stage_clr_cnt++;
      else if (mn == AGX3_MN_ldimm && fields[9] == 5)
         stage_ldimm_cnt++;
      else if ((mn == AGX3_MN_clr || mn == AGX3_MN_ldimm) && fields[9] == 2)
         gpr_imm_cnt++;
      off += (size_t)n;
   }
   EXPECT_EQ(stage_clr_cnt, 2u);
   EXPECT_EQ(stage_ldimm_cnt, 4u);
   EXPECT_EQ(gpr_imm_cnt, 0u);

   /* Baseline GPR staging: mov_imm rK, val + st_vary i, rK. */
   agx_builder *b_gpr = agx_test_builder(mem);
   b_gpr->shader->key = &key;
   b_gpr->shader->stage = MESA_SHADER_VERTEX;
   for (unsigned i = 0; i < 6; ++i)
      agx_mov_imm_to(b_gpr, agx_register(2 * i, AGX_SIZE_32), vals[i]);
   for (unsigned i = 0; i < 6; ++i)
      agx_st_vary(b_gpr, agx_immediate(i), agx_register(2 * i, AGX_SIZE_32));
   agx_stop(b_gpr);

   struct util_dynarray bin_gpr = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_gpr->shader, &bin_gpr));
   EXPECT_LT(bin_direct.size, bin_gpr.size);

   /* Unlinked vertex output: uniform 16-bit index + 32-bit immediate value. */
   agx_builder *b_unlinked = agx_test_builder(mem);
   b_unlinked->shader->key = &key;
   b_unlinked->shader->stage = MESA_SHADER_VERTEX;
   agx_st_vary(b_unlinked, agx_uniform(4, AGX_SIZE_16), agx_immediate32(0u));
   agx_st_vary(b_unlinked, agx_uniform(6, AGX_SIZE_16),
               agx_immediate32(0x3f800000u));
   agx_stop(b_unlinked);

   struct util_dynarray bin_unlinked = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_unlinked->shader, &bin_unlinked));
   EXPECT_GT(bin_unlinked.size, 0u);

   util_dynarray_fini(&bin_direct);
   util_dynarray_fini(&bin_gpr);
   util_dynarray_fini(&bin_unlinked);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, Agx3bStVaryImmediateEndToEndCompile)
{
   for (bool promote : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "agx3b_st_vary_imm_e2e");
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *xf = nir_i2f32(&b, vid);
      nir_def *yf = nir_fadd_imm(&b, xf, 0.25f);
      nir_def *zero = nir_imm_float(&b, 0.0f);
      nir_def *one = nir_imm_float(&b, 1.0f);
      nir_def *half = nir_imm_float(&b, 0.5f);
      nir_def *neg_one = nir_imm_float(&b, -1.0f);

      nir_def *outs[8] = {xf, yf, zero, one, zero, half, neg_one, one};
      for (unsigned i = 0; i < 8; ++i)
         nir_store_uvs_agx(&b, outs[i], nir_imm_intN_t(&b, i, 16));
      b.shader->info.outputs_written =
         BITFIELD64_BIT(VARYING_SLOT_POS) | BITFIELD64_BIT(VARYING_SLOT_VAR0);
      agx_preprocess_nir(b.shader);

      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.dev.chip = AGX_CHIP_G17P;
      key.no_preamble = true;
      key.promote_constants = promote;

      struct agx_shader_part part = {};
      ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      ASSERT_NE(part.binary, nullptr);

      unsigned stage_clr_cnt = 0;
      unsigned stage_ldimm_one = 0, stage_ldimm_half = 0, stage_ldimm_neg1 = 0;
      unsigned gpr_const_imm = 0;
      const uint8_t *code = (const uint8_t *)part.binary;
      for (size_t off = 0; off < part.info.binary_size;) {
         signed n =
            agx3b_instr_length(code + off, part.info.binary_size - off, NULL);
         ASSERT_GT(n, 0);
         uint64_t fields[AGX3_MAX_FIELDS] = {0};
         int32_t form = agx3_decode(&agx3b_table, code + off, (unsigned)n,
                                    AGX3_MN_NONE, fields);
         if (form >= 0) {
            enum agx3_mnemonic mn = (enum agx3_mnemonic)agx3b_table.forms[form].mnemonic;
            if (mn == AGX3_MN_clr && fields[9] == 5) {
               stage_clr_cnt++;
            } else if (mn == AGX3_MN_ldimm && fields[9] == 5) {
               if (fields[14] == 0x3f800000u)
                  stage_ldimm_one++;
               else if (fields[14] == 0x3f000000u)
                  stage_ldimm_half++;
               else if (fields[14] == 0xbf800000u)
                  stage_ldimm_neg1++;
            } else if ((mn == AGX3_MN_clr || mn == AGX3_MN_ldimm) &&
                       fields[9] == 2 &&
                       (mn == AGX3_MN_clr || fields[14] == 0x3f800000u ||
                        fields[14] == 0x3f000000u ||
                        fields[14] == 0xbf800000u)) {
               gpr_const_imm++;
            }
         }
         off += (size_t)n;
      }

      /* Both 0.0f outputs stage via clr, and 1.0f/0.5f/-1.0f via ldimm.ep2,
       * with zero GPR mov_imm/clr materializations and zero rodata constants. */
      EXPECT_EQ(stage_clr_cnt, 2u) << "promote=" << promote;
      EXPECT_EQ(stage_ldimm_one, 2u) << "promote=" << promote;
      EXPECT_EQ(stage_ldimm_half, 1u) << "promote=" << promote;
      EXPECT_EQ(stage_ldimm_neg1, 1u) << "promote=" << promote;
      EXPECT_EQ(gpr_const_imm, 0u) << "promote=" << promote;
      EXPECT_EQ(part.info.rodata.size_16, 0u) << "promote=" << promote;

      free(part.binary);
      ralloc_free(b.shader);
   }
}

TEST(AGX3UniformALU, Agx3bPublishTextureScalarLoweringAndPack)
{
   /* agx_instr_accepts_uniform() gating for PUBLISH_TEXTURE_SCALAR_AGX3. */
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                         AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3,
                                         0, 0, AGX_SIZE_32));
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                         AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3,
                                         2, 510, AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3, 0, 1,
      AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3, 0, 512,
      AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3B, AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3, 0, 0,
      AGX_SIZE_16));
   EXPECT_TRUE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3C, AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3, 0, 0,
      AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX3C, AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3, 3, 0,
      AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(
      AGX_ISA_ENCODING_AGX2, AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3, 0, 0,
      AGX_SIZE_32));

   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   /* Lowering: collect with uniform + mov_imm, plus shadow ref from mov(u) and
    * mov_imm, resolves directly into PUBLISH_TEXTURE_SCALAR_AGX3. */
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;

   agx_index x_reg = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index c_zero = agx_mov_imm(b, 32, 0u);
   agx_index c_half = agx_mov_imm(b, 32, 0x3f000000u);
   agx_index u_ref_mov = agx_mov(b, agx_uniform(300, AGX_SIZE_32));

   agx_index vec1 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col1 = agx_collect_to(b, vec1, 2);
   col1->src[0] = x_reg;
   col1->src[1] = c_zero;
   agx_texture_sample_to(b, agx_vec_temp(b->shader, AGX_SIZE_32, 1), vec1,
                         agx_zero(), agx_zero(), agx_immediate(0),
                         agx_immediate(0), u_ref_mov, AGX_DIM_2D,
                         AGX_LOD_MODE_AUTO_LOD, 0x1, false, true, false,
                         AGX_GATHER_NONE, false);

   agx_index vec2 = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col2 = agx_collect_to(b, vec2, 2);
   col2->src[0] = agx_uniform(12, AGX_SIZE_32);
   col2->src[1] = c_half;
   agx_texture_sample_to(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), vec2,
                         agx_zero(), agx_zero(), agx_immediate(0),
                         agx_immediate(0), agx_null(), AGX_DIM_2D,
                         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);
   agx_stop(b);

   ASSERT_TRUE(agx3_lower_scalar_texture_publications(b->shader));
   agx_validate(b->shader, "agx3b scalar pub imm+uniform");

   std::vector<agx_instr *> pubs;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3)
         pubs.push_back(I);
   }
   ASSERT_EQ(pubs.size(), 2u);
   EXPECT_EQ(pubs[0]->src[0].type, AGX_INDEX_NORMAL);
   EXPECT_EQ(pubs[0]->src[1].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(pubs[0]->src[1].size, AGX_SIZE_32);
   EXPECT_EQ(pubs[0]->src[1].value, 0u);
   EXPECT_EQ(pubs[0]->src[2].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(pubs[0]->src[2].value, 300u);

   EXPECT_EQ(pubs[1]->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(pubs[1]->src[0].value, 12u);
   EXPECT_EQ(pubs[1]->src[1].type, AGX_INDEX_IMMEDIATE);
   EXPECT_EQ(pubs[1]->src[1].size, AGX_SIZE_32);
   EXPECT_EQ(pubs[1]->src[1].value, 0x3f000000u);

   /* Binary packing: all-direct (imm + uniform, zero GPRs) and partial-FMA
    * fused (FMA x + immediate y) publications both pack cleanly. */
   agx_builder *b_pack = agx_test_builder(mem);
   b_pack->shader->key = &key;
   b_pack->shader->stage = MESA_SHADER_FRAGMENT;
   agx_publish_texture_scalar_agx3(b_pack, agx_immediate32(0u),
                                   agx_uniform(300, AGX_SIZE_32),
                                   agx_immediate32(0x3f800000u), 1);
   agx_index res1 = agx_get_vec_index(1, AGX_SIZE_32, 3);
   res1.type = AGX_INDEX_RESOURCE;
   agx_texture_sample_to(b_pack, agx_register(0, AGX_SIZE_32), res1, agx_zero(),
                         agx_zero(), agx_immediate(0), agx_immediate(0),
                         agx_null(), AGX_DIM_2D, AGX_LOD_MODE_AUTO_LOD, 0x1,
                         false, true, false, AGX_GATHER_NONE, false);
   agx_stop(b_pack);

   struct util_dynarray bin_pack = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_pack->shader, &bin_pack));

   unsigned got_clr = 0, got_ldimm = 0, got_u_copy = 0;
   const uint8_t *code = (const uint8_t *)bin_pack.data;
   for (size_t off = 0; off < bin_pack.size;) {
      signed n = agx3b_instr_length(code + off, bin_pack.size - off, NULL);
      ASSERT_GT(n, 0);
      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      int32_t form = agx3_decode(&agx3b_table, code + off, (unsigned)n,
                                 AGX3_MN_NONE, fields);
      if (form >= 0) {
         enum agx3_mnemonic mn = (enum agx3_mnemonic)agx3b_table.forms[form].mnemonic;
         if (mn == AGX3_MN_clr && fields[9] == 5)
            got_clr++;
         else if (mn == AGX3_MN_ldimm && fields[9] == 5 &&
                  fields[14] == 0x3f800000u)
            got_ldimm++;
         else if (mn == AGX3_MN_copy && fields[9] == 5 && fields[23] == 3 &&
                  fields[17] == 300u)
            got_u_copy++;
      }
      off += (size_t)n;
   }
   EXPECT_EQ(got_clr, 1u);
   EXPECT_EQ(got_ldimm, 1u);
   EXPECT_EQ(got_u_copy, 1u);

   /* Partial FMA-fused publication: FMA computes x, immediate/uniform supplies
    * y; fusion stages x directly while keeping y as direct immediate/uniform. */
   agx_builder *b_fma = agx_test_builder(mem);
   b_fma->shader->key = &key;
   b_fma->shader->stage = MESA_SHADER_FRAGMENT;
   agx_index p0 = agx_preload(b_fma, agx_register(0, AGX_SIZE_32));
   agx_index p1 = agx_preload(b_fma, agx_register(2, AGX_SIZE_32));
   agx_index fma_x = agx_ffma(b_fma, p0, p1, agx_immediate_f(0.5f));
   agx_publish_texture_scalar_agx3(b_fma, fma_x, agx_uniform(24, AGX_SIZE_32),
                                   agx_immediate32(0u), 1);
   agx_index res_f = agx_get_vec_index(1, AGX_SIZE_32, 3);
   res_f.type = AGX_INDEX_RESOURCE;
   agx_texture_sample_to(b_fma, agx_vec_temp(b_fma->shader, AGX_SIZE_32, 1),
                         res_f, agx_zero(), agx_zero(), agx_immediate(0),
                         agx_immediate(0), agx_null(), AGX_DIM_2D,
                         AGX_LOD_MODE_AUTO_LOD, 0x1, false, true, false,
                         AGX_GATHER_NONE, false);
   agx_stop(b_fma);

   ASSERT_TRUE(agx3_fuse_fma_texture_publications(b_fma->shader));
   nir_shader *dummy_fs =
      nir_shader_create(mem, MESA_SHADER_FRAGMENT, &agx_nir_options);
   b_fma->shader->nir = dummy_fs;
   agx_ra(b_fma->shader);
   ASSERT_FALSE(b_fma->shader->ra_failed);
   struct util_dynarray bin_fma = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_fma->shader, &bin_fma));
   EXPECT_GT(bin_fma.size, 0u);

   /* Non-G18G AGX3C accepts direct uniforms in scalar publications, while
    * G18G (emit_agx3d) materializes them. */
   agx_shader_key m5_key = {};
   m5_key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   m5_key.dev.chip = AGX_CHIP_G17G;
   agx_builder *b_m5 = agx_test_builder(mem);
   b_m5->shader->key = &m5_key;
   b_m5->shader->stage = MESA_SHADER_FRAGMENT;
   agx_instr *m5_pub = agx_publish_texture_scalar_agx3(
      b_m5, agx_uniform(12, AGX_SIZE_32), agx_preload(b_m5, agx_register(0, AGX_SIZE_32)),
      agx_preload(b_m5, agx_register(2, AGX_SIZE_32)), 1);
   agx_lower_uniform_sources(b_m5->shader);
   EXPECT_EQ(m5_pub->src[0].type, AGX_INDEX_UNIFORM);

   agx_shader_key g18_key = m5_key;
   g18_key.dev.chip = AGX_CHIP_G18G;
   g18_key.dev.emit_agx3d = true;
   agx_builder *b_g18 = agx_test_builder(mem);
   b_g18->shader->key = &g18_key;
   b_g18->shader->stage = MESA_SHADER_FRAGMENT;
   agx_instr *g18_pub = agx_publish_texture_scalar_agx3(
      b_g18, agx_uniform(12, AGX_SIZE_32),
      agx_preload(b_g18, agx_register(0, AGX_SIZE_32)),
      agx_preload(b_g18, agx_register(2, AGX_SIZE_32)), 1);
   agx_lower_uniform_sources(b_g18->shader);
   EXPECT_NE(g18_pub->src[0].type, AGX_INDEX_UNIFORM);

   util_dynarray_fini(&bin_pack);
   util_dynarray_fini(&bin_fma);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, Agx3bPublishTextureScalarEndToEndCompile)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "agx3b_tex_pub_imm_uniform_e2e");
   nir_def *bary =
      nir_load_barycentric_pixel(&b, 32, .interp_mode = INTERP_MODE_SMOOTH);
   nir_io_semantics uv_sem = {};
   uv_sem.location = VARYING_SLOT_VAR0;
   uv_sem.num_slots = 1;
   nir_def *uv = nir_load_interpolated_input(
      &b, 2, 32, bary, nir_imm_int(&b, 0), .base = 0, .component = 0,
      .io_semantics = uv_sem);
   nir_def *u_coord = nir_load_preamble(&b, 2, 32, .base = 16);

   /* Sample 1: (uv.x, 0.0f) with constant shadow ref 0.5f. */
   nir_tex_instr *t1 = nir_tex_instr_create(b.shader, 2);
   t1->op = nir_texop_tex;
   t1->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t1->dest_type = nir_type_float32;
   t1->coord_components = 2;
   t1->is_shadow = true;
   t1->is_new_style_shadow = true;
   t1->src[0] = nir_tex_src_for_ssa(
      nir_tex_src_backend1,
      nir_vec2(&b, nir_channel(&b, uv, 0), nir_imm_float(&b, 0.0f)));
   t1->src[1] =
      nir_tex_src_for_ssa(nir_tex_src_comparator, nir_imm_float(&b, 0.5f));
   nir_def_init(&t1->instr, &t1->def, 1, 32);
   nir_builder_instr_insert(&b, &t1->instr);

   /* Sample 2: (u16, u18) direct aligned uniforms. */
   nir_tex_instr *t2 = nir_tex_instr_create(b.shader, 1);
   t2->op = nir_texop_tex;
   t2->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t2->dest_type = nir_type_float32;
   t2->coord_components = 2;
   t2->texture_index = 1;
   t2->sampler_index = 1;
   t2->src[0] = nir_tex_src_for_ssa(nir_tex_src_backend1, u_coord);
   nir_def_init(&t2->instr, &t2->def, 4, 32);
   nir_builder_instr_insert(&b, &t2->instr);

   nir_def *out_col =
      nir_vec4(&b, &t1->def, nir_channel(&b, &t2->def, 0),
               nir_channel(&b, &t2->def, 1), nir_imm_float(&b, 1.0f));
   nir_store_local_pixel_agx(&b, out_col, nir_imm_intN_t(&b, 0xFF, 16),
                             nir_undef(&b, 2, 16), .base = 0, .write_mask = 0xf,
                             .format = PIPE_FORMAT_R8_UNORM);
   b.shader->info.inputs_read = BITFIELD64_BIT(VARYING_SLOT_VAR0);
   b.shader->info.outputs_written = BITFIELD64_BIT(FRAG_RESULT_DATA0);
   b.shader->info.fs.needs_coarse_quad_helper_invocations = true;

   NIR_PASS(_, b.shader, agx_nir_lower_texture_early, false);
   NIR_PASS(_, b.shader, agx_nir_lower_texture);
   agx_preprocess_nir(b.shader);
   NIR_PASS(_, b.shader, agx_nir_lower_discard_zs_emit);
   NIR_PASS(_, b.shader, agx_nir_lower_sample_mask);
   NIR_PASS(_, b.shader, agx_nir_lower_interpolation, false);

   struct agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   key.no_preamble = true;
   key.reserved_preamble = 32;

   struct agx_shader_part part = {};
   ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
   ASSERT_NE(part.binary, nullptr);

   unsigned stage_clr = 0, stage_ldimm_half = 0, stage_u_copy = 0;
   unsigned gpr_ldimm_half = 0;
   const uint8_t *code = (const uint8_t *)part.binary;
   for (size_t off = 0; off < part.info.binary_size;) {
      signed n =
         agx3b_instr_length(code + off, part.info.binary_size - off, NULL);
      ASSERT_GT(n, 0);
      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      int32_t form = agx3_decode(&agx3b_table, code + off, (unsigned)n,
                                 AGX3_MN_NONE, fields);
      if (form >= 0) {
         enum agx3_mnemonic mn = (enum agx3_mnemonic)agx3b_table.forms[form].mnemonic;
         if (mn == AGX3_MN_clr && fields[9] == 5)
            stage_clr++;
         else if (mn == AGX3_MN_ldimm && fields[9] == 5 &&
                  fields[14] == 0x3f000000u)
            stage_ldimm_half++;
         else if (mn == AGX3_MN_copy && fields[9] == 5 && fields[23] == 3 &&
                  (fields[17] == 16u || fields[17] == 18u))
            stage_u_copy++;
         else if (mn == AGX3_MN_ldimm && fields[9] == 2 &&
                  fields[14] == 0x3f000000u)
            gpr_ldimm_half++;
      }
      off += (size_t)n;
   }

   EXPECT_GE(stage_clr, 1u);
   EXPECT_EQ(stage_ldimm_half, 1u);
   EXPECT_EQ(stage_u_copy, 2u);
   EXPECT_EQ(gpr_ldimm_half, 0u);

   free(part.binary);
   ralloc_free(b.shader);
}

TEST(AGX3UniformALU, Agx3bUnaryFloatUniformAcceptAndLower)
{
   const enum agx_opcode ops_16_32[] = {
      AGX_OPCODE_ROUNDEVEN, AGX_OPCODE_TRUNC, AGX_OPCODE_CEIL,
      AGX_OPCODE_FLOOR,     AGX_OPCODE_RCP,   AGX_OPCODE_RSQRT,
      AGX_OPCODE_SRSQRT,    AGX_OPCODE_LOG2,  AGX_OPCODE_EXP2,
   };

   for (enum agx_opcode op : ops_16_32) {
      EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, op, 0, 0,
                                            AGX_SIZE_32));
      EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, op, 0, 510,
                                            AGX_SIZE_32));
      EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, op, 0, 1,
                                            AGX_SIZE_16));
      EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, op, 0, 511,
                                            AGX_SIZE_16));
      EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, op, 0, 1,
                                             AGX_SIZE_32));
      EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, op, 0, 512,
                                             AGX_SIZE_32));
      EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, op, 0, 512,
                                             AGX_SIZE_16));
      EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, op, 1, 0,
                                             AGX_SIZE_32));
      EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B, op, 0, 0,
                                             AGX_SIZE_64));
      EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C, op, 0, 0,
                                            AGX_SIZE_32));
      EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C, op, 0, 510,
                                            AGX_SIZE_32));
      EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C, op, 0, 511,
                                            AGX_SIZE_16));
      EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C, op, 0, 1,
                                             AGX_SIZE_32));
      EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C, op, 0, 512,
                                             AGX_SIZE_32));
      EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX2, op, 0, 0,
                                            AGX_SIZE_32));
   }

   /* SINC_AGX3 is 32-bit only on AGX3B; AGX2 SIN_PT_1/2 remain untouched. */
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                         AGX_OPCODE_SINC_AGX3, 0, 510,
                                         AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                          AGX_OPCODE_SINC_AGX3, 0, 0,
                                          AGX_SIZE_16));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                          AGX_OPCODE_SINC_AGX3, 0, 1,
                                          AGX_SIZE_32));
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C,
                                         AGX_OPCODE_SINC_AGX3, 0, 0,
                                         AGX_SIZE_32));
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C,
                                         AGX_OPCODE_SINC_AGX3, 0, 510,
                                         AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3C,
                                          AGX_OPCODE_SINC_AGX3, 0, 0,
                                          AGX_SIZE_16));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                          AGX_OPCODE_SIN_PT_1, 0, 0,
                                          AGX_SIZE_32));
   EXPECT_FALSE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX3B,
                                          AGX_OPCODE_SIN_PT_2, 0, 0,
                                          AGX_SIZE_32));
   EXPECT_TRUE(agx_instr_accepts_uniform(AGX_ISA_ENCODING_AGX2,
                                         AGX_OPCODE_SIN_PT_1, 0, 0,
                                         AGX_SIZE_32));

   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;

   /* Admitted AGX3B unary float ops on low & high uniforms. */
   agx_instr *admitted[] = {
      agx_roundeven_to(b, agx_temp(b->shader, AGX_SIZE_32),
                       agx_neg(agx_uniform(0, AGX_SIZE_32))),
      agx_trunc_to(b, agx_temp(b->shader, AGX_SIZE_32),
                   agx_abs(agx_uniform(14, AGX_SIZE_32))),
      agx_ceil_to(b, agx_temp(b->shader, AGX_SIZE_32),
                  agx_neg(agx_abs(agx_uniform(256, AGX_SIZE_32)))),
      agx_floor_to(b, agx_temp(b->shader, AGX_SIZE_32),
                   agx_uniform(510, AGX_SIZE_32)),
      agx_rcp_to(b, agx_temp(b->shader, AGX_SIZE_32),
                 agx_abs(agx_uniform(301, AGX_SIZE_16))),
      agx_rsqrt_to(b, agx_temp(b->shader, AGX_SIZE_32),
                   agx_abs(agx_uniform(400, AGX_SIZE_32))),
      agx_srsqrt_to(b, agx_temp(b->shader, AGX_SIZE_32),
                    agx_uniform(303, AGX_SIZE_16)),
      agx_log2_to(b, agx_temp(b->shader, AGX_SIZE_16),
                  agx_neg(agx_uniform(508, AGX_SIZE_32))),
      agx_exp2_to(b, agx_temp(b->shader, AGX_SIZE_16),
                  agx_neg(agx_uniform(511, AGX_SIZE_16))),
      agx_sinc_agx3_to(b, agx_temp(b->shader, AGX_SIZE_32),
                       agx_neg(agx_uniform(260, AGX_SIZE_32))),
      agx_floor_to(b, agx_temp(b->shader, AGX_SIZE_16),
                   agx_uniform(257, AGX_SIZE_16)),
   };

   agx_lower_uniform_sources(b->shader);

   unsigned mov_count = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_MOV)
         mov_count++;
   }
   EXPECT_EQ(mov_count, 0u);
   for (agx_instr *I : admitted)
      EXPECT_EQ(I->src[0].type, AGX_INDEX_UNIFORM);

   /* Disallowed forms must materialize to GPRs. */
   agx_builder *b_bad = agx_test_builder(mem);
   b_bad->shader->key = &key;
   b_bad->shader->stage = MESA_SHADER_FRAGMENT;
   agx_instr *sat_floor =
      agx_floor_to(b_bad, agx_temp(b_bad->shader, AGX_SIZE_32),
                   agx_uniform(10, AGX_SIZE_32));
   sat_floor->saturate = true;
   agx_instr *odd_f32 =
      agx_rcp_to(b_bad, agx_temp(b_bad->shader, AGX_SIZE_32),
                 agx_uniform(11, AGX_SIZE_32));
   agx_instr *bad_h16_mod =
      agx_floor_to(b_bad, agx_temp(b_bad->shader, AGX_SIZE_16),
                   agx_neg(agx_uniform(15, AGX_SIZE_16)));
   agx_instr *bad_mixed =
      agx_floor_to(b_bad, agx_temp(b_bad->shader, AGX_SIZE_32),
                   agx_uniform(16, AGX_SIZE_16));
   agx_instr *bad_h16_exp2_abs =
      agx_exp2_to(b_bad, agx_temp(b_bad->shader, AGX_SIZE_16),
                  agx_abs(agx_uniform(17, AGX_SIZE_16)));
   agx_index oob_u = agx_uniform(510, AGX_SIZE_32);
   oob_u.value = 512;
   agx_instr *oob_log2 =
      agx_log2_to(b_bad, agx_temp(b_bad->shader, AGX_SIZE_32), oob_u);

   agx_lower_uniform_sources(b_bad->shader);
   EXPECT_NE(sat_floor->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(odd_f32->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(bad_h16_mod->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(bad_mixed->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(bad_h16_exp2_abs->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_NE(oob_log2->src[0].type, AGX_INDEX_UNIFORM);

   /* Preamble must still materialize uniforms to GPRs, while AGX3C main
    * shaders now keep valid unary float uniforms in place. */
   agx_builder *b_pre = agx_test_builder(mem);
   b_pre->shader->key = &key;
   b_pre->shader->stage = MESA_SHADER_FRAGMENT;
   b_pre->shader->is_preamble = true;
   agx_instr *pre_rcp =
      agx_rcp_to(b_pre, agx_temp(b_pre->shader, AGX_SIZE_32),
                 agx_uniform(10, AGX_SIZE_32));
   agx_lower_uniform_sources(b_pre->shader);
   EXPECT_NE(pre_rcp->src[0].type, AGX_INDEX_UNIFORM);

   agx_shader_key m5_key = {};
   m5_key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
   m5_key.dev.chip = AGX_CHIP_G17G;
   agx_builder *b_m5 = agx_test_builder(mem);
   b_m5->shader->key = &m5_key;
   b_m5->shader->stage = MESA_SHADER_FRAGMENT;
   agx_instr *m5_rcp =
      agx_rcp_to(b_m5, agx_temp(b_m5->shader, AGX_SIZE_32),
                 agx_uniform(10, AGX_SIZE_32));
   agx_instr *m5_floor =
      agx_floor_to(b_m5, agx_temp(b_m5->shader, AGX_SIZE_32),
                   agx_uniform(510, AGX_SIZE_32));
   agx_lower_uniform_sources(b_m5->shader);
   EXPECT_EQ(m5_rcp->src[0].type, AGX_INDEX_UNIFORM);
   EXPECT_EQ(m5_floor->src[0].type, AGX_INDEX_UNIFORM);

   ralloc_free(mem);
}

TEST(AGX3UniformALU, Agx3bUnaryFloatUniformBinaryPack)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   struct expected_op {
      enum agx3_mnemonic mn;
      uint16_t dest;
      uint16_t uniform;
      bool dest_half;
      bool src_half;
      bool abs_m;
      bool neg_m;
      int rint_mode;
   };
   const expected_op expected[] = {
      {AGX3_MN_f32rint, 0, 0, false, false, false, true, 0},
      {AGX3_MN_f32rint, 2, 14, false, false, true, false, 1},
      {AGX3_MN_f32rint, 4, 256, false, false, true, true, 2},
      {AGX3_MN_f32rint, 6, 510, false, false, false, false, 3},
      {AGX3_MN_f32rcp, 8, 300, false, false, true, false, -1},
      {AGX3_MN_f32rsqrt, 10, 400, false, false, true, false, -1},
      {AGX3_MN_f32sqrtstep, 12, 303, false, true, false, false, -1},
      {AGX3_MN_f32log2, 14, 508, false, false, false, true, -1},
      {AGX3_MN_f32exp2, 16, 510, false, false, true, true, -1},
      {AGX3_MN_f32sinc, 18, 260, false, false, false, true, -1},
      {AGX3_MN_f32rcp, 21, 511, true, true, true, true, -1},
      {AGX3_MN_f32rint, 23, 257, true, true, false, false, 3},
   };

   agx_builder *b_direct = agx_test_builder(mem);
   b_direct->shader->key = &key;
   b_direct->shader->stage = MESA_SHADER_FRAGMENT;
   agx_roundeven_to(b_direct, agx_register(0, AGX_SIZE_32),
                    agx_neg(agx_uniform(0, AGX_SIZE_32)));
   agx_trunc_to(b_direct, agx_register(2, AGX_SIZE_32),
                agx_abs(agx_uniform(14, AGX_SIZE_32)));
   agx_ceil_to(b_direct, agx_register(4, AGX_SIZE_32),
               agx_neg(agx_abs(agx_uniform(256, AGX_SIZE_32))));
   agx_floor_to(b_direct, agx_register(6, AGX_SIZE_32),
                agx_uniform(510, AGX_SIZE_32));
   agx_rcp_to(b_direct, agx_register(8, AGX_SIZE_32),
              agx_abs(agx_uniform(300, AGX_SIZE_32)));
   agx_rsqrt_to(b_direct, agx_register(10, AGX_SIZE_32),
                agx_abs(agx_uniform(400, AGX_SIZE_32)));
   agx_srsqrt_to(b_direct, agx_register(12, AGX_SIZE_32),
                 agx_uniform(303, AGX_SIZE_16));
   agx_log2_to(b_direct, agx_register(14, AGX_SIZE_32),
               agx_neg(agx_uniform(508, AGX_SIZE_32)));
   agx_exp2_to(b_direct, agx_register(16, AGX_SIZE_32),
               agx_neg(agx_abs(agx_uniform(510, AGX_SIZE_32))));
   agx_sinc_agx3_to(b_direct, agx_register(18, AGX_SIZE_32),
                    agx_neg(agx_uniform(260, AGX_SIZE_32)));
   agx_rcp_to(b_direct, agx_register(21, AGX_SIZE_16),
              agx_neg(agx_abs(agx_uniform(511, AGX_SIZE_16))));
   agx_floor_to(b_direct, agx_register(23, AGX_SIZE_16),
                agx_uniform(257, AGX_SIZE_16));
   agx_stop(b_direct);

   struct util_dynarray bin_direct = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_direct->shader, &bin_direct));
   /* 12 x 10-byte unary float ops + 4-byte stop = 124 bytes (zero copy ops!). */
   ASSERT_EQ(bin_direct.size, 12u * 10u + 4u);

   const uint8_t *code = static_cast<const uint8_t *>(bin_direct.data);
   for (unsigned i = 0; i < ARRAY_SIZE(expected); ++i) {
      uint64_t fields[AGX3_MAX_FIELDS];
      const uint8_t *ins = code + i * 10u;
      ASSERT_GE(agx3_decode(&agx3b_table, ins, 10, expected[i].mn, fields), 0)
         << "decode failed at op " << i;
      EXPECT_EQ(fields[9], 2u);
      EXPECT_EQ(fields[2], expected[i].dest);
      EXPECT_EQ(fields[10], expected[i].dest_half ? 1u : 2u);
      EXPECT_EQ(fields[25], 3u);
      EXPECT_EQ(fields[19], expected[i].uniform);
      EXPECT_EQ(fields[26], expected[i].src_half ? 1u : 2u);
      EXPECT_EQ(fields[27], 0u);
      EXPECT_EQ(fields[29], 0u);
      EXPECT_EQ(fields[30], expected[i].abs_m ? 1u : 0u);
      EXPECT_EQ(fields[31], expected[i].neg_m ? 1u : 0u);
      EXPECT_EQ(fields[14], 0u);
      if (expected[i].rint_mode >= 0) {
         EXPECT_EQ(fields[43], (uint64_t)expected[i].rint_mode);
      } else if (expected[i].mn == AGX3_MN_f32rcp) {
         EXPECT_EQ(fields[43], 2u);
      }
   }

   /* Baseline GPR copy + unary op must be strictly larger. */
   agx_builder *b_gpr = agx_test_builder(mem);
   b_gpr->shader->key = &key;
   b_gpr->shader->stage = MESA_SHADER_FRAGMENT;
   agx_bitop_to(b_gpr, agx_register(40, AGX_SIZE_32),
                agx_uniform(510, AGX_SIZE_32), agx_zero(), 0xa);
   agx_floor_to(b_gpr, agx_register(6, AGX_SIZE_32),
                agx_register(40, AGX_SIZE_32));
   agx_stop(b_gpr);

   agx_builder *b_single = agx_test_builder(mem);
   b_single->shader->key = &key;
   b_single->shader->stage = MESA_SHADER_FRAGMENT;
   agx_floor_to(b_single, agx_register(6, AGX_SIZE_32),
                agx_uniform(510, AGX_SIZE_32));
   agx_stop(b_single);

   struct util_dynarray bin_gpr = UTIL_DYNARRAY_INIT;
   struct util_dynarray bin_single = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_gpr->shader, &bin_gpr));
   ASSERT_TRUE(agx3_pack_binary(b_single->shader, &bin_single));
   EXPECT_LT(bin_single.size, bin_gpr.size);

   /* Scoreboard wait: an async producer writing r6 followed by a uniform unary
    * op overwriting r6 must carry a non-zero wait bit in f35..f40 directly. */
   agx_builder *b_wait = agx_test_builder(mem);
   b_wait->shader->key = &key;
   b_wait->shader->stage = MESA_SHADER_COMPUTE;
   agx_device_load_to(b_wait, agx_register(6, AGX_SIZE_32),
                      agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                      AGX_FORMAT_I32, BITFIELD_MASK(1), 0, false);
   agx_floor_to(b_wait, agx_register(6, AGX_SIZE_32),
                agx_uniform(510, AGX_SIZE_32));
   agx_stop(b_wait);

   struct util_dynarray bin_wait = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_wait->shader, &bin_wait));
   ASSERT_GT(bin_wait.size, 14u);
   {
      const uint8_t *wcode = static_cast<const uint8_t *>(bin_wait.data);
      const uint8_t *floor_ins = wcode + bin_wait.size - 14u;
      uint64_t fields[AGX3_MAX_FIELDS];
      ASSERT_GE(agx3_decode(&agx3b_table, floor_ins, 10, AGX3_MN_f32rint,
                            fields),
                0);
      EXPECT_EQ(fields[2], 6u);
      EXPECT_EQ(fields[25], 3u);
      EXPECT_EQ(fields[19], 510u);
      EXPECT_EQ(fields[43], 3u);
      unsigned wait_bits = 0;
      for (unsigned bit = 0; bit < 6; ++bit)
         wait_bits |= (unsigned)(fields[35 + bit] & 1u) << bit;
      EXPECT_NE(wait_bits, 0u);
   }

   util_dynarray_fini(&bin_wait);
   util_dynarray_fini(&bin_direct);
   util_dynarray_fini(&bin_gpr);
   util_dynarray_fini(&bin_single);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, Agx3bUnaryFloatUniformHighPressureRA)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir =
      nir_shader_create(mem, MESA_SHADER_FRAGMENT, &agx_nir_options);

   /* Hold high live register pressure right up to the 192-half AGX3B bank
    * limit across multiple uniform-source non-LOG2 unary float ops and verify
    * RA + binary packing succeed cleanly with every dest < 192. */
   const unsigned N = 88;
   agx_index seed = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index live[N];
   live[0] = agx_fadd(b, seed, agx_uniform(2, AGX_SIZE_32));
   for (unsigned i = 1; i < N; ++i)
      live[i] = agx_fadd(b, live[i - 1], seed);

   agx_index u_floor = agx_floor(b, agx_uniform(300, AGX_SIZE_32));
   agx_index u_rcp = agx_rcp(b, agx_neg(agx_uniform(508, AGX_SIZE_32)));
   agx_index u_exp2 = agx_exp2(b, agx_abs(agx_uniform(510, AGX_SIZE_32)));

   agx_index acc = agx_fadd(b, agx_fadd(b, u_floor, u_rcp), u_exp2);
   for (unsigned i = 0; i < N; ++i)
      acc = agx_fadd(b, acc, live[i]);

   agx_device_store(b, acc, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                    AGX_FORMAT_I32, BITFIELD_MASK(1), 0, false);
   agx_stop(b);

   agx_lower_uniform_sources(b->shader);
   agx_dce(b->shader, true);
   agx_ra(b->shader);
   ASSERT_FALSE(b->shader->ra_failed);
   EXPECT_GE(b->shader->max_reg, 176u);

   unsigned seen = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_FLOOR || I->op == AGX_OPCODE_RCP ||
          I->op == AGX_OPCODE_EXP2) {
         ASSERT_EQ(I->src[0].type, AGX_INDEX_UNIFORM);
         ASSERT_EQ(I->dest[0].type, AGX_INDEX_REGISTER);
         EXPECT_LT(I->dest[0].value, 192u);
         seen++;
      }
   }
   EXPECT_EQ(seen, 3u);

   struct util_dynarray bin = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b->shader, &bin)) << agx3_last_pack_refusal();
   EXPECT_GT(bin.size, 0u);
   util_dynarray_fini(&bin);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, Agx3bZeroLayer2DArrayPublications)
{
   void *mem = ralloc_context(NULL);
   agx_shader_key key = {};
   key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
   key.dev.chip = AGX_CHIP_G17P;

   /* 1. Fragment 2D_ARRAY zero-layer scalar publication, reuse across two
    * samples, non-reuse against plain 2D, and rejection of non-zero layer and
    * shadow with non-zero immediate bias. */
   agx_builder *b = agx_test_builder(mem);
   b->shader->key = &key;
   b->shader->stage = MESA_SHADER_FRAGMENT;
   b->shader->nir =
      nir_shader_create(mem, MESA_SHADER_FRAGMENT, &agx_nir_options);

   agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
   agx_index y = agx_preload(b, agx_register(2, AGX_SIZE_32));
   agx_index ref = agx_preload(b, agx_register(4, AGX_SIZE_32));
   agx_index zero = agx_mov_imm(b, 32, 0);
   agx_index one = agx_mov_imm(b, 32, 1);

   agx_index c_2d = agx_vec_temp(b->shader, AGX_SIZE_32, 2);
   agx_instr *col_2d = agx_collect_to(b, c_2d, 2);
   col_2d->src[0] = x;
   col_2d->src[1] = y;
   agx_texture_sample_to(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), c_2d,
                         agx_zero(), agx_zero(), agx_immediate(0),
                         agx_immediate(0), agx_null(), AGX_DIM_2D,
                         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);

   agx_index c_arr0 = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *col_arr0 = agx_collect_to(b, c_arr0, 3);
   col_arr0->src[0] = x;
   col_arr0->src[1] = y;
   col_arr0->src[2] = zero;
   agx_texture_sample_to(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), c_arr0,
                         agx_zero(), agx_zero(), agx_immediate(1),
                         agx_immediate(0), agx_null(), AGX_DIM_2D_ARRAY,
                         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);

   agx_index c_arr1 = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *col_arr1 = agx_collect_to(b, c_arr1, 3);
   col_arr1->src[0] = x;
   col_arr1->src[1] = y;
   col_arr1->src[2] = zero;
   agx_texture_sample_to(b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), c_arr1,
                         agx_zero(), agx_zero(), agx_immediate(2),
                         agx_immediate(0), agx_null(), AGX_DIM_2D_ARRAY,
                         AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false,
                         AGX_GATHER_NONE, false);

   /* Non-zero layer must stay unlowered. */
   agx_index c_nz = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *col_nz = agx_collect_to(b, c_nz, 3);
   col_nz->src[0] = x;
   col_nz->src[1] = y;
   col_nz->src[2] = one;
   agx_instr *s_nz = agx_texture_sample_to(
      b, agx_vec_temp(b->shader, AGX_SIZE_32, 4), c_nz, agx_zero(), agx_zero(),
      agx_immediate(3), agx_immediate(0), agx_null(), AGX_DIM_2D_ARRAY,
      AGX_LOD_MODE_AUTO_LOD, 0xf, false, false, false, AGX_GATHER_NONE, false);

   /* Shadow + non-zero immediate bias must stay unlowered. */
   agx_index c_sh_bias = agx_vec_temp(b->shader, AGX_SIZE_32, 3);
   agx_instr *col_sh_bias = agx_collect_to(b, c_sh_bias, 3);
   col_sh_bias->src[0] = x;
   col_sh_bias->src[1] = y;
   col_sh_bias->src[2] = zero;
   agx_instr *s_sh_bias = agx_texture_sample_to(
      b, agx_vec_temp(b->shader, AGX_SIZE_32, 1), c_sh_bias,
      agx_immediate(0x30), agx_zero(), agx_immediate(4), agx_immediate(0), ref,
      AGX_DIM_2D_ARRAY, AGX_LOD_MODE_AUTO_LOD_BIAS, 0x1, false, true, false,
      AGX_GATHER_NONE, false);
   agx_stop(b);

   EXPECT_TRUE(agx3_fold_m5_zero_layers(b->shader));
   ASSERT_TRUE(agx3_lower_scalar_texture_publications(b->shader));
   agx_validate(b->shader, "agx3b zero-layer 2d_array scalar pub");

   unsigned pub_2d = 0, pub_arr_zero = 0, pub_arr_reg = 0;
   uint32_t arr_res_ids[2] = {0, 0};
   unsigned arr_pub_samples = 0;
   agx_foreach_instr_global(b->shader, I) {
      if (I->op == AGX_OPCODE_PUBLISH_TEXTURE_SCALAR_AGX3) {
         if (agx_is_zero_layer_array_publication(I))
            pub_arr_zero++;
         else if (agx_is_reg_layer_array_publication(I))
            pub_arr_reg++;
         else
            pub_2d++;
      } else if (I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
                 I->dim == AGX_DIM_2D_ARRAY && agx_texture_resource(I)) {
         EXPECT_EQ(agx_channels(I->src[0]), 4u);
         if (I != s_nz) {
            if (arr_pub_samples < 2)
               arr_res_ids[arr_pub_samples] = agx_texture_resource(I);
            arr_pub_samples++;
         }
      }
   }
   /* Plain 2D, zero-layer 2D_ARRAY, and register-layer 2D_ARRAY each get
    * distinct publications; the two zero-layer 2D_ARRAY samples reuse one. */
   EXPECT_EQ(pub_2d, 1u);
   EXPECT_EQ(pub_arr_zero, 1u);
   EXPECT_EQ(pub_arr_reg, 1u);
   EXPECT_EQ(arr_pub_samples, 2u);
   EXPECT_EQ(arr_res_ids[0], arr_res_ids[1]);
   EXPECT_NE(agx_texture_resource(s_nz), 0u);
   EXPECT_NE(agx_texture_resource(s_nz), arr_res_ids[0]);
   EXPECT_EQ(agx_texture_resource(s_sh_bias), 0u);

   /* 2. FMA coordinate staging fusion + shadow on 2D_ARRAY zero-layer:
    * verify RA, 8-half staging alignment, CLR of base+6, and binary pack. */
   agx_builder *b_fma = agx_test_builder(mem);
   b_fma->shader->key = &key;
   b_fma->shader->stage = MESA_SHADER_FRAGMENT;
   b_fma->shader->nir =
      nir_shader_create(mem, MESA_SHADER_FRAGMENT, &agx_nir_options);

   agx_index p0 = agx_preload(b_fma, agx_register(0, AGX_SIZE_32));
   agx_index p1 = agx_preload(b_fma, agx_register(2, AGX_SIZE_32));
   agx_index p2 = agx_preload(b_fma, agx_register(4, AGX_SIZE_32));
   agx_index u_scale = agx_uniform(16, AGX_SIZE_32);
   agx_index u_bias = agx_uniform(18, AGX_SIZE_32);
   agx_index fx = agx_ffma(b_fma, p0, u_scale, u_bias);
   agx_index fy = agx_ffma(b_fma, p1, u_scale, u_bias);
   agx_index z0 = agx_mov_imm(b_fma, 32, 0);
   agx_index fcoords = agx_vec_temp(b_fma->shader, AGX_SIZE_32, 3);
   agx_instr *fcol = agx_collect_to(b_fma, fcoords, 3);
   fcol->src[0] = fx;
   fcol->src[1] = fy;
   fcol->src[2] = z0;
   agx_index out = agx_vec_temp(b_fma->shader, AGX_SIZE_32, 1);
   agx_texture_sample_to(b_fma, out, fcoords, agx_zero(), agx_zero(),
                         agx_immediate(0), agx_immediate(0), p2,
                         AGX_DIM_2D_ARRAY, AGX_LOD_MODE_AUTO_LOD, 0x1, false,
                         true, false, AGX_GATHER_NONE, false);
   agx_device_store(b_fma, out, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                    AGX_FORMAT_I32, BITFIELD_MASK(1), 0, false);
   agx_stop(b_fma);

   ASSERT_TRUE(agx3_fold_m5_zero_layers(b_fma->shader));
   ASSERT_TRUE(agx3_lower_scalar_texture_publications(b_fma->shader));
   agx_dce(b_fma->shader, true);
   ASSERT_TRUE(agx3_fuse_fma_texture_publications(b_fma->shader));
   agx_validate(b_fma->shader, "agx3b zero-layer 2d_array fma shadow");
   agx_ra(b_fma->shader);
   ASSERT_FALSE(b_fma->shader->ra_failed);

   struct util_dynarray bin = UTIL_DYNARRAY_INIT;
   ASSERT_TRUE(agx3_pack_binary(b_fma->shader, &bin))
      << agx3_last_pack_refusal();
   EXPECT_GT(bin.size, 0u);
   EXPECT_EQ(b_fma->shader->agx3_staging_halfs % 8u, 0u);
   EXPECT_GE(b_fma->shader->agx3_staging_halfs, 8u);

   unsigned got_layer_clr = 0, got_staged_fma = 0;
   const uint8_t *code = (const uint8_t *)bin.data;
   for (size_t off = 0; off < bin.size;) {
      signed n = agx3b_instr_length(code + off, bin.size - off, NULL);
      ASSERT_GT(n, 0);
      uint64_t fields[AGX3_MAX_FIELDS] = {0};
      int32_t form = agx3_decode(&agx3b_table, code + off, (unsigned)n,
                                 AGX3_MN_NONE, fields);
      if (form >= 0) {
         enum agx3_mnemonic mn =
            (enum agx3_mnemonic)agx3b_table.forms[form].mnemonic;
         if (mn == AGX3_MN_clr && fields[9] == 5 && (fields[5] % 8u) == 6u)
            got_layer_clr++;
         else if ((mn == AGX3_MN_f32fma || mn == AGX3_MN_f32add) &&
                  fields[9] == 5)
            got_staged_fma++;
      }
      off += (size_t)n;
   }
   EXPECT_EQ(got_layer_clr, 1u);
   EXPECT_EQ(got_staged_fma, 2u);

   util_dynarray_fini(&bin);
   ralloc_free(mem);
}

TEST(AGX3UniformALU, G18GLateLoopPromotesFcmpselAndTranscodes)
{
   /* G18G (AGX3D) late-round constant promotion promotes FCMPSEL float
    * constants (both general selects and tied fmin/fmax) whose MOV_IMM
    * definitions live inside loops (mode=1) for compute and fragment shaders,
    * leaves non-loop FCMPSEL constants (mode=0) and loop-invariant hoisted
    * MOV_IMM definitions outside the loop (mode=2, e.g. compute.tiled_lighting)
    * unpromoted, and packs + transcodes cleanly through agx3_transcode_agx3d(). */
   for (mesa_shader_stage stage : {MESA_SHADER_COMPUTE, MESA_SHADER_FRAGMENT}) {
      for (unsigned mode = 0; mode < 3; ++mode) {
         const bool in_loop = mode != 0;
         const bool def_in_loop = mode == 1;
         SCOPED_TRACE(::testing::Message()
                      << "stage=" << stage << " mode=" << mode);
         void *mem = ralloc_context(NULL);
         agx_builder *b = agx_test_builder(mem);
         nir_shader nir = {};
         nir.info.stage = stage;
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
         b->shader->nir = &nir;
         b->shader->key = &key;
         b->shader->out = rzalloc(mem, struct agx_shader_info);
         b->shader->out->push_count = 16;
         b->shader->stage = stage;

         agx_block *entry = agx_start_block(b->shader);
         agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
         agx_index f = agx_preload(b, agx_register(2, AGX_SIZE_32));
         agx_index lo = agx_preload(b, agx_register(4, AGX_SIZE_32));
         agx_index hi = agx_preload(b, agx_register(6, AGX_SIZE_32));
         agx_index c_sel = agx_null(), c_min = agx_null();
         if (!def_in_loop) {
            c_sel = agx_mov_imm(b, 32, fui(0.3f));
            c_min = agx_mov_imm(b, 32, fui(65504.0f));
         }
         agx_block *work = entry;
         agx_block *latch = NULL;
         agx_block *exit_blk = entry;
         if (in_loop) {
            work = agx_test_block(b->shader);
            latch = agx_test_block(b->shader);
            exit_blk = agx_test_block(b->shader);
            work->loop_header = true;
            agx_block_add_successor(entry, work);
            agx_block_add_successor(work, latch);
            agx_block_add_successor(work, exit_blk);
            agx_block_add_successor(latch, work);
            agx_push_exec(b, 1);
         }

         agx_builder wb = agx_init_builder(b->shader, agx_after_block(work));
         if (def_in_loop) {
            c_sel = agx_mov_imm(&wb, 32, fui(0.3f));
            c_min = agx_mov_imm(&wb, 32, fui(65504.0f));
         }
         agx_index r0 = agx_temp(b->shader, AGX_SIZE_32);
         agx_index r1 = agx_temp(b->shader, AGX_SIZE_32);
         agx_instr *sel = agx_fcmpsel_to(&wb, r0, c_sel, x, agx_zero(), f,
                                         AGX_FCOND_GE);
         agx_instr *fmin_i = agx_fcmpsel_to(&wb, r1, x, c_min, x, c_min,
                                            AGX_FCOND_LTN);
         agx_index sum = agx_fadd(&wb, r0, r1);
         agx_device_store(&wb, sum, agx_uniform(0, AGX_SIZE_64),
                          agx_immediate(0), AGX_FORMAT_I32, 1, 0, false);
         if (in_loop) {
            agx_while_icmp(&wb, lo, hi, 1, AGX_ICOND_ULT, false, exit_blk);
            agx_builder lb =
               agx_init_builder(b->shader, agx_after_block(latch));
            agx_jmp_exec_any(&lb, work);
            agx_builder eb =
               agx_init_builder(b->shader, agx_after_block(exit_blk));
            agx_pop_exec(&eb, 1);
            agx_stop(&eb);
         } else {
            agx_stop(&wb);
         }

         agx_opt_promote_m5_float_constants(b->shader);
         /* Non-loop FCMPSELs and loop-body FCMPSELs reading loop-defined
          * immediates promote in the late round; loop-body FCMPSELs reading
          * hoisted pre-loop immediates stay register-only on AGX3D. */
         if (!in_loop || def_in_loop) {
            EXPECT_EQ(sel->src[0].type, AGX_INDEX_UNIFORM);
            EXPECT_EQ(fmin_i->src[1].type, AGX_INDEX_UNIFORM);
            EXPECT_EQ(fmin_i->src[3].type, AGX_INDEX_UNIFORM);
         } else {
            EXPECT_EQ(sel->src[0].type, AGX_INDEX_NORMAL);
            EXPECT_EQ(fmin_i->src[1].type, AGX_INDEX_NORMAL);
         }

         if ((!in_loop || def_in_loop) && stage == MESA_SHADER_COMPUTE) {
            agx_dce(b->shader, true);
            agx_ra(b->shader);
            ASSERT_FALSE(b->shader->ra_failed);
            agx_lower_pseudo(b->shader);
            agx_opt_register_cache(b->shader);
            struct util_dynarray bin;
            util_dynarray_init(&bin, mem);
            ASSERT_TRUE(agx3_pack_program(b->shader, &bin))
               << agx3_last_pack_refusal();
            const char *why = nullptr;
            unsigned at = 0;
            ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &at))
               << (why ? why : "?") << " at " << at;
            util_dynarray_fini(&bin);
         }
         ralloc_free(mem);
      }
   }
}

TEST(AGX3UniformALU, Agx3cAndAgx3dLatePromotesIcmpselConstantsAndTranscodes)
{
   for (bool emit_agx3d : {false, true}) {
      SCOPED_TRACE(emit_agx3d);
      void *mem = ralloc_context(NULL);
      agx_builder *b = agx_test_builder(mem);
      nir_shader nir = {};
      nir.info.stage = MESA_SHADER_COMPUTE;
      struct agx_shader_key key = {};
      key.dev.encoding = AGX_ISA_ENCODING_AGX3C;
      if (emit_agx3d)
         agx_device_key_set_target(&key.dev, AGX_CHIP_G18G);
      b->shader->nir = &nir;
      b->shader->key = &key;
      b->shader->out = rzalloc(mem, struct agx_shader_info);
      b->shader->out->push_count = 16;
      b->shader->stage = MESA_SHADER_COMPUTE;

      agx_index x = agx_preload(b, agx_register(0, AGX_SIZE_32));
      agx_index c_cmp = agx_mov_imm(b, 32, 0x12345678u);
      agx_index c_sel = agx_mov_imm(b, 32, 0x87654321u);
      agx_index dst = agx_temp(b->shader, AGX_SIZE_32);
      agx_instr *isel = agx_icmpsel_to(b, dst, c_cmp, x, c_sel, x,
                                       AGX_ICOND_ULT);
      agx_device_store(b, dst, agx_uniform(0, AGX_SIZE_64), agx_immediate(0),
                       AGX_FORMAT_I32, 1, 0, false);
      agx_stop(b);

      agx_opt_promote_m5_float_constants(b->shader);
      /* c_cmp was swapped into src[1] with reversed cond UGT; both c_cmp and
       * c_sel promoted to aligned 32-bit uniforms. */
      EXPECT_EQ(isel->src[0].type, AGX_INDEX_NORMAL);
      EXPECT_EQ(isel->src[1].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(isel->src[2].type, AGX_INDEX_UNIFORM);
      EXPECT_EQ(isel->icond, AGX_ICOND_UGT);

      agx_dce(b->shader, true);
      agx_ra(b->shader);
      ASSERT_FALSE(b->shader->ra_failed);
      agx_lower_pseudo(b->shader);
      agx_opt_register_cache(b->shader);
      struct util_dynarray bin;
      util_dynarray_init(&bin, mem);
      ASSERT_TRUE(agx3_pack_program(b->shader, &bin))
         << agx3_last_pack_refusal();
      if (emit_agx3d) {
         const char *why = nullptr;
         unsigned at = 0;
         ASSERT_TRUE(agx3_transcode_agx3d(&bin, 0, &why, &at))
            << (why ? why : "?") << " at " << at;
      }
      util_dynarray_fini(&bin);
      ralloc_free(mem);
   }
}
