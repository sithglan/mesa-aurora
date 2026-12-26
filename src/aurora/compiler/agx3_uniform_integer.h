/* SPDX-License-Identifier: MIT */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "aurora/lib/agx_chip.h"

/* Native same-width integer arithmetic with a uniform operand. */
/* Matches the AGX3B_NUM_REGS allocation limit in agx_compiler.h. Encodable
 * eight-bit register indices above this limit are not allocatable GPRs. */
#define AGX3_UNIFORM_INTEGER_GPRS 192
/* M5's allocator uses halves 0..251; the operand encoding is unchanged. */
#define AGX3_UNIFORM_INTEGER_M5_GPRS 252
enum agx3_uniform_integer_op {
   AGX3_UI_ADD,
   AGX3_UI_SUB,
   AGX3_UI_MAD,
   AGX3_UI_AND,
   AGX3_UI_OR,
   AGX3_UI_XOR,
   AGX3_UI_NAND,
   AGX3_UI_NOR,
   AGX3_UI_ANDC,
};
enum agx3_uniform_integer_kind {
   AGX3_UI_ZERO = 1,
   AGX3_UI_IMMEDIATE = 1,
   AGX3_UI_REGISTER = 2,
   AGX3_UI_UNIFORM = 3,
};
struct agx3_uniform_integer_src {
   enum agx3_uniform_integer_kind kind;
   uint16_t value;
   bool cache, discard;
};
struct agx3_uniform_integer_desc {
   enum agx3_uniform_integer_op op;
   bool half, dest_cache;
   uint16_t dest;
   /* Ordinary expression order. MAD has three sources; binary ops have two.
    * ANDC means src[0] & ~src[1] and only U/R is currently witnessed. */
   struct agx3_uniform_integer_src src[3];
   /* ADD computes src0 + (src1 << shift). A shifted add is never commuted. */
   uint8_t shift, wait_mask;
};

/* Lowering, promotion and packing must agree on operand order and shifts. */
static inline bool
agx3_uniform_integer_operands_valid(enum agx_isa_encoding enc,
                                    const struct agx3_uniform_integer_desc *d)
{
   const bool uniform_first =
      d->src[0].kind == AGX3_UI_UNIFORM && d->src[1].kind == AGX3_UI_REGISTER;
   const bool uniform_second =
      d->src[0].kind == AGX3_UI_REGISTER && d->src[1].kind == AGX3_UI_UNIFORM;

   if (enc == AGX_ISA_ENCODING_AGX3C) {
      const bool bin_uni_imm =
         (d->src[0].kind == AGX3_UI_UNIFORM &&
          d->src[1].kind == AGX3_UI_IMMEDIATE) ||
         (d->src[0].kind == AGX3_UI_IMMEDIATE &&
          d->src[1].kind == AGX3_UI_UNIFORM);
      if (d->shift)
         return (d->op == AGX3_UI_ADD || d->op == AGX3_UI_SUB) &&
                d->shift <= 4 &&
                (uniform_first || uniform_second || bin_uni_imm);
      if (d->op >= AGX3_UI_AND)
         return uniform_first || uniform_second || bin_uni_imm;
      if (d->op == AGX3_UI_MAD) {
         const bool m0_uni = d->src[0].kind == AGX3_UI_UNIFORM;
         const bool m1_uni = d->src[1].kind == AGX3_UI_UNIFORM;
         const bool m2_uni = d->src[2].kind == AGX3_UI_UNIFORM;
         const bool m_valid = !(m0_uni && m1_uni);
         return m_valid && (m0_uni || m1_uni || m2_uni);
      }
      return (d->op == AGX3_UI_ADD || d->op == AGX3_UI_SUB) &&
             (uniform_first || uniform_second || bin_uni_imm);
   }

   if (enc != AGX_ISA_ENCODING_AGX3B)
      return false;
   if (d->shift)
      return d->op == AGX3_UI_ADD && d->shift <= 4 && uniform_first;
   if (d->op == AGX3_UI_ANDC)
      return uniform_first;

   /* AGX3B IMADD also accepts a uniform in the addend alone. */
   return uniform_first || uniform_second ||
          (d->op == AGX3_UI_MAD && d->src[0].kind == AGX3_UI_REGISTER &&
           d->src[1].kind == AGX3_UI_REGISTER &&
           d->src[2].kind == AGX3_UI_UNIFORM);
}

/* Unsupported domains leave output and length unchanged. */
#ifdef __cplusplus
extern "C" {
#endif
bool agx3_uniform_integer_encode(enum agx_isa_encoding encoding,
                                 const struct agx3_uniform_integer_desc *d,
                                 uint8_t output[16], uint8_t *length);
#ifdef __cplusplus
}
#endif
