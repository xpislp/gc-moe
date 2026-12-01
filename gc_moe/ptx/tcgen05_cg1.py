"""Single-CTA primitives for the isolated small-token compute prototype."""
from __future__ import annotations
import cutlass.cute as cute
from cutlass import Uint32, Uint64, Float32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass._mlir import ir

@dsl_user_op
def mma_mxf8f6f4_1cta(desc_a: Uint64, desc_b: Uint64,
                      accum_tmem: Uint32, accumulate: Uint32,
                      instr_desc_hi: Uint32, sfa_tmem: Uint32,
                      sfb_tmem: Uint32, *, loc=None, ip=None) -> None:
    """Issue reference 1CTA FP8×FP4 blockscaled MMA into FP32 TMEM."""
    operands = [accum_tmem, desc_a, desc_b, instr_desc_hi,
                accumulate, sfa_tmem, sfb_tmem]
    llvm.inline_asm(
        None, [x.ir_value(loc=loc, ip=ip) for x in operands],
        '{ .reg .pred p; '
        'setp.ne.b32 p, $4, 0; '
        'tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale '
        '[$0], $1, $2, $3, [$5], [$6], p; }',
        'r,l,l,r,r,r,r', has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def mma_mxf8f6f4_k128_1cta(desc_a: Uint64, desc_b: Uint64,
                          accum_tmem: Uint32, first_accumulate: Uint32,
                          instr0: Uint32, instr1: Uint32,
                          instr2: Uint32, instr3: Uint32,
                          sfa_tmem: Uint32, sfb_tmem: Uint32,
                          *, loc=None, ip=None) -> None:
    """Same four ordered K32 MMAs; reuse two local descriptor registers.

    Each original K128 stage descriptor starts on a 1024B boundary. Its
    encoded low-14-bit start is 64-unit aligned, so +2/+4/+6 cannot carry
    into reserved/layout bits. No asynchronous memory pointer is mutated.
    """
    operands = [accum_tmem, desc_a, desc_b, instr0, instr1,
                instr2, instr3, first_accumulate, sfa_tmem, sfb_tmem]
    llvm.inline_asm(
        None, [x.ir_value(loc=loc, ip=ip) for x in operands],
        '{ .reg .pred p; .reg .b64 mma_desc_a, mma_desc_b; '
        'mov.b64 mma_desc_a, $1; mov.b64 mma_desc_b, $2; '
        'setp.ne.b32 p, $7, 0; '
        'tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale '
        '[$0], mma_desc_a, mma_desc_b, $3, [$8], [$9], p; '
        'add.u64 mma_desc_a, mma_desc_a, 2; '
        'add.u64 mma_desc_b, mma_desc_b, 2; '
        'setp.ne.b32 p, 1, 0; '
        'tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale '
        '[$0], mma_desc_a, mma_desc_b, $4, [$8], [$9], p; '
        'add.u64 mma_desc_a, mma_desc_a, 2; '
        'add.u64 mma_desc_b, mma_desc_b, 2; '
        'tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale '
        '[$0], mma_desc_a, mma_desc_b, $5, [$8], [$9], p; '
        'add.u64 mma_desc_a, mma_desc_a, 2; '
        'add.u64 mma_desc_b, mma_desc_b, 2; '
        'tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale '
        '[$0], mma_desc_a, mma_desc_b, $6, [$8], [$9], p; }',
        'r,l,l,r,r,r,r,r,r,r', has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT)


@dsl_user_op
def utccp_sf_4x32_1cta(smem_desc: Uint64, tmem_col: Uint32,
                       *, loc=None, ip=None) -> None:
    """Copy 128 packed-int32 UE8M0 elements (512 bytes) to TMEM."""
    llvm.inline_asm(
        None, [tmem_col.ir_value(loc=loc, ip=ip),
               smem_desc.ir_value(loc=loc, ip=ip)],
        'tcgen05.cp.cta_group::1.32x128b.warpx4 [$0], $1;',
        'r,l', has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT)



@dsl_user_op
def commit_1cta(bar: cute.Pointer, *, loc=None, ip=None):
    llvm.inline_asm(None, [bar.toint(loc=loc, ip=ip).ir_value()],
        'tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];',
        'r', has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT)

@dsl_user_op
def load_column_1cta(address: Uint32, *, loc=None, ip=None):
    value = llvm.inline_asm(T.i32(), [address.ir_value(loc=loc, ip=ip)],
        'tcgen05.ld.sync.aligned.32x32b.x1.b32 {$0}, [$1];', '=r,r',
        has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT)
    return Float32(llvm.bitcast(T.f32(), value))

@dsl_user_op
def free_1cta(address: Uint32, columns: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(None, [address.ir_value(loc=loc, ip=ip), columns.ir_value(loc=loc, ip=ip)],
        'tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, $1;', 'r,r',
        has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT)

@dsl_user_op
def load_eight_columns_1cta(address: Uint32, *, loc=None, ip=None):
    values = llvm.inline_asm(
        ir.Type.parse('!llvm.struct<(i32,i32,i32,i32,i32,i32,i32,i32)>'),
        [address.ir_value(loc=loc, ip=ip)],
        'tcgen05.ld.sync.aligned.32x32b.x8.b32 '
        '{$0,$1,$2,$3,$4,$5,$6,$7}, [$8];', '=r,=r,=r,=r,=r,=r,=r,=r,r',
        has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT)
    return tuple(Float32(llvm.bitcast(T.f32(), llvm.extractvalue(T.i32(), values, [i]))) for i in range(8))
