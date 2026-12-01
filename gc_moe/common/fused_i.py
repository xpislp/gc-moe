"""Fused-I transport primitives, staged for integration and GPU validation.

The lane/register coordinates were measured with the existing stmatrix path.
These DSM operations themselves still require end-to-end device validation.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Uint32,Int32,Float32
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from ..ptx.ld_st import mapa_shared

@dsl_user_op
def _store_cluster_byte(ptr:cute.Pointer, peer:Uint32, value:Uint32, *, loc=None,ip=None):
    address=mapa_shared(ptr,Int32(peer),loc=loc,ip=ip)
    llvm.inline_asm(None,[address.ir_value(),value.ir_value()],
                    'st.shared::cluster.u8 [$0], $1;','r,r,~{memory}',
                    has_side_effects=True,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)

@dsl_user_op
def fence_fused_mid(*,loc=None,ip=None):
    # Every writer executes this before the 256-thread epilogue rendezvous;
    # elected arrivals then publish both CTAs' writes to each ready barrier.
    llvm.inline_asm(None,[], 'fence.proxy.async.shared::cluster;', '~{memory}',
                    has_side_effects=True,asm_dialect=llvm.AsmDialect.AD_ATT,loc=loc,ip=ip)

@cute.jit
def store_mid_fp8(cache:cute.Pointer, packed:Uint32, lane:Uint32, warp:Uint32,
                   row_base:Uint32, valid:Uint32,n_block:Uint32,
                   bm:cutlass.Constexpr,part_i:cutlass.Constexpr):
    half=((valid+Uint32(15))&Uint32(~15))//Uint32(2)
    for r in cutlass.range_constexpr(4):
        row=row_base+(lane%Uint32(4))*Uint32(2)+Uint32(r%2)
        if row<valid:
            k=(n_block%Uint32(part_i//64))*Uint32(64)+warp*Uint32(16)+lane//Uint32(4)+Uint32(r//2*8)
            peer=row//half
            offset=(row-peer*half)*Uint32(128)+k%Uint32(128)
            offset^=((offset>>Uint32(7))&Uint32(7))<<Uint32(4)
            dst=cache+(k//Uint32(128))*Uint32(bm//2*128)+offset
            _store_cluster_byte(dst,peer,(packed>>Uint32(r*8))&Uint32(255))

@cute.jit
def store_mid_sf(cache:cute.Pointer,exp0:Uint32,exp1:Uint32,
                  lane:Uint32,warp:Uint32,row_base:Uint32,valid:Uint32,
                  n_block:Uint32,part_i:cutlass.Constexpr):
    # One writer per K32 scale byte. Full-M SF tiles are replicated in both CTAs.
    if warp%Uint32(2)==Uint32(0) and lane<Uint32(4):
        ksf=(n_block%Uint32(part_i//64))*Uint32(2)+warp//Uint32(2)
        for r in cutlass.range_constexpr(2):
            row=row_base+lane*Uint32(2)+Uint32(r)
            if row<valid:
                swrow=(row%Uint32(32))*Uint32(4)+row//Uint32(32)
                offset=ksf//Uint32(4)*Uint32(128*4)+swrow*Uint32(4)+ksf%Uint32(4)
                value=exp0 if r==0 else exp1
                for peer in cutlass.range_constexpr(2):_store_cluster_byte(cache+offset,Uint32(peer),value)

@cute.jit
def store_partial_atom(out:cute.Pointer,values:cute.Tensor,
                       buffer:cutlass.Constexpr,atom:cutlass.Constexpr,
                       row_base:Uint32,valid:Uint32,n_block:Uint32,
                       lane:Uint32,warp:Uint32,hidden:cutlass.Constexpr):
    # out already points to [pool_block, I_partition, 0, 0]. Keep FP32 until
    # all partitions are reduced; BF16 rounding here would change the contract.
    for r in cutlass.range_constexpr(8):
        row=row_base+(lane%Uint32(4))*Uint32(2)+Uint32(r%2)
        col=n_block*Uint32(128)+warp*Uint32(32)+lane//Uint32(4)+Uint32(r//2*8)
        if row<valid:out[row*Uint32(hidden)+col]=Float32(values[buffer,atom,r])
