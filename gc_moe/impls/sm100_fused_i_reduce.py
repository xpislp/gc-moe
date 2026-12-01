"""Reduce local FP32 I partials, round each expert once, then peer scatter."""
import cutlass
import cutlass.cute as cute
from cutlass import Uint32,Uint64,Float32,Int32
from ..layout.gc_moe import SIGNAL_OFFSETS
from ..layout.sym_buffer import mapped_peer_base
from ..ptx.ld_st import ld_volatile_u32,ld_volatile_u64
from ..common.math import pack_bf16_pair
from .sm100_fp8_fp4_gc_moe import _load_w2_source_metadata

class FusedIReduce:
    def __init__(self,worker,plan):
        self.hidden=worker.hidden
        self.bm=worker.block_m
        self.parts=plan.parts
        self.routed_bound=plan.routed_blocks
        self.local_experts=worker.local_experts
        self.shared=worker.shared_experts
        self.ranks=worker.num_ranks
        self.capacity=worker.capacity
        self.tokens=worker.num_tokens
        self.topk=worker.topk
        self.metadata_words=worker.metadata_words
        self.combine_words=worker.combine_words
        self.grid=(self.local_experts+self.shared)*(self.hidden//128)

    @cute.kernel
    def kernel(self,signals:cute.Tensor,peers:cute.Tensor,partials:cute.Tensor,rank:Uint32):
        tid,_,_=cute.arch.thread_idx();block,_,_=cute.arch.block_idx();lane=Uint32(tid%32)
        owner=Uint32(block)//Uint32(self.hidden//128)
        column=(Uint32(block)%Uint32(self.hidden//128))*Uint32(128)+lane*Uint32(4)
        shared=owner==Uint32(self.local_experts)
        count=Uint32(self.tokens)
        pool_base=Uint32(0)
        if not shared:
            gen=ld_volatile_u32(signals.iterator+SIGNAL_OFFSETS['recv_parity']//4)&Uint32(1)
            received=Uint32(0)
            if lane<Uint32(self.local_experts):
                received=Uint32(ld_volatile_u64(signals.iterator+SIGNAL_OFFSETS['expert_recv_count_sum']//4+
                               gen*Uint32(self.local_experts*2)+lane*Uint32(2)))
            count=cute.arch.shuffle_sync(received,owner)
            before=Uint32(0)
            if lane<owner:before=(received+Uint32(self.bm-1))//Uint32(self.bm)
            pool_base=cute.arch.warp_redux_sync(before,'add')
        # A warp owns one token and 128 adjacent columns. Eight independent
        # tokens advance together instead of serializing all rows in a CTA.
        token=Uint32(tid)//Uint32(32)
        while token<count:
            pool=pool_base+token//Uint32(self.bm)
            row=token%Uint32(self.bm)
            partial_pool=pool
            if shared:partial_pool+=Uint32(self.routed_bound)
            totals=cute.make_rmem_tensor(cute.make_layout((4,)),Float32)
            totals.fill(Float32(0))
            for part in cutlass.range_constexpr(self.parts):
                offset=(Uint64(partial_pool)*Uint64(self.parts)+Uint64(part))*Uint64(self.bm*self.hidden)+Uint64(row*self.hidden+column)
                for c in cutlass.range_constexpr(4):
                    totals[c]=totals[c]+Float32(partials[offset+Uint64(c)])
            meta=_load_w2_source_metadata(signals.iterator+self.metadata_words,row,Uint32(self.bm),
                   pool*Uint32(self.bm)+row,rank,shared,self.topk,self.shared>0)
            addr=mapped_peer_base(peers,meta[0],self.ranks)+Uint64(self.combine_words*4)+ \
                 (Uint64(meta[2])*Uint64(self.capacity)+Uint64(meta[1]))*Uint64(self.hidden*2)+Uint64(column*2)
            dst=cute.make_ptr(Uint32,addr,cute.AddressSpace.gmem,assumed_align=8)
            dst[0]=pack_bf16_pair(totals[0],totals[1])
            dst[1]=pack_bf16_pair(totals[2],totals[3])
            token+=Uint32(8)

    @cute.jit
    def __call__(self,signals:cute.Tensor,peers:cute.Tensor,partials:cute.Tensor,rank:Uint32):
        self.kernel(signals,peers,partials,rank).launch(grid=(self.grid,1,1),block=(256,1,1))
