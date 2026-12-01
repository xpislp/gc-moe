"""Experimental one-CTA MoE compute over the existing activation pool.

Graph launch-order edges can overlap Dispatch/W1 and W1/W2. Consumers
acquire the corresponding pool-ready signal before reading activations.
The bounded-grid mode loops actual M blocks; ring wrap is not supported.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Uint8, Uint32, Uint64, Float32
from cuda.bindings import driver as cuda
from .sm100_single_cta_pipeline_probe import SingleCtaPipelineProbe
from .sm100_fp8_fp4_gc_moe import _swiglu_pair
from ..layout.gc_moe import SIGNAL_OFFSETS
from ..common.ll_trace import globaltimer
from ..mma.sm100 import kmajor_smem_desc
from ..ptx.tcgen05_cg1 import (mma_mxf8f6f4_k128_1cta,utccp_sf_4x32_1cta,
    commit_1cta,load_eight_columns_1cta,free_1cta)
from ..ptx.tcgen05 import tcgen05_after_thread_sync,tcgen05_before_thread_sync
from ..ptx.tma import tile_g2s_2d, tile_g2s_4d
from ..ptx.ld_st import (EVICT_NORMAL,ld_volatile_u32,ld_volatile_u64,
    ld_acquire_sys_u64,ld_acquire_gpu_u32,ld_acquire_gpu_u64,
    red_release_gpu_add_u32,red_release_gpu_xor_u64)
from ..common.math import (abs_f32,fmax_f32,ue8m0_fp8_scale_exp,
    ue8m0_fp8_inv,f32x2_to_e4m3x2_bits,pack_bf16_pair)


@cute.jit
def _pool_stamp(trace,job,event:cutlass.Constexpr,value):
    ptr=cute.recast_ptr(trace.iterator,dtype=Uint64)
    ptr[job*8+event]=value


@cute.jit
def _wait_expert_count(ptr,publishers):
    packed=ld_volatile_u64(ptr)
    while Uint32(packed>>Uint64(32))!=publishers:
        packed=ld_volatile_u64(ptr)
    return Uint32(ld_acquire_sys_u64(ptr))


class PoolCtaGemm(SingleCtaPipelineProbe):
    def __init__(self,config,buffer,phase,tracing=False,w2_stages=None,wide_epilogue=False,overlap_dispatch=False,persistent_m=False,overlap_w2=False):
        self.overlap_w2=overlap_w2
        self.w1_tiles=config.intermediate//128
        if overlap_w2 and (not persistent_m or not overlap_dispatch):
            raise ValueError("W2 overlap requires bounded grid and Dispatch overlap")
        self.persistent_m=persistent_m
        self.overlap_dispatch=overlap_dispatch and phase==1
        self.pool_tracing=tracing
        if phase not in (1,2) or config.shared_experts != 1:
            raise ValueError('pool prototype requires W1/W2 and one shared expert')
        bm=config.block_m
        self.epi_teams=min(4,bm//8) if phase==1 and wide_epilogue else 1
        self.epi_tokens=bm//self.epi_teams
        self.threads=128*self.epi_teams
        self.phase=phase
        self.local_experts=config.local_experts
        self.ranks=buffer.group.size()
        self.tokens=config.tokens
        self.capacity=buffer.num_max_tokens_per_rank
        self.hidden=config.hidden
        self.intermediate=config.intermediate
        self.topk=buffer.num_topk
        self.shared_gran=config.shared_weight_gran_k
        self.fast=config.fast_math
        self.clamp_enabled=config.clamp != float('inf')
        stages=(6 if bm==16 else 5) if phase==1 else (4 if config.tokens<=8 else 3)
        if phase==2 and w2_stages is not None:stages=w2_stages
        super().__init__(bm,config.hidden if phase==1 else config.intermediate,
            True,stages,phase==1,self.local_experts,
            2*config.intermediate if phase==1 else config.hidden,
            False,True,False,config.fast_math,True,2 if phase==1 else 1)
        self.max_blocks=max(1,(self.ranks*self.tokens+bm-1)//bm)
        self.grid=(self.local_experts+1)*(1 if persistent_m else self.max_blocks)*self.tiles
        layout=buffer.layout
        if self.local_experts*self.max_blocks*bm>layout.ring_tokens:
            raise ValueError('phase-ordered prototype cannot wrap the dispatch ring')
        self.weight_offset=layout.views['l1_topk_weights'].offset
        self.mid_offset=layout.views['l2_acts'].offset
        self.shared_mid_offset=layout.views['shared_l2_acts'].offset
        self.sf_offset=layout.views['l2_acts_sf'].offset
        self.shared_sf_offset=layout.views['shared_l2_acts_sf'].offset
        self.sf_stride=layout.sf_ring_tokens
        self.shared_sf_stride=buffer.shared_l2_acts_sf.shape[0]
        self.metadata_offset=layout.workspace_offsets['token_src_metadata']
        self.combine_offset=layout.views['combine_tokens'].offset

    @cute.jit
    def load_task(self,maps,slab,full,kb,stage,shared,expert,pool,tile):
        base=slab+stage*self.stride
        mp=maps.iterator+Uint32(512 if shared else 0)
        weight_bytes=Uint32(16384 if shared else 8192)*Uint32(self.halves)
        cute.arch.mbarrier_arrive_and_expect_tx(full,Uint32(self.n*128+(self.halves+1)*512)+weight_bytes)
        tile_g2s_2d(base,mp,full,Uint32(kb*128),pool*Uint32(self.n),Uint64(EVICT_NORMAL))
        tile_g2s_2d(base+self.sfa,mp+256,full,pool*Uint32(128),Uint32(kb),Uint64(EVICT_NORMAL))
        sf_row=expert*Uint32(self.k//128)+Uint32(kb)
        if shared:
            sf_row=Uint32(kb//(self.shared_gran//32))
        for half in cutlass.range_constexpr(self.halves):
            row=tile*Uint32(self.tile_rows)+Uint32(half*128)
            tile_g2s_4d(base+self.b+half*16384,mp+128,full,Uint32(0),row,
                Uint32(kb),expert,Uint64(EVICT_NORMAL))
            tile_g2s_2d(base+self.sfb+half*512,mp+384,full,row,sf_row,Uint64(EVICT_NORMAL))

    @cute.jit
    def issue_task(self,slab,tbase,kb,stage,shared,active_n):
        base=slab+stage*self.stride
        utccp_sf_4x32_1cta(kmajor_smem_desc(base+self.sfa,Uint32(128),False,Uint32(0)),
                          tbase+Uint32(self.halves*self.n+4))
        for half in cutlass.range_constexpr(self.halves):
            utccp_sf_4x32_1cta(kmajor_smem_desc(base+self.sfb+half*512,Uint32(128),False,Uint32(0)),
                              tbase+Uint32(self.halves*self.n))
            desc=(Uint32(8)<<24)|(Uint32(1)<<23)|((active_n//Uint32(8))<<17)|Uint32(0 if shared else 5<<7)
            b0,b1,b2,b3=Uint32(0),Uint32(1),Uint32(2),Uint32(3)
            if cutlass.const_expr(self.shared_gran==128):
                if shared:
                    b0,b1,b2,b3=Uint32(kb%4),Uint32(kb%4),Uint32(kb%4),Uint32(kb%4)
            mma_mxf8f6f4_k128_1cta(
                kmajor_smem_desc(base+self.b+half*16384,Uint32(1024),True,Uint32(0)),
                kmajor_smem_desc(base,Uint32(1024),True,Uint32(0)),
                tbase+Uint32(half*self.n),Uint32(kb>0),
                desc|(b0<<29),desc|(b1<<29)|Uint32(16),
                desc|(b2<<29)|Uint32(32),desc|(b3<<29)|Uint32(48),
                tbase+Uint32(self.halves*self.n),tbase+Uint32(self.halves*self.n+4))

    @cute.kernel
    def kernel(self,maps:cute.Tensor,signals:cute.Tensor,peers:cute.Tensor,
               rank:Uint32,clamp:Float32,trace:cute.Tensor):
        tid=cute.arch.thread_idx()[0]
        warp,lane=tid//32,tid%32
        job=cute.arch.block_idx()[0]
        tile=Uint32(job%self.tiles)
        owner=Uint32((job//self.tiles)%(self.local_experts+1))
        m=Uint32(job//(self.tiles*(self.local_experts+1)))
        if cutlass.const_expr(self.pool_tracing):
            if tid==0:
                for event in cutlass.range_constexpr(8):
                    _pool_stamp(trace,job,event,Uint64(0))
                _pool_stamp(trace,job,0,globaltimer())
        if cutlass.const_expr(self.overlap_w2 and self.phase==2):
            owner=(owner+Uint32(self.local_experts))%Uint32(self.local_experts+1)
        shared=owner==Uint32(self.local_experts)
        expert=Uint32(0) if shared else owner
        count=Uint32(self.tokens)
        pool=m
        if not shared:
            gen=ld_volatile_u32(signals.iterator+SIGNAL_OFFSETS['recv_parity']//4)&Uint32(1)
            recv=signals.iterator+SIGNAL_OFFSETS['expert_recv_count_sum']//4+gen*Uint32(self.local_experts*2)
            if cutlass.const_expr(self.overlap_dispatch):
                if lane==0:
                    for e in cutlass.range_constexpr(self.local_experts):
                        if Uint32(e)<=expert:
                            received=_wait_expert_count(recv+Uint32(e*2),Uint32(self.ranks))
                            if Uint32(e)==expert:
                                count=received
                            else:
                                pool+=(received+Uint32(self.n-1))//Uint32(self.n)
                count=cute.arch.shuffle_sync(count,Uint32(0))
                pool=cute.arch.shuffle_sync(pool,Uint32(0))
            else:
                count=Uint32(recv[expert*Uint32(2)])
                for e in cutlass.range_constexpr(self.local_experts):
                    if Uint32(e)<expert:
                        pool+=(Uint32(recv[e*2])+Uint32(self.n-1))//Uint32(self.n)
        if m*Uint32(self.n)<count:
            allocator=cutlass.utils.SmemAllocator()
            slab=cute.recast_ptr(allocator.allocate(self.smem,1024),dtype=Uint8)
            full=cute.recast_ptr(slab+self.full,dtype=Uint64)
            empty=cute.recast_ptr(slab+self.empty,dtype=Uint64)
            tptr=cute.recast_ptr(slab+self.tptr,dtype=Uint32)
            amax=cute.recast_ptr(slab+self.amax,dtype=Float32)
            if warp==0:
                cute.arch.alloc_tmem(self.cols,tptr,is_two_cta=False)
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            cute.arch.barrier()
            tbase=tptr[0]
            if cutlass.const_expr(self.pool_tracing):
                if tid==0:_pool_stamp(trace,job,1,globaltimer())
            pool_start=pool
            iterations=(count+Uint32(self.n-1))//Uint32(self.n) if cutlass.const_expr(self.persistent_m) else Uint32(1)
            for mi in cutlass.range(iterations):
                pool=pool_start+Uint32(mi)
                valid=min(Uint32(self.n),count-(m+Uint32(mi))*Uint32(self.n))
                active_n=(valid+Uint32(7))&Uint32(~7)
                if tid==0:
                    for s in cutlass.range_constexpr(self.stages):
                        cute.arch.mbarrier_init(full+s,1)
                        cute.arch.mbarrier_init(empty+s,1)
                    cute.arch.mbarrier_init_fence()
                cute.arch.barrier()
                if warp==0:
                    with cute.arch.elect_one():
                        if cutlass.const_expr(self.overlap_dispatch):
                            if not shared:
                                ready=signals.iterator+SIGNAL_OFFSETS['l1_full_count']//4+pool
                                while ld_acquire_gpu_u32(ready)!=Uint32(self.n):
                                    pass
                        if cutlass.const_expr(self.overlap_w2 and self.phase==2):
                            if shared:
                                ready=signals.iterator+SIGNAL_OFFSETS['shared_l2_full_count']//4+pool
                                while ld_acquire_gpu_u32(ready)!=Uint32(self.w1_tiles):
                                    pass
                            else:
                                ready=cute.recast_ptr(signals.iterator+SIGNAL_OFFSETS['l2_full_mask']//4,dtype=Uint64)+pool
                                while ld_acquire_gpu_u64(ready)!=Uint64((1<<self.w1_tiles)-1):
                                    pass
                        for kb in cutlass.range(self.k//128):
                            s=kb%self.stages
                            cute.arch.mbarrier_wait(empty+s,Uint32((kb//self.stages+1)%2))
                            self.load_task(maps,slab,full+s,kb,s,shared,expert,pool,tile)
                            if cutlass.const_expr(self.pool_tracing):
                                if kb==0:_pool_stamp(trace,job,2,globaltimer())
                if warp==1:
                    with cute.arch.elect_one():
                        for kb in cutlass.range(self.k//128):
                            s=kb%self.stages
                            cute.arch.mbarrier_wait(full+s,Uint32((kb//self.stages)%2))
                            tcgen05_after_thread_sync()
                            if cutlass.const_expr(self.pool_tracing):
                                if kb==0:_pool_stamp(trace,job,3,globaltimer())
                            self.issue_task(slab,tbase,kb,s,shared,active_n)
                            commit_1cta(empty+s)
                        last=self.k//128-1
                        cute.arch.mbarrier_wait(empty+last%self.stages,Uint32((last//self.stages)%2))
                        if cutlass.const_expr(self.pool_tracing):_pool_stamp(trace,job,4,globaltimer())
                cute.arch.barrier()
                tcgen05_after_thread_sync()
                epi_warp=warp%4
                token_base=Uint32(warp//4*self.epi_tokens)
                values=cute.make_rmem_tensor((self.epi_tokens,self.halves),Float32)
                for chunk in cutlass.range_constexpr(self.epi_tokens//8):
                    if token_base+Uint32(chunk*8)<valid:
                        for half in cutlass.range_constexpr(self.halves):
                            v=load_eight_columns_1cta(tbase+Uint32(half*self.n+chunk*8)+token_base+Uint32(epi_warp*32<<16))
                            for j in cutlass.range_constexpr(8):
                                values[chunk*8+j,half]=v[j]
                if cutlass.const_expr(self.pool_tracing):
                    if tid==0:_pool_stamp(trace,job,5,globaltimer())
                byte_base=cute.recast_ptr(signals.iterator,dtype=Uint8)
                if cutlass.const_expr(self.phase==1):
                    route=cute.recast_ptr(byte_base+self.weight_offset,dtype=Float32)
                    for col in cutlass.range_constexpr(self.epi_tokens):
                        token=token_base+Uint32(col)
                        if token<valid:
                            g0=cute.arch.shuffle_sync(values[col,0],Uint32(lane&~8))
                            u0=cute.arch.shuffle_sync(values[col,0],Uint32(lane|8))
                            g1=cute.arch.shuffle_sync(values[col,self.halves-1],Uint32(lane&~8))
                            u1=cute.arch.shuffle_sync(values[col,self.halves-1],Uint32(lane|8))
                            weight=Float32(1)
                            if not shared:
                                weight=route[pool*Uint32(self.n)+token]
                            a0,a1=_swiglu_pair(g0,g1,u0,u1,weight,weight,clamp,Float32(1),
                                              self.clamp_enabled,False,self.fast)
                            values[col,0]=a0
                            values[col,1]=a1
                            p0,p1=abs_f32(a0),abs_f32(a1)
                            for shift in cutlass.range_constexpr(5):
                                p0=fmax_f32(p0,cute.arch.shuffle_sync_bfly(p0,1<<shift))
                                p1=fmax_f32(p1,cute.arch.shuffle_sync_bfly(p1,1<<shift))
                            if lane==0:
                                amax[token*8+epi_warp*2]=p0
                                amax[token*8+epi_warp*2+1]=p1
                    cute.arch.barrier()
                    mid=byte_base+Uint32(self.shared_mid_offset if shared else self.mid_offset)
                    sf=byte_base+Uint32(self.shared_sf_offset if shared else self.sf_offset)
                    stride=Uint32(self.shared_sf_stride if shared else self.sf_stride)
                    for col in cutlass.range_constexpr(self.epi_tokens):
                        token=token_base+Uint32(col)
                        if token<valid:
                            e0=ue8m0_fp8_scale_exp(fmax_f32(amax[token*8+epi_warp*2],amax[token*8+(epi_warp^1)*2]))
                            e1=ue8m0_fp8_scale_exp(fmax_f32(amax[token*8+epi_warp*2+1],amax[token*8+(epi_warp^1)*2+1]))
                            q0,q1=cute.arch.mul_packed_f32x2((values[col,0],values[col,self.halves-1]),
                                (ue8m0_fp8_inv(e0),ue8m0_fp8_inv(e1)),rnd='rn',ftz=False)
                            packed=f32x2_to_e4m3x2_bits(q0,q1)
                            channel=Uint32((tid%128)//16*8+tid%8)
                            if lane&8==0:
                                off=(pool*Uint32(self.n)+token)*Uint32(self.intermediate)+tile*Uint32(self.halves*64)+channel
                                mid[off]=Uint8(packed&Uint32(255))
                                mid[off+Uint32(64)]=Uint8((packed>>8)&Uint32(255))
                            if lane==0 and warp%2==0:
                                sf_row=pool*Uint32(128)+(token%Uint32(32))*Uint32(4)+token//Uint32(32)
                                group=tile*Uint32(self.halves*2)+Uint32(epi_warp//2)
                                off=((group//Uint32(4))*stride+sf_row)*Uint32(4)+group%Uint32(4)
                                sf[off]=Uint8(e0)
                                sf[off+Uint32(2)]=Uint8(e1)
                else:
                    meta=cute.recast_ptr(byte_base+self.metadata_offset,dtype=Uint32)
                    for col in cutlass.range_constexpr(self.epi_tokens):
                        token=token_base+Uint32(col)
                        if token<valid:
                            src_rank,src_token,src_slot=rank,pool*Uint32(self.n)+token,Uint32(self.topk)
                            if not shared:
                                rec=(pool*Uint32(self.n)+token)*Uint32(3)
                                src_rank,src_token,src_slot=Uint32(meta[rec]),Uint32(meta[rec+1]),Uint32(meta[rec+2])
                            value=values[col,0]
                            neighbor=cute.arch.shuffle_sync_bfly(value,Uint32(1))
                            packed=pack_bf16_pair(value,neighbor)
                            address=Uint64(peers[src_rank])+Uint64(self.combine_offset)+(
                                Uint64(src_slot)*Uint64(self.capacity)+Uint64(src_token))*Uint64(self.hidden*2)+(
                                Uint64(tile)*Uint64(128)+Uint64(tid%128))*Uint64(2)
                            dst=cute.make_ptr(Uint32,address,cute.AddressSpace.gmem,assumed_align=4)
                            if lane%2==0:
                                dst[0]=packed
                if cutlass.const_expr(self.pool_tracing):
                    if tid==0:_pool_stamp(trace,job,6,globaltimer())
                cute.arch.fence_view_async_tmem_load()
                tcgen05_before_thread_sync()
                cute.arch.barrier()
                if cutlass.const_expr(self.overlap_w2 and self.phase==1):
                    if tid==0:
                        if shared:
                            ready=signals.iterator+SIGNAL_OFFSETS['shared_l2_full_count']//4+pool
                            red_release_gpu_add_u32(ready,Uint32(1))
                        else:
                            ready=cute.recast_ptr(signals.iterator+SIGNAL_OFFSETS['l2_full_mask']//4,dtype=Uint64)+pool
                            red_release_gpu_xor_u64(ready,Uint64(1)<<Uint64(tile))
            if warp==0:
                free_1cta(tbase,Uint32(self.cols))
            if cutlass.const_expr(self.pool_tracing):
                if tid==0:_pool_stamp(trace,job,7,globaltimer())

    @cute.jit
    def __call__(self,maps:cute.Tensor,signals:cute.Tensor,peers:cute.Tensor,
                 rank:Uint32,clamp:Float32,trace:cute.Tensor,stream:cuda.CUstream):
        self.kernel(maps,signals,peers,rank,clamp,trace).launch(
            grid=(self.grid,1,1),block=(self.threads,1,1),max_number_threads=(self.threads,1,1),stream=stream)
