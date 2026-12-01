"""Correctness-first CG1 primitive probe, not a production MoE entry point.

One CTA owns both128-channel halves. Staging is serial here so arithmetic,
TMEM output mapping and SF placement can be checked before pipelining.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Uint8, Uint32, Uint64, Float32
from ..ptx.tcgen05_cg1 import (mma_mxf8f6f4_k128_1cta, utccp_sf_4x32_1cta,
                              commit_1cta, load_column_1cta, free_1cta)
from ..ptx.tcgen05 import tcgen05_after_thread_sync, tcgen05_before_thread_sync
from ..ptx.tma import tile_g2s_2d, tile_g2s_4d
from ..ptx.ld_st import EVICT_NORMAL
from ..mma.sm100 import kmajor_smem_desc

class SingleCtaGemmProbe:
    def __init__(self, tokens, k, fp4):
        if tokens not in (8,16,32) or k %128:
            raise ValueError('probe supports N8/16/32 and K128-aligned inputs')
        self.n,self.k,self.fp4=tokens,k,fp4
        self.a=0
        self.b=tokens*128
        self.sfa=self.b+32768
        self.sfb=self.sfa+512
        self.full=self.sfb+1024
        self.done=self.full+8
        self.tptr=self.done+8
        self.smem=self.tptr+4
        self.cols=1 << (2*tokens+8-1).bit_length()

    @cute.kernel
    def kernel(self, maps: cute.Tensor, output: cute.Tensor):
        tid=cute.arch.thread_idx()[0]
        warp=tid//32
        alloc=cutlass.utils.SmemAllocator()
        slab=cute.recast_ptr(alloc.allocate(self.smem,1024),dtype=Uint8)
        a=slab+self.a
        b=slab+self.b
        sfa=slab+self.sfa
        sfb=slab+self.sfb
        full=cute.recast_ptr(slab+self.full,dtype=Uint64)
        done=cute.recast_ptr(slab+self.done,dtype=Uint64)
        tptr=cute.recast_ptr(slab+self.tptr,dtype=Uint32)
        if tid==0:
            cute.arch.mbarrier_init(full,1)
            cute.arch.mbarrier_init(done,1)
            cute.arch.mbarrier_init_fence()
        if warp==0:
            cute.arch.alloc_tmem(self.cols,tptr,is_two_cta=False)
        cute.arch.barrier()
        tbase=tptr[0]
        for kb in cutlass.range(self.k//128):
            if tid==0:
                weight_bytes=16384 if self.fp4 else 32768
                cute.arch.mbarrier_arrive_and_expect_tx(full,self.n*128+weight_bytes+1536)
                tile_g2s_2d(a,maps.iterator,full,Uint32(kb*128),Uint32(0),Uint64(EVICT_NORMAL))
                tile_g2s_2d(sfa,maps.iterator+256,full,Uint32(0),Uint32(kb),Uint64(EVICT_NORMAL))
                for half in cutlass.range_constexpr(2):
                    tile_g2s_4d(b+half*16384,maps.iterator+128,full,Uint32(0),
                        Uint32(half*128),Uint32(kb),Uint32(0),Uint64(EVICT_NORMAL))
                    tile_g2s_2d(sfb+half*512,maps.iterator+384,full,Uint32(half*128),Uint32(kb),Uint64(EVICT_NORMAL))
            cute.arch.mbarrier_wait(full,Uint32(kb%2))
            tcgen05_after_thread_sync()
            if warp==0:
                with cute.arch.elect_one():
                    utccp_sf_4x32_1cta(kmajor_smem_desc(sfa,Uint32(128),False,Uint32(0)),tbase+Uint32(2*self.n+4))
                    for half in cutlass.range_constexpr(2):
                        utccp_sf_4x32_1cta(kmajor_smem_desc(sfb+half*512,Uint32(128),False,Uint32(0)),tbase+Uint32(2*self.n))
                        desc=(Uint32(8)<<24)|(Uint32(1)<<23)|(Uint32(self.n//8)<<17)|Uint32(5<<7 if self.fp4 else 0)
                        mma_mxf8f6f4_k128_1cta(
                            kmajor_smem_desc(b+half*16384,Uint32(1024),True,Uint32(0)),
                            kmajor_smem_desc(a,Uint32(1024),True,Uint32(0)),
                            tbase+Uint32(half*self.n),Uint32(kb>0),desc,
                            desc|Uint32(1<<29)|Uint32(16),
                            desc|Uint32(2<<29)|Uint32(32),
                            desc|Uint32(3<<29)|Uint32(48),
                            tbase+Uint32(2*self.n),tbase+Uint32(2*self.n+4))
                    commit_1cta(done)
            cute.arch.mbarrier_wait(done,Uint32(kb%2))
            tcgen05_after_thread_sync()
            cute.arch.barrier()
        for half in cutlass.range_constexpr(2):
            for col in cutlass.range_constexpr(self.n):
                value=load_column_1cta(tbase+Uint32(half*self.n+col)+Uint32(warp*32<<16))
                output[col*256+half*128+tid]=value
        cute.arch.fence_view_async_tmem_load()
        tcgen05_before_thread_sync()
        cute.arch.barrier()
        if warp==0:
            free_1cta(tbase,Uint32(self.cols))

    @cute.jit
    def __call__(self,maps: cute.Tensor,output: cute.Tensor):
        self.kernel(maps,output).launch(grid=(1,1,1),block=(128,1,1),
            max_number_threads=(128,1,1))
