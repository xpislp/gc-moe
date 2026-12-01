"""Two-node experiment: cooperative dispatch/GEMM followed by combine.

The graph dependency replaces per-CTA completion flags and in-kernel SMEM
repurposing. Neither node is intended to be launched without that dependency.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Uint8, Uint32, Uint64
from .sm100_fp8_fp4_gc_moe_single import GCMoESingleKernel


class GCMoESplitKernel(GCMoESingleKernel):
    def __init__(self, dispatch, compute, finalize, physical_grid, finalize_only=False):
        super().__init__(dispatch, compute, finalize, physical_grid)
        if physical_grid != compute.compute_sms + dispatch.dispatch_sms:
            raise ValueError('split experiment uses dedicated dispatch CTA pairs')
        self.finalize_only = finalize_only
        if finalize_only:
            self.grid = finalize.finalize_sms
            self.smem_bytes = finalize.smem_bytes

    @cute.kernel
    def kernel(self, signals: cute.Tensor, peer_ptrs: cute.Tensor, rank_idx: Uint32, num_tokens: Uint32, tensor_maps, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18=None, tensor_map_19=None, tensor_map_20=None, tensor_map_21=None, y_out=None, stats=None):
        if cutlass.const_expr(self.finalize_only):
            alloc = cutlass.utils.SmemAllocator()
            slab = cute.recast_ptr(alloc.allocate(self.smem_bytes, 1024), dtype=Uint8)
            self.finalize.worker_body(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps, y_out, stats, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18, tensor_map_19, tensor_map_20, tensor_map_21, slab)
        else:
            block, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
            lane = tid % 32
            alloc = cutlass.utils.SmemAllocator()
            slab = cute.recast_ptr(alloc.allocate(self.smem_bytes, 1024), dtype=Uint8)
            if block < self.dispatch.dispatch_sms:
                self.dispatch.worker_body(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps, y_out, stats, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18, tensor_map_19, tensor_map_20, tensor_map_21, slab, Uint32(block))
            if block >= self.dispatch.dispatch_sms:
                self.compute.worker_body(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps, y_out, stats, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18, tensor_map_19, tensor_map_20, tensor_map_21, slab, Uint32(block - self.dispatch.dispatch_sms))
