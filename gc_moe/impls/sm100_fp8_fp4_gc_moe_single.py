"""Experimental single-launch workers. Host must prove full-grid residency.

The dispatch and math use all 384 threads and the same shared allocation.
A cluster rendezvous retires math's DSM accesses before combine reuses it.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Uint8, Uint32, Uint64
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from ..layout.gc_moe import SIGNAL_OFFSETS
from ..ptx.ld_st import ld_volatile_u64, ld_acquire_gpu_u64
from ..ptx.utils import warpgroup_reg_alloc


@dsl_user_op
def _invalidate_barrier(ptr: cute.Pointer, *, loc=None, ip=None):
    # PTX requires invalidation before a live barrier's storage is repurposed.
    llvm.inline_asm(None, [Uint32(ptr.toint()).ir_value()],
        'mbarrier.inval.shared::cta.b64 [$0];', 'r,~{memory}', has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _store_completion(ptr: cute.Pointer, value: Uint64, *, loc=None, ip=None):
    llvm.inline_asm(None, [ptr.toint().ir_value(), value.ir_value()],
        'st.release.gpu.global.u64 [$0], $1;', 'l,l,~{memory}', has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


class GCMoESingleKernel:
    def __init__(self, dispatch, compute, finalize, physical_grid):
        if (dispatch.role, compute.role, finalize.role) != (1, 2, 3):
            raise ValueError('single kernel needs three specialized worker bodies')
        if dispatch.dispatch_warps != 12 or dispatch.dispatch_sms % 2:
            raise ValueError('dispatch must use all 384 threads and complete clusters')
        if compute.compute_sms % 2 or finalize.finalize_sms % 2:
            raise ValueError('worker grids must consist of complete CTA pairs')
        if finalize.finalize_sms > compute.compute_sms:
            raise ValueError('combine grid exceeds cooperative grid')
        self.dispatch, self.compute, self.finalize = dispatch, compute, finalize
        self.grid = physical_grid
        if physical_grid not in (compute.compute_sms, compute.compute_sms + dispatch.dispatch_sms):
            raise ValueError("invalid single worker physical grid")
        self.smem_bytes = max(dispatch.smem_bytes, compute.smem_bytes, finalize.smem_bytes)
        self.done_words = SIGNAL_OFFSETS['shared_l2_full_count'] // 4 + 1024
        if (compute.capacity + 7) // 8 > 1024 or 1024 + self.grid * 32 > 8192:
            raise ValueError('completion flags overlap shared counters or trace storage')

    @cute.kernel
    def kernel(self, signals: cute.Tensor, peer_ptrs: cute.Tensor, rank_idx: Uint32, num_tokens: Uint32, tensor_maps, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18=None, tensor_map_19=None, tensor_map_20=None, tensor_map_21=None, y_out=None, stats=None):
        block, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tid % 32
        # Per-CTA 64-bit generations count single-kernel calls independently
        # of normal-LL calls. All invocations use this device's same full grid.
        own_flag = cute.recast_ptr(signals.iterator + self.done_words + Uint32(block * 32), dtype=Uint64)
        epoch = ld_volatile_u64(own_flag) + Uint64(1)
        alloc = cutlass.utils.SmemAllocator()
        slab = cute.recast_ptr(alloc.allocate(self.smem_bytes, 1024), dtype=Uint8)
        if block >= self.grid - self.dispatch.dispatch_sms:
            self.dispatch.worker_body(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps, y_out, stats, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18, tensor_map_19, tensor_map_20, tensor_map_21, slab, Uint32(block - (self.grid - self.dispatch.dispatch_sms)))
            cute.arch.sync_threads()
            if warp == 1 and lane < self.dispatch.dispatch_warps:
                bars = cute.recast_ptr(slab + self.dispatch.shared_layout.dispatch_bars, dtype=Uint64)
                _invalidate_barrier(bars + lane)
        cute.arch.sync_threads()
        if block < self.compute.compute_sms:
            self.compute.worker_body(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps, y_out, stats, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18, tensor_map_19, tensor_map_20, tensor_map_21, slab)
        cute.arch.sync_threads()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if block < self.finalize.finalize_sms:
            if warp == 2:
                cta_rank, _, _ = cute.arch.block_in_cluster_idx()
                if lane < self.compute.math_stages:
                    _invalidate_barrier(cute.recast_ptr(slab + self.compute.shared_layout.data_empty, dtype=Uint64) + lane)
                    if cta_rank == 0:
                        _invalidate_barrier(cute.recast_ptr(slab + self.compute.shared_layout.data_full, dtype=Uint64) + lane)
                if lane < self.compute.accum_stages:
                    _invalidate_barrier(cute.recast_ptr(slab + self.compute.shared_layout.accum_full, dtype=Uint64) + lane)
                    if cta_rank == 0:
                        _invalidate_barrier(cute.recast_ptr(slab + self.compute.shared_layout.accum_empty, dtype=Uint64) + lane)
                if lane < 2:
                    _invalidate_barrier(cute.recast_ptr(slab + self.compute.shared_layout.task_full, dtype=Uint64) + lane)
                    if cta_rank == 0:
                        _invalidate_barrier(cute.recast_ptr(slab + self.compute.shared_layout.task_empty, dtype=Uint64) + lane)
        cute.arch.sync_threads()
        if tid == 0:
            _store_completion(own_flag, epoch)
        if block < self.finalize.finalize_sms:
            # Math leaves this WG at 40 registers; footer expects 48. The
            # other two WGs retain 208, so this increment fits the SM budget.
            if warp < 4:
                warpgroup_reg_alloc(48)
            if warp == 0:
                worker = Uint32(lane)
                while worker < Uint32(self.grid):
                    flag = cute.recast_ptr(signals.iterator + self.done_words + worker * Uint32(32), dtype=Uint64)
                    while ld_volatile_u64(flag) != epoch:
                        pass
                    while ld_acquire_gpu_u64(flag) != epoch:
                        pass
                    worker += Uint32(32)
            # Import all workers' output stores before any footer publication
            # or output read. Whole-grid residency is a host-side precondition.
            cute.arch.sync_threads()
            self.finalize.worker_body(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps, y_out, stats, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18, tensor_map_19, tensor_map_20, tensor_map_21, slab)

    @cute.jit
    def __call__(self, signals: cute.Tensor, peer_ptrs: cute.Tensor, rank_idx: Uint32, num_tokens: Uint32, tensor_maps, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18=None, tensor_map_19=None, tensor_map_20=None, tensor_map_21=None, y_out=None, stats=None):
        self.kernel(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18, tensor_map_19, tensor_map_20, tensor_map_21, y_out, stats).launch(
            grid=(self.grid, 1, 1), block=(384, 1, 1),
            max_number_threads=(384, 1, 1), cluster=(2, 1, 1), min_blocks_per_mp=1)
