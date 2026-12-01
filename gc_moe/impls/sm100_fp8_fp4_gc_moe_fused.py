"""Fused W1/SwiGLU/I-partial W2 worker, with an explicit partials pointer ABI."""
import cutlass.cute as cute
from cutlass import Uint32

class GCMoEFusedIKernel:
    def __init__(self, compute):
        if compute.role != 2 or not compute.fused_i:
            raise ValueError('fused wrapper requires a fused compute worker')
        self.compute = compute
        self.grid = compute.compute_sms
        self.smem_bytes = compute.smem_bytes

    @cute.kernel
    def kernel(self, signals: cute.Tensor, peer_ptrs: cute.Tensor, rank_idx: Uint32, num_tokens: Uint32, tensor_maps, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18=None, tensor_map_19=None, tensor_map_20=None, tensor_map_21=None, y_out=None, stats=None):
        self.compute.worker_body(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps, y_out, stats, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18, tensor_map_19, tensor_map_20, tensor_map_21)

    @cute.jit
    def __call__(self, signals: cute.Tensor, peer_ptrs: cute.Tensor, rank_idx: Uint32, num_tokens: Uint32, tensor_maps, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18=None, tensor_map_19=None, tensor_map_20=None, tensor_map_21=None, y_out=None, stats=None):
        self.kernel(signals, peer_ptrs, rank_idx, num_tokens, tensor_maps, activation_clamp, activation_alpha, tensor_map_1, tensor_map_2, tensor_map_3, tensor_map_4, tensor_map_5, tensor_map_6, tensor_map_7, tensor_map_8, tensor_map_9, tensor_map_10, tensor_map_11, tensor_map_12, tensor_map_13, tensor_map_14, tensor_map_15, tensor_map_16, tensor_map_17, tensor_map_18, tensor_map_19, tensor_map_20, tensor_map_21, y_out, stats).launch(
            grid=(self.grid, 1, 1), block=(384, 1, 1),
            max_number_threads=(384, 1, 1), cluster=(2, 1, 1), min_blocks_per_mp=1)
