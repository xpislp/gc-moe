"""Private SMEM middle tile and local FP32 I-partial storage (prototype)."""
from dataclasses import dataclass

@dataclass(frozen=True)
class FusedICache:
    x: int
    sf: int
    ready: int
    end: int
    sf_stride: int = 128

def fused_i_cache(shared_end: int, block_m: int, part_i: int) -> FusedICache:
    if block_m not in (16, 32) or part_i not in (128, 256, 512):
        raise ValueError('unsupported fused I cache geometry')
    x = (shared_end + 1023) // 1024 * 1024
    sf = x + block_m // 2 * part_i
    ready = sf + part_i // 128 * 128 * 4
    return FusedICache(x, sf, ready, ready + part_i // 128 * 8)

@dataclass(frozen=True)
class FusedIPlan:
    hidden: int
    intermediate: int
    block_m: int
    part_i: int
    local_experts: int
    shared_experts: int
    routed_blocks: int
    shared_blocks: int

    @property
    def parts(self): return self.intermediate // self.part_i
    @property
    def clusters(self): return (self.local_experts + self.shared_experts) * self.parts
    @property
    def partial_shape(self):
        return (self.routed_blocks + self.shared_blocks, self.parts, self.block_m, self.hidden)
    @property
    def partial_bytes(self):
        from math import prod
        return prod(self.partial_shape) * 4

def fused_i_plan(hidden, intermediate, block_m, part_i, local_experts, shared_experts,
                 ranks, tokens, topk):
    if (part_i not in (128,256,512) or hidden <= 0 or intermediate <= 0 or
            ranks < 1 or not 1 <= topk <= ranks * local_experts or
            hidden % 256 or intermediate % part_i or
            block_m not in (16,32) or shared_experts not in (0,1) or
            local_experts not in range(1,33) or not 0 <= tokens <= 32):
        raise ValueError('unsupported fused I plan')
    # Allocate all logical pool blocks, not just the recycled input ring.
    # Every valid partial is overwritten; reduction ignores padded rows.
    route_bound = ranks * tokens * topk // block_m + local_experts
    return FusedIPlan(hidden, intermediate, block_m, part_i, local_experts,
                      shared_experts, route_bound,
                      shared_experts * ((tokens + block_m - 1) // block_m))
