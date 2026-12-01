"""CuTe DSL GC MoE public API."""

from .apis.gc_moe_ll import fp8_fp4_gc_moe_ll, get_block_m_for_gc_moe_ll

from .gc import (
    GCSymmBuffer,
    fp8_fp4_gc_moe,
    get_block_m_for_gc_moe,
    get_symm_buffer_for_gc_moe,
    transform_weights_for_gc_moe,
    clone_weights_for_gc_moe,
)

from .sm90_gc import (
    SM90GCSymmBuffer,
    get_symm_buffer_for_gc_moe_sm90,
    transform_weights_for_gc_moe_sm90,
    sm90_fp8_fp4_gc_moe,
)

from .sm120_gc import (
    SM120GCSymmBuffer,
    get_symm_buffer_for_gc_moe_sm120,
    transform_weights_for_gc_moe_sm120,
    sm120_fp8_fp4_gc_moe,
)

from .common.replicated_experts import PreparedReplicatedExperts, prepare_replicated_experts

__all__ = [
    'PreparedReplicatedExperts',
    'prepare_replicated_experts',
    'SM90GCSymmBuffer',
    'get_symm_buffer_for_gc_moe_sm90',
    'transform_weights_for_gc_moe_sm90',
    'sm90_fp8_fp4_gc_moe',
    'SM120GCSymmBuffer',
    'get_symm_buffer_for_gc_moe_sm120',
    'transform_weights_for_gc_moe_sm120',
    'sm120_fp8_fp4_gc_moe',
    'fp8_fp4_gc_moe_ll',
    'get_block_m_for_gc_moe_ll',
    'GCSymmBuffer',
    'fp8_fp4_gc_moe',
    'get_block_m_for_gc_moe',
    'get_symm_buffer_for_gc_moe',
    'transform_weights_for_gc_moe',
    'clone_weights_for_gc_moe',
]

__version__ = '0.6.2'
