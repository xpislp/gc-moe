"""Opt-in per-CTA timestamps. Nanoseconds are comparable only within one GPU.

The trace uses an otherwise unused signal tail, guarded on the host. Each
slot has a single writer; no atomics or printf are used. A fresh call clears
only its own row before recording. Disabled traces compile away entirely.
"""
import cutlass
import cutlass.cute as cute
from cutlass import Uint32, Uint64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from ..layout.gc_moe import SIGNAL_OFFSETS

TRACE_CTAS = 160
TRACE_SLOTS = 24
TRACE_OFFSET = SIGNAL_OFFSETS['shared_l2_full_count'] + 8192 * 4
TRACE_BYTES = 3 * TRACE_CTAS * TRACE_SLOTS * 8
EVENTS = {0: 'entry', 1: 'A_first_routed_task', 2: 'A_first_routed_ready',
          3: 'B_first_routed_task', 4: 'B_first_K_queued',
          5: 'B_initial_stages_queued', 6: 'B_first_task_all_K_queued',
          7: 'MMA_first_W1_issue', 8: 'MMA_first_W2_issue',
          9: 'MMA_drained', 10: 'combine_first_ready',
          11: 'combine_finished', 12: 'dispatch_finished',
          13: 'B_prefill_start', 14: 'B_prefill_queued',
          15: 'MMA_first_shared_W1_issue', 16: 'MMA_first_shared_W2_issue',
          17: 'last_shared_W1_epilogue', 18: 'last_shared_W2_epilogue',
          19: 'last_routed_W1_epilogue', 20: 'last_routed_W2_epilogue'}

@dsl_user_op
def globaltimer(*, loc=None, ip=None):
    return Uint64(llvm.inline_asm(T.i64(), [], 'mov.u64 $0, %globaltimer;', '=l',
        has_side_effects=True, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))

@cute.jit
def stamp(signals, role: cutlass.Constexpr, block, event: cutlass.Constexpr):
    ptr = cute.recast_ptr(signals.iterator, dtype=Uint64)
    ptr[TRACE_OFFSET // 8 + (role - 1) * TRACE_CTAS * TRACE_SLOTS +
        block * TRACE_SLOTS + event] = globaltimer()
