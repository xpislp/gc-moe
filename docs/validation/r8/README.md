# Retained SM100 LL optimization snapshot R8

This checkpoint preserves the validated R8 source before migration from node .97 to .101. Native defaults include T2 dispatch with four CTAs, T8 no-ring, T32 shared-SF-last, task-K specialization/phase clone 2 and register combine. Actual compressed T8 weights use compute grid 140; other retained native cases use 144.

The prepared replicated-expert backend is T1-only and requires explicit preparation and its own workspace. Its optional compressed-weight plan is retained research functionality, not a measured improvement to the original default forward path. The next integration work must retain verified wins by fixed per-T selection in the default implementation.

Four physical weight sets are used: each of 24 measured target forwards follows three shadow-model forwards, hence 96 forwards per graph. Reported acceptance latency is the maximum of four rank means. Correctness uses original GC bitwise comparisons and changing-input replay. R8 prepared compression passed 20 bitwise checks, 64 stress cases and 3872 independent confirmation MAX checks; native regression inherited 84 exact binary checks from R7 because device sources were unchanged.

Early-finalize was rejected as slower. Experimental helper modules are included as dependencies of the retained source/benchmark; their presence does not assert they improve the default path. The subsequent native timeline instrumentation is excluded from this snapshot. No new-node performance claim is made before its validation.

Source archive SHA256: 89709a0d2d582349cb359e6e32456cea8b34831ab583b740bb13bc5a4a08f88f. The only source normalization for publication removes trailing whitespace in the benchmark; AST equality was checked. Protected VMM allocator is unchanged.
