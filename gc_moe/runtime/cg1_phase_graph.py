"""Private captured CG1 graph with explicit Dispatch/W1 launch ordering.

W1 acquires counts and each activation block on device. W2 always waits Dispatch completion and can acquire W1 blocks individually
when overlap is enabled. Combine waits for both compute phases to retire.
"""
from cuda.bindings import driver as cu
from .gc_moe import _ok, _launch_order_edge


class Cg1PhaseGraph:
    def __init__(self, launch, owners, *, overlap_w2=False):
        self.graph = None
        self.executable = None
        self.owners = owners
        stream = _ok(cu.cuStreamCreate(cu.CUstream_flags.CU_STREAM_NON_BLOCKING))
        capturing = False
        try:
            _ok(cu.cuStreamBeginCapture(stream, cu.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL))
            capturing = True
            launch(stream)
            self.graph = _ok(cu.cuStreamEndCapture(stream))
            capturing = False
            nodes, count = _ok(cu.cuGraphGetNodes(self.graph, 4))
            src, dst, edges, edge_count = _ok(cu.cuGraphGetEdges(self.graph, 3))
            if count != 4 or edge_count != 3:
                raise RuntimeError('CG1 capture must contain exactly four kernel nodes in a chain')
            if any(_ok(cu.cuGraphNodeGetType(n)) != cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL for n in nodes):
                raise RuntimeError('unexpected non-kernel node in CG1 capture')
            successors = {int(a): b for a, b in zip(src, dst)}
            roots = [n for n in nodes if int(n) not in {int(b) for b in dst}]
            if len(roots) != 1 or len(successors) != 3:
                raise RuntimeError('unexpected CG1 graph topology')
            chain = [roots[0]]
            for _ in range(3):
                chain.append(successors[int(chain[-1])])
            first_edge = next(e for a, b, e in zip(src, dst, edges)
                              if int(a) == int(chain[0]) and int(b) == int(chain[1]))
            _ok(cu.cuGraphRemoveDependencies(self.graph, [chain[0]], [chain[1]], [first_edge], 1))
            _ok(cu.cuGraphAddDependencies(self.graph, [chain[0]], [chain[1]], [_launch_order_edge()], 1))
            # A programmatic edge does not imply Dispatch completion through
            # W1. W2/Combine also consume metadata and must await that completion.
            _ok(cu.cuGraphAddDependencies(self.graph, [chain[0]], [chain[2]], None, 1))
            if overlap_w2:
                edge = next(e for a,b,e in zip(src,dst,edges)
                            if int(a)==int(chain[1]) and int(b)==int(chain[2]))
                _ok(cu.cuGraphRemoveDependencies(self.graph,[chain[1]],[chain[2]],[edge],1))
                _ok(cu.cuGraphAddDependencies(self.graph,[chain[1]],[chain[2]],[_launch_order_edge()],1))
                # Combine resets readiness storage only after W1 has retired.
                _ok(cu.cuGraphAddDependencies(self.graph,[chain[1]],[chain[3]],None,1))
            self.executable = _ok(cu.cuGraphInstantiate(self.graph, 0))
        except Exception:
            if capturing:
                result = cu.cuStreamEndCapture(stream)
                if result[0] == cu.CUresult.CUDA_SUCCESS and result[1]:
                    cu.cuGraphDestroy(result[1])
            self.close()
            raise
        finally:
            _ok(cu.cuStreamDestroy(stream))

    def launch(self, stream):
        status, active, _, parent, dependencies, edges, count = cu.cuStreamGetCaptureInfo(stream)
        _ok((status,))
        if active == cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE:
            params = cu.CUgraphNodeParams()
            params.type = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_GRAPH
            params.graph.graph = self.graph
            child = _ok(cu.cuGraphAddNode(parent, dependencies, edges, count, params))
            _ok(cu.cuStreamUpdateCaptureDependencies(
                stream, [child], None, 1,
                cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES))
        elif active == cu.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_NONE:
            _ok(cu.cuGraphLaunch(self.executable, stream))
        else:
            raise RuntimeError('invalid CUDA capture state for CG1 graph')

    def close(self):
        if self.executable is not None:
            _ok(cu.cuGraphExecDestroy(self.executable))
            self.executable = None
        if self.graph is not None:
            _ok(cu.cuGraphDestroy(self.graph))
            self.graph = None
