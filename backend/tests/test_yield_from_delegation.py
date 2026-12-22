"""Issue #202: static delegation, not generator execution."""
import ast
import textwrap

import pytest

from app.analyzers.ast_parser import SafeASTParser
from app.analyzers.call_graph import CallGraph
from app.analyzers.cfg_builder import CFGBuilder
from app.analyzers.complexity_analyzer import ComplexityAnalyzer
from app.analyzers.function_index import FunctionIndex


def tree(code):
    parsed, error = SafeASTParser().parse_code(textwrap.dedent(code))
    assert error is None
    return parsed


def costs(code):
    return {f['name']: f for f in ComplexityAnalyzer().analyze(tree(code)).function_analyses}


def graph(code):
    return CallGraph(FunctionIndex.from_ast(tree(code)))


def cfg(code, name='outer'):
    return next(c for c in CFGBuilder.build_all(tree(code)).values() if c.name == name)


CHILD = '''
def child(n):
    for i in range(n):
        yield i
'''


def test_direct_delegate_full_cost_and_single_call():
    code = CHILD + '\ndef outer(n):\n    yield from child(n)\n'
    assert costs(code)['outer']['time_complexity'] == 'O(n)'
    g = graph(code)
    sites = [s for s in g.call_sites if s.caller_id.startswith('outer@')]
    assert len(sites) == 1
    assert sites[0].callee_id.startswith('child@')
    assert sites[0].generator_consumption == 'full'
    assert sites[0].is_consumed_generator


def test_nested_delegation_and_deferred_caller():
    code = CHILD + '''
def middle(n):
    yield from child(n)
def outer(n):
    yield from middle(n)
def create(n):
    return outer(n)
def consume(n):
    return list(outer(n))
'''
    c = costs(code)
    assert [c[name]['time_complexity'] for name in ('middle', 'outer', 'consume')] == ['O(n)'] * 3
    assert c['create']['time_complexity'] == 'O(1)'


def test_local_nested_generator():
    code = '''
def outer(n):
    def child(n):
        for i in range(n):
            yield i
    yield from child(n)
'''
    assert costs(code)['outer']['time_complexity'] == 'O(n)'


@pytest.mark.parametrize('expr', ['range(n)', 'range(1, n)', 'range(n, -1, -2)', 'range(0, n, 2)'])
def test_symbolic_builtin_range(expr):
    f = costs(f'def outer(n):\n    yield from {expr}\n')['outer']
    assert f['time_complexity'] == 'O(n)'
    assert f['analysis_status'] == 'COMPLETE'


@pytest.mark.parametrize('expr', ['range(100)', 'range(-2, 6, 2)', 'range(7, -1, -2)', '[1, 2]', '(1, 2)', '{1, 2}', '{1: 2}', '"abc"', 'b"abc"'])
def test_fixed_builtin_delegate(expr):
    code = f'def outer():\n    yield from {expr}\n'
    f = costs(code)['outer']
    assert f['time_complexity'] == 'O(1)'
    assert f['analysis_status'] == 'COMPLETE'
    g = graph(code)
    assert any(s.is_builtin and s.callee_name == 'yield from' for s in g.call_sites)


@pytest.mark.parametrize('expr', ['range(0)', 'range(5, 0)', 'range(1, 4, -1)', '[]', '()', '{}', '""', 'b""', 'list()', 'tuple()', 'set()', 'dict()'])
def test_proven_empty_delegate_exhausts_without_suspending(expr):
    c = cfg(f'def outer():\n    yield from {expr}\n')
    assert not any(e.edge_type == 'yield_suspend' for e in c.edges)
    assert any('delegate exhausted' in (e.label or '') for e in c.edges)


@pytest.mark.parametrize('expr', ['items', 'make()', 'items.generator()', '[*items]', '(*items,)', '{*items}', '{**items}', '{items: 1}', 'range(n, m)', 'range(n, 0, 0)', 'range(n + 1)', 'range(0, n, m)', 'range()', 'range(*items)'])
def test_unknown_delegate_is_partial(expr):
    c = costs(f'def outer(items, n, m):\n    yield from {expr}\n')['outer']
    assert c['analysis_status'] == 'PARTIAL'
    assert c['time_complexity'].startswith('Unknown')
    assert any('yield from' in str(e) for e in c['unresolved_costs'])


@pytest.mark.parametrize('code', [
    'def outer(range, n):\n    yield from range(n)',
    'range = custom\ndef outer(n):\n    yield from range(n)',
    'from foreign import *\ndef outer(n):\n    yield from range(n)',
    'import builtins\nbuiltins.range = custom\ndef outer(n):\n    yield from range(n)',
    'def outer(n):\n    n = get_size()\n    yield from range(n)',
    CHILD + '\nchild = custom\ndef outer(n):\n    yield from child(n)',
    CHILD + '\ndef outer(child, n):\n    yield from child(n)',
    CHILD + '\ndef mutate():\n    global child\n    child = custom\ndef outer(n):\n    yield from child(n)',
    '@decorator\ndef child(n):\n    yield n\ndef outer(n):\n    yield from child(n)',
    'if flag:\n    def child(n):\n        yield n\ndef outer(n):\n    yield from child(n)',
    'class Other:\n    def child(self, n):\n        yield n\ndef outer(n):\n    yield from child(n)',
    CHILD + '\ndef outer(n):\n    yield from child()',
    CHILD + '\ndef outer(n):\n    yield from child(*n)',
    'async def child(n):\n    yield n\ndef outer(n):\n    yield from child(n)',
    'def child(n):\n    return n\ndef outer(n):\n    yield from child(n)',
])
def test_unproven_target_never_gets_complete_iteration_cost(code):
    assert costs(code)['outer']['analysis_status'] == 'PARTIAL'
    assert not any(s.is_consumed_generator and s.caller_id.startswith('outer@') and s.callee_name == 'child' for s in graph(code).call_sites)


def test_nested_delegation_in_loop():
    code = CHILD + '\ndef outer(n):\n    for _ in range(n):\n        yield from child(n)\n'
    assert costs(code)['outer']['time_complexity'] == 'O(n²)'


def test_variable_delegate_inside_fixed_outer_loop():
    f = costs('def outer(n):\n    for _ in range(3):\n        yield from range(n)\n')['outer']
    assert f['time_complexity'] == 'O(n)'


def test_dynamic_child_partial_propagates_to_full_consumers():
    code = '''
def child(items):
    yield from items
def outer(items):
    yield from child(items)
def consume(items):
    return list(outer(items))
def create(items):
    return outer(items)
'''
    c = costs(code)
    assert all(c[n]['analysis_status'] == 'PARTIAL' for n in ('child', 'outer', 'consume'))
    assert c['create']['time_complexity'] == 'O(1)'


def test_recursive_delegation_is_not_reported_complete():
    f = costs('def outer(n):\n    yield from outer(n)\n')['outer']
    assert f['analysis_status'] != 'COMPLETE'


def test_mutual_recursive_delegation_is_not_reported_complete():
    code = 'def a(n):\n    yield from b(n-1)\ndef b(n):\n    yield from a(n-1)\n'
    assert all(f['analysis_status'] != 'COMPLETE' for f in costs(code).values())


def test_cfg_repeats_same_delegate_and_has_exhaustion():
    c = cfg('def outer(n):\n    yield from range(n)\n    yield 42\n')
    header = next(b for b in c.nodes.values() if b.label.startswith('yield from:'))
    suspend = next(e for e in c.edges if e.source == header.block_id and e.edge_type == 'yield_suspend')
    assert any(e.source == suspend.target and e.target == header.block_id and e.edge_type == 'yield_resume' for e in c.edges)
    assert any(e.source == header.block_id and e.edge_type == 'loop_exit' and 'StopIteration' in e.label for e in c.edges)
    assert any(e.source == header.block_id and e.edge_type == 'raise' for e in c.edges)
    assert c.cyclomatic_status == 'PARTIAL'
    assert c.decision_points == {}
    assert any('send/throw/close' in s for s in c.limitations)


def test_cfg_exception_routes_to_handler_and_cleanup():
    c = cfg('''
        def outer(items):
            try:
                yield from items
            except ValueError:
                yield 0
            finally:
                cleanup()
    ''')
    header = next(b for b in c.nodes.values() if b.label.startswith('yield from:'))
    assert any(e.source == header.block_id and e.edge_type == 'except_dispatch' for e in c.edges)
    assert any(e.source == header.block_id and e.edge_type == 'finally_cleanup' for e in c.edges)
    assert not any(e.source == header.block_id and e.target == c.exit_id and e.edge_type == 'raise' for e in c.edges)


def test_bare_handler_has_no_escaping_delegate_exception():
    c = cfg('def outer(items):\n    try:\n        yield from items\n    except:\n        pass\n')
    header = next(b for b in c.nodes.values() if b.label.startswith('yield from:'))
    assert any(e.source == header.block_id and e.edge_type == 'except_dispatch' for e in c.edges)
    assert not any(e.source == header.block_id and e.edge_type == 'raise' for e in c.edges)


def test_ast_immutable_deterministic_never_execute():
    parsed = tree('''
        def child():
            raise RuntimeError('must not execute')
            yield 1
        def outer():
            yield from child()
    ''')
    before = ast.dump(parsed, include_attributes=True)
    first = {k: v.to_dict() for k, v in CFGBuilder.build_all(parsed).items()}
    second = {k: v.to_dict() for k, v in CFGBuilder.build_all(parsed).items()}
    ComplexityAnalyzer().analyze(parsed)
    assert first == second
    assert ast.dump(parsed, include_attributes=True) == before
    assert any(e['edge_type'] == 'raise' and 'delegate exception' in e['label'] for c in first.values() for e in c['edges'])


def test_api_delegation_cost_and_unknown(client):
    code = CHILD + '\ndef outer(n):\n    yield from child(n)\ndef unknown(items):\n    yield from items\n'
    response = client.post('/api/analyze', json={'code': code})
    assert response.status_code == 200
    result = response.json()
    funcs = {f['name']: f for f in result['function_analyses']}
    assert funcs['outer']['time_complexity'] == 'O(n)'
    assert funcs['unknown']['analysis_status'] == 'PARTIAL'
    assert any(s['generator_consumption'] == 'full' and s['callee_name'] == 'child' for s in result['call_graph']['call_sites'])


@pytest.mark.parametrize('operand', ['[work(n)]', 'child(work(n))'])
def test_eager_operand_work_is_counted(operand):
    code = f'''
def work(n):
    for _ in range(n):
        pass
    return 0
def child(x):
    yield x
def outer(n):
    yield from {operand}
'''
    f = costs(code)['outer']
    assert f['time_complexity'] == 'O(n)'
    assert f['analysis_status'] == 'COMPLETE'


def test_independent_delegation_bound():
    f = costs('def outer(n, m):\n    for _ in range(n):\n        yield from range(m)\n')['outer']
    assert f['time_complexity'] == 'O(n*m)'
    assert f['analysis_status'] == 'COMPLETE'


def test_plain_yield_does_not_consume_iterable():
    code = 'def outer(n):\n    yield range(n)\n'
    assert costs(code)['outer']['time_complexity'] == 'O(1)'
    assert not any(b.label.startswith('yield from:') for b in cfg(code).nodes.values())


def test_dynamic_protocol_methods_are_never_invoked():
    code = '''
class Delegate:
    def __iter__(self):
        raise AssertionError("must not execute")
    def __next__(self):
        raise AssertionError("must not execute")
    def send(self, value):
        raise AssertionError("must not execute")
    def throw(self, error):
        raise AssertionError("must not execute")
    def close(self):
        raise AssertionError("must not execute")
def outer():
    yield from Delegate()
'''
    f = costs(code)['outer']
    assert f['analysis_status'] == 'PARTIAL'
    assert f['time_complexity'].startswith('Unknown')
    assert any('send/throw/close' in item for item in cfg(code).limitations)


@pytest.mark.parametrize('code', [
    'def child(n):\n    yield n\nchild.__code__ = other\ndef outer(n):\n    yield from child(n)',
    '__builtins__["range"] = custom\ndef outer(n):\n    yield from range(n)',
])
def test_reflective_mutation_withholds_delegate_proof(code):
    f = costs(code)['outer']
    assert f['analysis_status'] == 'PARTIAL'
    assert f['time_complexity'].startswith('Unknown')
