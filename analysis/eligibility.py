"""Confirmation requires every prespecified seed/arm cell exactly once."""
from collections import Counter

GPU_ARMS = ('e6_fcfs', 'exact_scalar', 'guard_verify', 'chunk_verify', 'early_verify')


def require(condition, message):
    if not condition:raise ValueError(message)


def expected_cells(spec):
    cells = {('cpu', 'structured', s, a) for s in spec['cpu_main_seeds'] for a in spec['cpu_arms']}
    cells.update(('gpu', 'structured', s, a) for s in spec['gpu_main_seeds'] for a in GPU_ARMS)
    cells.update(('gpu', f'mix{n}_cap{cap}', s, a)
                 for s in spec['gpu_mix_seeds'] for n in spec['mixed_structured_slots']
                 for cap in spec['public_caps'] for a in GPU_ARMS[1:])
    return cells


def validate_matrix(blocks, spec):
    actual = Counter((b['device'], b['group'], int(b['seed']), b['arm']) for b in blocks)
    if actual != Counter({cell: 1 for cell in expected_cells(spec)}):
        raise ValueError('confirmation requires the exact expected seed/arm matrix')


def require_confirmatory(summary, blocks, spec):
    if summary.get('partial') is not False:
        raise ValueError('partial or unspecified completeness cannot produce a confirmatory report')
    validate_matrix(blocks, spec)
