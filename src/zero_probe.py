"""Paired target-model replay of the three E6 examples with a predicted call-count reduction."""
from time import perf_counter
from common import WORK, ReleaseRunner, generate, read, save, torch
from diagnose import explicit_inputs
from gpu_policy import service_prepare


def measure(engine, front, output):
    if output.exists():
        return
    records = []
    synchronize = torch.cuda.synchronize if next(engine.model.parameters()).is_cuda else lambda: None
    for index, item in enumerate(read(WORK / 'data/zero_inputs.json')):
        row = item['row']
        q = service_prepare(front, row, 'full')
        reference = generate(engine, q)
        zero = engine.tok.encode('0', add_special_tokens=False)
        assert len(zero) == 1
        for repeat in range(2):
            order = [False, True] if (index + repeat) % 2 == 0 else [True, False]
            for realign in order:
                runner = ReleaseRunner(engine)
                job = runner.add(q)
                original = list(q['field'])
                trim = next((position for position, token in enumerate(original) if token != zero[0]), len(original))
                calls = []
                synchronize()
                start = perf_counter()
                with explicit_inputs(engine, True):
                    while not job['finished']:
                        history = job['tokens']
                        shifted = bool(realign and trim and any(t != zero[0] for t in history)
                                       and history != original[:len(history)] and history == original[trim:trim+len(history)])
                        job['field'] = original[trim:] if shifted else original
                        event = runner.advance(row['rid'], 10000, 8)
                        synchronize()
                        calls.append(dict(prefill=event['prefill'], width=event['verify'], shifted=shifted,
                                          emitted=event['tokens'], time=perf_counter()-start))
                tokens = job['tokens']
                records.append(dict(seed=item['seed'], case=item['case'], repeat=repeat, realign=realign,
                                    reference=reference, tokens=tokens, parity=tokens==reference, gold=item['gold'],
                                    text=engine.tok.decode(tokens, skip_special_tokens=True).strip(), calls=calls,
                                    elapsed=perf_counter()-start))
    save(output, records)
