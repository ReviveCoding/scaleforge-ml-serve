"""Use the original PEFT slot and bind checks with preloaded host tensors."""
from contextlib import contextmanager
from time import perf_counter


def preload(engine, read_weights):
    states = {}
    for route in ('bank', 'code'):
        state = read_weights(str(engine.adapters / route / 'adapter_model.safetensors'), device='cpu')
        if {key: tuple(t.shape) for key, t in state.items()} != engine.slot_shapes:
            raise ValueError('adapter schema mismatch: ' + route)
        states[route] = {key: tensor.clone() for key, tensor in state.items()}
    return states


@contextmanager
def loader(engine, states, apply_state, synchronize=None):
    original = engine._bind
    samples = []

    def bind(route):
        if route == 'base' or engine.resident == route:
            return original(route)
        if synchronize:
            synchronize()
        start = perf_counter()
        if states is None:
            result = original(route)
        else:
            if route not in states:
                raise ValueError('adapter unavailable; fallback disabled')
            engine.reset_residency()
            result_state = apply_state(engine.model, states[route], adapter_name='default')
            if result_state.unexpected_keys or any('lora_' in key for key in result_state.missing_keys):
                raise ValueError('partial adapter bind')
            engine.resident = route
            result = 'cold'
        if synchronize:
            synchronize()
        samples.append(dict(route=route, start=start, end=perf_counter()))
        return result

    engine.reset_residency()
    engine._bind = bind
    try:
        yield samples
    finally:
        engine._bind = original
        engine.reset_residency()
