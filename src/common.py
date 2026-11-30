import json
import os
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
E6 = Path(os.environ['G2_BASE']).resolve()
sys.path.insert(0, str(E6 / 'study'))
from design import cases, workload, FIRST, GAP, FINAL, CANCEL, TIMEOUT, HORIZON
from runtime import torch, prepare
from serving import ReleaseRunner


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


from artifacts import save_new as save


def generate(e, q, trace=False, streamer=None):
    e._bind(q['route'])
    dev = next(e.model.parameters()).device
    ids = torch.tensor([q['ids']], device=dev)
    with torch.inference_mode(), e.scope(q['route']):
        result = e.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
            repetition_penalty=1.0, max_new_tokens=q['cap'], use_cache=True, eos_token_id=e.eos,
            pad_token_id=e.tok.pad_token_id, return_dict_in_generate=trace, output_scores=trace,
            streamer=streamer)
    seq = result.sequences if trace else result
    tokens = seq[0, len(q['ids']):].tolist()
    ids_out = tokens[:tokens.index(e.eos)] if e.eos in tokens else tokens
    return (ids_out, [t[0].float().cpu() for t in result.scores]) if trace else ids_out


def query_fields(x):
    return {k: x[k] for k in ('rid','body','audit','tenant','route','cap')}
