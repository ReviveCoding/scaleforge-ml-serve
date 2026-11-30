import time
from common import prepare, torch, ReleaseRunner
from engine_e5 import DynamicCache, legacy, common, cut
from outputs import template
from safetensors.torch import load_file


class CPUBackend:
    def __init__(self,e,stage_adapters=True):
        self.engine=e
        self.read_bind=e._bind
        self.params={name.replace('.default.', '.'):p for name,p in e.model.named_parameters() if 'lora_' in name}
        self.original={k:p.detach() for k,p in self.params.items()}
        self.adapter={}; self.templates={}; self.prime_times=[]
        self.stage_seconds={};self.use_resident=False
        for name in (('bank','code') if stage_adapters else ()):
            t=time.perf_counter();state=load_file(str(e.adapters/name/'adapter_model.safetensors'),device='cpu')
            assert set(state)==set(self.params)
            self.adapter[name]={k:tensor.to(dtype=self.params[k].dtype) for k,tensor in state.items()}
            assert all(v.shape==self.params[k].shape for k,v in self.adapter[name].items())
            self.stage_seconds[name]=time.perf_counter()-t
        e._bind=self.bind

    def mode(self,flag):
        with torch.no_grad():
            for name,slot in self.params.items():slot.data=self.original[name]
        self.engine.reset_residency();self.use_resident=flag

    def bind(self,route):
        if not self.use_resident:return self.read_bind(route)
        if route=='base':return 'base'
        if self.engine.resident==route:return 'warm'
        state=self.adapter[route]
        with torch.no_grad():
            for k,p in self.params.items():p.data=state[k]
        self.engine.resident=route;return 'resident'

    def prime(self):
        # Public, fixed prompt material only. No offered request or target enters this construction.
        root=template(self.engine);self.mode(bool(self.adapter))
        for form in ('full','compact'):
            for tenant,route in [('A','bank'),('B','code'),('A','base'),('B','base')]:
                for cap in (6,40):
                    key=(tenant,route,cap,form);start=time.perf_counter();self.bind(route)
                    with self.engine.scope(route), torch.inference_mode():
                        out=self.engine.model(input_ids=torch.tensor([root]),past_key_values=DynamicCache(),use_cache=True,logits_to_keep=1)
                    kv=legacy(out.past_key_values);self.templates[key]=(root,kv)
                    self.prime_times.append(dict(key=key,prefix=len(root),seconds=time.perf_counter()-start,bytes=sum(t.nbytes for pair in kv for t in pair)))
        self.mode(False)


def plain_prefix(q,old):return common(old,q['ids']) if old else 0


class PrimedRunner(ReleaseRunner):
    def __init__(self,e,backend,primed):self.backend=backend;self.primed=primed;super().__init__(e)

    def estimate(self,q,old):
        n=plain_prefix(q,old)
        entry=self.backend.templates.get((q['tenant'],q['route'],q['cap'],q['form'])) if self.primed else None
        return max(n,common(entry[0],q['ids']) if entry else 0)

    def cached(self,q):
        n,kv=super().cached(q)
        if self.primed:
            tpl=self.backend.templates.get((q['tenant'],q['route'],q['cap'],q['form']))
            if tpl:
                m=common(tpl[0],q['ids'])
                if m>n:return m,cut(tpl[1],m)
        return n,kv
