"""Late-loaded production step transport. Workers own distinct engines and one adapter scope."""

from contextlib import ExitStack, contextmanager
from multiprocessing.connection import wait
from pathlib import Path
import os
import time

from e8_contract import checked, digest
from e8_data import arithmetic


def timed_bind(bind, records, lane):
    def measured(route):
        start = time.perf_counter()
        state = bind(route)
        if state in ("cold", "resident", "switch"):
            records.append(dict(route=route, lane=lane, start=start, end=time.perf_counter()))
        return state

    return measured


@contextmanager
def dual_loader(engine, budget, usage):
    """Two PEFT adapters on the same wrapped base. The original default slot is restored."""
    model = engine.model
    original = engine._bind
    names = {}

    def bind(route):
        if route == "base":
            return "base"
        checked(route in names, "unknown adapter")
        if engine.resident == route:
            return "warm"
        model.set_adapter(names[route])
        engine.resident = route
        return "switch"

    try:
        # The verified disk loader fills the original rank-16 slot exactly once.
        engine.reset_residency()
        model.set_adapter("default")
        original("bank")
        names["bank"] = "default"
        checked(usage() <= budget, "GPU adapter memory budget exceeded")
        model.load_adapter(
            str(engine.adapters / "code"),
            adapter_name="g2_e8_code",
            is_trainable=False,
            autocast_adapter_dtype=False,
        )
        names["code"] = "g2_e8_code"
        checked(usage() <= budget, "GPU adapter memory budget exceeded")
        engine.reset_residency()
        engine._bind = bind
        yield
    finally:
        engine._bind = original
        model.set_adapter("default")
        engine.reset_residency()
        if "code" in names or "g2_e8_code" in getattr(model, "peft_config", {}):
            model.delete_adapter("g2_e8_code")


class Transport:
    now = staticmethod(time.perf_counter)

    def __init__(self, pools, check_budget):
        self.pools = pools
        self.lanes = len(pools)
        self.connections = [p.workers[0][1] for p in pools]
        self.busy = {}
        self.reported_failures = set()
        self.check_budget = check_budget
        for p in pools:
            p.reset()

    def send(self, lane, msg):
        if msg["op"] == "step":
            (item,) = msg["items"]
            msg = dict(op="step", cleanup=[], inject_failure=msg.get("inject_failure", False), **item)
        self.connections[lane].send(msg)
        self.busy[lane] = self.now()

    def poll(self, timeout):
        from serving import get

        if not self.busy:
            time.sleep(timeout)
            return []
        remain = min(120 - (self.now() - t) for t in self.busy.values())
        if remain <= 0:
            raise TimeoutError("E8 worker timed out")
        ready = wait([self.connections[i] for i in self.busy], min(timeout, remain))
        output = []
        for conn in ready:
            i = self.connections.index(conn)
            del self.busy[i]
            try:
                reply = get(conn)
            except RuntimeError:
                self.reported_failures.add(i)
                raise
            output.append((i, reply))
        self.check_budget()
        return output


class Device:
    def __init__(self, cpu, lanes, budgets, precision="bf16"):
        from common import torch, generate, cases, workload
        from runtime import frontend, new_engine
        from artifacts import verify_frontend

        self.cpu = cpu
        self.torch = torch
        self.generate = generate
        self.cases = cases
        self.workload = workload
        self.cpus = sorted(os.sched_getaffinity(0))[:4]
        checked(len(self.cpus) == 4, "four logical CPUs required")
        self.lanes = lanes
        self.budgets = budgets
        self.precision = precision
        self.engines = []
        if not cpu:
            from gpu_diagnostic import build
        self.front = frontend()
        self.peak_ram = 0
        self.peak_gpu = 0
        for i in range(lanes):
            cpus = self.cpus[i::lanes]
            if torch.get_num_interop_threads() != 1:
                e = new_engine(cpus) if cpu else build()
            else:
                # The archived constructor unconditionally sets the process-wide interop count.
                # It is already one and PyTorch forbids setting it twice after execution.
                from unittest.mock import patch

                checked(torch.get_num_interop_threads() == 1, "unexpected worker interop configuration")

                def same_count(n):
                    checked(n == 1, "incompatible replica interop setting")

                with patch.object(torch, "set_num_interop_threads", same_count):
                    e = new_engine(cpus) if cpu else build()
            verify_frontend(e, self.front)
            if precision == "int8":
                checked(cpu, "dynamic quantization requires CPU")
                # Replace only base linear projections, preserve the PEFT slot/adapter tensors.
                from torch import nn

                for layer in e.model.modules():
                    if hasattr(layer, "base_layer") and type(layer.base_layer) is nn.Linear:
                        wrapped = nn.Sequential(layer.base_layer.float()).eval()
                        layer.base_layer = torch.ao.quantization.quantize_dynamic(
                            wrapped, {nn.Linear}, dtype=torch.qint8
                        )[0]
                e.model.float()
            self.engines.append(e)
            self.check_budget()
        from artifacts import run_identity
        from e8_contract import ROOT

        self.identity = run_identity(ROOT, "cpu" if cpu else "gpu")
        self.identity.update(
            weights=self.front.weight_hash,
            tokenizer=self.front.asset_hashes,
            precision=precision,
            device_name="cpu" if cpu else torch.cuda.get_device_name(),
            lanes=lanes,
        )
        os.sched_setaffinity(0, self.cpus)

    def switch_model(self, release):
        from e8_contract import sha_file
        from transformers import AutoModelForCausalLM

        directory = Path(release["directory"])
        weight_hash = sha_file(directory / "model.safetensors")
        checked(weight_hash == release["sha256"], "unregistered model update")
        with_files = {p.name for p in directory.iterdir() if p.is_file() and p.name != "model.safetensors"}
        checked(with_files == self.front.asset_hashes.keys(), "updated model config/tokenizer differs")
        for name, expected in self.front.asset_hashes.items():
            checked(sha_file(directory / name) == expected, "release changed another axis")
        (engine,) = self.engines
        if engine.weight_hash == weight_hash:
            return
        # Only between drained windows. Adapter slots are reconstructed from the same PEFT configuration.
        del engine.model, engine.base
        engine.base = AutoModelForCausalLM.from_pretrained(
            str(directory),
            torch_dtype=self.torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            trust_remote_code=False,
            device_map={"": "cuda:0"},
        ).eval()
        engine.initialize_slot()
        engine.weight_hash = weight_hash
        self.front.weight_hash = weight_hash
        engine.reset_residency()
        self.identity = dict(self.identity, weights=weight_hash)
        self.check_budget()

    def begin_window(self):
        self.peak_ram = self.peak_gpu = 0
        if not self.cpu:
            self.torch.cuda.empty_cache()
            self.torch.cuda.reset_peak_memory_stats()
        self.check_budget()

    def check_budget(self):
        # Sample process RSS at construction, preload, every worker reply and teardown.
        ram = (
            int(
                next(
                    v.split()[1]
                    for v in Path("/proc/self/status").read_text().splitlines()
                    if v.startswith("VmRSS:")
                )
            )
            * 1024
        )
        gpu = 0 if self.cpu else self.torch.cuda.max_memory_reserved()
        self.peak_ram = max(self.peak_ram, ram)
        self.peak_gpu = max(self.peak_gpu, gpu)
        if ram > self.budgets["ram"] or gpu > self.budgets["vram"]:
            raise MemoryError("common execution budget exceeded")

    def prepare(self, row, form="full"):
        from gpu_policy import service_prepare
        from e8_contract import authorize

        scope, epoch = authorize(row, self.authorities)
        q = service_prepare(self.front, row, form)
        e = self.engines[0]
        from engine import ADAPTERS

        release = dict(
            model=e.weight_hash,
            tokenizer=digest(e.asset_hashes),
            adapter=ADAPTERS[row["route"]][2] if row["route"] != "base" else "none",
            precision=self.precision,
            version="E8-" + form,
            scope=scope,
            epoch=epoch,
            generation=("greedy", e.eos, e.tok.pad_token_id),
        )
        return q, release

    def decode(self, tokens):
        return self.front.tok.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def reference(self, row, form):
        q, _ = self.prepare(row, form)
        return self.generate(self.engines[0], q)

    def math(self, row, mode, cap, reference=False):
        from common import generate

        device = self

        def query(text, limit):
            return self.prepare(dict(row, body=text, cap=limit, audit=""))[0]

        def invoke(text, limit, output):
            q = query(text, limit)
            if reference:
                tokens = generate(device.engines[0], q)
                for token in tokens:
                    output(token)
            else:

                class Stream:
                    prompt = True

                    def put(self, ids):
                        if self.prompt:
                            self.prompt = False
                            return
                        token = int(ids.item())
                        if token != device.front.eos:
                            output(token)

                    def end(self):
                        pass

                tokens = generate(device.engines[0], q, streamer=Stream())
            return device.decode(tokens)

        return arithmetic(row, mode, cap, invoke, lambda text: query(text, cap)["ids"], time.perf_counter)

    @contextmanager
    def transport(self, cfg):
        from worker import Pool
        from gpu_policy import GuardedRunner
        from cpu_backend import CPUBackend, PrimedRunner
        from adapter_loader import loader, preload
        from engine import load_file, set_peft_model_state_dict

        with ExitStack() as stack:
            counts = [0] * len(self.engines)
            pools = []
            bindings = []
            reported = set()

            def close(i, pool):
                try:
                    pool.close()
                except RuntimeError:
                    if i not in reported:
                        raise

            for i, e in enumerate(self.engines):
                backend = None
                if self.cpu:
                    old = e._bind
                    backend = CPUBackend(e, stage_adapters=cfg["loader"] == "host")
                    stack.callback(setattr, e, "_bind", old)
                    stack.callback(backend.mode, False)
                    if cfg.get("prefix"):
                        backend.prime()
                    backend.mode(cfg["loader"] == "host")
                    e._bind = timed_bind(backend.bind, bindings, i)
                    runner = PrimedRunner(e, backend, cfg.get("prefix", False))
                    if not cfg.get("prefix"):
                        runner.remember = lambda j: None
                    if not cfg.get("prefix"):
                        runner.cached = lambda q: (0, ())
                    if cfg.get("fallback"):
                        cached = runner.cached
                        runner.cached = lambda q: (0, ()) if q.get("risk", False) else cached(q)
                else:
                    if cfg["loader"] == "dual":
                        stack.enter_context(
                            dual_loader(e, self.budgets["vram"], self.torch.cuda.memory_reserved)
                        )
                        e._bind = timed_bind(e._bind, bindings, i)
                    else:
                        states = preload(e, load_file) if cfg["loader"] == "host" else None
                        samples = stack.enter_context(loader(e, states, set_peft_model_state_dict))
                        bindings.append(samples)
                        # Lane ownership is stable until the window closes.
                        original = e._bind

                        def with_lane(route, fn=original, records=samples, lane=i):
                            n = len(records)
                            result = fn(route)
                            if len(records) > n:
                                records[-1]["lane"] = lane
                            return result

                        e._bind = with_lane
                    runner = GuardedRunner(e)
                    if cfg.get("scalar_steps"):
                        runner = ScalarBatchRunner(runner)
                    if cfg.get("math_mode"):
                        runner = AnswerRunner(self, e, runner, cfg["math_mode"])

                def count_forward(_module, _inputs, _output, lane=i):
                    counts[lane] += 1

                # Both PEFT generation and raw runner steps pass through the wrapped base.
                stack.callback(e.model.get_base_model().register_forward_hook(count_forward).remove)
                p = Pool(runner, "cpu" if self.cpu else "cuda", self.cpus[i :: self.lanes])
                pools.append(p)
                stack.callback(close, i, p)
            transport = Transport(pools, self.check_budget)
            transport.bindings = bindings
            reported = transport.reported_failures
            self.check_budget()
            yield transport
            transport.model_forwards = sum(counts)
            self.check_budget()


class ScalarBatchRunner:
    """Use the archived Runner.step([rid1,rid2],widths) for a real two-row forward."""

    def __init__(self, runner):
        self.runner = runner

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def advance(self, rid, width, verify):
        start = time.perf_counter()
        ev = self.runner.step([rid], [width])["events"][0]
        return dict(
            rid=rid,
            start=start,
            end=time.perf_counter(),
            tokens=[] if ev["token"] is None else [ev["token"]],
            prefill=ev["prompt"],
            prefix=ev["prefix"],
            done=ev["finished"],
        )


class AnswerRunner:
    def __init__(self, device, engine, runner, mode):
        self.device, self.engine, self.runner, self.mode = device, engine, runner, mode
        self.pending = {}

    def __getattr__(self, name):
        return getattr(self.runner, name)

    def clear(self, capacity):
        self.pending.clear()
        self.runner.clear(capacity)

    def add(self, q):
        if "public_row" not in q:
            return self.runner.add(q)
        self.pending[q["rid"]] = q

    def advance(self, rid, width, verify):
        from e8_data import contract_calls, recorded_formats

        q = self.pending.pop(rid, None)
        internal = internal_inputs = 0
        start = time.perf_counter()
        if q is not None:
            row = q["public_row"]
            cap = row["cap"]
            question = row["body"]
            prompt, limit = contract_calls(question, self.mode, cap)

            def prepare(text, n):
                updated = dict(row, rid=rid, body=text, cap=n, audit="")
                return self.device.prepare(updated, "full")[0]

            if self.mode == "scratch":
                hidden = prepare(prompt, limit)
                tokens = self.device.generate(self.engine, hidden)
                internal = len(tokens)
                internal_inputs = len(hidden["ids"])
                prompt = recorded_formats()["final"].format(question=question, scratch=self.device.decode(tokens))
                limit = cap
            final = prepare(prompt, limit)
            final["single_copy"] = False
            self.runner.add(final)
        ev = self.runner.advance(rid, width, verify)
        ev.update(
            start=start,
            internal_tokens=internal,
            internal_input_tokens=internal_inputs,
            hidden_calls=int(q is not None and self.mode == "scratch"),
        )
        return ev

    def remove(self, rid, complete):
        self.pending.pop(rid, None)
        return self.runner.remove(rid, complete)
