"""Deterministic in-memory worker protocol. Imported by tests only."""

from contextlib import contextmanager, nullcontext
from heapq import heappush, heappop
from itertools import count

from artifacts import save_new
from gateway import execute
from e8_data import arithmetic


TEST_FORMATS = {"original": "{question}", "integer": "N {question}",
               "direct_budget": "N {question}", "scratch": "S {question}",
               "final": "F {question} {scratch}"}


def offer(rid, offset=0.0, role="normal", body="01", tenant="A", **extra):
    return dict(
        dict(
            rid=rid,
            offset=offset,
            role=role,
            body=body,
            gold=body,
            audit="",
            cap=40,
            tenant=tenant,
            route="bank" if tenant == "A" else "code",
            kind="copy",
            size="long",
            case=0,
            position=1,
        ),
        **extra,
    )


class Virtual:
    def __init__(self, lanes=1, step=0.125, fail=False):
        self.clock = 0.0
        self.lanes = lanes
        self.pending = []
        self.order = count()
        self.jobs = {}
        self.step = step
        self.fail = fail
        self.bindings = []
        self.messages = []
        self.model_forwards = 0

    def now(self):
        return self.clock

    def send(self, lane, msg):
        self.messages.append(msg)
        if msg.get("inject_failure"):
            raise ConnectionError("injected development-worker disconnect")
        if msg["op"] == "cleanup":
            for rid, _ in msg["cleanup"]:
                self.jobs.pop(rid)
            result = dict(cleaned=msg["cleanup"])
            delay = 0.0
        else:
            self.model_forwards += 1
            delay = self.step
            events = []
            for item in msg["items"]:
                rid = item["rid"]
                if item["new"] is not None:
                    self.jobs[rid] = [item["new"], 0]
                q, i = self.jobs[rid]
                self.jobs[rid][1] += 1
                ids = q["ids"][: q["cap"]]
                events.append(
                    dict(
                        rid=rid,
                        start=self.clock,
                        end=self.clock + delay,
                        prefill=len(q["ids"]) if i == 0 else 0,
                        tokens=ids[i : i + 1],
                        done=i + 1 >= len(ids),
                        abort_reason="fixture_abort" if self.fail else None,
                    )
                )
            result = (
                dict(batch_events=events, widths=[e["prefill"] or 1 for e in events])
                if len(events) > 1
                else events[0]
            )
        heappush(self.pending, (self.clock + delay, next(self.order), lane, result))

    def poll(self, timeout):
        self.clock = min(self.pending[0][0] if self.pending else float("inf"), self.clock + timeout)
        ready = []
        while self.pending and self.pending[0][0] <= self.clock:
            _, __, lane, reply = heappop(self.pending)
            ready.append((lane, reply))
        return ready


class Device:
    hardware_id = "gpu"
    peak_ram = 12
    peak_gpu = 8
    identity = {"model": "fixture", "scope": "fixture"}

    def __init__(self, lanes=1):
        self.lanes = lanes
        self.release = "m1"
        self.clock = 0.0

    def begin_window(self):
        pass

    def switch_model(self, r):
        self.release = r["sha256"]

    def now(self):
        return self.clock

    def cases(self, seed, i):
        return [offer("case", body=f"{seed:x}{j:x}", case=j, position=j + 1) for j in range(8)]

    def workload(self, seed, i):
        tasks = self.cases(seed, i)
        rows = [dict(tasks[n % 8], rid=f"{seed}-{n}", offset=n * 0.4, position=n % 8 + 1) for n in range(16)]
        rows.extend(
            [offer("acl", 1.33, "acl", tenant="B", route="bank"), offer("cancel", 2.3, "cancel", body="015")]
        )
        return sorted(rows, key=lambda r: r["offset"])

    def prepare(self, r, form):
        if "gold" in r or "answer" in r:
            raise AssertionError("scoring labels visible to service")
        if r["tenant"] == "B" and r["route"] == "bank":
            raise PermissionError()
        q = dict(
            rid=r["rid"],
            tenant=r["tenant"],
            route=r["route"],
            form=form,
            ids=list(map(ord, r["body"])),
            cap=r["cap"],
            field=[],
        )
        release = dict(
            model=self.release,
            tokenizer="t",
            adapter=r["route"],
            precision="p",
            version="v",
            scope=r.get("scope", "s"),
            epoch=r.get("epoch", "e"),
            generation="greedy",
        )
        return q, release

    def reference(self, r, form):
        return self.prepare(r, form)[0]["ids"][: r["cap"]]

    @staticmethod
    def decode(ids):
        return "".join(map(chr, ids))

    @contextmanager
    def transport(self, cfg):
        yield Virtual(cfg["workers"])

    def math(self, row, mode, cap, reference):
        def invoke(text, limit, emit):
            value = "1" if mode == "integer" else "0"
            self.clock += 0.25
            emit(ord(value))
            return value

        return arithmetic(row, mode, cap, invoke, lambda s: list(map(ord, s)), self.now, formats=TEST_FORMATS)


class Runtime:
    scope = "fixture"
    gateway = staticmethod(execute)

    def __init__(self, root, job):
        self.job = job

    def device(self, cpu, workers, precision):
        return Device(workers)

    def resources(self, cpu):
        return nullcontext()

    def guard(self, cpu):
        pass

    def pilot(self, cpu, directory):
        from cpu_adapter_pilot import SEEDS
        from adapter_pilot import plan, ARMS, MICRO_SEEDS, TRANSITIONS

        if cpu:
            for s in SEEDS:
                for a in ("disk", "resident"):
                    save_new(
                        directory / "trials" / f"{s}-{a}.json",
                        dict(seed=s, arm=a, parity=True, prefix=0, first=1 if a == "disk" else 0.5),
                    )
            save_new(directory / "finished.json", dict(stage="fixture"))
            return
        for s in MICRO_SEEDS:
            for j, t in enumerate(TRANSITIONS):
                for a in ARMS:
                    delay = 2 if a == "disk" else 1
                    save_new(
                        directory / "micro" / f"{s}-{j}-{a}.json",
                        dict(seed=s, transition=t, arm=a, parity=True, bind_s=delay, first_step_s=delay),
                    )

        def journal(folder, key, normal):
            scheduled = [dict(rid=str(j), role="normal", offset=float(j)) for j in range(normal)]
            save_new(directory / "attempts" / key / "started.json", dict(id=key, scheduled=scheduled))
            save_new(directory / folder / (key + ".json"), dict(passed=True, attempt_id=key))

        for i in range(4):
            save_new(directory / "legacy_parity" / f"{i}.json", dict(passed=True))
            journal("controls", f"c{i}", 1)
        for i, cell in enumerate(plan()["windows"]):
            journal("windows/" + cell["group"], f"w{i}", 16)
        cells = [
            dict(
                c,
                score=dict(
                    counts=dict(
                        normal=16,
                        strict=12 + int(c["arm"] == "host"),
                        long_final=8,
                        final=16,
                        parity_error=0,
                        control_error=0,
                    )
                ),
            )
            for c in plan()["windows"]
        ]
        save_new(directory / "finished.json", dict(passed=True, cells=cells))
