"""Single-owner event loop for logical subscribers and asynchronous physical steps."""

from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count
from e8_contract import TIMEOUT, CANCEL, sharing_key, checked, quantile
from e8_predict import choose_head, features, predict


@dataclass
class Compute:
    key: str
    query: dict
    subscribers: list
    tokens: list = field(default_factory=list)
    started: bool = False
    done: bool = False
    phase: str = "prefill"
    last_margin: float = 0.0
    proposed: int = 0
    matched: int = 0
    verify_width: int = 1


def adaptive_width(job):
    left = len(job.query.get("field", ())) - len(job.tokens)
    if left < 4 or (job.proposed and (job.last_margin <= 1 or job.matched / job.proposed < 0.5)):
        return 1
    return 8 if left >= 8 and (not job.proposed or job.matched / job.proposed >= 0.8) else 4


class Gateway:
    def __init__(self, transport, prepare, decode, config):
        self.transport, self.prepare, self.decode, self.cfg = transport, prepare, decode, config
        self.jobs = {}
        self.joinable = {}
        self.cache = OrderedDict()
        self.queue = []
        self.rows = {}
        self.pending_count = 0
        self.lanes = [[] for _ in range(transport.lanes)]
        self.busy = set()
        self.cleanup = {}
        self.events = []
        self.metrics = Counter()
        self.last_route = [None] * transport.lanes
        self.feedback = [0.0] * 3
        self.predictions = {}
        self.visits = 0
        self.serial = count()
        self.arrivals = []
        self.origin = transport.now()

    def log(self, event, at, **fields):
        self.events.append(dict(type=event, at=at, **fields))

    def schedule(self, row):
        heappush(self.arrivals, (row["offset"], next(self.serial), row))

    def deliver(self, r, tokens, at):
        if r["status"] != "pending" or not tokens:
            return
        delay = r["delivery_delay"]
        if delay:
            r["_buffer"].extend(tokens)
            if len(r["_buffer"]) > self.cfg["subscriber_limit"]:
                self.stop(r, "aborted", "slow_subscriber", at)
            elif r["_flush"] is None:
                r["_flush"] = at + delay
        else:
            self.visible(r, tokens, at)

    def visible(self, r, tokens, at):
        r["tokens"].extend(tokens)
        r["emit"].extend([at] * len(tokens))
        self.log("deliver", at, rid=r["rid"], compute=r["compute"], tokens=list(tokens))

    def stop(self, r, status, cause, at):
        if r["status"] != "pending":
            return
        r.update(status=status, cause=cause, terminal=at)
        self.pending_count -= 1
        if status == "completed":
            r["text"] = self.decode(r["tokens"])
            entry = r.get("_cacheable")
            if entry and not entry["published"]:
                checked(tuple(r["tokens"]) == entry["tokens"], "partial completion cannot populate cache")
                entry["published"] = True
                self.cache[entry["key"]] = (at + self.cfg["ttl"], entry["tokens"], r["compute"])
                self.cache.move_to_end(entry["key"])
                while (
                    len(self.cache) > self.cfg["entries"]
                    or sum(len(v[1]) * 8 for v in self.cache.values()) > self.cfg["cache_bytes"]
                ):
                    self.cache.popitem(last=False)
                    self.metrics["evictions"] += 1
            if r["rid"] in self.predictions and r["emit"]:
                measured = [
                    r["emit"][0] - r["offset"],
                    quantile([y - x for x, y in zip(r["emit"], r["emit"][1:])], 0.95)
                    if len(r["emit"]) > 1
                    else 0.0,
                    at - r["offset"],
                ]
                self.visits += 1
                for j in range(3):
                    innovation = measured[j] - self.predictions[r["rid"]][j]
                    self.feedback[j] += (innovation - self.feedback[j]) / (4 + self.visits)
        self.log("terminal", at, rid=r["rid"], compute=r["compute"], status=status, cause=cause)
        r.pop("_cacheable", None)
        r["_buffer"].clear()
        r["_flush"] = None
        jid = r["compute"]
        job = self.jobs.get(jid)
        if job and r["rid"] in job.subscribers:
            job.subscribers.remove(r["rid"])
        if job and not job.subscribers:
            if self.joinable.get(job.key) == jid:
                self.joinable.pop(job.key)
            if jid in self.queue:
                self.queue.remove(jid)
                del self.jobs[jid]
            elif not job.done:
                self.metrics["last_subscriber_stops"] += 1
        if not job or not job.started or (job and job.subscribers):
            r["cleanup"] = at
        if (
            self.cfg.get("retry")
            and r["role"] == "normal"
            and cause in ("capacity", "deadline")
            and r["attempt"] < self.cfg["max_retries"]
        ):
            retry = dict(r["_offer"])
            retry["attempt"] = r["attempt"] + 1
            wait = self.cfg["retry_delay"]
            if self.cfg["retry"] == "backoff":
                wait *= 2 ** r["attempt"]
            if self.cfg["retry"] == "allocation":
                occupied = sum(
                    x["tenant"] == r["tenant"] and x["status"] == "pending" for x in self.rows.values()
                )
                wait *= 1 + occupied
            retry.update(
                original=r["original"],
                original_offset=r["original_offset"],
                rid=f"{r['original']}.retry{retry['attempt']}",
                offset=at + wait,
            )
            self.schedule(retry)

    def offer(self, a, at):
        rid = a["rid"]
        checked(rid not in self.rows, "duplicate arrival")
        r = dict(
            a,
            original=a.get("original", rid),
            original_offset=a.get("original_offset", a["offset"]),
            attempt=a.get("attempt", 0),
            received=at,
            status="pending",
            cause=None,
            dispatch=None,
            cleanup=None,
            compute=None,
            tokens=[],
            emit=[],
            terminal=None,
            text=None,
            delivery_delay=a.get("delivery_delay", 0.0),
            stop=a["offset"] + (CANCEL if a["role"] == "cancel" else TIMEOUT),
            _offer=a,
            _buffer=[],
            _flush=None,
        )
        self.rows[rid] = r
        self.pending_count += 1
        self.log("arrival", at, rid=rid, original=r["original"], attempt=r["attempt"], scheduled=a["offset"])
        try:
            q, release = self.prepare(a)
        except PermissionError:
            self.stop(r, "rejected", "permission", self.transport.now() - self.origin)
            return
        key = sharing_key(q, release)
        at = self.transport.now() - self.origin
        r.update(
            input_len=len(q["ids"]),
            identity=key,
            release_identity=release,
            release=release["version"],
            form=q["form"],
        )
        self.settle(at)
        if r["status"] != "pending":
            return
        if self.pending_count > 7:
            self.stop(r, "rejected", "capacity", at)
            return
        mode = self.cfg["sharing"]
        if key in self.cache and self.cache[key][0] <= at:
            del self.cache[key]
            self.metrics["expired"] += 1
        if mode != "off" and key in self.cache:
            _, tokens, source = self.cache[key]
            self.cache.move_to_end(key)
            r.update(compute=source, dispatch=at, _ended=True)
            self.log("subscribe", at, rid=rid, compute=source, source="cache")
            self.metrics["hits"] += 1
            self.deliver(r, tokens, at)
            if not r["_buffer"]:
                self.stop(r, "completed", "cache", at)
            return
        if mode == "singleflight" and key in self.joinable:
            jid = self.joinable[key]
            job = self.jobs[jid]
            r["compute"] = jid
            if job.started:
                r["dispatch"] = at
            job.subscribers.append(rid)
            self.log("subscribe", at, rid=rid, compute=jid, source="flight")
            self.metrics["joins"] += 1
            self.deliver(r, job.tokens, at)
            return
        jid = rid
        r["compute"] = jid
        self.log("subscribe", at, rid=rid, compute=jid, source="new")
        self.jobs[jid] = Compute(key, dict(q, rid=jid), [rid])
        self.queue.append(jid)
        if mode == "singleflight":
            self.joinable[key] = jid

    def expire(self, r, at):
        cancel = r["role"] == "cancel"
        self.stop(r, "cancelled" if cancel else "timeout", "client_cancel" if cancel else "deadline", at)

    def settle(self, at):
        for r in list(self.rows.values()):
            if r["status"] != "pending":
                continue
            if at >= r["stop"]:
                self.expire(r, at)
            elif r["_flush"] is not None and at >= r["_flush"]:
                self.visible(r, r["_buffer"], at)
                r["_buffer"].clear()
                r["_flush"] = None
                if r.get("_ended"):
                    self.stop(r, "completed", "worker", at)

    def tick(self, at):
        self.settle(at)
        while self.arrivals and self.arrivals[0][0] <= at:
            self.offer(heappop(self.arrivals)[2], at)
            at = self.transport.now() - self.origin
            self.settle(at)

    def pick(self, lane, at):
        rows = [self.rows[self.jobs[j].subscribers[0]] for j in self.queue[:2]]
        pos, reason = choose_head(
            rows,
            at,
            self.last_route[lane],
            self.cfg.get("model"),
            self.cfg.get("calibration"),
            self.cfg.get("order", "fcfs"),
            self.cfg.get("threshold", 0),
            self.cfg.get("long_wait", 5.775),
            self.feedback,
        )
        if len(rows) == 2:
            self.log(
                "choice",
                at,
                head=rows[0]["rid"],
                second=rows[1]["rid"],
                reason=reason,
                decision_seconds=max(0.0, self.transport.now() - self.origin - at),
                selected=rows[pos]["rid"],
            )
        if pos:
            rows[0]["overtaken"] = 1
        return self.queue.pop(pos)

    def step(self, lane, at):
        if lane in self.busy:
            return
        active = self.lanes[lane]
        removing = [jid for jid in active if self.jobs[jid].done or not self.jobs[jid].subscribers]
        if removing:
            flags = [(j, self.jobs[j].done) for j in removing]
            self.cleanup[lane] = flags
            self.transport.send(lane, dict(op="cleanup", cleanup=flags))
            self.busy.add(lane)
            return
        if not active and self.queue:
            active.append(self.pick(lane, at))
        if not active:
            return
        head = self.jobs[active[0]]
        if self.cfg.get("mixed_batch") and len(active) == 1 and head.phase == "decode" and self.queue:
            other = self.jobs[self.queue[0]]
            if all(head.query[k] == other.query[k] for k in ("tenant", "route")):
                active.append(self.queue.pop(0))
        items = []
        for jid in active:
            job = self.jobs[jid]
            q = job.query
            if not job.started:
                self.log("dispatch", at, compute=jid, subscribers=list(job.subscribers), lane=lane)
                for rid in job.subscribers:
                    r = self.rows[rid]
                    r["dispatch"] = at
                    if self.cfg.get("model"):
                        f = features(r, at, [], {}, self.last_route[lane])
                        self.predictions[rid] = predict(self.cfg["model"], f, "residual")
                self.metrics["calls"] += 1
            job.verify_width = adaptive_width(job) if self.cfg.get("adaptive") else self.cfg.get("width", 8)
            items.append(
                dict(
                    rid=jid,
                    new=None if job.started else q,
                    width=self.cfg.get("chunk", 10000),
                    verify=job.verify_width,
                )
            )
            job.started = True
            if q["route"] != "base":
                self.last_route[lane] = q["route"]
        self.metrics["worker_steps"] += 1
        self.transport.send(lane, dict(op="batch" if len(items) > 1 else "step", items=items, cleanup=[]))
        self.busy.add(lane)

    def handle(self, lane, response, at):
        self.busy.remove(lane)
        if lane in self.cleanup:
            flags = self.cleanup.pop(lane)
            checked(response.get("cleaned") == flags, "cleanup acknowledgment differs")
            for jid, completed in flags:
                self.lanes[lane].remove(jid)
                del self.jobs[jid]
                for r in self.rows.values():
                    if r["compute"] == jid and r["status"] != "pending" and r["cleanup"] is None:
                        r["cleanup"] = at
                self.log("cleanup", at, compute=jid, completed=completed)
            return
        events = response["batch_events"] if "batch_events" in response else [response]
        checked(len(events) == len(self.lanes[lane]), "missing worker events")
        if len(events) > 1:
            widths = response["widths"]
            checked(
                len(widths) == len(events) and all(type(n) is int and n > 0 for n in widths),
                "invalid physical batch shape",
            )
            self.log(
                "batch",
                at,
                computes=list(self.lanes[lane]),
                prefill=[ev["prefill"] for ev in events],
                widths=widths,
                input_tokens=sum(widths),
                padded_tokens=max(widths) * len(events),
            )
        for jid, ev in zip(self.lanes[lane], events):
            job = self.jobs[jid]
            tokens = ev["tokens"]
            checked(
                self.origin <= ev["start"] <= ev["end"] <= self.transport.now() + 1e-8, "invalid worker clock"
            )
            checked(ev.get("rid", jid) == jid, "worker event identity differs")
            self.log(
                "step",
                at,
                lane=lane,
                compute=jid,
                start=ev["start"] - self.origin,
                end=ev["end"] - self.origin,
                phase="prefill" if ev["prefill"] else "decode",
                prefill=ev["prefill"],
                prefix=ev.get("prefix", 0),
                tokens=tokens,
                internal_tokens=ev.get("internal_tokens", 0),
                internal_input_tokens=ev.get("internal_input_tokens", 0),
                hidden_calls=ev.get("hidden_calls", 0),
                requested_verify=job.verify_width,
                canonical_reason=ev.get("canonical_reason"),
                realigned_zeros=ev.get("realigned_zero_count", 0),
                done=ev["done"],
                verify=ev.get("verify", 0),
                matched=ev.get("matched", 0),
                margin=ev.get("min_margin"),
                replayed=ev.get("prior_replayed", 0),
                rollback=ev.get("discarded_verify", 0),
            )
            if tokens:
                job.phase = "decode"
            job.proposed += ev.get("verify", 0)
            job.matched += ev.get("matched", 0)
            job.last_margin = ev.get("min_margin", job.last_margin)
            if ev.get("abort_reason"):
                for rid in list(job.subscribers):
                    self.stop(self.rows[rid], "aborted", ev["abort_reason"], at)
                continue
            if not job.subscribers:
                continue
            job.tokens.extend(tokens)
            for rid in list(job.subscribers):
                self.deliver(self.rows[rid], tokens, at)
            if ev["done"]:
                job.done = True
                if self.joinable.get(job.key) == jid:
                    self.joinable.pop(job.key)
                entry = dict(key=job.key, tokens=tuple(job.tokens), published=False)
                for rid in list(job.subscribers):
                    r = self.rows[rid]
                    if self.cfg["sharing"] != "off":
                        r["_cacheable"] = entry
                    r["_ended"] = True
                    if not r["_buffer"]:
                        self.stop(r, "completed", "worker", at)

    def run(self, arrivals):
        for a in arrivals:
            self.schedule(a)
        failure = None
        try:
            while True:
                at = self.transport.now() - self.origin
                self.tick(at)
                for lane in range(len(self.lanes)):
                    at = self.transport.now() - self.origin
                    self.settle(at)
                    self.step(lane, at)
                due = [r["stop"] for r in self.rows.values() if r["status"] == "pending"]
                due.extend(
                    r["_flush"]
                    for r in self.rows.values()
                    if r["_flush"] is not None and r["status"] == "pending"
                )
                if self.arrivals:
                    due.append(self.arrivals[0][0])
                if not due and not self.busy and not self.queue and not any(self.lanes):
                    break
                ready = self.transport.poll(
                    max(0, min(due, default=at + 120) - (self.transport.now() - self.origin))
                )
                for lane, reply in ready:
                    at = self.transport.now() - self.origin
                    self.tick(at)
                    at = self.transport.now() - self.origin
                    self.settle(at)
                    self.handle(lane, reply, at)
        except (OSError, RuntimeError) as exc:
            failure = str(exc)
            at = self.transport.now() - self.origin
            for r in list(self.rows.values()):
                self.stop(r, "aborted", "worker_failure", at)
            for _, __, a in sorted(self.arrivals):
                self.rows[a["rid"]] = dict(
                    a,
                    original=a.get("original", a["rid"]),
                    status="deferred",
                    cause="worker_failure",
                    compute=None,
                    received=None,
                    dispatch=None,
                    terminal=at,
                    cleanup=None,
                    text=None,
                    tokens=[],
                    emit=[],
                )
        rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in self.rows.values()]
        checked(failure or (not self.jobs and not self.joinable and not self.busy), "unreleased computation")
        return dict(
            rows=rows,
            events=self.events,
            metrics=dict(self.metrics),
            worker_error=failure,
            clock_origin=self.origin,
        )
