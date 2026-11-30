"""Prepare split-scoped G2 inputs from the original train JSONL and verify the pinned HF curation digest."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
import sys

UPSTREAM = "6bf1b53b6b2fca7d65429e6b0eb1103848371b73"
BLOB = "7d97154b91aef28d01c3301741c81ce90039a4b1"
CURATED = "88699b5b035e2102ea2523632fe460cd30dd0c5470aa3102ca55c11df4cf4ec8"


def prepare(source, tokenizer_path, bundle, previous, destination):
    from tokenizers import Tokenizer
    sys.path.insert(0, str(bundle / "src"))
    from e8_contract import GSM_REV, checked, digest, load_json, sha_file
    from e8_data import fingerprints, split_questions
    from artifacts import save_new

    raw = source.read_bytes()
    checked(sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == BLOB, "wrong source blob")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    data = [json.loads(line) for line in raw.splitlines()]
    roles, questions, reference, curated = {}, {}, {}, []
    for item in data:
        q, solution = item["question"], item["answer"]
        item_id = sha256(("openai/gsm8k:main\0" + GSM_REV + "\0" + " ".join(q.casefold().split())).encode()).hexdigest()
        bucket = int(sha256(item_id.encode()).hexdigest()[:16], 16) / 2**64
        role = "FIT" if bucket < .8 else "VALIDATION" if bucket < .9 else "POLICY"
        finals = re.findall(r"####\s*([^\n]+)\s*$", solution, re.MULTILINE)
        checked(len(finals) == 1 and item_id not in questions, "duplicate ID or ambiguous scoring reference")
        final = finals[0].strip()
        value = Decimal(final.replace(",", "").replace("$", "").rstrip(". "))
        normal = format(value.to_integral_value() if value == value.to_integral_value() else value.normalize(), "f")
        lengths = [str(len(tokenizer.encode(x, add_special_tokens=False).ids)) for x in (q, solution)]
        curated.append("\0".join([item_id, q, solution, final, normal, *lengths, role, GSM_REV]))
        roles[item_id], questions[item_id], reference[item_id] = role, q, normal
    checked(sha256("\n".join(sorted(curated)).encode()).hexdigest() == CURATED, "pinned HF curation differs")
    checked(Counter(roles.values()) == {"FIT":6046, "VALIDATION":723, "POLICY":704}, "source roles differ")
    # Exclude the entire original fit and validation roles plus its registered POLICY serving corpus.
    policy = [k for k in roles if roles[k] == "POLICY"]
    original_serving = set(sorted(policy, key=lambda k: sha256(("20260905:" + k).encode()).hexdigest())[:128])
    job = load_json(previous)
    prior = load_json(job["inputs"]["exposure"]["path"])
    checked(digest(prior) == job["inputs"]["exposure"]["digest"], "local exposure digest differs")
    blocked = {r["id"]: dict(r, sources=list(r["sources"])) for r in prior["rows"]}
    for k, q in questions.items():
        if roles[k] == "POLICY" and k not in original_serving:
            continue
        h, f = fingerprints(q)
        e = blocked.setdefault(k, dict(id=k, hash=h, family=f, raw_hash=digest(q), sources=[]))
        checked((e["hash"],e["family"]) == (h,f), "local item mapping differs")
        e["sources"].append("ScaleForge/" + ("serving-128" if k in original_serving else roles[k]))
    for k, e in blocked.items():
        checked(k in questions and fingerprints(questions[k]) == (e["hash"], e["family"]), "unmapped exposure")
    catalog = [dict(id=k, question=questions[k]) for k in sorted(policy)]
    reg = split_questions(catalog, blocked.values(), GSM_REV)
    checked(not any(reg["shortfall"].values()), "insufficient unique questions")
    provenance = dict(revision=GSM_REV, source_git_blob=BLOB, source_sha256=sha256(raw).hexdigest(),
                      original_repository="ReviveCoding/scaleforge-ml", original_commit=UPSTREAM,
                      verified_curated_sha256=CURATED, tokenizer_sha256=sha_file(tokenizer_path),
                      original_train_roles=dict(Counter(roles.values())), original_serving=128,
                      local_pool=len(prior["rows"]), excluded_unique=len(blocked), unique=reg["unique"])
    destination.mkdir(exist_ok=False)
    def publish(name, payload):
        path = destination / (name + ".json")
        save_new(path, payload)
        return {"path":str(path), "digest":digest(payload)}
    job["inputs"]["questions"] = publish("questions", dict(scope="production", rows=catalog, **provenance))
    job["inputs"]["exposure"] = publish("exposure", dict(scope="production", split="exposure",rows=list(blocked.values()),**provenance))
    custody = {}
    for split, items in reg["splits"].items():
        answers = {r["id"]:reference[r["id"]] for r in items}
        name = split + "_answers"
        ref = publish(name, dict(scope="production", split=split, revision=GSM_REV, answers=answers))
        if split == "confirmation":
            custody[name] = ref
            Path(ref["path"]).chmod(0o600)
        else:
            job["inputs"][name] = ref
    publish("job",job)
    publish("confirmation-custody",custody)
    publish("provenance",dict(provenance, split_counts={s:len(v) for s,v in reg["splits"].items()},
                              shortfall=reg["shortfall"]))
    print(json.dumps(provenance))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","tokenizer","bundle","previous","destination"):
        ap.add_argument(arg,type=lambda s:Path(s).resolve())
    a=ap.parse_args()
    prepare(a.source,a.tokenizer,a.bundle,a.previous,a.destination)
