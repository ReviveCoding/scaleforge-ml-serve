"""Recount the historical windows and check the four recorded offline results."""
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]
from adapter_history import summarize
from e8_contract import checked, load_json, sha_file
from independent_check import recount


def verify():
    e7 = ROOT / "evidence/e7"
    e8 = ROOT / "evidence/e8"
    records = {}
    for line in (e8 / "receipts.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = e8 / name
        receipt = load_json(path)
        stage = path.parent.relative_to(e8).as_posix()
        checked(stage not in records and sha_file(path) == expected, "receipt differs: " + stage)
        checked(receipt["key"] == stage and receipt["scope"] == "production"
                and receipt["bundle"] == "de31aa4abbb94451b6e968baec3b843b", "wrong receipt scope")
        result = path.with_name("result.json")
        checked(sha_file(result) == receipt["files"]["result.json"], "changed result: " + stage)
        records[stage] = load_json(result)
    checked(set(records) == {"E8.0/history", "E8.3/fit", "E8.4/calibrate", "E8.6/register"}, "stage set differs")
    old = records["E8.0/history"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copyfile(e7 / "analysis_out/summary.json", work / "summary.json")
        recount(e7, work)
        verified = load_json(work / "independent_check.json")
        checked(verified == old["counts"], "historical count or summary hash differs")
    current = summarize(e7)
    originals = load_json(e7 / "source-digests.json")
    projected_sources = current.pop("source_sha256")
    previous = old["historical"].copy()
    recorded_sources = previous.pop("source_sha256")
    checked(set(projected_sources) == set(recorded_sources), "historical coverage differs")
    checked(all(originals[name] == val for name, val in recorded_sources.items()), "source digest differs")
    current["public_by_cap"] = {str(k): v for k, v in current["public_by_cap"].items()}
    checked(current == previous, "event-derived outcome or adapter timing differs")
    with (e7 / "analysis_out/requests.csv").open(newline="") as stream:
        requests = list(csv.DictReader(stream))
    with (e7 / "analysis_out/windows.csv").open(newline="") as stream:
        windows = list(csv.DictReader(stream))
    checked((len(windows), len(requests)) == (136, 2176), "incomplete arrival windows")
    scores = {}
    for row in requests:
        if row["device"] == "gpu" and row["group"] == "structured" and row["arm"] in ("exact_scalar", "guard_verify"):
            pair = scores.setdefault((row["seed"], row["rid"]), {})
            checked(row["arm"] not in pair, "duplicate paired request")
            pair[row["arm"]] = int(row["strict"])
    checked(len(scores) == 128 and all(len(p) == 2 for p in scores.values()), "incomplete strict endpoints")
    summary = load_json(e7 / "analysis_out/summary.json")
    diff = summary["comparisons"]["gpu/structured/guard_verify-exact_scalar"]
    after = sum(p["guard_verify"] for p in scores.values())
    before = sum(p["exact_scalar"] for p in scores.values())
    won = sum(p["guard_verify"] > p["exact_scalar"] for p in scores.values())
    lost = sum(p["guard_verify"] < p["exact_scalar"] for p in scores.values())
    checked((after, before, won, lost) == (31, 12, 22, 3)
            and (won, lost) == (diff["won"], diff["lost"]), "paired endpoint differs")
    checked(records["E8.4/calibrate"]["model"] == records["E8.3/fit"]["model"], "calibration model differs")
    registry = records["E8.6/register"]
    sizes = {k: len(v) for k, v in registry["splits"].items()}
    checked(sizes == {"development": 64, "calibration": 32, "selection": 32, "confirmation": 128}
            and registry["unique"] == 575, "question registry differs")
    return dict(windows=len(windows), normal_offers=len(requests), paired_requests=len(scores),
                guarded=after, scalar=before, gained=won, lost=lost, offline_receipts=len(records))


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True))
