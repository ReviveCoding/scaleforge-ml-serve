"""Verify the numeric E8 checkpoint using only the Python standard library."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def check(value, message):
    if not value:
        raise ValueError(message)


def history(path):
    ledger=json.loads(path.read_bytes())
    attempts=ledger["historical"]
    check(len({r["settlement_sha256"] for r in attempts})==len({r["release_sha256"] for r in attempts})==len(attempts),
          "Repeated historical settlement or release")
    check(len(attempts)==34 and sum(r["completed"] for r in attempts)==10,"Historical denominator differs")
    d=ledger["development"]
    check(sum(m["planned"] for m in d.values())==544 and sum(m["limit"] for m in d.values())==14,
          "Registered development size or budget differs")
    check(all(m["matched"]+m["remaining"]==m["planned"] and m["reused"]<=m["matched"] and
              m["research_starts"]<=m["limit"] for m in d.values()),"Incomplete development accounting")
    for mode,keys,expected in (("baseline",("guard_verify","canonical","scalar"),(75,42,25)),
                              ("batch",("full","chunk","mixed_batch"),(84,19,20)),
                              ("clients",("fixed_retry","backoff","allocation"),(70,59,53))):
        r=ledger["results"][mode]
        check(tuple(r[k]["strict"] for k in keys)==expected and all(r[k]["offered"]==128 for k in keys),
              "Historical comparator or denominator differs")
    check(ledger["results"]["string_held_out"]["new"]==28 and ledger["results"]["string_held_out"]["lost"]==0,
          "String replication transitions differ")
    return dict(historical_starts=len(attempts),completed=10,interrupted=24,
                remaining_development_cells=sum(m["remaining"] for m in d.values()))


def verify(path):
    raw=path.read_bytes()
    data=json.loads(raw)
    check(data["split"]=="development" and data["stage"]=="E8.8/fields","Wrong comparison or split")
    check(data["source_receipt"]=="43a4ded34f482f75a138cfa2c69f0fc3a80bfdc5f3a1fa033a962c11bf612eff",
          "Unexpected original development receipt")
    limits=data["thresholds_s"]
    summaries={}
    paired={}
    sources=set()
    for block in data["raw_units"]:
        arm,seed=block["arm"],block["seed"]
        check(arm in ("width8","two_field") and seed in data["unit_ids"],"Unknown arm or seed")
        key=(seed,arm)
        check(key not in paired and block["raw_sha256"] not in sources,"Duplicate cell or raw file")
        sources.add(block["raw_sha256"])
        rows=block["normal"]
        check([r["ordinal"] for r in rows]==list(range(16)) and block["controls_offered"]==2,"Offer denominator changed")
        totals=summaries.setdefault(arm,Counter())
        flags=[]
        for r in rows:
            completed=r["terminal"]=="completed"
            first=r["ttft_s"] is not None and r["ttft_s"]<=limits[0]
            gap=r["itl_p95_s"] is not None and r["itl_p95_s"]<=limits[1]
            final=completed and r["terminal_s"]<=limits[2] and r["exact_answer"]
            strict=bool(final and first and gap and r["token_parity"])
            check(strict==r["strict"],"Request strict endpoint differs")
            flags.append(strict)
            totals.update(offered=1,strict=int(strict),final_correct=int(final),long_final=int(final and r["long"]))
        totals.update(controls=block["controls_offered"],parity_errors=block["parity_errors"],
                      control_errors=block["control_errors"],model_forwards=block["model_forwards"])
        paired[key]=(block["source_session"],block["offered_sha256"],flags)
    diffs=[]
    wins=losses=0
    for seed in data["unit_ids"]:
        a,b=paired[seed,"width8"],paired[seed,"two_field"]
        check(a[:2]==b[:2],"Unmatched process or offered workload")
        diffs.append(sum(b[2])-sum(a[2]))
        wins+=sum(y and not x for x,y in zip(a[2],b[2]))
        losses+=sum(x and not y for x,y in zip(a[2],b[2]))
    check(len(set(data["unit_ids"]))==8 and len(paired)==16 and diffs==data["paired_differences"]==[6,-4,3,-1,1,0,0,4],
          "Registered paired blocks differ")
    for arm,expected in [("width8",(84,105,51,643)),("two_field",(93,112,54,491))]:
        t=summaries[arm]
        check(tuple(t[k] for k in ("strict","final_correct","long_final","model_forwards"))==expected and
              (t["offered"],t["controls"],t["control_errors"],t["parity_errors"])==(128,16,0,0),"Published totals differ")
    rates=data["power_rates"]
    selected=min(int(k) for k,p in rates["1.0"].items() if p>=.8)
    check(selected==data["selected_n"]==96 and (wins,losses)==(14,5) and
          math.isclose(rates["1.5"]["96"],.596),"Power or transition counts differ")
    return dict(file_sha256=hashlib.sha256(raw).hexdigest(),split=data["split"],arms=summaries,paired_difference=diffs,
                mean_paired_difference=mean(diffs),gained=wins,lost=losses,observed_power_96=rates["1.0"]["96"],
                sensitivity_power_96=rates["1.5"]["96"],confirmation=data["confirmation_state"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,nargs="?",default=Path(__file__).resolve().parents[1]/"evidence/e8-followup/two-field.json")
    path=parser.parse_args().input
    result=verify(path)
    sibling=path.with_name("checkpoint.json")
    if sibling.is_file():
        result["ledger"]=history(sibling)
    print(json.dumps(result,indent=2))
