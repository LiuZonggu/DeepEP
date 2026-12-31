"""Check the four collected node trees against native profiler data. No NPU needed."""
import argparse
import csv
import json
import math
from pathlib import Path


def native_samples(table):
    with table.open(newline="",encoding="utf-8-sig") as f:
        calls=sorted((float(row["Start Time(us)"]),float(row["Duration(us)"]))
                     for row in csv.DictReader(f) if "mega_moe_g64" in row["Name"])
    if len(calls)!=6 or any(not math.isfinite(t) or not math.isfinite(d) or d<=0 for t,d in calls):
        raise ValueError(f"expected six valid native fused calls in {table}")
    return [d for _,d in calls]


def verify(stage,arm,case):
    errors=[];ranks={}
    for rank in range(64):
        rd=stage/"nodes"/f"node{rank//16}"/arm/case/f"rank{rank:02d}"
        tables=list(rd.rglob("kernel_details.csv"))
        raw=sum(p.is_file() and p.stat().st_size>0 for p in rd.rglob("PROF_*/device_*/data/*.slice_*"))
        if not raw:errors.append(f"rank{rank:02d}: missing nonempty raw device slices")
        if not any(p.is_file() and p.stat().st_size for p in rd.rglob("trace_view.json")):
            errors.append(f"rank{rank:02d}: missing native timeline")
        if len(tables)!=1:
            errors.append(f"rank{rank:02d}: expected one kernel_details.csv, found {len(tables)}")
            continue
        try:
            ranks[rank]=dict(us=native_samples(tables[0]),table=str(tables[0].relative_to(stage)),raw_device_files=raw)
        except (KeyError,ValueError,OSError) as e:
            errors.append(f"rank{rank:02d}: {e}")
    calls=[];mean=None
    if len(ranks)==64:
        for j in range(6):
            duration=max(v["us"][j] for v in ranks.values())
            calls.append(dict(call=j+1,max_us=duration,slowest_ranks=[r for r,v in ranks.items() if v["us"][j]==duration]))
        mean=sum(c["max_us"] for c in calls[3:])/3
        try:
            results=json.loads((stage/"nodes"/"node0"/arm/"results.json").read_text())
            result=next(x for x in results if f"bs{x['bs']}-{x['load']}"==case)
            reported={r["rank"]:r["us"] for r in result["ranks"]}
            if reported!={r:v["us"] for r,v in ranks.items()} or result["max_rank_us"]!=[c["max_us"] for c in calls] or not math.isclose(mean,result["mean_us"],rel_tol=0,abs_tol=1e-7):
                errors.append("results.json disagrees with native samples")
        except (KeyError,ValueError,OSError,StopIteration) as e:
            errors.append(f"cannot verify results.json: {e}")
    return dict(ranks_with_six_calls=len(ranks),samples=6*len(ranks),retained_mean_us=mean,
                calls=calls,ranks=ranks,errors=errors)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",required=True,type=Path,help="root containing nodes/node0 .. nodes/node3")
    parser.add_argument("--case",required=True,help="case directory, e.g. bs448-balanced")
    parser.add_argument("--out",required=True,type=Path,help="verification JSON to include in the archive")
    args=parser.parse_args()
    report={arm:verify(args.stage,arm,args.case) for arm in ("A","B")}
    args.out.write_text(json.dumps(report,indent=2))
    for arm,r in report.items():
        print(f"{arm}: {r['ranks_with_six_calls']}/64 ranks, {r['samples']} samples, retained mean {r['retained_mean_us']} us, {len(r['errors'])} errors")
    return int(any(r["errors"] for r in report.values()))


if __name__=="__main__":
    raise SystemExit(main())
