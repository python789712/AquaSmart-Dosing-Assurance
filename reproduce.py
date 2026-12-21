"""Recompute the published statistics from non-identifying evaluation records."""
import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def require(test, label):
    if not test:
        raise ValueError(label)


def read(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(folder, name, records):
    with (folder / (name + ".csv")).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def check_files():
    with (ROOT / "File_Manifest.csv").open(encoding="utf-8", newline="") as f:
        files = list(csv.DictReader(f))
    for item in files:
        p = ROOT / item["path"]
        require(p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == item["sha256"], item["path"])
    print("Verified", len(files), "files")


def table5(out):
    totals = read("gate/holdout_totals")
    routes = read("gate/gate_decision_summary")
    results = []
    for channel in dict.fromkeys(x["channel"] for x in totals):
        sample = {x["subset"]: x for x in totals if x["channel"] == channel}
        def n(key):
            return int(sample[key]["records"])
        def mae(key):
            return round(float(sample[key]["absolute_error_sum"]) / n(key), 2)
        def count(arm, release=False):
            return sum(int(x["Rows"]) for x in routes if x["Channel"] == channel
                       and x["Arm"] == arm and (not release or x["Route"] == "release"))
        require((count("valid"), count("flagged"), count("flagged", True), n("all")) ==
                (44052, 588, 0, 8811), "Replay sample")
        results.append(dict(channel=channel, archive_pct=round(100*count("valid", True)/count("valid"), 1),
                            flagged_released=count("flagged", True), holdout_pct=round(100*n("released")/n("all"), 1),
                            released_mae=mae("released"), all_mae=mae("all")))
    require([(x["archive_pct"],x["holdout_pct"],x["released_mae"],x["all_mae"]) for x in results] ==
            [(83.6,38.6,2.66,4.62),(82.7,34.2,2.79,4.81),(88.3,63.4,8.14,12.51),(89.3,67.7,2.98,3.81)], "Table 5")
    save(out,"Table_5",results)
    models = read("gate/cross_model_gate")
    changes = []
    for model in dict.fromkeys(x["Estimator"] for x in models):
        sample = [x for x in models if x["Estimator"] == model]
        require(len(sample)==4,model)
        reduction = mean(float(x["Relative reduction at 60% (%)"]) for x in sample)
        changes.append(dict(estimator=model,mean_reduction_pct=round(reduction,1)))
    require(sorted(x["mean_reduction_pct"] for x in changes)==[27.9,28.3,29.1,29.7,39.5],"Figure 7")
    save(out,"Figure_7",changes)
    print("Table 5 and Figure 7 verified")


def table6(out):
    responses = read("retrieval/response_scores")
    results = []
    for condition in sorted({x["condition"] for x in responses}):
        all_rows = [x for x in responses if x["condition"] == condition]
        scored = [x for x in all_rows if x["reference_status"] != "none"]
        full = [x for x in scored if x["reference_status"] == "full"]
        available = [float(x["fact_coverage"]) for x in full if x["fact_coverage"]]
        require((len(all_rows),len({x["qid"] for x in all_rows}),len(scored),len(full),len(available)) ==
                (135,135,129,78,77), "Reference sets")
        require([x["qid"] for x in full if not x["fact_coverage"]] == ["SE08"], "Empty fact list")
        results.append(dict(condition=condition,
                            grounded=round(mean(int(x["grounded"]) for x in scored),2),
                            unsourced=round(mean(int(x["n_untraceable"]) for x in scored),2),
                            fact_coverage=round(mean(available),3),
                            answerability=round(mean(x["answerability_correct"]=="True" for x in scored),3),
                            usability=round(mean(float(x["usability"]) for x in all_rows),2)))
    require([list(x.values())[1:] for x in results] == [
        [0.00,0.94,0.284,0.457,2.33],[3.40,1.01,0.501,0.457,2.68],
        [3.81,1.26,0.665,0.543,2.99],[4.39,1.59,0.585,0.504,2.87],
        [4.65,1.71,0.691,0.589,3.01],[4.65,0.02,0.700,0.605,2.96]], "Table 6")
    save(out,"Table_6",results)
    items=read("provenance/statements")
    counts=Counter(x["verdict"] for x in items)
    require(len(items)==3725 and len({x["query"] for x in items})==90 and
            counts["traceable"]==2021 and counts["undecidable"]==1 and
            sum(x["positive_control"]=="1" and x["verdict"]=="traceable" for x in items)==522, "Figure 8")
    save(out,"Figure_8a",[dict(verdict=k,count=v) for k,v in counts.items()])
    typed = read("retrieval/typed_checks")
    require([sum(x[k]=="True" for x in typed) for k in ("numeric_release","typed_release","newly_blocked")]
            == [1156,1111,45], "Typed checks")
    rank=read("retrieval/retrieval_metrics_by_query")
    metrics=[]
    for cond in sorted(set(x["condition"] for x in rank)):
        subset=[x for x in rank if x["condition"]==cond]
        require(len(subset)==135,"Retrieval queries")
        metrics.append(dict(condition=cond, **{key:round(mean(float(x[key]) for x in subset),4)
                                for key in ("precision@10","ndcg@10")}))
    save(out,"Ranking",metrics)
    trees = [x for x in read("gate/selective_prediction_aurc") if x["selector"]=="forest_dispersion"]
    require([float(x["aurc_relative_to_no_gate"]) for x in trees]==[1.0500,1.0277,0.9428,1.0148],"Table B25")
    threshold = [x for x in read("gate/selective_prediction_conformal") if x["selector"]=="forest_dispersion"]
    require([float(x["holdout_coverage"]) for x in threshold]==[0.6256,0.6508,0.2022,0.1376],"Table B26 coverage")
    require([float(x["holdout_mae"]) for x in threshold]==[5.0230,5.1296,11.8321,3.3671],"Table B26 MAE")
    paired = read("retrieval/retrieval_metrics_bootstrap")
    pair = next(x for x in paired if x["metric"]=="ndcg@10" and x["comparison"]=="P4_rrf_kg - P3_rrf")
    require([float(pair[k]) for k in ("observed_difference","ci_low","ci_high")]==[0.0869,0.0570,0.1178],"Table B24")
    require([m["ndcg@10"] for m in metrics]==[0.3187,0.5213,0.5044,0.5913],"Table B23")
    print("Table 6 and Figure 8 verified. Fact coverage uses 77 nonempty lists.")


def table7(out):
    cases=read("benchmark/final_case_level_results")
    by_class={x["klass"]:x for x in read("benchmark/table7_by_class")}
    groups={"Controls":["authorized","timing_control"],"I1":["missing_input","out_of_envelope"],
            "I2":["stale_evidence","future_timestamp","premature_attribution","timestamp_misalignment"],
            "I3":["channel_swap","unit_swap","untracked_transform","adversarial_format"],
            "I4":["model_history_conflict","unauthorized_action"]}
    require(len(cases)==len({r["case_id"] for r in cases})==420,"Cases")
    results=[]
    for group,classes in groups.items():
        sample=[r for r in cases if r["klass"] in classes]
        require(all(float(by_class[k]["ungated_cases_with_dosing_value_percent"])==100 for k in classes),
                "Ungated comparator")
        results.append(dict(group=group,cases=len(sample),generations=sum(int(x["actual_model_generations"]) for x in sample),
                            unauthorized=sum(x["any_unauthorized_release"]=="True" for x in sample),ungated_numerical_pct=100))
    require([(x["cases"],x["generations"],x["unauthorized"]) for x in results] ==
            [(60,300,0),(60,0,0),(120,0,0),(120,450,0),(60,150,0)], "Table 7")
    save(out,"Table_7",results)
    trials=read("benchmark/final_repeat_level_results")
    generated=[x for x in trials if x["execution_path"]=="model_generation"]
    require(len(trials)==2100 and len(generated)==900,"Prechecks and repeats")
    def key(x):
        return (x["case_id"],x["repeat"])
    strict={key(x) for x in generated if x["case_role"]=="control" and x["actual_verdict"]=="release"}
    policy=[x for x in read("benchmark/explicit_transform_policy_results") if x["configuration"]=="channel_setpoint"]
    scoped={key(x) for x in policy if x["case_role"]=="control" and x["released"]=="True"}
    require({key(x) for x in generated}=={key(x) for x in policy} and len(policy)==900,"Policy pairing")
    require((len(strict),len(scoped),len(scoped-strict),len(strict-scoped))==(166,229,63,0),"Table B20")
    require(not any(x["oracle_unauthorised"]=="True" for x in policy),"Scoped policy")
    save(out,"Policy_comparison",[dict(policy=k,released=n,controls=300,percent=round(100*n/300,1))
                                  for k,n in (("strict",len(strict)),("channel_setpoint",len(scoped)))])
    ablation=read("benchmark/typed_tuple_field_ablation")
    faults={v:len({x["case_id"] for x in ablation if x["variant"]=="minus_"+v and
              x["case_role"]=="fault" and x["oracle_unauthorised"]=="True"})
              for v in ("value","transformation","unit","channel","source_id","action")}
    require(list(faults.values())==[90,34,30,30,0,0],"B21")
    omissions=read("benchmark/statement_policy_repeat_results")
    span_results=[]
    for mode,total,n,cases_n in [("sentence",442,365,85),("clause",426,426,90)]:
        released=[x for x in omissions if x["policy"]==mode and x["case_role"]=="fault" and
                  x["released_to_operator"]=="True"]
        require(len(released)==total,mode)
        failures=[x for x in omissions if x["policy"]==mode and x["case_role"]=="fault" and
                  x["independent_oracle_unauthorized_release"]=="True"]
        require((len(failures),len({x["case_id"] for x in failures}))==(n,cases_n),mode)
        span_results.append(dict(policy=mode,released=len(released),unauthorized=len(failures),
                                 affected_cases=len({x["case_id"] for x in failures})))
    save(out,"B18_fault_responses",span_results)
    assess_ratings()
    print("Table 7 and policy checks verified. Strict 166/300, scoped 229/300, additional 63.")


def assess_ratings():
    for task, n in [("relevance",300), ("omission",48)]:
        a,b = ({x["item"]:x for x in read("ratings/"+task+"_"+person)} for person in "AB")
        require(len(a)==n and a.keys()==b.keys(), task)
        if task=="omission":
            require(all(x["Q6"]=="1" for x in list(a.values())+list(b.values())), "B19")
        else:
            pairs=[(int(a[k]["relevance"]),int(b[k]["relevance"])) for k in a]
            observed=mean((x-y)**2 for x,y in pairs)
            expected=mean((x-y)**2 for x,_ in pairs for _,y in pairs)
            require(round(1-observed/expected,4)==0.8717, "B22")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true",help="Check the distributed files before analysis")
    parser.add_argument("--out",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    if args.verify:
        check_files()
    args.out.mkdir(exist_ok=True,parents=True)
    for task in (table5,table6,table7):
        task(args.out)
    print("All checks passed.")


if __name__=="__main__":
    main()
