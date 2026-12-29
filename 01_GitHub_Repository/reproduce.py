"""Offline public checks for AquaSmart 1.2.0. Python standard library only."""
from pathlib import Path
import argparse, csv, hashlib, json, math, subprocess, sys
from statistics import mean
from collections import Counter

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
OUT=ROOT/"results"
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
def table(n):
    return rows(ROOT/"supplement"/(str(n)+".csv"))
def export(name,header,items):
    with (OUT/(name+".csv")).open("w",encoding="utf-8",newline="") as f:
        w=csv.writer(f,lineterminator="\n")
        w.writerow(header)
        w.writerows(items)
def check(condition,message):
    if not condition:
        raise ValueError(message)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    files=rows(ROOT/"File_Manifest.csv")
    for z in files:
        p=ROOT/z["path"]
        check(p.is_file() and sha(p)==z["sha256"],z["path"])
    for z in rows(ROOT/"Table_Index.csv"):
        check((ROOT/z["path"]).is_file(),z["path"])
    movie_hashes = ROOT/"videos/SHA256SUMS.txt"
    if movie_hashes.exists():
        entries = movie_hashes.read_text(encoding="utf-8").splitlines()
        check(len(entries)==2, "video manifest")
        for line in entries:
            digest, name = line.split("  ",1)
            check(sha(movie_hashes.parent/name)==digest, name)
        print("Verified both supplementary videos.")
    print("Verified",len(files),"files against the manifest.")
def replay():
    gate=DATA/"gate"
    data=rows(gate/"paired_mae.csv")
    for z in data:
        for key in ("rf","rolling"):
            check(abs(float(z[key+"_absolute_error_sum"])/int(z["n"])-float(z[key+"_mae"]))<.00000051,str(z))
    totals=[dict(channel=t["channel"],subset=("all" if t["subset"]=="holdout" else "released"),
                 records=t["n"],absolute_error_sum=t["rf_absolute_error_sum"])
            for t in data if t["subset"] in ("holdout","fixed_replay")]
    decisions=rows(gate/"gate_decision_summary.csv")
    results=[]
    for z in data:
        if z["subset"]!="holdout":continue
        ch=z["channel"]
        a,b=[next(t for t in totals if t["channel"]==ch and t["subset"]==k) for k in ("all","released")]
        n,m=int(a["records"]),int(b["records"])
        v,f=[int(next(t["Rows"] for t in decisions if t["Arm"]==arm and t["Channel"]==ch and t["Route"]=="release")) for arm in ("valid","flagged")]
        pair=next(t for t in data if t["channel"]==ch and t["subset"]=="matched_60")
        check(n==8811 and f==0 and int(pair["n"])==5265,ch)
        results.append([ch,round(100*v/44052,1),f,round(100*m/n,1),round(float(b["absolute_error_sum"])/m,2),round(float(a["absolute_error_sum"])/n,2),round(float(z["rolling_mae"]),2)])
    check([a[3:] for a in results]==[[38.6,2.66,4.62,1.08],[34.2,2.79,4.81,1.12],[63.4,8.14,12.51,3.06],[67.7,2.98,3.81,1.04]],"Table 6")
    export("table6",["channel","archive_coverage_pct","flagged_released","holdout_coverage_pct","released_mae","all_mae","rolling_mae"],results)
    x=rows(gate/"cross_model_gate.csv")
    effects=[]
    for m in dict.fromkeys(z["Estimator"] for z in x):
        group=[z for z in x if z["Estimator"]==m]
        vals=[float(t["Relative reduction at 60% (%)"]) for t in group]
        check(len(group)==4 and min(float(t["Relative reduction CI low"]) for t in group)>0,m)
        effects.append([m,round(mean(vals),1),min(vals),max(vals)])
    check([z[1] for z in effects]==[39.5,29.7,29.1,27.9,28.3],"Figure 6")
    export("figure6",["model","mean_reduction_pct","min_pct","max_pct"],effects)
    for name in ("table6","figure6"):
        check(rows(OUT/(name+".csv"))==rows(gate/(name+".csv")),name)
    without=[int(z["Released rows in exclusion arm"]) for z in rows(gate/"gate_ablation_results.csv") if z["Variant"]=="w/o I1"]
    check(without==[28,27,190,100],"input gate")
    subset=[z for z in data if z["subset"].startswith("example")]
    check([round(float(z["rf_mae"]),2) for z in subset]==[4.19,2.27],"example day")
    print("Recomputed Table 6 and Fig. 6 summaries from aggregate records.")
def retrieval():
    data=rows(DATA/"retrieval/judge_scores.csv")
    check(len(data)==675 and len({(z["condition"],z["qid"]) for z in data})==675,"judge records")
    out=[]
    for i in range(5):
        x=[z for z in data if z["condition"].startswith("P"+str(i))]
        fact=[float(z["fact_coverage"]) for z in x if z["reference_status"]=="full" and z["fact_coverage"]]
        ans=[int(z["answerability_correct"]=="True") for z in x if z["reference_status"]!="none"]
        u=[float(z["usability"]) for z in x]
        check((len(fact),len(ans),len(u))==(77,129,135),"denominators")
        vals=[round(mean(fact),3),round(mean(ans),3),round(mean(u),2)]
        check(vals==list(map(float,list(table("B7")[i].values())[3:])),"Table 7 judge")
        strata=[round(mean(float(z["fact_coverage"]) for z in x if z["category"]==cat and z["fact_coverage"]),3) for cat in ("lexical","semantic","hybrid","pathway")]
        check(strata==list(map(float,list(table("B8")[i].values())[1:])),"B8")
        out.append(["P"+str(i),*vals,*strata])
    export("judge_summary",["condition","fact_77","answerability_129","usability_135","lexical","semantic","hybrid","pathway"],out)
    check(sum(int(z["Statements"]) for z in table("B11")[1:6])==1403,"B11 accounting")
    inv=rows(DATA/"retrieval/statement_inventory.csv")
    check(len(inv)==675 and sum(int(z["statements"]) for z in inv if z["condition"].startswith("P4"))==1403,"retrieval inventory")
    audit=rows(DATA/"ratings/paired_audit.csv")
    tab=[]
    for mode,subset in [("Original audit",audit),("Exclude earlier editing condition",[z for z in audit if z["condition"]!="Historical editing"])]:
        for metric in ("coverage","usability"):
            triples=[[float(z[k+"_"+metric]) for k in ["judge","A","B"]] for z in subset if all(z[k+"_"+metric] for k in ["judge","A","B"])]
            tab.append([mode,len(subset),metric,len(triples),round(mean(t[0] for t in triples),6),round(mean((t[1]+t[2])/2 for t in triples),6)])
    check([t[3] for t in tab]==[39,46,34,40],"audit pairs")
    export("audit_sensitivity",["scope","sample","metric","paired","judge","raters"],tab)
    print("Judge scores and blinded-audit sensitivity recalculated. Parser counts are reported aggregates.")
    subprocess.run([sys.executable,"-B",str(ROOT/"ranking.py")],check=True,stdout=subprocess.DEVNULL)
    rerun=OUT/"retrieval"
    summary=rows(rerun/"retrieval_metrics_by_condition.csv")
    check(len(summary)==4,"ranking conditions")
    for z,w in zip(summary,table("B23")):
        check(z["condition"]==w["Condition"],"B23 label")
        for key,ref in zip(("precision@5","precision@10","recall@5","recall@10","mrr@10","ndcg@10"),
                           ("P@5","P@10","R@5","R@10","MRR@10","nDCG@10")):
            check(round(float(z[key]),4)==float(w[ref]),"B23 "+key)
    comparisons=rows(rerun/"retrieval_metrics_bootstrap.csv")
    check(len(comparisons)==len(table("B24")),"B24 size")
    for z,w in zip(comparisons,table("B24")):
        check((z["metric"],z["comparison"])==(w["Metric"],w["Comparison"]),"B24 labels")
        check(float(z["observed_difference"])==float(w["Difference"]) and
              [float(z[k]) for k in ("ci_low","ci_high")]==[float(v) for v in w["95% interval"][1:-1].split(",")],"B24 intervals")
    print("Recalculated retrieval rankings and 2,000 paired resamples.")
def archive():
    allrows=rows(DATA/"archive/response_sizes.csv")
    check(len(allrows)==90 and sum(int(z["positive_controls"]) for z in allrows)==522,"positive controls")
    totals=[sum(int(z["statements"]) for z in allrows if z["stratum"]==s) for s in ("distinct","template")]
    units=table("Part_A")
    inv=rows(DATA/"archive/statement_inventory.csv")
    for z in units[:-1]:
        a=[v for v in inv if v["unit"]==z["Unit"]]
        check(sum(int(v["statements"]) for v in a)==int(z["Total"]),"archive unit count")
        check(sum(int(v["direct_quotations"]) for v in a)<=int(z["Grounded"]),"positive controls")
    for z in allrows:
        a=[v for v in inv if v["query"]==z["query"]]
        check(sum(int(v["statements"]) for v in a)==int(z["statements"]),"archive size")
        check(sum(int(v["direct_quotations"]) for v in a)==int(z["positive_controls"]),"quotation count")
    counts=[sum(int(z[k]) for z in units[:-1]) for k in list(units[0])[1:]]
    check(counts==[1714,1103,907,1,sum(totals)] and sum(totals)==3725,"Fig. 7a")
    check(totals==[2413,1312],"archive strata")
    print("Checked denominators and unit totals in Fig. 7a.")
def benchmark():
    z=rows(DATA/"benchmark/case_paths.csv")
    check(Counter(Counter(t["template"] for t in z).values())=={30:14},"templates")
    templates=json.loads((ROOT/"config/benchmark_templates.json").read_text(encoding="utf-8"))["queries"]
    check(set(templates)=={t["template"] for t in z},"case templates")
    paths=[]
    for row in rows(DATA/"benchmark/table8_by_class.csv"):
        g=row["group"]
        a=[t for t in z if t["group"]==g]
        nb,ng,nd,nv=[sum(int(t[k]) for t in a) for k in ("no_check_has_Lh","blocked_before_generation","drafts","drafts_with_Lh")]
        check([len(a),len(a)-ng,nd]==[int(row[k]) for k in ("cases","reached_generation","drafts")],g)
        paths.append([g,len(a),nb,ng,len(a)-ng,nd,nv])
    check([sum(e[k] for e in paths[1:]) for k in range(1,7)]==[360,360,240,120,600,600],"fault endpoints")
    export("case_paths",["group","cases","no_check_with_Lh","blocked","reached","drafts","drafts_with_Lh"],paths)
    upper=[[unit,n,round(100*(1-.05**(1/n)),6)] for unit,n in [("fault cases",360),("fault cases reaching generation",120),("operating states",30)]]
    export("conditional_upper_bounds",["unit","n","upper_95_pct_given_zero"],upper)
    pol=table("B20")
    x,y=[int(pol[j]["Control releases of 300"]) for j in (0,-1)]
    n=300-int(rows(DATA/"benchmark/table8_by_class.csv")[0]["unauthorized_drafts"])
    check([n,n-x,n-y,y-x]==[191,84,23,61],"policy totals")
    check(sum(int(t["instances"]) for t in rows(DATA/"benchmark/control_violations.csv"))==281,"violations")
    export("policy_accounting",["policy","released","pct_of_300","pct_of_191","withheld_without_unauthorized_value"],[[k,m,round(100*m/300,2),round(100*m/n,2),n-m] for k,m in [("Strict",x),("Current rates",y)]])
    edits=[int(t["Sentence"]) for t in table("B18")]
    clauses=[int(t["Clause"]) for t in table("B18")]
    for a in (edits,clauses):
        check(a[0]==300-x and a[1]==a[2]+a[4] and a[2]<=5*a[3]<=600,"B18 counts")
    check([edits,clauses]==[[193,445,368,85,77],[193,436,436,90,0]],"Section 5.5")
    check([int(z["Affected fault cases of 120"]) for z in pol]==[0,30,59,59,30,0],"B20 faults")
    check([int(z["Unauthorized control releases"]) for z in pol]==[0,0,1,4,1,0],"B20 controls")
    print("Confirmed case paths. Policy accounting and upper bounds use the reported final decisions.")
def topology_ranking():
    """Table B27. Group by the recorded P4 activation flag before comparing ranks."""
    import json
    directory = DATA / "retrieval"
    flags = rows(directory / "topology_activation.csv")
    active = {v["qid"]: int(v["topology_active"]) for v in flags}
    check(len(flags) == len(active) == 135 and set(active.values()) == {0, 1}, "B27 flags")
    p3, p4 = "P3_rrf", "P4_rrf_kg"
    rerun = rows(OUT / "retrieval" / "retrieval_metrics_by_query.csv")
    scores = {(z["qid"], z["condition"]): float(z["ndcg@10"]) for z in rerun}
    check(set(active) == {z["qid"] for z in rerun}, "B27 query identifiers")
    changed = {}
    with (directory / "retrieval_pool_flat_top10.jsonl").open(encoding="utf-8-sig") as f:
        for record in map(json.loads, f):
            q = record["qid"]
            check(q in active and q not in changed, "B27 rank pool")
            def order(method):
                hits = sorted((h["rank"], c["item_id"]) for c in record["pooled_chunks"]
                              for h in c["retrieved_by"] if h["condition"] == method)
                check([i for i, _ in hits] == list(range(1, 11)), "B27 rank depth")
                return [item for _, item in hits]
            left, right = order(p3), order(p4)
            if not active[q]:
                check(left == right, "B27 fallback ranking")
            changed[q] = left[:5] != right[:5]
    check(changed.keys() == active.keys() and sum(changed.values()) == 55, "B27 top five")
    values = []
    for label, flag in [("Topology ranking active", 1), ("Topology ranking inactive", 0),
                        ("All queries", None)]:
        ids = [q for q in active if flag is None or active[q] == flag]
        a = mean(scores[q, p3] for q in ids)
        b = mean(scores[q, p4] for q in ids)
        delta = mean(scores[q, p4] - scores[q, p3] for q in ids)
        values.append([label, str(len(ids)), f"{a:.4f}", f"{b:.4f}", f"{delta:.4f}"])
    header = ["Query group", "Queries", "RRF nDCG@10", "RRF + topology nDCG@10", "Difference"]
    export("B27", header, values)
    check(rows(OUT / "B27.csv") == table("B27"), "B27 reported values")
    check(values[-1][2:4] == [v["nDCG@10"] for v in table("B23") if v["Condition"] in (p3,p4)],
          "B27 vs B23")
    check(values[-1][-1] == next(v["Difference"] for v in table("B24")
          if v["Metric"] == "ndcg@10" and v["Comparison"] == p4 + " - " + p3), "B27 vs B24")
    print("B27 reproduced from paired rankings and P4 activation flags.")

def delay_by_channel():
    """Reproduce Table B28 from counts of mutually exclusive channel patterns."""
    gate = DATA / "gate"
    counts = rows(gate / "delay_channel_patterns.csv")
    channels = ["north_PAC", "south_PAC", "chlorine_2", "chlorine_3"]
    overall = {float(t["delta_dose (L/h)"]): t for t in rows(gate / "gate_I2_delta_sensitivity.csv")
               if t["Arm"] == "valid"}
    header = ["Feed-rate change threshold (L/h)", "North PAC (%)", "South PAC (%)",
              "No. 2 chlorine (%)", "No. 3 chlorine (%)", "Any channel (%)"]
    results = []
    check(len(counts) == 48, "B28 pattern count")
    for threshold in (1,5,20):
        patterns = {tuple(int(t[k]) for k in channels): int(t["records"])
                    for t in counts if int(t["threshold_Lh"]) == threshold}
        check(len(patterns) == 16 and all(set(key) <= {0,1} for key in patterns)
              and min(patterns.values()) >= 0, "B28 distinct channel patterns")
        n = sum(patterns.values())
        check(n == int(overall[threshold]["Rows"]) == 44052, "B28 denominator")
        totals = [sum(v for key, v in patterns.items() if key[i]) for i in range(4)]
        union = sum(v for key, v in patterns.items() if any(key))
        check(union == int(overall[threshold]["Attribution restricted"]), "B28 vs S6")
        results.append([threshold, *[f"{100 * value / n:.2f}" for value in totals + [union]]])
    export("B28", header, results)
    check(rows(OUT / "B28.csv") == table("B28"), "B28 reported values")
    print("B28 reproduced from channel patterns. Combined counts match S6.")

def ratings():
    import statistics
    def load(name, key):
        return {z["item"]:int(z[key]) for z in rows(DATA/"ratings"/(name+".csv"))}
    a,b=[load("relevance_"+name,"relevance") for name in ("A","B")]
    check(len(a)==300 and a.keys()==b.keys(),"relevance pairs")
    qrels = DATA / "retrieval" / "retrieval_qrels_semiauto.jsonl"
    with qrels.open(encoding="utf-8") as f:
        grades = {z["pair_id"]: z["relevance_semiauto"] for z in map(json.loads, f)}
    ref = {t["item"]: grades[t["pair_id"]] for t in rows(DATA/"ratings/relevance_pairs.csv")}
    check(ref.keys()==a.keys(), "B22 rating keys")
    comparisons = []
    for (left, right), row in zip([(a,ref),(b,ref),(a,b)], table("B22")):
        raw = mean(left[k]==right[k] for k in left)
        scores = [raw]
        for power in (0,2):
            def loss(x,y):
                return (x-y)**2 if power else int(x!=y)
            observed = mean(loss(left[k],right[k]) for k in left)
            expected = mean(loss(x,y) for x in left.values() for y in right.values())
            scores.append(1-observed/expected)
        check([round(x,3) for x in scores]==[float(x) for x in list(row.values())[1:]], "B22 scores")
        comparisons.append([row["Comparison"]]+[round(x,6) for x in scores])
    export("relevance_agreement",list(table("B22")[0]),comparisons)
    kappa = comparisons[-1][-1]
    summary=[]
    for i,z in enumerate(table("B19"),1):
        a,b=[load("omission_"+name,"Q"+str(i)) for name in ("A","B")]
        check(len(a)==48 and a.keys()==b.keys(),"omission audit")
        agree=mean(a[k]==b[k] for k in a)
        check(round(agree,2)==float(z["Raw agreement"]),"B19 agreement")
        check([sum(a.values()),sum(b.values())]==[int(z[k].split()[0]) for k in ("Rater A","Rater B")],"B19 totals")
        summary.append([i,sum(a.values()),sum(b.values()),round(agree,4)])
    export("omission_ratings",["question","A_yes","B_yes","agreement"],summary)
    paired=rows(DATA/"ratings/paired_audit.csv")
    vals=[(float(x["judge_usability"]),(float(x["A_usability"])+float(x["B_usability"]))/2)
          for x in paired if all(x[k+"_usability"] for k in ("judge","A","B"))]
    rho=statistics.correlation(*zip(*vals),method="ranked")
    check(round(rho,2)==-0.13,"B16 rank correlation")
    print("Human relevance kappa %.3f. Usability rank correlation %.2f."%(kappa,rho))

def article_checks():
    settings = json.loads((ROOT / 'config/model_settings.json').read_text(encoding='utf-8'))
    corpus = settings['retrieval_ablation']
    passages = sum(int(x['Passages']) for x in table('B12'))
    check(passages == corpus['passages'] == 11556 and
          passages + corpus['evidence_cards'] == corpus['index_items'] == 11609, 'Index totals')
    replay = settings['replay']
    n = settings['archive']['holdout']
    eligible = replay['eligible']
    kept = replay['retained_at_60_percent']
    check(n - eligible == 36 and 5 * kept == 3 * eligible, 'Coverage denominators')
    gate = DATA / 'gate'
    counts = rows(gate / 'screening_counts.csv')
    check([int(t['n']) - int(t['count']) for t in counts[-2:]] == [30, 686], 'Figure 4b')
    days = rows(gate / 'day_errors.csv')
    curves = rows(gate / 'coverage_error_curve.csv')
    pairs = rows(gate / 'paired_mae.csv')
    for base in rows(gate / 'table6.csv'):
        channel = base['channel']
        daily = [v for v in days if v['channel'] == channel]
        check(sum(int(v['n']) for v in daily) == n, 'Day counts')
        error = sum(int(v['n']) * float(v['rf_mae']) for v in daily) / n
        check(round(error, 2) == float(base['all_mae']), 'Daily MAE vs Table 6')
        point = next(t for t in curves if t['channel'] == channel and
                     t['score'] == 'Consistency' and t['target_pct'] == '60')
        pair = next(t for t in pairs if t['channel'] == channel and t['subset'] == 'matched_60')
        check(int(point['eligible']) == eligible and int(point['retained']) == kept and
              abs(float(point['mae']) - float(pair['rf_mae'])) < 0.000001, 'Figure 5 vs S2')
    checks = rows(DATA / 'retrieval/judge_scores.csv')
    for k in range(5):
        group = [t for t in checks if t['condition'].startswith('P'+str(k))]
        check(Counter(t['reference_status'] for t in group) ==
              {'full':78, 'partial':33, 'none':6, 'n/a':18}, 'Reference lists')
        pathway = [t for t in group if t['category'] == 'pathway']
        check(len(pathway) == 30 and round(mean(float(t['usability']) for t in pathway),2)
              == float(table('B9')[k]['Usab.']), 'B9')
    fields = [int(t['Statements']) for t in table('B11')]
    check(fields[6] - fields[7] == fields[8] + fields[9] == 37, 'Field-level exclusions')
    check([round(t / 129, 2) for t in fields[-2:]] ==
          [float(table('B7')[4][k]) for k in ('Grounded','Unsourced')], 'P4 denominator')
    cases = rows(DATA / 'benchmark/case_paths.csv')
    counts_by_template = []
    for label in dict.fromkeys(x['template'] for x in cases):
        sample = [x for x in cases if x['template'] == label]
        stopped = sum(int(t['blocked_before_generation']) for t in sample)
        generated = sum(int(t['drafts']) for t in sample)
        check(generated == 5 * (len(sample) - stopped), 'Draft counts by template')
        counts_by_template.append([sample[0]['group'], label, len(sample), stopped, generated])
    export('benchmark_templates', ['group','template','cases','precheck_blocks','drafts'],
           counts_by_template)
    check([int(x['Affected fault cases of 120']) for x in table('B21')] ==
          [0,90,0,30,30,17,0], 'Figure 8c faults')
    check([int(x['Unauthorized control releases']) for x in table('B21')] ==
          [0,109,58,0,0,0,0], 'Figure 8c controls')
    print('Checked corpus size, replay denominators, paired errors, scoring groups and benchmark counts.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--verify",action="store_true",help="check the manifest before analysis")
    args=p.parse_args()
    if args.verify:verify()
    OUT.mkdir(exist_ok=True)
    corpus=table("B12")
    check(len({t["ID"] for t in corpus})==len(corpus)==57, "document identifiers")
    check(Counter(t["Class"] for t in corpus)=={"OA":34,"WHO":8,"Plant":15}, "source groups")
    for row in table("B2"):
        items=[t for t in corpus if t["Topic"]==row["Topic"] or row["Topic"]=="Total"]
        check(len(items)==int(row["Documents"]) and sum(int(t["Pages"]) for t in items)==int(row["Pages"]),row)
    replay()
    delay_by_channel()
    retrieval()
    topology_ranking()
    archive()
    ratings()
    benchmark()
    article_checks()
if __name__=="__main__":
    main()
