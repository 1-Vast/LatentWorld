"""Compare six historical and rebuilt JSON summaries, including biological units and headline contrasts."""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


# The first filename is used by the small historical research bundle.
FILES = {
    "main": ("summary.json", "main/summary.json", "future/summary.json"),
    "bounds": ("reachable_summary.json", "reachable/reachable_summary.json"),
    "external": ("external_summary.json", "external/summary.json"),
    "supplement": ("supplement_summary.json", "supplement/summary.json"),
    "offset": ("offset_summary.json", "offset/summary.json"),
    "change": ("change_summary.json", "change/summary.json", "lag_change/summary.json"),
}
DIRECTIONS = ("A_to_B", "B_to_A")
PROVENANCE = {"edge_hash","capacity_weights_sha","panels_summary_sha","parent_sha","hues8_sha","formal_sha",
              "capacity_sha","sha256","nodes_sha","external_manifest_sha","queries_sha","training_edges_sha"}
EXACT = {"physical_hours","training_schedule_hours","rows","windows","queries","n_windows","n_groups","n_donors",
         "training_rows","pools","donors_or_pools","batches_or_trajectories","genes","genes_min","genes_max",
         "groups","shared_axes","source_candidates","missing_shared_origin_by_row","missing_direct_origin_by_row",
         "score_common_platform_genes","n_zero","n_zero_marker_rows","observed_markers","measured_panel_by_row",
         "panel_genes","common_excluded_indices","markers_available_by_window"}


def load(root, stage, historical):
    names = FILES[stage]
    order = names if historical else (*names[1:],names[0])
    path = next((root/n for n in order if (root/n).is_file()),None)
    if path is None:
        raise FileNotFoundError(f"{stage} summary missing under {root}: {order}")
    raw = path.read_bytes()
    return json.loads(raw), {"path":str(path),"summary_sha256":hashlib.sha256(raw).hexdigest()}


def compare(a, b, atol, rtol):
    counts = Counter()
    structure, drift, provenance = [], [], []
    max_abs, max_ratio = None, None
    def structural(path, reason, old, new):
        counts["structural_mismatches"] += 1
        if len(structure)<10:
            structure.append({"path":path,"reason":reason,"old":old,"new":new})
    def visit(x,y,path):
        nonlocal max_abs,max_ratio
        if isinstance(x,dict) and isinstance(y,dict):
            for k in sorted(x.keys()|y.keys()):
                child = path+[k]
                if k not in x or k not in y:
                    structural(child,"missing key",k in x,k in y)
                elif k in PROVENANCE:
                    if x[k]!=y[k]:
                        provenance.append({"path":child,"old":x[k],"new":y[k]})
                else:
                    visit(x[k],y[k],child)
        elif isinstance(x,list) and isinstance(y,list):
            if len(x)!=len(y):
                structural(path,"length",len(x),len(y))
            for j,(u,v) in enumerate(zip(x,y)):
                visit(u,v,path+[j])
        elif (type(x) in (float,int) and type(y) in (float,int) and float in (type(x),type(y))
              and not any(k in EXACT for k in path if isinstance(k,str))):
            counts["real_values"] += 1
            if not math.isfinite(x) or not math.isfinite(y):
                structural(path,"nonfinite real",str(x),str(y))
                return
            diff = abs(y-x)
            ratio = diff/(atol+rtol*max(abs(x),abs(y)))
            item = {"path":path,"old":x,"new":y,"absolute":diff,"tolerance_ratio":ratio}
            if max_abs is None or diff>max_abs["absolute"]:
                max_abs=item
            if max_ratio is None or ratio>max_ratio["tolerance_ratio"]:
                max_ratio=item
            if ratio>1:
                counts["outside_numeric_tolerance"] += 1
                if len(drift)<5:
                    drift.append(item)
        else:
            # Identity, masks, biological-unit labels, integer sample counts and configuration.
            counts["discrete_values"] += 1
            if type(x) is not type(y) or x!=y:
                structural(path,"type or exact value",str(x)[:160],str(y)[:160])
    visit(a,b,[])
    return {"counts":dict(counts),"maximum_absolute_metric_drift":max_abs,
            "maximum_tolerance_ratio":max_ratio,"numeric_examples":drift,
            "structural_examples":structure,"fingerprint_differences":provenance}


def margins(data):
    """Positive margin means the named candidate has smaller RMSE. Keep both scoring directions."""
    out = {}
    def add(stage,setting,candidate,reference,pair):
        out[" | ".join((stage,setting,candidate+" vs "+reference))] = [
            pair(direction,reference)-pair(direction,candidate) for direction in DIRECTIONS]
    for study, hs in (("Cuomo",("h1","h1_same_as_h2","h2")),("Jerber",("h1",))):
        for h in hs:
            for mode in ("joint","short_only"):
                def value(direction,method):
                    return data["main"]["scores"][f"nonmt/{mode}/{direction}"][f"{study}/test/{h}"][method]["rmse"]
                for ref in ("open","state","swap","fixed","time_direct","native"):
                    add("main",f"{study}/{h}/nonmt/{mode}","future",ref,value)
            if h=="h1_same_as_h2":
                continue
            horizon = h[1:]
            def bound(direction,method):
                index = DIRECTIONS.index(direction)
                return data["bounds"]["by_task"][f"{study}/{index}/{horizon}/{method}"]["mean_window_rmse"]
            add("bounds",f"{study}/{h}","shared_other_genes","blind",bound)
            if study=="Cuomo":
                def mt(direction,method):
                    return data["main"]["scores"][f"original/joint/{direction}"][f"{study}/test/{h}"][method]["rmse"]
                for ref in ("open","swap"):
                    add("main",f"{study}/{h}/original/joint","future",ref,mt)
    for study in ("HUES8","Blake_GSE98411"):
        support = "complete" if study=="HUES8" else "partial"
        for h in ("1","2"):
            setting=f"{study}/h{h}"
            def ext(direction,method):
                arms=data["external"]["sources"][study]["arms"]
                return arms[f"nonmt/joint/{direction}"][support][h][method]["rmse"]
            for ref in ("persist","blind","time_direct"):
                add("external",setting,"future",ref,ext)
            def offset(direction,method):
                return data["offset"]["external"][study][direction]["scores"][support][h][method]["rmse"]
            for ref in ("original","separate_time_direct"):
                add("offset",setting,"paired",ref,offset)
            for mode in ("fixed","source_shrunk"):
                def change(direction,method):
                    return data["change"]["external"][study][direction][h]["all"][method][mode]["rmse"]
                for candidate,ref in (("stage","zero"),("original","zero"),("original","stage"),("paired","zero")):
                    add("change",setting+"/"+mode,candidate,ref,change)
            if study=="Blake_GSE98411":
                for mode in ("joint","short_only"):
                    def suppl(direction,arm):
                        record=data["supplement"][arm]["arms"][f"nonmt/{mode}/{direction}"]
                        return record["complete" if arm=="adapted8" else "partial"][h]["future"]["rmse"]
                    for ref in ("old7","adapted8_drop_new"):
                        add("supplement",setting+"/"+mode,"adapted8",ref,suppl)
    return out


def primary(data):
    """Absolute scores on the opposite gene half, ordered A-to-B then B-to-A."""
    result = {}
    for s,hs in (("Cuomo",("h1","h1_same_as_h2","h2")),("Jerber",("h1",))):
        for h in hs:
            result[f"main/{s}/{h}/future"] = [data["main"]["scores"][f"nonmt/joint/{d}"][f"{s}/test/{h}"]["future"]["rmse"] for d in DIRECTIONS]
    for s in ("HUES8","Blake_GSE98411"):
        support = "complete" if s=="HUES8" else "partial"
        for h in ("1","2"):
            result[f"external/{s}/h{h}/future"] = [data["external"]["sources"][s]["arms"][f"nonmt/joint/{d}"][support][h]["future"]["rmse"] for d in DIRECTIONS]
            result[f"offset/{s}/h{h}/paired"] = [data["offset"]["external"][s][d]["scores"][support][h]["paired"]["rmse"] for d in DIRECTIONS]
            result[f"change/{s}/h{h}/original"] = [data["change"]["external"][s][d][h]["all"]["original"]["fixed"]["rmse"] for d in DIRECTIONS]
    return result


def main(args):
    if not math.isfinite(args.atol) or args.atol<=0 or not math.isfinite(args.rtol) or args.rtol<0:
        raise ValueError("Use finite atol > 0 and rtol >= 0")
    history, rebuilt, checks = {}, {}, {}
    for stage in FILES:
        history[stage], old = load(args.historical,stage,True)
        rebuilt[stage], new = load(args.rebuilt,stage,False)
        checks[stage] = compare(history[stage],rebuilt[stage],args.atol,args.rtol)
        checks[stage]["inputs"] = {"historical":old,"rebuilt":new}
    decisions, changes, direction_changes, primary_scores, cosines = {}, [], [], {}, {}
    missing = None
    try:
        before, after = margins(history), margins(rebuilt)
        a_scores,b_scores = primary(history),primary(rebuilt)
        primary_scores = {key:{"historical":a_scores[key],"rebuilt":b_scores[key]} for key in a_scores}
        for s in ("HUES8","Blake_GSE98411"):
            for h in ("1","2"):
                for method in ("stage","original_latent"):
                    key=f"{s}/h{h}/{method}/signed_cosine"
                    cosines[key] = {name:[data["change"]["external"][s][d][h]["all"][method]["signed_cosine"]
                                          for d in DIRECTIONS] for name,data in (("historical",history),("rebuilt",rebuilt))}
    except (KeyError,IndexError,TypeError) as exc:
        missing = f"Missing or incompatible contrast: {exc}"
    if missing is None:
        # Preserve raw signed differences and flag all sign changes, including numerical ties.
        sign = lambda x: (x>0)-(x<0)
        decisions = {name:{"historical":before[name],"rebuilt":after[name]} for name in before}
        for name, pair in (decisions | cosines).items():
            a,b = pair["historical"],pair["rebuilt"]
            for i,direction in enumerate(DIRECTIONS):
                if sign(a[i])!=sign(b[i]):
                    direction_changes.append({"contrast":name,"direction":direction,"historical":a[i],"rebuilt":b[i]})
            old_mean,new_mean = sum(a)/2,sum(b)/2
            if sign(old_mean)!=sign(new_mean):
                changes.append({"contrast":name,"historical_mean":old_mean,"rebuilt_mean":new_mean,
                                "within_absolute_tolerance_of_tie":min(abs(old_mean),abs(new_mean))<=args.atol})
    structural = sum(v["counts"].get("structural_mismatches",0) for v in checks.values())
    drift = sum(v["counts"].get("outside_numeric_tolerance",0) for v in checks.values())
    matched = not structural and not drift and not changes and missing is None
    report = {"scope":"Six JSON summaries only; contains no weight, input-matrix, or row-level prediction equivalence test.",
              "tolerance":{"atol":args.atol,"rtol":args.rtol,"rule":"abs(diff) <= atol + rtol*max(abs(old),abs(new))"},
              "coverage_methods_units_match":structural==0,"metric_values_within_tolerance":drift==0,
              "headline_averaged_rankings_preserved":not changes and missing is None,
              "all_checks_pass":matched,"stages":checks,"headline_order_changes":changes,
              "directional_order_changes":direction_changes,"missing_contrast":missing,
              "rmse_margin_order":list(DIRECTIONS),"margin_definition":"Reference RMSE minus candidate RMSE. Headline averages give the directions equal weight.",
              "directional_margins":decisions,"primary_absolute_rmse":primary_scores,"change_signed_cosines":cosines}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n",encoding="utf8")
    print(f"{args.out}: structural differences={structural}, metrics outside tolerance={drift}, headline changes={len(changes)}")
    return 0 if matched else 1


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("historical","rebuilt","out"):
        parser.add_argument("--"+key,required=True,type=Path)
    parser.add_argument("--atol",type=float,default=1e-6)
    parser.add_argument("--rtol",type=float,default=1e-5)
    raise SystemExit(main(parser.parse_args()))
