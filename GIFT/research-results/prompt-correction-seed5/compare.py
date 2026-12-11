"""Verify both seed-5 runs against their logs and compare saved test scores."""
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
repo = root.parent.parent
source = root / "source/GIFT"
sys.path.insert(0, str(source))
from comparison_protocol import load_task

datasets = {"bace":"BACE","hiv":"HIV","bbbp":"BBBP","tox21":"Tox21","esol":"ESOL","freesolv":"FreeSolv"}
regression = {"esol", "freesolv"}

def csv_rows(path, delimiter=","):
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))

def save_csv(name, rows):
    with (root/name).open("w",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def fields(text):
    return {k:float(v) for k,v in re.findall(r"'([^']+)':\s*([^,}\s]+)", text)}

def read_result(directory, ds, expected_prompts):
    cfg = json.loads((directory/"config.json").read_text())
    rows = csv_rows(directory/"result.csv")
    chunks = re.split(r"^label split:\s*(\d+)\s*$", (directory/"train.log").read_text(),flags=re.M)
    count = 12 if ds == "tox21" else 1
    assert len(rows) == count and len(chunks)==2*count+1, directory
    tasks=[]
    for i,row in enumerate(rows):
        log=chunks[2*i+2]
        assert int(chunks[2*i+1])==int(row["split"])==i
        assert row["runseed"]=="5" and row["epoch"]=="60" and row["dataset"]==ds
        assert cfg["training"]["runseed"]==5 and cfg["parsed_args_after_batch_adjustment"]["dataset"]==ds
        assert all(cfg["modules"][k] for k in ("use_ot_alignment","use_graph_expert","use_progressive_mask"))
        epochs = re.findall(r"^Epoch: (\d+)\nLoss: (\S+)",log,re.M)
        assert [int(e) for e,_ in epochs]==list(range(1,61)),(directory,i)
        masks = re.findall(r"^Epoch \[(\d+)/60\].*?: ([\d.]+)$",log,re.M)
        assert [(int(e),float(p)) for e,p in masks]==[(e,1.0) for e in range(1,61)]
        assert "Trainable parameters: 34789376" in log
        evaluations=[]
        for line in log.splitlines():
            if line.startswith("Epoch: "):
                epoch = int(line.split()[-1])
            if line.startswith("train: "):
                _,v,t=line.split("\t")
                evaluations.append((epoch,fields(v),fields(t)))
        assert [e for e,_,_ in evaluations]==cfg["training"]["eval_epochs"]==[19,39,59]
        valid_scores=[v["score"] for _,v,_ in evaluations]
        assert all(math.isfinite(m["score"]) for _,v,t in evaluations for m in (v,t))
        if ds in regression:
            assert cfg["training"]["regression_metric"]=="residual_std_ddof1"
            assert all(m["RMSE"]==m["score"] for _,v,t in evaluations for m in (v,t))
        best = valid_scores.index((min if ds in regression else max)(valid_scores))
        epoch,valid,test = evaluations[best]
        assert best==int(row["best_val_idx"])
        for key,report in [("valid_best",valid),("test_best",test)]:
            assert math.isclose(float(row[key]),report["score"],abs_tol=2e-14,rel_tol=0)
        manifest = load_task(directory/"splits"/ds/f"task_{i}_seed_5_shot_128.json")
        assert manifest["prompts"] == expected_prompts[str(i)] == [row["prompt"]]
        assert row["prompt"] in log
        tasks.append((manifest, dict(task=i, epoch=epoch, val=float(row["valid_best"]), test=float(row["test_best"]),
                                     nonfinite_losses=sum(not math.isfinite(float(loss)) for e,loss in epochs))))
    return tasks

def main():
    old_src=repo/"cache/gift_5datasets_seeds5-9/source/GIFT"
    prompt_file=Path("prompts/selected_prompt_downstream_task.json")
    old_prompts=json.loads((old_src/prompt_file).read_text())
    fixed_prompts=json.loads((source/prompt_file).read_text())
    assert sha256(source/prompt_file)==sha256(repo/prompt_file)
    hashes=json.loads((root/"source_sha256.json").read_text())
    for name,digest in hashes.items():
        assert sha256(source/name)==digest
        if name!=str(prompt_file):
            assert sha256(old_src/name)==digest
    observed=csv_rows(root/"tox21_loaded_prompts.tsv","\t")
    summary,comparisons,checks=[],[],{}
    for ds,label in datasets.items():
        new=root/ds
        assert (new/"exit_code").read_text().strip()=="0"
        old=Path(json.loads((new/"config.json").read_text())["baseline_config"]).parent
        old_results=read_result(old,ds,old_prompts[ds])
        new_results=read_result(new,ds,fixed_prompts[ds])
        checks[ds]=dict(baseline_result=str(old/"result.csv"),corrected_result=str(new/"result.csv"),
                        baseline_csv_sha256=sha256(old/"result.csv"),corrected_csv_sha256=sha256(new/"result.csv"),tasks=[])
        for (old_m,before),(new_m,after) in zip(old_results,new_results):
            i=after["task"]
            for key in old_m.keys() | new_m.keys():
                if key not in {"protocol_sha256","prompts"}:
                    assert old_m[key]==new_m[key],(ds,i,key)
            checks[ds]["tasks"].append(dict(task=i, ordered_split_rows_match=True,
                split_sizes={k:len(v) for k,v in new_m["splits"].items()},
                prompt_changed=old_m["prompts"]!=new_m["prompts"],before=before,after=after))
            if ds=="tox21":
                assert int(observed[i]["task"])==i and new_m["prompts"]==[observed[i]["loaded_prompt"]]
                comparisons.append(dict(task=i,assay=observed[i]["label_column"],
                    prompt_changed=old_m["prompts"]!=new_m["prompts"],before_selected_epoch=before["epoch"],
                    after_selected_epoch=after["epoch"],before_test_roc_auc=before["test"],
                    after_test_roc_auc=after["test"],delta=after["test"]-before["test"]))
        a,b=(mean(s["test"] for _,s in r) for r in (old_results,new_results))
        metric="残差样本标准差（ddof=1）" if ds in regression else ("12 项宏平均 ROC-AUC" if ds=="tox21" else "ROC-AUC")
        summary.append(dict(dataset=label,metric=metric,before_test=a,after_test=b,delta=b-a))
    save_csv("comparison.csv",summary)
    save_csv("tox21_task_comparison.csv",comparisons)
    (root/"verification.json").write_text(json.dumps(checks,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
    print("17 task pairs verified, with identical ordered samples and settings, 60 training epochs and three finite validation/test evaluations per task in each run.")
    for s in summary:
        print(s["dataset"],s["before_test"],s["after_test"],s["delta"])

if __name__=="__main__":
    main()
