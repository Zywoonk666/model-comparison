"""Write reproducible skill execution records for completed local analyses."""
import json
import platform
import sys
from datetime import datetime,timezone
from pathlib import Path
import numpy
import pandas
import torch
from ..tasks import ROOT

def write_yaml(path,fields):
    # Inline JSON values are valid YAML and deterministic for the local validator.
    path.write_text(''.join(f'{key}: {json.dumps(value,ensure_ascii=False)}\n' for key,value in fields.items()))
def main(stage):
    if stage not in ('historical','formal'):raise ValueError(stage)
    final=stage=='formal'
    dest=ROOT/'analysis'
    original='../results/historical/audit.json'
    outputs=(['tables/main.csv','tables/contrasts.csv','../results/reproduction/final-verification.json']
             if final else [original,'../results/historical/standard-archive-crosscheck.log'])
    inputs=(['../manifests/runs.csv','../manifests/counts.csv','../results/formal/freesolv_B_s101_r5_n128_t7_correct/test-correct.csv.gz']
            if final else ['../../GIFT-BiB-Standard-LaTeX.zip','../../research-results/five-seed-study-archive.zip'])
    sources=['tables.py','check_saved.py','delivery.py'] if final else ['history.py','standard_tables.py']
    logs=['../results/logs/reconstruction.log','../results/logs/final-tex.log'] if final else ['../results/historical/standard-check.log','../results/historical/standard-archive-crosscheck.log']
    for ref in inputs+outputs+sources+logs:
        assert (dest/ref).is_file(), ref
    now=datetime.now(timezone.utc).isoformat()
    record=dict(contract_version='1.0',execution_status='EXECUTED_LOCAL',
                sample_unit='Paired runs on a scaffold split and support seed' if final else 'Archived task fit at a validation-selected epoch',
                input_files=inputs,analysis_source=sources,
                software_version=f'Python {platform.python_version()}, NumPy {numpy.__version__}, pandas {pandas.__version__}, PyTorch {torch.__version__}',
                environment_notes=['Local workstation; base checkpoint and tokenizer digests in ../manifests/assets.json'],
                random_seed=20261212 if final else None,execution_log=logs,output_files=outputs,
                assumptions_checked=['Within-split scaffold disjointness, paired support IDs, raw molecular prediction reconstruction'] if final else
                        ['Validation selects historical epoch; displayed scores and differences rounded independently'],
                deviations_from_plan=['Equivalent graph preprocessing implementation with full graph-by-graph verification'] if final else [],
                executed_on=now)
    write_yaml(dest/f'execution-{stage}.yaml',record)
    for skill,files in [('sci-skills-statistical-reporting',outputs),('sci-skills-manuscript-writing',['../paper/main.tex','../paper/main.pdf'])]:
        for f in files:assert (dest/f).is_file(), f
        contract=dict(contract_version='1.0',expert_skill=skill,project_id=None,paper_family=None,stage_id=None,task_id=None,
                      task_status='COMPLETE' if final else 'PARTIAL',inputs_reviewed=inputs+sources,outputs=files,
                      evidence_status=['EXECUTED_LOCAL'],assumptions=record['assumptions_checked'],
                      author_input_needed=['Verify author names, affiliations, funding, conflicts, AI disclosure and repository access before submission'],
                      manual_actions=[],quality_checks=logs,conflicts=[],conflict_resolution_status='NOT_REQUIRED',
                      merge_permission='orchestrator_only',recommended_next_action='Author verification of the final submission metadata' if final else
                      'Complete the prespecified paired training and statistical reconstruction',
                      stage_acceptance_recommendation='PASS_CANDIDATE' if final else 'NOT_ASSESSED')
        write_yaml(dest/f'{skill}-{stage}.yaml',contract)
if __name__=='__main__':main(sys.argv[1])
