"""Compare Tox21 manifest labels to the public raw assay columns and list prompt topics."""
import argparse
import csv
import gzip
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from comparison_protocol import load_task

# Topics read from selected_prompt_downstream_task.json. ER/AR wording does not
# always distinguish the LBD subtype, so compare the receptor family there.
PROMPT_TOPICS = ["ER", "ER", "Aromatase", "AhR", "AR", "AR", "PPAR-gamma",
                 "ARE", "HSE", "ATAD5", "MMP", "p53"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_gz', type=Path)
    parser.add_argument('--protocol-dir', nargs='+', type=Path, default=[ROOT/'cache/graph2token_protocol'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[6])
    args = parser.parse_args()
    if len(args.seeds)!=len(set(args.seeds)):
        parser.error('Specify each seed once')
    with gzip.open(args.raw_gz, 'rt') as raw:
        reader = csv.DictReader(raw)
        assays = reader.fieldnames[:12]
        raw_rows = list(reader)
    out = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
    out.writerow(['task','assay','prompt_topic','family_match','matched_records','prompt_text','seeds'])
    for i, assay in enumerate(assays):
        n, prompts = 0, set()
        for seed in args.seeds:
            name = f'task_{i}_seed_{seed}_shot_128.json'
            matches = [d/'tox21'/name for d in args.protocol_dir if (d/'tox21'/name).is_file()]
            if len(matches)!=1:
                raise ValueError(f'Expected one source for {name}, found {matches}')
            manifest = load_task(matches[0])
            if (manifest['dataset'],manifest['task'],manifest['settings']['runseed'])!=('tox21',i,seed):
                raise ValueError('Unexpected task or seed in '+name)
            prompts.add(manifest['prompts'][0])
            for rows in manifest['splits'].values():
                for row in rows:
                    raw_row = raw_rows[row['id']]
                    label = float(raw_row[assay]) if raw_row[assay] else None
                    if row['smiles'] != raw_row['smiles'] or row['label'] != label:
                        raise ValueError((seed, i, assay, row['id']))
                    n += 1
        if len(prompts)!=1:
            raise ValueError(f'Task {i}: prompts differ between seeds')
        topic = PROMPT_TOPICS[i]
        family = assay.split('-', 1)[1].replace('-LBD', '')
        out.writerow([i, assay, topic, family == topic, n, prompts.pop(), ','.join(map(str,args.seeds))])


if __name__ == '__main__':
    main()
