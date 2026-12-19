"""Verify a cold graph build with the project's PyG loader and the raw CSVs.

Run from GIMLET-adapter with PYTHONPATH=. and DATA_ROOT set. Native processed
files are read only. When only CSVs are present, supply --reference to check the
array digests instead. --weights verifies the checkpoint index in a later step.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from bib_revision.tasks import DATA, ROOT, REG, SINGLE, ASSAYS

MAN = ROOT / 'manifests'


def file_sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load(p):
    return json.loads(p.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def graph_sha(g):
    # Frame names, shapes and dtypes before hashing individual array digests.
    # This digest does not depend on torch.save's serialization format.
    hashes = {}
    def tensor(name, a):
        a = a.detach().cpu().contiguous().numpy()
        hashes[name] = [str(a.dtype), list(a.shape), hashlib.sha256(a.tobytes()).hexdigest()]
    for name in ('x', 'edge_index', 'edge_attr', 'y'):
        tensor(name, getattr(g.data, name))
    for name, sl in sorted(g.slices.items()):
        tensor('slice.' + name, sl)
    hashes['smiles'] = hashlib.sha256(json.dumps(list(g.data.smiles)).encode()).hexdigest()
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def one(ds, v, tmp, reference):
    import numpy as np
    import pandas as pd
    from dataloaders import MoleculeDatasetSplitLabel as Dataset
    source = DATA / ds / 'raw' / v['raw']
    assert source.name == Dataset.names[ds][2] + '.csv'
    assert file_sha(source) == v['sha256']
    raw = tmp / ds / 'raw'
    raw.mkdir(parents=True)
    shutil.copyfile(source, raw / source.name)
    regenerated = Dataset(str(tmp), ds)
    assert len(regenerated) == v['processed']
    result = {'graphs': len(regenerated), 'nodes': int(regenerated.data.x.shape[0]),
              'directed_edges': int(regenerated.data.edge_index.shape[1]),
              'raw_sha256': v['sha256'], 'logical_sha256': graph_sha(regenerated),
              'new_container': file_sha(Path(regenerated.processed_paths[0]))}
    # Establish row and endpoint identity against the named CSV fields.
    frame = pd.read_csv(source)
    good = frame.drop(index=v['unprocessed_rows'])
    assert len(frame) == v['raw_rows'] and len(good) == len(regenerated)
    smi = 'mol' if ds == 'bace' else 'smiles'
    assert [x.strip() for x in good[smi]] == [x.strip() for x in regenerated.data.smiles]
    columns = list(ASSAYS) if ds == 'tox21' else [SINGLE[ds]]
    y = regenerated.data.y.numpy()
    assert np.array_equal(good[columns].to_numpy(dtype='float32'), y, equal_nan=True)
    result.update(label_cells=int(y.size), observed=int(np.isfinite(y).sum()),
                  missing=int(np.isnan(y).sum()), raw_order_and_labels=True)
    if reference:
        assert result['logical_sha256'] == reference['datasets'][ds]['logical_sha256'], ds
        result['matches_reference'] = True
    cache = DATA / ds / 'processed' / 'rich_data_ogb_encoding.pt'
    if cache.exists():
        original = Dataset(str(DATA), ds)
        assert len(original) == len(regenerated)
        assert graph_sha(original) == result['logical_sha256'], ds
        assert set(original.slices) == set(regenerated.slices)
        for name in ('x', 'edge_index', 'edge_attr', 'y'):
            a = getattr(original.data, name).numpy()
            b = getattr(regenerated.data, name).numpy()
            assert np.array_equal(a, b, equal_nan=True), (ds, name)
        assert list(original.data.smiles) == list(regenerated.data.smiles)
        for name in original.slices:
            assert np.array_equal(original.slices[name].numpy(), regenerated.slices[name].numpy()), name
        result['existing_container'] = file_sha(cache)
        result['matches_live_cache'] = True
        result['same_container_bytes'] = result['new_container'] == result['existing_container']
        runtime = load(MAN / 'runtime.json')['processed'][ds][cache.name]['sha256']
        result['cache_matches_recorded_hash'] = runtime == result['existing_container']
        if not reference:
            assert runtime == result['existing_container']
    else:
        assert reference, 'Supply a digest from the original runtime with --reference.'
    return result


def graphs(dest, reference):
    import torch
    torch.set_num_threads(1)
    from importlib.metadata import version
    start = time.monotonic()
    info = {'start': now(), 'versions': {p: version(p) for p in ('torch', 'torch-geometric', 'rdkit', 'ogb')},
            'script': file_sha(Path(__file__)), 'datasets': {}}
    reference = load(reference) if reference else None
    with tempfile.TemporaryDirectory(prefix='gift-graphs-') as d:
        for ds, data in load(MAN / 'data_versions.json').items():
            row = one(ds, data, Path(d), reference)
            info['datasets'][ds] = row
            print(ds, row['graphs'], row['logical_sha256'], flush=True)
    for k in ('graphs', 'nodes', 'directed_edges', 'label_cells', 'observed', 'missing'):
        info[k] = sum(row[k] for row in info['datasets'].values())
    assert info['graphs'] == 54280
    info.update(end=now(), seconds=time.monotonic() - start)
    dest.write_text(json.dumps(info, indent=2) + '\n')
    print('PASS', info['graphs'], 'graphs,', info['observed'], 'observed labels', flush=True)


def weights(dest):
    start = time.monotonic()
    info = {'start': now(), 'index_sha256': file_sha(MAN / 'checkpoints.csv')}
    with (MAN / 'checkpoints.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(set(r['id'] for r in rows)) and len(rows) >= 504
    for i, r in enumerate(rows, 1):
        path = Path(r['path'])
        assert path.stat().st_size == int(r['bytes']) and file_sha(path) == r['sha256'], r['id']
        if i % 100 == 0:
            print(i, len(rows), flush=True)
    info.update(files=len(rows), bytes=sum(int(r['bytes']) for r in rows),
                end=now(), seconds=time.monotonic() - start, verified=True)
    dest.write_text(json.dumps(info, indent=2) + '\n')
    print('PASS', info, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--weights', action='store_true')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.weights:
        weights(args.output)
    else:
        graphs(args.output, args.reference)
