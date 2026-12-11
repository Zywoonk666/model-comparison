"""Prepare and verify the MoleculeNet CSVs and pinned Hugging Face snapshots used by GIFT."""
import argparse
import gzip
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

# SHA-256 of the raw CSV consumed by the dataset loader (after decompression).
DATASETS = {
    'bace': ('bace.csv', 'f3fb9ce90bada3e2bd6148b0df13f8f8145a357bf87df0dd5b391ede974fc737'),
    'esol': ('delaney-processed.csv', '8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189'),
    'tox21': ('tox21.csv.gz', '7d7e7facd853a63e79ddce4e9c3fcb7a0d83a1c300b603031c0f2c64fbe77761'),
    'bbbp': ('BBBP.csv', 'd07a38487aeac5cee5508413e468043ef3097451d2a112701c2d60be9ec6b662'),
    'freesolv': ('SAMPL.csv', 'ab5895d914ee87cb563bd7b9611e869527bba45bec6b014d34dc495a0f9dcb72'),
    'hiv': ('HIV.csv', '9ffa7fe57dc86c342627ee1d5255e937e2ab812393c73c4d16c697022f6e1d22'),
}


def write_complete(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
    Path(stream.name).replace(path)


def prepare_csv(root, dataset):
    name, digest = DATASETS[dataset]
    target = root / dataset / 'raw' / name.replace('.gz', '')
    if target.is_file():
        data = target.read_bytes()
    else:
        with urlopen('https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/' + name, timeout=120) as stream:
            data = stream.read()
        if name.endswith('.gz'):
            if hashlib.sha256(data).hexdigest() != '45d09792492ce049039dd24aa27b07fc79ce20c573187d4d90bcd178c0c0d360':
                raise ValueError('Checksum mismatch: ' + name)
            data = gzip.decompress(data)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Checksum mismatch: ' + str(target))
    if not target.is_file():
        write_complete(target, data)


def prepare_snapshot(repo, revision, files):
    for name, expected in files.items():
        path = Path(hf_hub_download(repo, name, revision=revision))
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError('Checksum mismatch: ' + str(path))
    # The offline GIFT loader resolves these model IDs through refs/main.
    ref = path.parents[2] / 'refs/main'
    if not ref.exists() or ref.read_text() != revision:
        write_complete(ref, revision.encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()
    for dataset in args.datasets:
        prepare_csv(args.data_root, dataset)
    prepare_snapshot('haitengzhao/gimlet', 'dda4130774cc2ed02daf8cf65383d55241a22b22',
                     {'config.json': '76d8a3c0fa4ffcdd93222aa989517ac2d3b99872612fc0585025e3972d95b001',
                      'generation_config.json': '7abe396b8c19215b2ea33c989332c8e6bd922b4715aaea9f92117ee4be98a969',
                      'pytorch_model.bin': 'd7e081be25379599645d22843caee9d717bdd2c762f7b604218278c61547ab68'})
    tokenizer = {
        'config.json': '530e25060e3a8d5f7b0fcf53bfea9f3601165161f3b1914676e98d97cf07bcf1',
        'spiece.model': 'd60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86',
        'tokenizer.json': 'd2acde0d8d71dd30a711834b07781b9c89feaac33fd332f60507699282740066',
        'tokenizer_config.json': 'd1e7146101aa96282057f374aa9c3b260fba2109e5990edb1775d6efc70ffa3c',
    }
    prepare_snapshot('t5-small', 'df1b051c49625cf57a3d0d8d3863ed4d13564fe4', tokenizer)


if __name__ == '__main__':
    main()
