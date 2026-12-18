"""Build release archives containing saved expert outputs, without model checkpoints."""
from pathlib import Path
import argparse
import hashlib
import json
import tarfile

PROJECT = Path(__file__).resolve().parents[1]
EXPERTS = ['banglabert','indicbertv2','xlmr','mbert']


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def build(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {'format_version':1,'release_tag':'expert-outputs-v1',
        'repository':'fahimhossainhasib/PJCE','contents':'Frozen expert logits, mean-pooled hidden vectors and aligned row metadata; no Transformer checkpoints.', 'archives':[]}
    for dataset in ['sentnob','BSC']:
        for seed in [1,42,2026]:
            records=[]
            for expert in EXPERTS:
                for fold in [0,1,2]:
                    folder=root/'Outputs/experts'/dataset/str(seed)/expert/f'fold{fold}'/'exports'
                    for partition in ['oof','dev','test']:
                        for suffix in ['logits.npy','mean.npy','rows.csv']:
                            path=folder/f'{partition}_{suffix}'
                            if not path.is_file():raise FileNotFoundError(path)
                            records.append({'path':path.relative_to(root).as_posix(),'bytes':path.stat().st_size,'sha256':sha256(path)})
            name=f'expert-outputs-{dataset}-seed{seed}.tar.gz'
            target=destination/name
            if target.exists():
                raise FileExistsError(f'Existing archive: {target}')
            with tarfile.open(target,'w:gz',compresslevel=1) as archive:
                for record in records:
                    archive.add(root/record['path'],arcname=record['path'],recursive=False)
            entry={'dataset':dataset,'seed':seed,'name':name,'bytes':target.stat().st_size,'sha256':sha256(target),'files':records}
            assert entry['bytes'] < 2 * 1024**3
            manifest['archives'].append(entry)
            (destination/'expert_outputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
            print('PACKAGED',name,entry['bytes'],'bytes',len(records),'files',flush=True)
    (PROJECT/'configs/expert_outputs.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,default=PROJECT)
    parser.add_argument('--destination',type=Path,default=PROJECT/'Outputs/release_assets')
    args=parser.parse_args()
    build(args.source_root,args.destination)
