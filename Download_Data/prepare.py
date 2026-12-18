"""Download saved expert outputs and assemble inputs for every downstream experiment."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
import urllib.request

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'src'))


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda:source.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def download(url, destination, expected):
    """Resume interrupted downloads and require the published hash before use."""
    destination=Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        if destination.stat().st_size!=expected['bytes'] or sha256(destination)!=expected['sha256']:
            raise ValueError(f'Cached archive differs from the manifest: {destination}')
        return destination
    partial=destination.with_suffix(destination.suffix+'.part')
    offset=partial.stat().st_size if partial.exists() else 0
    if offset>expected['bytes']:
        raise ValueError(f'Oversized partial download: {partial}')
    if offset!=expected['bytes']:
        headers={'User-Agent':'PJCE-data-downloader'}
        if offset:headers['Range']=f'bytes={offset}-'
        request=urllib.request.Request(url,headers=headers)
        with urllib.request.urlopen(request,timeout=120) as response:
            resumed=offset and response.status==206
            with partial.open('ab' if resumed else 'wb') as target:
                shutil.copyfileobj(response,target,length=1024*1024)
    if partial.stat().st_size!=expected['bytes'] or sha256(partial)!=expected['sha256']:
        raise ValueError(f'Download failed its size/hash check: {partial}')
    partial.replace(destination)
    return destination


def validate_path(root, name):
    relative=PurePosixPath(name)
    if relative.is_absolute() or '..' in relative.parts or not name.startswith('Outputs/experts/'):
        raise ValueError(f'Unexpected package path: {name}')
    destination=Path(root).joinpath(*relative.parts)
    if not destination.resolve().is_relative_to((Path(root)/'Outputs/experts').resolve()):
        raise ValueError(f'Package path escapes the expert-output directory: {name}')
    return destination


def install_archive(root, archive_path, entry):
    """Accept only regular, manifest-listed files and never replace different data."""
    root=Path(root)
    expected={record['path']:record for record in entry['files']}
    if len(expected)!=len(entry['files']):raise ValueError('Duplicate manifest path')
    temporary_root=root/'Temporary'
    temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='data_install_',dir=temporary_root) as temporary:
        staging=Path(temporary)
        with tarfile.open(archive_path,'r:gz') as archive:
            members=archive.getmembers()
            if len(members)!=len(expected) or {member.name for member in members}!=set(expected):
                raise ValueError('Archive contents differ from the manifest')
            for member in members:
                validate_path(root,member.name)
                record=expected[member.name]
                if not member.isfile() or member.size!=record['bytes']:
                    raise ValueError(f'Unexpected member type or size: {member.name}')
                path=staging.joinpath(*PurePosixPath(member.name).parts)
                path.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(member) as source,path.open('wb') as target:
                    shutil.copyfileobj(source,target,length=1024*1024)
                if sha256(path)!=record['sha256']:raise ValueError(f'File hash mismatch: {member.name}')
        # Validate every existing destination before installing any member.
        for name,record in expected.items():
            destination=validate_path(root,name)
            if destination.exists() and sha256(destination)!=record['sha256']:
                raise FileExistsError(f'Different expert outputs already exist: {destination}. Use a clean checkout for this route.')
        for name in expected:
            destination=validate_path(root,name)
            destination.parent.mkdir(parents=True,exist_ok=True)
            if not destination.exists():shutil.move(str(staging/name),destination)
    # Completion records identify downloaded outputs; model archives are not required.
    folders={validate_path(root,name).parent.parent for name in expected}
    for folder in folders:
        marker=folder/'complete.json'
        if not marker.exists():
            records=[record for name,record in expected.items() if validate_path(root,name).parent==folder/'exports']
            marker.write_text(json.dumps({'complete':True,'origin':'published_expert_outputs',
                'package':entry['name'],'output_hashes':{Path(record['path']).name:record['sha256'] for record in records}},indent=2)+'\n')


def check_files(root, entries):
    checked=0
    for entry in entries:
        for record in entry['files']:
            path=validate_path(root,record['path'])
            if not path.is_file() or path.stat().st_size!=record['bytes'] or sha256(path)!=record['sha256']:
                raise ValueError(f'Missing or changed expert output: {path}')
            checked+=1
    return checked


def prepare(root,manifest,archive_dir=None,check_only=False):
    root=Path(root)
    entries=manifest['archives']
    if manifest['format_version']!=1:raise ValueError('Unsupported data format')
    if not check_only:
        cache=root/'Outputs/downloads'
        for index,entry in enumerate(entries,1):
            if archive_dir is not None:
                archive=Path(archive_dir)/entry['name']
                if archive.stat().st_size!=entry['bytes'] or sha256(archive)!=entry['sha256']:
                    raise ValueError(f'Archive failed its size/hash check: {archive}')
            else:
                url=f"https://github.com/{manifest['repository']}/releases/download/{manifest['release_tag']}/{entry['name']}"
                print(f"Downloading {index}/{len(entries)}: {entry['name']}",flush=True)
                archive=download(url,cache/entry['name'],entry)
            install_archive(root,archive,entry)
            print('Installed',entry['dataset'],entry['seed'],flush=True)
    checked=check_files(root,entries)
    from pjce_thesis.experts.assemble import assemble
    for entry in entries:
        assemble(root,root/'Outputs',entry['dataset'],entry['seed'])
    note={'origin':'published_expert_outputs','release_tag':manifest['release_tag'],'files_checked':checked,
        'datasets':sorted({entry['dataset'] for entry in entries}),'expert_training_seeds':sorted({entry['seed'] for entry in entries})}
    (root/'Outputs/data_source.json').write_text(json.dumps(note,indent=2)+'\n')
    print(f'Ready: {checked} expert-output files checked; ensemble inputs and reference features assembled.',flush=True)
    return note


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir',type=Path,help='Use already downloaded release archives.')
    parser.add_argument('--check',action='store_true',help='Check installed files and rebuild reference-cache links.')
    args=parser.parse_args()
    manifest=json.loads((PROJECT/'configs/expert_outputs.json').read_text())
    prepare(PROJECT,manifest,args.archive_dir,args.check)
