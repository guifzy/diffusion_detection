"""Package the local research evidence, then verify a clean local restoration."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
SNAP=Path('data/reports/method_freeze/candidate_snapshot.json')


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def main():
    os.umask(0o077)
    archive_dir=ROOT/SNAP.parent/'private_archives'
    archive_dir.mkdir(exist_ok=True)
    inventory=json.loads((ROOT/SNAP).read_text())['files']
    inventory[str(SNAP)]=digest(ROOT/SNAP)
    inventory['methodology/archive_candidate.py']=digest(Path(__file__))
    archive=archive_dir/(inventory[str(SNAP)]+'.tar.gz')
    with TemporaryDirectory(dir=archive_dir) as temporary:
        stage=Path(temporary)/'candidate.tar.gz'
        if not archive.exists():
            with tarfile.open(stage,'w:gz',compresslevel=3,dereference=True) as tar:
                for name,expected in sorted(inventory.items()):
                    path=ROOT/name
                    if (Path(name).is_absolute() or '..' in Path(name).parts
                            or not path.resolve().is_relative_to(ROOT) or digest(path)!=expected):
                        raise ValueError(f'Snapshot mismatch: {name}')
                    tar.add(path,arcname=name,recursive=False)
        source=archive if archive.exists() else stage
        restored=Path(temporary)/'restored'
        with tarfile.open(source) as tar:
            members=tar.getmembers()
            if (len(members)!=len(inventory) or {m.name for m in members}!=set(inventory)
                    or not all(m.isfile() for m in members)):
                raise ValueError('Unexpected archive inventory')
            tar.extractall(restored,filter='data')
        for name,expected in inventory.items():
            if digest(restored/name)!=expected:
                raise ValueError(f'Restored file differs: {name}')
        for packet,labels in [('regions_v3_20261115','anotacoes_regioes.json'),
                              ('profile_supplement_v1','anotacoes_perfil_v1.json')]:
            directory=Path('data/reviews')/packet
            result=restored/directory/'partial_review_result.json'
            expected=json.loads(result.read_text())
            subprocess.run([sys.executable,'-m','src.research.review','partial','--output',str(directory),
                            '--annotations',labels],cwd=restored,check=True,stdout=subprocess.DEVNULL,
                           env={**os.environ,'PYTHONPATH':str(restored)})
            if json.loads(result.read_text())!=expected:
                raise ValueError(f'Human review replay differs: {packet}')
        if source==stage:
            stage.rename(archive)
    print(f'{len(inventory)} files verified; both human reviews reproduced.\n{archive}\nSHA-256: {digest(archive)}')


if __name__=='__main__':
    main()
