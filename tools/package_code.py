"""Prepare a self-contained download of the four implementation directories."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
import subprocess

root = Path(__file__).resolve().parents[1]
sources = subprocess.check_output(
    ['git', 'ls-files', '-z', '--', 'data_pipeline', 'eval', 'model', 'train'],
    cwd=root, text=True,
).strip('\0').split('\0')
if not all(name for name in sources):
    raise RuntimeError("Stage the model, data pipeline, evaluation and training code first")
dest = root / 'docs' / 'data' / 'source.zip'
with ZipFile(dest, 'w', compression=ZIP_DEFLATED, compresslevel=9) as out:
    for name in sources:
        p = root / name
        if p.is_symlink() or p.stat().st_size > 1_000_000:
            raise ValueError(name)
        out.write(p, 'RoboLumine/' + name)
print(len(sources), 'source files packaged')
