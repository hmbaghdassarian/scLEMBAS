"""Apply a recorded dependency-only patch to a fixed CPA Git revision."""
from pathlib import Path
import subprocess
import sys

CPA_COMMIT = "fbd7c0250edc23eff003a10c99655579c53afd63"
source = Path(sys.argv[1]).resolve()
actual = subprocess.check_output(
    ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
).strip()
if actual != CPA_COMMIT:
    raise RuntimeError(f"Wrong CPA source revision: {actual}")

path = source / "pyproject.toml"
text = path.read_text()
changes = {
    'version = "0.8.8"': 'version = "0.8.8+blackwell.1"',
    'torch = { version = ">1.8.0,<=2.0.1" }': 'torch = "==2.7.1"',
    "numpy = '>=1.22.4,<1.24'": 'numpy = "==1.26.4"',
    'torchaudio = ">2.0.0,<=2.0.1"': 'torchaudio = "==2.7.1"',
}
for old, new in changes.items():
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected upstream metadata: {old}")
    text = text.replace(old, new)
path.write_text(text)
print(f"CPA {CPA_COMMIT}: patched dependency metadata only.")
