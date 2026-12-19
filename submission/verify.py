"""Check supplied weights, metrics and optional new runs using SHA-256, without loading model objects."""
from pathlib import Path
from hashlib import sha256
import sys,json
root=Path(__file__).resolve().parent
records=root/'paper'/'analysis'/'records'
manifest=json.loads((records/'verification.json').read_text())
def check(path, expected):
    actual=sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f'Content mismatch in {path}, got {actual}')
new='--rerun' in sys.argv
for name, record in manifest['results'].items():
    check(records/name,record['reference_sha256'])
    if new:
        check(root/'rerun'/name,record['reference_sha256'])
for name, record in manifest['checkpoints'].items():
    check(root/name,record['reference_sha256'])
    if new:
        check(root/'rerun'/name,record['reference_sha256'])
if new:
    for name,h in manifest['verified_input_sha256'].items():
        folder='sequence-inputs' if 'hourly' in name else 'raw/noaa_study'
        check(root/'data'/folder/name,h)
print('Verified 6 result files and 24 model checkpoints.' + (' Also matched new results, new checkpoints and 12 input files.' if new else ''))
