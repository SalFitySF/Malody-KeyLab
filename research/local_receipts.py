"""Load a locally supplied, ignored receipt map. Never print receipt values. Fails closed."""
import os, json, re
from pathlib import Path

def digest(key):
    value_file=os.environ.get('KEYLAB_RECEIPTS_FILE')
    if not value_file:
        raise RuntimeError('Set KEYLAB_RECEIPTS_FILE to a private local file; missing receipt: '+key)
    p=Path(value_file).expanduser()
    values=json.loads(p.read_text(encoding='utf-8'))
    v=values.get(key)
    if not isinstance(v,str) or not re.fullmatch('[a-fA-F0-9]{64}',v):
        raise RuntimeError('Missing/invalid reviewed private receipt: '+key)
    return v.lower()
