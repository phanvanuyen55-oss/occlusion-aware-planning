"""Helpers shared by the original experiment adapters."""
import gzip
import hashlib
import json
from pathlib import Path


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def write(path,value): Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def gzrows(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream: yield json.loads(line)


def differences(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        return [x for k in set(a)|set(b) for x in differences(a.get(k),b.get(k),prefix+'.'+k)]
    if a==b:return []
    return [(prefix,a,b)]


class SnapshotFinder:
    """The distribution loads the packaged sources directly."""
    def __init__(self): self.records={}
    def find_spec(self,fullname,path=None,target=None): return None
