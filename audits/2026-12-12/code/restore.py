"""Download only needed files and verify the pinned ModelScope SHA-256 hashes."""
from pathlib import Path
import hashlib,json,subprocess,tarfile
root=Path('source')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
assert sha(root/'config.json')=='c5e74a47eae3ca642cf761a819a442dac67aa3c4a70577027f7b6571f6013a35'
assert Path('work').is_dir()
for f in json.load(open(root/'tree.json'))['Data']['Files']:
    name=f['Name']
    if not name.startswith(('01_','02_','05_','13_','M1_Clean_15k','M1_all_lora32_cos12_')):continue
    p=root/f['Path'];p.parent.mkdir(parents=True,exist_ok=True)
    if not p.is_file():
        url='https://modelscope.cn/datasets/xinshixiaojie/cirRNA/resolve/master/'+f['Path']
        tmp=p.with_suffix('.tmp')
        subprocess.run(['curl','--retry','3','-fsSL',url,'-o',str(tmp)],check=True)
        if sha(tmp)!=f['Sha256']:raise ValueError(f'Hash mismatch: {name}')
        tmp.replace(p)
    if sha(p)!=f['Sha256']:raise ValueError(f'Hash mismatch: {name}')
    print('verified',p)
    if name.endswith('.tar.gz'):
        dest=Path('work')/name[:2]
        ok=dest/'.verified'
        if ok.exists() and ok.read_text()==f['Sha256']:continue
        dest.mkdir(mode=0o700, exist_ok=True)
        with tarfile.open(p) as t:
            for m in t:
                if not m.isfile():continue
                if name.startswith('02_') and not (
                    m.name in {'phase1-gate/ring_hosts.tsv'} or
                    m.name.endswith('ribocirc2_sequence_evidence/records.parquet') or
                    ('/runs/' in m.name and 't3a_bg2_e5' in m.name and m.name.endswith('.npz'))
                ):continue
                if not (dest/m.name).resolve().is_relative_to(dest.resolve()):raise ValueError(m.name)
                target=dest/m.name;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(t.extractfile(m).read())
        ok.write_text(f["Sha256"])
