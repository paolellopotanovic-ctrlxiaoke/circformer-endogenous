"""Rebuild the identity-coordinate cohort from author annotations and published OOF splits."""
import csv,json,ast,re,hashlib
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np

def read(what):
    return csv.DictReader(open(next(Path('work/05').rglob(what+'_Annotation-guided.txt'))),delimiter='\t')
def canonical(s):
    i,j,k,n=0,1,0,len(s)
    ss=s+s
    while i<n and j<n and k<n:
        a,b=ss[i+k],ss[j+k]
        if a==b:k+=1
        elif a>b:i=max(i+k+1,j+1);k=0
        else:j=max(j+k+1,i+1);k=0
    a=min(i,j)
    return ss[a:a+n]
def prepare():
    P=next(Path('work/13').glob('VERIFIED_ROUND2_PACK'))
    tracks=ast.literal_eval(re.search(r'TOP30_RBPS = (\[[^\]]*\])',next(Path('work/01').glob('*/v4_1_h4*.py')).read_text())[1])
    assert len(set(tracks))==30
    splits=[json.load(open(P/f'confirmation/all_lora32_cos12/fold{i}/split.json')) for i in range(5)]
    ids={s:i for i in range(5) for s in splits[i]['development_ids']}
    assert len(ids)==sum(len(x['development_ids']) for x in splits)==4410
    rows={r['riboCIRC_ID']:r for r in read('basic_info') if r['riboCIRC_ID'] in ids}
    assert len(rows)==4410
    m=json.load(open(P/'throughput_manifest.json'))
    assert all(len(rows[s]['exon_sequence'])==n for s,n in zip(m['sample_ids'],m['lengths']))
    rbp=defaultdict(list); mod=defaultdict(set)
    for r in read('RBP'):
        s=r['riboCIRC_name']
        if s not in ids:continue
        a,b=map(int,r['cluster'].split(':')[-1].split('-'))
        t=sorted({tracks.index(x.strip())+1 for x in r['RBP_name'].split(';') if x.strip() in tracks})
        if t:rbp[s].append((a-1,b,t))
    for r in read('m6A'):
        s=r['riboCIRC_ID']
        if s in ids:mod[s].update(int(x)-1 for x in r['m6A_sites_relative'].split(',') if x.isdigit())
    seqs={s:r['exon_sequence'].upper().replace('T','U') for s,r in rows.items()}
    keys={s:hashlib.sha256(canonical(seq).encode()).hexdigest() for s,seq in seqs.items()}
    hosts={s:re.match(r'^[a-z]+_ribocirc(.+)_\d+$',s)[1].upper() for s in ids}
    for f,sp in enumerate(splits):
        assert set(sp['development_genes'])=={hosts[s] for s in sp['development_ids']}
        assert set(sp['training_ids'])=={s for s in ids if ids[s] not in (f,(f+1)%5)}
    groups=defaultdict(set)
    for s in keys:groups[keys[s]].add(ids[s])
    conflicts={k for k,v in groups.items() if len(v)>1}
    accepted=[]; stats=Counter(); seen=set(); records=[]; ys=[];drs=[]
    for s in sorted(ids,key=lambda s:(ids[s],len(seqs[s]),s)):
        x=seqs[s];L=len(x);r=rows[s]
        reason='include'
        if r['circRNA_sequence'].upper().replace('T','U')!=x:reason='projection'
        elif keys[s] in conflicts:reason='cross_fold'
        elif keys[s] in seen:reason='repeat'
        stats[reason]+=1
        records.append(dict(id=s,host=hosts[s],length=L,fold=ids[s],key=keys[s],reason=reason))
        if reason!='include':continue
        seen.add(keys[s]); y=np.zeros((L,31),np.uint8)
        for a,b,t in rbp[s]:
            assert 0<=a<b<=L
            y[a:b,t]=1
        for i in mod[s]:
            assert 0<=i<L and x[i]=='A'
            y[i,0]=1
        dr=np.zeros(L,bool)
        for t in re.finditer('(?=[AGU][AG]AC[ACU])',x+x[:4]):dr[(t.start()+2)%L]=True
        assert rbp[s] or mod[s]
        accepted.append(dict(**records[-1],x=x,r=bool(rbp[s]),m=bool(mod[s]),clusters=rbp[s]))
        ys.append(y);drs.append(dr)
    assert len(set(r['key'] for r in accepted))==len(accepted)
    with open('results/cohort.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n');w.writeheader();w.writerows(records)
    json.dump(accepted,open('work/dataset.json','w'))
    np.savez('work/labels.npz',y=np.concatenate(ys),dr=np.concatenate(drs),offset=np.r_[0,np.cumsum(list(map(len,ys)))])
    counts=dict(screen=stats,tracks=tracks,cross_groups=len(conflicts),hosts=len({a['host'] for a in accepted}),bases=sum(map(len,ys)),rbp=sum(a['r'] for a in accepted),mod=sum(a['m'] for a in accepted),rbp_bases=sum(a['length'] for a in accepted if a['r']),n_folds=Counter(a['fold'] for a in accepted))
    print(counts);json.dump(counts,open('results/manifest.json','w'),indent=2)
if __name__=='__main__':prepare()
