"""Inference only. Unmerged M1 LoRA, variable-length batches, Torch SDPA."""
import sys,time,json,hashlib,os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
DEVICE=os.environ.get('DEVICE','cuda:0')
R=Path('source/updates')
def checkpoint(p):
    return torch.load(p,map_location='cpu',weights_only=True,mmap=True)
class M1:
    def __init__(self,fold):
        parent=next(R.glob('*/M1_Clean_15k_backbone_inference.pt'))
        c=checkpoint(next(R.glob(f'*/M1_all_lora32_cos12_seed42_fold{fold}_trainable.pt')))
        assert c['base_model_sha256']=='230f83c47d8454ac83a3152d381a75d9ee7c2c478daca8271443e95b98873742'
        assert c['configuration']['outer_fold']==fold and c['configuration']['spec']['rank']==32
        w=checkpoint(parent)['backbone_state_dict']
        self.w={**w,**c['trainable_state_dict']}
        assert len(self.w)==363
        self.w={k:v.to(DEVICE) for k,v in self.w.items()}
        self.fp=torch.bfloat16 if 'cuda' in DEVICE else torch.float32
        self.config=json.load(open('source/config.json'))
        assert self.config['hidden_act']=='gelu' and self.config['layer_norm_eps']==1e-12
    def encoder(self,ids,n):
        B,T=ids.shape;w=self.w
        def ln(x,k):
            return F.layer_norm(x.float(),(768,),w[k+'.weight'],w[k+'.bias'],1e-12).to(x.dtype)
        def proj(x,k):
            if getattr(self,'frozen',False):return F.linear(x,w[k+'.weight'],w[k+'.bias'])
            l='backbone.'+k
            return F.linear(x,w[k+'.weight'],w[k+'.bias'])+2*F.linear(F.linear(x,w[l+'.lora_A']),w[l+'.lora_B'])
        t=torch.arange(T,device=DEVICE)
        mask=t[None,None,None,:]<n[:,None,None,None]
        phase=(t.float()[:,None]*(1/(10000.**(torch.arange(32,device=DEVICE).float()/32)))).repeat(1,2)
        cs=phase.cos()[None,None];sn=phase.sin()[None,None]
        def rope(x):
            a,b=x.float().chunk(2,-1)
            return (x.float()*cs+torch.cat([-b,a],-1)*sn).to(x.dtype)
        h=ln(w['bert.embeddings.word_embeddings.weight'][ids]+w['bert.embeddings.token_type_embeddings.weight'][0],'bert.embeddings.LayerNorm')
        with torch.autocast('cuda',dtype=self.fp,enabled=self.fp==torch.bfloat16):
            for j in range(12):
                r=f'bert.encoder.layer.{j}.'
                q,k,v=[proj(h,r+'attention.self.'+x).view(B,T,12,64).transpose(1,2) for x in ['query','key','value']]
                ctx=F.scaled_dot_product_attention(rope(q),rope(k),v,attn_mask=mask).transpose(1,2).reshape_as(h)
                h=ln(h+proj(ctx,r+'attention.output.dense'),r+'attention.output.LayerNorm')
                h=ln(h+proj(F.gelu(proj(h,r+'intermediate.dense')),r+'output.dense'),r+'output.LayerNorm')
        return h.float()
    def head(self,h,n,mode):
        B,T,D=h.shape;w=self.w
        b=torch.arange(B,device=DEVICE)[:,None]
        for i,d in enumerate([1,3,9]):
            pos=torch.arange(-d,T+d,device=DEVICE)[None,:]
            left=pos<0;right=pos>=n[:,None];outside=left|right
            if mode=='swap':
                other=(b+1)%B
                row=torch.where(outside,other,b)
                idx=torch.where(left,pos+n[other],torch.where(right,pos-n[:,None],pos))%n[row]
            else:row=b;idx=pos%n[:,None]
            z=h[row,idx]
            if mode=='open':z=z.masked_fill(outside[:,:,None],0)
            def args(key):return w[f'head.{key}.{i}.weight'],w[f'head.{key}.{i}.bias']
            z=F.conv1d(z.transpose(1,2),*args('dw'),dilation=d,groups=D)
            z=F.conv1d(F.gelu(z),*args('pw')).transpose(1,2)
            h=F.layer_norm(h+0.1*z,(D,),*args('norms'))
        return F.linear(h,w['head.out_proj.weight'],w['head.out_proj.bias'])
def batches(rows):
    start=0
    while start<len(rows):
        end=start+1
        while end<len(rows) and end-start<8 and (end-start+1)*rows[end]['length']<=6144:end+=1
        if end==len(rows)-1:end+=1
        assert end-start>=2
        yield rows[start:end]
        start=end
def data(batch):
    n=torch.tensor([r['length'] for r in batch],device=DEVICE)
    x=torch.tensor([[{'A':5,'U':6,'C':7,'G':8}.get(a,9) for a in r['x']]+[3]*(batch[-1]['length']-r['length']) for r in batch],device=DEVICE)
    t=torch.arange(x.shape[1],device=DEVICE)[None,:]
    idx=torch.arange(len(batch),device=DEVICE)[:,None]
    return x,n,t,idx
@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    if 'cuda' in DEVICE:torch.cuda.set_per_process_memory_fraction(0.035);print(torch.cuda.get_device_name())
    rows=json.load(open('work/dataset.json'));stats=[]
    for f in range(5):
        cohort=[r for r in rows if r['fold']==f]
        target=Path(f'work/out{f}.npz')
        if target.exists():continue
        m=M1(f);t0=time.monotonic();pred={k:[] for k in ['raw','half','open','swap']};donors=[]
        for j,batch in enumerate(batches(cohort)):
            x,n,t,b=data(batch)
            h=m.encoder(x,n)
            p=m.head(h,n,'wrap')
            take=t<n[:,None];boundary=(t<13)|(t>=n[:,None]-13)
            pred['raw'].append(p[take].cpu().numpy())
            for mode in ['open','swap']:
                q=m.head(h,n,mode)
                assert (p-q)[take&~boundary].abs().max().item()==0
                pred[mode].append(q[take&boundary].cpu().numpy())
            sh=n[:,None]//2
            z=m.encoder(x[b,(t+sh)%n[:,None]],n)
            pred['half'].append(m.head(z,n,'wrap')[b,(t-sh)%n[:,None]][take].cpu().numpy())
            donors.extend([v['id'] for v in batch[1:]+batch[:1]])
            if j%50==0:print('fold',f,'batch',j,'s',round(time.monotonic()-t0,2),flush=True)
        pred={k:np.concatenate(v) for k,v in pred.items()}
        assert all(np.isfinite(v).all() for v in pred.values())
        stats.append(dict(fold=f,seconds=time.monotonic()-t0,n=len(cohort),peak_bytes=torch.cuda.max_memory_allocated() if 'cuda' in DEVICE else 0))
        print(stats[-1],flush=True)
        np.savez('work/write.npz',ids=[r['id'] for r in cohort],donors=donors,**pred)
        Path('work/write.npz').replace(target)
        del m,pred
    if stats:json.dump(stats,open('results/run.json','w'),indent=2)
if __name__=='__main__':run()
