"""Small FP32 reference check against original 13 + 01 implementations."""
import os,sys,ast,math
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['USE_TF']='0'
from infer import *
from torch import nn
sys.path.insert(0,str(next(Path('work/13').glob('*/code'))))
from circformer.v2 import CircFormerV2Backbone
from circformer.model import circular_pad_1d
from transformers import BertConfig
def defs(pat,select):
    path=next(Path('work/01').glob(pat));tree=ast.parse(path.read_text())
    tree.body=[d for d in tree.body if getattr(d,'name',None) in select]
    assert len(tree.body)==len(select)
    exec(compile(tree,str(path),'exec'),globals())
@torch.inference_mode()
def check():
    assert DEVICE=='cpu';torch.set_num_threads(4)
    defs('*/v54_g2_l2_same_backbone_circular_vs_linear_h4.py',['ModeAwarePureSeqH4Head'])
    defs('*/train_table3a_v2_unified.py',['LoRALinear','inject_lora_backbone'])
    m=M1(0)
    config=BertConfig.from_json_file('source/config.json')
    orig=CircFormerV2Backbone(pos_mode='linear_rope',config=config)
    orig.load_state_dict(checkpoint(next(R.glob('*/M1_Clean*.pt')))['backbone_state_dict'])
    inject_lora_backbone(orig,r=32,alpha=64.)
    for l in orig.bert.encoder.layer:
        l.intermediate.dense=LoRALinear(l.intermediate.dense,r=32,alpha=64.)
        l.output.dense=LoRALinear(l.output.dense,r=32,alpha=64.)
    model=nn.Module();model.backbone=orig;model.head=ModeAwarePureSeqH4Head()
    state=model.state_dict();state.update(checkpoint(next(R.glob('*/M1_all*fold0*.pt')))['trainable_state_dict'])
    model.load_state_dict(state,strict=True);model.eval()
    rows=json.load(open('work/dataset.json'))
    ids=[0,37,137,290,401,501,602]
    inp=[rows[i] for i in ids]
    x,n,t,b=data(inp)
    h=m.encoder(x,n);z=orig(x,n.tolist(),canonical=False,bsj_enabled=False)['hidden']
    off=np.load('work/labels.npz')['offset'];p=np.load('work/out0.npz')
    results={}
    for mode,other in [('wrap','CIRCULAR'),('open','LINEAR_OPEN')]:
        a=model.head(z,n.tolist(),other).sigmoid()[t<n[:,None]]
        q=m.head(h,n,mode).sigmoid()[t<n[:,None]]
        results[mode+'_fp32_max_prob_err']=float((q-a).abs().max())
        assert results[mode+'_fp32_max_prob_err']<0.0001
        if mode=='wrap':
            actual=torch.tensor(np.concatenate([p['raw'][off[i]:off[i+1]] for i in ids])).sigmoid()
            results['saved_bf16_mean_prob_error']=float((actual-a).abs().mean())
            results['saved_bf16_max_prob_error']=float((actual-a).abs().max())
    results['sample_indexes']=ids;print(results)
    json.dump(results,open('results/reference.json','w'),indent=2)
if __name__=='__main__':check()
