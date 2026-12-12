import numpy as np
from common import load,write
from concurrent.futures import ThreadPoolExecutor
from scipy.special import expit
def auc_ap(y,z):
    i=np.argsort(-z,kind='quicksort')
    a=z[i];truth=y[i]
    p=np.cumsum(truth,dtype=np.int32)
    same=a[1:]==a[:-1]
    last=np.r_[np.nonzero(~same)[0],len(y)-1]
    tp=p[last]
    fp=last+1-tp
    rising=np.diff(tp,prepend=0)
    ap=(rising*(tp/(last+1))).sum()/tp[-1]
    auc=1-(rising*(fp+np.r_[0,fp[:-1]])).sum()/(2.*tp[-1]*fp[-1])
    return [auc,ap]
def score():
    rows,y,off,dr,p,rid,t,n,edge=load()
    rmask=np.array([r['r'] for r in rows])[rid]
    mmask=np.array([r['m'] for r in rows])[rid]&dr
    near=np.minimum(t,n[rid]-t)<=100
    print('mask',rmask.sum(),mmask.sum(),y[mmask,0].sum(),flush=True)
    a=p['raw']; g=a[:,1:].mean(1)
    def pred(i,k):
        if k=='mean30':return g
        if k=='others29':return (30*g-a[:,i])/29
        if k=='avg2':return (expit(a[:,i])+expit(p['half'][:,i]))/2
        return p[k][:,i]
    report={}
    with ThreadPoolExecutor(5) as ex:
        for name,mask in [('edge13',edge),('all',np.ones_like(edge)),('near100',near)]:
            res={}
            for c,keep in [('RBP',rmask&mask),('DRACH',mmask&mask)]:
                tracks=list(range(1,31)) if c=='RBP' else [0]
                result={};res[c]=dict(n=keep.sum(),pos=y[keep][:,tracks].sum(0).tolist(),arms=result)
                for arm in ['raw','half','avg2']+(['open','swap'] if name!='all' else [])+(['mean30','others29'] if c=='RBP' else []):
                    z=np.array(list(ex.map(lambda i:auc_ap(y[keep,i],pred(i,arm)[keep]),tracks)))
                    result[arm]=dict(auc=z[:,0].mean(),ap=z[:,1].mean(),by_track=z.tolist())
                    print(name,c,arm,z.mean(0),flush=True)
            report[name]=res
            write(report,'pooled')
    for name,other in [('half',p['half']),('open',p['open']),('swap',p['swap'])]:
        for key,v in [('edge',edge),('interior',~edge)]:
            print('mae',name,key,np.mean(np.abs(expit(a[v,1:])-expit(other[v,1:]))))
if __name__=='__main__':score()
