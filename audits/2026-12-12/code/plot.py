import json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
def load(k):return json.load(open('results/'+k+'.json'))
fig=plt.figure(figsize=(13.4,5.2),facecolor='#FCFCFA')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
ink='#162F40';slate='#617582';teal='#008779';ochre='#AE531F'
fig.text(.046,.924,'What does the RBP score actually measure?',weight='bold',fontsize=19,color=ink)
fig.text(.046,.858,'CircFormer M1  /  Human H4 subset  /  Five historical host folds',fontsize=10,color=slate)
def axis(box,marks,title):
    ax=fig.add_axes(box);ax.patch.set_alpha(0)
    for spine in ax.spines.values():spine.set_visible(False)
    ax.tick_params(length=0,pad=7,labelcolor=ink)
    ax.set_xticks(marks);ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'));ax.grid(axis='x',color='#DBE3E6',lw=.8)
    ax.set_title(title,loc="left",pad=34,weight='bold',fontsize=12,color=ink)
    return ax
ax=axis([.17,.24,.274,.45],[.50,.55,.60,.65,.70],'A    RBP30 AUROC')
de=load('decomposition')['all']['macro'];full=load('within')['full_RBP']['scores']['raw']
pooled=load('pooled')['all']['RBP']['arms']['raw']['auc'];dist=load('position')['full']['scores']['distance_only']['mean']
for k,(lab,v,c) in enumerate([('M1', [pooled,full['mean']],teal),('One score per ring',[de[3],.5],slate),('Distance only',[de[1],dist],ochre)]):
    yy=[2*k,2*k+0.55]
    ax.plot(v,yy,'o',color=c,ms=8,zorder=4);ax.scatter([v[1]],[yy[1]],color='#FCFCFA',edgecolors=c,s=54,zorder=5,linewidths=2)
    for a,b in zip(v,yy):ax.text(a+.009,b,f'{a:.3f}',va='center',color=c,fontsize=10)
ax.set_xlim(.49,.758);ax.set_ylim(5.12,-.45);ax.set_yticks([.275,2.275,4.275],['M1 site scores','One score per ring','Distance only'])
fig.text(.17,.723,'●  Pooled sites       ○  Within each ring',color=slate)
ax=axis([.705,.24,.224,.45],[.58,.61,.64,.67],'B    Protein–region pairing')
v=load('hybrid')['all']['scores'];keys=['H4','kmer4','raw','kmer3_segment','kmer3_raw']
for i,k in enumerate(keys):
    a=v[k];m=a['mean'];l,h=a['ci'];color=teal if k=='kmer3_raw' else slate
    ax.hlines(i,l,h,color=color,lw=2);ax.scatter(m,i,s=50,color=color,zorder=4)
    ax.text(.681,i,f'{m:.3f}',color=color,va='center',weight='bold' if i==4 else 'normal')
ax.set_yticks(range(len(keys)),['Original H4 head','1–4-mers','Full M1','Local M1 + 1–3-mers','Full M1 + 1–3-mers'])
ax.set_xlim(.578,.704);ax.set_ylim(4.5,-.5)
fig.text(.705,.723,'Accuracy, 95% host bootstrap intervals',color=slate)
fig.text(.045,.102,'A    3,987 rings with RBP annotations. Within-ring AUROC uses 3,900 rings containing both labels for at least one protein.',color=ink,fontsize=9.4)
fig.text(.045,.052,'B    2,235 rings from 1,287 hosts. Candidate intervals are supplied. Labels indicate database annotations. All comparisons are exploratory.',color=ink,fontsize=9.4)
for ext in ['pdf','png']:fig.savefig('results/discrimination.'+ext,dpi=200)
fig.savefig('work/preview.png',dpi=90)
