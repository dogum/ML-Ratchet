"""Scorecard data for the Dial hero: every approach vs this repo's approach (S1, sim-only), per situation.
Same test as the harness: paired bootstrap over basins of the difference in medians, 10,000 resamples,
default_rng(20261127); win/loss only if the 95% interval excludes 0."""
import json, os, numpy as np, pandas as pd
# repo paths (imported 29 Nov 2026); cloud: /home/claude/dial/wtemp-dial-v1.0/harness/results/... and /home/claude/dial/hero/
DIAL=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # experiments/dial-wtemp
R=os.path.join(DIAL,'results','exam_20261128T125117','scores.parquet')
OUT=os.path.join(DIAL,'work','hero'); os.makedirs(OUT,exist_ok=True)
d=pd.read_parquet(R)
NB=10000; SEED=20261127
def boot(a,b,stat=np.nanmedian):
    a,b=np.asarray(a,float),np.asarray(b,float); ok=np.isfinite(a)&np.isfinite(b); a,b=a[ok],b[ok]
    if len(a)<5: return None
    rng=np.random.default_rng(SEED); diff=float(stat(a)-stat(b)); ds=np.empty(NB)
    for s in range(0,NB,1000):
        i=rng.integers(0,len(a),(min(1000,NB-s),len(a))); ds[s:s+len(i)]=stat(a[i],axis=1)-stat(b[i],axis=1)
    lo,hi=np.percentile(ds,[2.5,97.5])
    v='win' if hi<0 else 'loss' if lo>0 else 'tie'   # lower is better
    return dict(n=int(len(a)),a=float(stat(a)),b=float(stat(b)),diff=diff,lo=float(lo),hi=float(hi),v=v)

ung=d[d.protocol=='ungauged']
def tab(arm,period,member=None,col='rmse'):
    x=ung[(ung.row==arm)&(ung.period==period)]
    if member=='headline': x=x[x.headline]
    elif member is not None: x=x[x.member==member]
    return x.set_index('basin')[col]
def k10(arm,period='main'):
    x=ung[(ung.row==arm)&(ung.period==period)&(ung.k==10)]
    return x.groupby('basin')['rmse'].mean()

ROWS=[('logistic','Classical formula','air → water S-curve, fitted on real labels','base',None),
      ('p0_physics','Physics only','StreamHeat heat budget, no learning','–',0),
      ('s1_simonly','This repo: sim-only','learner trained on simulations, zero real labels','0–2',0),
      ('s2_domrand','Domain randomisation','wider simulator priors, zero real labels','0–2',0),
      ('s3_domadapt','Domain adaptation','sims + real inputs without answers','3',0),
      ('r1_calib_discrepancy','Calibration + discrepancy','physics calibrated on real labels + learned correction','4',1),
      ('r2_phys_residual','Physics + learned residual','learner fixes what physics misses, on real labels','4–5',1),
      ('r3_phys_penalty','Physics-penalised (PINN)','real labels + energy-balance penalty','4–5',1),
      ('r4_pretrain_finetune','Sim pretrain + real fine-tune','start from the sim learner, tune on real labels','5',1),
      ('r5_blackbox','Black box','real labels only, no physics at all','6',1)]
REF='s1_simonly'
COLS=[('main','New rivers','44 gauges never seen, familiar regions'),
      ('temporal','Known rivers, new years','36 training gauges, 2016–2023'),
      ('region','Unseen regions','25 gauges in 2 river regions no approach saw'),
      ('hot','Hottest days','each new river\'s top 5% days'),
      ('dome','2021 heat dome','Pacific NW, June 2021'),
      ('few','Only 10 real labels','10 station-years to learn from'),
      ('bars','Honest error bars','90% band catches ~90% of real days')]
def series(arm,col):
    hm='headline'
    if col in('main','temporal','region'): return tab(arm,col,hm)
    if col=='hot': return tab(arm,'main',hm,'hot_rmse')
    if col=='dome':
        a=tab(arm,'main',hm,'pnw2021_rmse'); b=tab(arm,'temporal',hm,'pnw2021_rmse')
        return pd.concat([a.add_prefix('m:'),b.add_prefix('t:')]).dropna()
    if col=='few': return k10(arm)
    if col=='bars': return (tab(arm,'main',hm,'cov90')-0.9).abs()
out={'cols':[dict(id=c,t=t,s=s) for c,t,s in COLS],'rows':[]}
for arm,name,desc,stop,real in ROWS:
    r=dict(id=arm,name=name,desc=desc,stop=stop,real=real,cells={})
    for c,_,_ in COLS:
        if c=='few' and real==0:
            r['cells'][c]=dict(v='none',note='needs no real labels: same as its zero-label score'); continue
        if c=='few' and arm=='logistic':
            a=k10('logistic'); 
        a=series(arm,c); b=series(REF,c) if c!='few' else tab(REF,'main','headline')
        if a is None or a.dropna().empty:
            r['cells'][c]=dict(v='na'); continue
        if arm==REF:
            x=a.dropna(); r['cells'][c]=dict(v='ref',a=float(np.nanmedian(x)),n=int(len(x))); continue
        common=a.dropna().index.intersection(b.dropna().index)
        res=boot(a.loc[common].values,b.loc[common].values)
        r['cells'][c]=res if res else dict(v='na')
    out['rows'].append(r)
# coverage raw values for tooltip
for r in out['rows']:
    x=tab(r['id'],'main','headline','cov90').dropna()
    r['cov90']=float(x.median()) if len(x) else None
# gauged strip vs persistence
g=d[d.protocol=='gauged']
def gt(arm,lead,col='rmse'): return g[(g.row==arm)&(g.lead==lead)].set_index('basin')[col]
gcols=[('L1','1 day ahead',1,'rmse'),('L3','3 days ahead',3,'rmse'),('L7','7 days ahead',7,'rmse'),('H3','Hottest days, 3 days ahead',3,'hot_rmse')]
out['gcols']=[dict(id=i,t=t) for i,t,_,_ in gcols]; out['grows']=[]
for arm,name,desc in [('persistence','Persistence','tomorrow = today (the bar to beat)'),('a1_enkf_streamheat','Physics + Kalman filter','StreamHeat steered by live readings'),('g1_chronos','Chronos foundation model','generic time-series AI, zero-shot, + air temperature')]:
    r=dict(id=arm,name=name,desc=desc,cells={})
    for i,_,L,col in gcols:
        a=gt(arm,L,col); b=gt('persistence',L,col)
        if arm=='persistence': r['cells'][i]=dict(v='ref',a=float(a.median()),n=int(a.notna().sum())); continue
        cm=a.dropna().index.intersection(b.dropna().index); r['cells'][i]=boot(a.loc[cm].values,b.loc[cm].values)
    out['grows'].append(r)
# A1 vs G1 head to head on hot days (note)
# line-to-beat curves: median over basins per member, mean/sd over repeats
cur={}
for per in ['main','region']:
    cur[per]={}
    for arm in ['r1_calib_discrepancy','r2_phys_residual','r3_phys_penalty','r4_pretrain_finetune','r5_blackbox']:
        x=ung[(ung.row==arm)&(ung.period==per)&(ung.k>0)]
        m=x.groupby(['k','rep'])['rmse'].median().reset_index().groupby('k')['rmse'].agg(['mean','std']).reset_index()
        cur[per][arm]=[[int(k),round(float(mu),3),round(float(0 if np.isnan(sd) else sd),3)] for k,mu,sd in m.values]
    for arm in ['s1_simonly','p0_physics','logistic']:
        cur[per][arm]=round(float(tab(arm,per,'headline').median()),3)
out['curves']=cur
json.dump(out,open(os.path.join(OUT,'hero.json'),'w'),indent=1)
for r in out['rows']:
    print(f"{r['name'][:28]:28}", ' '.join(f"{c}:{(r['cells'][c].get('v'))}{'' if 'a' not in r['cells'][c] else '(%.2f)'%r['cells'][c]['a']}" for c,_,_ in COLS))
for r in out['grows']: print(r['name'], {k:(v.get('v'),round(v.get('a',0),2)) for k,v in r['cells'].items()})
print(json.dumps(cur['main']['r5_blackbox']), cur['main']['s1_simonly'], cur['region']['s1_simonly'])
