#!/usr/bin/env python3
"""Stage 4: PER-TARGET few-shot calibration.
Cross-target isotonic failed (Stage 3). Here we calibrate the transferred oracle
ON the k acquired labels of the held-out target (Platt / sigmoid, which needs few
points), and measure ECE on the eval split, vs uncalibrated. Acquisition =
balanced (the robust winner)."""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, importlib.util
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
HERE=os.path.dirname(os.path.abspath(__file__))
spec=importlib.util.spec_from_file_location("al2",os.path.join(HERE,"al_stage2.py"))
al2=importlib.util.module_from_spec(spec); spec.loader.exec_module(al2)
ROOT="/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work"
FM=os.path.join(ROOT,"RATAN-PBind/features/feature_matrix.parquet")
EMB=os.path.join(ROOT,"activebind/features/esm2_emb.npy"); ORD=os.path.join(ROOT,"activebind/features/esm2_order.csv")
OUT=os.path.join(ROOT,"activebind/results/stage4_calib.csv")
TARGETS=["nipah-glycoprotein-g","egfr","il7r","pd-l1"]; SEEDS=20; K=16
fm=pd.read_parquet(FM); feat=[c for c in fm.columns if c not in al2.META]
X=fm[feat].apply(pd.to_numeric,errors="coerce").values; y=fm["binding_label"].astype(int).values; tgt=fm["target"].values; pid=fm["protein_id"].values
E=np.load(EMB); order=pd.read_csv(ORD)["protein_id"].tolist(); em={p:i for i,p in enumerate(order)}
Em=np.array([E[em[p]] if p in em else np.zeros(E.shape[1]) for p in pid])
rows=[]
for T in TARGETS:
    isT=tgt==T; base=al2.lgbm(); base.fit(X[~isT],y[~isT])
    TX,TY=X[isT],y[isT]
    for s in range(SEEDS):
        idx=np.arange(len(TY))
        try: pool,ev=train_test_split(idx,test_size=0.5,stratify=TY,random_state=s)
        except ValueError: continue
        if TY[ev].sum() in (0,len(ev)): continue
        glp=base.predict_proba(TX[pool])[:,1]; gle=base.predict_proba(TX[ev])[:,1]; ye=TY[ev]
        order_=np.argsort(glp); kk=min(K,len(pool)); nn=kk-kk//2
        sel=np.concatenate([order_[:nn],order_[::-1][:kk//2]]); ya=TY[pool][sel]; pa=glp[sel]
        ece_u=al2.ece(ye,al2._minmax(gle))
        if len(np.unique(ya))==2:
            pl=LogisticRegression(max_iter=500).fit(pa.reshape(-1,1),ya)
            pc=pl.predict_proba(gle.reshape(-1,1))[:,1]; ece_c=al2.ece(ye,pc)
        else: ece_c=ece_u
        rows.append(dict(target=T,seed=s,ece_uncal=ece_u,ece_cal_pertarget=ece_c))
d=pd.DataFrame(rows); d.to_csv(OUT,index=False)
g=d.groupby("target")[["ece_uncal","ece_cal_pertarget"]].mean().round(3)
print(g.to_string()); print("\nPOOLED ece_uncal",round(d.ece_uncal.mean(),3),"-> per-target",round(d.ece_cal_pertarget.mean(),3))
