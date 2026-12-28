#!/usr/bin/env python3
"""Publication figures for the ActiveBind paper, from the real result CSVs."""
import os, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

R = "/workspace/projects/067c8e94-5217-4635-8764-213a321997c9/work/activebind/results"
FIG = os.path.join(R, "figures"); os.makedirs(FIG, exist_ok=True)

INK = "#1d1d1f"; INK50 = "#8a8a8c"; INK30 = "#bcbcbe"; GRID = "#e4e4e6"
SKY="#8aa0c4"; SAGE="#607868"; CLAY="#cf9f6f"; DUSK="#a79fb8"; GOLD="#c9b26a"; TEAL="#7e9c9b"; ROSE="#c08f95"
ACCENT="#ff4d00"
STRAT_COLOR = {"random": INK50, "representative": SKY, "balanced": ACCENT,
               "uncertainty": CLAY, "diversity": SAGE, "hybrid": DUSK}
STRAT_LABEL = {"random":"Random","representative":"Representative","balanced":"Balanced (ours)",
               "uncertainty":"Uncertainty","diversity":"Diversity","hybrid":"Hybrid"}

plt.rcParams.update({
    "figure.dpi": 200, "savefig.dpi": 200, "font.size": 12,
    "axes.edgecolor": INK50, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 12, "xtick.color": INK, "ytick.color": INK,
    "text.color": INK, "axes.labelcolor": INK, "figure.facecolor": "white",
    "axes.facecolor": "white", "legend.frameon": False,
})

def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)

TLABEL = {"nipah-glycoprotein-g":"nipah","egfr":"egfr","il7r":"il7r","pd-l1":"pd-l1"}

d2 = pd.read_csv(os.path.join(R, "stage2_results.csv"))      # target axis
dg = pd.read_csv(os.path.join(R, "stage3_crossgen.csv"))     # generator axis
dc = pd.read_csv(os.path.join(R, "stage3_calibration.csv"))  # cross-target cal
dp = pd.read_csv(os.path.join(R, "stage4_calib.csv"))        # per-target cal


# ---------- F1: transfer gap ----------
def f1():
    base_t = d2[d2.strategy=="base"].groupby("target").auroc.mean()
    base_g = dg[dg.strategy=="base"].groupby("method").auroc.mean()
    items = ([(TLABEL[k], v, SKY) for k,v in base_t.items()] +
             [(k, v, SAGE) for k,v in base_g.items()])
    items.sort(key=lambda x: x[1])
    names=[i[0] for i in items]; vals=[i[1] for i in items]; cols=[i[2] for i in items]
    fig, ax = plt.subplots(figsize=(7.4,4.3))
    y=np.arange(len(names))
    ax.barh(y, vals, color=cols, zorder=3, height=0.66)
    ax.axvline(0.5, color=ACCENT, ls="--", lw=1.3, zorder=4)
    ax.text(0.5, len(names)-0.3, " chance", color=ACCENT, va="center", ha="left", fontsize=10)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=11)
    for yi,v in zip(y,vals):
        ax.text(v+0.008, yi, f"{v:.2f}", va="center", ha="left", fontsize=9, color=INK)
    ax.set_xlim(0,1.0); ax.set_xlabel("Zero-shot AUROC on the held-out slice")
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("The transfer gap: a global oracle is unreliable on a new target or generator")
    fig.text(0.012,0.012,"Blue = held-out target · Green = held-out generator (design method)",
             fontsize=9, color=INK50)
    fig.tight_layout(rect=[0,0.03,1,1]); fig.savefig(f"{FIG}/f1_transfer_gap.png", bbox_inches="tight"); plt.close(fig)


# ---------- F2: recovery curves (target axis) ----------
def f2():
    ks=[0,2,4,8,16]
    base_mean=d2[d2.strategy=="base"].auroc.mean(); base_std=d2[d2.strategy=="base"].auroc.std()
    fig, ax = plt.subplots(figsize=(7.2,4.6))
    for strat in ["random","representative","balanced","uncertainty"]:
        ms=[base_mean]; ss=[base_std]
        for k in ks[1:]:
            sub=d2[(d2.strategy==strat)&(d2.k==k)].auroc
            ms.append(sub.mean()); ss.append(sub.std())
        ms=np.array(ms); ss=np.array(ss)
        c=STRAT_COLOR[strat]; lw=2.4 if strat=="balanced" else 1.6
        ax.plot(ks, ms, color=c, lw=lw, marker="o", ms=4, zorder=5, label=STRAT_LABEL[strat])
        ax.fill_between(ks, ms-ss, ms+ss, color=c, alpha=0.10, zorder=2)
    ax.axhline(0.5, color=INK30, ls="--", lw=1)
    ax.text(16,0.505,"chance",color=INK50,fontsize=9,ha="right")
    style(ax); ax.set_xlabel("Labels acquired per target  (k)"); ax.set_ylabel("AUROC on held-out eval")
    ax.set_xticks(ks); ax.legend(loc="lower right", fontsize=10)
    ax.set_title("Few-shot recovery on a held-out target (mean ± SD, 4 targets × 20 seeds)")
    fig.tight_layout(); fig.savefig(f"{FIG}/f2_recovery_curves.png", bbox_inches="tight"); plt.close(fig)


# ---------- F3: robustness across axes ----------
def f3():
    strto=["random","uncertainty","diversity","representative","balanced"]
    tgt={s:d2[(d2.strategy==s)&(d2.k==16)].auroc for s in strto}
    gen={s:dg[(dg.strategy==s)&(dg.k==16)].auroc for s in strto}
    tb=d2[d2.strategy=="base"].auroc.mean(); gb=dg[dg.strategy=="base"].auroc.mean()
    x=np.arange(len(strto)); w=0.38
    fig, ax = plt.subplots(figsize=(7.8,4.6))
    ax.bar(x-w/2,[tgt[s].mean() for s in strto], w, yerr=[tgt[s].std() for s in strto],
           color=SKY, capsize=3, label="Target shift", zorder=3, error_kw=dict(lw=1,ecolor=INK50))
    ax.bar(x+w/2,[gen[s].mean() for s in strto], w, yerr=[gen[s].std() for s in strto],
           color=SAGE, capsize=3, label="Generator shift", zorder=3, error_kw=dict(lw=1,ecolor=INK50))
    ax.axhline(tb, color=SKY, ls=":", lw=1.3); ax.text(-0.42, tb+0.004,"target base",color=SKY,fontsize=8,ha="left")
    ax.axhline(gb, color=SAGE, ls=":", lw=1.3); ax.text(-0.42, gb+0.004,"generator base",color=SAGE,fontsize=8,ha="left")
    style(ax); ax.set_xticks(x); ax.set_xticklabels([STRAT_LABEL[s].replace(" (ours)","\n(ours)") for s in strto], fontsize=10)
    ax.set_ylabel("AUROC at k=16 (mean ± SD)"); ax.set_ylim(0.45,0.78); ax.legend(loc="upper center", ncol=2, fontsize=10)
    ax.set_title("Only balanced acquisition is reliable across BOTH shift axes")
    fig.tight_layout(); fig.savefig(f"{FIG}/f3_robustness.png", bbox_inches="tight"); plt.close(fig)


# ---------- F4: variance reduction ----------
def f4():
    strto=["random","uncertainty","diversity","representative","balanced"]
    # mean of per-slice SD at k16
    def slice_sd(df, key):
        out={}
        for s in strto:
            sds=[df[(df.strategy==s)&(df.k==16)&(df[key]==v)].auroc.std() for v in df[key].unique()]
            out[s]=np.nanmean(sds)
        return out
    tsd=slice_sd(d2,"target"); gsd=slice_sd(dg,"method")
    x=np.arange(len(strto)); w=0.38
    fig, ax = plt.subplots(figsize=(7.8,4.4))
    ax.bar(x-w/2,[tsd[s] for s in strto],w,color=SKY,label="Target shift",zorder=3)
    ax.bar(x+w/2,[gsd[s] for s in strto],w,color=SAGE,label="Generator shift",zorder=3)
    style(ax); ax.set_xticks(x); ax.set_xticklabels([STRAT_LABEL[s].replace(" (ours)","\n(ours)") for s in strto], fontsize=10)
    ax.set_ylabel("Within-slice SD of AUROC at k=16  (lower = more reliable)")
    ax.legend(loc="upper right", fontsize=10)
    ax.set_title("Balanced acquisition cuts the variance of few-shot recovery")
    fig.tight_layout(); fig.savefig(f"{FIG}/f4_variance.png", bbox_inches="tight"); plt.close(fig)


# ---------- F5: calibration ----------
def f5():
    tg=[TLABEL[t] for t in dc.target]
    unc=dc.set_index("target").ece_uncalibrated
    cross=dc.set_index("target").ece_calibrated
    per=dp.groupby("target").ece_cal_pertarget.mean()
    order=list(dc.target)
    x=np.arange(len(order)); w=0.26
    fig, ax = plt.subplots(figsize=(7.6,4.4))
    ax.bar(x-w,[unc[t] for t in order],w,color=INK30,label="Uncalibrated",zorder=3)
    ax.bar(x,[cross[t] for t in order],w,color=CLAY,label="Cross-target isotonic (fails)",zorder=3)
    ax.bar(x+w,[per[t] for t in order],w,color=ACCENT,label="Per-target few-shot (ours)",zorder=3)
    style(ax); ax.set_xticks(x); ax.set_xticklabels([TLABEL[t] for t in order])
    ax.set_ylabel("Expected Calibration Error (lower is better)")
    ax.legend(loc="upper left", fontsize=9.5)
    ax.set_title("Calibration must be per-target: the few acquired labels cut ECE by ~60%")
    fig.tight_layout(); fig.savefig(f"{FIG}/f5_calibration.png", bbox_inches="tight"); plt.close(fig)


# ---------- F6: recoveries on weak-transfer slices ----------
def f6():
    pairs=[]
    for t,lbl in [("nipah-glycoprotein-g","nipah (target)"),("egfr","egfr (target)")]:
        b=d2[(d2.target==t)&(d2.strategy=="base")].auroc.mean()
        a=d2[(d2.target==t)&(d2.strategy=="balanced")&(d2.k==16)].auroc.mean()
        pairs.append((lbl,b,a))
    for m,lbl in [("boltzgen","boltzgen (gen.)"),("protrl","protrl (gen.)")]:
        b=dg[(dg.method==m)&(dg.strategy=="base")].auroc.mean()
        a=dg[(dg.method==m)&(dg.strategy=="balanced")&(dg.k==16)].auroc.mean()
        pairs.append((lbl,b,a))
    fig, ax = plt.subplots(figsize=(7.0,4.4))
    for i,(lbl,b,a) in enumerate(pairs):
        ax.plot([0,1],[b,a],color=ACCENT if a>b else INK50,lw=2,marker="o",ms=6,zorder=3)
        ax.text(-0.04,b,f"{b:.2f}",ha="right",va="center",fontsize=9)
        ax.text(1.04,a,f"{a:.2f}",ha="left",va="center",fontsize=9,fontweight="bold")
        ax.text(1.14,a,lbl,ha="left",va="center",fontsize=10)
    ax.axhline(0.5,color=INK30,ls="--",lw=1); ax.text(0.5,0.505,"chance",color=INK50,fontsize=9,ha="center")
    ax.set_xticks([0,1]); ax.set_xticklabels(["Zero-shot\n(base)","+16 balanced\nlabels"])
    ax.set_xlim(-0.25,1.7); ax.set_ylabel("AUROC"); ax.grid(axis="y",color=GRID,lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(True)
    ax.set_title("Large recoveries where base transfer is weak")
    fig.tight_layout(); fig.savefig(f"{FIG}/f6_recoveries.png", bbox_inches="tight"); plt.close(fig)


for fn in (f1,f2,f3,f4,f5,f6):
    fn(); print("made", fn.__name__, flush=True)
print("FIGURES DONE ->", FIG)
