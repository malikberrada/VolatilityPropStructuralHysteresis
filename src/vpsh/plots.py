from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_horizon_decay(rolling: pd.DataFrame, horizons: list[int], out: Path):
    cols=[f"g_h{h}" for h in horizons]
    if not set(cols).issubset(rolling.columns): return
    g=np.nanmedian(np.abs(rolling[cols].to_numpy(float)),axis=0)
    fig,ax=plt.subplots(figsize=(6.2,4.2))
    ax.plot(horizons,g,marker="o")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Horizon h (sessions)"); ax.set_ylabel("Median |g(h)|")
    ax.set_title("Multi-horizon propagation intensity")
    ax.grid(True,alpha=.25)
    fig.tight_layout(); fig.savefig(out,dpi=220); plt.close(fig)


def plot_event_loops(paths: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True,exist_ok=True)
    if paths.empty: return
    for eid,g in paths.groupby("event_id",sort=False):
        g=g.sort_values("center_pos")
        fig,ax=plt.subplots(figsize=(6.0,4.8))
        ax.plot(g.stress_median,g.D_B,marker="o")
        for _,r in g.iterrows(): ax.annotate(str(r.block),(r.stress_median,r.D_B),fontsize=7,xytext=(3,3),textcoords="offset points")
        ax.set_xlabel("Observable market stress S")
        ax.set_ylabel(r"Structural deformation $D_B$")
        ax.set_title(f"Stress–structure loop: {eid}")
        ax.grid(True,alpha=.25)
        fig.tight_layout(); fig.savefig(out_dir/f"{eid}_loop.png",dpi=220); plt.close(fig)


def plot_event_recovery(paths: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True,exist_ok=True)
    if paths.empty: return
    for eid,g in paths.groupby("event_id",sort=False):
        g=g.sort_values("center_pos")
        shock=int(g.loc[g.phase.eq("shock"),"center_pos"].iloc[0])
        x=g.center_pos.to_numpy(float)-shock
        fig,ax=plt.subplots(figsize=(6.2,4.2))
        ax.plot(x,g.D_B.to_numpy(float),marker="o",label=r"$D_B$")
        ax.set_xlabel("Sessions from shock-block center"); ax.set_ylabel(r"$D_B$")
        ax.set_title(f"Structural recovery: {eid}"); ax.grid(True,alpha=.25)
        fig.tight_layout(); fig.savefig(out_dir/f"{eid}_recovery.png",dpi=220); plt.close(fig)


def plot_hysteresis_distribution(event_summaries: pd.DataFrame, out: Path):
    if event_summaries.empty or "H_mean_gap" not in event_summaries: return
    x=event_summaries.H_mean_gap.dropna().to_numpy(float)
    if not len(x): return
    fig,ax=plt.subplots(figsize=(5.6,4.2))
    ax.axhline(0,lw=1)
    ax.scatter(np.arange(len(x)),x)
    ax.set_xlabel("Event"); ax.set_ylabel("Matched hysteresis mean gap")
    ax.set_title("Event-level structural hysteresis")
    ax.grid(True,alpha=.25)
    fig.tight_layout(); fig.savefig(out,dpi=220); plt.close(fig)


def plot_scar_fragility(df: pd.DataFrame, out: Path):
    need={"scar","future_lambda1_share","stress_normalized","post_shock_window"}
    if not need.issubset(df.columns): return
    x=df[(df.stress_normalized==1)&(df.post_shock_window==1)].dropna(subset=["scar","future_lambda1_share"])
    if len(x)<5: return
    fig,ax=plt.subplots(figsize=(5.8,4.4))
    ax.scatter(x.scar,x.future_lambda1_share,s=18,alpha=.65)
    if len(x)>=10:
        b=np.polyfit(x.scar.to_numpy(float),x.future_lambda1_share.to_numpy(float),1)
        xx=np.linspace(float(x.scar.min()),float(x.scar.max()),100); ax.plot(xx,b[0]*xx+b[1])
    ax.set_xlabel(r"Structural scar $D_B$"); ax.set_ylabel("Future leading-correlation eigenvalue share")
    ax.set_title("Post-stress scar and future diversification fragility")
    ax.grid(True,alpha=.25)
    fig.tight_layout(); fig.savefig(out,dpi=220); plt.close(fig)


def make_all_figures(out_dir: str|Path, rolling: pd.DataFrame, horizons: list[int], event_paths: pd.DataFrame, event_summaries: pd.DataFrame, scar: pd.DataFrame):
    out=Path(out_dir)/"figures"; out.mkdir(parents=True,exist_ok=True)
    plot_horizon_decay(rolling,horizons,out/"H2_horizon_decay.png")
    plot_event_loops(event_paths,out/"loops")
    plot_event_recovery(event_paths,out/"recovery")
    plot_hysteresis_distribution(event_summaries,out/"H4_event_hysteresis.png")
    plot_scar_fragility(scar,out/"H5_scar_fragility.png")
