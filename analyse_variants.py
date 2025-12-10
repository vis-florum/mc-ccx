# analyse_variants.py
#!/usr/bin/env python3
import os
import math
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neighbors import KernelDensity

from variant_defs import *


sns.set_theme(context=SEABORN_CONTEXT, style=SEABORN_STYLE)
plt.rcParams.update({
    "font.size": FONT_SIZE_BASE,
    "axes.titlesize": TITLE_SIZE,
    "axes.labelsize": AXIS_LABEL_SIZE,
    "xtick.labelsize": TICK_LABEL_SIZE,
    "ytick.labelsize": TICK_LABEL_SIZE,
    "mathtext.fontset": MATH_TEXT,
    "text.usetex": USE_USETEX,
    "axes.unicode_minus": True,  # proper minus sign
})

def ensure_dirs():
    for p in [
        OUT_DIR, OUT_DIR_PLOTS, OUT_DIR_TABLES,
        OUT_DIR_PLOTS / "hist", OUT_DIR_PLOTS / "joint",
        OUT_DIR_PLOTS / "scatter", OUT_DIR_PLOTS / "heatmaps",
        OUT_DIR_PLOTS / "regressions",
    ]:
        p.mkdir(parents=True, exist_ok=True)

def mode_1d_kde(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan")
    # Scott's rule bandwidth
    std = np.std(x, ddof=1)
    n = x.size
    bw = 1.06 * std * n ** (-1/5) if std > 0 else 1.0
    x = np.asarray(x, float)
    kde = KernelDensity(kernel="gaussian", bandwidth=bw).fit(x[:, None])
    xs = np.linspace(x.min(), x.max(), 2048)[:, None]
    log_d = kde.score_samples(xs)
    return float(xs[np.argmax(log_d), 0])

def mode_2d_kde(x: np.ndarray, y: np.ndarray, n_grid: int = 256, pad: float = 0.05):
    """
    Bin-independent 2D mode via Gaussian KDE on a standardized grid.
    Returns (x_mode, y_mode). If insufficient data, returns (nan, nan).
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = x.size
    if n < 5:
        return float("nan"), float("nan")

    # standardize for isotropic bandwidth
    mu = np.array([x.mean(), y.mean()])
    sig = np.array([x.std(ddof=1), y.std(ddof=1)])
    # avoid zero std
    sig[sig == 0] = 1.0
    Z = np.column_stack([(x - mu[0]) / sig[0], (y - mu[1]) / sig[1]])

    # Scott's rule in 2D: h ~ n^(-1/(d+4)), d=2 -> n^(-1/6)
    bw = 1.06 * n ** (-1.0 / 6.0)
    kde = KernelDensity(kernel="gaussian", bandwidth=bw).fit(Z)

    # grid in standardized space with small padding
    mins = Z.min(axis=0)
    maxs = Z.max(axis=0)
    span = (maxs - mins)
    mins -= pad * np.maximum(span, 1.0)
    maxs += pad * np.maximum(span, 1.0)

    gx = np.linspace(mins[0], maxs[0], n_grid)
    gy = np.linspace(mins[1], maxs[1], n_grid)
    GX, GY = np.meshgrid(gx, gy, indexing="xy")
    G = np.column_stack([GX.ravel(), GY.ravel()])

    logp = kde.score_samples(G)
    idx = int(np.argmax(logp))
    zx, zy = G[idx]

    # map back to original scale
    x_mode = mu[0] + sig[0] * zx
    y_mode = mu[1] + sig[1] * zy
    return float(x_mode), float(y_mode)


def add_positions_and_devs(df: pd.DataFrame) -> pd.DataFrame:
    """Convert x_lam*, y_lam* from meters to mm and add dev columns vs nominal."""
    df = df.copy()
    for k in range(1, LAM_COUNT + 1):
        x_col = f"x_lam{k}"
        y_col = f"y_lam{k}"
        xm = df[x_col].astype(float) * 1000.0
        ym = df[y_col].astype(float) * 1000.0
        df[f"x_lam{k}_mm"] = xm
        df[f"y_lam{k}_mm"] = ym
        df[f"dev_x_lam{k}"] = xm - X_CENTERS_NOM[k]* 1000.0
        df[f"dev_y_lam{k}"] = ym - Y_CENTERS_NOM[k]* 1000.0
    return df

def save_table(df: pd.DataFrame, name: str):
    out = OUT_DIR_TABLES / name
    df.to_csv(out, index=False)
    return out

def load_reference_shrinkage(path: Path) -> dict:
    """
    Returns refs[variant_id][tag] = (shx_pct, shy_pct), one entry per node tag.
    Values are in percent.
    """
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    refs = {}
    for _, row in df.iterrows():
        vid = str(row["variant_id"])
        tagmap = {}
        for tag in SET_HEADERS.values():
            sx = row.get(f"shx_{tag}", float("nan"))
            sy = row.get(f"shy_{tag}", float("nan"))
            sx_pct = float(sx) * 100.0 if pd.notna(sx) else float("nan")
            sy_pct = float(sy) * 100.0 if pd.notna(sy) else float("nan")
            tagmap[tag] = (sx_pct, sy_pct)
        refs[vid] = tagmap
    return refs



def scatter_with_reg(ax, x, y, xlabel, ylabel, title_prefix=""):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        ax.scatter([], [])
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title(f"{title_prefix} (insufficient data)")
        return np.nan

    x_m = x[m].reshape(-1, 1); y_m = y[m]
    model = LinearRegression().fit(x_m, y_m)
    r2 = r2_score(y_m, model.predict(x_m))

    # scatter via seaborn to honor marker reliably
    sns.scatterplot(
        x=x[m], y=y[m], ax=ax,
        s=SCATTER_SIZE, alpha=SCATTER_ALPHA,
        color="grey", marker=SCATTER_MARKER, linewidth=0.6
    )

    # regression line
    xs = np.linspace(x[m].min(), x[m].max(), 200)
    ys = model.predict(xs.reshape(-1, 1))
    ax.plot(xs, ys, color=LINE_COLOR, linewidth=LINE_WIDTH)

    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    return r2



def plot_histograms_dev(df: pd.DataFrame):
    """Overlay histograms of dev_x and dev_y for all lamella."""
    sns.set_theme(context=SEABORN_CONTEXT, style=SEABORN_STYLE)

    # x_lam
    plt.figure(figsize=(7, 5))
    for k in range(1, LAM_COUNT + 1):
        sns.histplot(df[f"x_lam{k}_mm"], bins=BINS, stat="density", alpha=0.5, label=f"lam{k}")
    plt.xlabel("x_pith [mm]"); plt.ylabel("density"); plt.legend()
    # ticks at 150, 300, 450, ...
    xticks = np.arange(0, 900, 150)
    plt.xticks(xticks)
    plt.tight_layout()
    plt.savefig(OUT_DIR_PLOTS / "hist/x_all.pdf")
    plt.close()
    
    # dev_x
    plt.figure(figsize=(7, 5))
    for k in range(1, LAM_COUNT + 1):
        sns.histplot(df[f"dev_x_lam{k}"], bins=BINS, stat="density", alpha=0.2, label=f"lam{k}")
    plt.xlabel("dev_x [mm]"); plt.ylabel("density"); plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR_PLOTS / "hist/dev_x_all.pdf")
    plt.close()

    # dev_y
    plt.figure(figsize=(7, 5))
    for k in range(1, LAM_COUNT + 1):
        sns.histplot(df[f"dev_y_lam{k}"], bins=BINS, stat="density", alpha=0.2, label=f"lam{k}")
    plt.xlabel("dev_y [mm]"); plt.ylabel("density"); plt.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR_PLOTS / "hist/dev_y_all.pdf")
    plt.close()


def plot_joint_shrinkage(df: pd.DataFrame):
    """For each result set tag, plot shy vs shx with marginals, density, and mean/mode markers."""
    sns.set_theme(context=SEABORN_CONTEXT, style=SEABORN_STYLE)

    hl_ids = load_highlight_ids_from_closest(CLOSEST_2D_CSV)

    for tag in SET_HEADERS.values():
        node_name = NODE_TRANSLATE[tag]
        
        if tag == "tl":
            continue 

        # data in percent
        x = df[f"shx_{tag}"].astype(float).to_numpy() * 100.0
        y = df[f"shy_{tag}"].astype(float).to_numpy() * 100.0
        m = np.isfinite(x) & np.isfinite(y)
        x = x[m]; y = y[m]
        if x.size == 0 or y.size == 0:
            continue

        # joint scatter with marginals
        jp = sns.jointplot(
            x=x, y=y, kind="scatter",
            color="grey", marker=SCATTER_MARKER, s=SCATTER_SIZE, 
            alpha=SCATTER_ALPHA,
            height=7, 
            marginal_kws={"bins": BINS, "fill": True, "alpha": 1.0}
        )
        
        # HIGHLIGHT
        ids_map = hl_ids.get(tag, {})
        for role, col, ls in (("mean", MEAN_COLOR, "-"), ("mode", MODE_COLOR, ":")):
            vid = ids_map.get(role)
            if not vid:
                continue
            sel = df["variant_id"].astype(str) == vid
            xh = (df.loc[sel, f"shx_{tag}"].astype(float) * 100.0).to_numpy()
            yh = (df.loc[sel, f"shy_{tag}"].astype(float) * 100.0).to_numpy()
            if xh.size and np.isfinite(xh[0]) and yh.size and np.isfinite(yh[0]):
                jp.ax_joint.scatter([xh[0]], [yh[0]],
                                    s=HIGHLIGHT_SIZE, facecolors="none",
                                    edgecolors=col, linewidths=HIGHLIGHT_LW)

        # 2D density overlay (KDE contours; filled light + contour lines)
        try:
            sns.kdeplot(
                x=x, y=y, ax=jp.ax_joint,
                levels=KDE_LEVELS, color=KDE_COLOR, linewidths=.5
            )
            sns.kdeplot(
                x=x, y=y, ax=jp.ax_joint,
                levels=KDE_LEVELS, fill=True, thresh=0.0,
                alpha=KDE_FILL_ALPHA, color=KDE_COLOR
            )
        except Exception:
            # KDE can fail if data are too discrete; skip quietly
            pass

        # means and modes on marginals
        mean_x = float(np.nanmean(x)); mean_y = float(np.nanmean(y))
        # histogram modes by bin maximum
        # cx, ex = np.histogram(x, bins=BINS)
        # cy, ey = np.histogram(y, bins=BINS)
        # mode_x = 0.5 * (ex[cx.argmax()] + ex[cx.argmax() + 1])
        # mode_y = 0.5 * (ey[cy.argmax()] + ey[cy.argmax() + 1])
        mode_x = mode_1d_kde(x)
        mode_y = mode_1d_kde(y)


        # vertical lines on top histogram (x-marginal)
        jp.ax_marg_x.axvline(mean_x, color=MEAN_COLOR, label=f"mean")
        jp.ax_marg_x.axvline(mode_x, color=MODE_COLOR, linestyle=":", label=f"mode")
        jp.ax_marg_x.legend(loc="upper right", fontsize=ANNO_FONTSIZE+2, frameon=False)

        # horizontal lines on right histogram (y-marginal)
        jp.ax_marg_y.axhline(mean_y, color=MEAN_COLOR)
        jp.ax_marg_y.axhline(mode_y, color=MODE_COLOR, linestyle=":")
        

        # style
        jp.ax_joint.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
        jp.ax_joint.set_xlabel(f"$S_{{x,{node_name}}}$ (%)")
        jp.ax_joint.set_ylabel(f"$S_{{y,{node_name}}}$ (%)")
        jp.ax_marg_x.tick_params(labelsize=TICK_LABEL_SIZE)
        jp.ax_marg_y.tick_params(labelsize=TICK_LABEL_SIZE)
        currentsize = jp.ax_joint.xaxis.get_label().get_size()
        jp.ax_joint.tick_params(labelsize=currentsize - 4)

        plt.tight_layout()
        outroot=OUT_DIR_PLOTS / "joint" / f"shx_vs_shy_{tag}.pdf"
        for suffix in [".png", ".svg", ".pdf"]:
            jp.figure.savefig(outroot.with_suffix(suffix), dpi=600)
        plt.close(jp.figure)


def plot_joint_shrinkage_ref(df: pd.DataFrame):
    """Joint shy vs shx with references. For 'tl': 1D hist(s) with reference lines."""
    sns.set_theme(context=SEABORN_CONTEXT, style=SEABORN_STYLE)
    refs = load_reference_shrinkage(OUT_REF_CSV_CHECK)

    for tag in SET_HEADERS.values():
        node_name = NODE_TRANSLATE[tag]

        # --- special case: TL -> 1D histograms with reference lines only ---
        if tag == "tl":
            for comp in ("shx", "shy"):
                col = f"{comp}_{tag}"
                if col not in df.columns:
                    continue
                x = df[col].astype(float).to_numpy() * 100.0
                x = x[np.isfinite(x)]
                if x.size == 0:
                    continue

                fig, ax = plt.subplots(figsize=(8.0, 6.0))
                sns.histplot(x=x, bins=BINS, ax=ax, 
                             color="grey", alpha=0.85, stat="count")

                # mean and mode lines
                mean = float(np.nanmean(x))
                # cnt, edges = np.histogram(x, bins=BINS)
                # mode = 0.5 * (edges[cnt.argmax()] + edges[cnt.argmax() + 1])
                mode = mode_1d_kde(x)
                ax.axvline(mean, color=MEAN_COLOR, label=f"mean")
                ax.axvline(mode, color=MODE_COLOR, ls=":", label=f"mode")
                
                # overlay references
                for vid, style in REF_STYLES.items():
                    sx_ref, sy_ref = refs.get(vid, {}).get(tag, (float("nan"), float("nan")))
                    val = sx_ref if comp == "shx" else sy_ref
                    if np.isfinite(val):
                        ax.axvline(val, color=style["color"], label=style["label"], ls=style["ls"])

                ax.set_xlabel(f"$S_{{{'x' if comp=='shx' else 'y'},{node_name}}}$ (%)")
                ax.set_ylabel("count")
                ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
                ax.legend(frameon=False, loc="best")

                plt.tight_layout()
                (OUT_DIR_PLOTS / "joint").mkdir(parents=True, exist_ok=True)
                outroot = OUT_DIR_PLOTS / "joint" / f"hist_{col}_refs.pdf"
                for suffix in [".png", ".svg", ".pdf"]:
                    fig.savefig(outroot.with_suffix(suffix), dpi=600)
                plt.close(fig)
            continue 

        # --- default nodes: 2D joint scatter with reference dots and marginal lines ---
        # data in percent
        x = (df[f"shx_{tag}"].astype(float) * 100.0).to_numpy()  
        y = (df[f"shy_{tag}"].astype(float) * 100.0).to_numpy() 
        m = np.isfinite(x) & np.isfinite(y)
        x = x[m]; y = y[m]
        if x.size == 0 or y.size == 0:
            continue

        with sns.plotting_context("notebook", font_scale=0.9):
            jp = sns.jointplot(
                x=x, y=y, kind="scatter",
                color="grey", marker=SCATTER_MARKER, s=SCATTER_SIZE, alpha=SCATTER_ALPHA,
                marginal_kws={"bins": BINS, "fill": True, "alpha": 1.0},
                height=5, space=0.15
            )

        # reference overlays: dot in joint, lines in marginals
        for vid, style in REF_STYLES.items():
            sx_ref, sy_ref = refs.get(vid, {}).get(tag, (float("nan"), float("nan")))
            x_ref = sx_ref  # joint x is shy
            y_ref = sy_ref  # joint y is shx
            if np.isfinite(x_ref) and np.isfinite(y_ref):
                jp.ax_joint.scatter([x_ref], [y_ref], 
                                    s=20, color=style["color"], marker=style["marker"], label=style["label"])
                jp.ax_marg_x.axvline(x_ref, color=style["color"], ls=style["ls"],lw=STAT_LW)
                jp.ax_marg_y.axhline(y_ref, color=style["color"], ls=style["ls"],lw=STAT_LW)

        # legend for references in joint axis
        jp.ax_joint.legend(loc="lower left", fontsize=ANNO_FONTSIZE, frameon=False)

        # style and labels
        jp.ax_joint.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
        jp.ax_joint.set_xlabel(f"$S_{{x,{node_name}}}$ (%)")
        jp.ax_joint.set_ylabel(f"$S_{{y,{node_name}}}$ (%)")
        jp.ax_marg_x.tick_params(labelsize=TICK_LABEL_SIZE)
        jp.ax_marg_y.tick_params(labelsize=TICK_LABEL_SIZE)

        plt.tight_layout()
        (OUT_DIR_PLOTS / "joint").mkdir(parents=True, exist_ok=True)
        outroot=OUT_DIR_PLOTS / "joint" / f"shx_vs_shy_{tag}_refs.pdf"
        for suffix in [".png", ".svg", ".pdf"]:
            jp.figure.savefig(outroot.with_suffix(suffix), dpi=600)
        plt.close(jp.figure)




# helpers (put near other plotting helpers)
def _lbl_delta(axis: str, lam_label: str) -> str:
    return f"$\\Delta_{{{axis},\\text{{{lam_label}}}}}$ (mm)"

def _lbl_S(axis: str, node_label: str) -> str:
    return f"$S_{{{axis},{node_label}}}$ (%)"

def _plot_pair(df, xcol: str, ycol: str, xlabel: str, ylabel: str, outpath: Path,
               yscale: float = 100.0, xscale: float = 1.0):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    
    x = df[xcol].astype(float).to_numpy() * xscale
    y = df[ycol].astype(float).to_numpy() * yscale
    
    scatter_with_reg(ax, x, y, xlabel=xlabel, ylabel=ylabel)
    plt.tight_layout()
    fig.savefig(outpath)
    plt.close(fig)


# def plot_scatter_dev_vs_shrink(df: pd.DataFrame):
#     """For each lam, scatter dev_x vs shx_tag, dev_y vs shy_tag, and cross combos."""
#     for k in range(1, LAM_COUNT + 1):
        
#         lam_label = f"lam{k}"
#         for tag in SET_HEADERS.values():
            
#             node_label = NODE_TRANSLATE[tag]
#             node_dir = OUT_DIR_PLOTS / "regressions" / node_label
#             node_dir.mkdir(parents=True, exist_ok=True)
    
#             combos = [
#                 # (xvar, yvar, filename suffix)
#                 ("x", "shx", f"shx_{tag}__vs__dev_x_lam{k}.pdf"),
#                 ("y", "shy", f"shy_{tag}__vs__dev_y_lam{k}.pdf"),
#                 ("x", "shy", f"shy_{tag}__vs__dev_x_lam{k}.pdf"),
#                 ("y", "shx", f"shx_{tag}__vs__dev_y_lam{k}.pdf"),
#             ]
#             for axis_dev, shrink, fname in combos:
#                 xcol = f"dev_{axis_dev}_lam{k}"
#                 ycol = f"{shrink}_{tag}"
#                 xlabel = _lbl_delta(axis_dev, lam_label)
#                 ylabel = _lbl_S(shrink[-1], node_label)  # shrink is "shx" or "shy"
                
#                 _plot_pair(
#                     df, xcol, ycol, xlabel, ylabel,
#                     node_dir / fname,
#                     yscale=100.0, xscale=1.0
#                 )


# new helper for consistent axis limits across a row
def _finite_minmax(arrs):
    mins, maxs = [], []
    for a in arrs:
        a = np.asarray(a)
        a = a[np.isfinite(a)]
        if a.size:
            mins.append(a.min()); maxs.append(a.max())
    if not mins:
        return None
    pad_x = 0.02 * (max(maxs) - min(mins) if max(maxs) > min(mins) else 1.0)
    return (min(mins) - pad_x, max(maxs) + pad_x)

def plot_node_mosaic(df: pd.DataFrame,xvar="x"):
    """For each node tag, make a 2xLAM_COUNT mosaic:
       Row 1: shx_tag (%) vs Δx_lamk (mm)
       Row 2: shy_tag (%) vs Δy_lamk (mm)
    """
    (OUT_DIR_PLOTS / "mosaic").mkdir(parents=True, exist_ok=True)

    for tag in SET_HEADERS.values():
        node_label = NODE_TRANSLATE.get(tag, tag.upper())
        
        one_row = tag == "tl"
        nrows = 1 if one_row else 2

        # prepare data
        Xrow1, Yrow1, Xrow2, Yrow2 = [], [], [], []
        for k in range(1, LAM_COUNT + 1):
            Xrow1.append(df[f"dev_{xvar}_lam{k}"].astype(float).to_numpy())
            Yrow1.append(df[f"shx_{tag}"].astype(float).to_numpy() * 100.0)
            Xrow2.append(df[f"dev_{xvar}_lam{k}"].astype(float).to_numpy())
            Yrow2.append(df[f"shy_{tag}"].astype(float).to_numpy() * 100.0)

        lim_x1 = _finite_minmax(Xrow1); lim_y1 = _finite_minmax(Yrow1)
        lim_x2 = _finite_minmax(Xrow2); lim_y2 = _finite_minmax(Yrow2)

        fig, axes = plt.subplots(
            nrows, LAM_COUNT,
            figsize=(3.2 * LAM_COUNT, 3.0 * nrows),
            sharex=False, sharey=False, constrained_layout=True
        )
        axes = np.atleast_2d(axes)

        for k in range(1, LAM_COUNT + 1):
            lam_label = f"lam{k}"

            if not one_row:
                # Row 0: Sx vs Δx
                ax = axes[0, k - 1]
                x = Xrow1[k - 1]; y = Yrow1[k - 1]
                scatter_with_reg(
                    ax, x, y,
                    xlabel=_lbl_delta("x", lam_label) if False else "",
                    ylabel=_lbl_S("x", node_label) if k == 1 else "",
                )
                if lim_x1: ax.set_xlim(*lim_x1)
                if lim_y1: ax.set_ylim(*lim_y1)
                ax.set_title(lam_label)

            # Row 1 if two rows, else row 0: Sy vs Δy
            r = 1 if not one_row else 0
            ax = axes[r, k - 1]
            x = Xrow2[k - 1]; y = Yrow2[k - 1]
            scatter_with_reg(
                ax, x, y,
                xlabel=_lbl_delta("y", lam_label),
                ylabel=_lbl_S("y", node_label) if k == 1 else "",
            )
            if lim_x2: ax.set_xlim(*lim_x2)
            if lim_y2: ax.set_ylim(*lim_y2)

        for ax in fig.axes:
            ax.tick_params(labelsize=TICK_LABEL_SIZE)

        outroot = OUT_DIR_PLOTS / "mosaic" / f"mosaic_{node_label.lower()}_X-{xvar}.pdf"
        for suffix in [".png", ".svg", ".pdf"]:
            fig.savefig(outroot.with_suffix(suffix), dpi=1200)

        plt.close(fig)


def plot_pith_position_mosaic(df: pd.DataFrame):
    """One-row mosaic: pith positions per lamella in mm. No regression/KDE."""
    (OUT_DIR_PLOTS / "positions").mkdir(parents=True, exist_ok=True)

    # collect global limits across all lamellas for consistent scales
    xs, ys = [], []
    for k in range(1, LAM_COUNT + 1):
        xs.append(df[f"x_lam{k}_mm"].astype(float).to_numpy())
        ys.append(df[f"y_lam{k}_mm"].astype(float).to_numpy())
    xs_all = np.concatenate([a[np.isfinite(a)] for a in xs if a.size])
    ys_all = np.concatenate([a[np.isfinite(a)] for a in ys if a.size])

    def lim(arr):
        if arr.size == 0: return None
        lo, hi = np.min(arr), np.max(arr)
        pad = 0.02 * (hi - lo if hi > lo else 1.0)
        return lo - pad, hi + pad

    xlim = lim(xs_all)
    ylim = lim(ys_all)

    fig, axes = plt.subplots(1, LAM_COUNT, 
                             figsize=(3.2 * LAM_COUNT, 3.2), constrained_layout=True)
    if LAM_COUNT == 1:
        axes = np.array([axes])

    for k in range(1, LAM_COUNT + 1):
        ax = axes[k - 1]
        x = df[f"x_lam{k}_mm"].astype(float).to_numpy()
        y = df[f"y_lam{k}_mm"].astype(float).to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        
        x_mean = float(np.nanmean(x))
        y_mean = float(np.nanmean(y))

        sns.scatterplot(
            x=x[m], y=y[m], ax=ax,
            s=POS_SIZE, 
            alpha=POS_ALPHA, color="grey", marker=POS_MARKER, #linewidth=0
        )

        # nominal crosshair
        NOM_X_MM = X_CENTERS_NOM[k] * 1000.0
        NOM_Y_MM = Y_CENTERS_NOM[k] * 1000.0
        ax.axvline(NOM_X_MM, color=NOM_CROSS_COLOR, lw=NOM_CROSS_LW, ls="--")
        ax.axhline(NOM_Y_MM, color=NOM_CROSS_COLOR, lw=NOM_CROSS_LW, ls="--")

        # plot mean as circle in blue
        ax.scatter([x_mean], [y_mean],
                   s=30, facecolors="none",
                   edgecolors="blue", linewidths=1,
                   zorder=5)

        # fixed x-range for consistency, adaptive y-range per panel
        # if xlim:
        #     ax.set_xlim(*xlim)
        if np.any(m):
            y_lo, y_hi = np.min(y[m]), np.max(y[m])
            pad_y = 0.02 * (y_hi - y_lo if y_hi > y_lo else 1.0)
            ax.set_ylim(y_lo - pad_y, y_hi + pad_y)

        #ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(f"lam{k}")
        ax.set_xlabel("$x$ (mm)")
        if k == 1:
            ax.set_ylabel("$y$ (mm)")
        else:
            ax.set_ylabel("")

        ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.6)
        ax.tick_params(labelsize=TICK_LABEL_SIZE)

    outroot = OUT_DIR_PLOTS / "positions" / "mosaic_pith_positions.pdf"
    for suffix in [".png", ".svg", ".pdf"]:
        fig.savefig(outroot.with_suffix(suffix), dpi=600)
    plt.close(fig)


def summarize_simulation_statistics(df: pd.DataFrame):
    """Create summary table of lamella position stats and node shrinkage stats."""
    out_dir = OUT_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Lamella position statistics ---
    lam_rows = []
    for k in range(1, LAM_COUNT + 1):
        x = df[f"x_lam{k}"].astype(float)
        y = df[f"y_lam{k}"].astype(float)
        lam_rows.append({
            "Lamella": k,
            "x_mean": x.mean(), "x_std": x.std(ddof=0),
            "y_mean": y.mean(), "y_std": y.std(ddof=0)
        })
    lam_df = pd.DataFrame(lam_rows)
    lam_df = lam_df.round(6)
    lam_df.to_csv(out_dir / "lamella_positions_summary.csv", index=False)

    # --- Node shrinkage statistics ---
    node_rows = []
    for tag in SET_HEADERS.values():
        node_label = NODE_TRANSLATE[tag]
        for comp in ("shx", "shy"):
            col = f"{comp}_{tag}"
            if col not in df.columns:
                continue
            data = df[col].astype(float) * 100.0  # convert to %
            vals = data[np.isfinite(data)]
            if vals.empty:
                continue
            # cnt, edges = np.histogram(vals, bins=BINS)
            # mode = 0.5 * (edges[cnt.argmax()] + edges[cnt.argmax() + 1])
            mode = mode_1d_kde(x)
            node_rows.append({
                "Node": node_label,
                "Component": "x" if comp == "shx" else "y",
                "Mean (%)": vals.mean(),
                "Std (%)": vals.std(ddof=0),
                "Mode (%)": mode
            })
    node_df = pd.DataFrame(node_rows)
    node_df = node_df.round(3)
    node_df.to_csv(out_dir / "node_shrinkage_summary.csv", index=False)

    # --- Merge into one publication-ready table ---
    pub_df = pd.concat({
        "Lamella positions (mm)": lam_df,
        "Shrinkage fields (%)": node_df
    }, names=["Section"]).reset_index(level=0)
    pub_df.to_csv(out_dir / "simulation_summary.csv", index=False)

    # Optional LaTeX export for direct inclusion in paper
    with open(out_dir / "simulation_summary.tex", "w") as f:
        f.write(pub_df.to_latex(index=False, float_format="%.3f"))

    print(f"Summary tables written to: {out_dir}")



def _joint_xy_for_tag(df: pd.DataFrame, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return x=shy[%], y=shx[%], and the matching variant ids as np arrays for a node tag."""
    x = (df[f"shy_{tag}"].astype(float) * 100.0).to_numpy()
    y = (df[f"shx_{tag}"].astype(float) * 100.0).to_numpy()
    ids = df["variant_id"].to_numpy()
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m], ids[m]

# def _mode2d_hist(x: np.ndarray, y: np.ndarray, bins: int) -> tuple[float, float]:
#     """2D mode via a regular 2D histogram: pick the bin with max count and return its center."""
#     H, xedges, yedges = np.histogram2d(x, y, bins=bins)
#     if not np.isfinite(H).any():
#         return np.nan, np.nan
#     i, j = np.unravel_index(np.argmax(H), H.shape)
#     xc = 0.5 * (xedges[i] + xedges[i+1])
#     yc = 0.5 * (yedges[j] + yedges[j+1])
#     return float(xc), float(yc)

def closest_points_to_centers(df: pd.DataFrame, bins: int = BINS) -> pd.DataFrame:
    """
    For each node tag (except 'tl'), compute:
      - 2D mean (x̄, ȳ) in the joint shrinkage plane (x=shy%, y=shx%)
      - 2D mode via 2D histogram peak
      - IDs of variants closest (Euclidean) to mean and mode
    Returns a tidy DataFrame and writes CSV.
    """
    rows = []
    for tag in SET_HEADERS.values():
        if tag == "tl":
            continue
        x, y, ids = _joint_xy_for_tag(df, tag)
        if x.size < 1:
            rows.append({
                "node": NODE_TRANSLATE.get(tag, tag.upper()),
                "mean_x_pct": np.nan, "mean_y_pct": np.nan,
                "mode_x_pct": np.nan, "mode_y_pct": np.nan,
                "closest_to_mean_id": "", "closest_to_mode_id": "",
                "dist_mean": np.nan, "dist_mode": np.nan,
                "n": int(x.size),
            })
            continue

        # mean point
        mean_x, mean_y = float(np.mean(x)), float(np.mean(y))
        # mode point via 2D histogram
        # mode_x, mode_y = _mode2d_hist(x, y, bins=bins)
        mode_x, mode_y = mode_2d_kde(x, y)

        # distances and nearest IDs
        d_mean = np.hypot(x - mean_x, y - mean_y)
        d_mode = np.hypot(x - mode_x, y - mode_y) if np.isfinite(mode_x) and np.isfinite(mode_y) else np.full_like(d_mean, np.nan)
        i_mean = int(np.nanargmin(d_mean))
        i_mode = int(np.nanargmin(d_mode)) if np.isfinite(d_mode).any() else i_mean

        rows.append({
            "node": NODE_TRANSLATE.get(tag, tag.upper()),
            "mean_x_pct": mean_x, "mean_y_pct": mean_y,
            "mode_x_pct": mode_x, "mode_y_pct": mode_y,
            "closest_to_mean_id": str(ids[i_mean]),
            "closest_to_mode_id": str(ids[i_mode]),
            "dist_mean": float(d_mean[i_mean]),
            "dist_mode": float(d_mode[i_mode]) if np.isfinite(d_mode[i_mode]) else np.nan,
            "n": int(x.size),
        })

    out = pd.DataFrame(rows)
    outp = CLOSEST_2D_CSV
    OUT_DIR_TABLES.mkdir(parents=True, exist_ok=True)
    out.to_csv(outp, index=False)
    print(f"wrote {outp}")
    return


def load_highlight_ids_from_closest(path: Path) -> dict:
    """
    Map tags to {'mean': id, 'mode': id} using closest_to_mean_mode.csv.
    Uses NODE_TRANSLATE values to infer tags robustly.
    """
    if not path.exists():
        return {}
    dfc = pd.read_csv(path)
    rev_map = {v.strip().lower(): k for k, v in NODE_TRANSLATE.items()}  # e.g. 'tr' for 'b' or 'TR'
    out = {}
    for _, r in dfc.iterrows():
        key = str(r.get("node", "")).strip().lower()
        tag = rev_map.get(key)
        if not tag:
            continue
        out[tag] = {
            "mean": str(r.get("closest_to_mean_id", "")),
            "mode": str(r.get("closest_to_mode_id", "")),
        }
    return out


def plot_lam5_comparison_mosaic(df: pd.DataFrame):
    """Lam5-only mosaics:
       - RI: 2x2 [Δx vs Sy, Δy vs Sy; Δx vs Sx, Δy vs Sx]
       - TL: 1x2 [Δx vs Sy, Δy vs Sy]  (Sx is NaN for TL)
    """
    (OUT_DIR_PLOTS / "mosaic").mkdir(parents=True, exist_ok=True)
    k = 5
    lam_label = f"lam{k}"

    def _panel(ax, x, y, xlab, ylab, show_xlabel=True, show_ylabel=True):
        scatter_with_reg(ax, x, y,
                         xlabel=xlab if show_xlabel else "",
                         ylabel=ylab if show_ylabel else "")
        ax.tick_params(labelsize=TICK_LABEL_SIZE)

    for tag in ("tr","tl", "ri"):
        node_label = NODE_TRANSLATE[tag]
        dx = df[f"dev_x_lam{k}"].astype(float).to_numpy()
        dy = df[f"dev_y_lam{k}"].astype(float).to_numpy()
        sx = (df[f"shx_{tag}"].astype(float) * 100.0).to_numpy()
        sy = (df[f"shy_{tag}"].astype(float) * 100.0).to_numpy()

        if tag == "tl":
            dx = df[f"dev_x_lam1"].astype(float).to_numpy()
            dy = df[f"dev_y_lam1"].astype(float).to_numpy()
            fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2), constrained_layout=True)
            lam_label = f"lam1"
            _panel(axes[0], dx, sy, _lbl_delta("x", lam_label), _lbl_S("y", node_label),
                   show_xlabel=True, show_ylabel=True)
            _panel(axes[1], dy, sy, _lbl_delta("y", lam_label), _lbl_S("y", node_label),
                   show_xlabel=True, show_ylabel=False)
            outroot = OUT_DIR_PLOTS / "mosaic" / f"lam1_{node_label.lower()}_2panels.pdf"
            for suffix in [".png", ".svg", ".pdf"]:
                fig.savefig(outroot.with_suffix(suffix), dpi=600)
            plt.close(fig)
            continue

        fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.4), constrained_layout=True)
        # top row: no x labels
        _panel(axes[0, 0], dx, sy, _lbl_delta("x", lam_label), _lbl_S("y", node_label),
               show_xlabel=False, show_ylabel=True)
        _panel(axes[0, 1], dy, sy, _lbl_delta("y", lam_label), _lbl_S("y", node_label),
               show_xlabel=False, show_ylabel=False)
        # bottom row: with x labels
        _panel(axes[1, 0], dx, sx, _lbl_delta("x", lam_label), _lbl_S("x", node_label),
               show_xlabel=True, show_ylabel=True)
        _panel(axes[1, 1], dy, sx, _lbl_delta("y", lam_label), _lbl_S("x", node_label),
               show_xlabel=True, show_ylabel=False)
        outroot = OUT_DIR_PLOTS / "mosaic" / f"lam5_{node_label.lower()}_4panels.pdf"
        for suffix in [".png", ".svg", ".pdf"]:
            fig.savefig(outroot.with_suffix(suffix), dpi=600)
        plt.close(fig)


def compute_correlation_tables(df: pd.DataFrame):
    """
    Build publication tables for:
      - Pearson correlation between dev_(x,y)_lam{k} and shrinkage_(x,y)_node
      - R² from linear regression for same pairs
    Output: CSV and LaTeX tables in ./out/tables/
    """
    out_dir = OUT_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build list of predictors and responses
    predictors = []
    for k in range(1, LAM_COUNT + 1):
        predictors += [f"dev_x_lam{k}", f"dev_y_lam{k}"]

    responses = []
    for tag in SET_HEADERS.values():
        responses += [f"shx_{tag}", f"shy_{tag}"]

    # scale shrinkages (% already applied elsewhere)
    data = df.copy()
    for c in responses:
        data[c] = data[c].astype(float) * 100

    # output frames
    corr_df = pd.DataFrame(index=predictors, columns=responses, dtype=float)
    r2_df   = pd.DataFrame(index=predictors, columns=responses, dtype=float)

    for xcol in predictors:
        for ycol in responses:
            x = data[xcol].astype(float).to_numpy()
            y = data[ycol].astype(float).to_numpy()
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 3:
                corr_df.loc[xcol, ycol] = np.nan
                r2_df.loc[xcol, ycol] = np.nan
                continue

            # Pearson correlation
            r = np.corrcoef(x[m], y[m])[0, 1]
            corr_df.loc[xcol, ycol] = r

            # R² via linear regression
            X = x[m].reshape(-1, 1)
            model = LinearRegression().fit(X, y[m])
            r2 = model.score(X, y[m])
            r2_df.loc[xcol, ycol] = r2

    # Transpose before saving to tables:
    corr_df = corr_df.T
    r2_df = r2_df.T

    # Save CSV
    corr_df.to_csv(out_dir / "correlations_positions_vs_shrinkage.csv")
    r2_df.to_csv(out_dir / "r2_positions_vs_shrinkage.csv")

    # Save LaTeX versions for publication
    corr_df.to_latex(out_dir / "correlations_positions_vs_shrinkage.tex", float_format="%.3f")
    r2_df.to_latex(out_dir / "r2_positions_vs_shrinkage.tex", float_format="%.3f")

    print("Saved correlation and R² tables.")



def main():
    # NB: RUN CHECK_VARIANTS and CHECK_REFS first!!!
    ensure_dirs()
    df = pd.read_csv(OUT_CSV_CHECK)     # load check CSV
    df = add_positions_and_devs(df)     # compute mm and deviations
    save_table(df, "check_with_deviations.csv")  # store a tidy version with the added columns

    # summarize_simulation_statistics(df)
    # compute_correlation_tables(df)

    # closest_points_to_centers(df)  # writes tables/closest_to_mean_mode.csv

    # plot_histograms_dev(df)
    plot_joint_shrinkage(df)
    # plot_joint_shrinkage_ref(df)
    # plot_pith_position_mosaic(df)
    # plot_node_mosaic(df,xvar="x")
    # plot_node_mosaic(df,xvar="y")
    # plot_lam5_comparison_mosaic(df)
    
    # plot_scatter_dev_vs_shrink(df)

    print("analysis complete.")

if __name__ == "__main__":
    main()
