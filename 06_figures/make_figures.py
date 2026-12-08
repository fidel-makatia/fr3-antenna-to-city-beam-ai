"""Figures 2-4 (figure 0 = scene plan from 02_scene/render_scene.py, figure 1 = antenna from 01_antenna/check_pattern.py).

fig2_coverage   SINR maps 3.6 GHz vs 7.5 GHz (HFSS array) over the Austin streets + SINR CDFs of all 3 cases
fig3_beam_ai    probability of finding the best beam and mean power loss vs number of beams measured
fig4_mismatch   textbook-trained vs real-antenna model, fine-tuning with a little real data

Run:  python 06_figures/make_figures.py
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import load_config, load_json, p  # noqa: E402
from common.plotstyle import ACCENT, DARK, GREY, LIGHT, caption, style, watermark  # noqa: E402

CMAP = LinearSegmentedColormap.from_list("acc", ["#FFF7ED", "#FDBA74", ACCENT, "#431407"])
SRC = "Sionna RT ray tracing; buildings: City of Austin 2013 footprints + OpenStreetMap; simulation, not measurements."


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(p(f"06_figures/{name}.{ext}"), dpi=180)
    plt.close(fig)
    print("saved", name)


def fig_coverage(cfg):
    sd = p(cfg["scene"]["dir"])
    fp = gpd.read_file(sd / "buildings.geojson")
    st = gpd.read_file(sd / "streets.geojson")
    sites = load_json("03_coverage/sites.json")
    cases = {c["id"]: c for c in cfg["cases"]}
    show = ["c1_3p6_tr38901", "c3_7p5_hfss"]
    stats = load_json("03_coverage/coverage_stats.json")["cases"]
    fig = plt.figure(figsize=(17, 6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=0.25)
    hs = cfg["area"]["half_size_m"]
    for i, cid in enumerate(show):
        ax = fig.add_subplot(gs[0, i])
        d = np.load(p(f"03_coverage/{cid}.npz"))
        v = np.where(d["outdoor"], d["sinr_db"], np.nan)
        v = np.where(np.isfinite(v), v, -10)
        v = np.where(d["outdoor"], v, np.nan)
        im = ax.imshow(v, origin="lower", extent=[d["xs"][0] - 2, d["xs"][-1] + 2, d["ys"][0] - 2, d["ys"][-1] + 2],
                       cmap=CMAP, vmin=-10, vmax=40, interpolation="nearest")
        fp.plot(ax=ax, color="#D1D5DB", edgecolor="white", linewidth=0.3)
        st.plot(ax=ax, color=DARK, linewidth=0.4, alpha=0.35)
        for s in sites:
            ax.plot(s["x"], s["y"], "^", ms=10, color=DARK, mec="white", mew=1)
        s_ = stats[cid]["street"]
        ax.set_title(f"{cases[cid]['label']}\nstreets >= 20 dB SINR: {s_['pct_sinr_ge_20dB']:.0f}%  |  "
                     f"5th pct: {s_['p5_sinr_db']:.0f} dB", fontsize=11)
        ax.set(xlim=(-hs, hs), ylim=(-hs, hs), aspect="equal", xticks=[], yticks=[], xlabel="", ylabel="")
        ax.plot([hs - 120, hs - 20], [-hs + 15, -hs + 15], color=DARK, lw=3)
        ax.text(hs - 70, -hs + 22, "100 m", ha="center", fontsize=9, color=DARK)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cax = fig.add_axes([0.08, 0.04, 0.5, 0.025])
    fig.colorbar(im, cax=cax, orientation="horizontal", label="Downlink SINR (dB), best beam, full load")

    ax = fig.add_subplot(gs[0, 2])
    colors = {"c1_3p6_tr38901": GREY, "c2_7p5_tr38901": DARK, "c3_7p5_hfss": ACCENT}
    styles = {"c1_3p6_tr38901": "--", "c2_7p5_tr38901": ":", "c3_7p5_hfss": "-"}
    for c in cfg["cases"]:
        d = np.load(p(f"03_coverage/{c['id']}.npz"))
        v = d["sinr_db"][d["street"]]
        v = np.sort(np.where(np.isfinite(v), v, -20))
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), styles[c["id"]], color=colors[c["id"]], lw=2.2, label=c["label"])
    ax.set(xlim=(-10, 50), ylim=(0, 1), xlabel="SINR on street cells (dB)", ylabel="CDF", title="All three cases")
    ax.legend(loc="upper left")
    fig.suptitle("Downtown Austin: today's 3.6 GHz vs the 7.5 GHz (FR3) array", x=0.01, ha="left",
                 fontsize=14, fontweight="bold", y=1.02)
    caption(fig, SRC + " 3 rooftop sites x 3 sectors, 46 dBm per sector, NF 7 dB, interference = beam-averaged power "
                 "of all other sectors. Grey = buildings, triangles = sites.", y=-0.08)
    if cfg["antenna"]["placeholder"]:
        watermark(fig)
    save(fig, "fig2_coverage")


def fig_beam_ai(cfg, res):
    M = res["methods"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
    series = [("mlp_setb", "AI: 8 wide beams -> MLP", ACCENT, "-", "o"),
              ("gbt_setb", "AI: 8 wide beams -> boosted trees", ACCENT, "--", "s"),
              ("mlp_position", "AI: position -> MLP", DARK, "-", "o"),
              ("knn_position", "Nearest-neighbour beam map", DARK, ":", "^"),
              ("random", "Random beams", GREY, "-", None)]
    for key, lab, col, ls, mk in series:
        r = M[key]
        axs[0].plot(r["overhead_beams"], np.array(r["topk_acc"]) * 100, ls, color=col, marker=mk, ms=5, lw=2, label=lab)
        axs[1].plot(r["overhead_beams"], r["loss_mean_db"], ls, color=col, marker=mk, ms=5, lw=2, label=lab)
    h = M["hierarchical"]
    for ax, val in ((axs[0], h["acc"] * 100), (axs[1], h["loss_mean_db"])):
        ax.plot(h["overhead_mean_beams"], val, "D", color=GREY, mec=DARK, ms=9, label="Hierarchical sweep (no AI)")
        ax.axvline(64, color=LIGHT, lw=1)
    axs[0].annotate("Exhaustive sweep:\n64 beams, 100%", (64, 100), xytext=(40, 72), fontsize=9, color=DARK,
                    arrowprops=dict(arrowstyle="->", color=GREY))
    axs[0].set(xlabel="Beams measured per decision", ylabel="Best beam found (%)", ylim=(0, 102), xlim=(0, 66),
               title="Finding the best of 64 beams")
    rl = M["random"]["loss_mean_db"]
    axs[1].set(xlabel="Beams measured per decision", ylabel="Mean loss vs best beam (dB)", xlim=(0, 66), ylim=(0, 3),
               title="Power lost by not sweeping everything")
    axs[1].text(20, 2.6, f"Random beams: {rl[-1]:.0f}-{rl[0]:.0f} dB loss (off scale)", fontsize=9, color=GREY)
    axs[0].legend(loc="lower right", fontsize=9)
    fig.suptitle("AI beam selection at 7.5 GHz, test streets never seen in training", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    caption(fig, f"{res['n_train']} training / {res['n_test']} test users, split by street segment. "
                 f"AI with wide beams: 8 wide beams + k predicted narrow beams measured. " + SRC)
    if res["placeholder_pattern"]:
        watermark(fig)
    fig.tight_layout()
    save(fig, "fig3_beam_ai")


def fig_mismatch(cfg, res):
    R = res["mismatch"]["f_setb"]
    fr = [int(f * 100) for f in cfg["beam_ai"]["finetune_fractions"]]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axs[0]
    keys = ["ideal->ideal", "ideal->real", "real->real"]
    labels = ["Train textbook\ntest textbook", "Train textbook\ntest real antenna", "Train real\ntest real"]
    vals = [R[k]["topk_acc"][0] * 100 for k in keys]
    bars = ax.bar(labels, vals, color=[GREY, ACCENT, DARK], width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set(ylabel="Top-1 accuracy (%)", ylim=(0, 105), title="Does a model trained on the textbook antenna transfer?")
    ax.grid(axis="x", visible=False)

    ax = axs[1]
    ft = [R[f"ideal+ft{f}%->real"]["topk_acc"][0] * 100 for f in fr]
    sc = [R[f"scratch{f}%->real"]["topk_acc"][0] * 100 for f in fr]
    ax.plot(fr, ft, "-o", color=ACCENT, lw=2.4, label="Textbook model fine-tuned on real data")
    ax.plot(fr, sc, "--s", color=GREY, lw=2, label="Trained from scratch on the same real data")
    ax.axhline(R["real->real"]["topk_acc"][0] * 100, color=DARK, lw=1.2, ls=":", label="Full real training set")
    ax.axhline(R["ideal->real"]["topk_acc"][0] * 100, color=ACCENT, lw=1.2, ls=":", label="No real data (textbook only)")
    ax.set(xlabel="Real-antenna training data used (% of training set)", ylabel="Top-1 accuracy (%)",
           title="Recovering with a little real data", xticks=fr)
    ax.legend(loc="lower right", fontsize=9)
    fig.suptitle("Textbook antenna vs the real (HFSS + radome) antenna", x=0.01, ha="left", fontsize=14, fontweight="bold")
    caption(fig, "Input: 8 wide-beam measurements; output: best of 64 narrow beams. Same users and ray tracing for both antennas. " + SRC)
    if res["placeholder_pattern"]:
        watermark(fig)
    fig.tight_layout()
    save(fig, "fig4_mismatch")


def main():
    cfg = load_config()
    style()
    res = load_json("05_beam_ai/results.json")
    fig_coverage(cfg)
    fig_beam_ai(cfg, res)
    fig_mismatch(cfg, res)


if __name__ == "__main__":
    main()
