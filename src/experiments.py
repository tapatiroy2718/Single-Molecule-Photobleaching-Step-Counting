"""
experiments.py — runs experiments 1–5 and writes figures + CSVs to results/.

  1. Clean data: does the pipeline count correctly?           (examples + confusion matrix)
  2. How does accuracy fall with noise?                         (accuracy vs SNR, per N)
  3. Are large complexes harder to count, and why?              (accuracy vs N: naive, corrected,
                                                                  and without early-bleaching dyes)
  4. Does a binomial fit recover subunit number and labelling?  (fit vs truth for p = 0.6–1.0)
  5. PELT vs a classic t-test step finder                       (accuracy vs SNR)
  + blinking check

Usage:  python src/experiments.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binom

sys.path.insert(0, os.path.dirname(__file__))
from simulate import simulate_set, simulate_trace
from detect import pelt_steps, ttest_steps, levels_from_steps
from count import count_dyes, population_unit
from evaluate import accuracy, confusion, fit_truncated_binomial

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
SEEDS = (0, 1, 2)
N_TRACES = 200
DEAD_FRAMES = 3          # = min_size: a dye bleaching before this frame cannot form its own step
BLUE, ORANGE, GREY = "#2a7ab9", "#d9622b", "#8a8a8a"
STEP = {"pelt": pelt_steps, "ttest": ttest_steps}


def analyse(data, method="pelt"):
    """Detect steps and count dyes for a list of (trace, truth). Returns a DataFrame."""
    f = STEP[method]
    levels = [levels_from_steps(tr, f(tr))[0] for tr, _ in data]
    unit = population_unit(levels)
    rows = []
    for (tr, truth), lv in zip(data, levels):
        naive, corr = count_dyes(lv, unit=unit)
        rows.append({"true": truth["n_dyes"], "naive": naive, "corrected": corr,
                     "early_bleach": bool(np.any(truth["bleach_frames"] < DEAD_FRAMES)),
                     "simultaneous": bool(len(truth["bleach_frames"]) > 1 and
                                          np.any(np.diff(truth["bleach_frames"]) == 0))})
    df = pd.DataFrame(rows)
    df.attrs["unit"] = unit
    return df


def grid(n_values, snr_values, method="pelt", **kw):
    rows = []
    for snr in snr_values:
        for n in n_values:
            for seed in SEEDS:
                df = analyse(simulate_set(n, N_TRACES, seed=seed * 1000 + n, snr=snr, **kw), method)
                clean = df[~df["early_bleach"]]
                rows.append({"snr": snr, "N": n, "seed": seed, "method": method,
                             "acc_naive": accuracy(df["true"], df["naive"]),
                             "acc_corrected": accuracy(df["true"], df["corrected"]),
                             "acc_corrected_no_early": accuracy(clean["true"], clean["corrected"]),
                             "share_early_bleach": df["early_bleach"].mean(),
                             "share_simultaneous": df["simultaneous"].mean(),
                             "share_undercount": float(np.mean(df["corrected"] < df["true"])),
                             "share_overcount": float(np.mean(df["corrected"] > df["true"]))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- experiment 1
def exp1():
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), sharex=True)
    cases = [(1, 8, 0.0, "1 dye"), (3, 8, 0.0, "3 dyes"), (6, 8, 0.0, "6 dyes"), (3, 8, 0.03, "3 dyes, with blinking")]
    for ax, (n, snr, blink, title) in zip(axes.flat, cases):
        while True:   # pick an example without dyes bleaching in the dead time, so the figure shows clean steps
            tr, truth = simulate_trace(n, snr=snr, blink_rate=blink, rng=rng)
            if truth["n_dyes"] == n and np.all(truth["bleach_frames"] >= 5) and truth["bleach_frames"].max() < 330:
                if blink == 0 or np.any(np.diff(truth["clean"]) > 0):
                    break
        steps = pelt_steps(tr)
        lv, edges = levels_from_steps(tr, steps)
        naive, corr = count_dyes(lv, unit=1.0)
        fit = np.repeat(lv, np.diff(edges))
        ax.plot(tr, color="#b8b8b8", lw=0.8, label="trace")
        ax.plot(fit, color=ORANGE, lw=1.6, label="step fit (PELT)")
        ax.set_title(f"{title}: naive count {naive}, corrected {corr} (true {truth['n_dyes']})", fontsize=10)
        ax.set_ylabel("intensity (units of one dye)")
        ax.set_xlim(0, 340)
    for ax in axes[1]:
        ax.set_xlabel("frame")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Example photobleaching traces (SNR 8)", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "01_example_traces.png"), dpi=150); plt.close(fig)

    # confusion matrices, N = 1..6, SNR 8
    frames = []
    for n in range(1, 7):
        for seed in SEEDS:
            frames.append(analyse(simulate_set(n, N_TRACES, seed=seed * 1000 + n, snr=8)))
    df = pd.concat(frames)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, col, name in [(axes[0], "naive", "Naive (number of downward steps)"),
                          (axes[1], "corrected", "Corrected (total drop / one-dye brightness)")]:
        cm = confusion(df["true"], df[col], 8)[1:7, 0:9]
        frac = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(frac.shape[0]):
            for j in range(frac.shape[1]):
                if cm[i, j]:
                    ax.text(j, i, f"{frac[i, j]:.0%}", ha="center", va="center", fontsize=8,
                            color="white" if frac[i, j] > 0.6 else "black")
        ax.set(xticks=range(9), yticks=range(6), yticklabels=range(1, 7),
               xlabel="counted N", ylabel="true N",
               title=f"{name}\naccuracy {accuracy(df['true'], df[col]):.0%}")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "02_confusion_matrices.png"), dpi=150); plt.close(fig)
    res = {"acc_naive": accuracy(df["true"], df["naive"]), "acc_corrected": accuracy(df["true"], df["corrected"])}
    print(f"\n[1] SNR 8, N=1-6: naive accuracy {res['acc_naive']:.3f}, corrected {res['acc_corrected']:.3f}")
    return res


# ---------------------------------------------------------------- experiment 2
def exp2():
    snrs = [1, 1.5, 2, 3, 4, 6, 8, 10]
    g = grid(range(1, 7), snrs)
    g.to_csv(os.path.join(OUT, "exp2_accuracy_vs_snr.csv"), index=False)
    s = g.groupby(["N", "snr"])["acc_corrected"].mean().unstack("N")
    print("\n[2] Corrected accuracy vs SNR (rows SNR, cols N):\n", s.round(2).to_string())
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, n in enumerate(s.columns):
        ax.plot(s.index, s[n], "o-", color=BLUE, alpha=0.3 + 0.7 * i / (len(s.columns) - 1), label=f"N = {n}")
    ax.set(xlabel="SNR (one-dye step / noise SD)", ylabel="counting accuracy", ylim=(0, 1.02),
           title="Accuracy rises with SNR and falls with N (PELT, corrected count)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "03_accuracy_vs_snr.png"), dpi=150); plt.close(fig)
    return s


# ---------------------------------------------------------------- experiment 3
def exp3():
    g = grid(range(1, 11), [8])
    g.to_csv(os.path.join(OUT, "exp3_accuracy_vs_N.csv"), index=False)
    s = g.groupby("N").mean(numeric_only=True)
    print("\n[3] SNR 8, accuracy vs N:\n", s[["acc_naive", "acc_corrected", "acc_corrected_no_early",
                                              "share_early_bleach", "share_simultaneous",
                                              "share_undercount", "share_overcount"]].round(3).to_string())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axes[0]
    ax.plot(s.index, s["acc_naive"], "o-", color=GREY, label="naive: number of downward steps")
    ax.plot(s.index, s["acc_corrected"], "o-", color=BLUE, label="corrected: total drop / unit")
    ax.plot(s.index, s["acc_corrected_no_early"], "s--", color=BLUE, alpha=0.6,
            label=f"corrected, traces with no dye bleaching in first {DEAD_FRAMES} frames")
    ax.set(xlabel="true number of dyes N", ylabel="counting accuracy", ylim=(0, 1.02),
           title="Large complexes: counting steps fails, total drop holds up")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(s.index, s["share_simultaneous"], "o-", color=GREY, label="two dyes bleach in the same frame")
    ax.plot(s.index, s["share_early_bleach"], "o-", color=ORANGE, label=f"a dye bleaches in the first {DEAD_FRAMES} frames")
    ax.set(xlabel="true number of dyes N", ylabel="share of traces", ylim=(0, 1.02),
           title="Why: more dyes, more coincidences")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "04_accuracy_vs_N.png"), dpi=150); plt.close(fig)
    return s


# ---------------------------------------------------------------- experiment 4
def exp4(true_n=4, snr=8, n_spots=600):
    rows, hist_case = [], None
    for p in [0.6, 0.7, 0.8, 0.9, 1.0]:
        for seed in SEEDS:
            df = analyse(simulate_set(true_n, n_spots, seed=seed * 7 + int(p * 100), snr=snr, label_p=p))
            seen = df[df["true"] >= 1]                      # spots with no working dye are invisible
            fit = fit_truncated_binomial(seen["corrected"].to_numpy())
            rows.append({"p_true": p, "seed": seed, "N_fit": fit["N"], "p_fit": fit["p"],
                         "mean_count": seen["corrected"].mean(), "n_spots": len(seen)})
            if p == 0.8 and seed == 0:
                hist_case = (seen["corrected"].to_numpy(), fit)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(OUT, "exp4_binomial_fit.csv"), index=False)
    s = r.groupby("p_true").agg(N_fit_mean=("N_fit", "mean"), N_fit_all=("N_fit", lambda v: list(v)),
                                p_fit=("p_fit", "mean"), mean_count=("mean_count", "mean"))
    print(f"\n[4] True N = {true_n}, SNR {snr}: binomial fit\n", s.round(3).to_string())

    counts, fit = hist_case
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    ks = np.arange(1, 9)
    obs = np.array([np.mean(counts == k) for k in ks])
    ax.bar(ks, obs, color=GREY, alpha=0.8, label="counted N per spot")
    pmf = binom.pmf(ks, fit["N"], fit["p"]) / (1 - binom.pmf(0, fit["N"], fit["p"]))
    ax.plot(ks, pmf, "o-", color=BLUE, label=f"fitted binomial: N = {fit['N']}, p = {fit['p']:.2f}")
    ax.set(xlabel="counted dyes per spot", ylabel="share of spots",
           title=f"True complex has {true_n} subunits, labelling p = 0.80;\nthe average count is only {counts.mean():.2f}")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(s.index, s.index, "--", color=GREY, label="perfect recovery")
    ax.plot(s.index, s["p_fit"], "o-", color=BLUE, label="fitted labelling p")
    for p_true, row in s.iterrows():
        ax.annotate(f"N = {'/'.join(str(v) for v in row['N_fit_all'])}", (p_true, row["p_fit"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=8, color=BLUE)
    ax.set(xlabel="true labelling probability p", ylabel="fitted p",
           title="The fit recovers p, and N = 4 when labelling is incomplete")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "05_binomial_fit.png"), dpi=150); plt.close(fig)
    return s


# ---------------------------------------------------------------- experiment 5
def exp5(n=3):
    snrs = [1, 1.5, 2, 3, 4, 6, 8, 10]
    g = pd.concat([grid([n], snrs, "pelt"), grid([n], snrs, "ttest")])
    g.to_csv(os.path.join(OUT, "exp5_pelt_vs_ttest.csv"), index=False)
    s = g.groupby(["method", "snr"])["acc_corrected"].mean().unstack("method")
    print(f"\n[5] N = {n}, corrected accuracy, PELT vs t-test:\n", s.round(3).to_string())
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.plot(s.index, s["pelt"], "o-", color=BLUE, label="PELT (penalised changepoints)")
    ax.plot(s.index, s["ttest"], "s-", color=GREY, label="sliding-window t-test (w = 6, 4 SE)")
    ax.set(xlabel="SNR", ylabel="counting accuracy", ylim=(0, 1.02),
           title=f"PELT counts more accurately than a t-test step finder (N = {n})")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "06_pelt_vs_ttest.png"), dpi=150); plt.close(fig)
    return s


def blinking_check(n=3, snr=8):
    rows = []
    for rate in [0.0, 0.01, 0.02, 0.04]:
        for seed in SEEDS:
            df = analyse(simulate_set(n, N_TRACES, seed=seed, snr=snr, blink_rate=rate))
            rows.append({"blink_rate": rate, "acc_naive": accuracy(df["true"], df["naive"]),
                         "acc_corrected": accuracy(df["true"], df["corrected"])})
    s = pd.DataFrame(rows).groupby("blink_rate").mean()
    s.to_csv(os.path.join(OUT, "blinking_check.csv"))
    print(f"\n[+] Blinking, N = {n}, SNR {snr}:\n", s.round(3).to_string())
    return s


if __name__ == "__main__":
    exp1(); exp2(); exp3(); exp4(); exp5(); blinking_check()
    print(f"\nFigures in {os.path.abspath(FIG)}")
