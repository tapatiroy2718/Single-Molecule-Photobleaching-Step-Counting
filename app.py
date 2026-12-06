"""
app.py — interactive dashboard for photobleaching step counting.

Run locally:   streamlit run app.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from simulate import simulate_trace, simulate_set
from detect import pelt_steps, ttest_steps, levels_from_steps
from count import count_dyes, population_unit
from evaluate import accuracy, fit_truncated_binomial

RESULTS = os.path.join(ROOT, "results")
BLUE, ORANGE, GREY = "#2a7ab9", "#d9622b", "#9a9a9a"

st.set_page_config(page_title="Photobleaching Step Counting", layout="wide")
st.title("Counting molecules by photobleaching steps")
st.caption("Each fluorescent dye bleaches in one step, so a spot's brightness falls in steps. "
           "Counting them tells you how many subunits a protein complex has.")

tab_one, tab_many, tab_results = st.tabs(["1 · One spot", "2 · Many spots", "3 · Saved results"])

with tab_one:
    st.subheader("Simulate one spot and count its dyes")
    c1, c2, c3 = st.columns(3)
    n_sub = c1.slider("Subunits in the complex (N)", 1, 10, 4)
    snr = c1.slider("Signal-to-noise ratio (one dye / noise SD)", 1.0, 12.0, 6.0, 0.5)
    label_p = c2.slider("Labelling probability p", 0.5, 1.0, 1.0, 0.05)
    blink = c2.slider("Blinking rate (per frame)", 0.0, 0.05, 0.0, 0.005, format="%.3f")
    method = c3.radio("Step detection method", ["PELT", "t-test"], horizontal=True)
    seed = c3.number_input("Random seed", 0, 9999, 3)

    tr, truth = simulate_trace(n_sub, snr=snr, label_p=label_p, blink_rate=blink,
                               rng=np.random.default_rng(int(seed)))
    steps = pelt_steps(tr) if method == "PELT" else ttest_steps(tr)
    lv, edges = levels_from_steps(tr, steps)
    naive, corr = count_dyes(lv, unit=1.0)

    m = st.columns(4)
    m[0].metric("Dyes actually present", truth["n_dyes"],
                help="Can be fewer than N when labelling is incomplete")
    m[1].metric("Naive count (downward steps)", naive, delta=naive - truth["n_dyes"], delta_color="off")
    m[2].metric("Corrected count (total drop)", corr, delta=corr - truth["n_dyes"], delta_color="off")
    early = int(np.sum(truth["bleach_frames"] < 3))
    m[3].metric("Dyes bleached in first 3 frames", early,
                help="These bleach before a step can be seen, so they are usually missed")

    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.plot(tr, color="#bdbdbd", lw=0.8, label="trace")
    ax.plot(truth["clean"], color=GREY, lw=1, ls=":", label="true signal")
    ax.plot(np.repeat(lv, np.diff(edges)), color=ORANGE, lw=1.6, label=f"step fit ({method})")
    ax.set(xlabel="frame", ylabel="intensity (units of one dye)")
    ax.legend(loc="upper right", fontsize=8)
    last = int(min(len(tr), max(edges[-2] + 60, 120)))
    ax.set_xlim(0, last)
    st.pyplot(fig)
    plt.close(fig)
    st.markdown("Try: raise N with a low SNR (steps blur), add blinking (the naive count overshoots), "
                "or lower p (fewer dyes than subunits).")


@st.cache_data(show_spinner="Simulating spots…")
def many_spots(n_sub, snr, label_p, blink, n_spots, method):
    data = simulate_set(n_sub, n_spots, seed=11, snr=snr, label_p=label_p, blink_rate=blink)
    f = pelt_steps if method == "PELT" else ttest_steps
    levels = [levels_from_steps(t, f(t))[0] for t, _ in data]
    unit = population_unit(levels)
    counts = [count_dyes(l, unit=unit) for l in levels]
    df = pd.DataFrame({"true": [t["n_dyes"] for _, t in data],
                       "naive": [c[0] for c in counts], "corrected": [c[1] for c in counts]})
    return df, unit


with tab_many:
    st.subheader("Count many spots and recover the complex's stoichiometry")
    c1, c2, c3 = st.columns(3)
    n_sub2 = c1.slider("True subunits N", 1, 8, 4, key="n2")
    snr2 = c1.slider("SNR", 1.0, 12.0, 8.0, 0.5, key="snr2")
    p2 = c2.slider("Labelling probability p", 0.5, 1.0, 0.8, 0.05, key="p2")
    blink2 = c2.slider("Blinking rate", 0.0, 0.05, 0.0, 0.005, format="%.3f", key="b2")
    n_spots = c3.slider("Number of spots", 100, 1000, 400, 100)
    method2 = c3.radio("Method", ["PELT", "t-test"], horizontal=True, key="m2")

    df, unit = many_spots(n_sub2, snr2, p2, blink2, n_spots, method2)
    seen = df[df["true"] >= 1]
    fit = fit_truncated_binomial(seen["corrected"].to_numpy()) if seen["corrected"].max() >= 1 else None

    m = st.columns(5)
    m[0].metric("Visible spots", len(seen))
    m[1].metric("Naive accuracy", f"{accuracy(seen['true'], seen['naive']):.0%}")
    m[2].metric("Corrected accuracy", f"{accuracy(seen['true'], seen['corrected']):.0%}")
    m[3].metric("Mean count", f"{seen['corrected'].mean():.2f}", help="Lower than N when labelling is incomplete")
    if fit:
        m[4].metric("Binomial fit", f"N = {fit['N']}, p = {fit['p']:.2f}")

    left, right = st.columns(2)
    with left:
        ks = np.arange(0, 11)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.bar(ks - 0.2, [np.mean(seen["true"] == k) for k in ks], width=0.4, color=GREY, label="true dyes")
        ax.bar(ks + 0.2, [np.mean(seen["corrected"] == k) for k in ks], width=0.4, color=BLUE, label="counted")
        ax.set(xlabel="dyes per spot", ylabel="share of spots", xticks=ks)
        ax.legend(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        st.markdown(f"Estimated one-dye brightness (median last step): **{unit:.2f}** (true value 1.00).")
        st.markdown("The binomial fit uses only the counts. It recovers how many subunits the complex "
                    "has even when not every subunit carries a working dye, which a plain average cannot do.")

with tab_results:
    st.subheader("Results from the full analysis (`bash run_all.sh`)")
    for name, cap in [("04_accuracy_vs_N.png", "Experiment 3: why large complexes are hard to count"),
                      ("03_accuracy_vs_snr.png", "Experiment 2: accuracy vs signal-to-noise ratio"),
                      ("05_binomial_fit.png", "Experiment 4: recovering stoichiometry"),
                      ("06_pelt_vs_ttest.png", "Experiment 5: PELT vs t-test step finder")]:
        path = os.path.join(RESULTS, "figures", name)
        if os.path.exists(path):
            st.image(path, caption=cap, width="stretch")
