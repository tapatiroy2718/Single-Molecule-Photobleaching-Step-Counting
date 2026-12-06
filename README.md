# Single-Molecule Photobleaching Step Counting

**Question:** How accurately can the number of fluorescent dyes in a spot be counted from its
photobleaching trace, and what causes miscounts?

Each dye bleaches in a single step, so a labelled protein complex's brightness falls in steps.
Counting the steps gives the number of labelled subunits (the complex's stoichiometry). This
project simulates traces with known answers, detects the steps, counts the dyes, and measures
where and why counting fails.

## Key findings

1. **Counting steps fails for large complexes; measuring the total drop works.** At SNR 8, the
   naive count (number of downward steps) was right for 98.5% of 1-dye traces but only 23.8% of
   10-dye traces. Dividing the total intensity drop by one dye's brightness raised 10-dye accuracy
   to 81.3%.
2. **The main remaining error is dead time, not noise.** Dyes that bleach in the first 3 frames never
   form a visible step. Excluding those traces, corrected accuracy stays at 98–100% for every N from
   1 to 10. The share of traces affected grows from 3.7% (N = 1) to 29.5% (N = 10).
3. **Noise sets a floor.** Accuracy for N = 3 rises from 48% at SNR 1 to 91% at SNR 3 and levels off
   at about 95–96% from SNR 6.
4. **A binomial fit recovers the true stoichiometry.** With 4 subunits and only 60–100% labelling,
   the mean count was 2.4–3.9, but a zero-truncated binomial fit returned N = 4 in all 15 runs and
   the labelling probability within 0.01–0.02 of the truth.
5. **PELT beats a classic t-test step finder.** For N = 3, PELT reached 83% accuracy at SNR 2 and
   96% at SNR 8; the sliding-window t-test reached 31% and 76%.
6. **Blinking breaks the naive count.** With 2% blinking per frame (N = 3, SNR 8), naive accuracy fell
   to 18% while the corrected count kept 82%, because a blink's down and up steps cancel.

## Model

| Setting | Default | Meaning |
|---|---|---|
| N | 1–10 | subunits per complex |
| p | 1.0 | probability a subunit carries a working dye |
| bleaching | exponential, mean 60 frames | time until each dye bleaches |
| frames | 400 | trace length |
| SNR | 1–10 | one dye's step height / noise SD at one-dye level |
| noise | sd ∝ √(1 + level) | grows with brightness, like photon shot noise |
| blinking | 0–4% per frame | dye switches off for a few frames, then back on |

Intensity is in units of one dye, background removed.

## Pipeline

```
simulate.py → detect.py → count.py → evaluate.py → experiments.py → results/
```

- **Step detection:** penalised changepoints with a least-squares cost (penalty 3σ² ln n), computed
  with `ruptures.KernelCPD(kernel="linear")`. This gives the same result as
  `Pelt(model="l2", jump=1)` (checked on 30 test traces) about 1,000× faster. Comparison: a
  sliding-window t-test (window 6 frames, threshold 4 standard errors).
- **Noise:** MAD of first differences / √2.
- **One-dye brightness:** median height of the last step across all traces.
- **Counts:** naive = number of drops of at least half a unit; corrected = round(total drop / unit).
- **Stoichiometry:** maximum-likelihood fit of a zero-truncated binomial (spots with no dye are
  invisible) over N = 1–12 and p = 0.05–1.
- Each setting: 200 traces × 3 random seeds (600 spots × 3 seeds for the binomial fit).

## Figures (`results/figures/`)

| File | Shows |
|---|---|
| `01_example_traces.png` | traces for 1, 3, 6 dyes and a blinking trace, with step fits |
| `02_confusion_matrices.png` | true vs counted N, naive and corrected (N = 1–6, SNR 8) |
| `03_accuracy_vs_snr.png` | accuracy vs SNR for N = 1–6 |
| `04_accuracy_vs_N.png` | accuracy vs N and the causes: simultaneous and early bleaching |
| `05_binomial_fit.png` | counted distribution with fitted binomial; recovered p vs true p |
| `06_pelt_vs_ttest.png` | PELT vs t-test step finder |

Numbers behind each figure are in `results/*.csv`.

## Run it

```bash
pip install -r requirements.txt
bash run_all.sh          # about 1 minute
streamlit run app.py     # interactive dashboard
```

The dashboard has three tabs: **One spot** (change N, SNR, labelling and blinking and watch the
counts), **Many spots** (count a population and fit its stoichiometry), and **Saved results**.

## Limitations

- Simulated data only. Real traces also have background drift, uneven illumination and
  photophysics beyond simple blinking.
- Noise is Gaussian with a shot-noise-like variance, not a full camera model (EMCCD gain, Poisson
  statistics at low photon counts).
- The one-dye brightness is assumed the same for every dye; real dyes vary.
- The corrected count needs a good brightness calibration; a 10% error in the unit shifts counts
  for large N.

## Next steps

- [ ] Apply the pipeline to real photobleaching movies (e.g. the JIM suite's example TIFF stacks):
      extract spot traces, subtract background, count.
- [ ] Compare with the published `quickpbsa` package on the same simulated traces.
- [ ] Reduce dead time: correct for dyes bleached before the first frame using the exponential
      bleaching model.
- [ ] Add a hidden Markov model step finder.

## References

- Hummert, J. et al. (2021). Photobleaching step analysis for robust determination of protein
  complex stoichiometries. *Molecular Biology of the Cell*, 32(21), ar35.
- Killick, R., Fearnhead, P. & Eckley, I. A. (2012). Optimal detection of changepoints with a linear
  computational cost. *JASA*, 107(500), 1590–1598.
- Truong, C., Oudre, L. & Vayatis, N. (2020). Selective review of offline change point detection
  methods. *Signal Processing*, 167, 107299 (ruptures).
