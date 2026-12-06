"""
simulate.py — photobleaching traces with known numbers of fluorescent dyes.

Biology in one paragraph:
A protein complex is labelled with one dye per subunit and imaged as a single
spot. Each dye shines until light destroys it (photobleaching), at a random
time. So the spot's brightness falls in steps, one per dye, until only the
background is left. Counting the steps tells you how many dyes were there.

Model (intensity in units of one dye's brightness, background removed):
  - N subunits; each carries a working dye with probability p (labelling)
  - each dye bleaches at a random frame, exponential with mean `mean_bleach`
  - optional blinking: a dye can switch off for a few frames and come back
  - noise grows with brightness, like photon (shot) noise:
        sd(level) = sigma1 * sqrt((alpha + level) / (alpha + 1))
    so sigma1 is the noise when ONE dye is on, and SNR = 1 / sigma1
    (one dye's step height divided by the noise at that level).
    alpha = background + camera noise, in units of one dye (default 1).
"""
import numpy as np


def simulate_trace(n_subunits, snr=6.0, n_frames=400, mean_bleach=60.0,
                   label_p=1.0, blink_rate=0.0, blink_len=4.0, alpha=1.0, rng=None):
    """
    Returns
    -------
    trace       : intensity per frame (1.0 = one dye)
    truth       : dict with n_dyes (dyes actually present), bleach_frames, clean trace
    """
    rng = np.random.default_rng() if rng is None else rng
    n_dyes = int(rng.binomial(n_subunits, label_p)) if label_p < 1 else int(n_subunits)
    bleach = np.floor(rng.exponential(mean_bleach, n_dyes)).astype(int) + 1   # frame each dye goes dark

    on = np.zeros((n_dyes, n_frames), dtype=float)
    for d in range(n_dyes):
        on[d, :min(bleach[d], n_frames)] = 1.0
        if blink_rate > 0:
            t = 0
            while t < min(bleach[d], n_frames):
                if rng.random() < blink_rate:
                    length = 1 + int(rng.geometric(1 / blink_len))
                    on[d, t:min(t + length, bleach[d])] = 0.0
                    t += length
                t += 1
    clean = on.sum(axis=0)
    sigma1 = 1.0 / snr
    sd = sigma1 * np.sqrt((alpha + clean) / (alpha + 1.0))
    trace = clean + sd * rng.standard_normal(n_frames)
    return trace, {"n_dyes": n_dyes, "bleach_frames": np.sort(bleach), "clean": clean}


def simulate_set(n_subunits, n_traces, seed=0, **kw):
    """Many traces with the same settings. Returns list of (trace, truth)."""
    rng = np.random.default_rng(seed)
    return [simulate_trace(n_subunits, rng=rng, **kw) for _ in range(n_traces)]


if __name__ == "__main__":
    tr, truth = simulate_trace(4, snr=6, rng=np.random.default_rng(1))
    print("dyes:", truth["n_dyes"], "bleach frames:", truth["bleach_frames"])
