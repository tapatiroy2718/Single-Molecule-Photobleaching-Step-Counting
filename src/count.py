"""
count.py — turn detected steps into a number of dyes.

Two ways to count:
  naive    : the number of downward steps. Fails when two dyes bleach in the
             same frame (one step, two dyes), when a dye blinks (an extra
             down step followed by an up step), or when noise splits one
             step into two.
  corrected: the total drop from the first level to the background, measured
             in units of one dye's brightness, then rounded:
                 N = round((first level - background) / unit)
             A double step counts as two, a blink (down then up) cancels out,
             and a step split in two still adds up to one unit.

The unit (one dye's brightness) is estimated from the LAST step of a trace
(one dye -> background), which has the least shot noise. For a set of traces
the median last step is used, like calibrating brightness on single-dye spots.
"""
import numpy as np


def last_step_height(levels):
    """Drop from the second-last level to the final (background) level."""
    if len(levels) < 2:
        return np.nan
    return levels[-2] - levels[-1]


def count_dyes(levels, unit=None, min_frac=0.5):
    """
    Returns (naive_count, corrected_count).
    For the naive count, steps smaller than `min_frac` of a unit are ignored as noise.
    """
    if len(levels) < 2:
        return 0, 0
    unit = last_step_height(levels) if unit is None else unit
    if not np.isfinite(unit) or unit <= 0:
        return 0, 0
    diffs = np.diff(levels)                      # negative = drop
    naive = int(np.sum(diffs <= -min_frac * unit))
    corrected = int(max(0, np.round((levels[0] - levels[-1]) / unit)))
    return naive, corrected


def population_unit(level_sets):
    """Median last-step height over many traces = brightness of one dye."""
    vals = [last_step_height(lv) for lv in level_sets]
    vals = [v for v in vals if np.isfinite(v) and v > 0]
    return float(np.median(vals)) if vals else np.nan
