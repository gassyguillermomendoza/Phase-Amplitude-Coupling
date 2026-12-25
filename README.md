# Theta–gamma coupling during wheel and maze running

Does the timing of fast brain activity change when a rat runs through a maze instead of on a wheel? This Python project aligns **192 channels of hippocampal recordings** with movement data, identifies comparable stretches of running, and measures how strongly fast gamma activity follows the slower theta rhythm.

**Finding:** In one recording session, coupling was higher on average on the track, but the difference was concentrated in one lap. The nine matched laps provide **inconclusive evidence** for a difference between conditions.

**Tools:** Python · NumPy · SciPy · PyWavelets · Matplotlib · pytest

[Analysis code](scripts/run_analysis.py) · [Results](results/rec03/summary.json) · [Per-lap data](results/rec03/pairs.csv) · [Original notebook](Final_Project.ipynb)

## What the recordings show

![Nine matched wheel and track measurements. Lap 64 has the largest positive difference. The confidence interval for the mean crosses zero.](results/rec03/comparison.png)

Each line connects two equally long windows from the same lap. On the right, positive values indicate stronger coupling on the track. The diamond marks the mean difference and the horizontal line shows its 95% bootstrap interval.

| Session `rec03` | Corrected modulation index (MI) |
|---|---:|
| Wheel mean | 0.001051 |
| Track mean | 0.002707 |
| Mean difference, track − wheel | +0.001656 |
| 95% paired bootstrap interval | −0.000314 to +0.004600 |
| Median paired difference | +0.000064 |

The two-sided test compared the mean difference with all **512** ways to swap the labels within nine pairs (**p = 0.266**). The much smaller median shows why the individual laps matter: [lap 64](results/rec03/pairs.csv) contributed a difference of +0.012392.

**Scope:** Only 9 of 92 laps had at least two uninterrupted seconds of qualifying movement on the maze arms. After removing wavelet edges, each condition contributed 13.944 seconds. This selection favors longer traversals. Laps are repeated observations from one rat, and nearby laps may be correlated. Speed, posture, and reward proximity also differ between tasks, so the analysis cannot isolate an effect of sensory flow.

## From raw signals to matched laps

| Stage | Implementation |
|---|---|
| [Load and align](scripts/data.py) | Stream the Figshare files, verify byte counts and MD5 checksums, and memory-map interleaved 16-bit recordings. Apply anti-alias filtering and downsample from 1,250 to 250 Hz in channel batches. Check the output duration against behavior. |
| [Identify running](scripts/behavior.py) | Combine wheel markers, wheel speed, maze position, and lap IDs. Match a wheel bout to a later moving arm segment on the same lap. Center and crop both to the shorter duration. |
| [Extract rhythms](scripts/pac.py) | Fit one principal component across all matched windows. Apply a complex Morlet wavelet transform separately to each window. Discard 0.5 s at each edge to limit boundary artifacts. |
| [Measure coupling](scripts/pac.py) | Group mean gamma amplitude (30–80 Hz) into 18 bins of theta phase (8 Hz). Tort MI measures how far that distribution departs from uniform. Subtract the mean MI of 1,000 circular shifts per window to estimate coupling above a time-shifted baseline. |
| [Compare conditions](scripts/run_analysis.py) | Give each lap equal weight. Compute the paired difference, a two-sided label-swap test, and a 95% interval from 10,000 paired bootstrap draws. |

**Inspect the analysis:** [Behavioral alignment](results/rec03/behavior.png) · [Wavelet power and phase–amplitude profiles](results/rec03/signals.png) · [Circular-shift baselines](results/rec03/surrogates.png)

<details>
<summary>Trial selection and figure details</summary>

- **Wheel:** Check both directions. When a marker group has several ordered starts and one end, use the final start. Require section 2 or 3 and wheel speed ≥50 mm/s. The recording contained 92 clockwise groups and no counterclockwise groups.
- **Track:** Use arm sections 4–6, excluding reward ends and wheel intervals. Require speed ≥50 mm/s from position changes over 100 ms. Outbound and return runs can qualify. Keep the pair with the longest shared duration per lap, up to 100 pairs.
- **Quality checks:** The blue and orange bands in the behavior figure mark selected wheel and track windows. The sensors measure different types of motion. The CSV records zero-based start and exclusive stop indices at 250 Hz, before trimming.
- **Signal plots:** Lines show lap means; bands show the middle 50% of laps. Phase bins need at least five samples each. The surrogate plots compare observed raw MI with the means obtained by shifting gamma amplitude relative to theta phase by at least 0.25 s in either direction. Corrected MI can be negative.

</details>

## Reproduce the analysis

Tested with **Python 3.13.7**. From the repository root, create a virtual environment and activate it (`.venv\Scripts\Activate.ps1` in PowerShell, `source .venv/bin/activate` on macOS/Linux).

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m pytest -q
```

The tests run offline using synthetic signals and small fixtures. To reproduce the figures, the first run downloads **3.04 GB** for `rec03`. Allow at least 5 GB of free disk space for the inputs and processed cache.

```bash
python -m scripts.run_analysis --session 3 --fs 250 --seed 42
```

Inputs and the memory-mapped cache go in `data/`. The script writes `summary.json`, `pairs.csv`, and four PNGs to `outputs/rec03/`. Compare them with the [published run](results/rec03/). Use `--cache-dir` or `--output-dir` to change paths. Only session 3 was evaluated here.

## Project history and sources

The [original course notebook](Final_Project.ipynb) preserves the exploratory work. Its saved outputs disagree, the MI function is missing, and a positional argument caused tenfold decimation while the code assumed fivefold. The scripts reproduce the intended sampling rate using SciPy and the channel selection from [TIMBRE’s pinned preprocessing code](https://github.com/beatLaboratory/TIMBRE/blob/afa94b0449b4847bdc8ea1323aeb0c4fcd552056/get_data.py). The corrected recording has **990,200 time points** instead of 495,100. All results above come from the scripts.

- **Data:** Agarwal, Lustig, Lee, Sommer & Pastalkova (2023). [Behavior and physiology data for rats running a 3-arm maze](https://doi.org/10.6084/m9.figshare.24757638.v4). Figshare v4, four sessions from three rats.
- **Method:** Tort et al. (2010). [Measuring phase-amplitude coupling between neuronal oscillations of different frequencies](https://doi.org/10.1152/jn.00106.2010).
- **Background:** Jacobson et al. (2013). [Hippocampal theta, gamma, and theta-gamma coupling](https://doi.org/10.1152/jn.00409.2012).
