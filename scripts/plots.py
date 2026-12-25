"""Generate the report figures from the same retained laps as the CSV."""

import numpy as np
from matplotlib.figure import Figure


WHEEL, TRACK, INK = '#17689B', '#C55019', '#152F45'
COLORS = {'wheel': WHEEL, 'track': TRACK}


def _save(fig, path):
    for ax in fig.axes:
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#A5B5C1')
        ax.tick_params(length=0, pad=6, colors=INK)
        ax.grid(axis='y', color='#E6EBF0', lw=0.7)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=160, bbox_inches='tight', pad_inches=0.2)


def _comparison(path, pairs, curves, stats):
    fig = Figure(figsize=(10, 4.6), layout='constrained')
    left, right = fig.subplots(1, 2, gridspec_kw={'width_ratios': [1, 1.35]})
    wheel, track = (curves[k]['corrected_mi'] * 1000 for k in COLORS)
    left.set_title('Matched windows', loc='left', color=INK, weight='bold', pad=14)
    left.axhline(0, color='#96A8B8', lw=1, ls='--')
    left.plot([0, 1], [wheel, track], color='#BFCAD3', lw=1.2)
    for i, (series, color) in enumerate(zip([wheel, track], COLORS.values())):
        left.scatter(np.full(len(pairs), i), series, s=38, color=color, edgecolor='white', zorder=3)
    left.set(xticks=[0, 1], xticklabels=['Wheel', 'Track'], xlim=(-0.3, 1.3),
             ylabel='Surrogate-corrected MI (×10⁻³)')

    right.set_title('Track − wheel by lap', loc='left', color=INK, weight='bold', pad=14)
    right.axvline(0, color='#96A8B8', ls='--', lw=1)
    diff = track - wheel
    y = np.arange(len(pairs))
    right.scatter(diff, y, c=np.where(diff > 0, TRACK, WHEEL), s=38)
    avg = 1000 * stats['mean_difference']
    lo, hi = 1000 * np.array(stats['ci95'])
    right.hlines(len(y), lo, hi, lw=2.5, color=INK)
    right.scatter(avg, len(y), marker='D', color=INK, s=60)
    tick = max(1, len(y) // 12)
    right.set(yticks=[*y[::tick], len(y)], yticklabels=[*[str(p.lap) for p in pairs[::tick]], 'Mean'],
              xlabel='Difference in corrected MI (×10⁻³)')
    right.invert_yaxis()
    right.margins(x=0.12, y=0.08)
    _save(fig, path / 'comparison.png')


def _signals(path, curves):
    fig = Figure(figsize=(10, 6.4), layout='constrained')
    power, hist = fig.subplots(2, 1)
    phase = np.linspace(-170, 170, 18)
    for name, color in COLORS.items():
        data = curves[name]
        for ax, x, key in ((power, data['freqs'][0], 'power'), (hist, phase, 'hist')):
            values = data[key]
            ax.plot(x, values.mean(axis=0), label=name.title(), color=color, lw=2)
            ax.fill_between(x, *np.percentile(values, [25, 75], axis=0), color=color, alpha=0.12)
    power.set(yscale='log', xlabel='Frequency (Hz)', ylabel='Wavelet power (a.u.)')
    power.legend(frameon=False, ncols=2)
    hist.axhline(1 / len(phase), color=INK, ls='--', lw=1)
    hist.set(xlabel='Phase at 8 Hz (degrees)', ylabel='Normalized gamma amplitude')
    _save(fig, path / 'signals.png')

    fig = Figure(figsize=(9, 3.2), layout='constrained')
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    for ax, (name, color) in zip(axes, COLORS.items()):
        trial = curves[name]
        ax.hist(1000 * trial['null'].mean(axis=0), bins=30, color=color, alpha=0.75)
        ax.axvline(1000 * trial['mi'].mean(), label='Observed', color=INK, lw=2)
        ax.set(title=name.title(), xlabel='Mean raw MI (×10⁻³)')
        ax.legend(frameon=False)
    axes[0].set_ylabel('Circular-shift draws')
    _save(fig, path / 'surrogates.png')


def _behavior(path, pairs, qc, fs):
    examples = [pairs[i] for i in sorted({0, len(pairs) // 2, len(pairs) - 1})]
    fig = Figure(figsize=(10, 2.2 * len(examples)), layout='constrained')
    axes = fig.subplots(len(examples), 1, squeeze=False)[:, 0]
    for ax, pair in zip(axes, examples):
        span = np.flatnonzero(qc['lap_id'] == pair.lap)
        for name, color in COLORS.items():
            s = getattr(pair, name)
            ax.axvspan(s.start / fs, s.stop / fs, color=color, alpha=0.2)
            ax.plot(span / fs, qc[f'{name}_speed'][span], color=color, lw=0.85,
                    label='Wheel sensor' if name == 'wheel' else 'Position-derived')
        ax.set(ylabel='Speed (mm/s)', title=f'Lap {pair.lap}', xlim=(span[0] / fs, span[-1] / fs))
    axes[0].legend(frameon=False, ncols=2, loc='upper right')
    axes[-1].set_xlabel('Time from recording start (s)')
    _save(fig, path / 'behavior.png')


def save_figures(path, pairs, curves, qc, summary):
    _comparison(path, pairs, curves, summary['track_minus_wheel'])
    _signals(path, curves)
    _behavior(path, pairs, qc, summary['source']['fs'])
