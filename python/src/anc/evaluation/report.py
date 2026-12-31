"""Turn the records of the comparison into tables (Markdown) and figures."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .comparison import (BEST_FIXED, DISTANT, FILTERS, METHODS, Record, convergence,
                         mean, mean_curve, same_mixes, select)
from .metrics import CURVE_BLOCK
from .mixes import NOISES, SNRS_DB
from .rooms import FS, REF_DISTANCE, ROOMS
from .tuning import BASE_TAPS, CHOSEN

NOISE_NAMES = {"TCAR": "Car", "DWASHING": "Washing room", "PCAFETER": "Cafeteria",
               "STRAFFIC": "Street traffic"}
TAPS = (128, BASE_TAPS, 512)
FIGURES = ("comparison_over_time.png", "comparison_by_noise.png",
           "comparison_filter_length.png", "comparison_reference_distance.png")

# Same colors as the Milestone 1 figures (checked for color blindness).
COLOR = {"LMS": "#257de0", "NLMS": "#f47230", "RLS": "#00b894"}
GRAY, TEXT, TEXT2 = "#8a8a8a", "#191919", "#666666"


# ---------------------------------------------------------------------- tables
def snr_label(snr: float) -> str:
    return f"{snr:+d} dB" if snr else "0 dB"

def one_decimal(db: float) -> str:
    return f"{round(db, 1) + 0.0:.1f}"                    # + 0.0 turns -0.0 into 0.0

def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> List[str]:
    def line(cells):
        return "| " + " | ".join(cells) + " |"
    return [line(header), "|" + "---|" * len(header), *(line(r) for r in rows)]


def cpu_microseconds(path: Path) -> Dict[str, str]:
    """Time per sample at 256 taps (float64) from docs/cpu_benchmark.md."""
    names = {"LMS": "LMS", "NLMS": "NLMS", "RLS, regularized": "RLS"}
    found = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 4 and cells[0] in names and cells[1:3] == ["float64", str(BASE_TAPS)]:
                found[names[cells[0]]] = cells[3]
    return found


def main_table(records: Sequence[Record], cpu: Dict[str, str]) -> List[str]:
    rows = []
    for method in METHODS:
        r = select(records, "main", method)
        gains = [a.full.snr_gain for a in r]
        time = convergence(r)
        filtered = method in FILTERS
        rows.append([method, one_decimal(mean(r)), one_decimal(mean(r, settled=True)),
                     one_decimal(min(gains)),
                     str(sum(g < 0 for g in gains)) if filtered else "-",
                     f"{mean(r, 'pesq'):.2f}", f"{mean(r, 'stoi'):.3f}",
                     ("never" if time is None else f"{time:.2f}") if filtered else "-",
                     cpu.get(method, "-")])
    return table(("Method", "Gain [dB]", "Settled [dB]", "Worst mix [dB]", "Mixes made worse",
                  "PESQ", "STOI", "Convergence [s]", "CPU [us/sample]"), rows)


def group_table(records: Sequence[Record], what: str, groups: Dict[str, dict],
                study: str = "main") -> List[str]:
    methods = (*FILTERS, BEST_FIXED)
    return table((what, *(f"{m} [dB]" for m in methods)),
                 [[name, *(f"{mean(select(records, study, m, **spec)):.1f}" for m in methods)]
                  for name, spec in groups.items()])


def length_table(records: Sequence[Record]) -> List[str]:
    rows = []
    for room in ROOMS:
        for taps in TAPS:
            gains = [mean(_length(records, m, taps, room), settled=True)
                     for m in (*FILTERS, BEST_FIXED)]
            rows.append([room, str(taps), *(f"{g:.1f}" for g in gains)])
    return table(("Room", "Taps", *(f"{m} [dB]" for m in (*FILTERS, BEST_FIXED))), rows)


def _length(records, method, taps, room):
    """The 16 mixes of the length study; their 256-tap results are in "main"."""
    subset = select(records, "length", method, TAPS[0], room=room)
    if taps == BASE_TAPS:
        return same_mixes(select(records, "main", method, room=room), subset)
    return select(records, "length", method, taps, room=room)


def _near_and_far(records, method, **spec):
    far = select(records, "distant", method, **spec)
    return same_mixes(select(records, "main", method, **spec), far), far


def distance_table(records: Sequence[Record]) -> List[str]:
    rows = []
    for snr in SNRS_DB:
        for i, distance in enumerate((REF_DISTANCE, DISTANT)):
            rows.append([snr_label(snr), f"{distance:g} m"]
                        + [f"{mean(_near_and_far(records, m, snr_db=snr)[i]):.1f}"
                           for m in (*FILTERS, BEST_FIXED)])
    return table(("Input SNR", "Reference at", *(f"{m} [dB]" for m in (*FILTERS, BEST_FIXED))), rows)


def pairs(records: Sequence[Record], a: str, b: str) -> str:
    """Compare two filters mix by mix; the one that wins more often comes first."""
    ra, rb = select(records, "main", a), select(records, "main", b)
    diff = np.array([p.full.snr_gain - q.full.snr_gain for p, q in zip(ra, rb)])
    if 2 * np.sum(diff > 0) < diff.size:
        a, b, diff = b, a, -diff
    return (f"{a} beats {b} on {np.sum(diff > 0)} of {diff.size} mixes, "
            f"by {np.mean(diff):.1f} dB on average ({np.min(diff):+.1f} to {np.max(diff):+.1f}).")

def write_report(records: Sequence[Record], out: Path, cpu: Dict[str, str]) -> None:
    n = len(select(records, "main", "RLS"))
    speakers = len({r.spec.speaker for r in select(records, "main", "RLS")})

    def figure(name, alt):
        return ["", f"![{alt}](figures/{name})", ""]

    lines = [
        "# Comparison on real speech and noise", "",
        f"Generated by `scripts/run_comparison.py`: {n} mixes ({speakers} speakers, "
        f"{len(NOISES)} noises, {len(SNRS_DB)} input SNRs, {len(ROOMS)} rooms), {BASE_TAPS} taps.",
        "The settings were frozen on other speakers and noise segments ([tuning](tuning.md)):",
        "", *(f"- {alg}: {setting}" for alg, setting in CHOSEN.items()), "",
        "*Gain* is the improvement in SNR over the whole 10 s, counting removed speech as error;",
        "*settled* covers the last 5 s. The *best fixed filter* is computed from the true noise and",
        "does not adapt. It shows what room and filter length allow, but it is not a strict limit.",
        "", "## Overall", "", *main_table(records, cpu), "",
        "*Convergence*: time until the average gain stays within 3 dB of the filter's own final gain.",
        "",
        pairs(records, "RLS", "NLMS"), pairs(records, "NLMS", "LMS"),
        *figure(FIGURES[0], "SNR gain over time"),
        "## By noise, input SNR and room", "",
        *group_table(records, "Noise", {NOISE_NAMES[k]: {"noise": k} for k in NOISES}), "",
        *group_table(records, "Input SNR", {snr_label(s): {"snr_db": s} for s in SNRS_DB}), "",
        *group_table(records, "Room", {r: {"room": r} for r in ROOMS}),
        *figure(FIGURES[1], "SNR gain by noise and room"),
        "## Filter length", "",
        f"Settled gain on {len(_length(records, 'RLS', 128, 'treated')) * len(ROOMS)} mixes at 0 dB.", "",
        *length_table(records),
        *figure(FIGURES[2], "Settled gain by filter length"),
        "## White noise", "",
        "Control case: white noise is the easiest noise to learn.", "",
        *group_table(records, "Room", {r: {"room": r} for r in ROOMS}, study="white"), "",
        "## Known weak spot: speech in the reference", "",
        f"The same {len(select(records, 'distant', 'RLS'))} mixes with the reference microphone "
        f"{REF_DISTANCE:g} m and {DISTANT:g} m from the noise source.",
        "Farther away it picks up more speech, and the filter then removes speech as well.", "",
        *distance_table(records),
        *figure(FIGURES[3], "SNR gain by reference distance"),
    ]
    out.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------- figures
def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": TEXT2,
        "axes.edgecolor": "#c8c8c8", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
        "lines.linewidth": 1.6, "legend.frameon": False,
    })
    return plt


def _lines(ax, x, values, markers=True):
    """One line per filter, the best fixed filter dashed in gray."""
    for m in FILTERS:
        ax.plot(x, values(m), color=COLOR[m], marker="o" if markers else None, ms=5, label=m)
    ax.plot(x, values(BEST_FIXED), color=GRAY, ls="--", lw=1.2, label=BEST_FIXED)


def _finish(fig, axes, path, plt):
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=len(labels), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_figures(records: Sequence[Record], folder: Path) -> None:
    plt = _pyplot()
    folder.mkdir(parents=True, exist_ok=True)

    def panels(titles):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
        for ax, title in zip(axes, titles):
            ax.set_title(title)
            ax.axhline(0, color="#c8c8c8", lw=0.8)
        return fig, axes

    room_titles = [f"{room.capitalize()} room" for room in ROOMS]

    fig, axes = panels(room_titles)
    for ax, room in zip(axes, ROOMS):
        curves = {m: mean_curve(select(records, "main", m, room=room)) for m in (*FILTERS, BEST_FIXED)}
        t = (np.arange(curves["RLS"].size) + 0.5) * CURVE_BLOCK / FS
        _lines(ax, t, curves.__getitem__, markers=False)
        ax.set_xlabel("time [s]")
    axes[0].set_ylabel("SNR gain [dB]")
    _finish(fig, axes, folder / FIGURES[0], plt)

    fig, axes = panels(room_titles)
    x, width = np.arange(len(NOISES)), 0.26
    for ax, room in zip(axes, ROOMS):
        for i, m in enumerate(FILTERS):
            gains = [mean(select(records, "main", m, room=room, noise=k)) for k in NOISES]
            bars = ax.bar(x + (i - 1) * width, gains, width - 0.02, color=COLOR[m], label=m)
            ax.bar_label(bars, fmt="%.1f", fontsize=7, color=TEXT2, padding=2)
        ax.set_xticks(x, [NOISE_NAMES[k] for k in NOISES])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("SNR gain [dB]")
    _finish(fig, axes, folder / FIGURES[1], plt)

    fig, axes = panels(room_titles)
    for ax, room in zip(axes, ROOMS):
        _lines(ax, np.arange(3), lambda m: [mean(_length(records, m, n, room), settled=True)
                                            for n in TAPS])
        ax.set_xticks(np.arange(3), [str(n) for n in TAPS])
        ax.set_xlabel("filter length [taps]")
    axes[0].set_ylabel("settled SNR gain [dB]")
    _finish(fig, axes, folder / FIGURES[2], plt)

    fig, axes = panels([f"Reference {d:g} m from the noise" for d in (REF_DISTANCE, DISTANT)])
    for i, ax in enumerate(axes):
        _lines(ax, SNRS_DB, lambda m: [mean(_near_and_far(records, m, snr_db=s)[i])
                                       for s in SNRS_DB])
        ax.set_xticks(SNRS_DB)
        ax.set_xlabel("input SNR [dB]")
    axes[0].set_ylabel("SNR gain [dB]")
    _finish(fig, axes, folder / FIGURES[3], plt)