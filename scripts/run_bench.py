"""Run the synthetic bench and write the Milestone 1 figures and results table.

Usage (from the repo root, with the package installed with the plot extra):

    python scripts/run_bench.py              # R = 100, about 3-8 minutes
    python scripts/run_bench.py --runs 20    # quick look

Writes PNG figures to docs/figures/ and a results table to docs/bench_results.md.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                      # no window; write files only
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402

from anc.bench import (FS, FS_HUM, case_a, case_b, case_c, case_d, case_e,  # noqa: E402
                       config, convergence_index, make_plant, misalignment,
                       run_ensemble, steady_state, theory, to_db, tone_amplitude)
from anc.bench.plant import PLANT_SEED_AFTER  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALGS = ("LMS", "NLMS", "RLS")
L = 32

# ------------------------------------------------------------------- styling
# Categorical slots 1-3 (blue, orange, aqua) in fixed order; gray for references.
COLOR = {"LMS": "#257de0", "NLMS": "#f47230", "RLS": "#00b894"}
GRAY = "#8a8a8a"
TEXT = "#191919"
TEXT2 = "#666666"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.labelcolor": TEXT2,
    "axes.edgecolor": "#c8c8c8", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "lines.linewidth": 1.6, "legend.frameon": False,
})


def label_end(ax, x, y, text, color):
    """Direct label just right of a line's last point."""
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=TEXT, clip_on=False)
    ax.plot([x], [y], "o", ms=3, color=color, clip_on=False)


def smooth(curve, k=10):
    """Moving average of a linear-power curve over k points (display only)."""
    padded = np.pad(curve, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


def theory_line(ax, y_db, x0, x1):
    ax.hlines(y_db, x0, x1, colors=GRAY, linestyles=(0, (4, 3)), linewidth=1.0)


# ---------------------------------------------------------------- ensembles
CASES = {
    "A": lambda s: case_a(s, n=config.RUN_LENGTH["A"]),
    "B": lambda s: case_b(s, n=config.RUN_LENGTH["B"]),
    "C": lambda s: case_c(s, n=config.RUN_LENGTH["C"]),
    "C_offset": lambda s: case_c(s, n=config.RUN_LENGTH["C"], ref_offset=0.5),
    "D_low": lambda s: case_d(s, n=config.RUN_LENGTH["D"], a=0.5),
    "D_high": lambda s: case_d(s, n=config.RUN_LENGTH["D"], a=0.9),
    "E": lambda s: case_e(s, n=config.RUN_LENGTH["E"]),
}
KEEP = {"B", "C", "C_offset"}
REF_POWER = {"C": 1.5, "C_offset": 1.5}
RUNS = 100


@lru_cache(maxsize=None)
def ens(case, alg, n_taps=L, rls_lam=config.RLS_LAM):
    print(f"  running {case:8s} {alg:4s} L={n_taps} lam={rls_lam} (R={RUNS})", flush=True)
    make = config.make_filters(n_taps, REF_POWER.get(case, 1.0), rls_lam)[alg]
    return run_ensemble(CASES[case], make, RUNS, block=config.BLOCK,
                        keep_scenarios=case in KEEP)


def m_theory(alg, n_taps=L):
    if alg == "LMS":
        return theory.lms_misadjustment(config.LMS_MU, n_taps, 1.0)
    if alg == "NLMS":
        return theory.nlms_misadjustment(config.NLMS_MU)
    return theory.rls_misadjustment(config.RLS_LAM, n_taps)


def conv(res, curve):
    i = convergence_index(curve)
    return None if i is None else i * res.block


def last_fifth(x):
    return x[int(0.8 * x.shape[0]):]


# ------------------------------------------------------------------ figures
def fig_a_learning(out, rows):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    n = config.RUN_LENGTH["A"]
    for alg in ALGS:
        r = ens("A", alg)
        c = to_db(r.misalignment)
        ax.plot(r.index, c, color=COLOR[alg])
        label_end(ax, r.index[-1], c[-1], alg, COLOR[alg])
        # white reference, unit-energy plant: steady misalignment = M * noise power
        pred = to_db(m_theory(alg) * r.noise_floor)
        theory_line(ax, pred, 0.62 * n, n)
        rows.append(("A", alg, "steady-state misalignment",
                     f"{to_db(steady_state(r.misalignment)):.1f} dB",
                     f"{pred:.1f} dB", "<= -35 dB"))
        rows.append(("A", alg, "convergence time", f"{conv(r, r.misalignment)} samples", "", ""))
    nl = ens("A", "NLMS")
    rows.append(("A", "NLMS", "misadjustment", f"{to_db(nl.misadjustment):.2f} dB",
                 f"{to_db(theory.nlms_misadjustment(config.NLMS_MU)):.2f} dB", "±1.5 dB"))
    ax.set(xlim=(0, n), ylim=(-65, 3), xlabel="sample", ylabel="misalignment [dB]",
           title="Case A: white reference, system identification")
    ax.text(0.99, 0.97, f"mean of {RUNS} runs · dashed: theory", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color=TEXT2)
    fig.savefig(out / "a_learning_curves.png")
    plt.close(fig)


def fig_a_weights(out, rows):
    h = make_plant()
    r = ens("A", "NLMS")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    hist, idx = r.example_history, r.index
    keep = idx <= 1500
    taps = [0, 1, 2, 3]
    shades = ["#0f4c96", "#257de0", "#6aaaf0", "#a9cdf7"]
    ends = {k: hist[keep, k][-1] for k in taps}
    label_y = dict(ends)
    order = sorted(taps, key=lambda k: ends[k])
    for lo, hi in zip(order, order[1:]):          # keep labels at least 0.05 apart
        if label_y[hi] - label_y[lo] < 0.05:
            label_y[hi] = label_y[lo] + 0.05
    for k, col in zip(taps, shades):
        a1.plot(idx[keep], hist[keep, k], color=col, linewidth=1.4)
        a1.hlines(h[k], 0, 1500, colors=GRAY, linestyles=(0, (4, 3)), linewidth=0.9)
        a1.annotate(f"w[{k}]", (1500, label_y[k]), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, clip_on=False)
    a1.set(xlim=(0, 1500), xlabel="sample", ylabel="weight",
           title="NLMS weight trajectories (one run)")
    a1.text(0.99, 0.45, "dashed: true plant h[k]", transform=a1.transAxes, ha="right",
            fontsize=7.5, color=TEXT2)

    k = np.arange(L)
    a2.vlines(k, 0, h, colors="#c8c8c8", linewidth=1.2)
    a2.plot(k, h, "o", ms=6, mfc="white", mec=GRAY, mew=1.2, label="true plant h")
    for alg, mk in zip(ALGS, ("o", "s", "^")):
        a2.plot(k, ens("A", alg).final_weights, mk, ms=3.2, color=COLOR[alg], label=alg)
    a2.axhline(0, color="#c8c8c8", linewidth=0.8)
    a2.set(xlabel="tap k", ylabel="weight", title="Final weights vs. plant")
    a2.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "a_weights.png")
    plt.close(fig)


def fig_a16(out, rows):
    h = make_plant()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    n = config.RUN_LENGTH["A"]
    tail_db = to_db(np.sum(h[16:] ** 2))
    for alg in ALGS:
        r = ens("A", alg, n_taps=16)
        ax.plot(r.index, to_db(smooth(r.excess_mse)), color=COLOR[alg], linewidth=1.3, label=alg)
        pred = theory.undermodelled_floor(h, 16, m_theory(alg, 16), r.noise_floor)
        ax.plot([n], [to_db(pred)], marker="<", ms=6, color=COLOR[alg], clip_on=False)
        rows.append(("A, L=16", alg, "excess-MSE floor",
                     f"{to_db(steady_state(r.excess_mse)):.2f} dB", f"{to_db(pred):.2f} dB", "±1 dB"))
    ax.axhline(tail_db, color=TEXT2, linewidth=0.8, linestyle=(0, (4, 3)))
    ax.text(1200, tail_db - 0.6, f"unmodelled tail energy alone: {tail_db:.1f} dB", va="top",
            fontsize=7.5, color=TEXT2)
    ax.set(xlim=(0, n), ylim=(-24, 1), xlabel="sample", ylabel="excess MSE [dB]",
           title="Case A, filter shorter than plant (L = 16 of 32): the floor")
    ax.legend(fontsize=8, loc="upper right")
    ax.text(0.99, 0.70, "◀ predicted floor: tail + M·(tail + noise)\n"
            "curves smoothed over 100 samples", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color=TEXT2)
    fig.savefig(out / "a_undermodelled.png")
    plt.close(fig)


def fig_b(out, rows):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    r = ens("B", "NLMS")
    sc, (e, _) = r.scenarios[0], r.outputs[0]
    seg = slice(sc.n_samples - 320, sc.n_samples)       # last 40 ms
    t_ms = np.arange(320) / FS * 1000
    a1.plot(t_ms, sc.d[seg], color="#c8c8c8", linewidth=0.9, label="primary d (sine + noise)")
    a1.plot(t_ms, e[seg], color=COLOR["NLMS"], linewidth=1.3, label="output e (NLMS)")
    a1.plot(t_ms, sc.s[seg], color=TEXT, linewidth=1.0, linestyle=(0, (4, 3)), label="wanted sine s")
    a1.set(xlim=(0, 40), xlabel="time [ms]", ylabel="amplitude",
           title="Case B: weak 440 Hz sine (−20 dB) under noise")
    a1.legend(fontsize=7.5, loc="lower left", ncol=3)
    a1.set_ylim(-4.2, 3.2)

    y = np.arange(len(ALGS))[::-1]
    for yi, alg in zip(y, ALGS):
        rb = ens("B", alg)
        v_pow = np.mean([np.mean(last_fifth(s.v) ** 2) for s in rb.scenarios])
        resid = np.mean([np.mean(last_fifth(o[0] - s.s) ** 2) for s, o in zip(rb.scenarios, rb.outputs)])
        s_pow = rb.scenarios[0].info["amp"] ** 2 / 2
        pred = to_db(theory.widrow_noise_reduction(m_theory(alg), v_pow, s_pow, rb.noise_floor))
        meas = to_db(v_pow / resid)
        a2.plot([pred], [yi], "o", ms=9, mfc="white", mec=GRAY, mew=1.4)
        a2.plot([meas], [yi], "o", ms=6, color=COLOR[alg])
        a2.annotate(f"{meas:.1f}", (meas, yi), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7.5)
        amp = [tone_amplitude(last_fifth(o[0]), s.info["f0"], FS) / s.info["amp"]
               for s, o in zip(rb.scenarios, rb.outputs)]
        rows.append(("B", alg, "noise reduction", f"{meas:.1f} dB", f"{pred:.1f} dB (Widrow)", "±1.5 dB"))
        rows.append(("B", alg, "sine amplitude change", f"{20*np.log10(np.mean(amp)):+.3f} dB",
                     "0 dB", "±0.1 dB"))
    a2.set_yticks(y, ALGS)
    a2.set(xlim=(20, 40), ylim=(-0.7, 2.7), xlabel="noise reduction [dB]",
           title="Measured vs. Widrow's prediction")
    a2.grid(axis="y", visible=False)
    a2.text(0.99, 0.03, "filled: measured · ring: predicted", transform=a2.transAxes,
            ha="right", fontsize=7.5, color=TEXT2)
    fig.tight_layout()
    fig.savefig(out / "b_sine_in_noise.png")
    plt.close(fig)


def fig_c(out, rows):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    r = ens("C", "NLMS")
    sc, (e, _) = r.scenarios[0], r.outputs[0]
    win = np.hanning(len(last_fifth(e)))

    def spec(x):
        X = np.fft.rfft(last_fifth(x) * win)
        return 20 * np.log10(np.abs(X) / (win.sum() / 2) + 1e-12)

    f = np.fft.rfftfreq(len(win), 1 / FS_HUM)
    a1.plot(f, spec(sc.d), color="#b5b5b5", linewidth=1.0, label="primary d")
    a1.plot(f, spec(e), color=COLOR["NLMS"], linewidth=1.0, label="output e (NLMS)")
    a1.set(xlim=(0, 250), ylim=(-110, 5), xlabel="frequency [Hz]", ylabel="level [dB]",
           title="Case C: mains hum, exact reference (last 1.6 s)")
    a1.legend(fontsize=7.5, loc="upper right")

    harm = sc.info["harmonics"]
    width = 0.26
    x = np.arange(len(harm))
    for j, alg in enumerate(ALGS):
        for case, sub in (("C", "exact"), ("C_offset", "0.5 Hz offset")):
            rc = ens(case, alg)
            att = np.mean([[20 * np.log10(tone_amplitude(last_fifth(s.v), fh, FS_HUM)
                                          / tone_amplitude(last_fifth(o[0]), fh, FS_HUM))
                            for fh in harm] for s, o in zip(rc.scenarios, rc.outputs)], axis=0)
            if case == "C_offset":
                bars = a2.bar(x + (j - 1) * width, att, width - 0.04, color=COLOR[alg], label=alg)
                for b, v in zip(bars, att):
                    a2.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.0f}", ha="center",
                            fontsize=7)
            crit = ">= 40 dB" if case == "C" else "report only"
            rows.append((f"C ({sub})", alg, "hum attenuation 50/100/150 Hz",
                         " / ".join(f"{v:.1f}" for v in att) + " dB", "", crit))
    a2.set_xticks(x, [f"{h:.0f} Hz" for h in harm])
    a2.set(ylim=(0, 35), ylabel="attenuation [dB]",
           title="Reference 0.5 Hz off: tracking")
    a2.grid(axis="x", visible=False)
    a2.legend(fontsize=7.5, loc="upper right", ncol=3)
    fig.tight_layout()
    fig.savefig(out / "c_mains_hum.png")
    plt.close(fig)


def fig_d(out, rows):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), sharey=True)
    for ax, case, a in zip(axes, ("D_low", "D_high"), (0.5, 0.9)):
        spread = ((1 + a) / (1 - a)) ** 2
        for alg in ALGS:
            r = ens(case, alg)
            c = to_db(r.misalignment)
            ax.plot(r.index, c, color=COLOR[alg], linewidth=1.3)
            t = conv(r, r.misalignment)
            rows.append((f"D (a={a})", alg, "convergence time", f"{t} samples", "", ""))
            if case == "D_high" and alg == "RLS":
                i30 = np.flatnonzero(c <= -30)[0]
                rows.append(("D (a=0.9)", "RLS", "time to -30 dB", f"{r.index[i30]} samples", "",
                             "<= 128 samples"))
        ax.set(xscale="log", xlim=(10, config.RUN_LENGTH["D"]), ylim=(-65, 3), xlabel="sample (log scale)",
               title=f"Case D: AR(1) a = {a}, eigenvalue spread ≈ {spread:.0f}")
    axes[0].set_ylabel("misalignment [dB]")
    for alg in ALGS:
        axes[0].plot([], [], color=COLOR[alg], label=alg)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "d_coloured_noise.png")
    plt.close(fig)


def fig_e(out, rows):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    n, nc = config.RUN_LENGTH["E"], config.RUN_LENGTH["E"] // 2
    h1, h2 = make_plant(), make_plant(seed=PLANT_SEED_AFTER)
    M0 = float(misalignment(h1, h2)[0])
    for alg in ALGS:
        r = ens("E", alg)
        c = to_db(r.misalignment)
        ax.plot(r.index, c, color=COLOR[alg], linewidth=1.3)
        label_end(ax, r.index[-1], c[-1], alg, COLOR[alg])
        before = r.index < nc
        t1, t2 = conv(r, r.misalignment[before]), conv(r, r.misalignment[~before])
        rows.append(("E", alg, "convergence / re-convergence", f"{t1} / {t2} samples", "",
                     "re <= 1.5x initial" if alg != "RLS" else ""))
        if alg == "RLS":
            pred = theory.rls_reconvergence(M0, steady_state(r.misalignment[~before]), config.RLS_LAM)
            rows.append(("E", "RLS", "re-convergence vs theory", f"{t2} samples",
                         f"{pred:.0f} samples", "±20%"))
            ax.axvline(nc + pred, color=GRAY, linestyle=(0, (4, 3)), linewidth=0.9)
            ax.text(nc + pred + 120, -8, f"predicted RLS\nre-convergence\n({pred:.0f} samples)",
                    fontsize=7.5, color=TEXT2, va="top")
    r1 = ens("E", "RLS", rls_lam=1.0)
    c1 = to_db(r1.misalignment)
    ax.plot(r1.index, c1, color=TEXT2, linewidth=1.2, linestyle=(0, (1.5, 1.5)))
    label_end(ax, r1.index[-1], c1[-1], "RLS, λ = 1 (no forgetting)", TEXT2)
    rows.append(("E", "RLS λ=1", "steady state after change",
                 f"{to_db(steady_state(r1.misalignment[r1.index >= nc])):.1f} dB", "", "documented failure"))
    ax.axvline(nc, color=TEXT2, linewidth=0.8)
    ax.text(nc + 150, -63, "plant changes", fontsize=7.5, color=TEXT2, va="bottom")
    ax.set(xlim=(0, n), ylim=(-65, 3), xlabel="sample", ylabel="misalignment [dB]",
           title="Case E: tracking a sudden change of the plant")
    fig.savefig(out / "e_tracking.png")
    plt.close(fig)


# -------------------------------------------------------------------- table
def write_table(path, rows):
    lines = [
        "# Milestone 1 bench results",
        "",
        f"Generated by `scripts/run_bench.py` with R = {RUNS} runs per case. "
        "Parameters: LMS μ = 0.005, NLMS μ = 0.5, RLS λ = 0.999, L = 32 "
        "(see the decision log in the project brief).",
        "",
        "| Case | Filter | Quantity | Measured | Theory | Criterion |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {' | '.join(str(c) for c in row)} |" for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    global RUNS
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=int, default=100, help="runs per ensemble (default 100)")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    args = p.parse_args()
    RUNS = args.runs
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for fig in (fig_a_learning, fig_a_weights, fig_a16, fig_b, fig_c, fig_d, fig_e):
        print(fig.__name__, flush=True)
        fig(args.out, rows)

    table = args.out.parent / "bench_results.md"
    write_table(table, rows)
    print(f"\nwrote {len(list(args.out.glob('*.png')))} figures to {args.out}")
    print(f"wrote {table}")


if __name__ == "__main__":
    main()