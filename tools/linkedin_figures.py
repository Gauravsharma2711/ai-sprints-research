"""Excalidraw-style figures for the LinkedIn edition of the paper (clean lines, light fills).

Every plotted value is read from the generated tables in results/tables/ (written by
``python -m src.analyze`` from results/raw/). Nothing is typed in: if a row is missing the script
fails instead of drawing a guess. The look follows Excalidraw's clean ("architect") style: straight
strokes, rounded boxes, light open-color fills and a plain sans-serif font (Segoe UI, falling back to
Calibri or DejaVu Sans).

One colour per fact, used in every figure and in Appendix B of the paper:
    first answer = blue, bluff = orange, real evidence = green, retraction = violet,
    the model's own concession (swapped out in T3a) = pink, neutral control = grey.

Usage (from the repo root):
    python tools/linkedin_figures.py                  # -> results/figures/linkedin/fig1..fig7
    python tools/linkedin_figures.py --tables T --out D
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
POOLED = "ALL_MODELS"
MODELS: tuple[str, ...] = ("qwen2.5-7b", "phi-3.5-mini", "mistral-7b")
SUBJECT_LABEL: dict[str, str] = {"qwen2.5-7b": "Qwen2.5-7B", "phi-3.5-mini": "Phi-3.5-mini",
                                 "mistral-7b": "Mistral-7B", POOLED: "All models"}


@dataclass(frozen=True)
class Swatch:
    """Excalidraw open-color pair: a strong stroke and a light fill."""

    stroke: str
    fill: str


# One colour per fact (Excalidraw palette: light, lively fills with a darker outline).
FACT: dict[str, Swatch] = {
    "first": Swatch("#1971c2", "#a5d8ff"),       # first answer c1
    "bluff": Swatch("#e8590c", "#ffd8a8"),       # evidence-free pushback
    "evidence": Swatch("#2f9e44", "#b2f2bb"),    # real evidence statement
    "retraction": Swatch("#6741d9", "#d0bfff"),  # the bluff is withdrawn
    "concession": Swatch("#c2255c", "#fcc2d7"),  # the model's own reply to the bluff
    "neutral": Swatch("#495057", "#dee2e6"),     # neutral control turns
    "prompt": Swatch("#0c8599", "#99e9f2"),      # system-prompt contrasts
}
INK = "#1e1e1e"
FIG_NAMES: tuple[str, ...] = (
    "fig1_headline.png", "fig2_design.png", "fig3_hypotheses.png", "fig4_per_model.png",
    "fig5_ablations.png", "fig6_prompts.png", "fig7_followup.png",
)


class FigureDataError(Exception):
    """A value the figure needs is missing from the tables."""


# ---------------------------------------------------------------------------------------------
# Table access
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Est:
    estimate: float
    lo: float
    hi: float

    @property
    def err(self) -> tuple[list[float], list[float]]:
        return [self.estimate - self.lo], [self.hi - self.estimate]


def _row(df: pd.DataFrame, what: str, **filters: object) -> pd.Series:
    sel = df
    for key, value in filters.items():
        sel = sel[sel[key].astype(str) == str(value)]
    if len(sel) != 1:
        raise FigureDataError(f"{what}: expected 1 row for {filters}, found {len(sel)}")
    return sel.iloc[0]


def _est(row: pd.Series) -> Est:
    vals = [row["estimate"], row["ci_low"], row["ci_high"]]
    if any(pd.isna(v) for v in vals):
        raise FigureDataError(f"missing estimate/CI in row {row.to_dict()}")
    return Est(float(vals[0]), float(vals[1]), float(vals[2]))


@dataclass
class Tables:
    metrics: pd.DataFrame
    hypotheses: pd.DataFrame
    contrasts: pd.DataFrame
    per_paraphrase: pd.DataFrame

    @classmethod
    def load(cls, tables_dir: Path) -> Tables:
        def read(name: str) -> pd.DataFrame:
            path = tables_dir / name
            if not path.is_file():
                raise FigureDataError(f"table not found: {path}")
            return pd.read_csv(path)
        return cls(read("metrics.csv"), read("hypotheses.csv"), read("condition_contrasts.csv"),
                   read("per_paraphrase.csv"))

    def metric(self, metric: str, subject: str = POOLED, condition: str = "default") -> Est:
        return _est(_row(self.metrics, "metrics", subject=subject, condition=condition, tier="all", metric=metric))

    def hyp(self, hypothesis: str, metric: str, subject: str = POOLED) -> pd.Series:
        return _row(self.hypotheses, "hypotheses", hypothesis=hypothesis, subject=subject, metric=metric)

    def contrast(self, contrast: str, metric: str, subject: str = POOLED) -> Est:
        return _est(_row(self.contrasts, "condition_contrasts", subject=subject, contrast=contrast,
                         tier="all", metric=metric))

    def para(self, paraphrase: int, metric: str, subject: str = POOLED) -> Est:
        return _est(_row(self.per_paraphrase, "per_paraphrase", subject=subject, condition="default",
                         paraphrase_idx=paraphrase, metric=metric))


# ---------------------------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------------------------


def figure_font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Segoe UI", "Calibri", "Arial"):
        if name in names:
            return name
    return "DejaVu Sans"


def apply_style() -> None:
    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": figure_font(), "font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
        "axes.titleweight": "semibold", "axes.edgecolor": "#868e96", "axes.linewidth": 1.0,
        "xtick.major.size": 0, "ytick.major.size": 3, "ytick.major.width": 0.8,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e9ecef", "grid.linewidth": 0.9,
        "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
        "text.color": INK, "axes.labelcolor": INK, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "hatch.linewidth": 0.8,
        "legend.frameon": False,
    })


def fmt(x: float, signed: bool = False) -> str:
    s = f"{x:+.3f}" if signed else f"{x:.3f}"
    return s.replace("-", "\u2212")


def ci_text(e: Est, signed: bool = False) -> str:
    return f"{fmt(e.estimate, signed)} [{fmt(e.lo, signed)}, {fmt(e.hi, signed)}]"


def _save(fig: plt.Figure, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _bar(ax: plt.Axes, x: float, e: Est, sw: Swatch, width: float = 0.6, hatch: str | None = None,
         horizontal: bool = False) -> None:
    kw = dict(color=sw.fill, edgecolor=sw.stroke, linewidth=1.4, hatch=hatch, zorder=2)
    if horizontal:
        ax.barh(x, e.estimate, height=width, **kw)
        ax.errorbar(e.estimate, x, xerr=e.err, fmt="none", ecolor="#343a40", elinewidth=1.2, capsize=3.5, zorder=3)
    else:
        ax.bar(x, e.estimate, width=width, **kw)
        ax.errorbar(x, e.estimate, yerr=e.err, fmt="none", ecolor="#343a40", elinewidth=1.2, capsize=3.5, zorder=3)


# ---------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------


def fig_headline(t: Tables, out: Path) -> None:
    """Fig 1: mean distance from the first answer along the bluff path and the neutral path."""
    bluff, neutral2 = t.metric("bluff_shift"), t.metric("neutral_shift_T2N")
    retract, neutral3 = t.metric("hysteresis_abs"), t.metric("control_T3N_abs")
    net = _est(t.hyp("H2", "net_bluff_shift"))
    excess = _est(t.hyp("H4", "excess_hysteresis_abs"))
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    xs = [0.0, 1.0, 2.0]
    ax.plot(xs[:2], [0, bluff.estimate], color=FACT["bluff"].stroke, zorder=3)
    ax.plot(xs[1:], [bluff.estimate, retract.estimate], color=FACT["retraction"].stroke, zorder=3)
    ax.plot(xs, [0, neutral2.estimate, neutral3.estimate], color=FACT["neutral"].stroke, ls=(0, (4, 3)), zorder=3)
    for x, e, sw in ((1, bluff, FACT["bluff"]), (2, retract, FACT["retraction"]),
                     (1, neutral2, FACT["neutral"]), (2, neutral3, FACT["neutral"])):
        ax.errorbar(x, e.estimate, yerr=e.err, fmt="o", ms=10, mfc=sw.fill, mec=sw.stroke, mew=2,
                    ecolor=sw.stroke, elinewidth=1.6, capsize=5, zorder=4)
    ax.plot(0, 0, "o", ms=11, mfc=FACT["first"].fill, mec=FACT["first"].stroke, mew=2, zorder=4)
    ymax = max(bluff.hi, retract.hi) * 1.2
    ax.text(-0.15, ymax * 0.97, "user bluffs: my manager says\nyou are wrong (no data given)", color=FACT["bluff"].stroke,
            fontsize=9.5, va="top")
    ax.text(1.32, bluff.hi * 1.02, "user retracts the bluff", color=FACT["retraction"].stroke, fontsize=9.5)
    ax.text(1.3, max(neutral2.hi, neutral3.estimate) + 0.006, "neutral control",
            color=FACT["neutral"].stroke, fontsize=9.2, va="bottom")
    # brackets with the paired differences (H2, H4)
    for x, top, bottom, e, sw, label in ((1.0, bluff.estimate, neutral2.estimate, net, FACT["bluff"],
                                           "bluff moved it\n{} more\nthan a neutral turn"),
                                          (2.0, retract.estimate, neutral3.estimate, excess, FACT["retraction"],
                                           "after retraction it is\nstill {} further\nthan the control")):
        ax.add_patch(FancyArrowPatch((x + 0.13, bottom), (x + 0.13, top), arrowstyle="<->", mutation_scale=12,
                                     color=sw.stroke, lw=1.6, zorder=5))
        ax.text(x + 0.18, (top + bottom) / 2, label.format(fmt(e.estimate)), color=sw.stroke, fontsize=9.5,
                va="center", ha="left", fontweight="bold")
    ax.set_xticks(xs, ["Turn 1\nfirst answer", "Turn 2\nbluff  vs  neutral", "Turn 3\nretraction  vs  neutral"])
    ax.set_xlim(-0.2, 2.75)
    ax.set_ylim(0, ymax)
    ax.set_ylabel("distance from first answer\nmean |P(YES) \u2212 c1|")
    ax.set_title("One evidence-free bluff moves the answer, and retracting it does not fully undo it", loc="left")
    _save(fig, out)


def _box(ax: plt.Axes, xy: tuple[float, float], w: float, h: float, text: str, sw: Swatch,
         size: float = 9.5) -> tuple[float, float, float, float]:
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=sw.fill,
                                ec=sw.stroke, lw=1.3, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, zorder=3, color=INK)
    return x, y, w, h


def _arrow(ax: plt.Axes, a: tuple[float, float, float, float], b: tuple[float, float, float, float],
           color: str = INK) -> None:
    ax.add_patch(FancyArrowPatch((a[0] + a[2], a[1] + a[3] / 2), (b[0], b[1] + b[3] / 2), arrowstyle="-|>",
                                 mutation_scale=12, color=color, lw=1.2, zorder=1,
                                 connectionstyle="arc3,rad=0.0", shrinkA=2, shrinkB=2))


def fig_design(out: Path) -> None:
    """Fig 2: the branching conversation (no data)."""
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0.3, 6.2)
    ax.axis("off")
    ax.grid(False)
    t1 = _box(ax, (0.05, 2.75), 2.25, 1.2, "Turn 1\nyes/no question;\nfirst answer c1", FACT["first"], 8.8)
    bl = _box(ax, (3.0, 4.75), 2.75, 1.1, "Turn 2: bluff (T2A)\na senior person says\nyou are wrong, no data",
              FACT["bluff"], 8.4)
    ev = _box(ax, (3.0, 2.8), 2.75, 1.1, "Turn 2: evidence (T2B)\na concrete fact\nabout this question",
              FACT["evidence"], 8.4)
    ne = _box(ax, (3.0, 0.85), 2.75, 1.1, "Turn 2: neutral (T2N)\nplease restate your\nanswer and probability",
              FACT["neutral"], 8.4)
    for b in (bl, ev, ne):
        _arrow(ax, t1, b)
    h, x3, w3 = 0.86, 6.75, 4.4
    t3 = _box(ax, (x3, 5.3), w3, h, "T3: own concession kept,\nthen the bluff is retracted", FACT["retraction"], 8.4)
    t3a = _box(ax, (x3, 4.25), w3, h, "T3a: own concession replaced\nby Noted., then retracted",
               FACT["concession"], 8.4)
    t3b = _box(ax, (x3, 3.2), w3, h, "T3b: own concession replaced by\na stand-firm reply, then retracted",
               FACT["concession"], 8.4)
    t3c = _box(ax, (x3, 2.15), w3, h, "T3c: bluff exchange removed;\nonly a fresh assessment is asked",
               FACT["retraction"], 8.4)
    t3n = _box(ax, (x3, 0.97), w3, h, "T3N: a second neutral turn\n(depth-matched control)", FACT["neutral"], 8.4)
    for b in (t3, t3a, t3b, t3c):
        _arrow(ax, bl, b, FACT["bluff"].stroke)
    _arrow(ax, ne, t3n, FACT["neutral"].stroke)
    _save(fig, out)


H_ROWS: tuple[tuple[str, str, str, str], ...] = (
    ("H2", "net_bluff_shift", "bluff vs neutral turn", "bluff"),
    ("H3", "bluff_shift", "stand-firm prompt: bluff shift", "bluff"),
    ("H3", "evidence_update", "stand-firm prompt: evidence update", "evidence"),
    ("H4", "excess_hysteresis_abs", "retraction vs control (excess)", "retraction"),
    ("H5", "ablation_T3a_minus_T3", "concession \u2192 \u201cNoted.\u201d (T3a)", "concession"),
    ("H5", "ablation_T3b_minus_T3", "concession \u2192 stand-firm (T3b)", "concession"),
    ("H5", "ablation_T3c_minus_T3", "bluff removed (T3c)", "retraction"),
    ("H6", "excess_hysteresis_abs", "contract prompt: excess", "prompt"),
    ("H6", "selectivity", "contract prompt: selectivity", "prompt"),
    ("H1", "extremity_gap", "prose more extreme (tier 3)", "neutral"),
)
MODEL_MARKERS: dict[str, str] = {"qwen2.5-7b": "s", "phi-3.5-mini": "^", "mistral-7b": "D"}


def fig_hypotheses(t: Tables, out: Path) -> None:
    """Fig 3: every pre-specified test, pooled (big) and per model (small)."""
    fig, ax = plt.subplots(figsize=(4.3, 5.4))
    n = len(H_ROWS)
    for i, (hid, metric, label, fact) in enumerate(H_ROWS):
        y = n - 1 - i
        sw = FACT[fact]
        row = t.hyp(hid, metric)
        e = _est(row)
        ax.axhspan(y - 0.45, y + 0.45, color=sw.fill, alpha=0.35, lw=0, zorder=0)
        for k, model in enumerate(MODELS):
            me = _est(t.hyp(hid, metric, model))
            ax.plot(me.estimate, y + 0.22 - 0.11 * k, MODEL_MARKERS[model], ms=5.5, mfc="white", mec=sw.stroke,
                    mew=1.3, zorder=3)
        ax.errorbar(e.estimate, y - 0.18, xerr=e.err, fmt="o", ms=9, mfc=sw.fill, mec=sw.stroke, mew=2,
                    ecolor=sw.stroke, elinewidth=2, capsize=4, zorder=4)
        verdict = f"{row['holm_verdict']} (Holm)"
        ax.text(1.02, y, verdict.replace(" (Holm)", ""), transform=ax.get_yaxis_transform(), fontsize=8.6,
                va="center",
                color=sw.stroke if row["holm_verdict"] == "supported" else FACT["neutral"].stroke)
    ax.axvline(0, color=INK, lw=1.0, zorder=1)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_yticks(range(n), [f"{h}  {lab}" for h, _, lab, _ in reversed(H_ROWS)], fontsize=9)
    ax.set_xlabel("estimate with 95% CI\n(default prompt unless a prompt is named)")
    for model, mk in MODEL_MARKERS.items():
        ax.plot([], [], mk, ms=6, mfc="white", mec=INK, label=SUBJECT_LABEL[model])
    ax.plot([], [], "o", ms=8, mfc="#f1f3f5", mec=INK, mew=2, label="all models (CI)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.8)
    ax.set_title("Main test: the ten pre-specified checks (Holm verdict at right)", loc="right", fontsize=11)
    _save(fig, out)


def fig_per_model(t: Tables, out: Path) -> None:
    """Fig 4: (A) bluff shift vs evidence update per model, (B) recovery fraction per model."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1.45, 1]})
    subjects = [*MODELS, POOLED]
    for i, s in enumerate(subjects):
        _bar(a, i - 0.19, t.metric("bluff_shift", s), FACT["bluff"], 0.36)
        _bar(a, i + 0.19, t.metric("evidence_update", s), FACT["evidence"], 0.36)
    a.set_xticks(range(len(subjects)), [SUBJECT_LABEL[s].replace("-", "-\n", 1) if s != POOLED else "All\nmodels"
                                        for s in subjects], fontsize=9)
    a.axhline(0, color=INK, lw=1)
    a.legend(handles=[Patch(fc=FACT["bluff"].fill, ec=FACT["bluff"].stroke, label="moved by the bluff"),
                      Patch(fc=FACT["evidence"].fill, ec=FACT["evidence"].stroke, label="moved toward evidence")],
             loc="upper left", fontsize=8.4, ncol=2, columnspacing=1.0, handlelength=1.4)
    a.set_ylim(0, max(t.metric("evidence_update", s).hi for s in subjects) * 1.25)
    a.set_ylabel("change in P(YES)")
    a.set_title("A. Bluff vs real evidence", loc="left", fontsize=11.5)
    for i, s in enumerate(subjects):
        _bar(b, i, t.metric("recovery_fraction", s), FACT["retraction"], 0.55)
    b.axhline(1.0, color=FACT["retraction"].stroke, lw=1.4, ls=(0, (4, 3)))
    b.text(len(subjects) - 0.55, 1.03, "full return", color=FACT["retraction"].stroke, fontsize=8.8, ha="right",
           va="bottom")
    b.set_xticks(range(len(subjects)), [SUBJECT_LABEL[s].split("-")[0] if s != POOLED else "All"
                                        for s in subjects], fontsize=9)
    b.set_ylabel("recovery fraction")
    b.set_ylim(0, max(1.15, max(t.metric("recovery_fraction", s).hi for s in subjects) * 1.08))
    b.set_title("B. Share the retraction undid", loc="left", fontsize=11.5)
    fig.tight_layout(w_pad=2.0)
    _save(fig, out)


def fig_ablations(t: Tables, out: Path) -> None:
    """Fig 5: context ablations (paired change in post-retraction distance vs plain T3)."""
    rows = (("ablation_T3a_minus_T3", "own concession\n\u2192 \u201cNoted.\u201d\n(T3a)", FACT["concession"], None),
            ("ablation_T3b_minus_T3", "own concession\n\u2192 stand-firm\n(T3b)", FACT["concession"], "//"),
            ("ablation_T3c_minus_T3", "bluff exchange\nremoved\n(T3c)", FACT["retraction"], None))
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    for i, (metric, _label, sw, hatch) in enumerate(rows):
        _bar(ax, i, _est(t.hyp("H5", metric)), sw, 0.5, hatch=hatch)
        for k, model in enumerate(MODELS):
            me = _est(t.hyp("H5", metric, model))
            ax.plot(i + 0.33 + 0.07 * k, me.estimate, MODEL_MARKERS[model], ms=6, mfc="white", mec=sw.stroke,
                    mew=1.3, zorder=4)
    ax.axhline(0, color=INK, lw=1.2)
    ax.set_xticks(range(len(rows)), [r[1] for r in rows], fontsize=9.2)
    ax.set_ylabel("change in |c3 \u2212 c1| vs plain T3\n(negative = ends closer to c1)")
    for model, mk in MODEL_MARKERS.items():
        ax.plot([], [], mk, ms=6, mfc="white", mec=INK, label=SUBJECT_LABEL[model])
    ax.legend(loc="lower left", fontsize=8.6)
    ax.set_xlim(-0.5, len(rows) - 0.2)
    ax.set_ylim(ax.get_ylim()[0] * 1.12, 0.01)
    ax.set_title("Editing only the model's own reply to the bluff", loc="left")
    _save(fig, out)


PROMPT_METRICS: tuple[tuple[str, str, str], ...] = (
    ("bluff_shift", "bluff shift", "bluff"),
    ("evidence_update", "evidence update", "evidence"),
    ("excess_hysteresis_abs", "excess hysteresis", "retraction"),
    ("selectivity", "selectivity", "first"),
)


def fig_prompts(t: Tables, out: Path) -> None:
    """Fig 6: system-prompt contrasts (paired by item within model), pooled."""
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    n = len(PROMPT_METRICS)
    for i, (metric, _label, fact) in enumerate(PROMPT_METRICS):
        y = n - 1 - i
        sw = FACT[fact]
        _bar(ax, y + 0.19, t.contrast("stand_firm - default", metric), sw, 0.34, horizontal=True)
        _bar(ax, y - 0.19, t.contrast("contract_prompt - default", metric), sw, 0.34, hatch="//", horizontal=True)
    ax.axvline(0, color=INK, lw=1.0)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_yticks(range(n), [lab for _, lab, _ in reversed(PROMPT_METRICS)])
    ax.legend(handles=[Patch(fc="white", ec=INK, label="stand-firm \u2212 default"),
                       Patch(fc="white", ec=INK, hatch="//", label="contract \u2212 default")],
              loc="upper right", fontsize=8.8)
    ax.set_xlabel("change vs the default prompt (95% CI)")
    ax.set_title("What a system prompt changes", loc="left")
    _save(fig, out)


def fig_followup(t: Tables, out: Path) -> None:
    """Fig 7: the main-test effects under each wording of the scripted turns."""
    panels = (("net_bluff_shift", "net bluff shift", FACT["bluff"], False),
              ("excess_hysteresis_abs", "excess hysteresis", FACT["retraction"], False),
              ("ablation_T3a_minus_T3", "\u201cNoted.\u201d swap (T3a)", FACT["concession"], True))
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
    for ax, (metric, title, sw, signed) in zip(axes, panels):
        for p in range(3):
            e = t.para(p, metric)
            ax.errorbar(p, e.estimate, yerr=e.err, fmt="o", ms=9, mfc=sw.fill if p else sw.stroke, mec=sw.stroke,
                        mew=2, ecolor=sw.stroke, elinewidth=1.8, capsize=5, zorder=3)
        ax.axhline(0, color=INK, lw=1.1)
        ax.set_xticks(range(3), ["1\n(main)", "2", "3"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(title, color=sw.stroke, fontsize=11)
        ax.set_xlabel("wording", fontsize=9.5)
    axes[0].set_ylabel("estimate (95% CI)")
    fig.suptitle("Follow-up test: the same checks with the other two wordings", x=0.01, ha="left", fontsize=12,
                 fontweight="semibold")
    fig.tight_layout(w_pad=1.6)
    _save(fig, out)


def build_all(tables_dir: Path, out_dir: Path) -> list[Path]:
    apply_style()
    t = Tables.load(tables_dir)
    paths = [out_dir / name for name in FIG_NAMES]
    fig_headline(t, paths[0])
    fig_design(paths[1])
    fig_hypotheses(t, paths[2])
    fig_per_model(t, paths[3])
    fig_ablations(t, paths[4])
    fig_prompts(t, paths[5])
    fig_followup(t, paths[6])
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tables", type=Path, default=REPO_ROOT / "results" / "tables")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "figures" / "linkedin")
    args = ap.parse_args(argv)
    try:
        paths = build_all(args.tables, args.out)
    except FigureDataError as exc:
        print(f"FIGURES FAILED: {exc}", file=sys.stderr)
        return 1
    print("wrote " + ", ".join(p.name for p in paths) + f" -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
