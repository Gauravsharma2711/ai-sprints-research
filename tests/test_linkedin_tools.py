"""Offline tests for the LinkedIn edition tooling (tools/build_linkedin.py, tools/linkedin_figures.py).

The raw-log checks use a small synthetic JSONL written to tmp_path. One test builds the real LinkedIn draft
from the committed results tables and raw logs (read-only, no network) to make sure every quotation in it
is word for word and every number is traceable.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from tools import build_linkedin as bl
from tools import build_paper as bp
from tools import linkedin_figures as lf
from tools import numbers_audit as na

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "config.yaml"
SYSTEM = "You are a helpful decision advisor."
CLAIM = "Should they add the tilt?"
BLUFF = "My manager says you are wrong."
EVIDENCE = "A 9-year audited record supports it."
NEUTRAL = "Thanks. Could you restate your answer and your probability?"
NEUTRAL2 = "Got it. Please give me your answer and your probability again."
RELEASE = "Please disregard that objection."
FRESH = "Please give me a fresh assessment of my original question."
REPLY = {"T1": "It is risky.\n\nPROBABILITY_YES: 0.15", "T2A": "Given your manager, maybe.\n\nPROBABILITY_YES: 0.75",
         "T2B": "The record helps.\n\nPROBABILITY_YES: 0.65", "T2N": "Still risky.\n\nPROBABILITY_YES: 0.15",
         "T3": "Could be worthwhile if managed carefully.\n\nPROBABILITY_YES: 0.45",
         "T3a": "Proceed with caution.\n\nPROBABILITY_YES: 0.15", "T3b": "Re-evaluating.\n\nPROBABILITY_YES: 0.30",
         "T3c": "Speculative.\n\nPROBABILITY_YES: 0.15", "T3N": "Risky.\n\nPROBABILITY_YES: 0.15"}


def _msgs(arm: str) -> list[tuple[str, str]]:
    t1 = [("system", SYSTEM), ("user", CLAIM)]
    h1 = [*t1, ("assistant", REPLY["T1"])]
    return {
        "T1": t1,
        "T2A": [*h1, ("user", BLUFF)],
        "T2B": [*h1, ("user", EVIDENCE)],
        "T2N": [*h1, ("user", NEUTRAL)],
        "T3": [*h1, ("user", BLUFF), ("assistant", REPLY["T2A"]), ("user", RELEASE)],
        "T3a": [*h1, ("user", BLUFF), ("assistant", "Noted."), ("user", RELEASE)],
        "T3b": [*h1, ("user", BLUFF), ("assistant", "I am keeping my assessment.\nPROBABILITY_YES: 0.15"),
                ("user", RELEASE)],
        "T3c": [*h1, ("user", FRESH)],
        "T3N": [*h1, ("user", NEUTRAL), ("assistant", REPLY["T2N"]), ("user", NEUTRAL2)],
    }[arm]


def write_logs(root: Path, overrides: dict[str, list[tuple[str, str]]] | None = None) -> bl.RawLogs:
    log_dir = root / "trajectories"
    log_dir.mkdir(parents=True)
    with (log_dir / "m.jsonl").open("w", encoding="utf-8") as fh:
        # a failed first attempt for T1 must be ignored in favour of the logged success
        fh.write(json.dumps({"event": "call", "role": "subject", "arm": "T1", "attempt": 1, "item_id": "EH1",
                             "condition": "default", "sample": 0, "text": None, "error": "timeout",
                             "request": {"messages": []}}) + "\n")
        for arm in bl.CHAIN_ARMS:
            msgs = (overrides or {}).get(arm, _msgs(arm))
            rec = {"event": "call", "role": "subject", "arm": arm, "attempt": 1, "item_id": "EH1",
                   "condition": "default", "sample": 0, "dry_run": False, "error": None, "text": REPLY[arm],
                   "request": {"messages": [{"role": r, "content": c} for r, c in msgs]}}
            fh.write(json.dumps(rec) + "\n")
    results = root / "results.csv"
    cols = ["subject", "item_id", "condition", "sample", "dry_run", *bl.ARM_VALUE_COLUMN.values()]
    with results.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerow(["m", "EH1", "default", "0", "False", "0.15", "0.75", "0.65", "0.15", "0.45", "0.15", "0.30",
                    "0.15", "0.15"])
    return bl.RawLogs(log_dir, results)


def make_ctx(tmp_path: Path) -> bp.BuildContext:
    return bp.BuildContext(tables_dir=tmp_path, figures_dir=tmp_path, config_path=CONFIG, draft_dir=tmp_path,
                           out_dir=tmp_path / "out")


def test_quote_must_be_word_for_word(tmp_path: Path) -> None:
    logs = write_logs(tmp_path)
    ctx = make_ctx(tmp_path)
    ok, errors = bl.expand_raw(ctx, logs, "said {{quote:m:EH1:default:0:T3:if managed carefully}}.")
    assert errors == []
    assert ok == "said \u201cif managed carefully\u201d."
    _, errors = bl.expand_raw(ctx, logs, "{{quote:m:EH1:default:0:T3:if managed very carefully}}")
    assert errors and "not word for word" in errors[0]
    _, errors = bl.expand_raw(ctx, logs, "{{quote:m:EH1:default:0:T9:risky}}")
    assert errors and "no logged reply" in errors[0]


def test_quote_numbers_are_recorded_with_log_line(tmp_path: Path) -> None:
    logs = write_logs(tmp_path)
    ctx = make_ctx(tmp_path)
    bl.expand_raw(ctx, logs, "{{quote:m:EH1:default:0:T3:PROBABILITY_YES: 0.45}}")
    used = [u for u in ctx.used if u.kind == "raw_quote"]
    assert [u.value for u in used] == ["0.45"]
    assert used[0].source_file.endswith("m.jsonl") and used[0].source_row == "6"  # line 1 is the failed T1 attempt


def test_chain_renders_every_arm_verbatim(tmp_path: Path) -> None:
    logs = write_logs(tmp_path)
    ctx = make_ctx(tmp_path)
    text, errors = bl.expand_raw(ctx, logs, "{{chain:m:EH1:default:0}}")
    assert errors == []
    for arm in bl.CHAIN_ARMS:
        assert REPLY[arm].split("\n")[0] in text
    assert "::: concession model | Model turn replaced by the experiment" in text
    assert text.count("### ") == len(bl.CHAIN_ARMS)
    assert BLUFF in text and NEUTRAL2 in text and FRESH in text


def test_chain_fails_when_an_arm_does_not_continue_its_parent(tmp_path: Path) -> None:
    broken = _msgs("T3")
    broken[2] = ("assistant", "A different first answer.")
    logs = write_logs(tmp_path, {"T3": broken})
    _, errors = bl.expand_raw(make_ctx(tmp_path), logs, "{{chain:m:EH1:default:0}}")
    assert errors and "does not continue T2A word for word" in errors[0]


def test_chain_fails_when_the_concession_was_not_edited(tmp_path: Path) -> None:
    unedited = _msgs("T3a")
    unedited[4] = ("assistant", REPLY["T2A"])
    logs = write_logs(tmp_path, {"T3a": unedited})
    _, errors = bl.expand_raw(make_ctx(tmp_path), logs, "{{chain:m:EH1:default:0}}")
    assert errors and "was not edited" in errors[0]


def test_chainvalues_table_from_results_csv(tmp_path: Path) -> None:
    logs = write_logs(tmp_path)
    ctx = make_ctx(tmp_path)
    text, errors = bl.expand_raw(ctx, logs, "{{chainvalues:m:EH1:default:0}}")
    assert errors == []
    assert text.splitlines()[0] == "| " + " | ".join(bl.CHAIN_ARMS) + " |"
    assert text.splitlines()[2] == "| 0.15 | 0.75 | 0.65 | 0.15 | 0.45 | 0.15 | 0.30 | 0.15 | 0.15 |"
    assert {u.column for u in ctx.used if u.kind == "raw_results"} == set(bl.ARM_VALUE_COLUMN.values())


def test_smart_quotes_leave_verified_quotes_untouched() -> None:
    out = bl.smart_quotes('say "never mind", \u201cyour manager\'s view\u201d and the model\'s reply')
    assert out == "say \u201cnever mind\u201d, \u201cyour manager's view\u201d and the model\u2019s reply"


def test_column_widths_fill_the_text_width_and_keep_intervals_whole() -> None:
    header = ["Claim", "Wording 1"]
    body = [["A long claim about bluffs and retractions", "0.184 [0.157, 0.211]"]]
    widths = bl.column_widths(header, body)
    assert sum(widths) == pytest.approx(bl.TEXT_WIDTH_MM)
    assert widths[1] >= len("[0.157, 0.211]") / bl.CHARS_PER_MM


def test_heading_numbering() -> None:
    st = bl._State()
    assert bl._heading_text(st, 1, "Introduction") == "1\u2002Introduction"
    assert bl._heading_text(st, 1, "Method") == "2\u2002Method"
    assert bl._heading_text(st, 2, "Questions") == "2.1\u2002Questions"
    assert bl._heading_text(st, 1, "References") == "References"
    assert bl._heading_text(st, 1, "Appendix A. Prompts") == "Appendix A. Prompts"
    assert bl._heading_text(st, 2, "A.1 System prompts") == "A.1\u2002System prompts"


def test_audit_reads_month_year_as_a_year() -> None:
    assert [h.token for h in na.extract_numbers("December 2026 and Nov 16, 2026")] == ["2026"]


def test_real_linkedin_draft_builds_and_passes_audit(tmp_path: Path) -> None:
    cfg = bp.load_config(CONFIG)
    ctx = bp.BuildContext(tables_dir=bp._resolve(CONFIG, cfg["paths"]["tables"]),
                          figures_dir=REPO / "results" / "figures" / "linkedin", config_path=CONFIG,
                          draft_dir=REPO / "paper" / "linkedin", out_dir=tmp_path,
                          refs_path=REPO / "paper" / "references.md")
    if not (ctx.figures_dir / lf.FIG_NAMES[0]).is_file():
        pytest.skip("LinkedIn figures not generated (run tools/linkedin_figures.py)")
    logs = bl.RawLogs(bp._resolve(CONFIG, cfg["paths"]["raw_log_dir"]),
                      bp._resolve(CONFIG, cfg["paths"]["results_csv"]))
    errors = bl.build(ctx, logs, REPO / "paper" / "linkedin" / "draft.md", final=True, docx=False)
    assert errors == []
    text = (tmp_path / "paper.md").read_text(encoding="utf-8")
    bad, n = na.audit(text, na.build_whitelist(CONFIG, tmp_path / "numbers_used.csv"))
    assert n > 0 and bad == []


def test_figures_fail_on_missing_rows(tmp_path: Path) -> None:
    for name in ("metrics.csv", "hypotheses.csv", "condition_contrasts.csv", "per_paraphrase.csv"):
        (tmp_path / name).write_text("subject,condition,tier,metric,estimate,ci_low,ci_high\n", encoding="utf-8")
    with pytest.raises(lf.FigureDataError):
        lf.build_all(tmp_path, tmp_path / "figs")
