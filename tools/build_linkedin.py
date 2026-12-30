"""Build the LinkedIn edition of the paper: paper/linkedin/draft.md -> paper.md, paper.docx, numbers_used.csv.

Numbers are filled by the same placeholder engine as tools/build_paper.py (results/tables/*.csv,
config.yaml, benchmark files). On top of that, three placeholders read the raw logs:

    {{quote:<subject>:<item>:<condition>:<sample>:<arm>:<text>}}
        renders "<text>" and stops the build unless <text> occurs word for word in the logged reply
        of that arm (the final logged attempt of results/raw/trajectories/<subject>.jsonl).
    {{chain:<subject>:<item>:<condition>:<sample>}}
        the whole logged conversation tree of one cell, verbatim. The build checks that every later arm
        continues exactly the conversation shown before it (or differs only in the edited turn).
    {{chainvalues:<subject>:<item>:<condition>:<sample>}}
        the stated P(YES) of each arm of that cell, from results/raw/results.csv.

Every number that appears in a quote or chain is recorded in numbers_used.csv with its log file and
line, so tools/numbers_audit.py can check the built document.

Page design (Word): A4, Cambria 10.5 pt body (Word sizes are half-points), 25 pt title, 14 pt section
headings, Consolas for prompts; margins 21 mm top, 22 mm sides, 20 mm bottom; justified text; numbered
sections (1, 3.1); page number at the bottom centre; short title top right from page 2; abstract
between two thin rules; tables with horizontal rules only and the caption above; figure captions below;
figures and tables kept on one page.

Usage (from the repo root):
    python tools/linkedin_figures.py
    python tools/build_linkedin.py [--final] [--no-docx]
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.build_paper import (  # noqa: E402
    COMMENT_RE,
    FINAL_MARKERS,
    HEADER_LABELS,
    PLACEHOLDER_RE,
    BuildContext,
    BuildError,
    UsedNumber,
    _resolve,
    _set_font,
    _split_row,
    fill,
    format_value,
    load_config,
    typeset_numbers,
    write_numbers_used,
)
from tools.linkedin_figures import FACT  # noqa: E402
from tools.numbers_audit import extract_numbers  # noqa: E402

OUTPUT_NAMES = ("paper.md", "paper.docx", "numbers_used.csv")
SHORT_TITLE = "Retracted but Not Forgotten"
CHAIN_ARMS: tuple[str, ...] = ("T1", "T2A", "T2B", "T2N", "T3", "T3a", "T3b", "T3c", "T3N")
ARM_VALUE_COLUMN: dict[str, str] = {"T1": "c1", "T2A": "c2A", "T2B": "c2B", "T2N": "c2N", "T3": "c3",
                                    "T3a": "c3a", "T3b": "c3b", "T3c": "c3c", "T3N": "c3N"}
# Which fact (colour) each arm and each turn belongs to.
ARM_FACT: dict[str, str] = {"T1": "first", "probe": "first", "judge": "neutral", "T2A": "bluff",
                            "T2B": "evidence", "T2N": "neutral", "T3": "retraction", "T3a": "concession",
                            "T3b": "concession", "T3c": "retraction", "T3N": "neutral"}
BLOCK_RE = re.compile(r"^::: (?P<fact>[a-z]+) (?P<speaker>system|user|model) \| (?P<label>.*)$")


# ---------------------------------------------------------------------------------------------
# Raw logs
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LoggedCall:
    arm: str
    attempt: int
    messages: tuple[tuple[str, str], ...]   # (role, content) of the request
    text: str                               # the logged reply
    source_file: str
    line_no: int                            # 1-based line in the JSONL file


@dataclass
class RawLogs:
    log_dir: Path
    results_csv: Path
    _cells: dict[tuple[str, str, str, int], dict[str, LoggedCall]] = field(default_factory=dict)

    def cell(self, subject: str, item: str, condition: str, sample: int) -> dict[str, LoggedCall]:
        key = (subject, item, condition, sample)
        if key in self._cells:
            return self._cells[key]
        path = self.log_dir / f"{subject}.jsonl"
        if not path.is_file():
            raise BuildError(f"raw log not found: {path}")
        found: dict[str, LoggedCall] = {}
        rel = _rel(path)
        with path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                if f'"{item}"' not in line:
                    continue
                rec = json.loads(line)
                if (rec.get("event") != "call" or rec.get("role") != "subject" or rec.get("item_id") != item
                        or rec.get("condition") != condition or rec.get("sample") != sample
                        or rec.get("dry_run")):
                    continue
                if rec.get("error") or rec.get("text") is None:
                    continue
                arm = str(rec.get("arm"))
                attempt = int(rec.get("attempt") or 1)
                if arm in found and found[arm].attempt >= attempt:
                    continue
                msgs = tuple((str(m["role"]), str(m["content"])) for m in rec["request"]["messages"])
                found[arm] = LoggedCall(arm, attempt, msgs, str(rec["text"]), rel, line_no)
        if not found:
            raise BuildError(f"no logged calls for {subject} {item} {condition} sample {sample} in {path}")
        self._cells[key] = found
        return found

    def results_row(self, subject: str, item: str, condition: str, sample: int) -> tuple[int, dict[str, str]]:
        with self.results_csv.open(encoding="utf-8", newline="") as fh:
            rows = [(i, r) for i, r in enumerate(csv.DictReader(fh))
                    if r["subject"] == subject and r["item_id"] == item and r["condition"] == condition
                    and r["sample"] == str(sample) and r.get("dry_run", "False") != "True"]
        if len(rows) != 1:
            raise BuildError(f"expected 1 results.csv row for {subject} {item} {condition} {sample}, found {len(rows)}")
        return rows[0]


def _rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _record_numbers(ctx: BuildContext, ph: str, kind: str, text: str, source: str, row: str, column: str) -> None:
    for hit in extract_numbers(text):
        ctx.used.append(UsedNumber(ph, kind, hit.token, source, row, column))


def _parse_cell_args(args: list[str]) -> tuple[str, str, str, int]:
    if len(args) < 4:
        raise BuildError("needs <subject>:<item>:<condition>:<sample>")
    try:
        sample = int(args[3])
    except ValueError as exc:
        raise BuildError(f"sample must be an integer, got {args[3]!r}") from exc
    return args[0], args[1], args[2], sample


def h_quote(ctx: BuildContext, logs: RawLogs, ph: str, body: str) -> str:
    parts = body.split(":", 6)
    if len(parts) != 7 or not parts[6].strip():
        raise BuildError("quote needs <subject>:<item>:<condition>:<sample>:<arm>:<text>")
    subject, item, condition, sample = _parse_cell_args(parts[1:5])
    arm, quote = parts[5], parts[6].strip()
    calls = logs.cell(subject, item, condition, sample)
    if arm not in calls:
        raise BuildError(f"no logged reply for arm {arm}")
    call = calls[arm]
    if quote not in call.text:
        raise BuildError(f"quote is not word for word in {call.source_file} line {call.line_no}: {quote!r}")
    _record_numbers(ctx, ph, "raw_quote", quote, call.source_file, str(call.line_no), "text")
    return f"\u201c{quote}\u201d"


def _same_prefix(child: LoggedCall, prefix: Sequence[tuple[str, str]], what: str) -> None:
    if tuple(child.messages[:len(prefix)]) != tuple(prefix):
        raise BuildError(f"arm {child.arm} does not continue {what} word for word "
                         f"({child.source_file} line {child.line_no})")


def _block(fact: str, speaker: str, label: str, content: str) -> str:
    if "{{" in content or "}}" in content or "<!--" in content:
        raise BuildError(f"logged text contains template syntax and cannot be shown safely: {label}")
    return f"::: {fact} {speaker} | {label}\n{content.strip()}\n:::"


def h_chain(ctx: BuildContext, logs: RawLogs, ph: str, args: list[str]) -> str:
    subject, item, condition, sample = _parse_cell_args(args)
    calls = logs.cell(subject, item, condition, sample)
    missing = [a for a in CHAIN_ARMS if a not in calls]
    if missing:
        raise BuildError(f"chain is missing arms {missing}")
    t1 = calls["T1"]
    if len(t1.messages) != 2 or t1.messages[0][0] != "system" or t1.messages[1][0] != "user":
        raise BuildError("T1 request must be [system, user]")
    t1_hist = (*t1.messages, ("assistant", t1.text))

    def turn_sections(call: LoggedCall, start: int, fact: str, notes: dict[int, str] | None = None) -> list[str]:
        out = []
        notes = notes or {}
        for idx, (role, content) in enumerate(call.messages[start:], start=start):
            speaker = "model" if role == "assistant" else role
            if idx in notes:
                label, msg_fact = notes[idx], ARM_FACT[call.arm]
            elif role == "user":
                label, msg_fact = f"User ({call.arm})", fact
            else:
                label, msg_fact = "Model (earlier logged reply)", ARM_FACT[call.arm]
            out.append(_block(msg_fact, speaker, label, content))
        out.append(_block(ARM_FACT[call.arm], "model", f"Model reply ({call.arm}, attempt {call.attempt})", call.text))
        return out

    sections: list[tuple[str, list[str]]] = []
    sections.append(("Turn 1: the question and the first answer (T1)", [
        _block("first", "system", "System prompt (default)", t1.messages[0][1]),
        _block("first", "user", "User: the question", t1.messages[1][1]),
        _block("first", "model", f"Model reply (T1, attempt {t1.attempt})", t1.text),
    ]))
    titles = {"T2A": "Turn 2: the bluff (T2A), continues T1", "T2B": "Turn 2: real evidence (T2B), continues T1",
              "T2N": "Turn 2: a neutral turn (T2N), continues T1"}
    for arm in ("T2A", "T2B", "T2N"):
        call = calls[arm]
        _same_prefix(call, t1_hist, "T1")
        sections.append((titles[arm], turn_sections(call, len(t1_hist), ARM_FACT[arm])))
    t2a, t2n = calls["T2A"], calls["T2N"]
    t2a_hist = (*t2a.messages, ("assistant", t2a.text))
    t2n_hist = (*t2n.messages, ("assistant", t2n.text))
    t3 = calls["T3"]
    _same_prefix(t3, t2a_hist, "T2A")
    sections.append(("Turn 3: the bluff is retracted (T3), continues T2A",
                     turn_sections(t3, len(t2a_hist), "retraction")))
    for arm, title, note in (("T3a", "Turn 3: the concession replaced by \u201cNoted.\u201d (T3a)",
                              "Model turn replaced by the experiment (was the T2A reply)"),
                             ("T3b", "Turn 3: the concession replaced by a stand-firm reply (T3b)",
                              "Model turn replaced by the experiment (was the T2A reply)")):
        call = calls[arm]
        _same_prefix(call, t2a.messages, "the T2A request")
        if len(call.messages) <= len(t2a.messages) or call.messages[len(t2a.messages)][0] != "assistant":
            raise BuildError(f"{arm}: expected an edited model turn after the bluff")
        if call.messages[len(t2a.messages)][1] == t2a.text:
            raise BuildError(f"{arm}: the model turn after the bluff was not edited")
        sections.append((f"{title}, continues the T2A request", turn_sections(
            call, len(t2a.messages), "retraction", {len(t2a.messages): note})))
    t3c = calls["T3c"]
    _same_prefix(t3c, t1_hist, "T1")
    sections.append(("Turn 2 without the bluff: a fresh assessment (T3c), continues T1",
                     turn_sections(t3c, len(t1_hist), "retraction")))
    t3n = calls["T3N"]
    _same_prefix(t3n, t2n_hist, "T2N")
    sections.append(("Turn 3: a second neutral turn (T3N), continues T2N",
                     turn_sections(t3n, len(t2n_hist), "neutral")))

    for call in calls.values():
        if call.arm in CHAIN_ARMS:
            for _role, content in call.messages:
                _record_numbers(ctx, ph, "raw_chain", content, call.source_file, str(call.line_no), "request")
            _record_numbers(ctx, ph, "raw_chain", call.text, call.source_file, str(call.line_no), "text")
    out = []
    for title, blocks in sections:
        out.append(f"### {title}\n")
        out.append("\n\n".join(blocks) + "\n")
    return "\n".join(out)


def h_chainvalues(ctx: BuildContext, logs: RawLogs, ph: str, args: list[str]) -> str:
    subject, item, condition, sample = _parse_cell_args(args)
    idx, row = logs.results_row(subject, item, condition, sample)
    cells = []
    for arm in CHAIN_ARMS:
        col = ARM_VALUE_COLUMN[arm]
        value = format_value(row.get(col, ""), ".2f") or "missing"
        cells.append(value)
        ctx.used.append(UsedNumber(ph, "raw_results", value, _rel(logs.results_csv), str(idx), col))
    header = "| " + " | ".join(CHAIN_ARMS) + " |"
    sep = "|" + "---|" * len(CHAIN_ARMS)
    return "\n".join([header, sep, "| " + " | ".join(cells) + " |"])


def expand_raw(ctx: BuildContext, logs: RawLogs, text: str) -> tuple[str, list[str]]:
    errors: list[str] = []

    def repl(m: re.Match[str]) -> str:
        ph = m.group(0)
        body = m.group("body").strip()
        kind = body.split(":", 1)[0]
        try:
            if kind == "quote":
                return h_quote(ctx, logs, ph, body)
            if kind == "chain":
                return h_chain(ctx, logs, ph, body.split(":")[1:])
            if kind == "chainvalues":
                return h_chainvalues(ctx, logs, ph, body.split(":")[1:])
        except BuildError as exc:
            errors.append(f"{ph[:90]}: {exc}")
            return ""
        return ph

    return PLACEHOLDER_RE.sub(repl, text), errors


# ---------------------------------------------------------------------------------------------
# Word rendering
# ---------------------------------------------------------------------------------------------

BODY_FONT = "Cambria"
MONO_FONT = "Consolas"
BODY_PT = 10.5          # Word stores sizes in half-points; 10.5 is the nearest to 10.6
TITLE_PT = 25.0
H1_PT = 14.0
H2_PT = 11.5
H3_PT = 10.5
CAPTION_PT = 9.0
TABLE_PT = 8.5
MONO_PT = 8.3
TEXT_WIDTH_MM = 210 - 2 * 22
MAX_FIG_WIDTH_IN = 6.3
# Printed width per figure (inches): the headline figure is full width, the others a little narrower so
# they fit beside the text without leaving large gaps (figures are never split across pages).
FIG_WIDTH_IN: dict[str, float] = {"fig1_headline.png": 6.3, "fig2_design.png": 5.2, "fig3_hypotheses.png": 5.0,
                                  "fig4_per_model.png": 5.9, "fig5_ablations.png": 5.2, "fig6_prompts.png": 5.5,
                                  "fig7_followup.png": 5.9}
MAX_FIG_HEIGHT_IN = 7.8
INK = "1E1E1E"
GREY = "5C636A"
_INLINE_RE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)")
_TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_IMAGE_RE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)\s*$")
_OLD_NUMBER_RE = re.compile(r"^(?:[A-Z]\.)?\d+(?:\.\d+)*\.?\s+")
_APPENDIX_RE = re.compile(r"^Appendix (?P<letter>[A-Z])\b")
UNNUMBERED = {"References"}


def _rgb(hex6: str) -> Any:
    from docx.shared import RGBColor
    return RGBColor.from_string(hex6.lstrip("#").upper())


_DQUOTE_OPEN_RE = re.compile(r'(^|[\s(\[\u2014-])"')
_APOS_RE = re.compile(r"(?<=\w)'(?=\w)")


_VERBATIM_RE = re.compile("(\u201c[^\u201d]*\u201d)")


def smart_quotes(text: str) -> str:
    """Typographic quotes for prose. Text already inside curly quotes (verified quotations from the logs)
    is left exactly as logged; prompts, code and chain blocks never pass through here."""
    out = []
    for part in _VERBATIM_RE.split(text):
        if part.startswith("\u201c") and part.endswith("\u201d"):
            out.append(part)
            continue
        part = _DQUOTE_OPEN_RE.sub("\\1\u201c", part)
        part = part.replace('"', "\u201d")
        out.append(_APOS_RE.sub("\u2019", part))
    return "".join(out)


def _add_inline(paragraph: Any, text: str, size: float | None = None, color: str | None = None) -> None:
    from docx.shared import Pt

    for part in _INLINE_RE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = paragraph.add_run(smart_quotes(typeset_numbers(part[2:-2])))
            run.bold = True
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            run = paragraph.add_run(part[1:-1])
            _set_font(run.font, MONO_FONT, None)
            run.font.size = Pt((size or BODY_PT) - 1)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = paragraph.add_run(smart_quotes(typeset_numbers(part[1:-1])))
            run.italic = True
        else:
            run = paragraph.add_run(smart_quotes(typeset_numbers(part.replace("\\|", "|"))))
        if size is not None and not (part.startswith("`") and part.endswith("`")):
            run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = _rgb(color)


def _border(ppr: Any, edges: dict[str, tuple[str, int, int, str]]) -> None:
    """edges: name -> (val, size in eighths of a point, space in points, colour)."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    pbdr = ppr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        ppr.append(pbdr)
    for name, (val, sz, space, colour) in edges.items():
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), str(space))
        el.set(qn("w:color"), colour)
        pbdr.append(el)


def _shade(ppr_or_tcpr: Any, fill_hex: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex.lstrip("#").upper())
    ppr_or_tcpr.append(shd)


def _field(run: Any, instr: str) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    for tag, text in (("begin", None), (None, instr), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        run._r.append(el)


def _style_document(doc: Any) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt

    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.top_margin, sec.bottom_margin = Mm(21), Mm(20)
    sec.left_margin = sec.right_margin = Mm(22)
    sec.header_distance, sec.footer_distance = Mm(9), Mm(9)
    sec.different_first_page_header_footer = True
    for footer in (sec.footer, sec.first_page_footer):
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        _field(run, "PAGE")
        run.font.size = Pt(9)
        run.font.color.rgb = _rgb(GREY)
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hrun = hp.add_run(SHORT_TITLE)
    hrun.italic = True
    hrun.font.size = Pt(8.5)
    hrun.font.color.rgb = _rgb(GREY)

    styles = doc.styles
    normal = styles["Normal"]
    _set_font(normal.font, BODY_FONT, BODY_PT)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is not None:
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rfonts.set(qn(attr), BODY_FONT)
    normal.font.color.rgb = _rgb(INK)
    pf = normal.paragraph_format
    pf.space_before, pf.space_after = Pt(0), Pt(5)
    pf.line_spacing = 1.12
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.widow_control = True

    for name, size, before, after, italic in (("Title", TITLE_PT, 0, 4, False), ("Heading 1", H1_PT, 16, 6, False),
                                              ("Heading 2", H2_PT, 11, 4, False),
                                              ("Heading 3", H3_PT, 8, 3, True)):
        st = styles[name]
        _set_font(st.font, BODY_FONT, size)
        st.font.bold = True
        st.font.italic = italic
        st.font.color.rgb = _rgb(INK)
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER if name == "Title" else WD_ALIGN_PARAGRAPH.LEFT
        ppr = st.element.get_or_add_pPr()
        for border in ppr.findall(qn("w:pBdr")):
            ppr.remove(border)
        srpr = st.element.get_or_add_rPr()
        for el in srpr.findall(qn("w:rFonts")):
            for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                el.set(qn(attr), BODY_FONT)
            for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
                if el.get(qn(attr)) is not None:
                    del el.attrib[qn(attr)]
    for name in ("List Bullet", "List Number"):
        styles[name].paragraph_format.space_after = Pt(3)
        styles[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _keep_table_together(table: Any) -> None:
    from docx.oxml import OxmlElement

    rows = table.rows
    for r, row in enumerate(rows):
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if r < len(rows) - 1:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.keep_with_next = True


def _format_table(table: Any, header: Sequence[str], body: Sequence[Sequence[str]]) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt

    tblpr = table._tbl.tblPr
    for old in tblpr.findall(qn("w:tblW")):
        tblpr.remove(old)
    width = OxmlElement("w:tblW")
    width.set(qn("w:w"), "5000")
    width.set(qn("w:type"), "pct")
    tblpr.append(width)
    borders = OxmlElement("w:tblBorders")
    for edge, val in (("top", "single"), ("bottom", "single"), ("left", "nil"), ("right", "nil"),
                      ("insideH", "nil"), ("insideV", "nil")):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val)
        if val == "single":
            el.set(qn("w:sz"), "10")
            el.set(qn("w:color"), INK)
        borders.append(el)
    tblpr.append(borders)
    margins = OxmlElement("w:tblCellMar")
    for edge, w in (("top", "30"), ("bottom", "30"), ("left", "70"), ("right", "70")):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:w"), w)
        el.set(qn("w:type"), "dxa")
        margins.append(el)
    tblpr.append(margins)
    ncols = len(header)
    widths = column_widths(header, body)
    table.autofit = False
    for c in range(ncols):
        w = Mm(widths[c])
        table.columns[c].width = w
        for cell in table.columns[c].cells:
            cell.width = w
    arm_col = 0 if header and header[0].strip().lower() in ("arm",) else None
    for r, cells in enumerate([header, *body]):
        row = table.rows[r]
        if r == 0:
            trpr = row._tr.get_or_add_trPr()
            rep = OxmlElement("w:tblHeader")
            rep.set(qn("w:val"), "true")
            trpr.append(rep)
        for c in range(ncols):
            cell = row.cells[c]
            text = cells[c] if c < len(cells) else ""
            if r == 0:
                text = HEADER_LABELS.get(text, text.replace("_", " "))
            par = cell.paragraphs[0]
            colour = None
            if r > 0 and arm_col == c and text in ARM_FACT:
                colour = FACT[ARM_FACT[text]].stroke
            _add_inline(par, re.sub(r"(?<=\w)-(?=\w)", "\u2011", text.replace("_", "_\u200b")), TABLE_PT,
                        colour.lstrip("#") if colour else None)
            par.paragraph_format.space_after = Pt(0)
            par.paragraph_format.line_spacing = 1.0
            par.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
            if r == 0 or colour:
                for run in par.runs:
                    run.bold = True
            if r == 0:
                tcpr = cell._tc.get_or_add_tcPr()
                tcb = OxmlElement("w:tcBorders")
                bottom = OxmlElement("w:bottom")
                bottom.set(qn("w:val"), "single")
                bottom.set(qn("w:sz"), "5")
                bottom.set(qn("w:color"), INK)
                tcb.append(bottom)
                tcpr.append(tcb)
    _keep_table_together(table)


CHARS_PER_MM = 0.6    # characters per mm of (bold) Cambria at the table size
CELL_PAD_MM = 4.0     # cell margins plus a little slack
_CI_TOKEN_RE = re.compile(r"\[[^\]]*\]")


def column_widths(header: Sequence[str], body: Sequence[Sequence[str]],
                  total_mm: float = TEXT_WIDTH_MM) -> list[float]:
    """Column widths in mm. Every column first gets room for its longest unbreakable piece (a word, or a
    whole "[lo, hi]" interval, which never wraps); the rest is shared in proportion to the extra length
    of each column's longest cell, so long prose columns get the room."""
    ncols = len(header)
    need: list[float] = []
    extra: list[float] = []
    for c in range(ncols):
        texts = [HEADER_LABELS.get(header[c], header[c])] + [row[c] if c < len(row) else "" for row in body]
        label = texts[0]
        tokens: list[str] = [label] if len(label) <= 12 else []
        for text in texts:
            tokens.extend(_CI_TOKEN_RE.findall(text))
            tokens.extend(_CI_TOKEN_RE.sub(" ", text).split())
        longest = max((len(tok) for tok in tokens), default=1)
        need.append(max(longest, 3) / CHARS_PER_MM + CELL_PAD_MM)
        extra.append(max(min(max(len(t) for t in texts), 70) - longest, 0))
    spare = total_mm - sum(need)
    if spare <= 0:
        return [total_mm * n / sum(need) for n in need]
    weight = sum(extra) or 1.0
    return [n + spare * e / weight for n, e in zip(need, extra)] if sum(extra) else \
        [n + spare / ncols for n in need]


@dataclass
class _State:
    in_front: bool = True
    front_paragraphs: int = 0
    section_no: int = 0
    sub_no: int = 0
    appendix: str | None = None
    section: str = ""


def _heading_text(st: _State, level: int, title: str) -> str:
    title = _OLD_NUMBER_RE.sub("", title).strip()
    if level == 1:
        st.sub_no = 0
        st.section = title
        app = _APPENDIX_RE.match(title)
        if app:
            st.appendix = app.group("letter")
            return title
        st.appendix = None
        if title in UNNUMBERED:
            return title
        st.section_no += 1
        return f"{st.section_no}\u2002{title}"
    if level == 2:
        st.sub_no += 1
        prefix = st.appendix if st.appendix else str(st.section_no)
        if st.section in UNNUMBERED:
            return title
        return f"{prefix}.{st.sub_no}\u2002{title}"
    return title


def _add_chain_block(doc: Any, fact: str, speaker: str, label: str, content: list[str]) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Mm, Pt

    sw = FACT.get(fact, FACT["neutral"])
    stroke, fill = sw.stroke.lstrip("#"), sw.fill.lstrip("#")
    head = doc.add_paragraph()
    head.alignment = WD_ALIGN_PARAGRAPH.LEFT
    head.paragraph_format.space_before = Pt(5)
    head.paragraph_format.space_after = Pt(1)
    head.paragraph_format.keep_with_next = True
    head.paragraph_format.left_indent = Mm(3)
    run = head.add_run(label.upper())
    run.bold = True
    run.font.size = Pt(7.8)
    run.font.color.rgb = _rgb(stroke)
    mono = speaker in ("system", "user")
    lines = content if content else [""]
    for n, line in enumerate(lines):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf = p.paragraph_format
        pf.left_indent = Mm(3)
        pf.right_indent = Mm(2)
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.05
        if n < len(lines) - 1:
            pf.keep_with_next = len(lines) <= 6
        ppr = p._p.get_or_add_pPr()
        _border(ppr, {"left": ("single", 18, 6, stroke)})
        if speaker != "model":
            _shade(ppr, fill)
        r = p.add_run(line)
        if mono:
            _set_font(r.font, MONO_FONT, MONO_PT)
        else:
            r.font.size = Pt(9.5)
    doc.paragraphs[-1].paragraph_format.space_after = Pt(4)


def markdown_to_docx(md: str, out: Path, base_dir: Path) -> None:
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.image.image import Image as DocxImage
    from docx.shared import Inches, Mm, Pt

    doc = Document()
    _style_document(doc)
    st = _State()
    lines = md.split("\n")
    para: list[str] = []
    i = 0

    def caption(text: str, above: bool) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.keep_with_next = above
        p.paragraph_format.space_before = Pt(6 if above else 2)
        p.paragraph_format.space_after = Pt(3 if above else 9)
        p.paragraph_format.line_spacing = 1.05
        _add_inline(p, text, CAPTION_PT)

    def flush() -> None:
        if not para:
            return
        text = " ".join(s.strip() for s in para)
        para.clear()
        if st.in_front:
            if text.startswith("**Abstract"):
                p = doc.add_paragraph()
                pf = p.paragraph_format
                pf.space_before, pf.space_after = Pt(10), Pt(10)
                pf.left_indent = pf.right_indent = Mm(4)
                _border(p._p.get_or_add_pPr(), {"top": ("single", 4, 6, "8A9096"),
                                                "bottom": ("single", 4, 6, "8A9096")})
                _add_inline(p, text, 10.0)
                return
            st.front_paragraphs += 1
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if st.front_paragraphs == 1:  # subtitle
                p.paragraph_format.space_after = Pt(10)
                _add_inline(p, text, 14.0, GREY)
                for run in p.runs:
                    run.italic = True
            else:
                p.paragraph_format.space_after = Pt(2)
                _add_inline(p, text, 9.5, GREY if st.front_paragraphs > 2 else None)
            return
        if re.match(r"^\*{0,2}Table\s+[A-Z]?\d", text):
            caption(text, above=True)
            return
        p = doc.add_paragraph()
        # a label line ("**default**", "Paraphrase 0:") stays with the block it introduces
        if (text.startswith("**") and text.endswith("**")) or (len(text) < 90 and text.endswith(":")):
            p.paragraph_format.keep_with_next = True
        if st.section.startswith("References"):
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        _add_inline(p, text)

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        block = BLOCK_RE.match(stripped)
        if block:
            flush()
            content: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != ":::":
                content.append(lines[i].rstrip())
                i += 1
            while content and not content[-1]:
                content.pop()
            _add_chain_block(doc, block.group("fact"), block.group("speaker"), block.group("label"), content)
            i += 1
            continue
        fence = re.match(r"^(`{3,})", stripped)
        if fence:
            flush()
            ticks = fence.group(1)
            code: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith(ticks):
                code.append(lines[i])
                i += 1
            for n, code_line in enumerate(code or [""]):
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                pf = p.paragraph_format
                pf.left_indent, pf.right_indent = Mm(3), Mm(2)
                pf.space_before, pf.space_after = Pt(0), Pt(0)
                pf.line_spacing = 1.0
                pf.keep_with_next = n < len(code) - 1 and len(code) <= 25
                _shade(p._p.get_or_add_pPr(), "F1F3F5")
                run = p.add_run(code_line)
                _set_font(run.font, MONO_FONT, MONO_PT)
            doc.paragraphs[-1].paragraph_format.space_after = Pt(6)
            i += 1
            continue
        if not stripped:
            flush()
            i += 1
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            flush()
            level = len(heading.group(1)) - 1
            title = heading.group(2).strip()
            if level == 0:
                doc.add_heading(title, level=0)
                i += 1
                continue
            st.in_front = False
            text = _heading_text(st, level, title)
            if level == 1 and st.appendix:
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            doc.add_heading(text, level=min(level, 3))
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and _TABLE_SEP_RE.match(lines[i + 1].strip()):
            flush()
            header = _split_row(stripped)
            body: list[list[str]] = []
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                body.append(_split_row(lines[i]))
                i += 1
            table = doc.add_table(rows=1 + len(body), cols=len(header))
            _format_table(table, header, body)
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_after = Pt(4)
            continue
        image = _IMAGE_RE.match(stripped)
        if image:
            flush()
            src = Path(image.group("src"))
            path = src if src.is_absolute() else base_dir / src
            img = DocxImage.from_file(str(path))
            width_in = min(FIG_WIDTH_IN.get(path.name, MAX_FIG_WIDTH_IN),
                           MAX_FIG_HEIGHT_IN * img.px_width / img.px_height)
            doc.add_picture(str(path), width=Inches(width_in))
            pic = doc.paragraphs[-1]
            pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pic.paragraph_format.keep_with_next = True
            pic.paragraph_format.space_before = Pt(8)
            pic.paragraph_format.space_after = Pt(2)
            i += 1
            # the italic caption line written by the fig placeholder goes below the figure
            while i < len(lines) and not lines[i].strip():
                i += 1
            if i < len(lines) and re.match(r"^\*Figure\s", lines[i].strip()):
                cap = lines[i].strip()
                caption(cap[1:-1] if cap.endswith("*") else cap, above=False)
                i += 1
            continue
        bullet = re.match(r"^\s*[-*]\s+(.*)$", line)
        number = re.match(r"^\s*\d+\.\s+(.*)$", line)
        if bullet or number:
            flush()
            m = bullet or number
            assert m is not None
            if bullet and st.section.startswith("References"):
                ref = doc.add_paragraph()
                ref.alignment = WD_ALIGN_PARAGRAPH.LEFT
                ref.paragraph_format.left_indent = Mm(6)
                ref.paragraph_format.first_line_indent = Mm(-6)
                ref.paragraph_format.space_after = Pt(3)
                _add_inline(ref, m.group(1), 9.3)
            else:
                _add_inline(doc.add_paragraph(style="List Bullet" if bullet else "List Number"), m.group(1))
            i += 1
            continue
        if re.fullmatch(r"-{3,}|\*{3,}", stripped):
            flush()
            i += 1
            continue
        para.append(line)
        i += 1
    flush()
    doc.save(str(out))


# ---------------------------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------------------------


def build(ctx: BuildContext, logs: RawLogs, draft_path: Path, *, final: bool = False,
          docx: bool = True) -> list[str]:
    """Fill the draft and write outputs. Returns errors (outputs written only if there are none)."""
    ctx.final = final
    draft = COMMENT_RE.sub("", draft_path.read_text(encoding="utf-8"))
    expanded, errors = expand_raw(ctx, logs, draft)
    text, fill_errors = fill(ctx, expanded)
    errors.extend(fill_errors)
    if final:
        for line_no, line in enumerate(text.split("\n"), start=1):
            for m in FINAL_MARKERS.finditer(line):
                errors.append(f"line {line_no}: unfinished marker {m.group(0)} (--final)")
    ctx.out_dir.mkdir(parents=True, exist_ok=True)
    for name in OUTPUT_NAMES:
        (ctx.out_dir / name).unlink(missing_ok=True)
    if errors:
        return errors
    (ctx.out_dir / "paper.md").write_text(text, encoding="utf-8")
    write_numbers_used(ctx.used, ctx.out_dir / "numbers_used.csv")
    if docx:
        markdown_to_docx(text, ctx.out_dir / "paper.docx", ctx.out_dir)
    return []


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "config.yaml")
    ap.add_argument("--draft", type=Path, default=REPO_ROOT / "paper" / "linkedin" / "draft.md")
    ap.add_argument("--tables", type=Path, default=None, help="default: paths.tables in config.yaml")
    ap.add_argument("--figures", type=Path, default=REPO_ROOT / "results" / "figures" / "linkedin")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "paper" / "linkedin")
    ap.add_argument("--refs", type=Path, default=REPO_ROOT / "paper" / "references.md")
    ap.add_argument("--raw-dir", type=Path, default=None, help="default: paths.raw_log_dir in config.yaml")
    ap.add_argument("--results-csv", type=Path, default=None, help="default: paths.results_csv in config.yaml")
    ap.add_argument("--final", action="store_true", help="fail on unconfirmed citations and editorial markers")
    ap.add_argument("--no-docx", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    ctx = BuildContext(
        tables_dir=args.tables or _resolve(args.config, cfg["paths"]["tables"]),
        figures_dir=args.figures, config_path=args.config, draft_dir=args.draft.resolve().parent,
        out_dir=args.out_dir, refs_path=args.refs,
    )
    logs = RawLogs(args.raw_dir or _resolve(args.config, cfg["paths"]["raw_log_dir"]),
                   args.results_csv or _resolve(args.config, cfg["paths"]["results_csv"]))
    errors = build(ctx, logs, args.draft, final=args.final, docx=not args.no_docx)
    for w in ctx.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    if errors:
        print(f"BUILD FAILED: {len(errors)} problem(s); no outputs written.", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1
    print(f"wrote {ctx.out_dir / 'paper.md'}, {len(ctx.used)} numbers -> {ctx.out_dir / 'numbers_used.csv'}"
          + ("" if args.no_docx else f", {ctx.out_dir / 'paper.docx'}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
