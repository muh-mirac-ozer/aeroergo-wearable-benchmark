"""Build the IOP Measurement Science and Technology submission package (DoubleAnon, CameraReady, Title_Page, Supplementary_Material, Cover_Letter)."""

from __future__ import annotations

import copy
import csv
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt, RGBColor

from src.config import (
    MHEALTH_CLASS_NAMES,
    PAMAP2_CLASS_NAMES,
    RESULTS_DIR,
    UCI_HAR_CLASS_NAMES,
)
from src.xai.ergonomics import RISK_MAP, RISK_TIER_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_DOCX = PROJECT_ROOT / "IOPP-WordTemplate-SingleCol-DoubleAnon.docx"
SUBMISSION_DIR = PROJECT_ROOT / "submission"
FIGURES_DIR = RESULTS_DIR / "figures"
REFS_CSV = RESULTS_DIR / "references_verified.csv"
REFS_IOP_TXT = RESULTS_DIR / "references_iop_ordered_1_92.txt"

FIG5_PATH = FIGURES_DIR / "phase6a_sota_ablation.png"
SUPP_S1_PATH = FIGURES_DIR / "cm_mhealth_winners.png"
SUPP_S2_PATH = FIGURES_DIR / "cm_pamap2_winners.png"
SUPP_S3_PATH = FIGURES_DIR / "shap_top_channels.png"
SUPP_S4_PATH = FIGURES_DIR / "supplementary_cockpit_architecture.png"

MANUSCRIPT_TITLE = (
    "Subject-Disjoint Evaluation, Perturbation Characterization, and Calibrated Risk Mapping "
    "for Wearable Inertial and Physiological Activity Measurement"
)
KEYWORDS_TEXT = (
    "Keywords: wearable inertial measurement units, subject-disjoint validation, "
    "sensor perturbation robustness, Shapley modality attribution, probability calibration, "
    "occupational ergonomic risk assessment"
)
REPO_PLACEHOLDER = "https://github.com/muh-mirac-ozer/aeroergo-wearable-benchmark"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"


def _scrub_core_properties(doc: Document) -> None:
    cp = doc.core_properties
    cp.author = ""
    cp.last_modified_by = ""
    cp.comments = ""
    cp.title = ""
    cp.subject = ""
    cp.keywords = ""
    cp.category = ""
    cp.identifier = ""


def _set_paragraph_text_preserving_style(paragraph, new_text: str) -> None:
    if paragraph.runs:
        paragraph.runs[0].text = new_text
        for run in paragraph.runs[1:]:
            run.text = ""
    else:
        paragraph.text = new_text


def _clean_double_parens_in_paragraph(paragraph) -> None:
    """Fix doubled parentheses around hyperlinked DOIs without altering <w:hyperlink> targets."""
    t_elems = list(paragraph._element.iter(qn("w:t")))
    for t in t_elems:
        if t.text:
            t.text = t.text.replace("((", "(").replace("))", ")")
    for i in range(len(t_elems) - 1):
        cur = t_elems[i].text or ""
        nxt = t_elems[i + 1].text or ""
        if cur.endswith(")") and nxt.startswith(")"):
            t_elems[i + 1].text = nxt[1:]


def _iter_all_paragraphs(container):
    for p in container.paragraphs:
        yield p
    for tbl in container.tables:
        for row in tbl.rows:
            for cell in row.cells:
                yield from _iter_all_paragraphs(cell)


def _replace_across_element_text(paragraph, old: str, new: str) -> bool:
    """Replace exact substring across <w:t> or <m:t> nodes once (safe even when new contains old)."""
    if not old or old == new:
        return False
    changed = False
    search_pos = 0
    while True:
        t_nodes = [
            el
            for el in paragraph._element.iter()
            if el.tag in (qn("w:t"), qn("m:t")) and el.text is not None
        ]
        joined = "".join(el.text for el in t_nodes)
        idx = joined.find(old, search_pos)
        if idx < 0:
            break
        if new.startswith(old) and joined.startswith(new, idx):
            search_pos = idx + len(new)
            continue
        pos = 0
        end = idx + len(old)
        first_hit = True
        for el in t_nodes:
            n = len(el.text)
            n_start, n_end = pos, pos + n
            pos = n_end
            if n_end <= idx or n_start >= end:
                continue
            local_s = max(0, idx - n_start)
            local_e = min(n, end - n_start)
            if first_hit:
                el.text = el.text[:local_s] + new + el.text[local_e:]
                first_hit = False
            else:
                el.text = el.text[:local_s] + el.text[local_e:]
            if el.text and (el.text[0].isspace() or el.text[-1].isspace()):
                el.set(qn("xml:space"), "preserve")
        search_pos = idx + len(new)
        changed = True
    return changed


def _make_m_r(text: str, bold: bool = False, scr: str | None = None) -> OxmlElement:
    mr = OxmlElement("m:r")
    if scr:
        mrpr = OxmlElement("m:rPr")
        mscr = OxmlElement("m:scr")
        mscr.set(qn("m:val"), scr)
        mrpr.append(mscr)
        mr.append(mrpr)
    elif bold:
        mrpr = OxmlElement("m:rPr")
        msty = OxmlElement("m:sty")
        msty.set(qn("m:val"), "b")
        mrpr.append(msty)
        mr.append(mrpr)
    wrpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), "Cambria Math")
    rfonts.set(qn("w:hAnsi"), "Cambria Math")
    wrpr.append(rfonts)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "000000")
    wrpr.append(color)
    mr.append(wrpr)
    mt = OxmlElement("m:t")
    if text.startswith(" ") or text.endswith(" "):
        mt.set(qn("xml:space"), "preserve")
    mt.text = text
    mr.append(mt)
    return mr


def _make_m_frac(num_elems: list[OxmlElement], den_elems: list[OxmlElement]) -> OxmlElement:
    f = OxmlElement("m:f")
    fpr = OxmlElement("m:fPr")
    f.append(fpr)
    num = OxmlElement("m:num")
    for el in num_elems:
        num.append(el)
    den = OxmlElement("m:den")
    for el in den_elems:
        den.append(el)
    f.append(num)
    f.append(den)
    return f


def _make_m_ssub(base_elems: list[OxmlElement], sub_elems: list[OxmlElement]) -> OxmlElement:
    ssub = OxmlElement("m:sSub")
    ssub.append(OxmlElement("m:sSubPr"))
    e = OxmlElement("m:e")
    for el in base_elems:
        e.append(el)
    sub = OxmlElement("m:sub")
    for el in sub_elems:
        sub.append(el)
    ssub.append(e)
    ssub.append(sub)
    return ssub


def _make_m_ssup(base_elems: list[OxmlElement], sup_elems: list[OxmlElement]) -> OxmlElement:
    ssup = OxmlElement("m:sSup")
    ssup.append(OxmlElement("m:sSupPr"))
    e = OxmlElement("m:e")
    for el in base_elems:
        e.append(el)
    sup = OxmlElement("m:sup")
    for el in sup_elems:
        sup.append(el)
    ssup.append(e)
    ssup.append(sup)
    return ssup


def _make_m_delim(inner_elems: list[OxmlElement], beg: str = "(", end: str = ")") -> OxmlElement:
    d = OxmlElement("m:d")
    dpr = OxmlElement("m:dPr")
    bc = OxmlElement("m:begChr")
    bc.set(qn("m:val"), beg)
    ec = OxmlElement("m:endChr")
    ec.set(qn("m:val"), end)
    dpr.append(bc)
    dpr.append(ec)
    d.append(dpr)
    e = OxmlElement("m:e")
    for el in inner_elems:
        e.append(el)
    d.append(e)
    return d


def _fix_omml_equations(doc: Document) -> None:
    """Apply surgical XML repairs to Equations (2), (10), (13), (14), and (21)."""
    # Eq (2): remove trailing "(t)" after \bar{v}_{ECG}
    eq2_p = doc.tables[2].rows[0].cells[1].tables[1].rows[0].cells[0].paragraphs[0]._element
    removed_t = 0
    for mr in list(eq2_p.iter(qn("m:r"))):
        mt = mr.find(qn("m:t"))
        if mt is not None and mt.text == "(t)":
            mr.getparent().remove(mr)
            removed_t += 1
    assert removed_t == 1, f"Eq (2) expected 1 '(t)' removal, got {removed_t}"

    # Eq (10): move sum out of denominator in gamma_{1,c}; format 1/T and move -3 out of sum in gamma_{2,c}
    eq10_p = doc.tables[2].rows[0].cells[1].tables[10].rows[0].cells[0].paragraphs[0]._element
    eq10_omath = eq10_p.find(f".//{{{M_NS}}}oMath")
    assert eq10_omath is not None
    fracs = list(eq10_omath.findall(qn("m:f")))
    assert len(fracs) >= 2, f"Eq (10) expected >=2 fractions, found {len(fracs)}"
    gamma_frac = fracs[1]  # second fraction belongs to gamma_{1,c}
    den = gamma_frac.find(qn("m:den"))
    nary_in_den = den.find(qn("m:nary")) if den is not None else None
    assert nary_in_den is not None, "Eq (10) expected sum inside denominator of gamma_{1,c}"
    den.remove(nary_in_den)
    f_idx = list(eq10_omath).index(gamma_frac)
    eq10_omath.insert(f_idx + 1, nary_in_den)

    # Replace '=1/T' inline run in gamma_{2,c} with '=' + fraction 1/T
    replaced_one_over_t = False
    for mr in list(eq10_omath.findall(qn("m:r"))):
        mt = mr.find(qn("m:t"))
        if mt is not None and mt.text == "=1/T":
            pos = list(eq10_omath).index(mr)
            eq10_omath.remove(mr)
            eq10_omath.insert(pos, _make_m_r("="))
            eq10_omath.insert(pos + 1, _make_m_frac([_make_m_r("1")], [_make_m_r("T")]))
            replaced_one_over_t = True
            break
    assert replaced_one_over_t, "Eq (10) '=1/T' node not found"

    # Move '-3' out of the last m:nary/m:e in Eq (10)
    last_nary = list(eq10_omath.findall(qn("m:nary")))[-1]
    last_nary_e = last_nary.find(qn("m:e"))
    moved_minus3 = False
    for mr in list(last_nary_e.findall(qn("m:r"))):
        mt = mr.find(qn("m:t"))
        if mt is not None and mt.text == "-3":
            last_nary_e.remove(mr)
            n_idx = list(eq10_omath).index(last_nary)
            eq10_omath.insert(n_idx + 1, mr)
            moved_minus3 = True
            break
    assert moved_minus3, "Eq (10) '-3' inside nary not found"

    # Eq (13): fix o_t gate (row 1, col 0 of 3x2 matrix) W_{h,c} -> W_{h,o} and h_{o-1} -> h_{t-1}
    eq13_p = doc.tables[2].rows[0].cells[1].tables[12].rows[0].cells[0].paragraphs[0]._element
    mrs = list(eq13_p.iter(qn("m:mr")))
    assert len(mrs) == 3, f"Eq (13) expected 3 matrix rows (3x2), found {len(mrs)}"
    o_gate_e = mrs[1].findall(qn("m:e"))[0]
    fixed_hc = False
    fixed_o1 = False
    for mt in o_gate_e.iter(qn("m:t")):
        if mt.text == "h,c":
            mt.text = "h,o"
            fixed_hc = True
        elif mt.text == "o-1":
            mt.text = "t-1"
            fixed_o1 = True
    assert fixed_hc and fixed_o1, f"Eq (13) fixes incomplete: hc={fixed_hc}, o1={fixed_o1}"

    # Eq (14): fix final q(..., \theta_g) -> \theta_q
    eq14_p = doc.tables[2].rows[0].cells[1].tables[13].rows[0].cells[0].paragraphs[0]._element
    g_nodes = [mt for mt in eq14_p.iter(qn("m:t")) if mt.text == "g"]
    assert len(g_nodes) >= 2, f"Eq (14) expected >=2 'g' subscript nodes, got {len(g_nodes)}"
    g_nodes[-1].text = "q"

    # Eq (21): rebuild BS = (1/N_te) * sum_i sum_c (p_hat_{i,c} - I(y^{(i)}=c))^2
    eq21_p = doc.tables[4].rows[0].cells[1].tables[1].rows[0].cells[0].paragraphs[0]._element
    eq21_omath = eq21_p.find(f".//{{{M_NS}}}oMath")
    assert eq21_omath is not None
    # Remove BS=1, /, N_te elements right before the outer Brier nary
    children = list(eq21_omath)
    bs_idx = None
    for idx, ch in enumerate(children):
        if ch.tag == qn("m:r"):
            mt = ch.find(qn("m:t"))
            if mt is not None and mt.text == "BS=1":
                bs_idx = idx
                break
    assert bs_idx is not None, "Eq (21) 'BS=1' node not found"
    # Verify sequence: BS=1, /, N_te, outer_nary
    assert children[bs_idx + 1].tag == qn("m:r") and children[bs_idx + 2].tag == qn("m:sSub")
    outer_nary = children[bs_idx + 3]
    assert outer_nary.tag == qn("m:nary")
    # Remove BS=1, /, N_te and insert BS= + frac(1, N_te)
    for el in (children[bs_idx], children[bs_idx + 1], children[bs_idx + 2]):
        eq21_omath.remove(el)
    eq21_omath.insert(bs_idx, _make_m_r("BS="))
    eq21_omath.insert(
        bs_idx + 1,
        _make_m_frac([_make_m_r("1")], [_make_m_ssub([_make_m_r("N")], [_make_m_r("te")])]),
    )
    # Fix missing outer parens before ^2 inside inner sum (sum_{c=0}^{K-1})
    inner_nary = outer_nary.find(qn("m:e")).find(qn("m:nary"))
    inner_e = inner_nary.find(qn("m:e"))
    e_kids = list(inner_e)
    # Expect: [p_hat_{i,c}, '-', 'I', sSup((y^{(i)}=c), '2')]
    stray_ssup = e_kids[-1]
    assert stray_ssup.tag == qn("m:sSup"), f"Eq (21) expected trailing m:sSup, got {stray_ssup.tag}"
    ind_arg_delim = copy.deepcopy(stray_ssup.find(qn("m:e")).find(qn("m:d")))
    for k in list(inner_e):
        inner_e.remove(k)
    wrapped_sq = _make_m_ssup(
        [_make_m_delim([e_kids[0], e_kids[1], e_kids[2], ind_arg_delim], "(", ")")],
        [_make_m_r("2")],
    )
    inner_e.append(wrapped_sq)


def _widen_table11_columns(doc: Document) -> None:
    """Widen Table 11 (T16) Decoding Policy column so hysteresis_k5_conf never wraps/clips."""
    t16 = doc.tables[16]
    # Total width = 8 * ~1102360 ~= 8819515 EMU -> 8820 dxa sum of col1+col2 stays equal
    # Existing gridCols: ~1736 each (1736*2 = 3472 dxa). Change col 1 = 2380 dxa (~1.65 in), col 2 = 1092 dxa (~0.76 in).
    new_dxa = {1: 2380, 2: 1092}
    tbl_grid = t16._tbl.find(qn("w:tblGrid"))
    if tbl_grid is not None:
        gcols = list(tbl_grid.findall(qn("w:gridCol")))
        if len(gcols) >= 3:
            total_12 = int(gcols[1].get(qn("w:w"))) + int(gcols[2].get(qn("w:w")))
            gcols[1].set(qn("w:w"), str(new_dxa[1]))
            gcols[2].set(qn("w:w"), str(max(950, total_12 - new_dxa[1])))
    for ri, row in enumerate(t16.rows):
        tcs = list(row._tr.findall(qn("w:tc")))
        # Row 0 has gridSpan=2 on tc[1]; rows 1..N have separate tc[1] and tc[2]
        if ri == 0:
            continue
        if len(tcs) >= 3:
            for ci in (1, 2):
                tcpr = tcs[ci].find(qn("w:tcPr"))
                if tcpr is not None:
                    tcw = tcpr.find(qn("w:tcW"))
                    if tcw is not None:
                        tcw.set(qn("w:w"), str(new_dxa[ci]))


def _clean_headers(doc: Document) -> None:
    """Strip 'WORD TEMPLATE' and placeholder Vol text from all section headers."""
    for sec in doc.sections:
        for hdr in (sec.header, sec.first_page_header):
            if hdr is None:
                continue
            for pi, p in enumerate(hdr.paragraphs):
                txt = p.text
                if "WORD TEMPLATE" in txt or "Journal" in txt:
                    if hdr is sec.first_page_header:
                        # Keep P3 ('Measurement Science and Technology'); simplify P1 to clean 'IOP Publishing'
                        _set_paragraph_text_preserving_style(p, "IOP Publishing")
                    else:
                        # Running page header: 'Measurement Science and Technology'
                        _set_paragraph_text_preserving_style(p, "Measurement Science and Technology")


def _add_formatted_runs(p, text: str, bold: bool = False, font_pt: float = 8.5) -> None:
    """Add runs turning braced _{...} and ^{...} expressions into native Word subscripts/superscripts."""
    tokens = re.split(r"([_^]\{[^}]+\})", text)
    for tok in tokens:
        if not tok:
            continue
        is_sub = tok.startswith("_{") and tok.endswith("}")
        is_sup = tok.startswith("^{") and tok.endswith("}")
        content = tok[2:-1] if (is_sub or is_sup) else tok
        r = p.add_run(content)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_pt)
        r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        if is_sub:
            r.font.subscript = True
        elif is_sup:
            r.font.superscript = True


def _insert_bordered_table_before(anchor_para, headers: list[str], rows_data: list[list[str]], col_widths_in: list[float]) -> None:
    """Create a clean bordered compact IOP-style table immediately before anchor_para."""
    parent_cell = anchor_para._parent
    tbl = parent_cell.add_table(rows=len(rows_data) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Set thin borders
    tbl_pr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "bottom", "insideH"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "CBD5E1")
        borders.append(b)
    for side in ("left", "right", "insideV"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "none")
        borders.append(b)
    tbl_pr.append(borders)

    def _fill_cell(cell, text: str, width_in: float, bold: bool = False, shade: str | None = None) -> None:
        cell.width = Inches(width_in)
        tcpr = cell._tc.get_or_add_tcPr()
        if shade:
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), shade)
            tcpr.append(shd)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.line_spacing = 1.05
        _add_formatted_runs(p, text, bold=bold, font_pt=8.5)

    for ci, h in enumerate(headers):
        _fill_cell(tbl.rows[0].cells[ci], h, col_widths_in[ci], bold=True, shade="E2E8F0")
    for ri, rdata in enumerate(rows_data, start=1):
        shade = "F8FAFC" if ri % 2 == 0 else None
        for ci, val in enumerate(rdata):
            _fill_cell(tbl.rows[ri].cells[ci], val, col_widths_in[ci], bold=(ci == 0), shade=shade)

    # Move table directly before anchor_para in XML
    anchor_para._element.addprevious(tbl._tbl)


def _insert_nomenclature_and_abbreviations(doc: Document) -> None:
    """Insert compact Nomenclature and List of Abbreviations tables at the end of Section 1."""
    t0_paras = doc.tables[0].rows[0].cells[1].paragraphs
    anchor = next((p for p in t0_paras if p.text.strip().startswith("2. Related Work")), None)
    assert anchor is not None, "Could not locate '2. Related Work' heading in T0[0,1]"

    def _insert_heading(text: str) -> None:
        p = anchor.insert_paragraph_before("")
        p.style = doc.styles["IOPP-H2"]
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.bold = True

    nomenclature_rows = [
        ["a_{t} = (a_{x,t}, a_{y,t}, a_{z,t}); a_{dyn,t}", "Triaxial accelerometer sample and gravity-corrected dynamic stress |a_{t}|_{2} − 9.81", "m s^{-2}"],
        ["v_{ECG}(t), v̄_{ECG}, ECG_{RMS}", "Instantaneous, window-mean, and AC-coupled root-mean-square biopotential voltage", "mV"],
        ["f_{s}, Δt_{med}, p_{jit}", "Nominal sampling rate, median sample interval, and dropped-timestamp jitter rate", "Hz, s, —"],
        ["S_{tr}, S_{va}, S_{te}", "Mutually disjoint training, validation, and locked test subject cohorts", "—"],
        ["X^{(i)} ∈ R^{T × C}, S, T, C", "Sliding pure window of T samples and C signal channels extracted with stride S", "—, samples, —"],
        ["μ_{c}^{tr}, σ_{c}^{tr}, Q_{50,c}^{tr}, IQR_{c}^{tr}", "Train-only channel mean, std, median, and interquartile range", "Signal units"],
        ["Φ(X) ∈ R^{14C}", "Causal per-window 14-descriptor time, distributional, energy, and spectral feature vector", "Mixed / SI"],
        ["K, c, y^{(i)}, w_{c}", "Number of classes, class index c ∈ {0, …, K − 1}, true label, and normalized class weight", "—"],
        ["N_{tr}, N_{va}, N_{te}, n_{c}", "Window counts across train/val/test partitions and per-class training window count", "windows"],
        ["h_{τ}, u_{τ}, θ_{f}, θ_{g}, θ_{q}, Δt", "HybridCNNCfC hidden state, convolutional feature input, gate/candidate parameters, time step", "—, —, s"],
        ["Δt_{e2e}, Δt_{pred}", "Single-thread (B = 1) end-to-end and inference-only median/p95 latencies", "ms"],
        ["σ_{G}, p_{drop}, ΔB", "Additive Gaussian noise std, BLE dropout fraction, and magnetometer DC bias", "—, —, μT / raw"],
        ["T_{val}, ECE, BS", "Validation-fitted temperature scaling parameter, 15-bin ECE, and multiclass Brier score", "—"],
        ["r(c) ∈ [1, 10], g(c) ∈ {0, 1, 2}", "Discrete reference REBA score and ordinal risk tier (Low, Moderate, High)", "REBA pts, —"],
        ["ε_{cum}, ρ, κ_{w}", "Cumulative REBA-minute exposure error (%), Spearman rank correlation, quadratic weighted kappa", "%, —, —"],
    ]

    abbrev_rows = [
        ["ACC / GYRO / MAG", "Triaxial accelerometer / gyroscope / magnetometer sensor channels"],
        ["BiLSTM / CausalLSTM", "Bidirectional / strictly causal long short-term memory recurrent networks"],
        ["BLE", "Bluetooth Low Energy wireless telemetry link"],
        ["CfC / LTC / NCP", "Closed-form Continuous-time / Liquid Time-Constant / Neural Circuit Policies"],
        ["CNN / CNN1D_GAP / CNN1D_GRU", "Convolutional neural network / global average pooling / gated recurrent unit baselines"],
        ["CV / GroupKFold", "Cross-validation / subject-disjoint group k-fold cross-validation"],
        ["ECE / MCE / NLL", "Expected Calibration Error / Maximum Calibration Error / Negative Log-Likelihood"],
        ["ECG / HR", "Electrocardiogram (AC-coupled, mV) / instantaneous heart rate (bpm)"],
        ["FNR / FA", "False-Negative Rate / False-Alarm rate (on null or transition segments)"],
        ["IMU / MARG", "Inertial Measurement Unit / Magnetic, Angular Rate, and Gravity sensor array"],
        ["OHS / WMSD", "Occupational Health and Safety / Work-related Musculoskeletal Disorder"],
        ["PAMAP2 / UCI HAR / UCI HAPT", "Physical Activity Monitoring / Human Activity Recognition / Postural Transitions corpora"],
        ["REBA / RULA", "Rapid Entire Body Assessment / Rapid Upper Limb Assessment"],
        ["RF / ET / HGB", "Random Forest / Extremely Randomized Trees (ExtraTrees) / Histogram Gradient Boosting"],
        ["SHAP / TreeSHAP / GradShap", "Shapley Additive Explanations / exact tree explainer / gradient-based explainer"],
        ["SVC / LR", "Linear Support Vector Classifier / Multinomial Logistic Regression"],
        ["ZCR / DiffRMS / ZOH", "Zero-Crossing Rate / First-Difference RMS / Causal Zero-Order Hold"],
    ]

    _insert_heading("1.1. Nomenclature")
    _insert_bordered_table_before(
        anchor,
        ["Symbol", "Physical / Mathematical Definition", "Unit"],
        nomenclature_rows,
        [1.85, 3.65, 0.85],
    )
    _insert_heading("1.2. List of Abbreviations")
    _insert_bordered_table_before(
        anchor,
        ["Abbreviation", "Full Term"],
        abbrev_rows,
        [1.85, 4.50],
    )


def _fix_inline_omml_and_layout(doc: Document) -> None:
    """Apply native OMML inline math fixes, Table 7 correction, blank Page 10 fix, and Table 6 compacting."""
    t2_paras = doc.tables[2].rows[0].cells[1].paragraphs

    # 1) T2[0,1].P38: preserve native OMML superscripts for R^{T×C} -> R^{14C} with double-struck R, and fix D_tab = 126
    p38 = t2_paras[38]
    fixed_to_arrow = False
    for r_el in p38._element.findall(qn("w:r")):
        wt = r_el.find(qn("w:t"))
        if wt is not None and wt.text == " to ":
            wt.text = " → "
            wt.set(qn("xml:space"), "preserve")
            fixed_to_arrow = True
    assert fixed_to_arrow, "T2.P38 ' to ' run not found"

    ds_count = 0
    for ssup in p38._element.iter(qn("m:sSup")):
        base_e = ssup.find(qn("m:e"))
        if base_e is None:
            continue
        for mr in base_e.findall(qn("m:r")):
            mt = mr.find(qn("m:t"))
            if mt is not None and mt.text == "R":
                if mr.find(qn("m:rPr")) is None:
                    mrpr = OxmlElement("m:rPr")
                    mscr = OxmlElement("m:scr")
                    mscr.set(qn("m:val"), "double-struck")
                    mrpr.append(mscr)
                    mr.insert(0, mrpr)
                ds_count += 1
    assert ds_count >= 2, f"T2.P38 expected >=2 R m:sSup bases, got {ds_count}"

    fixed_dtab = False
    for om in p38._element.iter(qn("m:oMath")):
        for mr in list(om.findall(qn("m:r"))):
            mt = mr.find(qn("m:t"))
            if mt is not None and mt.text == "D_tab = 126":
                pos = list(om).index(mr)
                om.remove(mr)
                om.insert(pos, _make_m_ssub([_make_m_r("D")], [_make_m_r("tab")]))
                om.insert(pos + 1, _make_m_r(" = 126"))
                fixed_dtab = True
                break
    assert fixed_dtab, "T2.P38 'D_tab = 126' node not found"

    # 2) T2[0,1].P43: L_2- -> native <m:sSub> L / 2 + '-'
    p43 = t2_paras[43]
    fixed_l2 = False
    for om in p43._element.iter(qn("m:oMath")):
        for mr in list(om.findall(qn("m:r"))):
            mt = mr.find(qn("m:t"))
            if mt is not None and mt.text == "L_2-":
                pos = list(om).index(mr)
                om.remove(mr)
                om.insert(pos, _make_m_ssub([_make_m_r("L")], [_make_m_r("2")]))
                om.insert(pos + 1, _make_m_r("-"))
                fixed_l2 = True
                break
    assert fixed_l2, "T2.P43 'L_2-' node not found"

    # 3) T2[0,1].P87: ' le ' -> ' ≤ ' preserving both native <m:sSubSup> nodes
    p87 = t2_paras[87]
    fixed_le = False
    for r_el in p87._element.findall(qn("w:r")):
        wt = r_el.find(qn("w:t"))
        if wt is not None and wt.text is not None and "le" in wt.text:
            wt.text = wt.text.replace("le", "≤")
            if wt.text and (wt.text[0].isspace() or wt.text[-1].isspace()):
                wt.set(qn("xml:space"), "preserve")
            fixed_le = True
            break
    assert fixed_le, "T2.P87 ' le ' run not found"
    assert len(list(p87._element.iter(qn("m:sSubSup")))) >= 2, "T2.P87 missing native <m:sSubSup> nodes"

    # 4) Table 7 (PAMAP2 28ch +HR HybridCNNCfC) exact SHAP shares matching results/shap_summary_groups.csv
    t7 = doc.tables[10].rows[0].cells[1].tables[0]
    c7 = t7.rows[6].cells[3]
    assert "Acc16g 44.3%" in c7.text and "Gyro 20.2%" in c7.text, f"Unexpected Table 7 cell: {c7.text!r}"
    for p in c7.paragraphs:
        _replace_across_element_text(p, "Acc16g 44.3%", "Acc16g 39.1%")
        _replace_across_element_text(p, "Gyro 20.2%", "Gyro 25.4%")

    # 5) Eliminate blank Page 10 before Landscape Table 1
    t0_cell = doc.tables[0].rows[0].cells[1]
    while (
        len(t0_cell.paragraphs) > 1
        and not t0_cell.paragraphs[-1].text.strip()
        and t0_cell.paragraphs[-1]._element.find(".//" + qn("w:drawing")) is None
    ):
        el = t0_cell.paragraphs[-1]._element
        el.getparent().remove(el)

    p0 = doc.paragraphs[0]
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.line_spacing = 1.0
    p0_ppr = p0._element.get_or_add_pPr()
    old_rpr = p0_ppr.find(qn("w:rPr"))
    if old_rpr is not None:
        p0_ppr.remove(old_rpr)
    p0_rpr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "2")
    sz_cs = OxmlElement("w:szCs")
    sz_cs.set(qn("w:val"), "2")
    p0_rpr.append(sz)
    p0_rpr.append(sz_cs)
    p0_ppr.append(p0_rpr)

    body_paras = list(doc.paragraphs)
    for p in body_paras[1:]:
        if p.text.strip().startswith("Table 1."):
            break
        if not p.text.strip() and p._element.find(".//" + qn("w:sectPr")) is None:
            p._element.getparent().remove(p._element)

    # 6) Compact Table 6 (doc.tables[9]) so final single row does not spill onto next page
    t6 = doc.tables[9]
    for row in t6.rows:
        tr_pr = row._tr.get_or_add_trPr()
        if tr_pr.find(qn("w:cantSplit")) is None:
            tr_pr.append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            tc_pr = cell._tc.get_or_add_tcPr()
            existing_mar = tc_pr.find(qn("w:tcMar"))
            if existing_mar is not None:
                tc_pr.remove(existing_mar)
            tc_mar = OxmlElement("w:tcMar")
            for side in ("top", "bottom"):
                m_el = OxmlElement(f"w:{side}")
                m_el.set(qn("w:w"), "25")
                m_el.set(qn("w:type"), "dxa")
                tc_mar.append(m_el)
            tc_pr.append(tc_mar)
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(0.5)
                p.paragraph_format.space_after = Pt(0.5)
                p.paragraph_format.line_spacing = 1.0


def _apply_all_14_manuscript_fixes(doc: Document) -> None:
    """Apply all 14 verified defects cleanly before branching CameraReady vs DoubleAnon."""
    # Bug 1: Table 10 (T15[1,2]) 0.632 -> 1.632
    t15 = doc.tables[15]
    assert t15.rows[1].cells[2].text.strip() == "0.632", f"Unexpected T15[1,2]: {t15.rows[1].cells[2].text!r}"
    _set_paragraph_text_preserving_style(t15.rows[1].cells[2].paragraphs[0], "1.632")

    # Bug 2: Section 4.2.1 heading (T6[0,1].P1)
    p421 = doc.tables[6].rows[0].cells[1].paragraphs[1]
    assert "4.2.1." in p421.text, f"Unexpected T6[0,1].P1: {p421.text!r}"
    _set_paragraph_text_preserving_style(p421, "4.2.1. Single-Source Class Weighting Ablation")

    # Bug 3: Table 6 (T9[8..13, 3]) '3 folds' -> '3 seeds'
    t9 = doc.tables[9]
    for ri in range(8, 14):
        cell_p = t9.rows[ri].cells[3].paragraphs[0]
        assert cell_p.text.strip() == "3 folds", f"Unexpected T9[{ri},3]: {cell_p.text!r}"
        _set_paragraph_text_preserving_style(cell_p, "3 seeds")

    # Bug 6: Table 2 (T2[0,1].T2[4, 1..3]) '6 (0.5)' -> '6 (0–5)', '12 (0.11)' -> '12 (0–11)' (stored in <m:t>)
    t2_nested = doc.tables[2].rows[0].cells[1].tables[2]
    assert _replace_across_element_text(t2_nested.rows[4].cells[1].paragraphs[0], "6 (0.5)", "6 (0–5)")
    for ci in (2, 3):
        assert _replace_across_element_text(t2_nested.rows[4].cells[ci].paragraphs[0], "12 (0.11)", "12 (0–11)")

    # Bug 5: OMML equations (2), (10), (13), (14), (21)
    _fix_omml_equations(doc)

    # Bug 10: Widen Table 11 column 1
    _widen_table11_columns(doc)

    # Bug 11: Strip WORD TEMPLATE from all headers
    _clean_headers(doc)

    # Global safe replacements across every paragraph & table cell
    replacements = [
        # Duplicate RQ3 prefix & double URL parens
        ("RQ3 (Industrial signal perturbation): RQ3 (Industrial signal perturbation): ", "RQ3 (Industrial signal perturbation): "),
        # Bug 4: timestamps corruption
        ("three ×tamps", "three timestamps"),
        ("Random ×tamps", "Random timestamps"),
        # Bug 5 inline text typo
        ("2:;High", "2: High"),
        ("2:; High", "2: High"),
        # Bug 7: raw LaTeX / missing braces / hardware name / units
        ("Apple M processor", "Apple M2 processor"),
        ("body_acc_{x,y,z", "body_acc_{x,y,z}"),
        ("body_gyro_{x,y,z", "body_gyro_{x,y,z}"),
        ("total_acc_{x,y,z", "total_acc_{x,y,z}"),
        ("={2, 4, 9, 10, 12, 13, 18, 20, 24, 2,947", "={2, 4, 9, 10, 12, 13, 18, 20, 24}, 2,947"),
        ("={3, 14, 21, 28, 1,454", "={3, 14, 21, 28}, 1,454"),
        ("={1, 2, 3, 4, 5, 6", "={1, 2, 3, 4, 5, 6}"),
        ("={101, 103, 104, 107,108", "={101, 103, 104, 107, 108}"),
        ("={105, 106", "={105, 106}"),
        ("∈{0, 1, …, K - 1", "∈{0, 1, …, K - 1}"),
        ("c∈{1,…, C", "c∈{1,…, C}"),
        ("{0,…, K-1", "{0,…, K-1}"),
        (" to FeatureScaler to haty", " → FeatureScaler → ŷ"),
        (" odot ", " ⊙ "),
        ("S_va", "Sva"),
        ("step tau:", "step τ:"),
        ("+∇B", "+ ΔB"),
        ("Ferromagnetic Bias (Delta B)", "Ferromagnetic Bias (ΔB)"),
        ("pjit{0.0, 0.15, 0.30}", "pjit ∈ {0.0, 0.15, 0.30}"),
        ("recall recall", "recall"),
        ("pm 16g", "±16g"),
        ("96.7%M(PAMAP2", "96.7% (PAMAP2"),
        ("1.06;s", "1.06 s"),
        ("6.6times faster", "6.6× faster"),
        ("64 mapsto 16 steps", "64 → 16 steps"),
        # Bug 8: internal project jargon & wrong S3 citation
        ("Among Phase 3 raw-waveform networks", "Among the primary raw-waveform networks"),
        ("Among the Phase 3 raw-waveform models", "Among the primary raw-waveform models"),
        ("Figure 7 and Supplementary Figure S3", "Figure 7"),
        # Bug 9: rounding alignment 96.6% -> 96.7%
        ("58.6% to 96.6%", "58.6% to 96.7%"),
        ("58.6%-96.6%", "58.6%–96.7%"),
    ]
    for p in _iter_all_paragraphs(doc):
        for old, new in replacements:
            _replace_across_element_text(p, old, new)

    # Fix doubled parens in Data Availability (T19.P044-P047)
    t19_paras = doc.tables[19].rows[0].cells[1].paragraphs
    for idx in (44, 45, 46, 47):
        _clean_double_parens_in_paragraph(t19_paras[idx])

    # Replace Figure 5 (T06.P020) cleanly with regenerated 300 DPI phase6a_sota_ablation.png
    fig5_para = doc.tables[6].rows[0].cells[1].paragraphs[20]
    assert "drawing" in fig5_para._element.xml, "Expected existing Figure 5 drawing in T06.P020"
    for child in list(fig5_para._element):
        if child.tag != qn("w:pPr"):
            fig5_para._element.remove(child)
    fig5_para.add_run().add_picture(str(FIG5_PATH), width=Emu(5692140))

    # Bug 12a: Append explicit subject notation definition to Section 3.1 intro paragraph (T0[0,1].P54)
    p54 = doc.tables[0].rows[0].cells[1].paragraphs[54]
    assert "Four publicly available wearable inertial" in p54.text
    note_sentence = (
        " Throughout this study, participants are denoted S1–S10 for mHealth "
        "(corresponding to subject1–subject10) and S101–S109 for PAMAP2 "
        "(corresponding to subject101–subject109), alongside subject identifiers 1–30 for UCI HAR and UCI HAPT."
    )
    if p54.runs:
        p54.runs[-1].text = p54.runs[-1].text.rstrip() + note_sentence
    else:
        p54.text = p54.text.rstrip() + note_sentence

    # Bug 12b: Insert Nomenclature & List of Abbreviations at end of Section 1
    _insert_nomenclature_and_abbreviations(doc)

    # Final inline OMML preservation, Table 7 fix, blank Page 10 fix, and Table 6 compacting
    _fix_inline_omml_and_layout(doc)


def export_ordered_iop_references(doc: Document) -> list[str]:
    t19_paras = doc.tables[19].rows[0].cells[1].paragraphs
    ref_lines = [p.text.strip() for p in t19_paras[58:] if p.text.strip()]
    assert len(ref_lines) == 92, f"Expected 92 reference paragraphs in template, found {len(ref_lines)}"

    with REFS_CSV.open("r", encoding="utf-8") as f:
        verified_dois = {row["doi"].strip().lower() for row in csv.DictReader(f)}

    ordered_out: list[str] = []
    for idx, line in enumerate(ref_lines, start=1):
        m = re.search(r"https?://doi\.org/(\S+)", line)
        assert m, f"Missing DOI URL in IOP reference [{idx}]: {line[:80]}"
        doi = m.group(1).rstrip(".,;").lower()
        assert doi in verified_dois, f"IOP reference [{idx}] DOI not found in verified CSV: {doi}"
        ordered_out.append(f"[{idx}] {line}")

    REFS_IOP_TXT.write_text("\n".join(ordered_out) + "\n", encoding="utf-8")
    return ref_lines


def build_manuscripts() -> tuple[Path, Path]:
    assert TEMPLATE_DOCX.is_file(), f"Missing template: {TEMPLATE_DOCX}"
    assert FIG5_PATH.is_file(), f"Missing regenerated Figure 5: {FIG5_PATH}"

    doc = Document(str(TEMPLATE_DOCX))
    export_ordered_iop_references(doc)
    _apply_all_14_manuscript_fixes(doc)

    # Save Camera-Ready copy with full author & affiliation intact
    doc.core_properties.author = "Muhammed Miraç Özer"
    doc.core_properties.last_modified_by = "Muhammed Miraç Özer"
    doc.core_properties.title = MANUSCRIPT_TITLE
    out_cam = SUBMISSION_DIR / "Manuscript_MST_CameraReady.docx"
    doc.save(str(out_cam))

    # Redact identity & save Double-Anonymous copy
    t0_paras = doc.tables[0].rows[0].cells[1].paragraphs
    _set_paragraph_text_preserving_style(t0_paras[2], "Anonymous Author(s)")
    _set_paragraph_text_preserving_style(t0_paras[3], "Affiliation withheld for double-anonymous peer review.")
    _set_paragraph_text_preserving_style(t0_paras[5], "")

    t19_paras = doc.tables[19].rows[0].cells[1].paragraphs
    assert "Istanbul Aydin University" in t19_paras[56].text
    _set_paragraph_text_preserving_style(
        t19_paras[56],
        "Institutional acknowledgements are withheld for double-anonymous peer review. "
        "The author acknowledges the original creators of the UCI HAR, mHealth, PAMAP2, "
        "and UCI HAPT public wearable sensor corpora.",
    )
    _scrub_core_properties(doc)
    out_anon = SUBMISSION_DIR / "Manuscript_MST_DoubleAnon.docx"
    doc.save(str(out_anon))
    return out_anon, out_cam


def _configure_clean_doc_defaults(
    doc: Document,
    top_in: float = 0.80,
    bottom_in: float = 0.80,
    left_in: float = 0.85,
    right_in: float = 0.85,
    font_pt: float = 11.0,
) -> None:
    sec = doc.sections[0]
    sec.top_margin = Inches(top_in)
    sec.bottom_margin = Inches(bottom_in)
    sec.left_margin = Inches(left_in)
    sec.right_margin = Inches(right_in)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(font_pt)
    normal.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def _add_styled_heading(doc: Document, text: str, size_pt: float = 12, space_before: float = 10, space_after: float = 4) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(size_pt)
    r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x5F)


def _add_body(
    doc: Document,
    text: str,
    size_pt: float = 10.5,
    bold_prefix: str = "",
    italic: bool = False,
    align=WD_ALIGN_PARAGRAPH.LEFT,
    space_after: float = 5,
    line_spacing: float = 1.12,
) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Times New Roman"
        rb.font.size = Pt(size_pt)
    r = p.add_run(text)
    r.italic = italic
    r.font.name = "Times New Roman"
    r.font.size = Pt(size_pt)


def _add_data_table(doc: Document, headers: list[str], rows_data: list[list[str]], col_widths_in: list[float], font_pt: float = 8.0) -> None:
    tbl = doc.add_table(rows=len(rows_data) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_pr = tbl._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "bottom", "insideH"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "4")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "CBD5E1")
        borders.append(b)
    for side in ("left", "right", "insideV"):
        b = OxmlElement(f"w:{side}")
        b.set(qn("w:val"), "none")
        borders.append(b)
    tbl_pr.append(borders)

    def _fill(cell, text: str, width_in: float, bold: bool = False, shade: str | None = None) -> None:
        cell.width = Inches(width_in)
        if shade:
            tcpr = cell._tc.get_or_add_tcPr()
            shd = OxmlElement("w:shd")
            shd.set(qn("w:val"), "clear")
            shd.set(qn("w:color"), "auto")
            shd.set(qn("w:fill"), shade)
            tcpr.append(shd)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(1.5)
        p.paragraph_format.space_after = Pt(1.5)
        p.paragraph_format.line_spacing = 1.05
        r = p.add_run(text)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_pt)
        r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)

    for ci, h in enumerate(headers):
        _fill(tbl.rows[0].cells[ci], h, col_widths_in[ci], bold=True, shade="E2E8F0")
    for ri, rdata in enumerate(rows_data, start=1):
        shade = "F8FAFC" if ri % 2 == 0 else None
        for ci, val in enumerate(rdata):
            _fill(tbl.rows[ri].cells[ci], val, col_widths_in[ci], bold=False, shade=shade)


def build_title_page() -> Path:
    doc = Document()
    _configure_clean_doc_defaults(doc, top_in=0.75, bottom_in=0.75, left_in=0.85, right_in=0.85, font_pt=10.5)

    _add_body(
        doc,
        "RESEARCH ARTICLE  |  Submitted to Measurement Science and Technology (IOP Publishing)",
        size_pt=9.5,
        italic=True,
        space_after=8,
    )
    _add_styled_heading(doc, MANUSCRIPT_TITLE, size_pt=14, space_before=2, space_after=8)

    _add_body(doc, "Muhammed Miraç Özer¹*", size_pt=11.5, space_after=3)
    _add_body(
        doc,
        "¹ Department of Aircraft Maintenance and Repair, Faculty of Applied Sciences, "
        "Istanbul Aydin University, Istanbul, Türkiye.",
        size_pt=10,
        space_after=3,
    )
    _add_body(doc, "mmiracozer@aydin.edu.tr", size_pt=10, bold_prefix="*Corresponding Author E-mail: ", space_after=2)
    _add_body(
        doc,
        "[0000-0000-0000-0000 — insert verified author ORCID prior to ScholarOne upload]",
        size_pt=10,
        bold_prefix="ORCID iD: ",
        space_after=2,
    )
    _add_body(
        doc,
        f"{REPO_PLACEHOLDER} (anonymized during double-anonymous review; available to editors/reviewers upon request)",
        size_pt=10,
        bold_prefix="Code & Reproducibility Repository: ",
        space_after=6,
    )
    _add_body(doc, KEYWORDS_TEXT.replace("Keywords: ", ""), size_pt=9.5, bold_prefix="Keywords: ", space_after=8)

    _add_styled_heading(doc, "Research Highlights", size_pt=11.5, space_before=6, space_after=3)
    highlights = [
        "Verified subject-disjoint, zero-overlap benchmark across UCI HAR, mHealth, PAMAP2 Protocol, and external continuous UCI HAPT.",
        "Physical telemetry audit and pinned single-thread B = 1 timing reveal regime-specific Pareto trade-offs across 12 models (106 KB–76.4 MB; 0.02–5.17 ms).",
        "Under unseen Gaussian noise (σ = 1.0), classifier rankings invert (trees drop to 0.052–0.250 vs. 0.288–0.747 for recurrent/CfC); ZOH limits 50% BLE packet-loss drops to < 0.04.",
        "TreeSHAP and GradientShap exhibit cross-explainer rank concordance (ρ = 0.64–0.88), and magnetometer pruning raises PAMAP2 worst-class recall from 0.2749 to 0.6212.",
        "Validation-fitted temperature scaling lowers ECE across 9/9 pairs, while 20% selective deferral cuts High-Risk REBA false-negative rates by 58.6%–96.7%.",
    ]
    for h in highlights:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.08
        r = p.add_run(h)
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.8)

    _add_styled_heading(doc, "Acknowledgements", size_pt=11.5, space_before=6, space_after=3)
    _add_body(
        doc,
        "The author thanks the Department of Aircraft Maintenance and Repair, Faculty of Applied Sciences, "
        "Istanbul Aydin University, for institutional research support, and acknowledges the original creators "
        "of the UCI HAR, mHealth, PAMAP2, and UCI HAPT public wearable sensor corpora.",
        size_pt=10,
    )

    _add_styled_heading(doc, "Funding and Open Access APC Eligibility", size_pt=11.5, space_before=6, space_after=3)
    _add_body(
        doc,
        "This research received no external grant funding from public, commercial, or not-for-profit agencies. "
        "The author declares institutional affiliation with Istanbul Aydin University, which is eligible for "
        "Open Access article processing charge (APC) coverage under the Türkiye (TÜBİTAK ULAKBİM / ANKOS) – "
        "IOP Publishing Transformative Agreement upon acceptance in Measurement Science and Technology.",
        size_pt=10,
    )

    _add_styled_heading(doc, "Author Statements Summary", size_pt=11.5, space_before=6, space_after=3)
    _add_body(doc, "The author declares no competing financial or non-financial interests.", size_pt=9.8, bold_prefix="Conflict of Interest: ", space_after=3)
    _add_body(
        doc,
        "Secondary computational analysis conducted solely on four de-identified, publicly archived datasets; no new human experiments were performed.",
        size_pt=9.8,
        bold_prefix="Ethical Statement: ",
        space_after=3,
    )
    _add_body(
        doc,
        "Generative AI tools were not used to fabricate, alter, or manipulate any sensor measurements, numerical results, statistical tests, or references; all reported values are deterministic Python outputs and 92 Crossref/DataCite HTTP-200 verified citations.",
        size_pt=9.8,
        bold_prefix="Generative AI Disclosure: ",
        space_after=2,
    )

    out_path = SUBMISSION_DIR / "Title_Page.docx"
    doc.save(str(out_path))
    return out_path


def build_supplementary_material() -> Path:
    for p in (SUPP_S1_PATH, SUPP_S2_PATH, SUPP_S3_PATH, SUPP_S4_PATH):
        assert p.is_file(), f"Missing supplementary figure: {p}"

    doc = Document()
    _configure_clean_doc_defaults(doc, top_in=0.75, bottom_in=0.75, left_in=0.80, right_in=0.80, font_pt=10.0)
    _scrub_core_properties(doc)

    _add_body(doc, "SUPPLEMENTARY MATERIAL (DOUBLE-ANONYMOUS REVIEW COPY)", size_pt=9.5, italic=True, space_after=4)
    _add_styled_heading(doc, MANUSCRIPT_TITLE, size_pt=13, space_before=2, space_after=3)
    _add_body(doc, "Anonymous Author(s)  |  Target Journal: Measurement Science and Technology (IOP Publishing)", size_pt=9.5, italic=True, space_after=10)

    # --- Section S1 & Table S1 ---
    _add_styled_heading(doc, "Section S1. Subject-Disjoint Cohort Partitions and Exclusion Audit", size_pt=11.5)
    _add_body(
        doc,
        "Table S1 details the exact subject identifiers assigned to training (S_tr), validation (S_va), and held-out test (S_te) partitions, alongside documented schema and cohort exclusions enforced before training.",
        size_pt=9.8,
    )
    _add_body(doc, "Exact subject-disjoint partitions, window counts, and pre-modeling cohort exclusions across all four benchmark corpora.", size_pt=9.0, bold_prefix="Table S1. ", space_after=3)
    table_s1 = [
        ["UCI HAR", "S_tr: 17 subj (5,898 win)\nS_va: {3, 14, 21, 28} (1,454 win)\nS_te: {2, 4, 9, 10, 12, 13, 18, 20, 24} (2,947 win)", "None (all 30 subjects retained; 128 x 9 raw + 561 tabular)", "0"],
        ["mHealth", "S_tr: {S1..S6} (3,163 win)\nS_va: {S7, S8} (1,025 win)\nS_te: {S9, S10} (1,035 pure active win; total 5,223)", "Null class label 0 excluded during closed-set windowing; retained solely for unsegmented continuous stream testing (2,613 null/trans win)", "0"],
        ["PAMAP2 Protocol", "S_tr: {S101, S103, S104, S107, S108} (11,407 win)\nS_va: {S102} (2,613 win)\nS_te: {S105, S106} (5,181 win)", "Excluded Optional/ (subject-sparse classes 9, 11, 20); excluded S109 (only 6,391 active rows, single class 24); discarded +/-6g saturated acc; moved sole left-handed S108 from S_va into S_tr", "0"],
        ["UCI HAPT (External)", "S_tr: 17 subj (2,566 win)\nS_va: {3, 14, 21, 28} (642 win)\nS_te: {2, 4, 9, 10, 12, 13, 18, 20, 24} (1,340 win)", "64-sample (1.28 s) 50% overlap across 6 basic + 6 postural transition activities (12 total)", "0"],
    ]
    _add_data_table(doc, ["Dataset", "Subject Partition (Pure Windows)", "Documented Exclusions & Rationale", "Overlap"], table_s1, [1.05, 2.35, 2.85, 0.55], font_pt=8.0)

    # --- Section S2 & Table S2 ---
    _add_styled_heading(doc, "Section S2. Remediation of Legacy Pipeline Defects Verified in Phase-1 Audit", size_pt=11.5)
    _add_body(
        doc,
        "Prior to training any unified benchmark model, an automated static and dynamic audit of the 11 legacy scripts documented seven critical methodological defects. Table S2 summarizes each finding and its exact remediation in this study.",
        size_pt=9.8,
    )
    _add_body(doc, "Seven critical methodological defects identified in legacy scripts and remediated in the unified pipeline.", size_pt=9.0, bold_prefix="Table S2. ", space_after=3)
    table_s2 = [
        ["D1: Global scaler & random split leakage", "1_PAMAP2_Data_Preparation.py fit StandardScaler globally across all subjects and split unsorted os.listdir rows 80/20 (S102 leaked across train/test; 208 cross-label & 16 cross-subject mixed windows).", "Enforced sorted contiguous per-(subject, class) block windowing (100% purity) and train-only ChannelScaler / FeatureScaler fit strictly on S_tr."],
        ["D2: Test-set leakage in early stopping", "2_AeroErgo_NCP_Model.py, 3_AeroErgo_Baseline_LSTM.py, 4_AeroErgo_NCP_CfC.py, and AeroErgo_LSTM.py passed (X_test, y_test) directly to EarlyStopping.", "Introduced dedicated subject-disjoint S_va cohorts exclusively governing learning-rate decay, early stopping, checkpointing, and temperature calibration."],
        ["D3: Degenerate 1-step LSTM & CfC loss mismatch", "AeroErgo_LSTM.py reshaped 561 tabular features into (N, 1, 561) pseudo-sequences (T=1); CfC scripts applied sparse_categorical_crossentropy(from_logits=False) on bounded outputs.", "Evaluated genuine temporal networks directly on raw (T, C) waveforms (T = 64/128/200) and paired PyTorch CfC with an explicit linear logits head and CrossEntropyLoss."],
        ["D4: mHealth schema shift & gravity mismatch", "Field_Validation_Run.py read Chest Acc (cols 0–2) as ECG, mixed ECG+Acc Z (norm 2.979), mislabeled Left Ankle as Wrist, subtracted -1.0g vs -9.81 m/s^2, and dropped 6 classes.", "Verified physical ranges against raw mHealth logs (Chest/Ankle/Arm median norm 9.77–9.93 m/s^2, AC-coupled ECG +/-0.5–0.64 mV) and retained all 12 classes."],
        ["D5: Hardcoded fake Bi-LSTM & batch timing", "4_AeroErgo_Classical_ML.py hardcoded fabricated Bi-LSTM values (0.8900, 0.0800 ms) and divided batch predict time by N while omitting feature extraction time.", "Replaced with live PyTorch training and pinned single-thread B = 1 timing (n_jobs = 1, torch.set_num_threads = 1) enforcing Δt_pred <= Δt_e2e."],
        ["D6: Misnamed XAI temporal shuffle", "5_AeroErgo_XAI_SHAP_Analysis.py did not import shap and shuffled each channel within a single window, preserving DC gravity means and suppressing static posture importance.", "Executed true TreeSHAP (classical trees) and GradientShap (HybridCNNCfC) with cross-explainer Spearman validation and causal magnetometer pruning."],
        ["D7: Arbitrary REBA index map & linear R^2", "Legacy REBA script assigned contradictory scores to unsorted indices (stairs down -> REBA 9, rope jumping -> REBA 5) and ran linear MSE/R^2 on ordinal tiers.", "Enforced explicit post-classification discrete lookup RISK_MAP with ordinal metrics (tier accuracy, Macro-F1, quadratic weighted kappa, High-Risk FNR, ε_cum)."],
    ]
    _add_data_table(doc, ["Audit Defect", "Legacy Mechanism & Quantitative Evidence", "Unified Protocol Remediation"], table_s2, [1.55, 2.75, 2.50], font_pt=7.8)

    # --- Section S3 & Table S3 (Programmatic from RISK_MAP) ---
    _add_styled_heading(doc, "Section S3. Post-Classification Activity-to-REBA Mapping Specification", size_pt=11.5)
    _add_body(
        doc,
        "Table S3 lists the deterministic activity-to-REBA score r(c) and ordinal risk tier g(c) mapping (Hignett & McAtamney 2000 [1]) extracted directly from src/xai/ergonomics.py (RISK_MAP) across all 30 modeled classes.",
        size_pt=9.8,
    )
    _add_body(doc, "Complete activity-to-REBA reference scores r(c) and ordinal ergonomic risk tiers g(c) across UCI HAR, mHealth, and PAMAP2 Protocol.", size_pt=9.0, bold_prefix="Table S3. ", space_after=3)
    table_s3 = []
    ds_meta = [
        ("UCI HAR", "uci_har", UCI_HAR_CLASS_NAMES),
        ("mHealth", "mhealth", MHEALTH_CLASS_NAMES),
        ("PAMAP2 Protocol", "pamap2", PAMAP2_CLASS_NAMES),
    ]
    for ds_label, ds_key, cls_names in ds_meta:
        for cid, cname in sorted(cls_names.items()):
            tier_id, reba_score = RISK_MAP[ds_key][cid]
            table_s3.append([ds_label, str(cid), str(cname), str(reba_score), f"{tier_id}: {RISK_TIER_NAMES[tier_id]}"])
    _add_data_table(doc, ["Dataset", "Class ID", "Activity Label", "Ref. REBA r(c)", "Ordinal Risk Tier g(c)"], table_s3, [1.20, 0.70, 2.25, 1.00, 1.65], font_pt=7.8)

    doc.add_page_break()

    # --- Section S4: Supplementary Figures S1-S4 ---
    _add_styled_heading(doc, "Section S4. Supplementary Confusion Matrices, Channel Rankings, and Cockpit Architecture", size_pt=11.5)

    # Programmatic top-channel string for Figure S3
    shap_df = pd.read_csv(RESULTS_DIR / "shap_sensor_importance.csv")
    s3_parts = []
    for ds_key, ds_lbl in [("uci_har", "UCI HAR"), ("mhealth", "mHealth"), ("pamap2", "PAMAP2 Protocol")]:
        dl_sub = (
            shap_df[(shap_df["dataset_key"] == ds_key) & (shap_df["model_family"] == "Deep_Learning")]
            .sort_values("importance_pct", ascending=False)
            .head(3)
        )
        items = ", ".join(f"{r['channel_name']} ({r['importance_pct']:.1f}%)" for _, r in dl_sub.iterrows())
        s3_parts.append(f"{ds_lbl}: {items}")
    s3_summary_str = "; ".join(s3_parts)

    supp_figs = [
        (
            SUPP_S1_PATH,
            "Figure S1. ",
            "Row-normalized held-out test confusion matrices (percentage recall across subjects S9–S10, 1,035 pure windows, 12 activities) on Mobile Health (mHealth) comparing ExtraTrees (23 channels, engineered features, Macro-F1 = 0.9991, worst-class walking recall = 0.9894) and HybridCNNCfC (23 channels, robust scaling, Macro-F1 = 0.8670, worst-class recall = 0.3977 on Knees bending). Deep-network errors cluster along low-amplitude postural boundaries whereas dynamic classes such as Jump front & back achieve 100.0% recall.",
        ),
        (
            SUPP_S2_PATH,
            "Figure S2. ",
            "Row-normalized held-out test confusion matrices (percentage recall across core subjects S105–S106, 5,181 pure windows, 12 activities) on PAMAP2 Protocol comparing RandomForest (28 channels including causal heart rate +HR, effective_number weighting, standard scaling, Macro-F1 = 0.9213, worst-class standing recall = 0.7403) and HybridCNNCfC (27 IMU channels, sqrt_inverse weighting, standard scaling, validation-selected Macro-F1 = 0.8150, worst-class standing recall = 0.3961). Confusion concentrates symmetrically between upright standing and ironing (23.4% for RandomForest, 43.7% for HybridCNNCfC).",
        ),
        (
            SUPP_S3_PATH,
            "Figure S3. ",
            f"Top-ranked individual physical sensor channels ordered by Shapley additive explanation (SHAP) importance share (%) for HybridCNNCfC (GradientShap) versus classical tree ensembles (TreeSHAP) across all three corpora. Dominant HybridCNNCfC channels are {s3_summary_str}.",
        ),
        (
            SUPP_S4_PATH,
            "Figure S4. ",
            "Software and telemetry data-flow architecture of the live occupational health and safety cockpit (src/app.py and src/cockpit_engine.py), linking causal B = 1 preprocessing and dual neural/classical inference with the four operational interfaces (Live Telemetry Console, Shift REBA Ledger, Perturbation Stress Lab, and Frozen XAI/Pareto Audit).",
        ),
    ]

    for idx, (img_path, cap_prefix, cap_body) in enumerate(supp_figs):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = Pt(6)
        p_img.paragraph_format.space_after = Pt(3)
        p_img.paragraph_format.keep_with_next = True
        p_img.add_run().add_picture(str(img_path), width=Inches(6.2))
        _add_body(doc, cap_body, size_pt=9.5, bold_prefix=cap_prefix, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=10)
        if idx in (0, 1, 2):
            doc.add_page_break()

    # --- Section S5 & Tables S4-S6 ---
    _add_styled_heading(doc, "Section S5. Extended Class-Level Recall, Full SHAP Group Shares, and Worst-Case Stress Telemetry", size_pt=11.5)

    # Table S4 from per_class_recall.csv (prefer A_main_benchmark, also pull C_scaler_ablation / C_hr_ablation)
    pcr = pd.read_csv(RESULTS_DIR / "per_class_recall.csv")
    pcr_eff = pcr[pcr["weight_strategy"] == "effective_number"].copy()
    pcr_eff["_grp_prio"] = pcr_eff["experiment_group"].map(lambda g: 0 if g == "A_main_benchmark" else 1)
    pcr_eff = pcr_eff.sort_values("_grp_prio")
    # Select representative winning/reference configs cleanly: worst 2 classes + rarest class per (dataset, selected model)
    s4_specs = [
        ("UCI_HAR", "HybridCNNCfC", "raw_timeseries", "standard", False),
        ("UCI_HAR", "BiLSTM", "raw_timeseries", "standard", False),
        ("UCI_HAR", "ExtraTrees", "official_561_tabular", "standard", False),
        ("mHealth", "ExtraTrees", "extracted_features", "standard", False),
        ("mHealth", "HybridCNNCfC", "raw_timeseries", "robust", False),
        ("mHealth", "BiLSTM", "raw_timeseries", "standard", False),
        ("PAMAP2_Protocol", "RandomForest", "extracted_features", "standard", True),
        ("PAMAP2_Protocol", "HybridCNNCfC", "raw_timeseries", "standard", True),
        ("PAMAP2_Protocol", "BiLSTM", "raw_timeseries", "standard", False),
    ]
    t_s4_rows: list[list[str]] = []
    for ds, mdl, rep, scl, hr in s4_specs:
        sub = pcr_eff[
            (pcr_eff["dataset"] == ds)
            & (pcr_eff["model"] == mdl)
            & (pcr_eff["representation"] == rep)
            & (pcr_eff["scaler"] == scl)
            & (pcr_eff["include_hr"] == hr)
        ].drop_duplicates(subset=["class_idx"], keep="first")
        assert len(sub) > 0, f"Table S4 spec returned 0 rows: {(ds, mdl, rep, scl, hr)}"
        # pick lowest recall + lowest support classes
        picked = pd.concat([sub.nsmallest(2, "recall"), sub.nsmallest(1, "support")]).drop_duplicates(subset=["class_idx"])
        for _, r in picked.iterrows():
            t_s4_rows.append([
                ds,
                f"{mdl} ({'raw' if rep=='raw_timeseries' else ('561' if rep=='official_561_tabular' else 'ext')}{', +HR' if hr else ''})",
                str(r["class_name"]),
                str(int(r["support"])),
                f"{r['precision']:.4f}",
                f"{r['recall']:.4f}",
                f"{r['f1']:.4f}",
            ])
    _add_body(doc, "Lowest-recall and rarest-support test classes across primary classical and neural models (extracted from results/per_class_recall.csv).", size_pt=9.0, bold_prefix="Table S4. ", space_after=3)
    _add_data_table(doc, ["Dataset", "Model Variant", "Class Name", "Support", "Precision", "Recall", "Class F1"], t_s4_rows, [0.95, 1.65, 1.55, 0.55, 0.70, 0.70, 0.70], font_pt=7.6)

    # Table S5 from shap_summary_groups.csv (all 54 rows: % share for anatomical/modality, Spearman rho for consistency)
    shap_grp = pd.read_csv(RESULTS_DIR / "shap_summary_groups.csv")
    t_s5_rows = []
    for _, r in shap_grp.iterrows():
        is_cons = str(r["group_type"]) == "consistency"
        model_col = str(r["model_name"]) if is_cons else f"{r['model_name']} ({r['channel_tag']})"
        val_col = f"{r['importance_pct']:.4f}" if is_cons else f"{r['importance_pct']:.2f}%"
        t_s5_rows.append([
            str(r["dataset"]),
            model_col,
            str(r["explainer"]),
            str(r["group_type"]),
            str(r["group_name"]),
            val_col,
        ])
    _add_body(doc, "Complete Shapley attribution shares (%) across anatomical regions and sensor modalities alongside cross-explainer Spearman rank correlations ρ (all 54 rows of results/shap_summary_groups.csv).", size_pt=9.0, bold_prefix="Table S5. ", space_after=3)
    _add_data_table(doc, ["Dataset", "Model & Channels", "Explainer", "Grouping", "Group Name", "Share (%) / ρ"], t_s5_rows, [0.95, 1.55, 0.90, 1.05, 1.60, 0.75], font_pt=7.4)

    # Table S6 from phase6b_stress_test.csv (max severity per scenario)
    df6b = pd.read_csv(RESULTS_DIR / "phase6b_stress_test.csv")
    t_s6_rows = []
    for scen in df6b["scenario"].unique():
        sub = df6b[df6b["scenario"] == scen]
        max_sev = sub["severity"].max()
        for _, r in sub[sub["severity"] == max_sev].iterrows():
            t_s6_rows.append([
                str(r["dataset"]),
                str(scen),
                f"{r['severity']:g}",
                str(r["model"]),
                f"{r['macro_f1']:.4f}",
                f"{r['min_class_recall']:.4f}",
                f"{r['high_risk_reba_recall']:.4f}",
                f"{r['high_risk_reba_fnr']:.4f}",
            ])
    _add_body(doc, "Maximum-severity industrial perturbation stress test outcomes including High-Risk REBA Recall and False-Negative Rate (extracted from results/phase6b_stress_test.csv).", size_pt=9.0, bold_prefix="Table S6. ", space_after=3)
    _add_data_table(doc, ["Dataset", "Scenario", "Max Sev.", "Model", "Macro-F1", "MinRec", "High-Risk Rec.", "High-Risk FNR"], t_s6_rows, [0.85, 0.95, 0.55, 1.25, 0.75, 0.70, 0.88, 0.87], font_pt=7.4)

    _scrub_core_properties(doc)
    out_path = SUBMISSION_DIR / "Supplementary_Material.docx"
    doc.save(str(out_path))
    return out_path


def build_cover_letter() -> Path:
    doc = Document()
    _configure_clean_doc_defaults(doc, top_in=0.60, bottom_in=0.60, left_in=0.72, right_in=0.72, font_pt=10.0)

    _add_body(doc, "6 December 2026", size_pt=10, space_after=6)
    _add_body(doc, "Editor-in-Chief  |  Measurement Science and Technology  |  IOP Publishing", size_pt=10, space_after=6)
    _add_body(doc, MANUSCRIPT_TITLE, size_pt=10, bold_prefix="Subject: Manuscript Submission — ", space_after=6)
    _add_body(doc, "Dear Editor-in-Chief,", size_pt=10, space_after=5)

    _add_body(
        doc,
        "Please find enclosed our research article submitted for consideration in Measurement Science and Technology. "
        "Wearable inertial and physiological systems for occupational ergonomics are routinely benchmarked on clean, windowed splits "
        "with uncalibrated outputs, obscuring failure modes under unseen subjects, electromagnetic interference, wireless dropout, and unsegmented streams. "
        "This study contributes a leakage-free evaluation, physical audit, and uncertainty characterization across UCI HAR, mHealth, PAMAP2 Protocol, and UCI HAPT:",
        size_pt=9.8,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        space_after=4,
        line_spacing=1.08,
    )

    bullets = [
        "Physical telemetry verification & subject-disjoint evaluation: Train-only scaling, causal heart-rate imputation, SI physical-unit checks, and 100% pure-window verification eliminating cross-subject and cross-label leakage.",
        "Pinned single-thread B = 1 edge profiling: Benchmarking 12 classical, recurrent, convolutional-attention, and closed-form continuous-time architectures (106 KB–76.4 MB; 0.02–5.17 ms) with exact McNemar and Friedman–Wilcoxon tests.",
        "Field perturbation stress characterization: Exposing ranking inversions under additive Gaussian noise (σ = 1.0), bounding 50% BLE packet-loss degradation (< 0.04 Macro-F1 via causal ZOH), and validating ferromagnetic magnetometer bias vulnerability.",
        "Cross-explainer SHAP & causal magnetometer pruning: Confirming TreeSHAP–GradientShap rank concordance (ρ = 0.64–0.88) and raising PAMAP2 worst-class recall from 0.2749 to 0.6212 after stripping 9 magnetometer axes.",
        "Val-only calibration & selective REBA risk control: Reducing ECE across 9/9 pairs, cutting High-Risk REBA false-negative rates by 58.6%–96.7% at 80% coverage, and bounding continuous-stream null false alarms via causal hysteresis.",
    ]
    for b in bullets:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.05
        r = p.add_run(b)
        r.font.name = "Times New Roman"
        r.font.size = Pt(9.5)

    _add_body(
        doc,
        "These sensor-metrology, calibration, and stress-characterization contributions directly address the core scope of Measurement Science and Technology. "
        "The manuscript and Supplementary Material (Tables S1–S6, Figures S1–S4) adhere strictly to double-anonymous format, while author metadata, Research Highlights, "
        "and TÜBİTAK ULAKBİM / ANKOS – IOP Transformative Agreement APC coverage details are supplied on the separate Title Page. "
        "This work is original, unpublished, free of conflicts of interest, and supported by 92 Crossref/DataCite HTTP-200 verified citations.",
        size_pt=9.8,
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        space_after=6,
        line_spacing=1.08,
    )

    _add_body(doc, "Sincerely,", size_pt=9.8, space_after=4)
    _add_body(
        doc,
        "Muhammed Miraç Özer  |  Department of Aircraft Maintenance and Repair, Faculty of Applied Sciences, "
        "Istanbul Aydin University, Istanbul, Türkiye  |  E-mail: mmiracozer@aydin.edu.tr",
        size_pt=9.5,
        space_after=0,
    )

    out_path = SUBMISSION_DIR / "Cover_Letter_MST.docx"
    doc.save(str(out_path))
    return out_path


def main() -> None:
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    p_anon, p_cam = build_manuscripts()
    p_title = build_title_page()
    p_supp = build_supplementary_material()
    p_cov = build_cover_letter()
    print("Built complete submission package:")
    for p in (p_anon, p_cam, p_title, p_supp, p_cov, REFS_IOP_TXT):
        print(f"  {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
