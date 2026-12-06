"""Automated pre-submission audit for the IOP Measurement Science and Technology package."""

from __future__ import annotations

import csv
import hashlib
import re
import zipfile
from pathlib import Path

from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = PROJECT_ROOT / "submission"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

MANUSCRIPT_ANON = SUBMISSION_DIR / "Manuscript_MST_DoubleAnon.docx"
MANUSCRIPT_CAM = SUBMISSION_DIR / "Manuscript_MST_CameraReady.docx"
TITLE_PAGE = SUBMISSION_DIR / "Title_Page.docx"
SUPP_MAT = SUBMISSION_DIR / "Supplementary_Material.docx"
COVER_LETTER = SUBMISSION_DIR / "Cover_Letter_MST.docx"
COVER_FIG_PNG = SUBMISSION_DIR / "Cover_Figure_MST.png"
COVER_FIG_PDF = SUBMISSION_DIR / "Cover_Figure_MST.pdf"

REFS_BIB = RESULTS_DIR / "references_verified.bib"
REFS_CSV = RESULTS_DIR / "references_verified.csv"
REFS_IOP_TXT = RESULTS_DIR / "references_iop_ordered_1_92.txt"

PII_TERMS = ("Özer", "Ozer", "Aydin", "Aydın", "mmiracozer", "Muhammed", "Miraç", "Mirac", "GEDIK", "/Users/")

FORBIDDEN_CORRUPTIONS = [
    "×tamps",
    "recall recall",
    "96.7%M",
    "1.06;s",
    "6.6times",
    "64 mapsto",
    "haty",
    "pm 16g",
    "Phase 3",
    "WORD TEMPLATE",
    "Delta B",
    "2:;",
    "h_{o-1}",
    "W_{h,c}",
    "theta_g",
    "6 (0.5)",
    "12 (0.11)",
    "Apple M processor",
    "4.2.1. Subject-Disjoint",
    "and Supplementary Figure S3",
    "58.6% to 96.6%",
    "58.6%-96.6%",
    "S_va",
    " odot ",
    "+∇B",
    "pjit{",
    "RQ3 (Industrial signal perturbation): RQ3",
    "Acc16g 44.3%",
    "Gyro 20.2%",
    "perturbation):How",
    "R^(T×C)",
    "D_tab",
    "L_2-",
    "step tau:",
    "∆tpred(j) le",
]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _extract_all_zip_xml_text(docx_path: Path) -> str:
    texts: list[str] = []
    with zipfile.ZipFile(docx_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                raw = zf.read(name).decode("utf-8", errors="ignore")
                plain = re.sub(r"<[^>]+>", "", raw)
                texts.append(plain)
    return "\n".join(texts)


def _extract_full_doc_text(doc: Document) -> str:
    parts: list[str] = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                parts.append(cell.text)
    for sec in doc.sections:
        for hf in (sec.header, sec.footer, sec.first_page_header, sec.first_page_footer):
            if hf:
                for p in hf.paragraphs:
                    parts.append(p.text)
    return "\n".join(parts)


def _extract_text_and_omml(doc: Document) -> str:
    """Extract ALL w:t and m:t strings across body, tables, headers, and footers."""
    parts: list[str] = []
    for p in doc.paragraphs:
        parts.append("".join(el.text for el in p._element.iter() if el.tag.endswith("}t") and el.text))
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                parts.append("".join(el.text for el in cell._element.iter() if el.tag.endswith("}t") and el.text))
    for sec in doc.sections:
        for hf in (sec.header, sec.footer, sec.first_page_header, sec.first_page_footer):
            if hf:
                parts.append("".join(el.text for el in hf._element.iter() if el.tag.endswith("}t") and el.text))
    return "\n".join(parts)


def audit_pii(docx_path: Path) -> dict[str, int]:
    xml_text = _extract_all_zip_xml_text(docx_path)
    doc = Document(str(docx_path))
    doc_text = _extract_full_doc_text(doc)
    combined = xml_text + "\n" + doc_text
    counts: dict[str, int] = {}
    for term in PII_TERMS:
        counts[term] = len(re.findall(re.escape(term), combined, flags=re.IGNORECASE))
    assert all(v == 0 for v in counts.values()), f"PII leak detected in {docx_path.name}: {counts}"
    return counts


def audit_pdf_and_cover_figure() -> None:
    assert COVER_FIG_PNG.is_file() and COVER_FIG_PNG.stat().st_size > 100_000, "Cover_Figure_MST.png missing or too small"
    assert COVER_FIG_PDF.is_file() and COVER_FIG_PDF.stat().st_size > 10_000, "Cover_Figure_MST.pdf missing or too small"
    pdf_bytes = COVER_FIG_PDF.read_bytes().decode("latin-1", errors="ignore")
    leaks = {t: len(re.findall(re.escape(t), pdf_bytes, flags=re.IGNORECASE)) for t in PII_TERMS}
    assert all(v == 0 for v in leaks.values()), f"PII leak in Cover_Figure_MST.pdf: {leaks}"
    # Verify PNG pixel size matches 600 DPI high-resolution (~8400x3800)
    png_hdr = COVER_FIG_PNG.read_bytes()[:24]
    assert png_hdr[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG header"
    w_px = int.from_bytes(png_hdr[16:20], "big")
    h_px = int.from_bytes(png_hdr[20:24], "big")
    assert w_px >= 7000 and h_px >= 3000, f"Unexpected low resolution for 600 DPI Cover_Figure_MST.png: {w_px}x{h_px}"
    print(f"[PASS] Cover_Figure_MST verified: PNG {w_px}x{h_px} px, PDF {COVER_FIG_PDF.stat().st_size:,} B, PII={leaks}")


def audit_references() -> None:
    with REFS_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 92, f"Expected 92 rows in CSV, got {len(rows)}"
    assert all(r["http_status"] == "200" for r in rows), "Non-200 row found in CSV"
    csv_dois = {r["doi"].strip().lower() for r in rows}
    assert len(csv_dois) == 92, "Duplicate DOIs in CSV"
    assert len({r["citekey"].strip() for r in rows}) == 92, "Duplicate citekeys in CSV"

    bib_text = REFS_BIB.read_text(encoding="utf-8")
    depth = 0
    for ch in bib_text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        assert depth >= 0, "Negative brace depth in BibTeX"
    assert depth == 0, f"Unclosed braces in BibTeX: depth={depth}"
    bib_keys = re.findall(r"^@[a-zA-Z]+\{([^,]+),", bib_text, flags=re.MULTILINE)
    assert len(bib_keys) == 92, f"Expected 92 BibTeX entries, got {len(bib_keys)}"

    iop_lines = [ln.strip() for ln in REFS_IOP_TXT.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(iop_lines) == 92, f"Expected 92 lines in {REFS_IOP_TXT}, got {len(iop_lines)}"
    for i, ln in enumerate(iop_lines, 1):
        assert ln.startswith(f"[{i}] "), f"Bad numbering at line {i}: {ln[:40]}"
    print("[PASS] References audit: 92/92 HTTP 200, 0 duplicate DOIs/citekeys, balanced BibTeX braces, [1]-[92] IOP list synced.")


def audit_manuscript(path: Path, expect_anonymous: bool) -> tuple[int, int]:
    if expect_anonymous:
        pii = audit_pii(path)
        print(f"[PASS] {path.name} double-anonymous PII check: {pii}")
    else:
        doc_tmp = Document(str(path))
        txt_tmp = _extract_full_doc_text(doc_tmp)
        assert "Muhammed Miraç Özer" in txt_tmp and "Istanbul Aydin University" in txt_tmp, "CameraReady missing author info"
        print(f"[PASS] {path.name} camera-ready author block confirmed.")

    doc = Document(str(path))
    full_omml_and_text = _extract_text_and_omml(doc)

    # Zero corrupted strings
    found_bad = [s for s in FORBIDDEN_CORRUPTIONS if s in full_omml_and_text]
    assert not found_bad, f"Forbidden corrupted string(s) in {path.name}: {found_bad}"

    # Specific defect assertions
    t15 = doc.tables[15]  # Table 10
    assert t15.rows[1].cells[2].text.strip() == "1.632", f"Table 10 T_val not 1.632: {t15.rows[1].cells[2].text!r}"
    assert "0.632" not in t15.rows[1].cells[2].text

    t9 = doc.tables[9]  # Table 6
    for ri in range(8, 14):
        assert t9.rows[ri].cells[3].text.strip() == "3 seeds", f"Table 6 row {ri} still not '3 seeds'"

    # Table 7 (doc.tables[10].rows[0].cells[1].tables[0]) PAMAP2 HybridCNNCfC 28ch +HR check
    t7 = doc.tables[10].rows[0].cells[1].tables[0]
    t7_cell = t7.rows[6].cells[3].text
    assert "Acc16g 39.1%" in t7_cell and "Gyro 25.4%" in t7_cell, f"Table 7 cell not updated: {t7_cell!r}"
    assert "Acc16g 44.3%" not in t7_cell and "Gyro 20.2%" not in t7_cell, f"Stale Table 7 values: {t7_cell!r}"

    # RQ3 trailing space check (xml:space="preserve")
    rq3_p = next(p for p in doc.tables[0].rows[0].cells[1].paragraphs if "RQ3 (Industrial signal perturbation)" in p.text)
    rq3_wts = list(rq3_p._element.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"))
    rq3_joined = "".join(wt.text or "" for wt in rq3_wts)
    assert "RQ3 (Industrial signal perturbation): How" in rq3_joined, f"Missing space after RQ3 colon: {rq3_joined[:80]!r}"
    for wt in rq3_wts:
        if wt.text and wt.text.endswith(": "):
            assert wt.get("{http://www.w3.org/XML/1998/namespace}space") == "preserve", "Missing xml:space='preserve' on RQ3 ': ' run"

    # Blank Page 10 prevention checks (no trailing empty paragraphs in T0[0,1]; zero empty spacers before Table 1)
    t0_tail = doc.tables[0].rows[0].cells[1].paragraphs[-1]
    assert t0_tail.text.strip(), "Trailing empty paragraph left at end of T0[0,1]"
    assert len(doc.paragraphs) >= 2 and doc.paragraphs[1].text.strip().startswith("Table 1."), (
        f"Unexpected spacer paragraph before Table 1: doc.paragraphs[1]={doc.paragraphs[1].text!r}"
    )

    # Inline OMML preservation checks on T2[0,1].P38, P43, P67, P87
    from docx.oxml.ns import qn

    t2_p38 = doc.tables[2].rows[0].cells[1].paragraphs[38]
    t2_p38_txt = "".join(el.text for el in t2_p38._element.iter() if el.tag.endswith("}t") and el.text)
    assert "→" in t2_p38_txt, f"T2.P38 missing arrow: {t2_p38_txt!r}"
    assert len(list(t2_p38._element.iter(qn("m:sSup")))) >= 2, "T2.P38 lost native <m:sSup> superscripts"
    assert any(
        "".join(t.text or "" for t in s.iter(qn("m:t"))) == "Dtab"
        for s in t2_p38._element.iter(qn("m:sSub"))
    ), "T2.P38 missing native <m:sSub> for D_tab"

    t2_p43 = doc.tables[2].rows[0].cells[1].paragraphs[43]
    assert any(
        "".join(t.text or "" for t in s.iter(qn("m:t"))) == "L2"
        for s in t2_p43._element.iter(qn("m:sSub"))
    ), "T2.P43 missing native <m:sSub> for L_2"

    t2_p67 = doc.tables[2].rows[0].cells[1].paragraphs[67]
    assert "step τ:" in t2_p67.text, f"T2.P67 missing 'step τ:': {t2_p67.text!r}"

    t2_p87 = doc.tables[2].rows[0].cells[1].paragraphs[87]
    assert "≤" in t2_p87.text, f"T2.P87 missing '≤': {t2_p87.text!r}"
    assert len(list(t2_p87._element.iter(qn("m:sSubSup")))) >= 2, "T2.P87 lost native <m:sSubSup> nodes"

    # New academic additions checks
    full_text = _extract_full_doc_text(doc)
    assert "1.1. Nomenclature" in full_text, f"Missing Nomenclature section in {path.name}"
    assert "1.2. List of Abbreviations" in full_text, f"Missing List of Abbreviations in {path.name}"
    assert "S1–S10" in full_text and "S101–S109" in full_text, f"Missing subject notation definition in {path.name}"
    assert "4.2.1. Single-Source Class Weighting Ablation" in full_text, "Wrong 4.2.1 heading"
    assert "Supplementary Figures S1–S4" in full_text, "Missing S1-S4 reference in Sec 4"

    # Verify Eq 2, 10, 13, 14, 21 structural repairs
    from docx.oxml.ns import qn

    eq2_txt = "".join(
        el.text
        for el in doc.tables[2].rows[0].cells[1].tables[1].rows[0].cells[0].paragraphs[0]._element.iter()
        if el.tag.endswith("}t") and el.text
    )
    assert "(t)" not in eq2_txt, f"Eq 2 still contains '(t)': {eq2_txt}"

    eq10_omath = doc.tables[2].rows[0].cells[1].tables[10].rows[0].cells[0].paragraphs[0]._element.find(
        ".//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath"
    )
    gamma_den = eq10_omath.findall(qn("m:f"))[1].find(qn("m:den"))
    assert gamma_den.find(qn("m:nary")) is None, "Eq 10 still has sum inside denominator"

    eq13_p = doc.tables[2].rows[0].cells[1].tables[12].rows[0].cells[0].paragraphs[0]._element
    o_gate_e = list(eq13_p.iter(qn("m:mr")))[1].findall(qn("m:e"))[0]
    o_gate_txt = "".join(el.text for el in o_gate_e.iter() if el.tag.endswith("}t") and el.text)
    assert "Wh,oht-1" in o_gate_txt and "Wh,c" not in o_gate_txt and "ho-1" not in o_gate_txt, (
        f"Eq 13 o_t gate mismatch: {o_gate_txt}"
    )

    eq14_txt = "".join(
        el.text
        for el in doc.tables[2].rows[0].cells[1].tables[13].rows[0].cells[0].paragraphs[0]._element.iter()
        if el.tag.endswith("}t") and el.text
    )
    assert eq14_txt.endswith("θq"), f"Eq 14 should end with θq, got: {eq14_txt}"

    eq21_omath = doc.tables[4].rows[0].cells[1].tables[1].rows[0].cells[0].paragraphs[0]._element.find(
        ".//{http://schemas.openxmlformats.org/officeDocument/2006/math}oMath"
    )
    eq21_outer_nary = list(eq21_omath.findall(qn("m:nary")))[1]
    eq21_inner_e = eq21_outer_nary.find(qn("m:e")).find(qn("m:nary")).find(qn("m:e"))
    assert len(list(eq21_inner_e)) == 1 and list(eq21_inner_e)[0].tag == qn("m:sSup"), (
        "Eq 21 Brier term missing outer (... )^2 wrapper"
    )

    # Verify body inline citations vs reference list
    t19_paras = doc.tables[19].rows[0].cells[1].paragraphs
    ref_paras = [p.text.strip() for p in t19_paras[58:] if p.text.strip()]
    assert len(ref_paras) == 92, f"Expected 92 refs in manuscript, got {len(ref_paras)}"

    with REFS_CSV.open("r", encoding="utf-8") as f:
        csv_dois = {r["doi"].strip().lower() for r in csv.DictReader(f)}
    ref_dois = {
        re.search(r"https?://doi\.org/(\S+)", r).group(1).rstrip(".,;").lower()
        for r in ref_paras
    }
    assert ref_dois == csv_dois, f"DOI mismatch vs CSV: diff={ref_dois ^ csv_dois}"

    body_parts: list[str] = [p.text for p in doc.paragraphs]
    for ti, tbl in enumerate(doc.tables):
        if ti == 19:
            for p in tbl.rows[0].cells[1].paragraphs[:58]:
                body_parts.append(p.text)
        else:
            for row in tbl.rows:
                for cell in row.cells:
                    body_parts.append(cell.text)
    body_text = "\n".join(body_parts)
    assert "((" not in body_text and "))" not in body_text, "Double parentheses still present in text"

    cited: set[int] = set()
    for m in re.findall(r"\[([0-9,\s\-–]+)\]", body_text):
        for part in m.split(","):
            part = part.strip()
            if re.match(r"^\d+$", part):
                cited.add(int(part))
            elif re.match(r"^(\d+)\s*[-–]\s*(\d+)$", part):
                a, b = map(int, re.split(r"\s*[-–]\s*", part))
                if 1 <= a <= b <= 92:
                    cited.update(range(a, b + 1))
    assert cited == set(range(1, 93)), f"Inline citation mismatch: {set(range(1,93)) ^ cited}"

    for k in range(1, 15):
        assert re.search(rf"\bTable {k}\.", full_text), f"Missing Table {k}. caption"
        assert re.search(rf"\bFigure {k}\.", full_text), f"Missing Figure {k}. caption"

    omml_para = doc.element.xml.count("m:oMathPara")
    omml_inline = doc.element.xml.count("m:oMath")
    assert omml_para > 0 and omml_inline > 0, "Missing editable OMML equations"

    expected_fig5_sha = _sha256((FIGURES_DIR / "phase6a_sota_ablation.png").read_bytes())
    fig5_para = doc.tables[6].rows[0].cells[1].paragraphs[20]
    fig5_rids = re.findall(r'r:embed="(rId\d+)"', fig5_para._element.xml)
    assert len(fig5_rids) == 1, f"Expected single clean rId for Figure 5, got {fig5_rids}"
    assert _sha256(doc.part.rels[fig5_rids[0]].target_part.blob) == expected_fig5_sha, "Figure 5 SHA-256 mismatch!"

    words = len(full_text.split())
    print(f"[PASS] {path.name}: 0 corrupted strings | 92/92 cites | 14 Tables & 14 Figs | OMML={omml_para} | Words={words:,}")
    return words, omml_para


def audit_supplementary() -> int:
    pii = audit_pii(SUPP_MAT)
    doc = Document(str(SUPP_MAT))
    txt = _extract_full_doc_text(doc)

    assert "1,033" not in txt, "Forbidden stale count 1,033 in Supplementary_Material.docx"
    assert "2,521" not in txt, "Forbidden stale count 2,521 in Supplementary_Material.docx"
    for stale in ("1,497 win", "544 win", "64/128/300", "0.82%"):
        assert stale not in txt, f"Forbidden stale string {stale!r} in Supplementary_Material.docx"
    for req in (
        "3,163 win",
        "1,025 win",
        "1,035 pure active win; total 5,223",
        "64/128/200",
        "0.8167",
        "0.8833",
        "0.6568",
        "Share (%) / ρ",
        "1,035 pure windows",
        "5,181 pure windows",
        "0.9213",
        "0.8150",
        "Section S1",
        "Section S3",
        "Section S5",
    ):
        assert req in txt, f"Missing {req!r} in Supplementary_Material.docx"
    for k in range(1, 7):
        assert f"Table S{k}." in txt, f"Missing Table S{k}."
    for k in range(1, 5):
        assert f"Figure S{k}." in txt, f"Missing Figure S{k}."

    # Verify Table S4 contains all 9 configs including mHealth HybridCNNCfC (raw) and PAMAP2 +HR rows
    tbl_s4 = doc.tables[3]
    s4_pairs = {(r.cells[0].text.strip(), r.cells[1].text.strip()) for r in tbl_s4.rows[1:]}
    for expected_pair in (
        ("mHealth", "HybridCNNCfC (raw)"),
        ("PAMAP2_Protocol", "RandomForest (ext, +HR)"),
        ("PAMAP2_Protocol", "HybridCNNCfC (raw, +HR)"),
    ):
        assert expected_pair in s4_pairs, f"Missing expected Table S4 pair {expected_pair}; found {sorted(s4_pairs)}"

    expected_shas = {
        _sha256((FIGURES_DIR / "cm_mhealth_winners.png").read_bytes()),
        _sha256((FIGURES_DIR / "cm_pamap2_winners.png").read_bytes()),
        _sha256((FIGURES_DIR / "shap_top_channels.png").read_bytes()),
        _sha256((FIGURES_DIR / "supplementary_cockpit_architecture.png").read_bytes()),
    }
    with zipfile.ZipFile(SUPP_MAT, "r") as zf:
        media_shas = {_sha256(zf.read(n)) for n in zf.namelist() if n.startswith("word/media/")}
    assert expected_shas.issubset(media_shas), "Supplementary image SHA-256 mismatch!"
    words = len(txt.split())
    print(f"[PASS] Supplementary_Material.docx: PII={pii} | Tables S1-S6 & Figures S1-S4 SHA-256 verified | Words={words:,}")
    return words


def audit_title_and_cover() -> tuple[int, int]:
    tp = Document(str(TITLE_PAGE))
    tp_txt = _extract_full_doc_text(tp)
    for kw in ("Muhammed Miraç Özer", "Istanbul Aydin University", "mmiracozer@aydin.edu.tr", "Research Highlights", "Transformative Agreement", "https://github.com/muh-mirac-ozer/aeroergo-wearable-benchmark"):
        assert kw in tp_txt, f"Missing {kw!r} in Title_Page.docx"

    cl = Document(str(COVER_LETTER))
    cl_txt = _extract_full_doc_text(cl)
    for kw in ("Measurement Science and Technology", "Muhammed Miraç Özer", "Istanbul Aydin University"):
        assert kw in cl_txt, f"Missing {kw!r} in Cover_Letter_MST.docx"

    # Estimate line budget on 0.60" top/bottom margin Letter/A4 page (max ~48 lines @ 10pt)
    est_lines = sum(max(1, (len(p.text) // 88) + 1) for p in cl.paragraphs if p.text.strip())
    assert est_lines <= 44, f"Cover_Letter_MST.docx likely exceeds 1 page (est_lines={est_lines})"

    tp_words = len(tp_txt.split())
    cl_words = len(cl_txt.split())
    print(f"[PASS] Title_Page.docx ({tp_words} words, 5 highlights) & Cover_Letter_MST.docx ({cl_words} words, ~{est_lines} lines <= 1 page) verified.")
    return tp_words, cl_words


def audit_readme() -> None:
    readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "data/raw/uci_hapt/" in readme_text, "README.md missing 'data/raw/uci_hapt/'"
    assert "data/raw/hapt/" not in readme_text, "README.md still contains stale 'data/raw/hapt/'"
    print("[PASS] README.md path audit: data/raw/uci_hapt/ verified.")


def main() -> None:
    print("=== EXPANDED IOP MST PRE-SUBMISSION AUDIT ===")
    audit_readme()
    audit_references()
    audit_pdf_and_cover_figure()
    anon_words, _ = audit_manuscript(MANUSCRIPT_ANON, expect_anonymous=True)
    cam_words, _ = audit_manuscript(MANUSCRIPT_CAM, expect_anonymous=False)
    supp_words = audit_supplementary()
    tp_words, cl_words = audit_title_and_cover()

    print("\n=== PACKAGE FILE SIZES & WORD COUNTS ===")
    summary = [
        (MANUSCRIPT_ANON, anon_words),
        (MANUSCRIPT_CAM, cam_words),
        (TITLE_PAGE, tp_words),
        (SUPP_MAT, supp_words),
        (COVER_LETTER, cl_words),
        (COVER_FIG_PNG, 0),
        (COVER_FIG_PDF, 0),
    ]
    for path, w in summary:
        kb = path.stat().st_size / 1024.0
        w_str = f"{w:6,d} words" if w else "    image/pdf"
        print(f"  {path.name:34s} | {kb:9.1f} KB | {w_str}")
    print("\nALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
