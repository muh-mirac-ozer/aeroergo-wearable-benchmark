"""Build HTTP-200 verified BibTeX and CSV bibliography files for AeroErgo."""

from __future__ import annotations

import csv
import html
import json
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import certifi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_BIB = PROJECT_ROOT / "results" / "references_verified.bib"
OUT_CSV = PROJECT_ROOT / "results" / "references_verified.csv"
OUT_NOTES_CSV = PROJECT_ROOT / "results" / "references_verified_notes.csv"

_CA_FILE = os.environ.get("SSL_CERT_FILE")
SSL_CTX = ssl.create_default_context(
    cafile=_CA_FILE if (_CA_FILE and Path(_CA_FILE).is_file()) else certifi.where()
)
HEADERS = {
    "User-Agent": "AeroErgoBibliographyVerifier/1.0 (mailto:research@aeroergo.local)"
}


@dataclass(frozen=True)
class CandidateRef:
    citekey: str
    category: str
    api_source: str  # "crossref" or "datacite"
    doi: str


CANDIDATES: list[CandidateRef] = [
    # --- Group 1: Core SOTA Benchmarks (8 verified DOIs) ---
    CandidateRef("ordonez2016deepconvlstm", "SOTA_Benchmark", "crossref", "10.3390/s16010115"),
    CandidateRef("bock2021improving", "SOTA_Benchmark", "crossref", "10.1145/3460421.3480419"),
    CandidateRef("abedin2021attend", "SOTA_Benchmark", "crossref", "10.1145/3448083"),
    CandidateRef("zhou2022tinyhar", "SOTA_Benchmark", "crossref", "10.1145/3544794.3558467"),
    CandidateRef("ek2023transformer", "SOTA_Benchmark", "crossref", "10.1007/s00779-023-01776-3"),
    CandidateRef("bian2025tinierhar", "SOTA_Benchmark", "datacite", "10.48550/arXiv.2507.07949"),
    CandidateRef("hasani2022cfc", "SOTA_Benchmark", "crossref", "10.1038/s42256-022-00556-7"),
    CandidateRef("reyesortiz2016hapt", "SOTA_Benchmark", "crossref", "10.1016/j.neucom.2015.07.085"),
    # --- Group 2: Primary Dataset References ---
    CandidateRef("anguita2012iwaal", "Dataset_Primary", "crossref", "10.1007/978-3-642-35395-6_30"),
    CandidateRef("ucihar2013dataset", "Dataset_Primary", "datacite", "10.24432/C54S4K"),
    CandidateRef("banos2014mhealthdroid", "Dataset_Primary", "crossref", "10.1007/978-3-319-13105-4_14"),
    CandidateRef("banos2015mhealth", "Dataset_Primary", "crossref", "10.1186/1475-925X-14-S2-S6"),
    CandidateRef("reiss2012pamap2", "Dataset_Primary", "crossref", "10.1109/ISWC.2012.13"),
    # --- Group 3: Primary Methodological References ---
    CandidateRef("hignett2000reba", "Method_Primary", "crossref", "10.1016/S0003-6870(99)00039-3"),
    CandidateRef("cui2019classbalanced", "Method_Primary", "crossref", "10.1109/CVPR.2019.00949"),
    CandidateRef("guo2017calibration", "Method_Primary", "datacite", "10.48550/arXiv.1706.04599"),
    CandidateRef("lundberg2017shap", "Method_Primary", "datacite", "10.48550/arXiv.1705.07874"),
    CandidateRef("lundberg2020treeshap", "Method_Primary", "crossref", "10.1038/s42256-019-0138-9"),
    CandidateRef("lechner2020ncp", "Method_Primary", "crossref", "10.1038/s42256-020-00237-3"),
    CandidateRef("hasani2021ltc", "Method_Primary", "crossref", "10.1609/aaai.v35i9.16936"),
    CandidateRef("geurts2006extratrees", "Method_Primary", "crossref", "10.1007/s10994-006-6226-1"),
    CandidateRef("breiman2001randomforests", "Method_Primary", "crossref", "10.1023/A:1010933404324"),
    # --- Group 4A: HAR Data Leakage & Subject-Disjoint Evaluation ---
    CandidateRef("hammerla2015leakage", "Domain_Leakage", "crossref", "10.1145/2750858.2807551"),
    CandidateRef("dehghani2019segmentation", "Domain_Leakage", "crossref", "10.3390/s19225026"),
    CandidateRef("dehghani2019subjectcv", "Domain_Leakage", "datacite", "10.48550/arXiv.1904.02666"),
    # --- Group 4B: Wearable IMU Ergonomics & REBA/RULA (Industrial & Aviation) ---
    CandidateRef("huang2020ergonomics", "Domain_Ergonomics", "crossref", "10.3390/ijerph17176050"),
    CandidateRef("zhao2021construction", "Domain_Ergonomics", "crossref", "10.3390/s21041324"),
    CandidateRef("humadi2021instrumented", "Domain_Ergonomics", "crossref", "10.1109/access.2020.3048645"),
    CandidateRef("bernard2020aviation", "Domain_Ergonomics", "crossref", "10.1177/0018720819861496"),
    CandidateRef("zelck2022container", "Domain_Ergonomics", "crossref", "10.1007/978-3-030-74614-8_59"),
    # --- Group 4C: Magnetometer Interference & IMU Packet-Loss Robustness ---
    CandidateRef("belalcazar2023magnetic", "Domain_Robustness", "crossref", "10.3390/s23249683"),
    CandidateRef("kok2016magnetometer", "Domain_Robustness", "crossref", "10.1109/JSEN.2016.2569160"),
    CandidateRef("roetenberg2005magnetic", "Domain_Robustness", "crossref", "10.1109/TNSRE.2005.847353"),
    CandidateRef("hossain2020missingdata", "Domain_Robustness", "crossref", "10.3390/s20143811"),
    # --- Group 4D: Safety-Critical Selective Prediction & Uncertainty Calibration ---
    CandidateRef("geifman2017selective", "Domain_Uncertainty", "datacite", "10.48550/arXiv.1705.08500"),
    CandidateRef("geifman2019selectivenet", "Domain_Uncertainty", "datacite", "10.48550/arXiv.1901.09192"),
    CandidateRef("ovadia2019uncertainty", "Domain_Uncertainty", "datacite", "10.48550/arXiv.1906.02530"),
    # --- Group A: Edge HAR, Multi-Sensor Fusion & Attention/Continuous-Time (8 new) ---
    CandidateRef("wang2025mst_wearable", "GroupA_EdgeHAR", "crossref", "10.1088/1361-6501/adf76d"),
    CandidateRef("wang2025harformer", "GroupA_EdgeHAR", "crossref", "10.1088/1361-6501/ae03de"),
    CandidateRef("li2026mst_edgehar", "GroupA_EdgeHAR", "crossref", "10.1088/1361-6501/ae6469"),
    CandidateRef("huang2021shallowcnn", "GroupA_EdgeHAR", "crossref", "10.1109/tim.2021.3091990"),
    CandidateRef("wang2023mhagnn", "GroupA_EdgeHAR", "crossref", "10.1109/tim.2023.3276004"),
    CandidateRef("chen2025effwhar", "GroupA_EdgeHAR", "crossref", "10.1109/jsen.2024.3509961"),
    CandidateRef("zuo2026multisensor", "GroupA_EdgeHAR", "crossref", "10.1016/j.measurement.2025.118580"),
    CandidateRef("miao2022intersensor", "GroupA_EdgeHAR", "crossref", "10.1145/3550331"),
    # --- Group B: HAR Evaluation Protocols, Leakage, Cross-Subject & Class Imbalance (6 new) ---
    CandidateRef("braganca2022validation", "GroupB_EvalImbalance", "crossref", "10.3390/s22062360"),
    CandidateRef("gholamiangonabadi2020loso", "GroupB_EvalImbalance", "crossref", "10.1109/access.2020.3010715"),
    CandidateRef("tang2022crossdomain", "GroupB_EvalImbalance", "crossref", "10.1109/tetci.2021.3136642"),
    CandidateRef("wang2026nonstationary", "GroupB_EvalImbalance", "crossref", "10.1016/j.engappai.2025.113635"),
    CandidateRef("guo2022imbalancehar", "GroupB_EvalImbalance", "crossref", "10.1109/tetci.2021.3079966"),
    CandidateRef("lin2020focalloss", "GroupB_EvalImbalance", "crossref", "10.1109/TPAMI.2018.2858826"),
    # --- Group C: Magnetometer Ferromagnetic Disturbance, IMU Noise & Packet Loss (7 new) ---
    CandidateRef("cardarelli2020magfree", "GroupC_Robustness", "crossref", "10.1109/tim.2019.2962295"),
    CandidateRef("wei2026amiiagda", "GroupC_Robustness", "crossref", "10.1109/tim.2026.3667343"),
    CandidateRef("wu2019magdisturbance", "GroupC_Robustness", "crossref", "10.1109/jsen.2019.2901925"),
    CandidateRef("baklouti2025magfree", "GroupC_Robustness", "crossref", "10.1017/wtc.2025.10003"),
    CandidateRef("chen2026medimu", "GroupC_Robustness", "crossref", "10.1088/1361-6501/ae9e58"),
    CandidateRef("tipparaju2021bleloss", "GroupC_Robustness", "crossref", "10.3390/bios11100350"),
    CandidateRef("ling2026missingwearable", "GroupC_Robustness", "crossref", "10.1038/s41598-026-71659-z"),
    # --- Group D: Explainable AI (SHAP/XAI) & Sensor/Channel Pruning in IMU HAR (6 new) ---
    CandidateRef("tokas2025xaihar", "GroupD_XAIPruning", "crossref", "10.1109/jsen.2025.3564045"),
    CandidateRef("lamaakal2025tinyxai", "GroupD_XAIPruning", "crossref", "10.1038/s41598-025-26297-2"),
    CandidateRef("gao2026shaphar", "GroupD_XAIPruning", "crossref", "10.3390/app162010046"),
    CandidateRef("yang2020sensorselection", "GroupD_XAIPruning", "crossref", "10.1609/aaai.v34i01.5461"),
    CandidateRef("castellanos2026placement", "GroupD_XAIPruning", "crossref", "10.3390/s26123683"),
    CandidateRef("oday2022imulocations", "GroupD_XAIPruning", "crossref", "10.1186/s12984-022-00992-x"),
    # --- Group E: Uncertainty Quantification, Calibration, Selective Prediction & Stream Transitions (6 new) ---
    CandidateRef("abdar2021uqreview", "GroupE_CalibrationStream", "crossref", "10.1016/j.inffus.2021.05.008"),
    CandidateRef("balanya2024tempscaling", "GroupE_CalibrationStream", "crossref", "10.1007/s00521-024-09505-4"),
    CandidateRef("joy2023tempscaling", "GroupE_CalibrationStream", "crossref", "10.1609/aaai.v37i12.26742"),
    CandidateRef("zhang2023referral", "GroupE_CalibrationStream", "crossref", "10.1177/09622802231158811"),
    CandidateRef("bock2024temporal", "GroupE_CalibrationStream", "crossref", "10.1145/3699770"),
    CandidateRef("cherian2024nullclass", "GroupE_CalibrationStream", "crossref", "10.3390/s24123898"),
    # --- Group F: Wearable IMU Ergonomics, REBA/RULA, Cumulative Load, ECG+IMU & Aviation Maintenance (7 new) ---
    CandidateRef("beltranmartinez2022kscore", "GroupF_Ergonomics", "crossref", "10.1016/j.apergo.2022.103757"),
    CandidateRef("villalobos2022rula", "GroupF_Ergonomics", "crossref", "10.1016/j.apergo.2021.103556"),
    CandidateRef("lamooki2022ergonomic", "GroupF_Ergonomics", "crossref", "10.1016/j.apergo.2022.103732"),
    CandidateRef("alves2025ergonomic", "GroupF_Ergonomics", "crossref", "10.1016/j.ssci.2025.106969"),
    CandidateRef("bangaru2021emgimu", "GroupF_Ergonomics", "crossref", "10.1016/j.autcon.2021.103653"),
    CandidateRef("cheng2026ecg", "GroupF_Ergonomics", "crossref", "10.1088/1361-6579/aebae3"),
    CandidateRef("ramlee2025aircraft", "GroupF_Ergonomics", "crossref", "10.1155/adph/9304266"),
    # --- Group M: Foundational Methodology References ([78]-[92]) ---
    CandidateRef("pedregosa2011sklearn", "GroupM_MethodFoundations", "datacite", "10.48550/arXiv.1201.0490"),
    CandidateRef("cox1958logistic", "GroupM_MethodFoundations", "crossref", "10.1111/j.2517-6161.1958.tb00292.x"),
    CandidateRef("cortes1995svm", "GroupM_MethodFoundations", "crossref", "10.1007/BF00994018"),
    CandidateRef("friedman2001gbm", "GroupM_MethodFoundations", "crossref", "10.1214/aos/1013203451"),
    CandidateRef("paszke2019pytorch", "GroupM_MethodFoundations", "datacite", "10.48550/arXiv.1912.01703"),
    CandidateRef("hochreiter1997lstm", "GroupM_MethodFoundations", "crossref", "10.1162/neco.1997.9.8.1735"),
    CandidateRef("schuster1997birnn", "GroupM_MethodFoundations", "crossref", "10.1109/78.650093"),
    CandidateRef("cho2014gru", "GroupM_MethodFoundations", "crossref", "10.3115/v1/D14-1179"),
    CandidateRef("loshchilov2019adamw", "GroupM_MethodFoundations", "datacite", "10.48550/arXiv.1711.05101"),
    CandidateRef("spearman1904rank", "GroupM_MethodFoundations", "crossref", "10.2307/1412159"),
    CandidateRef("brier1950score", "GroupM_MethodFoundations", "crossref", "10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2"),
    CandidateRef("cohen1968weightedkappa", "GroupM_MethodFoundations", "crossref", "10.1037/h0026256"),
    CandidateRef("friedman1937ranks", "GroupM_MethodFoundations", "crossref", "10.1080/01621459.1937.10503522"),
    CandidateRef("wilcoxon1945ranks", "GroupM_MethodFoundations", "crossref", "10.2307/3001968"),
    CandidateRef("mcnemar1947correlated", "GroupM_MethodFoundations", "crossref", "10.1007/BF02295996"),
]


def clean_text(raw: Any) -> str:
    """Normalize whitespace and decode HTML/XML entities from API text."""
    if raw is None:
        return ""
    text = str(raw)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def escape_bibtex(text: str) -> str:
    """Escape LaTeX special characters for BibTeX fields without double-escaping."""
    out = text.replace("\\", "\\textbackslash{}")
    out = re.sub(r"(?<!\\)&", r"\\&", out)
    out = re.sub(r"(?<!\\)%", r"\\%", out)
    out = re.sub(r"(?<!\\)_", r"\\_", out)
    out = re.sub(r"(?<!\\)#", r"\\#", out)
    out = re.sub(r"(?<!\\)\$", r"\\$", out)
    return out


def fetch_with_retry(url: str, max_retries: int = 3) -> tuple[int, dict[str, Any] | None]:
    """Fetch JSON over HTTPS via certifi CA bundle, retrying transient 429/503 responses."""
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, context=SSL_CTX, timeout=20) as resp:
                status = int(resp.status)
                payload = json.loads(resp.read().decode("utf-8"))
                return status, payload
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            if status in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else 1.5 * (attempt + 1)
                time.sleep(wait_s)
                continue
            return status, None
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, socket.gaierror):
                return 0, None
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return 0, None
        except Exception:
            if attempt < max_retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return 0, None
    return 0, None


def parse_crossref(cand: CandidateRef, msg: dict[str, Any]) -> dict[str, str]:
    """Extract canonical bibliographic record from Crossref message JSON."""
    cr_type = clean_text(msg.get("type", ""))
    if cr_type == "journal-article":
        bib_type = "article"
    elif cr_type == "proceedings-article":
        bib_type = "inproceedings"
    elif cr_type == "book-chapter":
        bib_type = "incollection"
    else:
        bib_type = "misc"

    title_list = msg.get("title") or []
    title = clean_text(title_list[0]) if title_list else ""

    author_parts: list[str] = []
    for au in msg.get("author") or []:
        family = clean_text(au.get("family", ""))
        given = clean_text(au.get("given", ""))
        name = clean_text(au.get("name", ""))
        if family and given:
            author_parts.append(f"{family}, {given}")
        elif family:
            author_parts.append(family)
        elif name:
            author_parts.append(name)

    year = ""
    for date_key in ("published-print", "published-online", "issued", "created"):
        dp = (msg.get(date_key) or {}).get("date-parts")
        if dp and dp[0] and dp[0][0]:
            year = str(dp[0][0])
            break

    container = msg.get("container-title") or []
    event_name = clean_text((msg.get("event") or {}).get("name", ""))
    venue = clean_text(container[0]) if container else event_name
    if not venue:
        venue = clean_text(msg.get("publisher", ""))

    volume = clean_text(msg.get("volume", ""))
    issue = clean_text(msg.get("issue", ""))
    pages = clean_text(msg.get("page") or msg.get("article-number") or "")
    publisher = clean_text(msg.get("publisher", ""))
    doi = html.unescape(str(msg.get("DOI") or cand.doi)).strip()

    raw_abstract = clean_text(msg.get("abstract", ""))
    raw_abstract = re.sub(r"^abstract[:\s]+", "", raw_abstract, flags=re.IGNORECASE).strip()
    abstract_snippet = raw_abstract[:400] if raw_abstract else "NO_ABSTRACT_IN_CROSSREF"

    return {
        "citekey": cand.citekey,
        "category": cand.category,
        "api_source": "crossref",
        "http_status": "200",
        "bib_type": bib_type,
        "doi": doi,
        "url": f"https://doi.org/{doi}",
        "authors": "; ".join(author_parts),
        "authors_bib": " and ".join(author_parts),
        "title": title,
        "year": year,
        "venue": venue,
        "volume": volume,
        "number": issue,
        "pages": pages,
        "publisher": publisher,
        "crossref_abstract_snippet": abstract_snippet,
    }


def parse_datacite(cand: CandidateRef, attrs: dict[str, Any]) -> dict[str, str]:
    """Extract canonical bibliographic record from DataCite attributes JSON."""
    titles = attrs.get("titles") or []
    title = clean_text(titles[0].get("title", "")) if titles else ""

    author_parts: list[str] = []
    for cr in attrs.get("creators") or []:
        family = clean_text(cr.get("familyName", ""))
        given = clean_text(cr.get("givenName", ""))
        name = clean_text(cr.get("name", ""))
        if family and given:
            author_parts.append(f"{family}, {given}")
        elif name:
            author_parts.append(name)
        elif family:
            author_parts.append(family)

    year = clean_text(attrs.get("publicationYear", ""))
    publisher = clean_text(attrs.get("publisher", ""))
    container_title = clean_text((attrs.get("container") or {}).get("title", ""))
    doi = html.unescape(str(attrs.get("doi") or cand.doi)).strip()

    if doi.lower() == "10.24432/c54s4k" and author_parts == ["Jorge Reyes-Ortiz, Davide Anguita"]:
        author_parts = ["Reyes-Ortiz, Jorge", "Anguita, Davide"]

    if "arxiv" in doi.lower():
        arxiv_id = re.split(r"arxiv\.", doi, flags=re.IGNORECASE)[-1]
        venue = f"arXiv preprint arXiv:{arxiv_id}"
    elif container_title:
        venue = container_title
    else:
        venue = publisher

    return {
        "citekey": cand.citekey,
        "category": cand.category,
        "api_source": "datacite",
        "http_status": "200",
        "bib_type": "misc",
        "doi": doi,
        "url": f"https://doi.org/{doi}",
        "authors": "; ".join(author_parts),
        "authors_bib": " and ".join(author_parts),
        "title": title,
        "year": year,
        "venue": venue,
        "volume": "",
        "number": "",
        "pages": "",
        "publisher": publisher,
        "crossref_abstract_snippet": "NO_ABSTRACT_IN_CROSSREF",
    }


def format_bibtex_entry(rec: dict[str, str]) -> str:
    """Format a verified record into a balanced BibTeX entry."""
    btype = rec["bib_type"]
    lines = [f"@{btype}{{{rec['citekey']},"]
    lines.append(f"  author    = {{{escape_bibtex(rec['authors_bib'])}}},")
    lines.append(f"  title     = {{{{{escape_bibtex(rec['title'])}}}}},")

    if btype == "article" and rec["venue"]:
        lines.append(f"  journal   = {{{escape_bibtex(rec['venue'])}}},")
    elif btype in ("inproceedings", "incollection") and rec["venue"]:
        lines.append(f"  booktitle = {{{escape_bibtex(rec['venue'])}}},")
    elif rec["venue"]:
        lines.append(f"  howpublished = {{{escape_bibtex(rec['venue'])}}},")

    if rec["year"]:
        lines.append(f"  year      = {{{rec['year']}}},")
    if rec["volume"]:
        lines.append(f"  volume    = {{{escape_bibtex(rec['volume'])}}},")
    if rec["number"]:
        lines.append(f"  number    = {{{escape_bibtex(rec['number'])}}},")
    if rec["pages"]:
        lines.append(f"  pages     = {{{escape_bibtex(rec['pages'])}}},")
    if rec["publisher"] and btype != "article":
        lines.append(f"  publisher = {{{escape_bibtex(rec['publisher'])}}},")

    lines.append(f"  doi       = {{{rec['doi']}}},")
    lines.append(f"  url       = {{{rec['url']}}},")
    lines.append(f"  note      = {{Verified via {rec['api_source']} HTTP 200 ({rec['category']})}}")
    lines.append("}")
    return "\n".join(lines)


def main() -> None:
    verified: list[dict[str, str]] = []
    seen_dois: set[str] = set()
    seen_keys: set[str] = set()
    skipped: list[tuple[str, str, int]] = []

    for idx, cand in enumerate(CANDIDATES):
        if idx > 0:
            time.sleep(0.35)
        doi_norm = cand.doi.strip().lower()
        if doi_norm in seen_dois or cand.citekey in seen_keys:
            raise ValueError(f"Duplicate candidate detected: {cand}")

        quoted_doi = urllib.parse.quote(cand.doi.strip(), safe="/")
        if cand.api_source == "crossref":
            url = f"https://api.crossref.org/works/{quoted_doi}?mailto=research@aeroergo.local"
            status, payload = fetch_with_retry(url)
            if status != 200 or not payload or "message" not in payload:
                print(f"[SKIP HTTP {status}] {cand.citekey} | {cand.doi}")
                skipped.append((cand.citekey, cand.doi, status))
                continue
            rec = parse_crossref(cand, payload["message"])
        elif cand.api_source == "datacite":
            url = f"https://api.datacite.org/dois/{quoted_doi}"
            status, payload = fetch_with_retry(url)
            if status != 200 or not payload or "data" not in payload:
                print(f"[SKIP HTTP {status}] {cand.citekey} | {cand.doi}")
                skipped.append((cand.citekey, cand.doi, status))
                continue
            rec = parse_datacite(cand, payload["data"]["attributes"])
        else:
            raise ValueError(f"Unknown api_source: {cand.api_source}")

        if not (rec["authors"] and rec["title"] and rec["year"] and rec["venue"]):
            print(f"[SKIP INCOMPLETE] {cand.citekey} | {cand.doi}")
            skipped.append((cand.citekey, cand.doi, status))
            continue

        seen_dois.add(doi_norm)
        seen_keys.add(cand.citekey)
        verified.append(rec)
        print(
            f"[HTTP 200] {rec['citekey']} | {rec['category']} | {rec['doi']} | "
            f"{rec['year']} | {rec['venue']} | {rec['title']}"
        )

    OUT_BIB.parent.mkdir(parents=True, exist_ok=True)
    bib_header = (
        "% AeroErgo Project — Live HTTP-200 Verified Bibliography\n"
        "% Generated strictly from Crossref REST API & DataCite API JSON responses.\n\n"
    )
    bib_body = "\n\n".join(format_bibtex_entry(r) for r in verified) + "\n"
    OUT_BIB.write_text(bib_header + bib_body, encoding="utf-8")

    csv_fields = [
        "citekey",
        "category",
        "api_source",
        "http_status",
        "bib_type",
        "doi",
        "url",
        "year",
        "authors",
        "title",
        "venue",
        "volume",
        "number",
        "pages",
        "publisher",
    ]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in verified:
            writer.writerow({k: r[k] for k in csv_fields})

    notes_fields = [
        "citekey",
        "category",
        "year",
        "venue",
        "doi",
        "title",
        "crossref_abstract_snippet",
    ]
    with OUT_NOTES_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=notes_fields)
        writer.writeheader()
        for r in verified:
            writer.writerow({k: r[k] for k in notes_fields})

    print("\n=== SUMMARY ===")
    print(f"Verified HTTP 200 entries: {len(verified)} / {len(CANDIDATES)}")
    print(f"Skipped entries: {len(skipped)}")
    if skipped:
        for item in skipped:
            print(f"  Skipped: {item}")
    print(f"Wrote: {OUT_BIB}")
    print(f"Wrote: {OUT_CSV}")
    print(f"Wrote: {OUT_NOTES_CSV}")


if __name__ == "__main__":
    main()
