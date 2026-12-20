"""Build expanded HTTP-200 verified bibliography for AeroErgo V2 (inherits V1 92 DOIs + V2 industrial/SOTA/conformal DOIs)."""

from __future__ import annotations

import csv
import time
import urllib.parse
from pathlib import Path
from typing import List

from src.build_verified_references import (
    CANDIDATES as V1_CANDIDATES,
    CandidateRef,
    fetch_with_retry,
    format_bibtex_entry,
    parse_crossref,
    parse_datacite,
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
RESULTS_V2_DIR = WORKSPACE_ROOT / "results_v2"
OUT_BIB = RESULTS_V2_DIR / "references_v2_verified.bib"
OUT_CSV = RESULTS_V2_DIR / "references_v2_verified.csv"

V2_NEW_CANDIDATES: List[CandidateRef] = [
    CandidateRef("niemann2020lara", "V2_IndustrialDataset", "crossref", "10.3390/s20154083"),
    CandidateRef("lara2023zenodov3", "V2_IndustrialDataset", "datacite", "10.5281/zenodo.8189341"),
    CandidateRef("zappi2012skoda", "V2_IndustrialDataset", "crossref", "10.1145/2345770.2345781"),
    CandidateRef("zappi2008skoda", "V2_IndustrialDataset", "crossref", "10.1007/978-3-540-77690-1_2"),
    CandidateRef("dempster2025monster", "V2_IndustrialDataset", "datacite", "10.48550/arXiv.2502.15122"),
    CandidateRef("chavarriaga2013opportunity", "V2_IndustrialDataset", "crossref", "10.1016/j.patrec.2012.12.014"),
    CandidateRef("fang2022assemblyergo", "V2_IndustrialErgonomics", "crossref", "10.1108/aa-03-2021-0027"),
    CandidateRef("luo2023moderntcn", "V2_ModernSOTA", "datacite", "10.48550/arXiv.2306.02326"),
    CandidateRef("nie2022patchtst", "V2_ModernSOTA", "datacite", "10.48550/arXiv.2211.14730"),
    CandidateRef("hu2020senet", "V2_ModernSOTA", "crossref", "10.1109/tpami.2019.2913372"),
    CandidateRef("romano2020aps", "V2_ConformalRisk", "datacite", "10.48550/arXiv.2006.02544"),
    CandidateRef("angelopoulos2021raps", "V2_ConformalRisk", "datacite", "10.48550/arXiv.2009.14193"),
    CandidateRef("angelopoulos2024crc", "V2_ConformalRisk", "datacite", "10.48550/arXiv.2208.02814"),
    CandidateRef("angelopoulos2023conformal", "V2_ConformalRisk", "crossref", "10.1561/2200000101"),
    CandidateRef("lei2018splitconformal", "V2_ConformalRisk", "crossref", "10.1080/01621459.2017.1307116"),
]


def _load_v1_rows() -> List[dict[str, str]]:
    v1_csv = WORKSPACE_ROOT / "results" / "references_verified.csv"
    assert v1_csv.is_file(), f"Missing V1 verified CSV: {v1_csv}"
    with v1_csv.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    v1_rows = _load_v1_rows()
    assert len(v1_rows) == len(V1_CANDIDATES)
    seen_dois = {r["doi"].strip().lower() for r in v1_rows}
    seen_keys = {r["citekey"].strip() for r in v1_rows}

    new_verified: List[dict[str, str]] = []
    for idx, cand in enumerate(V2_NEW_CANDIDATES):
        if idx > 0:
            time.sleep(0.25)
        d_norm = cand.doi.strip().lower()
        assert d_norm not in seen_dois and cand.citekey not in seen_keys, f"Duplicate V2 ref: {cand}"
        q_doi = urllib.parse.quote(cand.doi.strip(), safe="/")
        if cand.api_source == "crossref":
            url = f"https://api.crossref.org/works/{q_doi}?mailto=research@aeroergo.local"
            status, payload = fetch_with_retry(url)
            assert status == 200 and payload and "message" in payload, f"HTTP {status} for {cand.doi}"
            rec = parse_crossref(cand, payload["message"])
        else:
            url = f"https://api.datacite.org/dois/{q_doi}"
            status, payload = fetch_with_retry(url)
            assert status == 200 and payload and "data" in payload, f"HTTP {status} for {cand.doi}"
            rec = parse_datacite(cand, payload["data"]["attributes"])
        assert rec["authors"] and rec["title"] and rec["year"] and rec["venue"], f"Incomplete {rec}"
        if cand.citekey == "luo2023moderntcn":
            # Fix duplicated DataCite arXiv title and attach verified ICLR 2024 proceedings metadata
            rec["title"] = "ModernTCN: A Modern Pure Convolution Structure for General Time Series Analysis"
            rec["venue"] = "Proceedings of the International Conference on Learning Representations (ICLR 2024)"
            rec["year"] = "2024"
            rec["bib_type"] = "inproceedings"
        seen_dois.add(d_norm)
        seen_keys.add(cand.citekey)
        new_verified.append(rec)
        print(f"[HTTP 200 V2] {rec['citekey']} | {rec['doi']} | {rec['year']} | {rec['venue'][:35]} | {rec['title'][:60]}")

    # Combine V1 verified .bib verbatim + newly verified V2 BibTeX entries
    v1_bib = (WORKSPACE_ROOT / "results" / "references_verified.bib").read_text(encoding="utf-8").rstrip()
    v2_entries = "\n\n".join(format_bibtex_entry(r) for r in new_verified)
    OUT_BIB.write_text(v1_bib + "\n\n" + v2_entries + "\n", encoding="utf-8")

    csv_fields = list(v1_rows[0].keys())
    all_rows = v1_rows + [{k: r[k] for k in csv_fields} for r in new_verified]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(all_rows)

    print(f"\nVerified V2 Bibliography: {len(all_rows)}/{len(V1_CANDIDATES) + len(V2_NEW_CANDIDATES)} HTTP 200 entries -> {OUT_BIB}")


if __name__ == "__main__":
    main()
