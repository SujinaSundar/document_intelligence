"""Epic 3: Confidence-based cross-page logical table stitching and heading inheritance."""

from __future__ import annotations

import json
import re
from typing import Any
from uuid import UUID, uuid4

import psycopg
from pydantic import BaseModel, Field

from src.indexing.chunker import _norm_bbox_coords, _resolve_table_heading_context

AUTO_LINK_THRESHOLD = 0.75
AMBIGUOUS_LOWER_THRESHOLD = 0.45

_GENERIC_HEADER_RE = re.compile(r"^(?:col(?:umn)?[\s_-]*\d+|unnamed(?::\s*\d+)?)$", re.IGNORECASE)
_CONTINUED_CUE_RE = re.compile(r"\b(?:continued|cont\.?)\b|\(cont(?:inued)?\)", re.IGNORECASE)
_TOTAL_ROW_RE = re.compile(r"^(?:grand\s+)?total\b", re.IGNORECASE)
_NUMERIC_LIKE_RE = re.compile(r"^[£$€]?\s*\(?\s*-?\d[\d,]*(?:\.\d+)?\s*\)?%?$")


class ContinuationAssessment(BaseModel):
    """Deterministic multi-signal continuation confidence score between two adjacent-page tables."""

    score: float = Field(ge=0.0, le=1.0)
    decision: str  # "auto_link" | "ambiguous" | "separate"
    reasons: list[str] = Field(default_factory=list)


class StitchReport(BaseModel):
    """Summary of logical tables and cross-page segments created for a source."""

    source_id: UUID
    total_physical_tables: int = 0
    total_logical_tables: int = 0
    multi_page_logical_tables: int = 0
    ambiguous_flagged: int = 0
    inherited_headings_count: int = 0


# pseudo table box just above the running-footer band (footers are y0 >= 0.88 in _resolve_table_heading_context)
_PAGE_FOOT_BOX = {"x0": 0.0, "y0": 870.0, "x1": 1000.0, "y1": 875.0, "coord_space": "norm_1000"}


def _parse_json_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        try:
            loaded = json.loads(value)
            return list(loaded) if isinstance(loaded, list) else []
        except json.JSONDecodeError:
            return []
    return list(value)


def _normalize_title(title: str | None) -> tuple[str, bool]:
    raw = str(title or "").strip()
    if not raw:
        return "", False
    has_cont = bool(_CONTINUED_CUE_RE.search(raw))
    cleaned = _CONTINUED_CUE_RE.sub("", raw)
    cleaned = re.sub(r"[\s\-–—:|()]+$", "", re.sub(r"\s+", " ", cleaned)).strip().lower()
    return cleaned, has_cont


def _clean_semantic_headers(headers: list[Any]) -> list[str]:
    out: list[str] = []
    for h in headers:
        s = re.sub(r"\s+", " ", str(h or "")).strip()
        if not s or _GENERIC_HEADER_RE.match(s):
            continue
        out.append(s.lower())
    return out


def _headers_look_like_data_rows(headers: list[str]) -> bool:
    if not headers:
        return True
    numeric_or_blank = sum(1 for h in headers if not h or _NUMERIC_LIKE_RE.match(h))
    return numeric_or_blank >= max(1, len(headers) // 2)


def _header_jaccard(a: list[str], b: list[str]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _is_top_banner_only_heading(
    heading: str | None,
    page_units: list[dict[str, Any]],
) -> bool:
    """Return True if a heading came solely from the top-12% running margin without a local table title."""
    if not heading:
        return True
    parts = [p.strip().lower() for p in heading.split(">") if p.strip()]
    if len(parts) > 1:
        return False
    part = parts[0]
    for u in page_units:
        txt = re.sub(r"\s+", " ", str(u.get("content_text") or "")).strip().lower()
        if txt == part or part in txt:
            box = _norm_bbox_coords(u.get("bbox_json"))
            if box is not None and box[1] <= 0.12 and str(u.get("unit_type") or "") != "heading":
                return True
    return False


def _margin_text_key(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def running_margin_texts(units_by_page: dict[int, list[dict[str, Any]]], min_pages: int = 3) -> frozenset[str]:
    """Texts printed in the top or bottom page margin on at least min_pages pages: running headers and footers
    (e.g. a section tab like 'Financial Statements'), as opposed to a heading that starts a new note at a page top."""
    pages_by_text: dict[str, set[int]] = {}
    for pnum, units in units_by_page.items():
        for u in units:
            box = _norm_bbox_coords(u.get("bbox_json"))
            if box is None or 0.12 < box[1] < 0.88:
                continue
            key = _margin_text_key(u.get("content_text"))
            if key:
                pages_by_text.setdefault(key, set()).add(pnum)
    return frozenset(k for k, pages in pages_by_text.items() if len(pages) >= min_pages)


def _intervening_boundary_stats(
    prev_table: dict[str, Any],
    next_table: dict[str, Any],
    prev_units: list[dict[str, Any]],
    next_units: list[dict[str, Any]],
    running_texts: frozenset[str] | None = None,
) -> tuple[int, int, bool]:
    """Measure prose chars below prev_table on page p, prose chars above next_table on p+1, and new headings.

    With running_texts (see running_margin_texts), only those repeated margin texts are skipped at the page top, so
    a note heading or an intro sentence printed in the top margin still counts; without it the whole top 12% is
    skipped."""
    prev_box = _norm_bbox_coords(prev_table.get("bbox_json"))
    next_box = _norm_bbox_coords(next_table.get("bbox_json"))

    chars_below = 0
    if prev_box is not None:
        prev_y1 = prev_box[3]
        for u in prev_units:
            utype = str(u.get("unit_type") or "text").lower()
            if utype in {"footnote", "figure", "chart"}:
                continue
            ubox = _norm_bbox_coords(u.get("bbox_json"))
            if ubox is None or ubox[1] >= 0.88:
                continue
            if ubox[1] >= prev_y1 - 0.01:
                chars_below += len(str(u.get("content_text") or "").strip())

    chars_above = 0
    new_heading_above = False
    if next_box is not None:
        next_y0 = next_box[1]
        for u in next_units:
            utype = str(u.get("unit_type") or "text").lower()
            if utype in {"footnote", "figure", "chart"}:
                continue
            ubox = _norm_bbox_coords(u.get("bbox_json"))
            if ubox is None or ubox[1] >= 0.88:
                continue
            if ubox[1] <= 0.12 and (running_texts is None or _margin_text_key(u.get("content_text")) in running_texts):
                continue
            # starts above the table and reaches at most a little into it: vision boxes are loose, so a note
            # heading right on top of a table can overlap the table's top edge
            if ubox[3] <= next_y0 + 0.01 or (ubox[1] < next_y0 and ubox[3] <= next_y0 + 0.08):
                txt = str(u.get("content_text") or "").strip()
                if len(txt) <= 4 and txt.isdigit():
                    continue
                if utype == "heading":
                    new_heading_above = True
                chars_above += len(txt)

    return chars_below, chars_above, new_heading_above


def assess_table_continuation(
    prev_table: dict[str, Any],
    next_table: dict[str, Any],
    prev_units: list[dict[str, Any]],
    next_units: list[dict[str, Any]],
    *,
    prev_heading: str | None = None,
    next_heading: str | None = None,
    running_texts: frozenset[str] | None = None,
) -> ContinuationAssessment:
    """Compute confidence that next_table on page p+1 is a physical continuation of prev_table on page p."""
    prev_p = int(prev_table["physical_page_num"])
    next_p = int(next_table["physical_page_num"])
    if next_p != prev_p + 1:
        return ContinuationAssessment(score=0.0, decision="separate", reasons=["non_adjacent_pages"])

    prev_headers = _clean_semantic_headers(_parse_json_list(prev_table.get("flattened_headers")))
    next_headers = _clean_semantic_headers(_parse_json_list(next_table.get("flattened_headers")))
    prev_rows = _parse_json_list(prev_table.get("rows_json"))
    next_rows = _parse_json_list(next_table.get("rows_json"))

    prev_cols = int(
        prev_table.get("col_count")
        or max([len(_parse_json_list(prev_table.get("flattened_headers"))), *(len(r) for r in prev_rows)], default=0)
    )
    next_cols = int(
        next_table.get("col_count")
        or max([len(_parse_json_list(next_table.get("flattened_headers"))), *(len(r) for r in next_rows)], default=0)
    )
    if prev_cols == 0 or next_cols == 0:
        return ContinuationAssessment(score=0.0, decision="separate", reasons=["zero_column_table"])

    if abs(prev_cols - next_cols) > 1:
        return ContinuationAssessment(
            score=0.0,
            decision="separate",
            reasons=[f"column_count_mismatch:{prev_cols}!={next_cols}"],
        )

    score = 0.0
    reasons: list[str] = []

    if prev_cols == next_cols:
        score += 0.30
        reasons.append(f"col_count_match:{prev_cols}")
    else:
        score += 0.10
        reasons.append(f"col_count_near:{prev_cols}->{next_cols}")

    # Header similarity / headerless continuation
    if prev_headers and next_headers and prev_headers == next_headers:
        score += 0.35
        reasons.append("header_exact_match")
    elif prev_headers and next_headers and _header_jaccard(prev_headers, next_headers) >= 0.70:
        score += 0.25
        reasons.append("header_high_overlap")
    elif _headers_look_like_data_rows(next_headers):
        score += 0.20
        reasons.append("headerless_continuation")
    else:
        ov = _header_jaccard(prev_headers, next_headers)
        if ov < 0.30:
            score -= 0.45
            reasons.append(f"header_mismatch:{ov:.2f}")
        else:
            score += 0.10
            reasons.append(f"header_partial:{ov:.2f}")

    # Title / "continued" cues
    prev_title, _ = _normalize_title(prev_table.get("table_title"))
    next_title, next_has_cont = _normalize_title(next_table.get("table_title"))
    if next_has_cont:
        score += 0.20
        reasons.append("explicit_continued_title")
    elif prev_title and next_title:
        if prev_title == next_title:
            score += 0.15
            reasons.append("title_match")
        else:
            score -= 0.35
            reasons.append("title_mismatch")

    # Unit consistency
    prev_unit = str(prev_table.get("detected_unit") or "").strip().lower()
    next_unit = str(next_table.get("detected_unit") or "").strip().lower()
    if prev_unit and next_unit:
        if prev_unit == next_unit:
            score += 0.08
            reasons.append(f"unit_match:{prev_unit}")
        elif "/" in prev_unit and prev_headers[1:] and prev_headers[1:] == next_headers[1:]:
            # a table with a unit per row block (MWh / tonnes / £'000): the unit changing at the page break is the
            # next block, not a new table, when the data columns are the same
            reasons.append(f"unit_per_block:{prev_unit}->{next_unit}")
        else:
            score -= 0.35
            reasons.append(f"unit_mismatch:{prev_unit}!={next_unit}")

    # Spatial continuity between bottom of page p and top of page p+1
    chars_below, chars_above, new_heading_above = _intervening_boundary_stats(
        prev_table, next_table, prev_units, next_units, running_texts
    )
    distinct_heading = (
        new_heading_above
        and next_heading is not None
        and prev_heading is not None
        and next_heading.strip().lower() != prev_heading.strip().lower()
        and not next_has_cont
    )
    if chars_below <= 100 and chars_above <= 100 and not distinct_heading:
        score += 0.15
        reasons.append("clean_page_boundary")
    elif chars_below > 250 or chars_above > 250 or distinct_heading:
        score -= 0.30
        reasons.append(f"boundary_barrier:below={chars_below},above={chars_above},new_heading={distinct_heading}")

    # Completion cue on previous table tail row
    if prev_rows:
        last_row = prev_rows[-1]
        first_cell = str(last_row[0] if isinstance(last_row, list) and last_row else "").strip()
        if (_TOTAL_ROW_RE.match(first_cell) and not next_has_cont and prev_headers == next_headers
                and "clean_page_boundary" in reasons and "title_mismatch" not in reasons and next_units):
            # a subtotal at the page foot ('Total Resource DEL'), and the next page (whose text was read, so a heading
            # would show) goes straight on with the same column headers, no other title and no heading or text in
            # between: the table carries on with its next section
            score += 0.05
            reasons.append("subtotal_at_page_foot")
        elif _TOTAL_ROW_RE.match(first_cell) and not next_has_cont:
            score -= 0.22
            reasons.append("prev_ended_with_total")
        else:
            score += 0.05
            reasons.append("open_table_tail")

    final_score = round(max(0.0, min(1.0, score)), 4)
    if final_score >= AUTO_LINK_THRESHOLD:
        decision = "auto_link"
    elif final_score >= AMBIGUOUS_LOWER_THRESHOLD:
        decision = "ambiguous"
    else:
        decision = "separate"

    return ContinuationAssessment(score=final_score, decision=decision, reasons=reasons)


def _merge_heading_inheritance(
    prev_heading: str | None,
    own_heading: str | None,
    next_units: list[dict[str, Any]],
) -> tuple[str | None, bool]:
    """Return effective heading_path for a continued segment and whether inheritance occurred."""
    if not prev_heading:
        return own_heading, False
    if not own_heading:
        return prev_heading, True
    if own_heading.strip().lower() == prev_heading.strip().lower():
        return own_heading, False
    if _is_top_banner_only_heading(own_heading, next_units):
        # Preserve richer upstream section heading instead of replacing it with a generic page banner
        if own_heading.strip().lower() in prev_heading.strip().lower() or ">" in prev_heading:
            return prev_heading, True
        return f"{own_heading} > {prev_heading}", True
    return own_heading, False


def stitch_source_tables(
    conn: psycopg.Connection,
    source_id: UUID,
) -> StitchReport:
    """Detect and persist cross-page logical_tables + table_segments for all current tables in a source."""
    unit_rows = conn.execute(
        """
        SELECT eu.unit_id, eu.physical_page_num, eu.unit_type, eu.heading_path,
               eu.content_text, eu.bbox_json
        FROM extracted_units eu
        LEFT JOIN extraction_runs er ON er.run_id = eu.extraction_run_id
        WHERE eu.source_id = %s
          AND (eu.extraction_run_id IS NULL OR er.is_current = TRUE)
        ORDER BY eu.physical_page_num, eu.unit_id
        """,
        (str(source_id),),
    ).fetchall()

    table_rows = conn.execute(
        """
        SELECT st.table_id, st.physical_page_num, st.table_title, st.flattened_headers,
               st.rows_json, st.detected_unit, st.row_count, st.col_count, st.bbox_json
        FROM structured_tables st
        LEFT JOIN extraction_runs er ON er.run_id = st.extraction_run_id
        WHERE st.source_id = %s
          AND (st.extraction_run_id IS NULL OR er.is_current = TRUE)
        ORDER BY st.physical_page_num, st.table_id
        """,
        (str(source_id),),
    ).fetchall()

    # Clear prior logical_tables & ambiguous_table_continuation findings for idempotency
    conn.execute(
        "UPDATE structured_tables SET logical_table_id = NULL WHERE source_id = %s",
        (str(source_id),),
    )
    conn.execute(
        "DELETE FROM logical_tables WHERE source_id = %s",
        (str(source_id),),
    )
    conn.execute(
        "DELETE FROM validation_findings WHERE source_id = %s AND finding_code = 'ambiguous_table_continuation'",
        (str(source_id),),
    )

    if not table_rows:
        return StitchReport(source_id=source_id)

    units_by_page: dict[int, list[dict[str, Any]]] = {}
    for u in unit_rows:
        units_by_page.setdefault(int(u["physical_page_num"]), []).append(dict(u))

    tables_by_page: dict[int, list[dict[str, Any]]] = {}
    for t in table_rows:
        d = dict(t)
        box = _norm_bbox_coords(d.get("bbox_json"))
        d["_sort_key"] = (
            box[1] if box is not None else 999.0,
            box[0] if box is not None else 999.0,
            str(d["table_id"]),
        )
        pnum = int(d["physical_page_num"])
        h_path, _ = _resolve_table_heading_context(d, units_by_page.get(pnum, []))
        if h_path is None and units_by_page.get(pnum - 1):
            # No heading above the table on its own page (e.g. top of the page): it still sits under the last
            # heading of the previous page, which is the heading a table at that page's foot would get.
            h_path, _ = _resolve_table_heading_context({"bbox_json": _PAGE_FOOT_BOX}, units_by_page[pnum - 1])
        d["_own_heading"] = h_path
        tables_by_page.setdefault(int(d["physical_page_num"]), []).append(d)

    for p_tables in tables_by_page.values():
        p_tables.sort(key=lambda item: item["_sort_key"])
    running_texts = running_margin_texts(units_by_page)

    # Walk pages in ascending order creating groups of linked segments
    groups: list[dict[str, Any]] = []
    # Map tail table_id of a page -> active group dict if eligible for next-page continuation
    last_group_by_page: dict[int, dict[str, Any]] = {}
    ambiguous_flagged = 0
    inherited_headings_count = 0

    for pnum in sorted(tables_by_page):
        p_tables = tables_by_page[pnum]
        prev_page_group = last_group_by_page.get(pnum - 1)

        for idx, tbl in enumerate(p_tables):
            linked = False
            ambiguous_finding: tuple[ContinuationAssessment, UUID] | None = None

            if idx == 0 and prev_page_group is not None:
                prev_tbl = prev_page_group["segments"][-1]["table"]
                prev_eff_heading = prev_page_group["segments"][-1]["inherited_heading_path"]
                assessment = assess_table_continuation(
                    prev_tbl,
                    tbl,
                    units_by_page.get(pnum - 1, []),
                    units_by_page.get(pnum, []),
                    prev_heading=prev_eff_heading,
                    next_heading=tbl["_own_heading"],
                    running_texts=running_texts,
                )
                if assessment.decision == "auto_link":
                    eff_heading, did_inherit = _merge_heading_inheritance(
                        prev_eff_heading,
                        tbl["_own_heading"],
                        units_by_page.get(pnum, []),
                    )
                    if did_inherit:
                        inherited_headings_count += 1
                    prev_page_group["segments"].append(
                        {
                            "table": tbl,
                            "match_confidence": assessment.score,
                            "match_reasons": assessment.reasons,
                            "inherited_heading_path": eff_heading,
                        }
                    )
                    prev_page_group["end_page_num"] = pnum
                    prev_page_group["stitch_confidence"] = round(
                        min(prev_page_group["stitch_confidence"], assessment.score), 4
                    )
                    if not prev_page_group["heading_path"] and eff_heading:
                        prev_page_group["heading_path"] = eff_heading
                    linked = True
                    if idx == len(p_tables) - 1:
                        last_group_by_page[pnum] = prev_page_group
                elif assessment.decision == "ambiguous":
                    ambiguous_finding = (assessment, UUID(str(prev_tbl["table_id"])))

            if not linked:
                grp = {
                    "logical_table_id": uuid4(),
                    "start_page_num": pnum,
                    "end_page_num": pnum,
                    "stitch_status": "needs_review" if ambiguous_finding is not None else "auto_linked",
                    "stitch_confidence": ambiguous_finding[0].score if ambiguous_finding is not None else 1.0,
                    "heading_path": tbl["_own_heading"],
                    "segments": [
                        {
                            "table": tbl,
                            "match_confidence": 1.0,
                            "match_reasons": (
                                ambiguous_finding[0].reasons if ambiguous_finding is not None else ["standalone_or_head"]
                            ),
                            "inherited_heading_path": tbl["_own_heading"],
                        }
                    ],
                    "ambiguous_finding": ambiguous_finding,
                }
                groups.append(grp)
                if ambiguous_finding is not None:
                    ambiguous_flagged += 1
                if idx == len(p_tables) - 1:
                    last_group_by_page[pnum] = grp

    multi_page_count = 0
    for grp in groups:
        segs = grp["segments"]
        head_tbl = segs[0]["table"]
        headers = _parse_json_list(head_tbl.get("flattened_headers"))
        col_count = int(head_tbl.get("col_count") or len(headers))
        total_rows = sum(
            int(s["table"].get("row_count") or len(_parse_json_list(s["table"].get("rows_json"))))
            for s in segs
        )
        if grp["end_page_num"] > grp["start_page_num"]:
            multi_page_count += 1

        lt_id = str(grp["logical_table_id"])
        conn.execute(
            """
            INSERT INTO logical_tables (
                logical_table_id, source_id, canonical_title, heading_path,
                detected_unit, col_count, flattened_headers, start_page_num,
                end_page_num, segment_count, total_rows, stitch_confidence, stitch_status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s)
            """,
            (
                lt_id,
                str(source_id),
                head_tbl.get("table_title"),
                grp["heading_path"],
                head_tbl.get("detected_unit"),
                col_count,
                json.dumps(headers),
                grp["start_page_num"],
                grp["end_page_num"],
                len(segs),
                total_rows,
                grp["stitch_confidence"],
                grp["stitch_status"],
            ),
        )

        for order_idx, seg in enumerate(segs, start=1):
            t_id = str(seg["table"]["table_id"])
            conn.execute(
                """
                INSERT INTO table_segments (
                    logical_table_id, table_id, source_id, physical_page_num,
                    segment_order, match_confidence, match_reasons_json, inherited_heading_path
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                """,
                (
                    lt_id,
                    t_id,
                    str(source_id),
                    int(seg["table"]["physical_page_num"]),
                    order_idx,
                    seg["match_confidence"],
                    json.dumps(seg["match_reasons"]),
                    seg["inherited_heading_path"],
                ),
            )
            conn.execute(
                "UPDATE structured_tables SET logical_table_id = %s WHERE table_id = %s",
                (lt_id, t_id),
            )

        if grp.get("ambiguous_finding") is not None:
            assessment, prev_tid = grp["ambiguous_finding"]
            conn.execute(
                """
                INSERT INTO validation_findings (
                    run_id, source_id, physical_page_num, finding_code,
                    severity, message, details_json, resolved
                )
                VALUES (NULL, %s, %s, 'ambiguous_table_continuation', 'warning', %s, %s::jsonb, FALSE)
                """,
                (
                    str(source_id),
                    int(head_tbl["physical_page_num"]),
                    f"Ambiguous cross-page table continuation from page {int(head_tbl['physical_page_num']) - 1} (score={assessment.score:.2f}); kept separate.",
                    json.dumps(
                        {
                            "logical_table_id": lt_id,
                            "prev_table_id": str(prev_tid),
                            "candidate_table_id": str(head_tbl["table_id"]),
                            "score": assessment.score,
                            "reasons": assessment.reasons,
                        }
                    ),
                ),
            )

    return StitchReport(
        source_id=source_id,
        total_physical_tables=len(table_rows),
        total_logical_tables=len(groups),
        multi_page_logical_tables=multi_page_count,
        ambiguous_flagged=ambiguous_flagged,
        inherited_headings_count=inherited_headings_count,
    )
