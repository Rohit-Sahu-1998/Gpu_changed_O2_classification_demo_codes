"""
Generate a single consolidated Excel summary from all classification_results.json
files in an output folder.

Format:
  document_name | classification | keyword | pages | match_count
"""

import os
import json
from collections import defaultdict

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
except ImportError:
    raise ImportError("openpyxl is required. Run: pip install openpyxl")


def generate_summary(output_folder: str, save_path: str = None):
    if save_path is None:
        save_path = os.path.join(output_folder, "consolidated_summary.xlsx")

    rows = []

    json_path = os.path.join(output_folder, "classification_results.json")

    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for doc in data:
            doc_name = doc.get("document_name", "Unknown Document")
            classification = doc.get("classification", "")
            matches = doc.get("matches", [])

            if not matches:
                rows.append({
                    "document_name": doc_name,
                    "classification": classification if classification else "keyword not found",
                    "keyword": "keyword not found",
                    "pages": "-",
                    "match_count": 0,
                })
                continue

            # Group matches by keyword
            keyword_pages = defaultdict(set)
            for m in matches:
                keyword_pages[m["keyword"]].add(m["page"])

            for keyword, pages in keyword_pages.items():
                sorted_pages = sorted(pages)
                rows.append({
                    "document_name": doc_name,
                    "classification": classification,
                    "keyword": keyword,
                    "pages": ", ".join(str(p) for p in sorted_pages),
                    "match_count": len(pages),
                })
    else:
        print(f"Warning: {json_path} not found. Cannot generate summary.")
        return None

    # ── Build Excel workbook ────────────────────────────────────────────────
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"

    headers = ["document_name", "classification", "keyword", "pages", "match_count"]
    ws.append(headers)

    # Styling
    HEADER_BG = "1F4E79"
    HEADER_FG = "FFFFFF"
    ALT_ROW_BG = "D6E4F0"
    thin_border = Border(
        left=Side(style="thin"), right=Side(style="thin"),
        top=Side(style="thin"), bottom=Side(style="thin"),
    )
    header_fill = PatternFill(start_color=HEADER_BG, end_color=HEADER_BG, fill_type="solid")
    header_font = Font(bold=True, color=HEADER_FG, size=11)
    alt_fill = PatternFill(start_color=ALT_ROW_BG, end_color=ALT_ROW_BG, fill_type="solid")

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = thin_border

    for row_idx, row_data in enumerate(rows, start=2):
        ws.append([
            row_data["document_name"],
            row_data["classification"],
            row_data["keyword"],
            row_data["pages"],
            row_data["match_count"],
        ])
        for cell in ws[row_idx]:
            cell.border = thin_border
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if row_idx % 2 == 0:
                cell.fill = alt_fill

    # Auto-fit column widths
    for col_idx, header in enumerate(headers, start=1):
        max_len = len(header)
        for row in ws.iter_rows(min_row=2, min_col=col_idx, max_col=col_idx):
            for cell in row:
                if cell.value:
                    max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = max_len + 4

    wb.save(save_path)
    print(f"Consolidated summary saved to: {save_path}")
    return save_path


if __name__ == "__main__":
    output_folder = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "Output_22_05_2026"
    )
    generate_summary(output_folder)