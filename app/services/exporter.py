"""
UC-05: Enterprise Excel (.xlsx) & CSV Report Exporter
-----------------------------------------------------
Builds clean, executive-formatted multi-sheet Excel workbooks using openpyxl.
"""

from __future__ import annotations

import io
from typing import Dict

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


def build_excel_workbook(sheets: Dict[str, pd.DataFrame]) -> bytes:
    """Export one or more DataFrames into a cleanly styled multi-sheet .xlsx buffer."""
    wb = Workbook()
    default_ws = wb.active

    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10.5, color="1E293B")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    thin_side = Side(style="thin", color="E2E8F0")
    cell_border = Border(bottom=thin_side)
    align_left = Alignment(horizontal="left", vertical="center")
    align_right = Alignment(horizontal="right", vertical="center")

    created_any = False
    for raw_name, df in sheets.items():
        if df is None:
            continue
        sheet_name = raw_name[:31]
        ws = default_ws if not created_any else wb.create_sheet(title=sheet_name)
        ws.title = sheet_name
        created_any = True

        cols = list(df.columns)
        ws.append(cols)
        for col_idx in range(1, len(cols) + 1):
            c = ws.cell(row=1, column=col_idx)
            c.fill = header_fill
            c.font = header_font
            c.alignment = align_left
        ws.row_dimensions[1].height = 24
        ws.freeze_panes = "A2"

        for r_idx, row in enumerate(df.itertuples(index=False, name=None), start=2):
            clean_row = [None if pd.isna(v) else v for v in row]
            ws.append(clean_row)
            is_zebra = (r_idx % 2) == 1
            for c_idx, val in enumerate(clean_row, start=1):
                cell = ws.cell(row=r_idx, column=c_idx)
                cell.font = body_font
                cell.border = cell_border
                if is_zebra:
                    cell.fill = zebra_fill
                if isinstance(val, (int, float)):
                    cell.alignment = align_right
                    cell.number_format = "#,##0.0" if isinstance(val, float) and not val.is_integer() else "#,##0"
                else:
                    cell.alignment = align_left

        for c_idx, col_name in enumerate(cols, start=1):
            col_letter = get_column_letter(c_idx)
            sample_vals = df[col_name].astype(str).head(200).tolist() if not df.empty else []
            max_len = max([len(str(col_name))] + [len(s) for s in sample_vals])
            ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 42)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
