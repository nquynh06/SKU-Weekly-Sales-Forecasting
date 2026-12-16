"""Actual forward snapshot receipts; never reconstruct historical arrival times."""
from datetime import datetime,timezone
from pathlib import Path
import json
import sqlite3
import pandas as pd
from src.workflow.io import csv_write,json_write,sha256


def record_arrivals(history_path,output,closed_week):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    history_path=Path(history_path).resolve();digest=sha256(history_path)
    observed_at=datetime.now(timezone.utc)
    frame=pd.read_parquet(history_path) if history_path.suffix=='.parquet' else pd.read_csv(history_path,dtype={'SKU_ID':'string'})
    frame['WeekStart']=pd.to_datetime(frame.WeekStart)
    closed=pd.Timestamp(closed_week)
    if closed.dayofweek!=0:raise ValueError('Closed week must be Monday')
    if closed.tz is not None:raise ValueError('Closed week must be a local calendar date')
    local_end=(closed.tz_localize('Asia/Ho_Chi_Minh')+pd.Timedelta(days=7)).tz_convert('UTC')
    if local_end>pd.Timestamp(observed_at):raise ValueError('Week has not closed yet')
    if frame.duplicated(['SKU_ID','WeekStart']).any() or frame[['SKU_ID','WeekStart']].isna().any().any():raise ValueError('Invalid receipt history keys')
    if frame.WeekStart.dt.dayofweek.ne(0).any():raise ValueError('History must use Monday-start keys')
    frame=frame.loc[frame.WeekStart.le(closed) & frame.WeeklyQuantity.notna()].copy()
    quantity=pd.to_numeric(frame.WeeklyQuantity,errors='raise')
    import numpy as np
    if not np.isfinite(quantity).all() or quantity.lt(0).any():raise ValueError('Invalid receipt quantities')
    if sha256(history_path)!=digest:raise ValueError('History changed during receipt capture')
    with sqlite3.connect(output/'receipts.sqlite') as connection:
        connection.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
        connection.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)',('measurement_started_at_utc',observed_at.isoformat()))
        started=connection.execute('SELECT value FROM metadata WHERE key=?',('measurement_started_at_utc',)).fetchone()[0]
        connection.execute('CREATE TABLE IF NOT EXISTS receipts (SKU_ID TEXT, WeekStart TEXT, quantity REAL, available_at_utc TEXT, source_sha256 TEXT, historical_backfill INTEGER, PRIMARY KEY (SKU_ID,WeekStart,quantity))')
        records=[]
        for row in frame.itertuples():
            end=(row.WeekStart.tz_localize('Asia/Ho_Chi_Minh')+pd.Timedelta(days=7)).tz_convert('UTC')
            records.append((str(row.SKU_ID),row.WeekStart.strftime('%Y-%m-%d'),float(row.WeeklyQuantity),observed_at.isoformat(),digest,int(end<=pd.Timestamp(started))))
        connection.executemany('INSERT OR IGNORE INTO receipts VALUES (?,?,?,?,?,?)',records)
        saved=pd.read_sql_query('SELECT * FROM receipts ORDER BY SKU_ID,WeekStart,available_at_utc',connection)
    saved['arrival_log_uri']=str((output/'receipts.sqlite').resolve())
    saved['scope']='FIRST_OBSERVED_BY_THIS_COLLECTOR_NOT_FIRST_ENTERPRISE_ARRIVAL'
    csv_write(saved,output/'all_receipts.csv')
    # One row per week for the evidence importer: first observed closed-week version.
    eligible=saved.loc[saved.historical_backfill.eq(0)].drop_duplicates(['SKU_ID','WeekStart'],keep='first')
    csv_write(eligible[['SKU_ID','WeekStart','available_at_utc','arrival_log_uri']],output/'prospective_arrival_evidence.csv')
    report={'captured_at_utc':observed_at.isoformat(),'measurement_started_at_utc':started,'source_path':str(history_path),
        'source_sha256':digest,'observed_versions':len(saved),'prospective_week_rows':len(eligible),
        'backfill_versions':int(saved.historical_backfill.sum()),'scope':'FIRST_OBSERVED_BY_THIS_COLLECTOR; BACKFILL_EXCLUDED_FROM_PROSPECTIVE_SLA'}
    json_write(output/'latest_capture.json',report)
    return report
