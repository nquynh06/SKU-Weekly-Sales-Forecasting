# Demo input for a business snapshot

The dashboard's **Giao dịch gốc** input uses the two CSV templates in this folder:

1. `SalesOrders.csv`: one row per order; keep the exact header names and stable order IDs.
2. `SalesOrderLines.csv`: one row per order line; `SalesOrderID` must match the order file and `SKU_ID` must be the same SKU identifier used by the trained model.

Copy these templates and fill them with the business's closed-period transaction history. Do not upload the header-only templates as-is. `OrderDate` should be ISO `YYYY-MM-DD`; include completed and cancelled orders so the shared training cleaner can quarantine cancelled orders and invalid rows. `Quantity` must be numeric and positive for accepted sales lines. The demo asks for the Monday of the last fully closed week.

The dashboard demo flow is: upload both files → choose the Monday of the latest fully closed week → inspect the cleaner summary/rejected-line count → run the saved stability-selected HGB model → inspect/download the next-week SKU forecast. The model applies the same training cleaner, aggregates valid completed sales into SKU-week history, retains weeks without sale as unknown (not verified zero), and uses the saved training feature contract and transforms. Downloaded result: `forecast.csv` in the dashboard, or the path supplied with the CLI `predict --output` option.

The **Thực nghiệm** tab shows the offline validation/test scores recorded in the report. They are a benchmark for the model and are not recalculated on the uploaded inference history. Since next-week actual sales do not exist at forecast time, the live forecast has no realized error score yet; compare it to actuals after that week closes. The demo does not retrain or replace the serving model.

This is the model-inference demo using a saved model. To rebuild the complete seven-component pipeline and retrain/compare models, provide all source tables required by the run under `data/raw/` and run the full pipeline command in the root README. Those source tables are the Bronze input; these two templates are the smaller transaction input for the demo's inference step.
