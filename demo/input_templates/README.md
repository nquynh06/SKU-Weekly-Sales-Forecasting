# Demo input for a business snapshot

The dashboard's **Giao dịch gốc** input uses the two CSV templates in this folder:

1. `SalesOrders.csv`: one row per order; keep the exact header names and stable order IDs.
2. `SalesOrderLines.csv`: one row per order line; `SalesOrderID` must match the order file and `SKU_ID` must be the same SKU identifier used by the trained model.

Copy these templates and fill them with the business's closed-period transaction history. Do not upload the header-only templates as-is. `OrderDate` should be ISO `YYYY-MM-DD`; include completed and cancelled orders so the shared training cleaner can quarantine cancelled orders and invalid rows. `Quantity` must be numeric and positive for accepted sales lines. The demo asks for the Monday of the last fully closed week.

The model then applies the training cleaner, aggregates valid completed sales into SKU-week history, retains weeks without sale as unknown (not verified zero), and forecasts the following week with the saved model. Downloaded result: `forecast.csv` in the dashboard, or the path supplied with the CLI `predict --output` option.

This is the model-inference demo using a saved model. To rebuild the complete seven-component pipeline and retrain/compare models, provide all source tables required by the run under `data/raw/` and run the full pipeline command in the root README. Those source tables are the Bronze input; these two templates are the smaller transaction input for the demo's inference step.
