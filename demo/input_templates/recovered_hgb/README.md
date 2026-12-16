# Input for the current RECOVERED HGB release

For the instructor demo with the **stability-selected HGB champion**, use the seven header templates in this folder. Fill them with the business source-system CSVs, preserving column names and identifier formats. These are raw source tables (Bronze inputs), not cleaned or aggregated data.

Required files: `SalesOrders.csv`, `SalesOrderLines.csv`, `Products.csv`, `ProductVariants.csv`, `Subcategories.csv`, `InventoryMovements.csv`, and `InventoryBalances.csv`. The dashboard section ?RECOVERED: d? li?u m?i v? ??nh gi? nghi?p v?? accepts these as multiple CSV uploads; unprovided source tables are read from the selected source folder. For a standalone request, place all seven in one folder and use `predict-research --raw-dir <folder>`.

Supply the complete transaction history needed by the model, through the declared last closed Monday. Keep `SKU_ID` values consistent with the trained catalog. Include a complete inventory movement prefix including opening balances where available; an ending balance snapshot alone cannot reconstruct historical availability. Do not convert weeks without transactions into zero labels: the pipeline leaves them unknown unless independently verified. `SalesOrders` and `SalesOrderLines` are required for the sales panel; catalog and inventory files support the recovered feature contract.

These templates contain headers only, so fill them before upload. For a simple two-table baseline forecast input, see the parent folder's `SalesOrders.csv` and `SalesOrderLines.csv`; the seven-table set is the recommended path when demonstrating the current RECOVERED HGB release.
