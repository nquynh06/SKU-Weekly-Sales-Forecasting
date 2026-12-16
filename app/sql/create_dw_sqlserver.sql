/* ============================================================================
   Enterprise Retail Data Warehouse — Star Schema (Microsoft SQL Server)
   Database: DW_RetailSales
   Input Contract: 7 Bronze Source CSVs (RECOVERED HGB Release)
     SalesOrders, SalesOrderLines, Products, ProductVariants,
     Subcategories, InventoryBalances, InventoryMovements

   Star Schema (1 Central Fact Table + 5 Dimension Tables · 5 Foreign Keys):
     - dbo.fact_sales     : Tong hop ban hang sach theo ngay (don Completed)
     - dbo.dim_date       : Chieu Thoi gian (ngay, tuan, thang, quy, nam)
     - dbo.dim_sku        : Chieu San pham & ton kho hien tai (100% tu 7 bang nguon)
     - dbo.dim_location   : Chieu Cua hang / Kho (gom __UNKNOWN__ cho don online)
     - dbo.dim_channel    : Chieu Kenh ban hang
     - dbo.dim_promotion  : Chieu Chuong trinh khuyen mai
   ============================================================================ */

IF DB_ID(N'DW_RetailSales') IS NULL
BEGIN
    CREATE DATABASE [DW_RetailSales];
END
GO

USE [DW_RetailSales];
GO

-- 1. Chieu Thoi gian (6 cot — phuc vu xem theo ngay, tuan, thang, quy, nam)
IF OBJECT_ID(N'dbo.dim_date', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.dim_date (
        date_key    INT          NOT NULL PRIMARY KEY,
        full_date   DATE         NOT NULL UNIQUE,
        week_start  DATE         NOT NULL,
        [month]     INT          NOT NULL,
        [quarter]   VARCHAR(10)  NOT NULL,
        [year]      INT          NOT NULL
    );
END
GO

-- 2. Chieu San pham (9 cot — 100% tu ProductVariants + Products + Subcategories + InventoryBalances)
IF OBJECT_ID(N'dbo.dim_sku', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.dim_sku (
        sku_key           INT            IDENTITY(1,1) NOT NULL PRIMARY KEY,
        sku_id            NVARCHAR(64)   NOT NULL UNIQUE,
        product_name      NVARCHAR(200)  NOT NULL DEFAULT N'',
        subcategory_name  NVARCHAR(128)  NOT NULL DEFAULT N'Chưa phân loại',
        unit_price        DECIMAL(18,2)  NOT NULL DEFAULT 0,
        unit_cost         DECIMAL(18,2)  NOT NULL DEFAULT 0,
        available_stock   DECIMAL(18,2)  NULL,
        reorder_point     DECIMAL(18,2)  NULL,
        safety_stock      DECIMAL(18,2)  NULL
    );
END
GO

-- 3. Chieu Cua hang / Kho (5 cot)
IF OBJECT_ID(N'dbo.dim_location', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.dim_location (
        location_key       INT            IDENTITY(1,1) NOT NULL PRIMARY KEY,
        location_id        NVARCHAR(64)   NOT NULL UNIQUE,
        location_name      NVARCHAR(128)  NOT NULL,
        total_stock_units  DECIMAL(18,2)  NOT NULL DEFAULT 0,
        inventory_value    DECIMAL(18,2)  NOT NULL DEFAULT 0
    );
END
GO

-- 4. Chieu Kenh ban hang (3 cot)
IF OBJECT_ID(N'dbo.dim_channel', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.dim_channel (
        channel_key   INT            IDENTITY(1,1) NOT NULL PRIMARY KEY,
        channel_id    NVARCHAR(64)   NOT NULL UNIQUE,
        channel_name  NVARCHAR(128)  NOT NULL
    );
END
GO

-- 5. Chieu Khuyen mai (4 cot)
IF OBJECT_ID(N'dbo.dim_promotion', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.dim_promotion (
        promotion_key   INT            IDENTITY(1,1) NOT NULL PRIMARY KEY,
        promotion_id    NVARCHAR(64)   NOT NULL UNIQUE,
        promotion_name  NVARCHAR(128)  NOT NULL,
        is_promoted     BIT            NOT NULL DEFAULT 0
    );
END
GO

-- 6. Bang Fact duy nhat: Ban hang sach theo ngay (12 cot)
IF OBJECT_ID(N'dbo.fact_sales', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.fact_sales (
        sales_fact_id    BIGINT         IDENTITY(1,1) NOT NULL PRIMARY KEY,
        date_key         INT            NOT NULL,
        sku_key          INT            NOT NULL,
        location_key     INT            NOT NULL,
        channel_key      INT            NOT NULL,
        promotion_key    INT            NOT NULL,
        gross_units      DECIMAL(18,2)  NOT NULL,
        revenue          DECIMAL(18,2)  NOT NULL DEFAULT 0,
        gross_profit     DECIMAL(18,2)  NOT NULL DEFAULT 0,
        discount_amount  DECIMAL(18,2)  NOT NULL DEFAULT 0,
        order_count      INT            NOT NULL DEFAULT 0,
        line_count       INT            NOT NULL DEFAULT 0,
        CONSTRAINT UQ_fact_sales_grain UNIQUE (date_key, sku_key, location_key, channel_key, promotion_key),
        CONSTRAINT FK_fact_sales_date      FOREIGN KEY (date_key)      REFERENCES dbo.dim_date(date_key),
        CONSTRAINT FK_fact_sales_sku       FOREIGN KEY (sku_key)       REFERENCES dbo.dim_sku(sku_key),
        CONSTRAINT FK_fact_sales_location  FOREIGN KEY (location_key)  REFERENCES dbo.dim_location(location_key),
        CONSTRAINT FK_fact_sales_channel   FOREIGN KEY (channel_key)   REFERENCES dbo.dim_channel(channel_key),
        CONSTRAINT FK_fact_sales_promotion FOREIGN KEY (promotion_key) REFERENCES dbo.dim_promotion(promotion_key)
    );

    CREATE NONCLUSTERED INDEX IX_fact_sales_date      ON dbo.fact_sales(date_key);
    CREATE NONCLUSTERED INDEX IX_fact_sales_sku       ON dbo.fact_sales(sku_key);
    CREATE NONCLUSTERED INDEX IX_fact_sales_location  ON dbo.fact_sales(location_key);
    CREATE NONCLUSTERED INDEX IX_fact_sales_channel   ON dbo.fact_sales(channel_key);
    CREATE NONCLUSTERED INDEX IX_fact_sales_promotion ON dbo.fact_sales(promotion_key);
END
GO

-- 7. View tong hop cho bao cao BI
CREATE OR ALTER VIEW dbo.vw_sales_olap AS
SELECT
    d.full_date,
    d.week_start,
    d.[month],
    d.[quarter],
    d.[year],
    s.sku_id,
    s.product_name,
    s.subcategory_name,
    l.location_name,
    c.channel_name,
    p.promotion_name,
    p.is_promoted,
    f.gross_units,
    f.revenue,
    f.gross_profit,
    f.discount_amount,
    f.order_count,
    f.line_count
FROM dbo.fact_sales f
JOIN dbo.dim_date d      ON f.date_key      = d.date_key
JOIN dbo.dim_sku s       ON f.sku_key       = s.sku_key
JOIN dbo.dim_location l  ON f.location_key  = l.location_key
JOIN dbo.dim_channel c   ON f.channel_key   = c.channel_key
JOIN dbo.dim_promotion p ON f.promotion_key = p.promotion_key;
GO
