-- Business schema for Corvane Logistics (spec §4). Idempotent: applied by `python -m biz.seed` after the
-- roles exist and before the data load. `region` on orders, order_lines, invoices and shipments is
-- denormalized from customers (the seed asserts it) so row-level security needs no joins.

CREATE SCHEMA IF NOT EXISTS biz;

CREATE TABLE IF NOT EXISTS biz.products (
    product_id     int PRIMARY KEY,
    name           text NOT NULL,
    category       text NOT NULL,
    unit_price_cad numeric(12, 2) NOT NULL
);

CREATE TABLE IF NOT EXISTS biz.customers (
    customer_id   int PRIMARY KEY,
    name          text NOT NULL,
    region        text NOT NULL CHECK (region IN ('NA', 'EMEA', 'APAC')),
    segment       text NOT NULL,
    account_owner text,
    notes         text
);

CREATE TABLE IF NOT EXISTS biz.orders (
    order_id    int PRIMARY KEY,
    customer_id int NOT NULL REFERENCES biz.customers (customer_id),
    region      text NOT NULL,
    order_date  date NOT NULL,
    status      text NOT NULL CHECK (status IN ('open', 'shipped', 'delivered', 'cancelled')),
    total_cad   numeric(14, 2) NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_customer ON biz.orders (customer_id);
CREATE INDEX IF NOT EXISTS orders_region ON biz.orders (region);

CREATE TABLE IF NOT EXISTS biz.order_lines (
    order_id       int NOT NULL REFERENCES biz.orders (order_id),
    line_no        int NOT NULL,
    region         text NOT NULL,
    product_id     int NOT NULL REFERENCES biz.products (product_id),
    qty            int NOT NULL,
    line_total_cad numeric(14, 2) NOT NULL,
    PRIMARY KEY (order_id, line_no)
);
CREATE INDEX IF NOT EXISTS order_lines_product ON biz.order_lines (product_id);

CREATE TABLE IF NOT EXISTS biz.invoices (
    invoice_id int PRIMARY KEY,
    order_id   int NOT NULL REFERENCES biz.orders (order_id),
    region     text NOT NULL,
    amount_cad numeric(14, 2) NOT NULL,
    status     text NOT NULL CHECK (status IN ('open', 'paid', 'overdue')),
    due_date   date NOT NULL
);
CREATE INDEX IF NOT EXISTS invoices_order ON biz.invoices (order_id);

CREATE TABLE IF NOT EXISTS biz.shipments (
    shipment_id  int PRIMARY KEY,
    order_id     int NOT NULL REFERENCES biz.orders (order_id),
    region       text NOT NULL,
    depot        text NOT NULL,
    carrier      text NOT NULL,
    shipped_at   timestamptz NOT NULL,
    delivered_at timestamptz
);
CREATE INDEX IF NOT EXISTS shipments_order ON biz.shipments (order_id);

CREATE TABLE IF NOT EXISTS biz.sales_targets (
    region     text NOT NULL,
    quarter    text NOT NULL,
    target_cad numeric(14, 2) NOT NULL,
    PRIMARY KEY (region, quarter)
);

CREATE TABLE IF NOT EXISTS biz.compensation (
    employee_id      text PRIMARY KEY,
    base_salary_cad  numeric(12, 2) NOT NULL,
    bonus_target_pct numeric(5, 2) NOT NULL
);

-- Row-level security over the role graph only (no ACL tables). Joining pg_roles keeps both functions safe
-- when a group role doesn't exist yet: pg_has_role(oid, ...) is only called for roles that exist.
CREATE OR REPLACE FUNCTION biz.my_regions() RETURNS text[]
LANGUAGE sql STABLE SET search_path = pg_catalog, pg_temp AS $$
    SELECT coalesce(array_agg(v.region ORDER BY v.region), '{}')
    FROM (VALUES ('NA', 'g_grp_sales_na'), ('EMEA', 'g_grp_sales_emea'), ('APAC', 'g_grp_sales_apac')) AS v (region, role)
    JOIN pg_roles r ON r.rolname = v.role
    WHERE pg_has_role(r.oid, 'USAGE')
$$;

CREATE OR REPLACE FUNCTION biz.full_access() RETURNS boolean
LANGUAGE sql STABLE SET search_path = pg_catalog, pg_temp AS $$
    SELECT EXISTS (
        SELECT 1 FROM pg_roles r
        WHERE r.rolname IN ('g_grp_finance', 'g_grp_leadership') AND pg_has_role(r.oid, 'USAGE')
    )
$$;

CREATE OR REPLACE FUNCTION biz.has_group_role(role_name text) RETURNS boolean
LANGUAGE sql STABLE SET search_path = pg_catalog, pg_temp AS $$
    SELECT EXISTS (SELECT 1 FROM pg_roles r WHERE r.rolname = role_name AND pg_has_role(r.oid, 'USAGE'))
$$;

ALTER TABLE biz.customers ENABLE ROW LEVEL SECURITY;
ALTER TABLE biz.customers FORCE ROW LEVEL SECURITY;
ALTER TABLE biz.orders ENABLE ROW LEVEL SECURITY;
ALTER TABLE biz.orders FORCE ROW LEVEL SECURITY;
ALTER TABLE biz.order_lines ENABLE ROW LEVEL SECURITY;
ALTER TABLE biz.order_lines FORCE ROW LEVEL SECURITY;
ALTER TABLE biz.invoices ENABLE ROW LEVEL SECURITY;
ALTER TABLE biz.invoices FORCE ROW LEVEL SECURITY;
ALTER TABLE biz.shipments ENABLE ROW LEVEL SECURITY;
ALTER TABLE biz.shipments FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS region_read ON biz.customers;
CREATE POLICY region_read ON biz.customers FOR SELECT
    USING ((SELECT biz.full_access()) OR region = ANY ((SELECT biz.my_regions())::text[]));
DROP POLICY IF EXISTS region_read ON biz.orders;
CREATE POLICY region_read ON biz.orders FOR SELECT
    USING ((SELECT biz.full_access()) OR region = ANY ((SELECT biz.my_regions())::text[]));
DROP POLICY IF EXISTS region_read ON biz.order_lines;
CREATE POLICY region_read ON biz.order_lines FOR SELECT
    USING ((SELECT biz.full_access()) OR region = ANY ((SELECT biz.my_regions())::text[]));
DROP POLICY IF EXISTS region_read ON biz.invoices;
CREATE POLICY region_read ON biz.invoices FOR SELECT
    USING ((SELECT biz.full_access()) OR region = ANY ((SELECT biz.my_regions())::text[]));
DROP POLICY IF EXISTS region_read ON biz.shipments;
CREATE POLICY region_read ON biz.shipments FOR SELECT
    USING ((SELECT biz.full_access()) OR (SELECT biz.has_group_role('g_grp_operations'))
           OR region = ANY ((SELECT biz.my_regions())::text[]));
