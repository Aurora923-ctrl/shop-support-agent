-- 售前 Text-to-SQL 视图和最小权限授权（MySQL 8.0/8.4）。
--
-- 运行前由部署管理员通过秘密管理器创建两个账户，并以同一 host 部分配置：
--   mewhelp_presales_definer：视图 definer，只授予下方列级 SELECT。
--   mewhelp_presales：应用查询账号，只授予四个视图的 SELECT。
-- 两个账户的密码不进入仓库；应用 DSN 使用 PRESALES_DATABASE_URL，
-- Docker Compose 使用 PRESALES_DB_PASSWORD。执行本文件的管理员凭据不得进入应用。

GRANT SELECT (product_id, name, spec, price, warranty_months, is_custom,
              is_fresh, no_no_reason_return, policy_attributes_verified)
  ON mewhelp.products TO 'mewhelp_presales_definer'@'%';
GRANT SELECT (product_id, stock)
  ON mewhelp.inventory TO 'mewhelp_presales_definer'@'%';
GRANT SELECT (product_id, category)
  ON mewhelp.product_categories TO 'mewhelp_presales_definer'@'%';
GRANT SELECT (product_id, feature)
  ON mewhelp.product_features TO 'mewhelp_presales_definer'@'%';
GRANT SELECT (product_id, spec_key, value)
  ON mewhelp.product_numeric_specs TO 'mewhelp_presales_definer'@'%';

CREATE OR REPLACE ALGORITHM=MERGE
  DEFINER='mewhelp_presales_definer'@'%'
  SQL SECURITY DEFINER VIEW mewhelp.v_presales_products AS
SELECT p.product_id, p.name, p.spec, p.price, i.stock,
       p.warranty_months, p.is_custom, p.is_fresh,
       CASE WHEN p.policy_attributes_verified = TRUE
            THEN p.no_no_reason_return ELSE NULL END AS excludes_no_reason_return
FROM mewhelp.products AS p
JOIN mewhelp.inventory AS i ON i.product_id = p.product_id
WHERE i.stock > 0;

CREATE OR REPLACE ALGORITHM=MERGE
  DEFINER='mewhelp_presales_definer'@'%'
  SQL SECURITY DEFINER VIEW mewhelp.v_presales_categories AS
SELECT c.product_id, c.category
FROM mewhelp.product_categories AS c
JOIN mewhelp.products AS p ON p.product_id = c.product_id
JOIN mewhelp.inventory AS i ON i.product_id = c.product_id
WHERE i.stock > 0;

CREATE OR REPLACE ALGORITHM=MERGE
  DEFINER='mewhelp_presales_definer'@'%'
  SQL SECURITY DEFINER VIEW mewhelp.v_presales_features AS
SELECT f.product_id, f.feature
FROM mewhelp.product_features AS f
JOIN mewhelp.products AS p ON p.product_id = f.product_id
JOIN mewhelp.inventory AS i ON i.product_id = f.product_id
WHERE i.stock > 0;

CREATE OR REPLACE ALGORITHM=MERGE
  DEFINER='mewhelp_presales_definer'@'%'
  SQL SECURITY DEFINER VIEW mewhelp.v_presales_numeric_specs AS
SELECT n.product_id, n.spec_key, n.value
FROM mewhelp.product_numeric_specs AS n
JOIN mewhelp.products AS p ON p.product_id = n.product_id
JOIN mewhelp.inventory AS i ON i.product_id = n.product_id
WHERE i.stock > 0;

GRANT SELECT ON mewhelp.v_presales_products
  TO 'mewhelp_presales'@'%';
GRANT SELECT ON mewhelp.v_presales_categories
  TO 'mewhelp_presales'@'%';
GRANT SELECT ON mewhelp.v_presales_features
  TO 'mewhelp_presales'@'%';
GRANT SELECT ON mewhelp.v_presales_numeric_specs
  TO 'mewhelp_presales'@'%';

-- After deployment, verify with SHOW GRANTS FOR both accounts. The query account
-- must have no base-table, schema-wide, FILE, PROCESS, CREATE, or admin grants.
