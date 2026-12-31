-- =============================================================
-- · 售前导购 · 意向单（购物车草稿）建表 DDL
-- 新增 cart_drafts / cart_items；不创建订单、不扣库存、不接支付
-- 与 orders/refund 无写入交叉，可独立回滚
-- 全库统一 ENGINE=InnoDB、CHARSET=utf8mb4
-- =============================================================

-- 确保中文 ENUM 定义值/DEFAULT/COMMENT 按 utf8mb4 解析
SET NAMES utf8mb4;

-- 意向单主表：一个用户同一时刻只有一个活跃 draft
CREATE TABLE cart_drafts (
  cart_id         BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '意向单主键',
  cart_no         VARCHAR(32)    NOT NULL                COMMENT '意向单号(业务编号)',
  user_id         VARCHAR(64)    NOT NULL                COMMENT '归属用户',
  conversation_id BIGINT UNSIGNED NOT NULL                COMMENT '来源会话',
  status          ENUM('draft','confirmed','abandoned') NOT NULL DEFAULT 'draft' COMMENT '意向单状态',
  idempotency_key VARCHAR(128)   NOT NULL                COMMENT '幂等键',
  total_amount    DECIMAL(10,2)  NOT NULL DEFAULT 0.00   COMMENT '意向金额合计(快照)',
  created_at      DATETIME       NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  updated_at      DATETIME       NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (cart_id),
  UNIQUE KEY uk_cart_no (cart_no),
  UNIQUE KEY uk_cart_idempotency (idempotency_key),
  KEY idx_cart_drafts_user (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='售前意向单主表';

-- 意向单明细：保留商品名/单价快照，同一草稿内按 product_id 合并数量
CREATE TABLE cart_items (
  id                    BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '明细主键',
  cart_id               BIGINT UNSIGNED NOT NULL                COMMENT '所属意向单',
  product_id            VARCHAR(32)    NOT NULL                COMMENT '商品号',
  product_name_snapshot VARCHAR(128)   NOT NULL                COMMENT '商品名快照',
  unit_price            DECIMAL(10,2)  NOT NULL                COMMENT '单价快照',
  quantity              INT            NOT NULL DEFAULT 1      COMMENT '数量',
  PRIMARY KEY (id),
  KEY idx_cart_items_cart (cart_id),
  CONSTRAINT fk_cart_items_cart    FOREIGN KEY (cart_id)    REFERENCES cart_drafts (cart_id),
  CONSTRAINT fk_cart_items_product FOREIGN KEY (product_id) REFERENCES products (product_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='售前意向单明细';
