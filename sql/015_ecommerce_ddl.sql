-- =============================================================
-- · 电商交易数据真实化 · 建表 DDL
-- 新建表:products / inventory / orders / order_items /
--          logistics_events 八张表（含三张售前结构化筛选表）
-- 取代 app/tools 与 mcp_servers 内的 random mock,工具改走真实仓储查询
-- 与 核心 既有表无外键交叉,可独立回滚
-- 全库统一 ENGINE=InnoDB、CHARSET=utf8mb4
-- 建表顺序:先 products,再依赖它的 inventory/order_items;
--          orders 先于 order_items
-- =============================================================

-- 确保中文 ENUM 定义值/DEFAULT/COMMENT 按 utf8mb4 解析
SET NAMES utf8mb4;

-- 商品目录:商品号与订单号统一 VARCHAR(32),兼容历史字符串单号
CREATE TABLE products (
  product_id      VARCHAR(32)    NOT NULL                COMMENT '商品号',
  name            VARCHAR(128)   NOT NULL                COMMENT '商品名称',
  spec            VARCHAR(64)    NOT NULL                COMMENT '规格:标准装/家庭装/试用装',
  price           DECIMAL(10,2)  NOT NULL                COMMENT '销售单价',
  warranty_months INT            NOT NULL DEFAULT 0      COMMENT '保修月数,到期日=下单时间+保修月数',
  created_at      DATETIME       NOT NULL DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
  PRIMARY KEY (product_id),
  KEY idx_products_name (name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='商品目录';

-- 库存:独立成表,库存扣减走 SELECT ... FOR UPDATE 行锁
CREATE TABLE inventory (
  product_id VARCHAR(32) NOT NULL                COMMENT '商品号',
  stock      INT         NOT NULL DEFAULT 0      COMMENT '可用库存',
  updated_at DATETIME    NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (product_id),
  CONSTRAINT fk_inventory_product FOREIGN KEY (product_id) REFERENCES products (product_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='商品库存';

-- 售前筛选事实：类目、功能和数值规格必须以结构化数据保存，避免从展示文本猜测。
CREATE TABLE product_categories (
  product_id VARCHAR(32) NOT NULL,
  category VARCHAR(64) NOT NULL,
  PRIMARY KEY (product_id, category),
  KEY idx_product_categories_category (category, product_id),
  CONSTRAINT fk_product_categories_product FOREIGN KEY (product_id) REFERENCES products (product_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='商品类目关系';

CREATE TABLE product_features (
  product_id VARCHAR(32) NOT NULL,
  feature VARCHAR(64) NOT NULL,
  PRIMARY KEY (product_id, feature),
  KEY idx_product_features_feature (feature, product_id),
  CONSTRAINT fk_product_features_product FOREIGN KEY (product_id) REFERENCES products (product_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='商品功能关系';

CREATE TABLE product_numeric_specs (
  product_id VARCHAR(32) NOT NULL,
  spec_key VARCHAR(64) NOT NULL,
  value DECIMAL(12,3) NOT NULL,
  PRIMARY KEY (product_id, spec_key),
  KEY idx_product_numeric_specs_key_value (spec_key, value, product_id),
  CONSTRAINT fk_product_numeric_specs_product FOREIGN KEY (product_id) REFERENCES products (product_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='商品数值规格';

-- 订单主表:归属 user_id,替代 mock 的随机归属
CREATE TABLE orders (
  order_id     VARCHAR(32)   NOT NULL                COMMENT '订单号',
  user_id      VARCHAR(64)   NOT NULL                COMMENT '归属用户标识',
  status       ENUM('待付款','已付款','已发货','已签收') NOT NULL COMMENT '订单状态',
  total_amount DECIMAL(10,2) NOT NULL                COMMENT '订单总金额=明细 unit_price*quantity 之和',
  tracking_no  VARCHAR(32)   NULL                    COMMENT '物流单号,关联 logistics_events',
  created_at   DATETIME      NOT NULL                COMMENT '下单时间',
  updated_at   DATETIME      NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
  PRIMARY KEY (order_id),
  KEY idx_orders_user_id (user_id),
  KEY idx_orders_tracking_no (tracking_no)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='订单主表';

-- 订单明细:一行一个商品,保留商品名与单价快照
CREATE TABLE order_items (
  id                    BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '明细主键',
  order_id              VARCHAR(32)    NOT NULL                COMMENT '所属订单',
  product_id            VARCHAR(32)    NOT NULL                COMMENT '商品号',
  product_name_snapshot VARCHAR(128)   NOT NULL                COMMENT '下单时商品名快照',
  unit_price            DECIMAL(10,2)  NOT NULL                COMMENT '下单时单价快照',
  quantity              INT            NOT NULL                COMMENT '购买数量',
  PRIMARY KEY (id),
  KEY idx_order_items_order_id (order_id),
  KEY idx_order_items_product_id (product_id),
  CONSTRAINT fk_order_items_order   FOREIGN KEY (order_id)   REFERENCES orders (order_id),
  CONSTRAINT fk_order_items_product FOREIGN KEY (product_id) REFERENCES products (product_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='订单商品明细';

-- 物流事件流水:按 tracking_no+seq 排序还原轨迹;内部枚举码由客户端翻译
CREATE TABLE logistics_events (
  id          BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '事件主键',
  tracking_no VARCHAR(32)    NOT NULL                COMMENT '物流单号',
  seq         INT            NOT NULL                COMMENT '事件顺序,从1开始',
  status_code ENUM('PICKED_UP','IN_TRANSIT','DELIVERING','DELIVERED') NOT NULL COMMENT '内部物流状态码',
  city        VARCHAR(64)    NOT NULL                COMMENT '事件城市',
  event_desc  VARCHAR(255)   NOT NULL                COMMENT '轨迹描述',
  event_time  DATETIME       NOT NULL                COMMENT '事件时间',
  PRIMARY KEY (id),
  UNIQUE KEY uk_logistics_tracking_seq (tracking_no, seq),
  KEY idx_logistics_tracking_no (tracking_no)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='物流事件流水';
