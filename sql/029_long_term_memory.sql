-- 跨会话长期记忆：多租户在线客户画像（MySQL）+ 情节记忆台账（MySQL + Milvus）
-- 权威事实红线：订单状态、退款进度、实时价格、库存等动态业务数据严禁写入此表。

ALTER TABLE conversations
    ADD COLUMN ltm_extracted_upto_msg_id BIGINT NULL COMMENT '长期记忆增量抽取水位线';

CREATE TABLE IF NOT EXISTS user_memory_profiles (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL,
    category ENUM('shopping_preference', 'device_context', 'service_preference', 'constraint') NOT NULL,
    memory_key VARCHAR(64) NOT NULL,
    memory_value VARCHAR(512) NOT NULL,
    confidence DECIMAL(4, 3) NOT NULL DEFAULT 0.800,
    status ENUM('active', 'superseded', 'invalidated') NOT NULL DEFAULT 'active',
    superseded_by BIGINT NULL,
    source_conversation_id BIGINT NULL,
    content_hash VARCHAR(64) NOT NULL,
    version INT NOT NULL DEFAULT 1,
    expires_at DATETIME NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_ump_user_status_updated (user_id, status, updated_at),
    INDEX idx_ump_user_cat_key_status (user_id, category, memory_key, status),
    UNIQUE KEY uk_ump_user_hash (user_id, content_hash),
    CONSTRAINT fk_ump_user FOREIGN KEY (user_id) REFERENCES users(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS user_memory_episodes (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL,
    conversation_id BIGINT NOT NULL,
    episode_type ENUM('aftersales', 'complaint', 'presales', 'preference_event') NOT NULL,
    summary VARCHAR(1024) NOT NULL,
    content_hash VARCHAR(64) NOT NULL,
    status ENUM('active', 'invalidated') NOT NULL DEFAULT 'active',
    vectorized ENUM('pending', 'done', 'failed') NOT NULL DEFAULT 'pending',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_ume_user_status_created (user_id, status, created_at),
    INDEX idx_ume_vectorized (vectorized),
    UNIQUE KEY uk_ume_user_hash (user_id, content_hash),
    CONSTRAINT fk_ume_user FOREIGN KEY (user_id) REFERENCES users(id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
