-- Authentication principals are created before the later conversation seed.
CREATE TABLE users (
  id            VARCHAR(64) NOT NULL,
  username      VARCHAR(64) NOT NULL,
  password_hash VARCHAR(255) NOT NULL,
  role          ENUM('customer','admin') NOT NULL,
  is_active     BOOLEAN NOT NULL DEFAULT TRUE,
  created_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  UNIQUE KEY uk_users_username (username)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='Application users';

-- Offline knowledge-mining fixtures are not login accounts.
INSERT INTO users (id, username, password_hash, role, is_active) VALUES
  ('seed-u1', 'seed-u1-disabled', '!disabled-seed-user!', 'customer', FALSE),
  ('seed-u2', 'seed-u2-disabled', '!disabled-seed-user!', 'customer', FALSE);
