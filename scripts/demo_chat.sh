#!/usr/bin/env bash
# 验收:两轮流式对话,第二轮须接住第一轮上下文
set -euo pipefail
BASE=http://localhost:8000
COOKIE_JAR=$(mktemp)
trap 'rm -f "$COOKIE_JAR"' EXIT
LOGIN=$(curl -fsS "$BASE/api/auth/login" -H 'Origin: http://localhost:8000' \
  -H 'Content-Type: application/json' \
  -d "{\"username\":\"${AUTH_CUSTOMER_USERNAME:?set AUTH_CUSTOMER_USERNAME}\",\"password\":\"${AUTH_CUSTOMER_PASSWORD:?set AUTH_CUSTOMER_PASSWORD}\"}" \
  -c "$COOKIE_JAR")
CSRF=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["csrf_token"])' <<<"$LOGIN")

echo "=== 第一轮:自报家门+提商品 ==="
curl -sN "$BASE/api/chat" -b "$COOKIE_JAR" -H 'Origin: http://localhost:8000' \
  -H "X-CSRF-Token: $CSRF" -H 'Content-Type: application/json' \
  -d '{"message":"我叫王小明,昨天买了你们的智能猫砂盆"}'
echo; echo "=== 第二轮:考上下文(我叫什么?买了什么?) ==="
curl -sN "$BASE/api/chat" -b "$COOKIE_JAR" -H 'Origin: http://localhost:8000' \
  -H "X-CSRF-Token: $CSRF" -H 'Content-Type: application/json' \
  -d '{"message":"还记得我叫什么、买了什么吗?"}'
echo
