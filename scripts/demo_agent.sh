#!/usr/bin/env bash
# 在线演示:需有演示账号、电商种子数据、已构建的知识库和运行中的 app。
set -euo pipefail
BASE=http://localhost:8000
COOKIE_JAR=$(mktemp)
trap 'rm -f "$COOKIE_JAR"' EXIT
LOGIN=$(curl -fsS "$BASE/api/auth/login" -H 'Origin: http://localhost:8000' \
  -H 'Content-Type: application/json' \
  -d "{\"username\":\"${AUTH_CUSTOMER_USERNAME:?set AUTH_CUSTOMER_USERNAME}\",\"password\":\"${AUTH_CUSTOMER_PASSWORD:?set AUTH_CUSTOMER_PASSWORD}\"}" \
  -c "$COOKIE_JAR")
CSRF=$(python3 -c 'import json,sys; print(json.load(sys.stdin)["csrf_token"])' <<<"$LOGIN")

echo "== 验收1:订单物流(应选中 query_logistics 并按返回结果回答)=="
curl -s "$BASE/api/agent" -b "$COOKIE_JAR" -H 'Origin: http://localhost:8000' \
  -H "X-CSRF-Token: $CSRF" -H 'Content-Type: application/json' \
  -d '{"message":"订单 1001 的物流到哪了"}' | python3 -m json.tool

echo ""
echo "== 验收2:退货政策(query_faq 命中)=="
curl -s "$BASE/api/agent" -b "$COOKIE_JAR" -H 'Origin: http://localhost:8000' \
  -H "X-CSRF-Token: $CSRF" -H 'Content-Type: application/json' \
  -d '{"message":"退货政策是什么"}' | python3 -m json.tool

echo ""
echo "== 验收3:邮费是多少(知识库语义检索应命中运费知识)=="
curl -s "$BASE/api/agent" -b "$COOKIE_JAR" -H 'Origin: http://localhost:8000' \
  -H "X-CSRF-Token: $CSRF" -H 'Content-Type: application/json' \
  -d '{"message":"邮费是多少"}' | python3 -m json.tool
