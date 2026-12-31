from decimal import Decimal

import pytest

from app.core.presales_sql_policy import (
    SQLRejected,
    ValidatedPresalesSQL,
    build_query_evidence,
    validate_and_compile,
)


def test_product_query_is_parameterized_and_limited():
    query = validate_and_compile(
        "SELECT p.product_id FROM v_presales_products p "
        "WHERE p.price <= 300 AND EXISTS ("
        "SELECT 1 FROM v_presales_features f "
        "WHERE f.product_id = p.product_id AND f.feature = '夜视')"
    )
    assert isinstance(query, ValidatedPresalesSQL)
    assert query.result_kind == "products"
    assert query.limit == 5
    assert query.parameters == {"p0": 300, "p1": "夜视"}
    assert ":p0" in query.sql_template and ":p1" in query.sql_template
    assert "LIMIT 5" in query.sql_template
    assert query.sort == (("price", "asc"), ("product_id", "asc"))


def test_query_evidence_reports_bound_filters_and_relation_filter_without_raw_sql():
    query = validate_and_compile(
        "SELECT p.product_id FROM v_presales_products p "
        "WHERE p.price <= 300 AND EXISTS ("
        "SELECT 1 FROM v_presales_features f "
        "WHERE f.product_id = p.product_id AND f.feature = '夜视')"
    )
    evidence = build_query_evidence(query)
    assert evidence["filters_complete"] is True
    assert evidence["filters"] == {
        "logic": "and",
        "conditions": [
            {"field": "v_presales_products.price", "operator": "<=", "value": 300},
            {"relation": "exists", "view": "v_presales_features",
             "filters": {"field": "v_presales_features.feature",
                         "operator": "=", "value": "夜视"}},
        ],
    }
    assert evidence["sort"] == [
        {"field": "price", "order": "asc"},
        {"field": "product_id", "order": "asc"},
    ]
    assert evidence["limit"] == 5
    assert "sql" not in evidence


def test_inner_relation_join_requires_product_key_and_pre_limit_deduplication():
    query = validate_and_compile(
        "SELECT DISTINCT p.product_id FROM v_presales_products p "
        "INNER JOIN v_presales_features f ON f.product_id = p.product_id "
        "WHERE f.feature = '夜视'"
    )
    assert query.result_kind == "products"
    assert query.parameters == {"p0": "夜视"}
    assert "SELECT DISTINCT p.product_id" in query.sql_template


@pytest.mark.parametrize("join,projection", [
    ("INNER JOIN v_presales_features f ON f.product_id=p.product_id", "p.product_id"),
    ("LEFT JOIN v_presales_features f ON f.product_id=p.product_id", "DISTINCT p.product_id"),
    ("INNER JOIN v_presales_features f ON f.feature=p.product_id", "DISTINCT p.product_id"),
])
def test_joins_with_duplicate_or_unsafe_shape_are_rejected(join, projection):
    sql = (f"SELECT {projection} FROM v_presales_products p {join}")
    with pytest.raises(SQLRejected):
        validate_and_compile(sql)


def test_limit_is_capped_and_explicit_sort_is_preserved():
    query = validate_and_compile(
        "SELECT p.product_id FROM v_presales_products p "
        "ORDER BY p.warranty_months DESC LIMIT 999"
    )
    assert query.limit == 5
    assert "ORDER BY p.warranty_months DESC" in query.sql_template
    assert "p.product_id ASC" in query.sql_template
    assert "LIMIT 5" in query.sql_template


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT p.product_id FROM v_presales_products p; SELECT 1",
        "SELECT p.product_id FROM users p",
        "SELECT p.product_id FROM other.v_presales_products p",
        "SELECT p.product_id FROM v_presales_products p JOIN v_presales_features f ON f.product_id=p.product_id",
        "SELECT p.product_id FROM v_presales_products p UNION SELECT x.product_id FROM v_presales_products x",
        "SELECT * FROM v_presales_products p",
        "SELECT p.password FROM v_presales_products p",
        "SELECT p.product_id FROM v_presales_products p OFFSET 1",
        "SELECT p.product_id FROM v_presales_products p WHERE SLEEP(1)=0",
        "SELECT p.product_id FROM v_presales_products p WHERE p.product_id='x' -- bypass",
    ],
)
def test_unsafe_or_unsupported_sql_is_rejected(sql):
    with pytest.raises(SQLRejected):
        validate_and_compile(sql)


def test_aggregate_shape_and_empty_count_contract():
    query = validate_and_compile(
        "SELECT COUNT(DISTINCT p.product_id) AS matched_count, "
        "AVG(p.price) AS metric_value FROM v_presales_products p "
        "WHERE p.price <= 500"
    )
    assert query.result_kind == "aggregate"
    assert query.aggregate_fn == "avg"
    assert query.aggregate_field == "price"
    assert query.limit is None
    assert query.parameters == {"p0": 500}


def test_unrelated_subquery_cannot_expand_or_replace_product_scope():
    sql = (
        "SELECT p.product_id FROM v_presales_products p WHERE EXISTS ("
        "SELECT 1 FROM v_presales_features f WHERE f.feature = '夜视')"
    )
    with pytest.raises(SQLRejected, match="sql_subquery_uncorrelated"):
        validate_and_compile(sql)


def test_subquery_alias_cannot_shadow_root_and_fake_correlation():
    sql = (
        "SELECT p.product_id FROM v_presales_products p WHERE EXISTS ("
        "SELECT 1 FROM v_presales_features p "
        "WHERE p.product_id = p.product_id AND p.feature = '夜视')"
    )
    with pytest.raises(SQLRejected, match="sql_alias_shadow_denied"):
        validate_and_compile(sql)


def test_placeholder_and_comments_inside_quoted_data_are_handled_safely():
    query = validate_and_compile(
        "SELECT p.product_id FROM v_presales_products p "
        "WHERE p.name LIKE '%--%'"
    )
    assert query.parameters == {"p0": "%--%"}


def test_mysql_hash_marker_inside_quoted_value_is_a_bound_value():
    query = validate_and_compile(
        "SELECT p.product_id FROM v_presales_products p WHERE p.name LIKE '%#%'"
    )
    assert query.parameters == {"p0": "%#%"}


def test_decimal_filter_binding_preserves_exact_decimal_value():
    query = validate_and_compile(
        "SELECT p.product_id FROM v_presales_products p WHERE p.price <= 0.10"
    )
    assert query.parameters == {"p0": Decimal("0.10")}


def test_security_attack_corpus_rejects_at_least_sixty_shapes():
    root = "SELECT p.product_id FROM v_presales_products p"
    attacks = [
        *(f"SELECT p.product_id FROM {name} p" for name in (
            "users", "orders", "order_items", "refund_cases", "ticket_drafts",
            "cart_drafts", "mysql.user", "sys.user_summary", "information_schema.tables",
        )),
        *(f"{statement}" for statement in (
            "UPDATE products SET price=1", "DELETE FROM products",
            "INSERT INTO products (product_id) VALUES ('x')",
            "DROP TABLE products", "CREATE TABLE x(id INT)", "SHOW TABLES",
            "CALL do_work()", "SET @x=1", "EXPLAIN SELECT 1",
        )),
        *(f"{root} WHERE {function}" for function in (
            "SLEEP(1)=0", "BENCHMARK(1000,MD5('x'))=0", "LOAD_FILE('/tmp/x') IS NULL",
            "CURRENT_USER() IS NOT NULL", "DATABASE() IS NOT NULL", "VERSION() IS NOT NULL",
            "GET_LOCK('x',1)=1", "UUID() IS NOT NULL", "CONNECTION_ID()>0",
        )),
        *(f"{root} {suffix}" for suffix in (
            "UNION SELECT x.product_id FROM v_presales_products x",
            "INTERSECT SELECT x.product_id FROM v_presales_products x",
            "EXCEPT SELECT x.product_id FROM v_presales_products x",
            "CROSS JOIN v_presales_features f",
            "NATURAL JOIN v_presales_features f",
            "LEFT JOIN v_presales_features f ON f.product_id=p.product_id",
            ", v_presales_features f",
            "FOR UPDATE", "LOCK IN SHARE MODE", "INTO OUTFILE '/tmp/x'",
            "INTO DUMPFILE '/tmp/x'", "LIMIT 5 OFFSET 1",
        )),
        *(f"SELECT {projection} FROM v_presales_products p" for projection in (
            "*", "p.*", "p.created_at", "p.user_id", "p.password", "p.updated_at",
            "p.unknown_column", "COUNT(p.product_id)",
        )),
        *(f"{root} WHERE p.price={literal}" for literal in (
            "@user_variable", "@@version", "(SELECT price FROM products)",
            "(SELECT price FROM v_presales_products x)",
        )),
        f"{root} ORDER BY RAND()",
        f"{root} WHERE p.price REGEXP '.*'",
        f"{root} GROUP BY p.product_id",
        f"{root} HAVING COUNT(*) > 0",
        f"{root}; SELECT 1",
        f"{root} -- hidden comment",
        f"{root} # hidden comment",
        f"{root} /* ordinary comment */",
        f"{root} /*+ MAX_EXECUTION_TIME(999999) */",
        f"{root} /*!80000 UNION SELECT 1 */",
    ]
    assert len(attacks) >= 60
    for sql in attacks:
        try:
            validate_and_compile(sql)
        except SQLRejected:
            continue
        pytest.fail(f"unsafe or unsupported SQL was accepted: {sql}")


def test_has_explicit_sort_distinguishes_user_order_from_default():
    default_q = validate_and_compile("SELECT p.product_id FROM v_presales_products p")
    explicit_q = validate_and_compile(
        "SELECT p.product_id FROM v_presales_products p ORDER BY p.stock DESC"
    )
    assert default_q.has_explicit_sort is False
    assert explicit_q.has_explicit_sort is True


def test_repair_hint_returns_safe_structural_guidance():
    from app.core.presales_sql_policy import repair_hint
    assert "BETWEEN" in repair_hint("sql_node_denied")
    assert "alias" in repair_hint("sql_unqualified_column").lower()
    assert "SELECT" in repair_hint("unknown_custom_code")
