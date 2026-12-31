"""Text-to-SQL policy for the narrowly scoped presales catalog.

Generated SQL is an untrusted proposal. Only this module can create the frozen
ValidatedPresalesSQL object accepted by the dedicated repository.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import hashlib
import hmac
import json
import secrets
from types import MappingProxyType
from typing import Mapping

import sqlglot
from sqlglot import exp
from sqlglot import Tokenizer
from sqlglot.tokens import TokenType

from app.config import settings

TABLE_COLUMNS = {
    "v_presales_products": frozenset({
        "product_id", "name", "spec", "price", "stock", "warranty_months",
        "is_custom", "is_fresh", "excludes_no_reason_return",
    }),
    "v_presales_categories": frozenset({"product_id", "category"}),
    "v_presales_features": frozenset({"product_id", "feature"}),
    "v_presales_numeric_specs": frozenset({"product_id", "spec_key", "value"}),
}
PRODUCT_ALIAS = "v_presales_products"
_VALIDATION_KEY = secrets.token_bytes(32)


def _capability_signature(*, sql_template: str, parameters: Mapping[str, object],
                          result_kind: str, aggregate_fn: str | None,
                          aggregate_field: str | None,
                          sort: tuple[tuple[str, str], ...],
                          has_explicit_sort: bool, limit: int | None,
                          sql_fingerprint: str, schema_version: str,
                          policy_version: str) -> bytes:
    material = json.dumps(
        [sql_template, dict(parameters), result_kind, aggregate_fn,
         aggregate_field, sort, has_explicit_sort, limit, sql_fingerprint,
         schema_version, policy_version], ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), default=str,
    ).encode("utf-8")
    return hmac.new(_VALIDATION_KEY, material, hashlib.sha256).digest()
_ALLOWED_EXPRESSION_TYPES = (
    exp.Select, exp.Column, exp.Table, exp.TableAlias, exp.Identifier, exp.From, exp.Join,
    exp.Where, exp.Order, exp.Ordered, exp.Limit, exp.Alias, exp.Distinct,
    exp.And, exp.Or, exp.Not, exp.Paren, exp.EQ, exp.NEQ, exp.GT, exp.GTE,
    exp.LT, exp.LTE, exp.Like, exp.ILike, exp.In, exp.Exists, exp.Subquery,
    exp.Is, exp.Null, exp.Boolean, exp.Literal, exp.Placeholder, exp.Count,
    exp.Avg, exp.Min, exp.Max, exp.Star,
)
_AGGREGATES = {"COUNT": "count", "AVG": "avg", "MIN": "min", "MAX": "max"}
_AGGREGATE_FIELDS = {"price", "warranty_months", "stock"}


class SQLRejected(ValueError):
    """A candidate SQL string failed a policy check."""


_REPAIR_HINTS: dict[str, str] = {
    "empty_sql": "Output a single MySQL SELECT statement without empty text.",
    "sql_format_invalid": "Output raw SQL only without invalid Markdown formatting or extra prose.",
    "sql_comment_denied": "Remove all SQL comments (--, #, /* ... */) and optimizer hints.",
    "sql_parse_error": "Fix the MySQL syntax error and output exactly one valid SELECT statement.",
    "sql_statement_denied": "Output exactly one SELECT statement; DDL/DML/multiple statements are forbidden.",
    "sql_node_denied": "Remove unsupported syntax (e.g. BETWEEN, CASE, UNION, window functions, or disallowed functions). Express ranges as col >= a AND col <= b.",
    "sql_complexity_exceeded": "Simplify the query: reduce nested subqueries, JOINs, or expression count.",
    "sql_object_denied": "Only query the four allowed views: v_presales_products, v_presales_categories, v_presales_features, v_presales_numeric_specs.",
    "sql_from_shape_denied": "Use v_presales_products as the FROM table with an explicit alias (e.g. FROM v_presales_products p).",
    "sql_alias_required": "Provide an explicit table alias for every table/view in FROM and EXISTS.",
    "sql_unqualified_column": "Qualify every column with its table alias (e.g. p.product_id, p.price).",
    "sql_column_denied": "Use only the allowed columns defined on the four presales views.",
    "sql_join_denied": "Do not JOIN relation views unnecessarily; prefer correlated EXISTS / NOT EXISTS on product_id.",
    "sql_join_requires_distinct": "Use correlated EXISTS instead of JOIN, or use SELECT DISTINCT p.product_id.",
    "sql_join_aggregate_denied": "Do not JOIN relation tables in AVG/aggregate queries; use correlated EXISTS in WHERE.",
    "sql_subquery_object_denied": "Subqueries may only query v_presales_categories, v_presales_features, or v_presales_numeric_specs.",
    "sql_subquery_uncorrelated": "Correlate every EXISTS/NOT EXISTS subquery to the outer product via product_id = p.product_id.",
    "sql_alias_shadow_denied": "Use a distinct alias in each subquery (e.g. f, c, n) instead of reusing the outer alias p.",
    "sql_root_anchor_denied": "The root FROM table must be v_presales_products.",
    "sql_root_shape_denied": "Use a single flat SELECT without CTEs (WITH), GROUP BY, HAVING, or UNION.",
    "sql_shape_denied": "Remove WITH, GROUP BY, or HAVING clauses.",
    "sql_offset_denied": "Remove OFFSET; pagination is not supported.",
    "sql_projection_denied": "For a list query, select only p.product_id (SELECT p.product_id ...). For statistics, select matched_count and metric_value.",
    "sql_aggregate_shape_denied": "For statistics, use exact projection: SELECT COUNT(DISTINCT p.product_id) AS matched_count, <COUNT(DISTINCT p.product_id)|AVG|MIN|MAX>(p.<field>) AS metric_value FROM v_presales_products p WHERE ... without ORDER BY or LIMIT.",
    "sql_aggregate_field_denied": "Aggregate metric_value only supports price, warranty_months, or stock (or COUNT(DISTINCT p.product_id)).",
    "sql_sort_denied": "ORDER BY may only reference columns of v_presales_products (e.g. p.price, p.stock, p.warranty_months).",
    "sql_limit_invalid": "LIMIT must be a positive integer.",
}


_NON_REPAIRABLE_CODES = frozenset({
    "sql_statement_denied",
    "sql_comment_denied",
    "sql_object_denied",
    "sql_subquery_object_denied",
})


def is_repairable(reason_code: str) -> bool:
    """Only structural/syntax mistakes are eligible for single-shot repair; security denials fail closed."""
    return reason_code not in _NON_REPAIRABLE_CODES


def repair_hint(reason_code: str) -> str:
    """Return a safe, structural correction hint for a policy rejection code."""
    return _REPAIR_HINTS.get(
        reason_code,
        "Rewrite the query as a single read-only MySQL SELECT over v_presales_products following all schema and shape rules.",
    )


@dataclass(frozen=True, slots=True)
class ValidatedPresalesSQL:
    """Immutable executor capability; arbitrary SQL strings cannot be executed."""

    sql_template: str
    parameters: Mapping[str, object]
    result_kind: str
    aggregate_fn: str | None
    aggregate_field: str | None
    sort: tuple[tuple[str, str], ...]
    limit: int | None
    sql_fingerprint: str
    schema_version: str
    policy_version: str
    has_explicit_sort: bool = False
    _validation_seal: bytes = field(default=b"", repr=False, compare=False)

    def __post_init__(self) -> None:
        expected = _capability_signature(
            sql_template=self.sql_template, parameters=self.parameters,
            result_kind=self.result_kind, aggregate_fn=self.aggregate_fn,
            aggregate_field=self.aggregate_field, sort=self.sort,
            has_explicit_sort=self.has_explicit_sort,
            limit=self.limit, sql_fingerprint=self.sql_fingerprint,
            schema_version=self.schema_version,
            policy_version=self.policy_version,
        )
        if not hmac.compare_digest(self._validation_seal, expected):
            raise TypeError("ValidatedPresalesSQL must be issued by the SQL policy validator")
        object.__setattr__(self, "parameters", MappingProxyType(dict(self.parameters)))


def is_validated_capability(value: object) -> bool:
    if not isinstance(value, ValidatedPresalesSQL):
        return False
    expected = _capability_signature(
        sql_template=value.sql_template, parameters=value.parameters,
        result_kind=value.result_kind, aggregate_fn=value.aggregate_fn,
        aggregate_field=value.aggregate_field, sort=value.sort,
        has_explicit_sort=value.has_explicit_sort,
        limit=value.limit, sql_fingerprint=value.sql_fingerprint,
        schema_version=value.schema_version, policy_version=value.policy_version,
    )
    try:
        return hmac.compare_digest(value._validation_seal, expected)
    except TypeError:
        return False


def _fail(message: str) -> None:
    raise SQLRejected(message)


def _sql_text(raw_sql: str) -> str:
    if not isinstance(raw_sql, str) or not raw_sql.strip():
        _fail("empty_sql")
    value = raw_sql.strip()
    if len(value) > settings.presales_sql_max_chars:
        _fail("sql_too_long")
    if value.startswith("```") and value.endswith("```"):
        lines = value.splitlines()
        if len(lines) < 3 or lines[0].strip().lower() not in {"```", "```sql", "```mysql"}:
            _fail("sql_format_invalid")
        value = "\n".join(lines[1:-1]).strip()
    # The tokenizer keeps comments on the preceding token, while leaving comment-
    # looking text inside quoted string literals untouched.
    tokens = Tokenizer(dialect="mysql").tokenize(value)
    if any(token.comments or token.token_type == TokenType.HASH for token in tokens):
        _fail("sql_comment_denied")
    return value


def _selects(root: exp.Expression) -> list[exp.Select]:
    selects = [node for node in root.walk() if isinstance(node, exp.Select)]
    if not selects or any(not isinstance(node, _ALLOWED_EXPRESSION_TYPES) for node in root.walk()):
        _fail("sql_node_denied")
    if len(selects) > settings.presales_sql_max_selects:
        _fail("sql_complexity_exceeded")
    return selects


def _scope_tables(select: exp.Select) -> dict[str, str]:
    from_clause = select.args.get("from_")
    table = from_clause.this if from_clause is not None else None
    if not isinstance(table, exp.Table):
        _fail("sql_from_shape_denied")

    def add_table(candidate: exp.Expression) -> tuple[str, str]:
        if (not isinstance(candidate, exp.Table) or candidate.db or candidate.catalog
                or candidate.name not in TABLE_COLUMNS):
            _fail("sql_object_denied")
        alias = candidate.alias_or_name
        if not alias:
            _fail("sql_alias_required")
        return alias.casefold(), candidate.name

    root_alias, root_view = add_table(table)
    scope = {root_alias: root_view}
    for join in select.args.get("joins") or []:
        if (join.args.get("side") or join.args.get("method")
                or (join.args.get("kind") or "").upper() not in {"", "INNER"}):
            _fail("sql_join_denied")
        join_alias, join_view = add_table(join.this)
        if join_alias in scope or join_view == PRODUCT_ALIAS:
            _fail("sql_join_denied")
        on = join.args.get("on")
        if not isinstance(on, exp.EQ):
            _fail("sql_join_denied")
        left, right = on.this, on.expression
        if not isinstance(left, exp.Column) or not isinstance(right, exp.Column):
            _fail("sql_join_denied")
        references = {
            (left.table.casefold(), left.name.casefold()),
            (right.table.casefold(), right.name.casefold()),
        }
        if references != {(root_alias, "product_id"), (join_alias, "product_id")}:
            _fail("sql_join_denied")
        scope[join_alias] = join_view
    return scope


def _parent_select(select: exp.Select) -> exp.Select | None:
    parent = select.parent
    while parent is not None:
        if isinstance(parent, exp.Select):
            return parent
        parent = parent.parent
    return None


def _validate_columns(selects: list[exp.Select], scopes: dict[int, dict[str, str]]) -> None:
    for select in selects:
        allowed_local = scopes[id(select)]
        for column in (node for node in select.walk() if isinstance(node, exp.Column)):
            owner = column.find_ancestor(exp.Select)
            # `select.walk()` includes nested SELECT descendants; each column is
            # checked once against the SELECT that lexically owns it.
            if owner is not select:
                continue
            if not column.table:
                _fail("sql_unqualified_column")
            alias = column.table.casefold()
            scope = select
            resolved_table = None
            while scope is not None:
                resolved_table = scopes[id(scope)].get(alias)
                if resolved_table:
                    break
                scope = _parent_select(scope)
            if not resolved_table or column.name.casefold() not in TABLE_COLUMNS[resolved_table]:
                _fail("sql_column_denied")
            if column.db or column.catalog:
                _fail("sql_object_denied")
        for child in (node for node in select.walk() if isinstance(node, exp.Select) and node is not select):
            # Only validate direct descendants here; recursive loop below handles
            # the rest and prevents double-counting nested SELECTs.
            if _parent_select(child) is select and child.args.get("joins"):
                _fail("sql_join_denied")


def _validate_subqueries(selects: list[exp.Select], scopes: dict[int, dict[str, str]]) -> None:
    for child in selects:
        parent = _parent_select(child)
        if parent is None:
            continue
        child_table = next(iter(scopes[id(child)].values()))
        parent_aliases = scopes[id(parent)]
        child_alias, child_view = next(iter(scopes[id(child)].items()))
        # Aliases must not shadow an outer scope. Otherwise a self-comparison
        # such as `x.product_id = x.product_id` can be mistaken for a correlated
        # relation filter and silently widen the result set.
        ancestor = parent
        while ancestor is not None:
            if child_alias in scopes[id(ancestor)]:
                _fail("sql_alias_shadow_denied")
            ancestor = _parent_select(ancestor)
        if child_view == PRODUCT_ALIAS or child_table not in {
            "v_presales_categories", "v_presales_features", "v_presales_numeric_specs",
        }:
            _fail("sql_subquery_object_denied")
        correlations = []
        for eq in (node for node in child.walk() if isinstance(node, exp.EQ)):
            left, right = eq.this, eq.expression
            if not isinstance(left, exp.Column) or not isinstance(right, exp.Column):
                continue
            left_ref = (left.table.casefold(), left.name.casefold())
            right_ref = (right.table.casefold(), right.name.casefold())
            child_ref = (child_alias, "product_id")
            parent_refs = {(alias, "product_id") for alias in parent_aliases}
            if ((left_ref == child_ref and right_ref in parent_refs)
                    or (right_ref == child_ref and left_ref in parent_refs)):
                correlations.append(eq)
        if not correlations:
            _fail("sql_subquery_uncorrelated")
        depth = 1
        ancestor = parent
        while ancestor is not None:
            if _parent_select(ancestor) is not None:
                depth += 1
            ancestor = _parent_select(ancestor)
        if depth > settings.presales_sql_max_depth:
            _fail("sql_complexity_exceeded")


def _root_select(root: exp.Expression, selects: list[exp.Select]) -> exp.Select:
    roots = [node for node in selects if _parent_select(node) is None]
    if len(roots) != 1 or roots[0] is not root:
        _fail("sql_root_shape_denied")
    if root.args.get("with_") or root.args.get("group") or root.args.get("having"):
        _fail("sql_shape_denied")
    if root.args.get("offset"):
        _fail("sql_offset_denied")
    return root


def _projection_kind(root: exp.Select, root_alias: str) -> tuple[str, str | None, str | None]:
    projections = root.expressions
    if len(projections) == 1 and isinstance(projections[0], exp.Column):
        column = projections[0]
        if column.table.casefold() != root_alias or column.name.casefold() != "product_id":
            _fail("sql_projection_denied")
        return "products", None, None
    if len(projections) != 2 or not all(isinstance(p, exp.Alias) for p in projections):
        _fail("sql_projection_denied")
    count_alias, metric_alias = (p.alias.casefold() for p in projections)
    count_expr, metric_expr = (p.this for p in projections)
    if count_alias != "matched_count" or not isinstance(count_expr, exp.Count):
        _fail("sql_aggregate_shape_denied")
    count_arg = count_expr.this
    if isinstance(count_arg, exp.Distinct):
        count_arg = count_arg.expressions[0] if len(count_arg.expressions) == 1 else None
    else:
        _fail("sql_aggregate_shape_denied")
    if not isinstance(count_arg, exp.Column) or count_arg.table.casefold() != root_alias or count_arg.name.casefold() != "product_id":
        _fail("sql_aggregate_shape_denied")
    metric_fn = metric_expr.sql_name().upper() if isinstance(metric_expr, exp.Func) else ""
    if metric_fn not in _AGGREGATES or metric_alias != "metric_value":
        _fail("sql_aggregate_shape_denied")
    metric_arg = metric_expr.this
    if metric_fn == "COUNT":
        if isinstance(metric_arg, exp.Distinct):
            metric_arg = metric_arg.expressions[0] if len(metric_arg.expressions) == 1 else None
        else:
            _fail("sql_aggregate_shape_denied")
        if not isinstance(metric_arg, exp.Column) or metric_arg.name.casefold() != "product_id":
            _fail("sql_aggregate_shape_denied")
        metric_field = "product_id"
    else:
        if not isinstance(metric_arg, exp.Column) or metric_arg.table.casefold() != root_alias:
            _fail("sql_aggregate_shape_denied")
        metric_field = metric_arg.name.casefold()
        if metric_field not in _AGGREGATE_FIELDS:
            _fail("sql_aggregate_field_denied")
    return "aggregate", _AGGREGATES[metric_fn], metric_field


def _limits_and_sort(root: exp.Select, root_alias: str, kind: str) -> tuple[int | None, tuple[tuple[str, str], ...], bool]:
    if kind == "aggregate":
        if root.args.get("limit") or root.args.get("order"):
            _fail("sql_aggregate_shape_denied")
        return None, (), False
    limit_node = root.args.get("limit")
    limit = settings.presales_max_candidates
    if limit_node is not None:
        literal = limit_node.expression
        if not isinstance(literal, exp.Literal) or literal.is_string:
            _fail("sql_limit_invalid")
        try:
            supplied = int(literal.this)
        except (TypeError, ValueError):
            _fail("sql_limit_invalid")
        if supplied <= 0:
            _fail("sql_limit_invalid")
        limit = min(supplied, settings.presales_max_candidates)
    sorts: list[tuple[str, str]] = []
    order = root.args.get("order")
    has_explicit_sort = bool(order)
    if order:
        for ordered in order.expressions:
            if not isinstance(ordered, exp.Ordered) or not isinstance(ordered.this, exp.Column):
                _fail("sql_sort_denied")
            column = ordered.this
            if column.table.casefold() != root_alias or column.name.casefold() not in TABLE_COLUMNS[PRODUCT_ALIAS]:
                _fail("sql_sort_denied")
            direction = "desc" if ordered.args.get("desc") else "asc"
            sorts.append((column.name.casefold(), direction))
    if not sorts:
        sorts = [("price", "asc")]
        root.set("order", exp.Order(expressions=[exp.Ordered(
            this=exp.column("price", table=root_alias),
            desc=False,
            nulls_first=True,
        )]))
    if all(field != "product_id" for field, _ in sorts):
        sorts.append(("product_id", "asc"))
        order_expr = root.args.get("order")
        order_expr.append("expressions", exp.Ordered(
            this=exp.column("product_id", table=root_alias), desc=False,
            nulls_first=True))
    root.set("limit", exp.Limit(expression=exp.Literal.number(limit)))
    return limit, tuple(sorts), has_explicit_sort


def _parameterize(root: exp.Select) -> dict[str, object]:
    params: dict[str, object] = {}
    counter = 0
    for where in (node for node in root.walk() if isinstance(node, exp.Where)):
        owner = where.find_ancestor(exp.Select)
        for literal in list(where.find_all(exp.Literal)):
            # Do not bind SELECT 1 inside EXISTS while processing an outer WHERE;
            # that literal is part of the subquery shape rather than user data.
            if literal.find_ancestor(exp.Select) is not owner:
                continue
            key = f"p{counter}"
            counter += 1
            value: object = literal.this
            if literal.is_string:
                value = str(value)
            elif "." in str(value):
                try:
                    value = Decimal(str(value))
                    if not value.is_finite():
                        _fail("sql_parameter_invalid")
                except InvalidOperation:
                    _fail("sql_parameter_invalid")
            else:
                try:
                    value = int(value)
                except ValueError:
                    _fail("sql_parameter_invalid")
            literal.replace(exp.Placeholder(this=key))
            params[key] = value
    return params


def _revalidate_compiled_sql(sql: str, parameters: Mapping[str, object], *,
                             expected_kind: str,
                             expected_fn: str | None,
                             expected_field: str | None,
                             expected_sort: tuple[tuple[str, str], ...],
                             expected_limit: int | None) -> None:
    """Reparse the final rewritten SQL and rerun the complete capability policy."""
    candidate = _sql_text(sql)
    try:
        parsed = sqlglot.parse(candidate, read="mysql")
    except (sqlglot.errors.ParseError, ValueError) as exc:
        raise SQLRejected("sql_revalidation_failed") from exc
    if len(parsed) != 1 or not isinstance(parsed[0], exp.Select):
        _fail("sql_revalidation_failed")
    root = parsed[0]
    if len(list(root.walk())) > settings.presales_sql_max_nodes:
        _fail("sql_complexity_exceeded")
    selects = _selects(root)
    _root_select(root, selects)
    scopes = {id(select): _scope_tables(select) for select in selects}
    if next(iter(scopes[id(root)].values())) != PRODUCT_ALIAS:
        _fail("sql_root_anchor_denied")
    _validate_columns(selects, scopes)
    _validate_subqueries(selects, scopes)
    root_alias = next(iter(scopes[id(root)]))
    kind, aggregate_fn, aggregate_field = _projection_kind(root, root_alias)
    if root.args.get("joins"):
        if kind == "products" and not isinstance(root.args.get("distinct"), exp.Distinct):
            _fail("sql_join_requires_distinct")
        if kind == "aggregate" and aggregate_fn == "avg":
            _fail("sql_join_aggregate_denied")
    limit, sorts, _has_explicit_sort = _limits_and_sort(root, root_alias, kind)
    if (kind, aggregate_fn, aggregate_field, sorts, limit) != (
            expected_kind, expected_fn, expected_field, expected_sort, expected_limit):
        _fail("sql_revalidation_failed")
    placeholders = {str(node.this) for node in root.find_all(exp.Placeholder)}
    if placeholders != set(parameters):
        _fail("sql_parameter_invalid")
    for select in selects:
        where = select.args.get("where")
        if where is None:
            continue
        if any(literal.find_ancestor(exp.Select) is select
               for literal in where.find_all(exp.Literal)):
            _fail("sql_parameter_invalid")
    if root.sql(dialect="mysql") != sql:
        _fail("sql_revalidation_failed")


def validate_and_compile(raw_sql: str, *, schema_version: str = "v1",
                         policy_version: str = "v1") -> ValidatedPresalesSQL:
    """Validate a candidate, apply safe server-owned rewrites, and bind values."""
    candidate = _sql_text(raw_sql)
    try:
        parsed = sqlglot.parse(candidate, read="mysql")
    except (sqlglot.errors.ParseError, ValueError) as exc:
        raise SQLRejected("sql_parse_error") from exc
    if len(parsed) != 1 or not isinstance(parsed[0], exp.Select):
        _fail("sql_statement_denied")
    root = parsed[0]
    if len(list(root.walk())) > settings.presales_sql_max_nodes:
        _fail("sql_complexity_exceeded")
    selects = _selects(root)
    root = _root_select(root, selects)
    scopes = {id(select): _scope_tables(select) for select in selects}
    if next(iter(scopes[id(root)].values())) != PRODUCT_ALIAS:
        _fail("sql_root_anchor_denied")
    _validate_columns(selects, scopes)
    _validate_subqueries(selects, scopes)
    root_alias = next(iter(scopes[id(root)]))
    kind, aggregate_fn, aggregate_field = _projection_kind(root, root_alias)
    if root.args.get("joins"):
        if kind == "products" and not isinstance(root.args.get("distinct"), exp.Distinct):
            _fail("sql_join_requires_distinct")
        if kind == "aggregate" and aggregate_fn == "avg":
            _fail("sql_join_aggregate_denied")
    limit, sorts, has_explicit_sort = _limits_and_sort(root, root_alias, kind)
    parameters = _parameterize(root)
    final_sql = root.sql(dialect="mysql")
    if len(list(root.walk())) > settings.presales_sql_max_nodes:
        _fail("sql_complexity_exceeded")
    _revalidate_compiled_sql(
        final_sql, parameters, expected_kind=kind, expected_fn=aggregate_fn,
        expected_field=aggregate_field, expected_sort=sorts,
        expected_limit=limit,
    )
    fingerprint = hashlib.sha256(final_sql.encode("utf-8")).hexdigest()
    capability = {
        "sql_template": final_sql,
        "parameters": parameters,
        "result_kind": kind,
        "aggregate_fn": aggregate_fn,
        "aggregate_field": aggregate_field,
        "sort": sorts,
        "has_explicit_sort": has_explicit_sort,
        "limit": limit,
        "sql_fingerprint": fingerprint,
        "schema_version": schema_version,
        "policy_version": policy_version,
    }
    return ValidatedPresalesSQL(
        **capability,
        _validation_seal=_capability_signature(**capability),
    )


def build_query_evidence(query: ValidatedPresalesSQL) -> dict[str, object]:
    """Return a bounded, structured summary of the validated query for tracing."""
    if not is_validated_capability(query):
        raise TypeError("query evidence requires a validated SQL capability")
    root = sqlglot.parse_one(query.sql_template, read="mysql")
    parameters = dict(query.parameters)
    scopes = {id(select): _scope_tables(select)
              for select in root.find_all(exp.Select)}
    scopes[id(root)] = _scope_tables(root)
    complete = True

    def value_of(node: exp.Expression) -> object:
        if isinstance(node, exp.Placeholder):
            value = parameters[str(node.this)]
            return str(value) if isinstance(value, Decimal) else value
        raise TypeError("query evidence expects parameterized values")

    def render(node: exp.Expression, owner: exp.Select) -> dict | None:
        nonlocal complete
        if isinstance(node, exp.Paren):
            return render(node.this, owner)
        if isinstance(node, (exp.And, exp.Or)):
            left, right = render(node.this, owner), render(node.expression, owner)
            children = [item for item in (left, right) if item is not None]
            if isinstance(node, exp.Or) and len(children) != 2:
                complete = False
            if not children:
                return None
            if isinstance(node, exp.And) and len(children) == 1:
                return children[0]
            return {"logic": "and" if isinstance(node, exp.And) else "or",
                    "conditions": children}
        if isinstance(node, exp.Not):
            child = node.this
            if isinstance(child, exp.Exists):
                return render_exists(child, negated=True)
            rendered = render(child, owner)
            if rendered is None:
                complete = False
                return None
            return {"logic": "not", "condition": rendered}
        if isinstance(node, exp.Exists):
            return render_exists(node, negated=False)
        operators = {
            exp.EQ: "=", exp.NEQ: "!=", exp.GT: ">", exp.GTE: ">=",
            exp.LT: "<", exp.LTE: "<=", exp.Like: "LIKE",
            exp.ILike: "ILIKE",
        }
        op = next((label for node_type, label in operators.items()
                   if isinstance(node, node_type)), None)
        if op:
            left, right = node.this, node.expression
            if isinstance(left, exp.Placeholder) and isinstance(right, exp.Column):
                left, right = right, left
                op = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(op, op)
            if not isinstance(left, exp.Column) or not isinstance(right, exp.Placeholder):
                if isinstance(left, exp.Column) and isinstance(right, exp.Column):
                    # Correlated product_id links inside EXISTS are relation
                    # wiring, not user supplied filter criteria.
                    return None
                complete = False
                return None
            table = scopes.get(id(owner), {}).get(left.table.casefold(), "")
            return {"field": f"{table}.{left.name}" if table else left.name,
                    "operator": op, "value": value_of(right)}
        complete = False
        return None

    def render_exists(node: exp.Exists, *, negated: bool) -> dict:
        child = next(node.find_all(exp.Select), None)
        if child is None:
            return {"relation": "not_exists" if negated else "exists",
                    "filters": None}
        scope = scopes.get(id(child), {})
        view = next(iter(scope.values()), "")
        where = child.args.get("where")
        filters = render(where.this, child) if where is not None else None
        return {"relation": "not_exists" if negated else "exists",
                "view": view, "filters": filters}

    where = root.args.get("where")
    filters = render(where.this, root) if where is not None else None
    aggregate = ({"function": query.aggregate_fn, "field": query.aggregate_field}
                 if query.result_kind == "aggregate" else None)
    return {
        "filters": filters,
        "filters_complete": complete,
        "sort": [{"field": field, "order": order} for field, order in query.sort],
        "limit": query.limit,
        "aggregate": aggregate,
    }
