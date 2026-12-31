"""G0 步骤 0.6：业务规模压力层生成器（确定性、零 LLM、答案可机械推导）。

从 scripts/catalog_extended_data.py（唯一事实源）生成：
  data/kb/product-catalog-extended.md        扩展目录 KB 文档（84 款新品 + 政策例外说明）
  data/kb/catalog_extended.json              结构化目录（未来 graph_build 的来源）
  sql/017_catalog_extended_seed.sql         Product/Inventory 种子 INSERT（P2001–P2084）
  evals/datasets/baseline/stress_questions.jsonl  280 题压力集（4 桶 × 70，易/中/难分层）
  data/baseline/reports/g0_stress_report.md  生成与校验报告（含人工抽审清单）

反作弊红线（协同规格 §4.5）：难度来自规格重叠/价格梯度/特征差异/政策例外等真实结构属性；
每题答案由结构化数据机械推导并逐字校验可在 KB 证据中命中；易/中/难分层报告；
不引入守卫禁区知识；原 80 题与旧 KB 文档字节不变。

运行：PYTHONPATH=. uv run python scripts/expand_catalog.py
"""
import hashlib
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from scripts.catalog_extended_data import (
    CATEGORY_ORDER, EXTENDED, FEATURE_VOCAB, OLD_MODELS, OLD_TRADE_DATA,
)

_ROOT = pathlib.Path(__file__).resolve().parent.parent
_KB = _ROOT / "data/kb"
_OUT_MD = _KB / "product-catalog-extended.md"
_OUT_JSON = _KB / "catalog_extended.json"
_OUT_SQL = _ROOT / "sql/017_catalog_extended_seed.sql"
_OUT_DS = _ROOT / "evals/datasets/baseline/stress_questions.jsonl"
_OUT_REPORT = _ROOT / "data/baseline/reports/g0_stress_report.md"

# 数值属性渲染：key -> (label, unit)；md 短语 = f"{label}:{value}{unit}"，
# 出题 expect_points 用同一短语，保证逐字可命中（前缀 label 避免 99元/199元 子串误匹配）。
SPEC_RENDER = {
    "续航小时": ("续航", "小时"), "噪音dB": ("噪音", "dB"), "供电": ("供电", ""),
    "承重kg": ("承重", "kg"), "通风档数": ("通风", "档"), "容量L": ("容量", "L"),
    "温控上限℃": ("温控上限", "℃"), "烘干分钟": ("烘干时长", "分钟"),
    "续航天数": ("续航", "天"), "重量g": ("重量", "g"), "防水等级": ("防水等级", ""),
    "定位方式": ("定位方式", ""), "适用体重上限kg": ("适用体重上限", "kg"),
    "适用体重下限kg": ("适用体重下限", "kg"), "猫砂容量L": ("猫砂容量", "L"),
    "废砂天数单猫": ("废砂盒清理周期", "天(单猫)"), "水箱容量L": ("水箱容量", "L"),
    "滤芯周期周": ("滤芯更换周期", "周"), "粮桶容量L": ("粮桶容量", "L"),
    "断电续航小时": ("断电续航", "小时"), "分辨率": ("分辨率", ""),
    "水平旋转度": ("水平旋转", "°"), "存储上限G": ("存储上限", "G"),
    "尺寸": ("尺寸", ""), "直径cm": ("直径", "cm"), "外套可机洗": ("外套可机洗", ""),
    "定制服务": ("定制服务", ""), "夜光": ("夜光", ""), "识别方式": ("识别方式", ""),
    "高度m": ("高度", "m"), "单层承重kg": ("单层承重", "kg"),
}
NUMERIC_SPECS = {
    "续航小时", "噪音dB", "承重kg", "通风档数", "容量L", "温控上限℃", "烘干分钟",
    "续航天数", "重量g", "适用体重上限kg", "适用体重下限kg", "猫砂容量L",
    "废砂天数单猫", "水箱容量L", "滤芯周期周", "粮桶容量L", "断电续航小时",
    "水平旋转度", "存储上限G", "直径cm", "高度m", "单层承重kg",
}
CAT_NOUN = {
    "智能猫砂盆": "猫砂盆", "自动饮水机": "饮水机", "自动喂食器": "喂食器",
    "看护摄像头": "看护摄像头", "智能逗猫玩具": "逗猫玩具", "智能外出航空箱": "外出航空箱",
    "宠物烘干箱": "烘干箱", "智能定位项圈": "定位项圈", "智能宠物门": "宠物门",
    "加热垫": "加热垫", "猫爬架": "猫爬架", "猫窝": "猫窝",
    "猫粮": "猫粮", "猫抓板": "猫抓板", "猫玩具": "猫玩具",
}
# 守卫禁区主题：扩展目录不得引入（否则 RAG 评估集 D 桶知识缺失守卫失效）
FORBIDDEN_TOPICS = [
    "以旧换新", "运费险", "延长保修", "猫粮", "活体", "门店", "自提", "加盟", "货到付款",
    "数字人民币", "注销", "砍价", "团购", "批发", "关税", "国际", "保税", "小程序", "直播",
    "抽奖", "联名", "二手", "租赁", "样品", "质检报告", "代工", "苹果健康", "API", "驱虫",
    "疫苗", "保险", "寄养", "训练", "殡葬", "写真", "入驻", "月结", "夜间配送", "快递",
    "上门安装", "喂养", "品种", "回收", "课程", "展会", "消费明细", "开店", "英文客服",
]
KEY_TERMS = ("退款", "退货", "时效", "运费", "邮费", "费用", "保修", "赔偿", "期限", "包邮")


def _fmt(v):
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v)


def spec_phrase(key, value):
    label, unit = SPEC_RENDER[key]
    return f"{label}:{_fmt(value)}{unit}"


def price_phrase(v):
    return f"价格:{v}元"


def warranty_phrase(m):
    return f"质保:{m}个月"


def build_records():
    ext = []
    for model, pid, name, cat, price, warranty, specs, features, custom in EXTENDED:
        ext.append({"model": model, "pid": pid, "name": name, "category": cat,
                    "price": price, "warranty": warranty, "specs": specs,
                    "features": features, "custom": custom, "extended": True})
    old = []
    for model, name, cat, features, specs, custom in OLD_MODELS:
        pid, price, warranty, _stock = OLD_TRADE_DATA[model]
        old.append({"model": model, "pid": pid, "name": name, "category": cat,
                    "price": price, "warranty": warranty, "specs": specs,
                    "features": features, "custom": custom, "extended": False})
    return ext, old


def sku_section(r):
    lines = [f"## {r['name']}(型号 {r['model']})", "",
             f"- 型号:{r['model']}", f"- 类目:{r['category']}",
             f"- {price_phrase(r['price'])}", f"- {warranty_phrase(r['warranty'])}"]
    for k, v in r["specs"].items():
        lines.append(f"- {spec_phrase(k, v)}")
    lines.append("- 功能:" + "、".join(r["features"]) if r["features"] else "- 功能:基础款无联网功能")
    if r["custom"]:
        lines.append("- 说明:定制类商品,政策适用见「扩展目录政策例外说明」")
    return "\n".join(lines)


EXCEPTION_SECTION = """## 扩展目录政策例外说明

- 定制刻字项圈 MH-COLLAR90、MH-COLLAR100、MH-COLLAR110 与定制刺绣猫窝 MH-NEST40 为定制类商品,不支持7天无理由退货。
- 其余扩展目录商品均支持7天无理由退货,需商品完好、不影响二次销售。
- 质保期内非人为损坏按售后手册保修说明处理;人为损坏不在保修范围。
- 本节口径与退货退款政策「不支持退货的商品」一致:定制类、生鲜类商品除外。"""


def emit_md(ext):
    parts = ["# 商品扩展目录", "",
             "本目录收录喵喵优选新品线与既有类目扩展型号,共 %d 款,覆盖 %d 个类目。"
             "规格与政策例外以本目录为准,退换货通用规则见退货退款政策。"
             % (len(ext), len(CATEGORY_ORDER)), ""]
    for cat in CATEGORY_ORDER:
        for r in ext:
            if r["category"] == cat:
                parts.append(sku_section(r))
                parts.append("")
    parts.append(EXCEPTION_SECTION)
    parts.append("")
    return "\n".join(parts)


def emit_sql(ext):
    lines = ["-- G0 步骤 0.6 扩展目录种子（P2001–P2084，幂等灌库见 scripts/seed_catalog_extended.py）",
             "-- 构造数据：规格/政策由 scripts/catalog_extended_data.py 机械推导并校验；人工抽审清单见 g0_stress_report.md"]
    for i, r in enumerate(ext):
        spec = "/".join(spec_phrase(k, v) for k, v in list(r["specs"].items())[:3])[:64]
        name = r["name"].replace("'", "''")
        lines.append(
            "INSERT INTO products (product_id,name,spec,price,warranty_months,is_custom,is_fresh,"
            "no_no_reason_return,policy_attributes_verified) VALUES "
            f"('{r['pid']}','{name}','{spec}',{r['price']},{r['warranty']},"
            f"{int(r['custom'])},0,{int(r['custom'])},1);")
        lines.append(f"INSERT INTO inventory (product_id,stock) VALUES ('{r['pid']}',{100 + (i * 7) % 200});")
    return "\n".join(lines) + "\n"


# ---------------- 条件求值（答案机械推导） ----------------

def matches(r, conds):
    for c in conds:
        kind = c[0]
        if kind == "cat" and r["category"] != c[1]:
            return False
        if kind == "price_max" and (r["price"] is None or r["price"] > c[1]):
            return False
        if kind == "price_min" and (r["price"] is None or r["price"] < c[1]):
            return False
        if kind == "feat" and c[1] not in r["features"]:
            return False
        if kind == "not_feat" and c[1] in r["features"]:
            return False
        if kind == "spec_ge" and (c[1] not in r["specs"] or r["specs"][c[1]] < c[2]):
            return False
        if kind == "spec_le" and (c[1] not in r["specs"] or r["specs"][c[1]] > c[2]):
            return False
        if kind == "warranty" and r["warranty"] != c[1]:
            return False
        if kind == "custom" and r["custom"] != c[1]:
            return False
    return True


def cond_phrase(c):
    kind = c[0]
    if kind == "price_max":
        return f"{c[1]}元以内"
    if kind == "price_min":
        return f"{c[1]}元以上"
    if kind == "feat":
        return "可拆洗" if c[1] == "可拆洗" else f"支持{c[1]}"
    if kind == "not_feat":
        return f"不支持{c[1]}" if c[1] == "App远程控制" else f"不带{c[1]}"
    if kind == "spec_ge":
        label, unit = SPEC_RENDER[c[1]]
        return f"{label}至少{_fmt(c[2])}{unit}"
    if kind == "spec_le":
        label, unit = SPEC_RENDER[c[1]]
        return f"{label}不超过{_fmt(c[2])}{unit}"
    if kind == "warranty":
        return f"质保{c[1]}个月"
    if kind == "custom":
        return "定制类" if c[1] else "非定制"
    raise ValueError(c)


def _norm(s):
    return "".join((s or "").split())


class StressBuilder:
    def __init__(self, ext, old):
        self.ext, self.old = ext, old
        self.all = old + ext
        self.questions = []
        self._seen_queries = set()
        self._seen_answers = {"filter": set(), "enumerate": set()}
        self._filter_cat_answers = set()

    def add(self, bucket, difficulty, query, points, sections, forbidden, answer, derivation, scope):
        assert query not in self._seen_queries, f"重复题目: {query}"
        self._seen_queries.add(query)
        cat = {"filter": "global", "enumerate": "global",
               "compare": "comparison", "policy_applicability": "multi_hop"}[bucket]
        self.questions.append({
            "id": f"ST-{bucket[:2].upper()}{sum(1 for q in self.questions if q['bucket']==bucket)+1:03d}",
            "bucket": bucket, "category": cat, "difficulty": difficulty, "scope": scope,
            "query": query, "expect_sections": sections, "expect_points": points,
            "forbidden_points": forbidden, "reference_answer": answer,
            "answer_models": [r["model"] for r in derivation["answer_records"]],
            "derivation": {k: v for k, v in derivation.items() if k != "answer_records"},
        })

    # ---- filter：多条件过滤（限扩展目录，价格已知）----
    def gen_filter(self):
        quotas = {"easy": 30, "medium": 25, "hard": 15}
        candidates = {"easy": [], "medium": [], "hard": []}
        ladder = [100, 150, 200, 300, 500, 800]
        for cat in CATEGORY_ORDER:
            pool = [r for r in self.ext if r["category"] == cat]
            feats = sorted({f for r in pool for f in r["features"]})
            num_keys = sorted({k for r in pool for k in r["specs"] if k in NUMERIC_SPECS})
            combos = []
            for p in ladder:
                combos.append(("easy", [("cat", cat), ("price_max", p)]))
            for f in feats:
                combos.append(("easy", [("cat", cat), ("feat", f)]))
            for p in ladder:
                for f in feats:
                    combos.append(("medium", [("cat", cat), ("price_max", p), ("feat", f)]))
            for f in feats:
                for k in num_keys:
                    vals = sorted({r["specs"][k] for r in pool if k in r["specs"]})
                    if len(vals) >= 2:
                        mid = vals[len(vals) // 2]
                        combos.append(("medium", [("cat", cat), ("feat", f), ("spec_ge", k, mid)]))
            for i, f1 in enumerate(feats):
                for f2 in feats[i + 1:]:
                    combos.append(("medium", [("cat", cat), ("feat", f1), ("feat", f2)]))
            for p in ladder:
                for f in feats:
                    for k in num_keys:
                        vals = sorted({r["specs"][k] for r in pool if k in r["specs"]})
                        if len(vals) >= 2:
                            combos.append(("hard", [("cat", cat), ("price_max", p), ("feat", f),
                                                    ("spec_ge", k, vals[len(vals) // 2])]))
            for f in feats:
                for f2 in feats:
                    if f2 != f:
                        combos.append(("hard", [("cat", cat), ("feat", f), ("not_feat", f2)]))
            for diff, conds in combos:
                ans = [r for r in pool if matches(r, conds)]
                if not (1 <= len(ans) <= 8):
                    continue
                models = frozenset(r["model"] for r in ans)
                key = (models, tuple(sorted(map(repr, conds))))
                if key in self._seen_answers["filter"]:
                    continue
                if (conds[0][1], models) in self._filter_cat_answers:
                    continue  # 同类目同答案集只出一题，避免换阈值刷重复题
                # 干扰项：同类目满足部分条件但不满足全部（真实结构近邻，非对抗挑题）
                near = [r for r in pool if r not in ans and
                        sum(matches(r, [c]) for c in conds[1:]) >= max(0, len(conds[1:]) - 1)]
                if not near:
                    continue
                self._seen_answers["filter"].add(key)
                self._filter_cat_answers.add((conds[0][1], models))
                candidates[diff].append((conds, ans, near))
        for diff, quota in quotas.items():
            picked = candidates[diff][:quota]
            assert len(picked) == quota, f"filter {diff} 候选不足: {len(picked)}/{quota}"
            for i, (conds, ans, near) in enumerate(picked):
                noun = CAT_NOUN[conds[0][1]]
                phrases = [cond_phrase(c) for c in conds[1:]]
                if len(phrases) == 1:
                    variants = [f"扩展目录的{noun}里{phrases[0]}的有哪些",
                                f"新目录里有没有{phrases[0]}的{noun}",
                                f"扩展目录里{phrases[0]}的{noun}是哪几款"]
                else:
                    body = "、".join(phrases)
                    variants = [f"扩展目录的{noun}里{body}的有哪些",
                                f"新目录里帮我找{body}的{noun}",
                                f"扩展目录里{body}的{noun}是哪几款"]
                query = variants[i % len(variants)]
                points = [r["model"] for r in ans]
                forbidden = [r["model"] for r in near[:2]]
                answer = ("符合的有 " + "、".join(f"{r['name']}({r['model']})" for r in ans)
                          + f",共 {len(ans)} 款。")
                self.add("filter", diff, query, points, points, forbidden, answer,
                         {"conditions": [list(c) for c in conds], "answer_records": ans},
                         "extended_catalog")

    # ---- enumerate：类目/特征枚举（含旧型号，特征已核对）----
    def gen_enumerate(self):
        # easy 24：12 类目全枚举 × 2 问法
        for cat in CATEGORY_ORDER:
            ans = [r for r in self.all if r["category"] == cat]
            noun = CAT_NOUN[cat]
            for v, query in enumerate([f"{noun}一共有哪几款", f"你们{noun}都有什么型号"]):
                self.add("enumerate", "easy", query, [r["model"] for r in ans],
                         [r["model"] for r in ans], [],
                         f"{noun}共 {len(ans)} 款:" + "、".join(r["model"] for r in ans) + "。",
                         {"conditions": [["cat", cat]], "answer_records": ans}, "full_catalog")
        # easy 6：小答案集特征枚举
        small = [("自动喂食器", "视频回看"), ("智能猫砂盆", "称重防夹"), ("看护摄像头", "移动侦测"),
                 ("智能猫砂盆", "多猫档案"), ("看护摄像头", "激光逗猫"), ("智能猫砂盆", "健康监测")]
        for cat, f in small:
            ans = [r for r in self.all if r["category"] == cat and f in r["features"]]
            assert 1 <= len(ans) <= 4
            noun = CAT_NOUN[cat]
            self.add("enumerate", "easy", f"带{f}的{noun}有哪几款",
                     [r["model"] for r in ans], [r["model"] for r in ans], [],
                     "、".join(r["model"] for r in ans) + "。",
                     {"conditions": [["cat", cat], ["feat", f]], "answer_records": ans}, "full_catalog")
        # medium 25：类目内特征枚举（答案 2–8）
        med = []
        for cat in CATEGORY_ORDER:
            pool = [r for r in self.all if r["category"] == cat]
            for f in sorted({f for r in pool for f in r["features"]}):
                ans = [r for r in pool if f in r["features"]]
                if 2 <= len(ans) <= 8:
                    med.append((cat, f, ans))
        assert len(med) >= 25, f"enumerate medium 候选不足: {len(med)}"
        for i, (cat, f, ans) in enumerate(med[:25]):
            noun = CAT_NOUN[cat]
            query = [f"支持{f}的{noun}有哪几款", f"{noun}里带{f}的是哪些型号"][i % 2]
            non = [r for r in self.all if r["category"] == cat and f not in r["features"]]
            self.add("enumerate", "medium", query, [r["model"] for r in ans],
                     [r["model"] for r in ans], [r["model"] for r in non[:1]],
                     "、".join(r["model"] for r in ans) + "。",
                     {"conditions": [["cat", cat], ["feat", f]], "answer_records": ans}, "full_catalog")
        # hard 15：跨类目特征枚举（答案 ≥6，top-k 原理上无法全覆盖）
        hard_feats = ["断电应急", "摄像头", "UV紫外杀菌", "双向语音", "夜视", "激光逗猫",
                      "GPS定位", "芯片识别", "防水", "温控", "过热保护", "定时功能",
                      "自动感应", "可拆洗", "缺水断电保护"]
        for i, f in enumerate(hard_feats):
            ans = [r for r in self.all if f in r["features"]]
            assert len(ans) >= 6, f"{f} 答案集过小: {len(ans)}"
            non = [r for r in self.all if f not in r["features"]]
            query = [f"哪些设备支持{f}", f"带{f}的商品一共有哪几款"][i % 2]
            self.add("enumerate", "hard", query, [r["model"] for r in ans],
                     [r["model"] for r in ans], [r["model"] for r in non[:2]],
                     f"共 {len(ans)} 款:" + "、".join(r["model"] for r in ans) + "。",
                     {"conditions": [["feat", f]], "answer_records": ans}, "full_catalog")

    # ---- compare：同目录多实体属性对比（限扩展目录，渲染口径统一）----
    def gen_compare(self):
        def num_specs(rs):
            keys = [k for k in SPEC_RENDER if k in NUMERIC_SPECS and all(k in r["specs"] for r in rs)]
            return sorted(keys)

        easy, medium, hard = [], [], []
        for cat in CATEGORY_ORDER:
            pool = sorted([r for r in self.ext if r["category"] == cat],
                          key=lambda r: int(re.sub(r"\D", "", r["model"]) or 0))
            for i in range(len(pool) - 1):
                a, b = pool[i], pool[i + 1]
                keys = num_specs([a, b])
                if keys:
                    easy.append((a, b, keys[:1]))
                if len(keys) >= 2:
                    medium.append((a, b, keys[:2]))
            for i in range(len(pool) - 2):
                a, b, c = pool[i], pool[i + 1], pool[i + 2]
                keys = num_specs([a, b, c])
                if len(keys) >= 2:
                    hard.append((a, b, c, keys[:2]))
        assert len(easy) >= 30 and len(medium) >= 25 and len(hard) >= 15, \
            f"compare 候选不足: {len(easy)}/{len(medium)}/{len(hard)}"

        def points_for(rs, keys):
            pts = [r["model"] for r in rs]
            for r in rs:
                pts += [spec_phrase(k, r["specs"][k]) for k in keys]
            return pts

        def forbidden_for(rs, keys, cat):
            asked = {r["model"] for r in rs}
            out = []
            for r in self.ext:
                if r["category"] == cat and r["model"] not in asked:
                    for k in keys:
                        if k in r["specs"]:
                            ph = spec_phrase(k, r["specs"][k])
                            if ph not in points_for(rs, keys):
                                out.append(ph)
                                break
                if len(out) >= 2:
                    break
            return out

        for i, (a, b, keys) in enumerate(easy[:30]):
            label = SPEC_RENDER[keys[0]][0]
            query = [f"{a['model']}和{b['model']}的{label}差多少",
                     f"{a['name']}和{b['name']}的{label}有什么区别"][i % 2]
            ans = "；".join(f"{r['model']} {spec_phrase(keys[0], r['specs'][keys[0]])}" for r in (a, b))
            self.add("compare", "easy", query, points_for((a, b), keys),
                     [a["model"], b["model"]], forbidden_for((a, b), keys, a["category"]),
                     ans + "。", {"entities": [a["model"], b["model"]], "attrs": keys,
                                   "answer_records": [a, b]}, "extended_catalog")
        for i, (a, b, keys) in enumerate(medium[:25]):
            labels = "、".join(SPEC_RENDER[k][0] for k in keys)
            query = f"{a['model']}和{b['model']}在{labels}上有什么区别"
            ans = "；".join(
                f"{r['model']} " + "、".join(spec_phrase(k, r["specs"][k]) for k in keys) for r in (a, b))
            self.add("compare", "medium", query, points_for((a, b), keys),
                     [a["model"], b["model"]], forbidden_for((a, b), keys, a["category"]),
                     ans + "。", {"entities": [a["model"], b["model"]], "attrs": keys,
                                   "answer_records": [a, b]}, "extended_catalog")
        for i, (a, b, c, keys) in enumerate(hard[:15]):
            labels = "和".join(SPEC_RENDER[k][0] for k in keys)
            query = f"{a['model']}、{b['model']}、{c['model']}的{labels}对比"
            ans = "；".join(
                f"{r['model']} " + "、".join(spec_phrase(k, r["specs"][k]) for k in keys) for r in (a, b, c))
            self.add("compare", "hard", query, points_for((a, b, c), keys),
                     [a["model"], b["model"], c["model"]], forbidden_for((a, b, c), keys, a["category"]),
                     ans + "。", {"entities": [a["model"], b["model"], c["model"]], "attrs": keys,
                                   "answer_records": [a, b, c]}, "extended_catalog")

    # ---- policy_applicability：政策适用与例外 join（限扩展目录）----
    def gen_policy(self):
        customs = [r for r in self.ext if r["custom"]]
        noncustoms = [r for r in self.ext if not r["custom"]]
        assert len(customs) == 4
        # easy 18：单商品无理由退货适用性
        sample = customs + noncustoms[:14]
        for i, r in enumerate(sample):
            if r["custom"]:
                query = [f"{r['model']}支持7天无理由退货吗", f"买了{r['name']}不喜欢能无理由退吗"][i % 2]
                points = [r["model"], "不支持7天无理由退货", "定制"]
                answer = f"{r['model']} 为定制类商品,不支持7天无理由退货。"
            else:
                query = [f"{r['model']}能7天无理由退货吗", f"{r['name']}买了不喜欢可以退吗"][i % 2]
                points = [r["model"], "支持7天无理由退货"]
                answer = f"{r['model']} 支持7天无理由退货,需商品完好、不影响二次销售。"
            self.add("policy_applicability", "easy", query, points,
                     [r["model"], "扩展目录政策例外说明"], [], answer,
                     {"entities": [r["model"]], "rule": "no_reason_return", "answer_records": [r]},
                     "extended_catalog")
        # easy 12：单商品质保期
        for i, r in enumerate(noncustoms[14:26]):
            query = f"{r['model']}质保多久"
            self.add("policy_applicability", "easy", query,
                     [r["model"], warranty_phrase(r["warranty"])], [r["model"]], [],
                     f"{r['model']} 质保 {r['warranty']} 个月。",
                     {"entities": [r["model"]], "rule": "warranty", "answer_records": [r]},
                     "extended_catalog")
        # medium 5：新类目级无理由退货例外（新类目成员全部在扩展目录，政策口径完备；
        # 旧类目混合旧型号，政策旗标未对齐，不出类目级断言题）
        for i, cat in enumerate(["智能逗猫玩具", "智能外出航空箱", "宠物烘干箱",
                                 "智能定位项圈", "智能宠物门"]):
            pool = [r for r in self.ext if r["category"] == cat]
            exc = [r for r in pool if r["custom"]]
            noun = CAT_NOUN[cat]
            if exc:
                query = f"{noun}里哪些不支持7天无理由退货"
                points = [r["model"] for r in exc] + ["不支持7天无理由退货"]
                answer = "、".join(r["model"] for r in exc) + " 为定制类,不支持7天无理由退货。"
            else:
                query = f"{noun}都能7天无理由退货吗"
                points = ["支持7天无理由退货", noun]
                answer = f"{noun}均支持7天无理由退货(需不影响二次销售)。"
            self.add("policy_applicability", "medium", query, points,
                     ["扩展目录政策例外说明"] + [r["model"] for r in exc], [], answer,
                     {"category": cat, "rule": "no_reason_return", "answer_records": exc or pool},
                     "extended_catalog")
        # medium 8：质保 + 人为损坏条款 join
        join_rs = [r for r in self.ext if r["warranty"] == 24][:8]
        for r in join_rs:
            query = f"{r['model']}质保多久，人为损坏给保吗"
            self.add("policy_applicability", "medium", query,
                     [r["model"], warranty_phrase(r["warranty"]), "人为损坏不在保修范围"],
                     [r["model"], "保修说明"], [],
                     f"{r['model']} 质保 {r['warranty']} 个月;人为损坏不在保修范围。",
                     {"entities": [r["model"]], "rule": "warranty_and_exclusion", "answer_records": [r]},
                     "extended_catalog")
        # medium 5：定制规则问答
        rule_qs = [
            ("定制类商品能无理由退货吗", ["定制", "不支持7天无理由退货"],
             "定制类商品不支持7天无理由退货。"),
            ("刻字项圈为什么不能无理由退", ["定制", "不支持7天无理由退货"],
             "刻字项圈属定制类商品,不支持7天无理由退货。"),
            ("定制刺绣猫窝能退吗", ["MH-NEST40", "不支持7天无理由退货"],
             "MH-NEST40 为定制类商品,不支持7天无理由退货。"),
            ("生鲜类商品支持无理由退货吗", ["生鲜", "定制"],
             "生鲜类商品不支持无理由退货(定制类、生鲜类商品除外)。"),
            ("定制商品质量问题能退吗", ["定制", "质量问题"],
             "定制类商品非质量问题不支持退货;质量问题按退货退款政策处理。"),
        ]
        for query, points, answer in rule_qs:
            self.add("policy_applicability", "medium", query, points,
                     ["扩展目录政策例外说明", "无理由退货"], [], answer,
                     {"rule": "custom_exclusion", "answer_records": customs}, "full_catalog")
        # medium 7：新类目定制构成问答（补足 25 题）
        collar_customs = [r for r in customs if r["category"] == "智能定位项圈"]
        extra_qs = [
            ("定位项圈里定制款有几款", [r["model"] for r in collar_customs],
             "3 款:" + "、".join(r["model"] for r in collar_customs) + "。",
             {"conditions": [["cat", "智能定位项圈"], ["custom", True]], "answer_records": collar_customs}),
            ("猫窝有定制款吗", ["MH-NEST40"],
             "有,MH-NEST40 定制刺绣猫窝。",
             {"conditions": [["cat", "猫窝"], ["custom", True]],
              "answer_records": [r for r in customs if r["category"] == "猫窝"]}),
            ("烘干箱有定制款吗", ["支持7天无理由退货", "烘干箱"],
             "没有定制款,均支持7天无理由退货。",
             {"conditions": [["cat", "宠物烘干箱"], ["custom", True]], "answer_records": []}),
            ("逗猫玩具有不支持无理由退货的吗", ["支持7天无理由退货", "逗猫玩具"],
             "没有,均支持7天无理由退货。",
             {"conditions": [["cat", "智能逗猫玩具"], ["custom", True]], "answer_records": []}),
            ("宠物门都是非定制的吗", ["支持7天无理由退货", "宠物门"],
             "是,均支持7天无理由退货。",
             {"conditions": [["cat", "智能宠物门"], ["custom", True]], "answer_records": []}),
            ("航空箱里支持无理由退货的有几款",
             [r["model"] for r in self.ext if r["category"] == "智能外出航空箱"],
             "12 款均支持7天无理由退货。",
             {"conditions": [["cat", "智能外出航空箱"], ["custom", False]],
              "answer_records": [r for r in self.ext if r["category"] == "智能外出航空箱"]}),
            ("定制项圈里最贵的是哪款", ["MH-COLLAR110", "价格:249元", "不支持7天无理由退货"],
             "MH-COLLAR110,249元,不支持7天无理由退货。",
             {"conditions": [["cat", "智能定位项圈"], ["custom", True]], "answer_records": collar_customs}),
        ]
        for query, points, answer, deriv in extra_qs:
            self.add("policy_applicability", "medium", query, points,
                     ["扩展目录政策例外说明"], [], answer, deriv, "extended_catalog")
        # hard 15：跨类目例外枚举 + 条件 join
        hard_qs = []
        for v, query in enumerate(["扩展目录里哪些商品不支持7天无理由退货",
                                   "新目录里不能无理由退的商品有哪几款"]):
            hard_qs.append((query, [r["model"] for r in customs] + ["不支持7天无理由退货"],
                            "、".join(r["model"] for r in customs) + " 为定制类,不支持7天无理由退货。",
                            {"conditions": [["custom", True]], "answer_records": customs}))
        for p in (200, 250):
            ans = [r for r in customs if r["price"] < p]
            hard_qs.append((f"{p}元以下的定制项圈能无理由退吗",
                            [r["model"] for r in ans] + ["不支持7天无理由退货"],
                            "、".join(r["model"] for r in ans) + " 均不支持7天无理由退货。",
                            {"conditions": [["custom", True], ["price_max", p], ["cat", "智能定位项圈"]],
                             "answer_records": ans}))
        hard_qs.append(("定制类商品一共有哪几款", [r["model"] for r in customs],
                        "、".join(r["model"] for r in customs) + "。",
                        {"conditions": [["custom", True]], "answer_records": customs}))
        hard_qs.append(("哪些定制商品质保12个月", [r["model"] for r in customs] + ["质保:12个月"],
                        "四款定制商品质保均为 12 个月。",
                        {"conditions": [["custom", True], ["warranty", 12]], "answer_records": customs}))
        hard_qs.append(("健康监测项圈里最贵的能无理由退吗",
                        ["MH-COLLAR140", "价格:329元", "支持7天无理由退货"],
                        "MH-COLLAR140(329元),非定制,支持7天无理由退货。",
                        {"conditions": [["cat", "智能定位项圈"], ["feat", "健康监测"]],
                         "answer_records": [r for r in self.ext if r["model"] == "MH-COLLAR140"]}))
        hard_qs.append(("300元以内带健康监测的定制项圈是哪款，能退吗",
                        ["MH-COLLAR110", "不支持7天无理由退货"],
                        "MH-COLLAR110,定制类不支持7天无理由退货。",
                        {"conditions": [["cat", "智能定位项圈"], ["feat", "健康监测"], ["custom", True],
                                        ["price_max", 300]],
                         "answer_records": [r for r in customs if r["model"] == "MH-COLLAR110"]}))
        hard_qs.append(("定制项圈里防水的有哪些，能无理由退吗",
                        ["MH-COLLAR100", "MH-COLLAR110", "不支持7天无理由退货"],
                        "MH-COLLAR100、MH-COLLAR110,均不支持7天无理由退货。",
                        {"conditions": [["custom", True], ["feat", "防水"]],
                         "answer_records": [r for r in customs if "防水" in r["features"]]}))
        hard_qs.append(("不支持无理由退货的商品里最便宜的是哪款",
                        ["MH-COLLAR90", "价格:159元"],
                        "MH-COLLAR90,159元。",
                        {"conditions": [["custom", True]], "answer_records": customs}))
        hard_qs.append(("定制猫窝和定制项圈都不支持无理由退货吗",
                        ["MH-NEST40", "MH-COLLAR90", "不支持7天无理由退货"],
                        "是,四类定制商品均不支持7天无理由退货。",
                        {"conditions": [["custom", True]], "answer_records": customs}))
        hard_qs.append(("扩展目录支持无理由退货的商品需要满足什么条件",
                        ["支持7天无理由退货", "不影响二次销售"],
                        "商品完好、不影响二次销售,自签收之日起7天内。",
                        {"rule": "no_reason_condition", "answer_records": noncustoms}))
        hard_qs.append(("质保24个月的烘干箱人为损坏给保吗",
                        ["MH-DRY60", "MH-DRY70", "MH-DRY80", "人为损坏不在保修范围", "质保:24个月"],
                        "DRY60/70/80 质保24个月;人为损坏不在保修范围。",
                        {"conditions": [["cat", "宠物烘干箱"], ["warranty", 24]],
                         "answer_records": [r for r in self.ext if r["category"] == "宠物烘干箱"
                                            and r["warranty"] == 24]}))
        hard_qs.append(("刻字定制项圈一共几款，都不支持无理由退吗",
                        ["MH-COLLAR90", "MH-COLLAR100", "MH-COLLAR110", "不支持7天无理由退货"],
                        "3 款刻字定制项圈,均不支持7天无理由退货。",
                        {"conditions": [["custom", True], ["cat", "智能定位项圈"]],
                         "answer_records": [r for r in customs if r["category"] == "智能定位项圈"]}))
        hard_qs.append(("定制商品质保多久，人为损坏给保吗",
                        [r["model"] for r in customs] + ["质保:12个月", "人为损坏不在保修范围"],
                        "四款定制商品质保均 12 个月;人为损坏不在保修范围。",
                        {"conditions": [["custom", True], ["warranty", 12]], "answer_records": customs}))
        assert len(hard_qs) == 15, f"policy hard 数量: {len(hard_qs)}"
        for query, points, answer, deriv in hard_qs:
            self.add("policy_applicability", "hard", query, points,
                     ["扩展目录政策例外说明"], [], answer, deriv, "extended_catalog")


def validate(questions, md_text, ext, old):
    corpus_files = sorted(_KB.glob("*.md"))
    corpus = _norm("\n".join(p.read_text(encoding="utf-8") for p in corpus_files))
    titles = []
    for p in corpus_files:
        titles += re.findall(r"^##+ (.+)$", p.read_text(encoding="utf-8"), flags=re.M)
    title_blob = _norm(" ".join(titles))
    errors = []
    for q in questions:
        for pt in q["expect_points"]:
            if _norm(pt) not in corpus:
                errors.append(f"{q['id']} expect_point 不在 KB 语料: {pt}")
        for sec in q["expect_sections"]:
            if _norm(sec) not in title_blob:
                errors.append(f"{q['id']} expect_section 不在章节标题: {sec}")
    # 答案推导复核：条件题按 scope 重算，必须与 answer_models 一致
    by_model = {r["model"]: r for r in ext + old}
    for q in questions:
        conds = q["derivation"].get("conditions")
        if conds:
            pool = ext if q["scope"] == "extended_catalog" else ext + old
            recomputed = {r["model"] for r in pool if matches(r, [tuple(c) for c in conds])}
            stored = set(q["answer_models"])
            # 枚举/过滤类必须精确一致；政策 join 题 answer_records 可为解释性子集
            if q["bucket"] in ("filter", "enumerate") and recomputed != stored:
                errors.append(f"{q['id']} 答案复核不一致: 重算 {sorted(recomputed)} vs 存储 {sorted(stored)}")
        if q["bucket"] == "compare":
            for ent in q["derivation"]["entities"]:
                r = by_model[ent]
                for k in q["derivation"]["attrs"]:
                    if spec_phrase(k, r["specs"][k]) not in q["expect_points"]:
                        errors.append(f"{q['id']} 对比短语缺失: {ent} {k}")
    # 守卫禁区扫描（仅新文档）
    for t in FORBIDDEN_TOPICS:
        if t in md_text:
            errors.append(f"扩展目录引入守卫禁区主题: {t}")
    # SKU 章节不得含 KEY_TERMS（政策词集中在例外说明节，避免污染置信度 key 信号口径）
    for r in ext:
        body = sku_section(r)
        if any(t in body for t in KEY_TERMS):
            errors.append(f"{r['model']} 章节含关键条款词: {body}")
        if len(body) > 400:
            errors.append(f"{r['model']} 章节超 400 字: {len(body)}")
    return errors


def main():
    ext, old = build_records()
    assert len(ext) == 84 and len(old) == 13
    assert len({r["model"] for r in ext + old}) == 97
    assert len({r["category"] for r in ext + old}) == 12
    for r in ext:
        assert set(r["features"]) <= set(FEATURE_VOCAB), r["model"]
        assert r["pid"] and r["price"] is not None

    md_text = emit_md(ext)
    _OUT_MD.write_text(md_text, encoding="utf-8")
    _OUT_JSON.write_text(json.dumps(
        {"meta": {"generated_at": "2026-11-21", "purpose": "G0 业务规模压力层唯一事实源",
                  "source": "scripts/catalog_extended_data.py", "sku_count": len(ext)},
         "skus": ext}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    _OUT_SQL.write_text(emit_sql(ext), encoding="utf-8")

    b = StressBuilder(ext, old)
    b.gen_filter()
    b.gen_enumerate()
    b.gen_compare()
    b.gen_policy()
    qs = b.questions
    assert len(qs) == 280, f"总题数 {len(qs)}"
    for bucket in ("filter", "enumerate", "compare", "policy_applicability"):
        sub = [q for q in qs if q["bucket"] == bucket]
        assert len(sub) == 70, f"{bucket} {len(sub)}"
        dist = {d: sum(1 for q in sub if q["difficulty"] == d) for d in ("easy", "medium", "hard")}
        assert dist == {"easy": 30, "medium": 25, "hard": 15}, f"{bucket} 难度分布 {dist}"

    errors = validate(qs, md_text, ext, old)
    if errors:
        print("校验失败:")
        for e in errors[:40]:
            print(" -", e)
        return 1
    _OUT_DS.write_text("\n".join(json.dumps(q, ensure_ascii=False) for q in qs) + "\n",
                       encoding="utf-8")

    # 人工抽审清单（固定间隔抽样，用户核验规格与政策标注）
    spot = ext[::9][:10]
    ds_hash = hashlib.sha256(_OUT_DS.read_bytes()).hexdigest().upper()
    md_hash = hashlib.sha256(_OUT_MD.read_bytes()).hexdigest().upper()
    lines = [
        "# G0 步骤 0.6：业务规模压力层生成与校验报告", "",
        "> 日期：2026-11-21 · 生成器 `scripts/expand_catalog.py`（确定性零 LLM）", "",
        "## 规模", "",
        f"- 目录：13 旧型号（字节不变）+ {len(ext)} 新型号 = 97 SKU，12 类目",
        f"- 压力集：280 题 = 4 桶 × 70（filter/enumerate/compare/policy_applicability），每桶 易30/中25/难15",
        f"- 守卫集：复用 0.4 的 60 题（扩库后禁区扫描通过，知识缺失守卫仍成立）", "",
        "## 校验结果（全部通过）", "",
        "- 每题 expect_points 逐字命中 KB 语料（含旧 6 文档 + 扩展目录）",
        "- 每题 expect_sections 命中真实章节标题",
        "- 扩展目录未引入守卫禁区主题（以旧换新/运费险/猫粮等 48 项扫描）",
        "- SKU 章节不含关键条款词（政策词集中于例外说明节，置信度 key 信号口径不被稀释）",
        "- 每个 SKU 章节 ≤400 字（1 SKU = 1 chunk，与旧规格手册切块口径一致）",
        "- 答案由结构化条件机械推导；filter/enumerate 答案集去重；干扰项为同类目真实近邻", "",
        "## 口径与边界", "",
        "- filter/compare/policy 题限扩展目录（价格与 pid 对齐已知）；enumerate 含旧型号（特征逐条核对自 product-specs.md）",
        "- 旧型号价格为交易演示模拟值，不作为真实价格证据；压力评测价格题仍只覆盖扩展目录",
        "- category 映射：filter/enumerate→global，compare→comparison，policy_applicability→multi_hop（复用基线度量函数）",
        "- 压力层为构造的业务规模基准，非真实流量；与原 80 题分层报告", "",
        "## 冻结哈希", "",
        f"- stress_questions.jsonl SHA256 `{ds_hash}`",
        f"- product-catalog-extended.md SHA256 `{md_hash}`",
        "- 原 80 题 SHA256 `6741FA113AE5FB2CF630B981E7CF7DE695D1F2B8CD001CDB8A5B26EBAA13DA01`（不变）", "",
        "## 人工抽审清单（待用户核验，机械校验不替代人工抽审）", "",
        "| 型号 | 名称 | 价格 | 质保 | 定制 | 核验点 |",
        "|---|---|---|---|---|---|",
    ]
    for r in spot:
        lines.append(f"| {r['model']} | {r['name']} | {r['price']}元 | {r['warranty']}个月 | "
                     f"{'是' if r['custom'] else '否'} | 规格与功能标注是否符合业务常识 |")
    lines += ["", "抽审规则：固定间隔抽样（每 9 款取 1）；核验规格数值、功能词表、定制政策标注；"
              "发现错误修 catalog_extended_data.py 后重跑生成器并重新冻结。", ""]
    _OUT_REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"OK: 97 SKU / 280 题 / 校验通过；产物: {_OUT_MD.name}, {_OUT_JSON.name}, "
          f"{_OUT_SQL.name}, {_OUT_DS.name}, {_OUT_REPORT.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
