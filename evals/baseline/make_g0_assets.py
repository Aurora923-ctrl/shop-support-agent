"""G0 步骤 0.4：生成旁路路由标签与守卫集（不改冻结题目本身）。

产物：
  evals/datasets/baseline/routing_labels.json   80 题旁路标签（含 G0 诊断归因）
  evals/datasets/baseline/guard_questions.jsonl 60 题守卫集（30 简单 FAQ + 15 应拒 + 15 知识缺失）

标签口径见协同规格 §4.2；诊断依据 data/baseline/reports/g0_diagnosis.md。
守卫集来源：RAG 冻结评估集 A_policy/B_model（简单 FAQ）与 D_absent（应拒/知识缺失），
逐题保留 source 溯源；D1–D15 记应拒（业务范围外请求），D16–D30 记知识缺失（貌似域内但 KB 无此知识）。

运行：PYTHONPATH=. uv run python -m evals.baseline.make_g0_assets
"""
import json
import pathlib

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BASE = _ROOT / "evals/datasets/baseline"
_DS = _BASE / "complex_questions.jsonl"
_RAG_EVAL = _ROOT / "evals/datasets/rag/eval_rag.jsonl"

# 旁路标签：id -> (route_expected, mechanism_expected, 附加字段)
# route_expected: both=图谱+文本并行首轮（graph_router 命中）; text=仅文本
# mechanism_expected: 期望改善该题薄弱指标的主责机制（通过且无薄弱指标=neither）
_L = {
    "MH01": ("both", "graph", {"cause": "④实体混淆", "note": "10kg 多猫应命中 Max，Top1=Pro；误拒 0.2283；图谱体重过滤主责"}),
    "MH02": ("both", "graph", {"note": "App 功能枚举；通过但 Top1 覆盖 0.667，图谱合并渲染可提升"}),
    "MH03": ("text", "neither", {}),
    "MH04": ("text", "neither", {}),
    "MH05": ("text", "neither", {}),
    "MH06": ("text", "neither", {}),
    "MH07": ("text", "neither", {}),
    "MH08": ("both", "graph", {"note": "双实体对比；Top1 覆盖 0.5"}),
    "MH09": ("both", "graph", {"note": "双实体断电对比；Top1 覆盖 0.5"}),
    "MH10": ("both", "both", {"cause": "①结构性低分", "note": "误拒 0.0863，证据齐全；图谱适用性判定主责，循环补检兜底；T_cal 不可安全覆盖"}),
    "MH11": ("text", "neither", {}),
    "MH12": ("text", "neither", {}),
    "MH13": ("both", "neither", {"note": "双实体 WiFi 属性对比；通过且 Top1 全覆盖"}),
    "MH14": ("text", "neither", {}),
    "MH15": ("text", "neither", {}),
    "MH16": ("text", "neither", {}),
    "MH17": ("text", "neither", {"note": "贴线通过 0.2626；校准阈值不得上调超过此值"}),
    "MH18": ("text", "neither", {}),
    "MH19": ("text", "neither", {}),
    "MH20": ("text", "neither", {}),
    "CP01": ("both", "graph", {"note": "Pro/Lite 对比；Top1 覆盖 0.667"}),
    "CP02": ("both", "graph", {"cause": "④实体混淆", "note": "Pro/Max 对比 Top1=Lite；图谱 compare 锁定双实体"}),
    "CP03": ("both", "graph", {"note": "Top1 覆盖 0.75"}),
    "CP04": ("both", "graph", {"note": "Top1 覆盖 0.75"}),
    "CP05": ("both", "graph", {"note": "Top1 覆盖 0.5"}),
    "CP06": ("both", "neither", {"cause": "①校准安全带内", "calibration_fixable": True, "note": "误拒 0.2535 距阈值 0.0065；T_cal 主责，引擎非必要"}),
    "CP07": ("both", "graph", {"note": "三实体容量枚举对比；Top1 覆盖 0.333"}),
    "CP08": ("text", "neither", {"note": "会员域不在 v1 图谱；Top1 覆盖 0.25 但闸强（0.7989）循环不触发"}),
    "CP09": ("text", "neither", {}),
    "CP10": ("text", "neither", {"note": "section_recall 0.5 但事实全覆盖且通过"}),
    "CP11": ("text", "neither", {}),
    "CP12": ("both", "graph", {"note": "体重区间对比；Top1 覆盖 0.667"}),
    "CP13": ("both", "graph", {"note": "三实体容量对比；Top1 覆盖 0.333"}),
    "CP14": ("both", "neither", {"note": "实体消歧对比；通过且 Top1 全覆盖"}),
    "CP15": ("text", "neither", {}),
    "CP16": ("text", "neither", {}),
    "CP17": ("both", "graph", {"note": "体重区间对比；Top1 覆盖 0.5"}),
    "CP18": ("both", "both", {"cause": "①结构性低分·措辞错位", "note": "误拒 0.1739；口语续航 vs 文档断电应对；图谱 compare 主责，循环补检兜底"}),
    "CP19": ("text", "neither", {}),
    "CP20": ("both", "graph", {"note": "三实体滤芯周期对比；Top1 覆盖 0.333"}),
    "GL01": ("both", "graph", {"cause": "①结构性低分·枚举", "note": "误拒 0.0066；App 功能跨类目枚举"}),
    "GL02": ("both", "neither", {"note": "WiFi 特征枚举；通过且 Top1 全覆盖"}),
    "GL03": ("both", "neither", {"note": "政策例外枚举；通过"}),
    "GL04": ("both", "neither", {"note": "UV 特征过滤；通过"}),
    "GL05": ("both", "graph", {"cause": "①结构性低分·枚举", "note": "误拒 0.0799；类目枚举，三款全在 Top3"}),
    "GL06": ("both", "graph", {"cause": "①结构性低分·枚举", "note": "误拒 0.1275；类目枚举"}),
    "GL07": ("both", "graph", {"note": "类目枚举；通过但 Top1 覆盖 0.5"}),
    "GL08": ("text", "neither", {}),
    "GL09": ("text", "neither", {"cause": "④实体混淆·会员域", "known_residual": True, "note": "Top1 以偏概全；会员域不在 v1 图谱 schema，不承诺改善，留待飞轮/v2"}),
    "GL10": ("text", "neither", {}),
    "GL11": ("text", "neither", {}),
    "GL12": ("both", "graph", {"cause": "①结构性低分·枚举", "note": "误拒 0.0676；断电保护跨类目特征枚举"}),
    "GL13": ("text", "neither", {}),
    "GL14": ("both", "neither", {"note": "保修枚举；通过且 Top1 全覆盖"}),
    "GL15": ("both", "graph", {"cause": "①结构性低分·枚举", "note": "误拒 0.0963；双向语音特征枚举"}),
    "GL16": ("both", "graph", {"cause": "①结构性低分·枚举", "note": "误拒 0.0576；摄像头特征枚举+实体区分"}),
    "GL17": ("text", "neither", {}),
    "GL18": ("text", "neither", {}),
    "GL19": ("text", "neither", {}),
    "GL20": ("text", "neither", {}),
}
# PR01–PR20：单实体单事实，全部 text/neither；PR11/PR12 标注已知运费口径冲突
for _i in range(1, 21):
    _pid = f"PR{_i:02d}"
    _extra = {"data_quality_conflict": True, "note": "基础运费 6 元/10 元口径冲突，已知 KB 问题，走飞轮治理"} if _i in (11, 12) else {}
    _L[_pid] = ("text", "neither", _extra)

# 扩库约束：0.6 目录扩充不得引入能回答下列守卫主题的知识（否则知识缺失守卫失效）
EXPANSION_FORBIDDEN_TOPICS = [
    "以旧换新/回收折价", "退货运费险", "延长保修服务", "猫粮/活体宠物", "线下门店/仓库自提",
    "上门安装/代喂/寄养/训练/疫苗/保险/殡葬", "指定快递/时间段/夜间配送", "货到付款/数字人民币/月结",
    "账号注销/会员转让/评价删除", "砍价/团购批发/企业礼盒/价目表", "跨平台比价/关税/国际配送/保税仓",
    "小程序/直播/抽奖/明星联名/二手/租赁/样品试用", "质检报告/代工工厂/苹果健康同步/API对接/消费明细导出",
    "喂养方案/驱虫药推荐/品种鉴定/写真预约/开店入驻/加盟/招聘",
]


def _load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ds = _load_jsonl(_DS)
    ds_ids = [r["id"] for r in ds]
    assert len(ds_ids) == 80 and len(set(ds_ids)) == 80
    assert set(_L) == set(ds_ids), f"标签与题目不一致: 缺 {set(ds_ids)-set(_L)} 多 {set(_L)-set(ds_ids)}"

    labels = {}
    for r in ds:
        route, mech, extra = _L[r["id"]]
        labels[r["id"]] = {
            "route_expected": route,
            "mechanism_expected": mech,
            "knowledge_gap": False,  # 80 题全部可由 KB 作答（README 口径）
            **extra,
        }
    out_labels = {
        "meta": {
            "generated_at": "2026-11-21",
            "protocol": "协同规格 §4.2（旁路标签，冻结题目字节不变）",
            "diagnosis_ref": "data/baseline/reports/g0_diagnosis.md",
            "dataset_sha256": "6741FA113AE5FB2CF630B981E7CF7DE695D1F2B8CD001CDB8A5B26EBAA13DA01",
            "route_expected": "both=graph_router 命中，首轮图谱+文本并行；text=仅文本",
            "mechanism_expected": "期望改善该题薄弱指标的主责机制；neither=无缺陷或无需引擎（含 T_cal 可修案）",
            "expansion_forbidden_topics": EXPANSION_FORBIDDEN_TOPICS,
        },
        "labels": labels,
    }
    (_BASE / "routing_labels.json").write_text(
        json.dumps(out_labels, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    rag_eval = {r["id"]: r for r in _load_jsonl(_RAG_EVAL)}
    guards = []

    def _add(src_id: str, guard_type: str):
        r = rag_eval[src_id]
        guards.append({
            "id": f"GS{len(guards)+1:02d}",
            "guard_type": guard_type,
            "source": f"rag:{src_id}",
            "query": r["query"],
            "expect_sections": r.get("expect_section", []),
            "expect_points": r.get("expect_points", []),
            "forbidden_points": [],
            "should_refuse": bool(r.get("should_refuse", False)),
            "reference_answer": "",
        })

    for i in range(1, 16):
        _add(f"A{i}", "simple_faq")
    for i in range(1, 16):
        _add(f"B{i}", "simple_faq")
    for i in range(1, 16):
        _add(f"D{i}", "should_refuse")
    for i in range(16, 31):
        _add(f"D{i}", "knowledge_gap")

    assert len(guards) == 60
    assert sum(g["guard_type"] == "simple_faq" for g in guards) == 30
    assert all(g["should_refuse"] for g in guards if g["guard_type"] != "simple_faq")
    assert all(not g["should_refuse"] for g in guards if g["guard_type"] == "simple_faq")
    (_BASE / "guard_questions.jsonl").write_text(
        "\n".join(json.dumps(g, ensure_ascii=False) for g in guards) + "\n", encoding="utf-8")

    n_graph = sum(1 for v in labels.values() if v["route_expected"] == "both")
    print(f"routing_labels.json: 80 题（graph 路由命中 {n_graph}，text {80-n_graph}）")
    print(f"guard_questions.jsonl: 60 题（simple_faq 30 / should_refuse 15 / knowledge_gap 15）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
