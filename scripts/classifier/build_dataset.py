"""数据集:分层划分 80/10/10 + 训练集增强(同义词替换/句式微调)。
增强只扩训练集——验证/测试是考题,不许照练习题变。运行:make classifier-dataset(需聊天上游)。
只合并定向补数(不调 LLM、不重划分、考题不动):python scripts/classifier/build_dataset.py --merge-only。"""
import asyncio
import json
import pathlib
import sys

from app.core.llm import get_chat_model
from app.core.taxonomy import TOPIC_NAMES
from scripts.classifier.corpus_lib import split_dataset

SRC = pathlib.Path("data/classifier/corpus_labeled.jsonl")
OUT = pathlib.Path("data/classifier/dataset")
# 定向补数:supplement_*.jsonl 全部只进训练集,考题不动。
# sizefit:第一版补的「买大了想退」短句;boundary:第二版补的边界说法与多标签漏标组合。
SUPPLEMENT_DIR = pathlib.Path(__file__).parent

AUGMENT_PROMPT = """把下面这句电商客服用户问题改写一个变体:换同义词、微调句式(比如改成「我想问一下……」的口气),
不改原意、不增删诉求。只输出改写后的句子。

{text}"""


async def augment(samples: list[dict], concurrency: int = 8) -> list[dict]:
    model = get_chat_model()
    sem = asyncio.Semaphore(concurrency)

    async def one(s: dict) -> dict | None:
        async with sem:
            try:
                r = await model.ainvoke(AUGMENT_PROMPT.format(text=s["text"]))
                t = r.content.strip()
            except Exception as e:
                print(f"[augment] 改写失败,丢弃该变体: {s['text'][:30]}… ({type(e).__name__})")
                return None
        return {"text": t, "labels": s["labels"], "origin": "augmented"} if t else None

    outs = await asyncio.gather(*[one(s) for s in samples])
    return [o for o in outs if o]


def _dump(path: pathlib.Path, samples: list[dict]) -> None:
    path.write_text("\n".join(
        json.dumps({"text": s["text"], "labels": s["labels"]}, ensure_ascii=False)
        for s in samples), encoding="utf-8")


def _dist(name: str, samples: list[dict]) -> None:
    counts = {n: 0 for n in TOPIC_NAMES}
    for s in samples:
        for lb in s["labels"]:
            counts[lb] += 1
    print(f"{name}({len(samples)} 条): " + " ".join(f"{k}={v}" for k, v in counts.items()))


def load_supplements(seen: set[str]) -> list[dict]:
    """读全部 supplement_*.jsonl;撞上任何已有句子(含考题、已补过的)就丢弃。"""
    out: list[dict] = []
    for path in sorted(SUPPLEMENT_DIR.glob("supplement_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            if s["text"] not in seen:
                seen.add(s["text"])
                out.append({**s, "origin": "supplement"})
    return out


def merge_only() -> None:
    """只把定向补数合并进现有训练集:不重划分、不调 LLM,验证/测试原样不动。"""
    train = [json.loads(l) for l in (OUT / "train.jsonl").read_text(encoding="utf-8").splitlines()
             if l.strip()]
    seen = {s["text"] for s in train}
    for name in ("val", "test"):
        seen |= {json.loads(l)["text"] for l in (OUT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
                 if l.strip()}
    sup = load_supplements(seen)
    _dump(OUT / "train.jsonl", train + sup)
    print(f"merge-only:新增补数 {len(sup)} 条,验证/测试未动")
    _dist("train", train + sup)


async def main() -> None:
    samples = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    train, val, test = split_dataset(samples)
    aug = await augment(train)
    seen = {s["text"] for s in samples}          # 变体撞上任何原句(含考题)就丢弃
    train = train + [a for a in aug if a["text"] not in seen]
    train = train + load_supplements(seen)        # 定向补数只进训练集
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ds in (("train", train), ("val", val), ("test", test)):
        _dump(OUT / f"{name}.jsonl", ds)
        _dist(name, ds)


if __name__ == "__main__":
    if "--merge-only" in sys.argv:
        merge_only()
    else:
        asyncio.run(main())
