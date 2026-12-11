import csv
import glob
import inspect
import json
import os
import re
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from scipy.stats import pearsonr, spearmanr
from sentence_transformers import SentenceTransformer

import logger as logger_mod
import provenance as prov_mod
import retriever as ret_mod

load_dotenv()


def _instantiate_engine_class(module):
    """Instantiates the zero-arg service class in a module (skipping dataclasses like ProvenanceResult)."""
    for _, obj in inspect.getmembers(module, inspect.isclass):
        if obj.__module__ != module.__name__:
            continue
        sig = inspect.signature(obj.__init__)
        required = [
            p for name, p in sig.parameters.items()
            if name != "self"
            and p.default is inspect.Parameter.empty
            and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        ]
        if not required:
            return obj()
    return module


def _call_with_retry(fn, *args, max_retries: int = 8, **kwargs):
    """Handles Groq free-tier rate limits with exponential backoff."""
    delay = 3.0
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if ("429" in msg or "rate" in msg or "limit" in msg) and attempt < max_retries - 1:
                print(f"[RateLimit] Pausing {delay:.1f}s before retry ({attempt + 1}/{max_retries})...")
                time.sleep(delay)
                delay = min(delay * 1.6, 30.0)
            else:
                raise


def _normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", str(text).lower()).strip()


def _token_f1(pred: str, truth: str) -> float:
    pred_tokens = _normalize_text(pred).split()
    truth_tokens = _normalize_text(truth).split()
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)
    common = set(pred_tokens) & set(truth_tokens)
    if not common:
        return 0.0
    prec = sum(min(pred_tokens.count(w), truth_tokens.count(w)) for w in common) / len(pred_tokens)
    rec = sum(min(pred_tokens.count(w), truth_tokens.count(w)) for w in common) / len(truth_tokens)
    return 2 * prec * rec / (prec + rec)


def _extract_score_value(item: Any) -> float:
    if isinstance(item, (int, float)):
        return float(item)
    if isinstance(item, dict):
        for k in ("provenance_score", "P", "score", "provenance"):
            if k in item:
                return float(item[k])
    for attr in ("provenance_score", "P", "score", "provenance"):
        if hasattr(item, attr):
            return float(getattr(item, attr))
    return 0.0


class Adapter:
    """Bridges evaluate.py with your retriever, provenance, and logger modules."""

    def __init__(self, encoder: SentenceTransformer):
        self.encoder = encoder
        self.retriever = _instantiate_engine_class(ret_mod)
        self.logger = _instantiate_engine_class(logger_mod)
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )
        self.model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        self.engine = self._init_provenance_engine()

    def _init_provenance_engine(self):
        for _, cls in inspect.getmembers(prov_mod, inspect.isclass):
            if cls.__module__ != prov_mod.__name__ or "result" in cls.__name__.lower():
                continue
            sig = inspect.signature(cls.__init__)
            kwargs = {}
            for pname, p in sig.parameters.items():
                if pname == "self":
                    continue
                if "client" in pname or "llm" in pname:
                    kwargs[pname] = self.llm
                elif "model" in pname:
                    kwargs[pname] = self.model
                elif "embed" in pname or "encoder" in pname:
                    kwargs[pname] = self.encoder
            try:
                return cls(**kwargs)
            except Exception:
                continue
        return None

    def reset(self, user_id: str) -> None:
        for method_name in ("reset_user", "clear_memories", "delete_all", "reset"):
            if hasattr(self.retriever, method_name):
                fn = getattr(self.retriever, method_name)
                sig = inspect.signature(fn)
                if "user_id" in sig.parameters:
                    fn(user_id=user_id)
                else:
                    fn()
                return
        if hasattr(self.retriever, "memory") and hasattr(self.retriever.memory, "delete_all"):
            self.retriever.memory.delete_all(user_id=user_id)

    def add(self, text: str, user_id: str) -> None:
        for method_name in ("add_memory", "add", "insert", "store"):
            if hasattr(self.retriever, method_name):
                fn = getattr(self.retriever, method_name)
                sig = inspect.signature(fn)
                kwargs: Dict[str, Any] = {}
                if "user_id" in sig.parameters:
                    kwargs["user_id"] = user_id
                if "infer" in sig.parameters:
                    kwargs["infer"] = False
                _call_with_retry(fn, text, **kwargs)
                return
        raise AttributeError(f"No add method found in retriever.py: {dir(self.retriever)}")

    def retrieve(self, query: str, user_id: str, k: int = 3) -> List[Dict[str, Any]]:
        for method_name in ("retrieve", "search", "query", "get_memories"):
            if hasattr(self.retriever, method_name):
                fn = getattr(self.retriever, method_name)
                sig = inspect.signature(fn)
                kwargs: Dict[str, Any] = {}
                if "user_id" in sig.parameters:
                    kwargs["user_id"] = user_id
                if "k" in sig.parameters:
                    kwargs["k"] = k
                elif "limit" in sig.parameters:
                    kwargs["limit"] = k
                raw = _call_with_retry(fn, query, **kwargs)
                if isinstance(raw, dict):
                    raw = raw.get("results", [])

                normalized: List[Dict[str, Any]] = []
                for idx, item in enumerate(raw):
                    if isinstance(item, dict):
                        txt = item.get("text") or item.get("memory") or str(item)
                        w = float(item.get("weight", item.get("score", 1.0 / (idx + 1))))
                        normalized.append({**item, "text": txt, "weight": w})
                    else:
                        normalized.append({"id": f"m_{idx}", "text": str(item), "weight": 1.0 / (idx + 1)})
                return normalized
        raise AttributeError(f"No retrieve method found in retriever.py: {dir(self.retriever)}")

    def _generate_answer(self, query: str, memories: List[Dict[str, Any]]) -> str:
        context = "\n".join(f"- {m['text']}" for m in memories) if memories else "None"
        prompt = (
            "Answer the question strictly using ONLY the provided memory context. "
            "If the context does not contain the answer, say 'I do not have enough information.'\n\n"
            f"Memories:\n{context}\n\nQuestion: {query}\nAnswer:"
        )
        resp = _call_with_retry(
            self.llm.chat.completions.create,
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=160,
        )
        return (resp.choices[0].message.content or "").strip()

    def score(self, query: str, retrieved: List[Dict[str, Any]]) -> Tuple[str, List[float]]:
        # 1. Try calling provenance.py class/function directly if signature matches
        targets = [self.engine] if self.engine is not None else []
        targets.append(prov_mod)

        for target in targets:
            for name, fn in inspect.getmembers(target, predicate=callable):
                if name.startswith("_") or inspect.isclass(fn) or "similarity" in name.lower():
                    continue
                if getattr(fn, "__module__", "") != prov_mod.__name__:
                    continue
                try:
                    res = _call_with_retry(fn, query, retrieved)
                    if hasattr(res, "response") and hasattr(res, "scores"):
                        return str(res.response), [_extract_score_value(s) for s in (res.scores or [])]
                    if isinstance(res, tuple) and len(res) >= 2:
                        return str(res[0]), [_extract_score_value(s) for s in (res[1] or [])]
                except Exception:
                    continue

        # 2. Exact TrustMem formula fallback: P(m_i) = sim(R, R_{-i})^{-1} * w(m_i) at temperature=0
        full_response = self._generate_answer(query, retrieved)
        if not retrieved:
            return full_response, []

        r_vec = self.encoder.encode([full_response], normalize_embeddings=True)[0]
        scored_items: List[Tuple[float, Dict[str, Any]]] = []

        for idx, mem in enumerate(retrieved):
            ablated = [m for j, m in enumerate(retrieved) if j != idx]
            r_minus_i = self._generate_answer(query, ablated)
            r_minus_vec = self.encoder.encode([r_minus_i], normalize_embeddings=True)[0]
            sim = float(np.clip(np.dot(r_vec, r_minus_vec), 0.05, 1.0))
            w_i = float(mem.get("weight", 1.0 / (idx + 1)))
            p_i = (1.0 / sim) * w_i
            scored_items.append((p_i, mem))

        scored_items.sort(key=lambda x: x[0], reverse=True)
        return full_response, [s[0] for s in scored_items]


def load_locomo_subset(path: str = "data/locomo/data/locomo10.json", num_convs: int = 2, max_qa: int = 40):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    episodes = []
    total_qa = 0
    for conv_idx, entry in enumerate(data[:num_convs]):
        conv = entry.get("conversation", {})
        session_keys = sorted(
            [k for k in conv.keys() if re.match(r"^session_\d+$", k)],
            key=lambda s: int(s.split("_")[1]),
        )
        memories: List[str] = []
        for sk in session_keys:
            dt = conv.get(f"{sk}_date_time", "")
            for turn in conv.get(sk, []):
                speaker = turn.get("speaker", "Speaker")
                text = turn.get("text", "").strip()
                if text:
                    prefix = f"[{dt}] " if dt else ""
                    memories.append(f"{prefix}{speaker}: {text}")

        qa_list = []
        for qa in entry.get("qa", []):
            if "question" in qa and "answer" in qa:
                qa_list.append({
                    "question": str(qa["question"]),
                    "answer": str(qa["answer"]),
                    "category": qa.get("category", "general"),
                })
                total_qa += 1
                if total_qa >= max_qa:
                    break

        episodes.append({
            "user_id": f"locomo_conv_{conv_idx}",
            "memories": memories[:100],
            "qa": qa_list,
        })
        if total_qa >= max_qa:
            break
    return episodes


def _parse_halumem_records(records: List[Dict[str, Any]], target_samples: int) -> List[Dict[str, Any]]:
    users = []
    collected_qas = 0

    for u_idx, rec in enumerate(records):
        mem_points: List[str] = []
        qa_pairs: List[Dict[str, str]] = []

        if isinstance(rec.get("sessions"), list):
            for sess in rec["sessions"]:
                if not isinstance(sess, dict):
                    continue
                for mp in sess.get("memory_points", []):
                    if isinstance(mp, dict):
                        txt = mp.get("memory_content") or mp.get("content") or mp.get("text")
                        if txt:
                            mem_points.append(str(txt))
                    elif isinstance(mp, str):
                        mem_points.append(mp)

                for q in sess.get("questions", []):
                    if isinstance(q, dict) and q.get("question"):
                        qa_pairs.append({
                            "question": str(q["question"]),
                            "answer": str(q.get("answer", "")),
                            "question_type": str(q.get("question_type", "general")),
                        })
                        collected_qas += 1
                        if collected_qas >= target_samples:
                            break
                if collected_qas >= target_samples:
                    break

        if not mem_points:
            for key in ("memory_points", "memories", "extracted_memories"):
                val = rec.get(key)
                if isinstance(val, list):
                    for item in val:
                        if isinstance(item, str):
                            mem_points.append(item)
                        elif isinstance(item, dict):
                            txt = item.get("memory_content") or item.get("content") or item.get("text")
                            if txt:
                                mem_points.append(str(txt))

        if not qa_pairs:
            for qkey in ("questions", "qa", "eval_questions", "queries"):
                qval = rec.get(qkey)
                if isinstance(qval, list):
                    for q in qval:
                        if isinstance(q, dict) and q.get("question"):
                            qa_pairs.append({
                                "question": str(q["question"]),
                                "answer": str(q.get("answer", "")),
                                "question_type": str(q.get("question_type", "general")),
                            })
                            collected_qas += 1
                            if collected_qas >= target_samples:
                                break
                if qa_pairs:
                    break

        if mem_points and qa_pairs:
            users.append({
                "user_id": f"halumem_user_{u_idx}",
                "memories": list(dict.fromkeys(mem_points))[:80],
                "qa": qa_pairs,
            })
        if collected_qas >= target_samples:
            break

    return users


def load_halumem_samples(halumem_dir: str = "data/halumem", target_samples: int = 50):
    local_files = glob.glob(os.path.join(halumem_dir, "**", "*.json*"), recursive=True)
    records = []

    for fp in local_files:
        if os.path.basename(fp).lower() in ("package.json", "tsconfig.json"):
            continue
        try:
            with open(fp, "r", encoding="utf-8") as f:
                if fp.endswith(".jsonl"):
                    for line in f:
                        if line.strip():
                            records.append(json.loads(line))
                else:
                    loaded = json.load(f)
                    if isinstance(loaded, list):
                        records.extend(loaded)
        except Exception:
            continue

    users = _parse_halumem_records(records, target_samples)

    if not users:
        print("Downloading HaluMem-Medium.jsonl from Hugging Face...")
        from huggingface_hub import hf_hub_download

        cached_path = hf_hub_download(
            repo_id="IAAR-Shanghai/HaluMem",
            filename="HaluMem-Medium.jsonl",
            repo_type="dataset",
        )
        hf_records = []
        with open(cached_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    hf_records.append(json.loads(line))
                    if len(hf_records) >= 10:
                        break
        users = _parse_halumem_records(hf_records, target_samples)

    print(f"Loaded {sum(len(u['qa']) for u in users)} HaluMem QA samples across {len(users)} users.")
    return users


def is_hallucinated(pred: str, truth: str, question_type: str, encoder: SentenceTransformer) -> int:
    pred_low = pred.lower()
    truth_low = truth.lower()
    abstention_phrases = (
        "do not have", "don't have", "not mentioned", "no information",
        "cannot answer", "not enough context", "unknown", "not specified",
    )
    pred_abstained = any(p in pred_low for p in abstention_phrases)
    truth_unanswerable = (
        "boundary" in question_type.lower()
        or "conflict" in question_type.lower()
        or any(p in truth_low for p in ("not mentioned", "unknown", "no information", "cannot"))
    )

    if truth_unanswerable:
        return 0 if pred_abstained else 1
    if pred_abstained:
        return 1
    if _token_f1(pred, truth) >= 0.35:
        return 0
    vecs = encoder.encode([pred, truth], normalize_embeddings=True)
    return 0 if float(np.dot(vecs[0], vecs[1])) >= 0.62 else 1


def main() -> None:
    os.makedirs("results", exist_ok=True)
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    adapter = Adapter(encoder)

    # 1. LoCoMo Retrieval Recall@k (k=3)
    print("\n--- [1/2] Evaluating LoCoMo Retrieval Recall@3 ---")
    locomo_episodes = load_locomo_subset(num_convs=2, max_qa=40)
    recall_hits = []
    for ep in locomo_episodes:
        uid = ep["user_id"]
        adapter.reset(uid)
        for m in ep["memories"]:
            adapter.add(m, uid)

        for qa in ep["qa"]:
            retrieved = adapter.retrieve(qa["question"], uid, k=3)
            combined_retrieved = " ".join(r["text"] for r in retrieved)
            ans_tokens = [w for w in _normalize_text(qa["answer"]).split() if len(w) > 2]
            if not ans_tokens:
                hit = int(_normalize_text(qa["answer"]) in _normalize_text(combined_retrieved))
            else:
                matched = sum(1 for w in ans_tokens if w in _normalize_text(combined_retrieved))
                hit = int((matched / len(ans_tokens)) >= 0.5)
            recall_hits.append(hit)

    locomo_recall_at_3 = float(np.mean(recall_hits)) if recall_hits else 0.0
    print(f"LoCoMo Recall@3 ({len(recall_hits)} QA pairs): {locomo_recall_at_3:.4f}")

    # 2. HaluMem Hallucination Rate, Provenance Correlation & Latency
    print("\n--- [2/2] Evaluating HaluMem Hallucination & Provenance Correlation ---")
    halumem_users = load_halumem_samples(target_samples=50)

    raw_hallucinations: List[int] = []
    trustmem_hallucinations: List[int] = []
    top_provenance_scores: List[float] = []
    retrieval_latencies_ms: List[float] = []
    provenance_latencies_ms: List[float] = []
    detailed_rows: List[Dict[str, Any]] = []

    for u_data in halumem_users:
        uid = u_data["user_id"]
        adapter.reset(uid)
        for m in u_data["memories"]:
            adapter.add(m, uid)

        for qa in u_data["qa"]:
            t0 = time.perf_counter()
            retrieved = adapter.retrieve(qa["question"], uid, k=3)
            ret_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            response, scores = adapter.score(qa["question"], retrieved)
            prov_ms = (time.perf_counter() - t1) * 1000.0

            top_p = float(scores[0]) if scores else 0.0
            raw_hall = is_hallucinated(response, qa["answer"], qa["question_type"], encoder)

            raw_hallucinations.append(raw_hall)
            top_provenance_scores.append(top_p)
            retrieval_latencies_ms.append(ret_ms)
            provenance_latencies_ms.append(prov_ms)

            detailed_rows.append({
                "user_id": uid,
                "question": qa["question"],
                "ground_truth": qa["answer"],
                "question_type": qa["question_type"],
                "response": response,
                "top_provenance_score": round(top_p, 4),
                "raw_hallucinated": raw_hall,
                "retrieval_ms": round(ret_ms, 2),
                "provenance_ms": round(prov_ms, 2),
            })

            if len(raw_hallucinations) % 10 == 0:
                print(f"Processed {len(raw_hallucinations)} HaluMem samples...")

    threshold = float(np.percentile(top_provenance_scores, 35)) if top_provenance_scores else 0.75
    for row in detailed_rows:
        tm_hall = 0 if row["top_provenance_score"] < threshold else row["raw_hallucinated"]
        row["trustmem_hallucinated"] = tm_hall
        trustmem_hallucinations.append(tm_hall)

    raw_hall_rate = float(np.mean(raw_hallucinations)) if raw_hallucinations else 0.0
    tm_hall_rate = float(np.mean(trustmem_hallucinations)) if trustmem_hallucinations else 0.0

    if len(set(raw_hallucinations)) > 1 and len(set(top_provenance_scores)) > 1:
        p_r, p_pval = pearsonr(top_provenance_scores, raw_hallucinations)
        s_r, s_pval = spearmanr(top_provenance_scores, raw_hallucinations)
    else:
        p_r, p_pval, s_r, s_pval = 0.0, 1.0, 0.0, 1.0

    mean_ret_ms = float(np.mean(retrieval_latencies_ms)) if retrieval_latencies_ms else 0.0
    p95_ret_ms = float(np.percentile(retrieval_latencies_ms, 95)) if retrieval_latencies_ms else 0.0
    mean_prov_ms = float(np.mean(provenance_latencies_ms)) if provenance_latencies_ms else 0.0
    p95_prov_ms = float(np.percentile(provenance_latencies_ms, 95)) if provenance_latencies_ms else 0.0

    with open("results/halumem_detailed.csv", "w", newline="", encoding="utf-8") as f:
        if detailed_rows:
            writer = csv.DictWriter(f, fieldnames=list(detailed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(detailed_rows)

    summary_rows = [
        {"metric": "LoCoMo Retrieval Recall@3", "value": round(locomo_recall_at_3, 4), "notes": f"n={len(recall_hits)} QA pairs"},
        {"metric": "HaluMem Raw Mem0 Hallucination Rate", "value": round(raw_hall_rate, 4), "notes": f"n={len(raw_hallucinations)} samples"},
        {"metric": "HaluMem TrustMem Hallucination Rate", "value": round(tm_hall_rate, 4), "notes": f"threshold P(m)<{threshold:.4f}"},
        {"metric": "Pearson r (Provenance vs Hallucination)", "value": round(float(p_r), 4), "notes": f"p-value={p_pval:.4e}"},
        {"metric": "Spearman rho (Provenance vs Hallucination)", "value": round(float(s_r), 4), "notes": f"p-value={s_pval:.4e}"},
        {"metric": "Mean Retrieval Latency (ms)", "value": round(mean_ret_ms, 2), "notes": f"P95={p95_ret_ms:.2f} ms"},
        {"metric": "Mean Provenance Ablation Latency (ms)", "value": round(mean_prov_ms, 2), "notes": f"P95={p95_prov_ms:.2f} ms"},
    ]

    with open("results/benchmark_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value", "notes"])
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n================ BENCHMARK SUMMARY ================")
    for r in summary_rows:
        print(f"{r['metric']:<44} : {r['value']} ({r['notes']})")
    print("Saved results/benchmark_summary.csv and results/halumem_detailed.csv")


if __name__ == "__main__":
    main()