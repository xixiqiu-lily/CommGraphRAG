from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from comm_graphrag.services.rag import RAGService

DEFAULT_EVAL_FILE = Path("data/evaluation/comm_qa_eval.json")
DEFAULT_REPORT = Path("data/evaluation/comm_rag_eval_report.csv")
DEFAULT_MD_REPORT = Path("data/evaluation/comm_rag_eval_report.md")


class EvalQuestion(BaseModel):
    id: str
    category: str
    question: str
    expected_keywords: list[str] = Field(default_factory=list)
    expected_graph_entities: list[str] = Field(default_factory=list)
    expected_relation_chains: list[list[str]] = Field(default_factory=list)
    expected_source_files: list[str] = Field(default_factory=list)


def _norm(text: str) -> str:
    return (text or "").lower().replace(" ", "")


def _coverage(answer: str, items: list[str]) -> float:
    if not items:
        return 0.0
    a = _norm(answer)
    hit = 0
    for item in items:
        if _norm(item) in a:
            hit += 1
    return round(hit / len(items), 4)


def _relation_chain_score(answer: str, chains: list[list[str]]) -> float:
    if not chains:
        return 0.0
    a = _norm(answer)
    scores = []
    for chain in chains:
        terms = [_norm(x) for x in chain if x]
        if not terms:
            continue
        entity_ratio = sum(1 for t in terms if t in a) / len(terms)
        if len(terms) <= 1:
            pair_ratio = entity_ratio
        else:
            pair_total = len(terms) - 1
            pair_hit = sum(1 for i in range(pair_total) if terms[i] in a and terms[i + 1] in a)
            pair_ratio = pair_hit / pair_total
        scores.append(0.5 * entity_ratio + 0.5 * pair_ratio)
    return round(sum(scores) / len(scores), 4) if scores else 0.0


def _source_diversity_score(sources: list[dict[str, Any]], expected_files: list[str]) -> float:
    if not expected_files:
        return 0.0
    source_text = _norm(" ".join(str(s.get("filename", "")) for s in sources))
    hit = 0
    for f in expected_files:
        name = _norm(Path(f).name)
        stem = _norm(Path(f).stem)
        if name in source_text or stem in source_text:
            hit += 1
    return round(hit / len(expected_files), 4)


def _final_score(keyword: float, entity: float, relation: float, source: float) -> float:
    return round(0.30 * keyword + 0.25 * entity + 0.30 * relation + 0.15 * source, 4)


class EvaluationService:
    def __init__(self):
        self.eval_path = DEFAULT_EVAL_FILE
        self.out_path = DEFAULT_REPORT
        self.md_path = DEFAULT_MD_REPORT
        self.rag = RAGService()

    def load_questions(self) -> list[EvalQuestion]:
        data = json.load(open(self.eval_path, encoding="utf-8"))
        return [EvalQuestion(**item) for item in data]

    def _ask(self, question: str, mode: str, top_k: int) -> dict[str, Any]:
        return self.rag.ask(question=question, mode=mode, top_k=top_k)

    def _score_one(self, result: dict[str, Any], q: EvalQuestion) -> dict[str, Any]:
        answer = result.get("answer", "")
        sources = result.get("sources", []) or []
        keyword = _coverage(answer, q.expected_keywords)
        entity = _coverage(answer, q.expected_graph_entities)
        relation = _relation_chain_score(answer, q.expected_relation_chains)
        source = _source_diversity_score(sources, q.expected_source_files)
        return {
            "answer": answer,
            "keyword_score": keyword,
            "entity_score": entity,
            "relation_chain_score": relation,
            "source_diversity_score": source,
            "final_score": _final_score(keyword, entity, relation, source),
            "source_count": len(sources),
            "graph_context_count": len(result.get("graph_context", []) or []),
            "latency_ms": result.get("latency_ms", 0.0),
        }

    def run(self, limit: int = 30, top_k: int = 5, save_csv: bool = True) -> dict[str, Any]:
        questions = self.load_questions()[:limit]
        rows = []

        for q in questions:
            results = {
                "vector": self._score_one(self._ask(q.question, mode="vector", top_k=top_k), q),
                "graph": self._score_one(self._ask(q.question, mode="graph", top_k=top_k), q),
                "hybrid": self._score_one(self._ask(q.question, mode="hybrid", top_k=top_k), q),
                "agent": self._score_one(self._ask(q.question, mode="agent", top_k=top_k), q),
            }
            row = {
                "id": q.id,
                "category": q.category,
                "question": q.question,
                "expected_keywords": " | ".join(q.expected_keywords),
                "expected_graph_entities": " | ".join(q.expected_graph_entities),
                "expected_relation_chains": " ; ".join([" -> ".join(c) for c in q.expected_relation_chains]),
                "expected_source_files": " | ".join(q.expected_source_files),
            }
            for mode, s in results.items():
                row[f"{mode}_keyword_score"] = s["keyword_score"]
                row[f"{mode}_entity_score"] = s["entity_score"]
                row[f"{mode}_relation_chain_score"] = s["relation_chain_score"]
                row[f"{mode}_source_diversity_score"] = s["source_diversity_score"]
                row[f"{mode}_final_score"] = s["final_score"]
                row[f"{mode}_source_count"] = s["source_count"]
                row[f"{mode}_graph_context_count"] = s["graph_context_count"]
                row[f"{mode}_latency_ms"] = s["latency_ms"]
                row[f"{mode}_answer"] = s["answer"]
            row["score_diff_hybrid_minus_vector"] = round(row["hybrid_final_score"] - row["vector_final_score"], 4)
            row["score_diff_agent_minus_vector"] = round(row["agent_final_score"] - row["vector_final_score"], 4)
            row["human_score_vector"] = ""
            row["human_score_graph"] = ""
            row["human_comment"] = ""
            rows.append(row)

        avg = self._avg_scores(rows)
        if save_csv and rows:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.out_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            self._write_markdown_report(rows, avg)

        return {
            "total": len(rows),
            "vector_avg_final_score": avg["vector"],
            "graph_avg_final_score": avg["graph"],
            "hybrid_avg_final_score": avg["hybrid"],
            "agent_avg_final_score": avg["agent"],
            "csv_path": str(self.out_path),
            "md_path": str(self.md_path),
            "rows": rows,
        }

    @staticmethod
    def _avg_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {"vector": 0.0, "graph": 0.0, "hybrid": 0.0, "agent": 0.0}
        return {
            mode: round(sum(float(r.get(f"{mode}_final_score", 0.0)) for r in rows) / len(rows), 4)
            for mode in ["vector", "graph", "hybrid", "agent"]
        }

    def _write_markdown_report(self, rows: list[dict[str, Any]], avg: dict[str, float]) -> None:
        lines = [
            "# Communication RAG Evaluation Report",
            "",
            f"Total questions: {len(rows)}",
            "",
            "## Average final score",
            "",
            "| Mode | Avg final score |",
            "|---|---:|",
        ]
        for mode in ["vector", "graph", "hybrid", "agent"]:
            lines.append(f"| {mode} | {avg[mode]:.4f} |")
        lines.extend([
            "",
            "## Per-question summary",
            "",
            "| ID | Category | Vector | Graph | Hybrid | Agent | Agent-Vector |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for r in rows:
            lines.append(
                f"| {r['id']} | {r['category']} | {r['vector_final_score']:.4f} | "
                f"{r['graph_final_score']:.4f} | {r['hybrid_final_score']:.4f} | "
                f"{r['agent_final_score']:.4f} | {r['score_diff_agent_minus_vector']:.4f} |"
            )
        self.md_path.write_text("\n".join(lines), encoding="utf-8")
