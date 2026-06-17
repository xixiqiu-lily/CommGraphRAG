from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from comm_graphrag.core.config import get_settings
from comm_graphrag.services.rag import RAGService

DEFAULT_EVAL_FILE = Path("data/evaluation/comm_qa_eval.json")
DEFAULT_REPORT = Path("data/evaluation/comm_rag_eval_report.csv")
DEFAULT_MD_REPORT = Path("data/evaluation/comm_rag_eval_report.md")
EVAL_MODES = ["vector", "graph", "hybrid", "agent"]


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


def _avg_source_field(sources: list[dict[str, Any]], field: str) -> float:
    if not sources:
        return 0.0
    return round(sum(float(s.get(field, 0.0) or 0.0) for s in sources) / len(sources), 4)


def _avg_row_field(rows: list[dict[str, Any]], field: str) -> float:
    if not rows:
        return 0.0
    return round(sum(float(r.get(field, 0.0) or 0.0) for r in rows) / len(rows), 4)


class EvaluationService:
    def __init__(self):
        self.eval_path = DEFAULT_EVAL_FILE
        self.out_path = DEFAULT_REPORT
        self.md_path = DEFAULT_MD_REPORT
        self.rag = RAGService()
        self._agent_service = None

    def load_questions(self) -> list[EvalQuestion]:
        data = json.load(open(self.eval_path, encoding="utf-8"))
        return [EvalQuestion(**item) for item in data]

    def _ask(self, question: str, mode: str, top_k: int) -> dict[str, Any]:
        if mode == "agent":
            if self._agent_service is None:
                from comm_graphrag.services.agent_graph import AgentGraphService

                self._agent_service = AgentGraphService(rag_service=self.rag)
            return self._agent_service.ask(question=question, mode=mode, top_k=top_k)
        return self.rag.ask(question=question, mode=mode, top_k=top_k)

    def _score_one(self, result: dict[str, Any], q: EvalQuestion) -> dict[str, Any]:
        answer = result.get("answer", "")
        sources = result.get("sources", []) or []
        source_count = len(sources)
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
            "source_count": source_count,
            "graph_context_count": len(result.get("graph_context", []) or []),
            "citation_count": len(result.get("citations", []) or []),
            "graph_path_count": len(result.get("graph_paths", []) or []),
            "routed_mode": result.get("routed_mode"),
            "empty_retrieval": source_count == 0,
            "avg_rerank_score": _avg_source_field(sources, "rerank_score"),
            "avg_source_score": _avg_source_field(sources, "score"),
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
                row[f"{mode}_citation_count"] = s["citation_count"]
                row[f"{mode}_graph_path_count"] = s["graph_path_count"]
                row[f"{mode}_routed_mode"] = s["routed_mode"]
                row[f"{mode}_empty_retrieval"] = s["empty_retrieval"]
                row[f"{mode}_avg_rerank_score"] = s["avg_rerank_score"]
                row[f"{mode}_avg_source_score"] = s["avg_source_score"]
                row[f"{mode}_latency_ms"] = s["latency_ms"]
                row[f"{mode}_answer"] = s["answer"]
            row["score_diff_hybrid_minus_vector"] = round(row["hybrid_final_score"] - row["vector_final_score"], 4)
            row["score_diff_agent_minus_vector"] = round(row["agent_final_score"] - row["vector_final_score"], 4)
            row["human_score_vector"] = ""
            row["human_score_graph"] = ""
            row["human_comment"] = ""
            rows.append(row)

        summary = self._build_summary(rows)
        avg = self._avg_scores(rows)
        if save_csv and rows:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.out_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            self._write_markdown_report(rows, summary, top_k)

        return {
            "total": len(rows),
            "vector_avg_final_score": avg["vector"],
            "graph_avg_final_score": avg["graph"],
            "hybrid_avg_final_score": avg["hybrid"],
            "agent_avg_final_score": avg["agent"],
            "csv_path": str(self.out_path),
            "md_path": str(self.md_path),
            "summary": summary,
            "rows": rows,
        }

    @staticmethod
    def _avg_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
        if not rows:
            return {"vector": 0.0, "graph": 0.0, "hybrid": 0.0, "agent": 0.0}
        return {
            mode: round(sum(float(r.get(f"{mode}_final_score", 0.0)) for r in rows) / len(rows), 4)
            for mode in EVAL_MODES
        }

    def _build_summary(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        overall_metrics = {mode: self._overall_metrics(rows, mode) for mode in EVAL_MODES}
        improvement_vs_vector = {
            mode: round(
                overall_metrics[mode]["avg_final_score"] - overall_metrics["vector"]["avg_final_score"],
                4,
            )
            for mode in ["graph", "hybrid", "agent"]
        }
        category_metrics = self._category_metrics(rows)
        agent_routed_mode_distribution = self._agent_routed_mode_distribution(rows)
        return {
            "overall_metrics": overall_metrics,
            "improvement_vs_vector": improvement_vs_vector,
            "category_metrics": category_metrics,
            "agent_routed_mode_distribution": agent_routed_mode_distribution,
        }

    @staticmethod
    def _overall_metrics(rows: list[dict[str, Any]], mode: str) -> dict[str, float]:
        total = len(rows)
        if total == 0:
            return {
                "avg_final_score": 0.0,
                "avg_keyword_score": 0.0,
                "avg_entity_score": 0.0,
                "avg_relation_chain_score": 0.0,
                "avg_source_diversity_score": 0.0,
                "avg_source_count": 0.0,
                "citation_hit_rate": 0.0,
                "empty_retrieval_rate": 0.0,
                "graph_path_hit_rate": 0.0,
                "avg_rerank_score": 0.0,
                "avg_source_score": 0.0,
                "avg_latency_ms": 0.0,
            }

        return {
            "avg_final_score": _avg_row_field(rows, f"{mode}_final_score"),
            "avg_keyword_score": _avg_row_field(rows, f"{mode}_keyword_score"),
            "avg_entity_score": _avg_row_field(rows, f"{mode}_entity_score"),
            "avg_relation_chain_score": _avg_row_field(rows, f"{mode}_relation_chain_score"),
            "avg_source_diversity_score": _avg_row_field(rows, f"{mode}_source_diversity_score"),
            "avg_source_count": _avg_row_field(rows, f"{mode}_source_count"),
            "citation_hit_rate": round(sum(1 for r in rows if int(r.get(f"{mode}_citation_count", 0)) > 0) / total, 4),
            "empty_retrieval_rate": round(sum(1 for r in rows if bool(r.get(f"{mode}_empty_retrieval"))) / total, 4),
            "graph_path_hit_rate": round(sum(1 for r in rows if int(r.get(f"{mode}_graph_path_count", 0)) > 0) / total, 4),
            "avg_rerank_score": _avg_row_field(rows, f"{mode}_avg_rerank_score"),
            "avg_source_score": _avg_row_field(rows, f"{mode}_avg_source_score"),
            "avg_latency_ms": _avg_row_field(rows, f"{mode}_latency_ms"),
        }

    @staticmethod
    def _category_metrics(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(str(row.get("category", "")), []).append(row)
        return {
            category: {
                mode: _avg_row_field(category_rows, f"{mode}_final_score")
                for mode in EVAL_MODES
            }
            for category, category_rows in sorted(grouped.items())
        }

    @staticmethod
    def _agent_routed_mode_distribution(rows: list[dict[str, Any]]) -> dict[str, int]:
        distribution: dict[str, int] = {}
        for row in rows:
            routed_mode = str(row.get("agent_routed_mode") or "unknown")
            distribution[routed_mode] = distribution.get(routed_mode, 0) + 1
        return dict(sorted(distribution.items()))

    def _write_markdown_report(self, rows: list[dict[str, Any]], summary: dict[str, Any], top_k: int) -> None:
        settings = get_settings()
        overall = summary["overall_metrics"]
        improvement = summary["improvement_vs_vector"]
        category_metrics = summary["category_metrics"]
        routed_distribution = summary["agent_routed_mode_distribution"]
        lines = [
            "# Communication RAG Evaluation Report",
            "",
            "## Evaluation config",
            "",
            f"- Total questions: {len(rows)}",
            f"- top_k: {top_k}",
            f"- eval file path: `{self.eval_path}`",
            f"- embedding provider / model / dim: `{settings.embedding_provider}` / `{settings.embedding_model}` / `{settings.embedding_dim}`",
            f"- rerank provider / model: `{settings.rerank_provider}` / `{settings.rerank_model}`",
            f"- report csv path: `{self.out_path}`",
            "",
            "## Overall metrics",
            "",
            "| Mode | Avg final score | Avg keyword score | Avg entity score | Avg relation chain score | Avg source diversity score | Avg source count | Citation hit rate | Empty retrieval rate | Graph path hit rate | Avg rerank score | Avg latency ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mode in EVAL_MODES:
            metrics = overall[mode]
            lines.append(
                f"| {mode} | {metrics['avg_final_score']:.4f} | {metrics['avg_keyword_score']:.4f} | "
                f"{metrics['avg_entity_score']:.4f} | {metrics['avg_relation_chain_score']:.4f} | "
                f"{metrics['avg_source_diversity_score']:.4f} | {metrics['avg_source_count']:.2f} | "
                f"{metrics['citation_hit_rate']:.4f} | {metrics['empty_retrieval_rate']:.4f} | "
                f"{metrics['graph_path_hit_rate']:.4f} | {metrics['avg_rerank_score']:.4f} | "
                f"{metrics['avg_latency_ms']:.2f} |"
            )
        lines.extend([
            "",
            "## Improvement vs vector",
            "",
            "| Comparison | Delta avg final score |",
            "|---|---:|",
        ])
        for mode in ["graph", "hybrid", "agent"]:
            lines.append(f"| {mode} - vector | {improvement[mode]:.4f} |")
        lines.extend([
            "",
            "## Category-level metrics",
            "",
            "| Category | Vector | Graph | Hybrid | Agent |",
            "|---|---:|---:|---:|---:|",
        ])
        for category, metrics in category_metrics.items():
            lines.append(
                f"| {category} | {metrics['vector']:.4f} | {metrics['graph']:.4f} | "
                f"{metrics['hybrid']:.4f} | {metrics['agent']:.4f} |"
            )
        lines.extend([
            "",
            "## Agent routed mode distribution",
            "",
            "| Routed mode | Count |",
            "|---|---:|",
        ])
        for routed_mode, count in routed_distribution.items():
            lines.append(f"| {routed_mode} | {count} |")
        lines.extend([
            "",
            "## Per-question summary",
            "",
            "| ID | Category | Vector | Graph | Hybrid | Agent | Hybrid-Vector | Agent-Vector |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for r in rows:
            lines.append(
                f"| {r['id']} | {r['category']} | {r['vector_final_score']:.4f} | "
                f"{r['graph_final_score']:.4f} | {r['hybrid_final_score']:.4f} | "
                f"{r['agent_final_score']:.4f} | {r['score_diff_hybrid_minus_vector']:.4f} | "
                f"{r['score_diff_agent_minus_vector']:.4f} |"
            )
        self.md_path.write_text("\n".join(lines), encoding="utf-8")
