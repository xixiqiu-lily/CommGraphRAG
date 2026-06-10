import csv
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from comm_graphrag.services.rag import RAGService

DEFAULT_EVAL_FILE = Path("data/evaluation/comm_qa_eval.json")
DEFAULT_REPORT = Path("data/evaluation/graphrag_vector_eval_report.csv")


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
    """
    A soft relation-chain score.
    Full credit for a chain if all entities appear in the answer.
    Partial credit if adjacent pairs appear.
    """
    if not chains:
        return 0.0

    a = _norm(answer)
    scores = []

    for chain in chains:
        terms = [_norm(x) for x in chain if x]
        if not terms:
            continue

        present = [t for t in terms if t in a]
        entity_ratio = len(present) / len(terms)

        if len(terms) <= 1:
            pair_ratio = entity_ratio
        else:
            pair_total = len(terms) - 1
            pair_hit = 0
            for i in range(pair_total):
                if terms[i] in a and terms[i + 1] in a:
                    pair_hit += 1
            pair_ratio = pair_hit / pair_total

        scores.append(0.5 * entity_ratio + 0.5 * pair_ratio)

    if not scores:
        return 0.0
    return round(sum(scores) / len(scores), 4)


def _source_diversity_score(sources: list[dict[str, Any]], expected_files: list[str]) -> float:
    if not expected_files:
        return 0.0

    source_text = " ".join(str(s.get("filename", "")) for s in sources)
    source_text = _norm(source_text)

    hit = 0
    for f in expected_files:
        name = _norm(Path(f).name)
        stem = _norm(Path(f).stem)
        if name in source_text or stem in source_text:
            hit += 1

    return round(hit / len(expected_files), 4)


def _final_score(keyword: float, entity: float, relation: float, source: float) -> float:
    return round(
        0.30 * keyword +
        0.25 * entity +
        0.30 * relation +
        0.15 * source,
        4
    )


class EvaluationService:
    def __init__(self):
        self.eval_path = DEFAULT_EVAL_FILE
        self.out_path = DEFAULT_REPORT
        self.rag = RAGService()

    def load_questions(self) -> list[EvalQuestion]:
        data = json.load(open(self.eval_path, encoding="utf-8"))
        return [EvalQuestion(**item) for item in data]

    def _ask(self, question: str, mode: str, top_k: int) -> dict[str, Any]:
        # RAGService.ask(question: str, mode: str = "graph", top_k: int = 5) -> dict
        return self.rag.ask(question=question, mode=mode, top_k=top_k)

    def run(self, limit: int = 30, top_k: int = 5, save_csv: bool = True) -> dict[str, Any]:
        questions = self.load_questions()[:limit]
        rows = []

        for q in questions:
            vector_result = self._ask(q.question, mode="vector", top_k=top_k)
            graph_result = self._ask(q.question, mode="graph", top_k=top_k)

            vector_answer = vector_result.get("answer", "")
            graph_answer = graph_result.get("answer", "")

            vector_sources = vector_result.get("sources", []) or []
            graph_sources = graph_result.get("sources", []) or []

            vector_keyword = _coverage(vector_answer, q.expected_keywords)
            graph_keyword = _coverage(graph_answer, q.expected_keywords)

            vector_entity = _coverage(vector_answer, q.expected_graph_entities)
            graph_entity = _coverage(graph_answer, q.expected_graph_entities)

            vector_relation = _relation_chain_score(vector_answer, q.expected_relation_chains)
            graph_relation = _relation_chain_score(graph_answer, q.expected_relation_chains)

            vector_source = _source_diversity_score(vector_sources, q.expected_source_files)
            graph_source = _source_diversity_score(graph_sources, q.expected_source_files)

            vector_final = _final_score(vector_keyword, vector_entity, vector_relation, vector_source)
            graph_final = _final_score(graph_keyword, graph_entity, graph_relation, graph_source)

            rows.append({
                "id": q.id,
                "category": q.category,
                "question": q.question,
                "expected_keywords": " | ".join(q.expected_keywords),
                "expected_graph_entities": " | ".join(q.expected_graph_entities),
                "expected_relation_chains": " ; ".join([" -> ".join(c) for c in q.expected_relation_chains]),
                "expected_source_files": " | ".join(q.expected_source_files),

                "vector_keyword_score": vector_keyword,
                "graph_keyword_score": graph_keyword,
                "vector_entity_score": vector_entity,
                "graph_entity_score": graph_entity,
                "vector_relation_chain_score": vector_relation,
                "graph_relation_chain_score": graph_relation,
                "vector_source_diversity_score": vector_source,
                "graph_source_diversity_score": graph_source,
                "vector_final_score": vector_final,
                "graph_final_score": graph_final,
                "score_diff_graph_minus_vector": round(graph_final - vector_final, 4),

                "vector_source_count": len(vector_sources),
                "graph_source_count": len(graph_sources),
                "human_score_vector": "",
                "human_score_graph": "",
                "human_comment": "",

                "vector_answer": vector_answer,
                "graph_answer": graph_answer,
            })

        if save_csv:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.out_path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        vector_avg = sum(r["vector_final_score"] for r in rows) / len(rows)
        graph_avg = sum(r["graph_final_score"] for r in rows) / len(rows)

        return {
            "count": len(rows),
            "vector_avg_final_score": round(vector_avg, 4),
            "graph_avg_final_score": round(graph_avg, 4),
            "csv_path": str(self.out_path),
            "rows": rows,
        }
