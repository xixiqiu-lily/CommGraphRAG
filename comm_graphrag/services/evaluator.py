import csv
import json
from pathlib import Path
from typing import Any

from comm_graphrag.schemas.dto import EvalQuestion
from comm_graphrag.services.rag import RAGService


EVAL_FILE = Path("data/evaluation/comm_qa_eval.json")
DEFAULT_REPORT = Path("data/evaluation/graphrag_vector_eval_report.csv")


class EvaluationService:
    def load_questions(self) -> list[EvalQuestion]:
        data = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
        return [EvalQuestion(**item) for item in data]

    def run(self, limit: int = 20, top_k: int = 5, save_csv: bool = True) -> dict[str, Any]:
        questions = self.load_questions()[:limit]
        rag = RAGService()
        rows: list[dict[str, Any]] = []
        for q in questions:
            vector = rag.ask(q.question, mode="vector", top_k=top_k)
            graph = rag.ask(q.question, mode="graph", top_k=top_k)
            row = {
                "id": q.id,
                "category": q.category,
                "question": q.question,
                "expected_keywords": q.expected_keywords,
                "expected_graph_entities": q.expected_graph_entities,
                "vector_answer": vector["answer"],
                "graph_answer": graph["answer"],
                "vector_keyword_score": self.keyword_score(vector["answer"], q.expected_keywords),
                "graph_keyword_score": self.keyword_score(graph["answer"], q.expected_keywords),
                "vector_source_count": len(vector.get("sources", [])),
                "graph_source_count": len(graph.get("sources", [])),
                "graph_context_count": len(graph.get("graph_context", [])),
                "human_score_vector": "",
                "human_score_graph": "",
                "human_comment": "",
            }
            rows.append(row)
        if save_csv:
            self.save_rows(rows, DEFAULT_REPORT)
        return {"total": len(rows), "rows": rows}

    @staticmethod
    def keyword_score(answer: str, keywords: list[str]) -> float:
        if not keywords:
            return 0.0
        lower = answer.lower()
        hit = sum(1 for kw in keywords if kw.lower() in lower)
        return round(hit / len(keywords), 4)

    @staticmethod
    def save_rows(rows: list[dict[str, Any]], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = [
            "id", "category", "question", "expected_keywords", "expected_graph_entities",
            "vector_keyword_score", "graph_keyword_score", "vector_source_count", "graph_source_count",
            "graph_context_count", "human_score_vector", "human_score_graph", "human_comment",
            "vector_answer", "graph_answer",
        ]
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                out = dict(row)
                out["expected_keywords"] = ";".join(out.get("expected_keywords", []))
                out["expected_graph_entities"] = ";".join(out.get("expected_graph_entities", []))
                writer.writerow({k: out.get(k, "") for k in fields})
