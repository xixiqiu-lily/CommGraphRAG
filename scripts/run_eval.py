import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from comm_graphrag.services.evaluator import DEFAULT_REPORT, EvaluationService


def main():
    parser = argparse.ArgumentParser(description="Run GraphRAG vs Vector RAG evaluation")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    result = EvaluationService().run(limit=args.limit, top_k=args.top_k, save_csv=True)
    print(f"Finished {result['total']} questions.")
    print(f"CSV report: {DEFAULT_REPORT}")
    for row in result["rows"]:
        print(
            f"{row['id']} {row['category']}: "
            f"vector={row['vector_keyword_score']:.2f}, graph={row['graph_keyword_score']:.2f}, "
            f"graph_ctx={row['graph_context_count']}"
        )


if __name__ == "__main__":
    main()
