import argparse

from comm_graphrag.services.evaluator import DEFAULT_REPORT, EvaluationService


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    result = EvaluationService().run(
        limit=args.limit,
        top_k=args.top_k,
        save_csv=True,
    )

    total = result.get("total") or result.get("count") or args.limit
    csv_path = result.get("csv_path") or str(DEFAULT_REPORT)

    print(f"Finished {total} questions.")
    print(f"CSV report: {csv_path}")

    if "vector_avg_final_score" in result:
        print(f"Vector final score: {result['vector_avg_final_score']}")
    if "graph_avg_final_score" in result:
        print(f"GraphRAG final score: {result['graph_avg_final_score']}")
    if "vector_avg_keyword_score" in result:
        print(f"Vector keyword score: {result['vector_avg_keyword_score']}")
    if "graph_avg_keyword_score" in result:
        print(f"GraphRAG keyword score: {result['graph_avg_keyword_score']}")


if __name__ == "__main__":
    main()
