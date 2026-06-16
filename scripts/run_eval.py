import argparse

from comm_graphrag.services.evaluator import DEFAULT_MD_REPORT, DEFAULT_REPORT, EvaluationService


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    result = EvaluationService().run(limit=args.limit, top_k=args.top_k, save_csv=True)

    print(f"Finished {result.get('total', args.limit)} questions.")
    print(f"CSV report: {result.get('csv_path') or DEFAULT_REPORT}")
    print(f"Markdown report: {result.get('md_path') or DEFAULT_MD_REPORT}")
    for mode in ["vector", "graph", "hybrid", "agent"]:
        key = f"{mode}_avg_final_score"
        if key in result:
            print(f"{mode} final score: {result[key]}")


if __name__ == "__main__":
    main()
