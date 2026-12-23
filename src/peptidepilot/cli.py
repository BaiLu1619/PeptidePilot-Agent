"""Command-line interface for PeptidePilot Agent."""
from __future__ import annotations

import argparse
import json

from peptidepilot.agent.loop import PeptidePilotAgent
from peptidepilot.schemas import DesignRequest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="peptidepilot", description="ReAct 抗菌肽设计 Agent")
    sub = parser.add_subparsers(dest="cmd", required=True)

    design = sub.add_parser("design", help="运行一次设计任务")
    design.add_argument("prompt", help="中文或英文设计需求")
    design.add_argument("--provider", choices=("auto", "rules", "openai"), default="auto")
    design.add_argument("--backend", choices=("auto", "amp-diffusion", "esm2", "bb-amp"), default=None)
    design.add_argument("--json", action="store_true")

    serve = sub.add_parser("serve", help="启动网页和 REST API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("peptidepilot.api:app", host=args.host, port=args.port, log_level="info")
        return

    result = PeptidePilotAgent().run(
        DesignRequest(prompt=args.prompt, provider=args.provider, generator_backend=args.backend)
    )
    if args.json:
        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return
    print(result.summary)
    print(f"run_id={result.run_id} provider={result.provider} backend={result.constraints.generator_backend}")
    print("trace:")
    for event in result.trace:
        label = event.tool or event.kind
        print(f"  [{event.kind}] {label}: {event.content}")
    print("candidates:")
    for item in result.candidates:
        mark = "PASS" if item.constraint_satisfied else "REVIEW"
        pareto = " Pareto" if item.pareto_front else ""
        print(
            f"  #{item.rank} {item.sequence} amp={item.scores['amp_score']:.3f} "
            f"hemo={item.scores['hemolysis_risk']:.3f} tox={item.scores['toxicity_risk']:.3f} {mark}{pareto}"
        )


if __name__ == "__main__":
    main()
