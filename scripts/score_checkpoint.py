"""Score one trained checkpoint on named contexts, optionally over a named gene list.

This is what answers the project's own question: fine-tune on some of KOLF2.1J's perturbations and
predict the rest. The "rest" is the 303 novel genes that none of the public lines perturbs, named
rather than sampled, so pass that list with --target-genes.

Scoring the same checkpoint on a donor line as well is the forgetting diagnostic: if the donor
numbers survive the fine-tune, the freeze-versus-LoRA question does not need answering.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from geneflow.evaluation.evaluate import evaluate_context
from geneflow.utils.config import load_config
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger(__name__)

METRICS = ("discrimination", "delta_pearson", "delta_spearman", "de_jaccard_top100", "wasserstein")


def _gene_list(path: str | None) -> list[str] | None:
    if not path:
        return None
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict):
        for key in ("genes", "perturbations", "novel_usable"):
            if key in payload:
                payload = payload[key]
                break
    genes = [str(g) for g in payload]
    if not genes:
        raise ValueError(f"{path} carries no gene names")
    return genes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--context", action="append", required=True, help="repeatable")
    parser.add_argument("--target-genes", default=None, help="a .json list; defaults to all")
    parser.add_argument("--n-cells", type=int, default=100)
    parser.add_argument("--max-perturbations", type=int, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    configure_logging()
    cfg = load_config(args.config)
    genes = _gene_list(args.target_genes)
    if genes:
        logger.info("scoring over %d named genes from %s", len(genes), args.target_genes)

    rows = []
    for context in args.context:
        logger.info("scoring %s on %s", Path(args.checkpoint).name, context)
        # Named genes are passed only to the context they were derived for. A donor line does not
        # carry the KOLF-derived novel set, and asking for it there would score nothing.
        scores = evaluate_context(
            args.checkpoint,
            cfg,
            context,
            target_genes=genes,
            n_cells=args.n_cells,
            max_perturbations=args.max_perturbations,
        )
        rows.append({"context": context, **scores})
        logger.info(
            "%s: discrimination %.4f over %d perturbations",
            context,
            scores.get("discrimination", float("nan")),
            int(scores.get("n_perturbations", 0)),
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"checkpoint": args.checkpoint, "scores": rows}, indent=2)
    )

    print()
    header = f"{'context':<24}" + "".join(f"{m:>20}" for m in METRICS)
    print(header)
    for row in rows:
        print(
            f"{row['context']:<24}"
            + "".join(f"{row.get(m, float('nan')):>20.4f}" for m in METRICS)
        )
    print()
    print("lower discrimination is better; 0.5 is chance")


if __name__ == "__main__":
    main()
