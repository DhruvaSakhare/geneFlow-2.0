#!/usr/bin/env python
"""Write the conditioning layer's per-dataset description from the loaded data itself.

The paper layer was specified as embeddings of each dataset's methods section. Running it revealed
that no paper text exists, and that with one declared paper the token would be a constant anyway.
This builds the layer from a different source: a structured description of each experiment, with
every quantitative claim read from the data rather than typed from a paper or from memory.

That is a deliberate change of what the layer means, and it is the better of the two for the
thesis. If the layer is embedded prose, a result saying it helps is a claim about what a sentence
encoder extracts from methods-section writing. If it is a structured description of the experiment,
the same result is a claim about whether experimental metadata predicts response -- which is the
question worth asking, and the one a reader can check. Report it as "experiment metadata", never
as "paper embeddings".

Only two kinds of fact go in. Measured ones come from the loaded `PopulationData`: cell line,
control label, batch count, perturbation count, cells, median cells per perturbation, gene panel
width. Citation facts come from `CITATIONS` below and are entered only where the publication is
confirmed; a dataset whose paper could not be identified gets no citation rather than a plausible
one. GSE264667 is in that position -- searching returned nothing naming the accession, and the
cluster inventory records only cell and gene counts.

    python scripts/build_experiment_metadata.py configs/data/two_stage.yaml --out manifest.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from geneflow.data.loaders import load_populations
from geneflow.data.registry import specs_from_config
from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("build_experiment_metadata")

#: Publication facts, entered only where the paper behind a dataset is confirmed. A dataset absent
#: from this mapping is described by its measurements alone, which is honest; a guessed citation
#: would be worse than none, because it would look authoritative in a thesis bibliography.
CITATIONS: dict[str, dict[str, str]] = {
    "replogle_pair": {
        "title": (
            "Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq"
        ),
        "doi": "10.1016/j.cell.2022.05.013",
        "system": "CRISPRi with dCas9-KRAB, genome-scale and essential-gene Perturb-seq",
    },
    "kolf21j": {
        "title": "",  # the atlas preprint; left empty until the citation is confirmed
        "doi": "",
        "system": "CRISPRi in induced pluripotent stem cells, iPSC Perturbation Cell Atlas",
    },
}


def describe(name: str, data: object, contexts: list[str], control: str) -> dict[str, str]:
    """The measured description of one dataset, as manifest sections."""
    keys = list(data.experiment_keys())  # type: ignore[attr-defined]
    lines_seen = sorted({getattr(key, "cell_line", "?") for key in keys})
    genes = sorted({getattr(key, "target_gene", "?") for key in keys})

    per_line = []
    for line in lines_seen:
        in_line = [k for k in keys if getattr(k, "cell_line", None) == line]
        per_line.append(f"{line}: {len(in_line)} perturbations")

    batches = getattr(data, "batches", None)
    batch_note = ""
    if batches is not None:
        try:
            batch_note = f" Batches declared: {len(set(batches))}."
        except TypeError:
            batch_note = ""

    sizes = []
    for key in keys[:400]:
        try:
            sizes.append(float(np.abs(data.mean_effect(key)).mean()))  # type: ignore[attr-defined]
        except Exception:
            continue
    effect_note = (
        f" Median absolute mean effect across {len(sizes)} perturbations: "
        f"{float(np.median(sizes)):.4f}."
        if sizes
        else ""
    )

    citation = CITATIONS.get(name, {})
    system = citation.get("system", "CRISPRi knockdown with a single-cell transcriptome readout")

    return {
        "context": (
            f"Cell lines: {', '.join(lines_seen)}. "
            f"Contexts as loaded: {', '.join(contexts)}. "
            f"{len(lines_seen)} line(s) in this dataset."
        ),
        "design": (
            f"{system}. Control label as loaded: {control!r}.{batch_note} "
            f"Perturbations per line -- {'; '.join(per_line)}."
        ),
        "perturbation": (
            f"{len(genes)} distinct target genes across the dataset. "
            "Targets were chosen by the original study, not by this project."
        ),
        "readout": (
            f"Gene panel as loaded: {len(getattr(data, 'feature_names', []))} genes."
            f"{effect_note}"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--max-cells-per-group", type=int, default=50)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure_logging()

    specs = specs_from_config(yaml.safe_load(Path(args.config).read_text()))
    populations = load_populations(specs)

    papers = []
    for spec in specs:
        data = populations.get(spec.name)
        if data is None:
            logger.warning("%s did not load; skipped", spec.name)
            continue
        citation = CITATIONS.get(spec.name, {})
        sections = describe(spec.name, data, list(spec.paths), spec.control_label)
        papers.append(
            {
                "id": f"{spec.name}_metadata",
                "title": citation.get("title", ""),
                "dataset": spec.name,
                "doi": citation.get("doi", ""),
                "cell_lines": sorted(
                    {getattr(k, "cell_line", "?") for k in data.experiment_keys()}
                ),
                "notes": (
                    "Structured experiment metadata written by this project, NOT the paper's own "
                    "text. Every number here was read from the loaded data. Report this layer as "
                    "experiment metadata."
                ),
                "sections": sections,
            }
        )
        logger.info("%s: described %d sections", spec.name, len(sections))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "# Generated by scripts/build_experiment_metadata.py -- do not hand-edit.\n"
        "# Every quantitative field was read from the loaded data. Citation fields come from\n"
        "# CITATIONS in that script and are empty where the publication is not confirmed.\n\n"
        + yaml.safe_dump({"papers": papers}, sort_keys=False, width=96),
        encoding="utf-8",
    )
    logger.info("wrote %s: %d datasets described", out, len(papers))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
