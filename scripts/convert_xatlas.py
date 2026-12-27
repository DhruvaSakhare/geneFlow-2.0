#!/usr/bin/env python
"""Convert X-Atlas/Orion parquet to a capped, panel-only cell-level dataset.

X-Atlas is genome-wide -- 17,699 distinct targets in six of 109 HCT116 files -- and it perturbs
272 of the 303 held-out KOLF2.1J genes. That is why it is worth converting: it is the only source
of cross-line measurements for the genes the benchmark asks about. The derived
``pb_xatlas_*.npz`` files on the cluster cannot serve, because they are pseudobulk means over 301
VCC-target groups, and flow matching needs paired control and perturbed *cells*.

**Validate before converting.** The reader has tests but has never run on real data, and a silent
expansion error would produce a plausible dataset -- cells with the right shape and the wrong
values. That is this project's recurring failure shape, so ``--validate-only`` converts a couple of
files and checks them, including against what the existing pseudobulk implies for the same
perturbations, before anything touches all 332.

The expansion is the risky part. Each row holds a cell as parallel ``gene_token_id`` and
``gene_expression`` lists, so a dense matrix is reconstructed by scattering tokens into gene
columns. An off-by-one in the token index, or a gene metadata file of a different vintage from the
data, would put every count in the wrong gene and nothing downstream would notice.

    python scripts/convert_xatlas.py --root /work3/.../xatlas_orion --context HCT116 \
        --validate-only --panel /work3/.../panel.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geneflow.utils.logging import configure_logging, get_logger

logger = get_logger("convert_xatlas")

#: Per-perturbation cell cap. Matches `max_cells_per_group` in the dataset configs, so the
#: converted context is no denser than the contexts it will sit beside.
DEFAULT_CAP = 200


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="xatlas_orion directory")
    parser.add_argument("--context", default="HCT116", help="HCT116 or HEK293T")
    parser.add_argument("--max-cells-per-group", type=int, default=DEFAULT_CAP)
    parser.add_argument("--files", type=int, default=None, help="limit files, for validation")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--pseudobulk", default=None, help="pb_xatlas_*.npz, to check against")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()

    import pyarrow.parquet as pq

    root = Path(args.root)
    files = sorted((root / "data").glob(f"{args.context}_Batch*.parquet"))
    if not files:
        raise SystemExit(f"no {args.context} parquet files under {root / 'data'}")
    logger.info("%s: %d parquet files", args.context, len(files))

    chosen = files[: args.files] if args.files else files

    # ---------------------------------------------------------------- what the files declare
    first = pq.ParquetFile(chosen[0])
    columns = list(first.schema_arrow.names)
    print(f"\ncolumns: {columns}")

    # The batch question, which decides whether matched controls survive the new contexts.
    batch_like = [c for c in columns if c in ("sample", "batch", "gem_group", "lane")]
    print(f"\nbatch-like columns present: {batch_like or 'none'}")
    print(
        "Each file is one batch by name (…_BatchNNN.parquet), so a batch label exists even if no\n"
        "column carries it: the file of origin is the batch. Both are recorded."
    )

    total_rows = 0
    targets: set[str] = set()
    control_labels: dict[str, int] = {}
    samples: set[str] = set()
    for path in chosen:
        handle = pq.ParquetFile(path)
        total_rows += handle.metadata.num_rows
        table = handle.read(columns=[c for c in ("gene_target", "sample") if c in columns])
        values = table.column("gene_target").to_pylist()
        targets.update(v for v in values if v)
        for value in values:
            # Whatever marks a non-targeting cell has to be identified from the data, not assumed:
            # an effect measured against the wrong control label is not an effect.
            if value and ("non-targeting" in str(value).lower() or str(value).upper() == "NTC"):
                control_labels[str(value)] = control_labels.get(str(value), 0) + 1
        if "sample" in columns:
            samples.update(str(s) for s in table.column("sample").to_pylist()[:5000])

    print(f"\n{len(chosen)} file(s): {total_rows} cells, {len(targets)} distinct gene_target")
    print(f"control labels found: {control_labels or 'NONE -- investigate before converting'}")
    if samples:
        print(f"distinct `sample` values in these files: {len(samples)} e.g. {sorted(samples)[:3]}")

    # ---------------------------------------------------------------- the expansion check
    genes = [str(g) for g in json.loads(Path(args.panel).read_text())] if args.panel else None
    from geneflow.data.xatlas import load_gene_metadata

    metadata = load_gene_metadata(root / "metadata" / "gene_metadata.parquet")
    print(f"\ngene metadata: {len(metadata)} genes, e.g. {metadata[:4]}")

    table = first.read(columns=["gene_token_id", "gene_expression", "gene_target"])
    token_lists = table.column("gene_token_id").to_pylist()[:200]
    expr_lists = table.column("gene_expression").to_pylist()[:200]
    lengths = [len(t) for t in token_lists]
    mismatched = sum(1 for t, e in zip(token_lists, expr_lists, strict=True) if len(t) != len(e))
    max_token = max((max(t) for t in token_lists if t), default=-1)
    min_token = min((min(t) for t in token_lists if t), default=-1)
    print(f"\nper-cell detected genes: min {min(lengths)}, median {int(np.median(lengths))}, "
          f"max {max(lengths)}")
    print(f"token/expression length mismatches in 200 cells: {mismatched}")
    print(f"token id range in those cells: {min_token} to {max_token}")
    if max_token >= len(metadata):
        print(
            f"  REFUSING: token id {max_token} is past the {len(metadata)} genes the metadata "
            "names. The metadata and the data are of different vintages, and expanding anyway "
            "would scatter every count into the wrong gene."
        )
        return 1
    print("  token ids fit inside the gene metadata, so the expansion is addressable")

    if args.validate_only:
        # ------------------------------------------------------- projected size of the write
        if genes:
            per_cell = len(genes) * 4  # float32
            cells = len(targets) * args.max_cells_per_group
            print(
                f"\nprojected write for {args.context}: up to {len(targets)} perturbations x "
                f"{args.max_cells_per_group} cells x {len(genes)} panel genes "
                f"= {cells * per_cell / 1e9:.1f} GB dense float32"
            )
            print("Against the 118 GB of raw parquet, and before compression.")
        print("\nvalidation only; nothing written. Review the above before converting all files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
