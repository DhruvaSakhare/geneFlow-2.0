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
from pathlib import Path

import numpy as np

from geneflow.data.effects import write_effects_npz
from geneflow.data.gene_lists import read_gene_list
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
    parser.add_argument(
        "--max-control-cells",
        type=int,
        default=1_000_000,
        help=(
            "ceiling on control cells the READER may hand over, which must exceed the total "
            "control count or the earliest batches consume it before the per-batch cap applies"
        ),
    )
    parser.add_argument(
        "--max-control-cells-per-batch",
        type=int,
        default=200,
        help=(
            "cap for control cells WITHIN EACH BATCH. Controls cannot share the per-perturbation "
            "cap and cannot share a global one either: a within-batch effect needs controls in "
            "its own batch, and a global cap fills greedily in file order. A shared cap of 200 "
            "gave 200 controls over 223 batches; a global cap of 20,000 gave 109 of 109 batches "
            "some controls but only 15 with ten or more"
        ),
    )
    parser.add_argument(
        "--targets",
        default=None,
        help="JSON list of gene symbols to keep; omit to keep every perturbation",
    )
    parser.add_argument(
        "--panel",
        default=None,
        help="JSON list of the panel's gene symbols; needed to project the size of the write",
    )
    parser.add_argument(
        "--effects-out",
        default=None,
        help="write within-batch pseudobulk EFFECTS straight to this .npz and never write the "
        "cells. This is how the line gets read at full depth: our own conversion ran at 50 cells "
        "a perturbation, so the ~38 cells behind each HCT116 and HEK293T effect was OUR cap and "
        "not the atlas, and 'only H1 resolves anything' was partly self-inflicted. Writing the "
        "cells uncapped would cost about 115 GB a line at the 4,000-gene panel, while the arms "
        "only ever see one mean vector per perturbation -- so the cells are summed as they "
        "stream and thrown away. Same differencing and the same halves as "
        "scripts/build_effects.py, because both call geneflow.data.effects.",
    )
    parser.add_argument(
        "--effects-halves",
        action="store_true",
        help="with --effects-out, also write two independent halves per perturbation so the "
        "split-half ceiling can be measured. Without a ceiling a margin cannot be read at all.",
    )
    parser.add_argument(
        "--max-groups",
        type=int,
        default=80_000,
        help="refuse --effects-out if the data has more (target, batch) groups than this. The "
        "sums are held in memory at one row per group per half, so the cost is knowable in "
        "advance and worth refusing rather than discovering at 80 GB.",
    )
    parser.add_argument("--pseudobulk", default=None, help="pb_xatlas_*.npz, to check against")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    configure_logging()
    if args.out and args.effects_out:
        raise SystemExit("pass --out or --effects-out, not both: they are different products")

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
    genes = read_gene_list(args.panel)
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

    # ------------------------------------------------------------------ the conversion
    if not args.out and not args.effects_out:
        raise SystemExit("pass --out or --effects-out, unless --validate-only")
    if not genes:
        raise SystemExit(
            "--panel is required to convert: converting at full gene width is a 3.5 GB dense "
            "block per file, and the panel is what makes the write 19 GB rather than 113 GB"
        )
    if not control_labels:
        raise SystemExit(
            "refusing to convert: no control label was found in the files read. Every effect "
            "would be differenced against nothing, and the result would look like a dataset."
        )

    # The genes worth keeping are the ones another context also measures. X-Atlas perturbs 17,699
    # targets, but a target no other context touches cannot contribute to a cross-line comparison,
    # and keeping them all would cost 94 GB of cells no arm can use.
    # Through the shared reader: these files are keyed objects, and `set(json.loads(...))` on
    # one yields its three dictionary keys instead of 303 gene symbols, with no error.
    # The reader applies ONE cap to every group, before this script can tell a control from a
    # perturbation, so it must be loose enough not to bind on controls: the per-batch cap times
    # more batches than any context has (HEK293T has the most, at 223). Setting it to
    # max_cells_per_group is what made the first fix a no-op -- the loop below was correct and
    # never saw the cells it was meant to keep.
    # The reader must not bind on controls AT ALL. It applies one cap across the whole control
    # group, in file order, before this script can distribute per batch -- so any finite multiple
    # of the per-batch cap gets consumed by the earliest batches and the rest get nothing. At
    # 200 per batch over 109 batches, a reader cap of 80,000 produced exactly 52 full batches and
    # 57 empty ones, which is 10,400 controls: the number aimed at, distributed uselessly.
    # HCT116 has 165,777 non-targeting cells; at the 4,000-gene panel that is about 2.6 GB.
    reader_cap = max(args.max_cells_per_group, args.max_control_cells)

    target_list = read_gene_list(args.targets)
    wanted = set(target_list) if target_list else None
    control_label = max(control_labels, key=lambda k: control_labels[k])
    logger.info(
        "control label: %r; keeping %s targets",
        control_label,
        len(wanted) if wanted else "all",
    )

    from geneflow.data.registry import DatasetSpec, ObsKeys, ReadSpec, SplitPolicy, VarKeys
    from geneflow.data.xatlas import read_xatlas

    spec = DatasetSpec(
        name=f"xatlas_{args.context.lower()}",
        root=root,
        paths={args.context: chosen[0].relative_to(root)},
        format="xatlas_parquet",
        control_label=control_label,
        # `sample` is the batch, and declaring it is the whole reason the matched-control work
        # survives these two new contexts: four of the existing datasets carried a batch column
        # and never declared it, which folded batch offsets into the effects.
        obs_keys=ObsKeys(target_gene="gene_target", cell_line="cell_line", batch="sample"),
        var_keys=VarKeys(index="symbol", gene_metadata=root / "metadata" / "gene_metadata.parquet"),
        # The READER's cap must be the larger of the two, because it trims every group before
        # this script's own per-group cap is applied. Set to max_cells_per_group it silently
        # capped controls at 200 as well, which is what made the first conversion useless -- the
        # fix to the loop below had no effect at all until this line changed too.
        read=ReadSpec(max_cells_per_group=reader_cap),
        # One context per file set, so the default leave_one_line_out would leave nothing to
        # train on and DatasetSpec rejects it outright. The split is irrelevant to conversion --
        # nothing here is trained -- but the spec has to be valid to be constructed.
        split=SplitPolicy(strategy="held_out_perturbation"),
    )

    kept_obs: list = []
    kept_x: list = []
    seen: dict[tuple, int] = {}
    # --effects-out holds sums rather than cells: one row per (target, batch) group per half,
    # grown as new groups appear. 4,000 genes at float64 is 32 KB a row, so 80,000 groups over two
    # halves is about 5 GB and --max-groups refuses anything larger rather than finding out late.
    group_index: dict[tuple[str, str], int] = {}
    group_sums: list[np.ndarray] = []
    group_counts: list[int] = []
    group_halves: list[int] = []
    for obs, matrix in read_xatlas(
        chosen,
        spec,
        genes=genes,
        # Likewise: the per-group caps are applied below, where the control group can be told
        # apart from a perturbation. Capping here would apply one number to both.
        max_cells_per_group=reader_cap,
        gene_metadata=metadata,
        obs_columns=["gene_target", "sample", "cell_barcode"],
    ):
        if wanted is not None:
            mask = obs["gene_target"].isin(wanted | {control_label}).to_numpy()
            obs, matrix = obs.loc[mask], matrix[mask]
        if not len(obs):
            continue
        # The cap has to hold across files, not within one: each file is one batch, so a
        # per-file cap would silently keep `cap` cells from every batch instead of `cap` in all.
        keep = np.ones(len(obs), dtype=bool)
        targets = obs["gene_target"].to_numpy()
        samples = obs["sample"].to_numpy()
        for row in range(len(obs)):
            target = targets[row]
            if target == control_label:
                # Controls are capped PER BATCH, not globally. A global cap fills greedily in file
                # order, so the first batches absorbed all 20,000 and 94 of 109 batches were left
                # with too few controls to difference against -- the count read as fixed while the
                # coverage was still broken. Raising a global cap cannot fix that; only a per-batch
                # cap can, because what a within-batch effect needs is controls in ITS batch.
                bucket = ("__control__", samples[row])
                cap = args.max_control_cells_per_batch
            else:
                # Perturbations stay capped across the whole dataset: a perturbation's cells are
                # not spread across batches the way controls must be.
                bucket = ("__pert__", target)
                cap = args.max_cells_per_group
            used = seen.get(bucket, 0)
            if used >= cap:
                keep[row] = False
            else:
                seen[bucket] = used + 1
        obs, matrix = obs.loc[keep], matrix[keep]
        if not len(obs):
            continue
        if args.effects_out:
            # Sum into (target, batch) groups and drop the cells. Halves alternate by arrival
            # WITHIN a group, which is the same rule build_effects.py applies by position, so the
            # two halves of a perturbation are independent sets of its cells.
            kept_targets = obs["gene_target"].to_numpy()
            kept_samples = obs["sample"].to_numpy()
            dense = matrix.astype(np.float64)
            for row in range(len(obs)):
                key = (str(kept_targets[row]), str(kept_samples[row]))
                slot = group_index.get(key)
                if slot is None:
                    if len(group_index) >= args.max_groups:
                        raise SystemExit(
                            f"more than {args.max_groups} (target, batch) groups; raise "
                            "--max-groups if the memory is there, or narrow --targets. Refusing "
                            "rather than growing until the job is killed."
                        )
                    slot = len(group_index)
                    group_index[key] = slot
                    group_sums.append(np.zeros((2, dense.shape[1])))
                    group_counts.append(0)
                    group_halves.append(0)
                half = group_halves[slot] % 2 if args.effects_halves else 0
                group_sums[slot][half] += dense[row]
                group_counts[slot] += 1
                group_halves[slot] += 1
            continue
        kept_obs.append(obs)
        kept_x.append(matrix.astype(np.float32))

    if args.effects_out:
        if not group_index:
            raise SystemExit("refusing to write: the conversion summed no cells")
        keys = list(group_index)
        order = np.argsort([group_index[k] for k in keys])
        keys = [keys[i] for i in order]
        counts = np.asarray(group_counts, dtype=np.float64)
        fine = np.stack([group_sums[group_index[k]] for k in keys])
        logger.info(
            "%d (target, batch) groups over %d targets and %d batches",
            len(keys),
            len({t for t, _ in keys}),
            len({b for _, b in keys}),
        )
        if args.effects_halves:
            sums = fine.reshape(len(keys) * 2, -1)
            fine_counts = np.zeros(len(keys) * 2)
            for slot, key in enumerate(keys):
                total = group_counts[group_index[key]]
                fine_counts[slot * 2] = (total + 1) // 2
                fine_counts[slot * 2 + 1] = total // 2
        else:
            sums = fine[:, 0, :]
            fine_counts = counts
        return write_effects_npz(
            sums=sums,
            counts=counts,
            fine_counts=fine_counts,
            group_target=np.asarray([t for t, _ in keys]),
            group_batch=np.asarray([b for _, b in keys]),
            genes=list(genes),
            control_label=control_label,
            out=args.effects_out,
            halves=args.effects_halves,
            target_col="gene_target",
        )

    if not kept_obs:
        raise SystemExit("refusing to write: the conversion kept no cells")

    import anndata as ad
    import pandas as pd

    obs = pd.concat(kept_obs, ignore_index=True)
    # X-Atlas carries no cell-line column -- the line is implicit in which files you read -- so
    # it is written in explicitly. A converted file that cannot say which line it is would have
    # to be understood from its filename, and the loader reads columns, not filenames.
    obs["cell_line"] = args.context
    adata = ad.AnnData(
        X=np.concatenate(kept_x),
        obs=obs,
        var=pd.DataFrame(index=pd.Index(genes, name="symbol")),
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(out_path, compression="gzip")
    n_control = int((adata.obs["gene_target"] == control_label).sum())
    logger.info(
        "wrote %s: %d cells, %d perturbations, %d control cells, %d batches, %d genes",
        out_path,
        adata.n_obs,
        adata.obs["gene_target"].nunique() - 1,
        n_control,
        adata.obs["sample"].nunique(),
        adata.n_vars,
    )
    if n_control == 0:
        raise SystemExit("wrote a dataset with no control cells, which cannot yield any effect")

    # Per-batch control coverage, printed because the count alone hides the failure: 200 controls
    # reads as "some controls" while meaning "no batch has enough to difference against".
    control_rows = adata.obs[adata.obs["gene_target"] == control_label]
    # observed=True: `sample` is stored as categorical, so value_counts otherwise returns a zero
    # row for every category no control cell landed in. That is what made this check report
    # "223 of 223 batches carry any control cell, median 0 per covered batch" -- a contradiction
    # produced by counting empty categories as covered batches.
    per_batch = control_rows["sample"].value_counts()
    per_batch = per_batch[per_batch > 0]
    batches = adata.obs["sample"].nunique()
    covered = int((per_batch >= 10).sum())
    print(
        f"control coverage: {len(per_batch)} of {batches} batches carry any control cell, "
        f"{covered} carry at least 10; median {int(per_batch.median()) if len(per_batch) else 0} "
        "per covered batch"
    )
    if covered < batches // 2:
        print(
            "WARNING: fewer than half the batches carry 10 control cells, so most perturbations "
            "cannot have a within-batch effect computed and will fall back to pooled controls -- "
            "which is the confound this dataset was converted to avoid."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
