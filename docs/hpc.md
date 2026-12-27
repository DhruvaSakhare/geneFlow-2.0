# Running on DTU GBAR

Everything lives in `scripts/hpc/`; settings are in `scripts/hpc/config.sh`.

```bash
sh scripts/hpc/connect.sh       # log in once, by hand; the other scripts reuse the connection
sh scripts/hpc/sync.sh          # copy the working tree to the cluster (submit.sh does this too)
sh scripts/hpc/setup_env.sh     # build the environment from requirements.lock (--recreate to redo)
sh scripts/hpc/submit.sh check  # five-minute job: print the resolved config and exit
sh scripts/hpc/submit.sh train --held-out-line K562 --dry-run   # look first, then drop --dry-run
```

After changing dependencies in `pyproject.toml`: `sh scripts/hpc/lock.sh`, `sync.sh`, `setup_env.sh`.

## Before any scored run: the preflight

```bash
sh scripts/hpc/submit.sh preflight      # as a batch job
a100sh                                  # or interactively, which is usually faster
```

Run this before submitting anything whose numbers you intend to read. It trains both stages over
the **real** `/work3` files at 20 cells a group, fine-tunes, scores a handful of perturbations, and
asserts the three things that produced wrong-but-plausible numbers on 2026-12-27:

1. both stages load the same datasets in the same units (`log1p`, `zscore_against_ntc`,
   `target_sum`), so a basis fitted in one is not reused in the other;
2. the scored split is the named held-out set, not whatever the default split drew;
3. the conditioning tokens alive at scoring time are the ones the config declares, with the
   fine-tune's own context covered rather than zero-filled and masked.

It prints no metric. The slice is far too small to score and a smoke test that looks like a result
is worse than none. It exits 2 and says what it expected on any failure.

Synthetic fixtures are deliberately not used: all three bugs came from the units in a config, the
branch a split took and what a checkpoint carried, none of which a fake dataset exercises.

## Which queue

| Use | Where | Why |
| --- | --- | --- |
| The preflight, and debugging | `a100sh` (queue `gpua100i`) | Essentially no queue — 0 pending when measured, against 1,193 on batch `gpua100`. It dies with the shell, so it is only for work you are watching. It rejects `-W` outright: `walltime not supported!` |
| Scored runs, sweeps, anything unattended | batch | Survives the SSH tunnel dropping, which it has done twice |
| A short batch job | `gpuv100` over `gpua100` | 3.3:1 pending against 11:1 when measured, open to all users, and the training is plain fp32 — no `bfloat16`, `autocast` or `tf32` anywhere in `src/`, so nothing here needs Ampere |

`gpuh100` has the best contention on the board and its `USERS` list does not include this account.
Measured on a Sunday morning; recheck with `bqueues` rather than trusting these ratios.

## Cluster layout

All under `/work3/s225191/geneflow2`, created by these scripts:

| Path | Contents |
| --- | --- |
| `code/` | mirror of the working tree; edits made here are overwritten by the next sync |
| `venv/`, `python/`, `.uv-cache/` | Python 3.11, torch cu126, and the download cache |
| `data/`, `checkpoints/`, `runs/` | never touched by sync, except `data/papers/manifest.yaml` |
| `logs/` | job output; `logs/submitted/` has the exact script of every submission |

## Facts checked on the cluster, 2026-12-26

- `gpua100`: 72 h maximum wall time, 15 min default. Nodes have 32 cores and 2 A100s, 40 GB or 80 GB.
- LSF's memory request is per core, so `-n 8` with `mem=16GB` asks for 128 GB.
- `/work3` quota: 651 GiB of 1 TiB used.
- `/work3/s225191/miniforge3` no longer exists, so the environment is a uv venv.

## Datasets already on the cluster

Under `/work3/s225191/vcc/data`. Surveyed read-only, by sampling slices of `X`. Every matrix below
looks like raw counts (non-negative integers); none is log-normalised or z-scored.

| Line | File | Cells x genes | Perturbation column | Control label (cells) | `var` index |
| --- | --- | --- | --- | --- | --- |
| K562 essential | `public/replogle_2022_k562_essential.h5ad` | 310,385 x 8,563 | `perturbation` | `control` (10,691) | symbols, `ensembl_id` |
| K562 genome-wide | `public/replogle_2022_k562_gwps.h5ad` | 1,989,578 x 8,248 | `perturbation` | `control` (75,328) | symbols, `ensembl_id` |
| RPE1 | `public/replogle_2022_rpe1.h5ad` | 247,914 x 8,749 | `perturbation` | `control` (11,485) | symbols, `ensembl_id` |
| HepG2 | `public/GSE264667_hepg2_raw_singlecell_01.h5ad` | 145,473 x 9,624 | `gene` | `non-targeting` (4,976) | Ensembl, `gene_name` |
| Jurkat | `public/GSE264667_jurkat_raw_singlecell_01.h5ad` | 262,956 x 8,882 | `gene` | `non-targeting` (12,013) | Ensembl, `gene_name` |
| KOLF2.1J | `public/nourreddine_2024_kolf/KOLF_Pan_Genome_QC_Filtered.h5ad` | 2,659,209 x 37,567 | `gene_target` | `NTC` (146,747) | symbols, `gene_ids` |
| H1 train | `vcc2025/train/adata_Training.h5ad` | 221,273 x 18,080 | `target_gene` | `non-targeting` (38,176) | symbols, `gene_id` |
| H1 validation | `vcc2025/validation/adata_Validation.h5ad` | 98,927 x 18,080 | `target_gene` | `non-targeting` (38,176) | symbols |
| H1 test | `vcc2025/test/adata_Test.h5ad` | 170,846 x 18,080 | `target_gene` | `non-targeting` (38,176) | symbols |
| HCT116 | `xatlas_orion/data/HCT116_*.parquet` (109 files) | 3,409,169 x 38,606 | `gene_target` | `Non-Targeting` | token ids, see below |
| HEK293T | `xatlas_orion/data/HEK293T_*.parquet` (223 files) | 4,534,299 x 38,606 | `gene_target` | `Non-Targeting` (confirmed) | token ids |
| VCC 2026 contexts A-F | `controls/`, `controls_final/context_*.h5ad` | 18,400 x 18,533 each | `target_gene` | controls only | symbols |

Traps for the loader:

- The three H1 files contain the same 38,176 control cells. Concatenating them triples the controls.
- HCT116 and HEK293T are not h5ad. Each parquet row is a cell with `gene_token_id` and
  `gene_expression` lists; `xatlas_orion/metadata/gene_metadata.parquet` maps tokens to genes.
- Each X-Atlas parquet file is **one row group** (HEK293T_Batch1: 22,731 rows), so a reader that
  chunks by row group holds a whole file's dense expansion at once: 22,731 x 38,606 float32 is
  3.5 GB. Pass `genes=` to `read_xatlas` for any real read; it is not an optimisation.
- HepG2 and Jurkat store `obs` and `var` categoricals in the old AnnData layout
  (codes plus `__categories`).
- KOLF2.1J is 189 GB and column-compressed (csc), so reading it by cell is slow.
- Control labels and perturbation columns differ between sources, as the table shows.

Also present: STRING v12 links (`string/`), Tian 2021 iPSC neurons, Adamson 2016 K562, Zhu 2026 CD4 T
pseudobulk, Jiang 2025 pathways, Bradu 2026 VIPerturb, GenePT embeddings, SE-600M weights
(`/work3/s225191/models`), and pseudobulk and ESM-C files in `derived/`.
