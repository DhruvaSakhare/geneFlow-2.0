# H1 graph arms on regenerated thresholds, and node2vec (31 Dec 2026)

Three items left open on the morning of 29 Dec, closed here. Commit `8914acc`, snapshot
`/work3/s225191/geneflow2/code-afio0y` cloned at that commit, jobs 31183507 (preflight, PASSED),
31183508 (detection), 31183545 (restricted arms), 31183546 (node2vec). Raw JSON beside this file.

## 1. The thresholds, regenerated on all 38,176 control cells

`data/h1_detection.npz` recorded 10,000 cells. `data/h1_detection_full.npz` records 38,176 — the
union over H1's three files, which is the same number `adata_Training.h5ad` carries alone, so the
three files share their whole control set. (That is the duplication which inflated H1's split-half
ceiling, seen from another side.)

| detected above | 10,000 cells | 38,176 cells |
|---|---|---|
| 1%  | 14,084 | 14,188 |
| 5%  | 12,616 | **12,760** |
| 10% | 11,781 | 11,931 |
| 25% | 10,436 | 10,625 |

12,760 at 5% reproduces the layer thread's `panels/h1_expressed.json` exactly, which was built
independently from `adata_Training.h5ad`. Two paths, one number.

## 2. The expression-pruning negative finding HOLDS

Fold identity first: the unrestricted rows reproduce 28 Dec **bit for bit** — mean-effect floor
0.2008 +/- 0.0016, bilinear clean 0.2459 +/- 0.0026, graph_neighbour 1-hop 0.2379 +/- 0.0065,
graph_net 0.1874 +/- 0.0030. This table and the 29 Dec one are one table.

graph_neighbour, 58-gene panel, five folds, delta Pearson:

| graph | 10,000-cell thresholds | 38,176-cell thresholds |
|---|---|---|
| unrestricted, 2 hops | **0.2452 +/- 0.0036** | **0.2452 +/- 0.0036** |
| detected > 5%, 2 hops | 0.2401 +/- 0.0049 | 0.2401 +/- 0.0049 |
| detected > 10%, 2 hops | 0.2398 +/- 0.0049 | 0.2401 +/- 0.0049 |
| unrestricted / > 5% / > 10%, 1 hop | 0.2379 +/- 0.0065 | 0.2379 +/- 0.0065 |

Pruning still costs about 0.005 at two hops, roughly one fold spread, in the same direction and of
the same size. The selected penalty is still unstable in the same way (2 in the first fold, 10 in
the other four). The one-hop row is still bit-identical across all three graphs, so at one hop the
restriction is still a no-op by construction on this panel — not evidence either way, as before.

The node set did move with the bigger sample (11,551 -> 8,462 nodes at 5%, against 8,385 before;
8,022 at 10% against 7,937) and the arms barely noticed. No held-out gene loses its node at either
threshold, so coverage stays 50 of 58.

`graph_net` stays below the floor on every row: 0.1874 unrestricted, 0.1930 +/- 0.0037 at 5%,
0.1911 +/- 0.0053 at 10%. Its earlier apparent rise with pruning does not survive — at 10% it now
falls rather than rises, by 0.0021, inside the spread. Read it as noise, not as a trend.

**So the finding can go in the writeup.** Cutting STRING to genes H1 transcribes removes a quarter
of the nodes and half the edges and makes the two-hop neighbour average slightly WORSE, and that
is not an artefact of a capped control sample.

## 3. node2vec, beside the other frozen vectors

One invocation, so the panel is the intersection of all four layers: **49 genes**, floor 0.2101
+/- 0.0015. Not comparable to the 58- or 50-gene tables above; internally comparable, which is the
point. Bilinear, five folds:

| layer | nodes | delta Pearson |
|---|---|---|
| string64 (node2vec, combined >= 400, leaky channels) | 18,246 | **0.2821 +/- 0.0034** |
| string_clean (spectral, experimental+database >= 700) | 11,551 | 0.2636 +/- 0.0025 |
| n2v_expressed (node2vec, clean graph pruned to >5%) | 8,172 | 0.2560 +/- 0.0055 |
| n2v_clean (node2vec, clean graph) | 11,551 | 0.2532 +/- 0.0096 |
| graph_neighbour, 1 hop, no trained parameters | — | 0.2540 +/- 0.0082 |
| mean-effect floor | — | 0.2101 +/- 0.0015 |

Two separable effects, both real against the spreads:

- **Channels and threshold, holding the method fixed.** string64 and n2v_clean are both node2vec;
  they differ only in channels and cutoff. +0.0289. Of that, +0.0188 was already measured directly
  as the text-mining and co-expression leak on the common-50 panel, and string64 - string_clean
  here is +0.0185 — the same number a third time.
- **Embedding method, holding the graph fixed.** string_clean and n2v_clean are two embeddings of
  the *identical* 11,551-node, 225,690-edge graph. Spectral beats node2vec by +0.0104, about twice
  the larger spread. Random walks are not a better reading of this graph than its Laplacian
  spectrum.

And the parameter-free one-hop lookup (0.2540 +/- 0.0082) ties or beats **both** node2vec
embeddings. Consistent with 28 Dec: what a graph contributes here is depth, not learning.

Pruning the graph before the walks (n2v_expressed 0.2560 vs n2v_clean 0.2532) is the one place
pruning did not hurt, but it is inside a fold spread and is not a finding.

**What this settles about string64's provenance:** the tree calls it node2vec over STRING v12 at
combined 400 and nothing beside the asset says so. A node2vec embedding of a graph we specified
does NOT reproduce it — but the whole gap to our clean spectral embedding is the channel leak,
measured three independent ways now. So the description is consistent with the asset; the
comparison no longer rests on it.

## 4. DTU ticket #43595 — the 28 Dec note's conclusion was wrong

The note said no job of ours could have been on a GPU, and that the profile's fingerprint looked
like node2vec. `bacct` and `bhist` are not readable for this account, so this is from the
submission log and the job logs, which are:

| job | queue | host | window (27 Dec) | what it ran |
|---|---|---|---|---|
| 31146771 `gf2-bilinear` | gpuv100 | n-62-20-13 | 12:51, exited | closed-form bilinear |
| 31147089 `gf2-rank` | gpuv100 | n-62-20-16 | 14:30-14:59 | `run_baselines.py`, closed-form bilinear |
| 31147365 `gf2-depmap` | gpuv100 | n-62-20-13 | **15:39-16:38** | `build_depmap.py` + `run_baselines.py` |

None of the three passes `--device cuda` or opens a CUDA context. 31147365 held a V100 node for
59 minutes using 4,078 s of CPU over 3,570 s of wall — about 1.1 of its 8 cores — and 239 GB of
memory. **Jobs of ours did sit on GPU nodes doing CPU-only work, and 15:39 is in the window.**

The fingerprint is not node2vec: n-62-20-13 is Skylake, matching `dgemm_kernel_SKYLAKEX`, while
every graph job ran on `milan`, which is AMD. And our DepMap reduction uses `np.linalg.svd`, which
has no RNG at all — so `random_standard_normal` at 25% is not from randomized SVD either. Gaussian
sampling at that share points at the flow-matching training path or at cell sampling.

The guard added on 28 Dec (commit d72c81c) makes every `graph_h1*.sh` exit non-zero on a GPU queue.
The three jobs above are not graph jobs and are not covered by it.
