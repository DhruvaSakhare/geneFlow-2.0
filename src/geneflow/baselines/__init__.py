"""Simple baselines, scored through exactly the same path as geneFlow.

Four of them, in increasing order of how much they know:

1. :class:`~geneflow.baselines.control_mean.ControlMeanBaseline` — the knockdown did nothing.
2. :class:`~geneflow.baselines.additive.AdditiveEffectBaseline` and
   :class:`~geneflow.baselines.additive.LinearEffectBaseline` — the knockdown adds a fixed shift,
   either looked up per gene or regressed from the gene's knowledge-layer embedding.
3. :class:`~geneflow.baselines.bilinear.BilinearPredictor` — the closed-form bilinear ridge that
   SLIM uses, so gene knowledge and the effect basis *interact* rather than only sum. Our
   reimplementation of the published form, not their code.
4. :class:`~geneflow.baselines.neighbour.NearestPerturbationBaseline` — borrow the shift of the
   most similar perturbation, with the similarity source a config choice.

**The linear ridge is the bar, not a formality.** Measured on the 277 covered held-out KOLF2.1J
genes on 2026-12-27 it scored 0.4741 discrimination and 0.5255 delta-Pearson, second only to the
nearest-neighbour lookup on discrimination and ahead of it on correlation -- while geneFlow scored
0.5005, which is chance. It is about fifteen lines of numpy and it had been sitting here unused.
Put it in every table.

They exist to make the main result falsifiable. Each one removes something geneFlow claims to
need: the first removes the perturbation, the second removes the cellular context, the third
removes the model and keeps only the gene-similarity premise the conditioning layers rest on. A
geneFlow number is only meaningful beside them, and they are cheap enough to rerun on every fold
of every ablation.

Select one with ``model.kind`` in a run config, or ``--model-kind`` on the command line. The
splits, the prediction assembly and the cell-eval2 invocation do not change.
"""

from geneflow.baselines.additive import AdditiveEffectBaseline, LinearEffectBaseline
from geneflow.baselines.bilinear import BilinearPredictor, solve_bilinear
from geneflow.baselines.control_mean import ControlMeanBaseline
from geneflow.baselines.factory import (
    BASELINE_KINDS,
    MODEL_KINDS,
    build_baseline,
    build_predictor,
)
from geneflow.baselines.mean_effect import MeanEffectBaseline
from geneflow.baselines.neighbour import (
    SIMILARITY_SOURCES,
    GeneSimilarity,
    NearestPerturbationBaseline,
    cosine_similarity,
)

__all__ = [
    "BilinearPredictor",
    "ControlMeanBaseline",
    "MeanEffectBaseline",
    "solve_bilinear",
    "AdditiveEffectBaseline",
    "LinearEffectBaseline",
    "NearestPerturbationBaseline",
    "GeneSimilarity",
    "cosine_similarity",
    "SIMILARITY_SOURCES",
    "build_baseline",
    "build_predictor",
    "BASELINE_KINDS",
    "MODEL_KINDS",
]
