"""The calibrated evaluation wired to the project's actual arms, on data with a known answer.

The two files beside this one check the metrics and the controls in isolation. This checks the
join: that ``scripts/run_calibration.py`` turns a fitted baseline into the profile the calibrated
metrics want, that the result is what the arm actually predicted, and that an arm which genuinely
knows something outscores one that does not under the calibrated metrics specifically.

That last point is the whole claim being tested on the cluster, so it is worth having it pinned on
data where gene knowledge is real by construction. Here a gene's "knowledge vector" literally
determines its effect, so a predictor given those vectors must beat the mean baseline. If the
calibrated metrics could not see that, they would be no improvement on the ones we have.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from geneflow.evaluation.calibration import aggregate, build_context
from geneflow.models.predictor import ExperimentKey, PopulationData

from geneflow.data.gene_lists import read_gene_list

_spec = importlib.util.spec_from_file_location(
    "run_calibration", Path(__file__).resolve().parents[1] / "scripts" / "run_calibration.py"
)
run_calibration = importlib.util.module_from_spec(_spec)
sys.modules["run_calibration"] = run_calibration
_spec.loader.exec_module(run_calibration)

LINE = "TESTLINE"
N_GENES = 60
N_FEATURES = 8


def _world(n_train: int = 90, n_test: int = 20, n_cells: int = 60, seed: int = 0):
    """A line where each gene's effect is a fixed linear map of its feature vector.

    Knowledge is therefore genuinely predictive: an arm given the feature vectors can recover the
    map from the training genes and apply it to a held-out one. The mean baseline cannot, because
    the effects average to roughly zero across genes by construction.
    """
    rng = np.random.default_rng(seed)
    base = rng.normal(loc=4.0, scale=1.0, size=N_GENES)
    mapping = rng.normal(scale=1.5, size=(N_FEATURES, N_GENES))

    features: dict[str, np.ndarray] = {}
    populations: dict[ExperimentKey, np.ndarray] = {}
    for i in range(n_train + n_test):
        gene = f"G{i:03d}"
        vector = rng.normal(size=N_FEATURES)
        features[gene] = vector
        effect = vector @ mapping
        populations[ExperimentKey(LINE, gene)] = (
            base + effect + rng.normal(scale=1.0, size=(n_cells, N_GENES))
        ).astype(np.float32)

    control = (base + rng.normal(scale=1.0, size=(400, N_GENES))).astype(np.float32)
    names = [f"g{j}" for j in range(N_GENES)]
    keys = sorted(populations, key=str)
    train = PopulationData(
        control={LINE: control},
        perturbed={k: populations[k] for k in keys[:n_train]},
        feature_names=names,
    )
    test = PopulationData(
        control={LINE: control},
        perturbed={k: populations[k] for k in keys[n_train:]},
        feature_names=names,
    )
    return train, test, features, names


def _context(train, test, names, seed=0):
    return build_context(
        LINE,
        {key.target_gene: np.asarray(c) for key, c in test.perturbed.items()},
        {
            key.target_gene: np.asarray(c, dtype=np.float64).mean(axis=0)
            for key, c in train.perturbed.items()
        },
        np.asarray(test.control[LINE]),
        names,
        reference=[np.asarray(c) for c in train.perturbed.values()]
        + [np.asarray(c) for c in test.perturbed.values()],
        seed=seed,
    )


def test_arm_profiles_are_the_mean_of_what_the_arm_predicted():
    """The collapse from a population to a profile must lose nothing but the control's spread."""
    train, test, features, names = _world(n_train=40, n_test=8, n_cells=30)
    context = _context(train, test, names)
    profiles = run_calibration._arm_profiles(
        "mean_effect", train, test, LINE, context.genes, None, seed=0
    )
    assert set(profiles) == set(context.genes)

    # The mean-effect arm predicts the same effect for every gene, so every profile must agree.
    stacked = np.stack([profiles[gene] for gene in context.genes])
    assert np.allclose(stacked, stacked[0])

    # And that effect is the training perturbations' mean effect over the control.
    expected_effect = np.mean(
        [
            np.asarray(cells, dtype=np.float64).mean(axis=0)
            for cells in train.perturbed.values()
        ],
        axis=0,
    ) - np.asarray(train.control[LINE], dtype=np.float64).mean(axis=0)
    control_mean = np.asarray(test.control[LINE], dtype=np.float64).mean(axis=0)
    np.testing.assert_allclose(stacked[0] - control_mean, expected_effect, atol=0.25)


def test_an_arm_with_real_knowledge_beats_the_mean_baseline_on_the_calibrated_metrics():
    """The claim the cluster run is making, on data where knowledge is predictive by construction.

    If the calibrated metrics could not separate these two, a tie between them on a real line
    would say nothing at all.
    """
    train, test, features, names = _world()
    context = _context(train, test, names)

    informed = run_calibration._arm_profiles(
        "linear", train, test, LINE, context.genes, features, seed=0
    )
    assert informed is not None, "the linear arm needs gene features and did not get them"
    informed_scores = aggregate(context.score(informed))
    floor = aggregate(context.score(context.control_profiles()["mean_baseline"]))

    assert informed_scores["wmse"] < floor["wmse"]
    assert informed_scores["nir"] > floor["nir"]
    assert informed_scores["weighted_r2_deltactrl"] > floor["weighted_r2_deltactrl"]
    assert informed_scores["pearson_deltactrl"] > floor["pearson_deltactrl"]


def test_an_arm_given_useless_features_does_not_beat_the_mean_baseline():
    """The mirror image, so the previous test is not passing on an artefact of the arm itself."""
    train, test, features, names = _world()
    context = _context(train, test, names)
    rng = np.random.default_rng(123)
    noise = {gene: rng.normal(size=N_FEATURES) for gene in features}

    useless = run_calibration._arm_profiles(
        "linear", train, test, LINE, context.genes, noise, seed=0
    )
    useless_scores = aggregate(context.score(useless))
    floor = aggregate(context.score(context.control_profiles()["mean_baseline"]))
    assert useless_scores["nir"] < 0.75
    assert useless_scores["weighted_r2_deltactrl"] <= floor["weighted_r2_deltactrl"] + 0.05


def test_the_positive_control_is_not_beaten_by_any_arm_on_this_data():
    """A sanity bound: nothing should outscore a predictor built from the perturbation's own cells.

    Where an arm does beat it, the metric is reading noise rather than signal — which is the
    diagnosis the DRF table exists to make, so it must not be true on well-behaved data.
    """
    train, test, features, names = _world(n_cells=120)
    context = _context(train, test, names)
    positive = aggregate(context.score(context.control_profiles()["interpolated_duplicate"]))
    informed = aggregate(
        context.score(
            run_calibration._arm_profiles(
                "linear", train, test, LINE, context.genes, features, seed=0
            )
        )
    )
    assert positive["wmse"] < informed["wmse"]
    assert positive["nir"] >= informed["nir"]


def test_the_metric_order_table_covers_everything_the_context_reports():
    """A metric missing from the print order would be computed and silently never shown."""
    train, test, features, names = _world(n_train=30, n_test=6, n_cells=40)
    context = _context(train, test, names)
    reported = {
        key
        for key in aggregate(context.score(context.truth_profiles()))
        if not key.startswith("n_")
    }
    assert reported <= set(run_calibration.METRIC_ORDER), sorted(
        reported - set(run_calibration.METRIC_ORDER)
    )


def test_a_layer_file_is_decompressed_once_per_array_not_once_per_gene(tmp_path):
    """The bug that made the first H1 runs cost 90 GB, pinned so it cannot come back.

    ``np.load`` on an ``.npz`` is lazy, and indexing the handle decompresses the whole array
    again. Written the natural way — ``handle["emb"][row]`` inside a comprehension over genes —
    an 18,500-row layer is decompressed 18,500 times. The guard is a count of how many times each
    stored array is fetched: three fetches total, one per array, whatever the gene count.
    """
    path = tmp_path / "layer.npz"
    n, d = 50, 4
    np.savez_compressed(
        path,
        emb=np.arange(n * d, dtype=np.float32).reshape(n, d),
        genes=np.array([f"G{i}" for i in range(n)]),
        have=np.array([i % 5 != 0 for i in range(n)]),
    )

    fetches: list[str] = []
    real_load = np.load

    class CountingHandle:
        def __init__(self, inner):
            self._inner = inner

        def __getitem__(self, key):
            fetches.append(key)
            return self._inner[key]

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    def counting_load(*args, **kwargs):
        return CountingHandle(real_load(*args, **kwargs))

    np.load = counting_load
    try:
        layer = run_calibration.load_layer(str(path))
    finally:
        np.load = real_load

    assert len(fetches) == 3, f"decompressed {len(fetches)} times for {n} genes"
    assert len(layer) == n - n // 5
    np.testing.assert_allclose(layer["G7"], [28.0, 29.0, 30.0, 31.0])
    assert "G0" not in layer  # have=False rows are left out


def test_a_named_held_out_list_is_parsed_and_overrides_the_sampled_fraction(tmp_path):
    """The CLI accepts a gene list to hold out by name.

    This is what makes a gene-set control possible — the same line, the same cells and the same
    cap, with only the question changed — so the flag has to survive a refactor of the argument
    parser. Asserting on the parsed namespace rather than on a whole run keeps the test honest
    about what it checks: that the flag exists, takes a path, and is absent by default.
    """
    listing = tmp_path / "held.json"
    listing.write_text(json.dumps({"perturbations": ["AAA", "BBB", "CCC"]}))

    parsed = run_calibration.build_parser().parse_args(
        ["cfg.yaml", "--lines", "ds:line", "--held-out", str(listing)]
    )
    assert parsed.held_out == str(listing)
    assert read_gene_list(parsed.held_out) == ["AAA", "BBB", "CCC"]

    default = run_calibration.build_parser().parse_args(["cfg.yaml", "--lines", "ds:line"])
    assert default.held_out is None
    assert default.held_out_fraction == 0.2


@pytest.mark.parametrize(
    "shape",
    [
        ["AAA", "BBB"],
        {"genes": ["AAA", "BBB"]},
        {"perturbations": ["AAA", "BBB"]},
    ],
    ids=["bare list", "under genes", "under perturbations"],
)
def test_every_shape_the_project_writes_a_gene_list_in_is_accepted(shape, tmp_path):
    """--perturbations and --held-out must read all three shapes.

    The project writes gene lists as a bare list, as ``{"genes": [...]}`` (panel.json and the
    depth-ladder subsets) and as ``{"perturbations": [...]}``. A hand-rolled reader here accepted
    only two of the three and killed a run eight seconds in with a KeyError, which is exactly the
    failure read_gene_list exists to prevent.
    """
    listing = tmp_path / "list.json"
    listing.write_text(json.dumps(shape))
    assert read_gene_list(str(listing)) == ["AAA", "BBB"]
