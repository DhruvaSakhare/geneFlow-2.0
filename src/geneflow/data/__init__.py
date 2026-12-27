"""Perturb-seq data loading, preprocessing and context-aware splitting.

Several datasets, one interface. :mod:`geneflow.data.registry` says what a dataset *is*
(files, obs columns, normalisation, split policy), :mod:`geneflow.data.harmonise` puts them on
one gene space, and :mod:`geneflow.data.multi` joins them for training without pretending they
are the same population.
"""

from geneflow.data.datasets import (
    PerturbationBatch,
    PerturbSeqDataset,
    collate_perturbations,
)
from geneflow.data.harmonise import (
    GeneSpace,
    GeneSpacePolicy,
    build_gene_space,
    deduplicate_features,
    detect_gene_naming,
    resolve_feature_names,
)
from geneflow.data.loaders import (
    CONTROL_GROUP,
    GroupBudget,
    assemble_population,
    build_dataloaders,
    dataset_feature_axis,
    feature_axis,
    iter_h5ad_chunks,
    latent_basis_path,
    load_cell_line,
    load_kolf21j,
    load_population,
    load_populations,
    plan_rows,
    read_h5ad_obs,
    read_h5ad_rows,
    read_h5ad_var,
)
from geneflow.data.multi import (
    ConcatPerturbationDataset,
    JointSplit,
    MixedUnitsError,
    build_splitter,
    check_units,
    merge_populations,
    sampling_weights,
)
from geneflow.data.preprocessing import (
    HVG_FLAVORS,
    align_genes,
    filter_by_de_count,
    normalise_counts,
    select_genes,
    zscore_against_ntc,
)
from geneflow.data.registry import (
    DatasetSpec,
    NormalisationSpec,
    ObsKeys,
    ReadSpec,
    SplitPolicy,
    VarKeys,
    qualify,
    spec_from_config,
    specs_from_config,
    unqualify,
)
from geneflow.data.splits import (
    ContextHeldOutSplit,
    HeldOutPerturbationSplit,
    PerturbationSplitSpec,
    SplitSpec,
)

__all__ = [
    "PerturbSeqDataset",
    "PerturbationBatch",
    "collate_perturbations",
    "latent_basis_path",
    "load_cell_line",
    "build_dataloaders",
    "normalise_counts",
    "select_genes",
    "HVG_FLAVORS",
    "align_genes",
    "SplitSpec",
    "ContextHeldOutSplit",
    "load_kolf21j",
    "zscore_against_ntc",
    "filter_by_de_count",
    "HeldOutPerturbationSplit",
    "PerturbationSplitSpec",
    # multi-dataset layer
    "DatasetSpec",
    "ObsKeys",
    "VarKeys",
    "ReadSpec",
    "NormalisationSpec",
    "SplitPolicy",
    "spec_from_config",
    "specs_from_config",
    "qualify",
    "unqualify",
    "GeneSpace",
    "GeneSpacePolicy",
    "build_gene_space",
    "detect_gene_naming",
    "JointSplit",
    "ConcatPerturbationDataset",
    "MixedUnitsError",
    "check_units",
    "sampling_weights",
    "build_splitter",
    "merge_populations",
    # reading files into PopulationData
    "load_population",
    "load_populations",
    "assemble_population",
    "iter_h5ad_chunks",
    "plan_rows",
    "GroupBudget",
    "CONTROL_GROUP",
    "feature_axis",
    "dataset_feature_axis",
    "read_h5ad_obs",
    "read_h5ad_var",
    "read_h5ad_rows",
    "resolve_feature_names",
    "deduplicate_features",
]
