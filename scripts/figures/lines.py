"""Where each cell line's cells and effects live, and what its columns are called.

One table, because every wrong-number bug in this project so far has been a column read under the
wrong name. Paths are relative: ``cells`` to the raw-data root, ``effects`` to the project data
root, both given on the command line.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Line:
    key: str
    label: str
    source: str
    design: str  # curated | essential | genome-wide: which genes the screen perturbed
    cells: tuple[str, ...]
    target: str
    control: str
    batch: str
    effects: str
    symbols: str = "gene_name"
    umi: str | None = None
    channel: str | None = None


_PUBLIC = "public/"
_VCC = "vcc2025/"

LINES: dict[str, Line] = {
    line.key: line
    for line in (
        Line("h1", "H1", "VCC 2025", "curated",
             (_VCC + "train/adata_Training.h5ad", _VCC + "validation/adata_Validation.h5ad",
              _VCC + "test/adata_Test.h5ad"),
             "target_gene", "non-targeting", "batch", "h1_full_dd.npz", symbols="_index"),
        Line("k562ess", "K562 essential", "Replogle 2022", "essential",
             (_PUBLIC + "replogle_2022_k562_essential.h5ad",),
             "gene", "non-targeting", "batch", "k562ess_effects.npz", umi="UMI_count"),
        Line("rpe1", "RPE1", "Replogle 2022", "essential",
             (_PUBLIC + "replogle_2022_rpe1.h5ad",),
             "gene", "non-targeting", "batch", "rpe1_effects.npz", umi="UMI_count"),
        Line("hepg2", "HepG2", "GSE264667", "essential",
             (_PUBLIC + "GSE264667_hepg2_raw_singlecell_01.h5ad",),
             "gene", "non-targeting", "gem_group", "hepg2_effects.npz", umi="UMI_count"),
        Line("jurkat", "Jurkat", "GSE264667", "essential",
             (_PUBLIC + "GSE264667_jurkat_raw_singlecell_01.h5ad",),
             "gene", "non-targeting", "gem_group", "jurkat_effects.npz", umi="UMI_count"),
        Line("k562gwps", "K562 genome-wide", "Replogle 2022", "genome-wide",
             (_PUBLIC + "replogle_2022_k562_gwps.h5ad",),
             "gene", "non-targeting", "batch", "k562gwps_common_effects.npz", umi="UMI_count"),
        Line("kolf", "KOLF2.1J", "Nourreddine 2024", "genome-wide",
             (_PUBLIC + "nourreddine_2024_kolf/KOLF_Pan_Genome_QC_Filtered.h5ad",),
             "gene_target", "NTC", "batch", "kolf_full_channel.npz", symbols="_index",
             umi="total_counts", channel="channel"),
        Line("hct116", "HCT116", "X-Atlas/Orion", "genome-wide",
             ("xatlas_orion/data/HCT116_*.parquet",),
             "gene_target", "Non-Targeting", "sample", "xatlas_HCT116_uncapped.npz",
             umi="total_counts"),
        Line("hek293t", "HEK293T", "X-Atlas/Orion", "genome-wide",
             ("xatlas_orion/data/HEK293T_*.parquet",),
             "gene_target", "Non-Targeting", "sample", "xatlas_HEK293T_uncapped.npz",
             umi="total_counts"),
    )
}
