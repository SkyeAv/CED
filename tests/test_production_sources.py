"""Production source selection contract.

Why: the production snapshot must list exactly fifteen sources. The three declared
exclusions are deliberate scientific/size decisions; a YAML edit that quietly adds
or drops a member changes the graph identity and every downstream metric without
any test failing at build time.
"""

from __future__ import annotations

from pathlib import Path

from ced.config.sources import load_sources, select_sources

SOURCES = Path(__file__).resolve().parents[1] / "src/ced/config/sources"
PRODUCTION = {
    "bindingdb",
    "ced",
    "chembl",
    "clinical-trials",
    "dgidb",
    "diseases",
    "drug-approvals",
    "drugcentral",
    "drug-rep-hub",
    "gene2phenotype",
    "geneticskp",
    "ncbi-gene",
    "panther",
    "pathbank",
    "sider",
}
EXCLUDED = {"amalgam", "multiomics", "ubergraph"}


def test_production_group_is_exactly_fifteen_enabled_sources() -> None:
    """The production build resolves to the declared fifteen and nothing else."""
    selected = select_sources(load_sources(SOURCES), None, all_enabled=False, groups=["production"])
    assert {source.name for source in selected} == PRODUCTION
    assert len(selected) == 15


def test_production_group_excludes_exactly_three_documented_sources() -> None:
    """Only amalgam, multiomics, and ubergraph stay out of the production group.

    Why: amalgam is an alternate ontology surface, multiomics is the 21 GB
    mega-release, and ubergraph duplicates integrated edges with weaker
    per-source provenance. Every other declared source, including all thirteen
    Translator releases, remains fetchable through its own group or name.
    """
    catalog = load_sources(SOURCES)
    assert set(catalog) - PRODUCTION == EXCLUDED
    for name in EXCLUDED:
        assert catalog[name].enabled, f"{name} must stay enabled for targeted fetches"
        assert "production" not in catalog[name].groups
    for name in PRODUCTION:
        assert "production" in catalog[name].groups
