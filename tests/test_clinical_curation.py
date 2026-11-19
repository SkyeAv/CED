"""Scientific normalization contracts shared by family and PMCID tables.

Why: fullmap resolves `camurati-englemann disease` and the corrected spelling to
MONDO:0007542, while a bare `UK` resolves to a PubChem compound instead of a
GeographicLocation. These tests protect exact-label reconciliation without
collapsing clinically distinct drug classes or losing curated annotations.
"""

from pathlib import Path

import yaml

from ced.kg.adapters.tablassert import CedIdentityFactory

TABLES = Path("src/ced/graphs/tables")


def section(path: str) -> dict:
    document = yaml.safe_load((TABLES / path).read_text(encoding="utf-8"))
    return document["sections"][0]["statement"]


def test_value_only_placeholder_emits_one_row_per_section() -> None:
    """Ten identical input rows previously multiplied every curated statement by ten."""
    placeholder = Path("src/ced/graphs/data/placeholder.tsv")
    assert placeholder.read_text(encoding="utf-8").splitlines() == ["placeholder placeholder"]


def test_disease_spelling_is_correct_everywhere() -> None:
    """Both spellings map to MONDO:0007542; keep the correct source label.

    Why: this is a semantics-preserving correction, not an identity merge, and a
    single surviving typo recreates avoidable fullmap/casing drift.
    """
    for path in sorted(TABLES.rglob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        assert "camurati-englemann disease" not in text, path


def test_case_report_mutation_subjects_use_one_population_identity() -> None:
    """Mutation subjects use the same population identity as phenotypes/treatments.

    Why: copied Disease priority previously created a second category-scoped UUID
    for each PMCID, silently preventing complete case-report group holdout.
    """
    identity = CedIdentityFactory({})
    for path in sorted((TABLES / "case-reports").glob("*/mutation-*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        subject = document["template"]["statement"]["subject"]
        assert subject["prioritize"] == ["PopulationOfIndividualOrganisms"], path
        assert "encoding" not in subject, path
        assert all(
            row["statement"]["subject"]["encoding"] == f"Case_Report_{path.parent.name}" for row in document["sections"]
        ), path
    assert identity.make("Case_Report_PMC123456", "PopulationOfIndividualOrganisms") == "CED:Case_Report_PMC123456"
    assert identity.make("Case_Report_PMC654321", "PopulationOfIndividualOrganisms") != "CED:Case_Report_PMC123456"
    family_protein = yaml.safe_load((TABLES / "families/protein-mutations.yaml").read_text(encoding="utf-8"))
    assert family_protein["template"]["statement"]["object"]["prioritize"] == ["SequenceVariant"]


def test_treatment_and_country_terms_reconcile_without_class_collapsing() -> None:
    """Only proven equivalent labels normalize; corticosteroids stay distinct.

    Why: NSAID expansion matches existing family tables, zoledronic acid has the
    specific CHEBI:46557 mapping shared with GeneReviews, and United Kingdom
    avoids the incorrect PubChem mapping produced by the abbreviation UK.
    """
    for path in (
        "case-reports/PMC8984528/treatment-nsaids.yaml",
        "case-reports/PMC9034665/treatment-nsaids.yaml",
    ):
        assert section(path)["subject"]["encoding"] == "non-steroidal anti-inflammatory drugs"
    for path in (
        "case-reports/PMC12671855/treatment-zoledronate.yaml",
        "case-reports/PMC8984528/treatment-zoledronate.yaml",
    ):
        assert section(path)["subject"]["encoding"] == "zoledronic acid"
    assert section("case-reports/PMC12671855/location-x.yaml")["object"]["encoding"] == "United Kingdom"

    family_locations = section("families/locations.yaml")
    assert family_locations["object"]["encoding"] == "Belgium"
    all_locations = (TABLES / "families/locations.yaml").read_text(encoding="utf-8")
    assert "encoding: UK\n" not in all_locations
    assert all_locations.count("encoding: United Kingdom") == 2

    assert section("case-reports/PMC9628102/treatment-corticosteroids.yaml")["subject"]["encoding"] == (
        "corticosteroids"
    )
    assert section("case-reports/PMC9034665/treatment-glucocorticoids.yaml")["subject"]["encoding"] == (
        "glucocorticoids"
    )
