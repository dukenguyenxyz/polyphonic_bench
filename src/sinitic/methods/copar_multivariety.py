"""Learn joint CoPaR patterns from monophonic anchors across target varieties."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

from sinitic.data.dataset import LabeledPolyItem, MonoItem
from sinitic.data.phonetic_normalization import (
    ALIGNMENT_COMPONENT_CODES,
    COMPONENT_BY_ALIGNMENT_CODE,
    COMPONENTS,
    Component,
    Syllable,
)
from sinitic.data.varieties import Variety
from sinitic.methods import copar


class JointTrainingReport(copar.TrainingReport):
    """Distinguish observed anchors from inferred sites added by joint clustering."""

    training_scope: str
    inferred_sites_by_variety: dict[Variety, dict[Component, int]]


class Pattern(NamedTuple):
    """A joint cluster and its observed supporting modern tokens by target column."""

    tokens: tuple[str, ...]
    coobserved: dict[int, set[tuple[int, str]]]


def _write_joint_wordlist(
    path: Path, pairs: dict[Variety, list[copar.ParsedTrainingPair]]
) -> set[int]:
    """Align anchors and return IDs with at most one observed form per variety."""
    anchors: dict[tuple[str, Syllable], list[tuple[Variety, Syllable]]] = defaultdict(list)
    for variety, rows in pairs.items():
        for character, mc, modern in rows:
            anchors[character, mc].append((variety, modern))

    structure = " ".join(ALIGNMENT_COMPONENT_CODES[component] for component in COMPONENTS)
    unambiguous: set[int] = set()
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("ID", "DOCULECT", "CONCEPT", "SEGMENTS", "ALIGNMENT", "STRUCTURE", "CROSSIDS"))
        row_id = alignment_id = 0
        for (character, mc), modern_forms in anchors.items():
            # CoPaR expects one word per doculect in an alignment. Keep all
            # attestations when any variety has several forms for this anchor.
            if len({variety for variety, _ in modern_forms}) == len(modern_forms):
                alignments = [modern_forms]
                unambiguous.add(alignment_id + 1)
            else:
                alignments = [[form] for form in modern_forms]
            for alignment in alignments:
                alignment_id += 1
                for doculect, syllable in [("MC", mc), *alignment]:
                    row_id += 1
                    tokens = " ".join(syllable.tokens)
                    writer.writerow((row_id, doculect, character, tokens, tokens, structure, alignment_id))
    return unambiguous


def _learn(
    pairs: dict[Variety, list[copar.ParsedTrainingPair]], wordlist: Path
) -> tuple[copar.CorrespondenceModels, dict[Variety, dict[Component, int]]]:
    """Count observed and cluster-inferred sites in separate target vocabularies."""
    from lingrex.copar import CoPaR, compatible_columns

    unambiguous = _write_joint_wordlist(wordlist, pairs)
    clusterer = CoPaR(
        str(wordlist), ref="crossids", fuzzy=False, segments="segments",
        transcription="segments", minrefs=2,
    )
    clusterer.get_sites()
    clusterer.cluster_sites()
    source_index = clusterer.cols.index("MC")
    target_indices = {variety: clusterer.cols.index(variety) for variety in pairs}
    unseen = {clusterer.missing, clusterer.gap}
    patterns_by_source: dict[tuple[str, str], list[Pattern]] = defaultdict(list)
    for (code, pattern), sites in clusterer.clusters.items():
        coobserved: dict[int, set[tuple[int, str]]] = defaultdict(set)
        for site in sites:
            _, observed = clusterer.sites[site]
            modern = {(index, observed[index]) for index in target_indices.values()
                      if observed[index] not in unseen}
            for column, target in modern:
                coobserved[column].update(modern - {(column, target)})
        patterns_by_source[code, pattern[source_index]].append(Pattern(pattern, coobserved))

    models: copar.CorrespondenceModels = {
        variety: {
            component: {"pairs": defaultdict(Counter), "mc_totals": Counter(),
                        "modern_totals": Counter(), "total": 0}
            for component in COMPONENTS
        }
        for variety in pairs
    }
    inferred = {variety: dict.fromkeys(COMPONENTS, 0) for variety in pairs}
    for (alignment_id, _), (code, observed) in clusterer.sites.items():
        component = COMPONENT_BY_ALIGNMENT_CODE[code]
        source = observed[source_index]
        compatible: list[Pattern] = []
        modern = {(index, observed[index]) for index in target_indices.values()
                  if observed[index] not in unseen}
        if alignment_id in unambiguous and any(token in unseen for token in observed):
            for pattern in patterns_by_source[code, source]:
                matches, conflicts = compatible_columns(observed, pattern.tokens)
                if matches >= 2 and not conflicts:
                    compatible.append(pattern)
        for variety, index in target_indices.items():
            target = observed[index]
            if target in unseen:
                options = {pattern.tokens[index] for pattern in compatible
                           if not modern.isdisjoint(pattern.coobserved.get(index, set()))}
                if len(options) != 1:
                    continue
                target = next(iter(options))
                inferred[variety][component] += 1
            table = models[variety][component]
            table["pairs"][source][target] += 1
            table["mc_totals"][source] += 1
            table["modern_totals"][target] += 1
            table["total"] += 1

    for variety, tables in models.items():
        for component, table in tables.items():
            if table["total"] - inferred[variety][component] != len(pairs[variety]):
                raise ValueError(f"Joint CoPaR lost observed {variety}/{component} alignment sites")
    return models, inferred


def fit(
    train_items: list[MonoItem], dev_items: list[LabeledPolyItem], output_dir: Path
) -> copar.CoparFitReport:
    """Learn joint patterns from training anchors and calibrate on labeled development items."""
    pairs, skipped = copar._parse_training_pairs(train_items)
    if len(pairs) < 2:
        raise ValueError("Multi-variety CoPaR requires usable anchors in at least two varieties")
    with TemporaryDirectory() as directory:
        models, inferred = _learn(pairs, Path(directory) / "joint.tsv")
    report: JointTrainingReport = {
        "training_scope": "multi-variety",
        "parsed_pairs_by_variety": {variety: len(rows) for variety, rows in pairs.items()},
        "mono_parse_failures": dict(skipped),
        "inferred_sites_by_variety": inferred,
    }
    return copar.calibrate(models, dev_items, output_dir, report)
