"""Exercise the XML dump to source JSONL path on a small Wiktionary fixture."""

from __future__ import annotations

import bz2
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path
from urllib.request import Request

import pytest

from sinitic.__main__ import main
from sinitic.data.dataset import read_labeled_poly_items
from sinitic.data.io import read_jsonl, write_jsonl
from sinitic.data.source_schema import MCReferenceStatus
from sinitic.data.validate_source import validate_source
from sinitic.data.varieties import Variety


@pytest.fixture
def dump_bytes() -> bytes:
    """Return a compressed XML fixture with entries and lookup modules."""
    pages = {
        ("長", "0"): (
            "==Chinese==\n===Pronunciation 1===\n"
            "{{zh-pron|m=帆,cháng,fān,外,2n=Regional note, with a comma|mn=tw:tân|mc=1}}\n"
            "===Pronunciation 2===\n{{zh-pron|m=一,不|w=sh:1ma|mc=y}}\n"
            "==Japanese==\n===Pronunciation===\n{{zh-pron|m=ignored|mc=2}}\n"
        ),
        ("外", "0"): "==Chinese==\n===Pronunciation===\n{{zh-pron|m=外|c=ngoi6|mc=1}}\n",
        ("Module:zh/data/ltc-pron/長", "828"): 'return { ["長"] = {"明歌一開 平莫何", "明歌一開 去莫賀"} }',
        ("Module:ltc-pron/data", "828"): (
            'init_type = { ["明"] = 1 }\nfin_type = { ["歌"] = 1 }\n'
            'tone_symbol = { ["平"] = "", ["去"] = "H" }'
        ),
        ("Module:ltc-pron/baxter", "828"): 'baxter_initial = { [1] = "m" }\nbaxter_final = { [1] = "a" }',
        ("Module:zh/data/cmn-tag", "828"): (
            'local export = {}\nexport.MT = { ["帆"] = {"fān", "fán"} }\nreturn export'
        ),
    }
    xml = ET.Element("mediawiki")
    for (title, namespace), text in pages.items():
        page = ET.SubElement(xml, "page")
        ET.SubElement(page, "title").text = title
        ET.SubElement(page, "ns").text = namespace
        ET.SubElement(ET.SubElement(page, "revision"), "text").text = text

    return bz2.compress(ET.tostring(xml, encoding="utf-8"))


def test_extract_wiktionary_cli_preserves_full_inventory_and_group_links(
    dump_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Extract Wiktionary CLI preserves full inventory and group links."""
    pytest.importorskip("mwparserfromhell")
    directory = tmp_path / "datasets" / "wiktionary"
    directory.mkdir(parents=True)
    dump = directory / "enwiktionary-latest-pages-articles.xml.bz2"
    dump.write_bytes(dump_bytes)
    source = directory / "readings.jsonl"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["sinitic", "extract-wiktionary"])
    main()
    summary = {"characters": 2, "mc_entries": 2, "pronunciation_groups": 3}
    assert json.loads(capsys.readouterr().out) == summary
    assert validate_source(source) == summary
    records = {row["character"]: row for row in read_jsonl(source)}
    [missing] = records["外"]["pronunciation_groups"]
    linked, unindexed = records["長"]["pronunciation_groups"]
    assert missing["rime_link_status"] == "missing_rime"
    assert missing["mandarin_pinyin"] == ""
    assert linked["readings"]["mandarin"] == "帆,cháng,fān,外,2n=Regional note, with a comma"
    assert linked["mandarin_pinyin"] == "fān,fán,cháng,fān"
    assert unindexed["rime_link_status"] == "unindexed_mc"
    assert unindexed["mandarin_pinyin"] == "yī,bù"

    monkeypatch.setattr(sys, "argv", ["sinitic", "build-data"])
    main()
    items = read_labeled_poly_items(tmp_path / "datasets" / "wiktionary" / "dev.csv")
    assert [row.item.modern_spelling for row in items if row.item.variety == "mandarin"] == ["fān", "fán", "cháng"]
    assert all(row.item.character == "長" and row.reference_mc_reading_numbers == {"1"} for row in items)
    assert {candidate.baxter for candidate in items[0].item.candidate_mc_readings} == {"ma", "maH"}

    # A legacy JSONL still omits unresolved Han fields and keeps explicit Pinyin.
    del linked["mandarin_pinyin"]
    write_jsonl(source, list(records.values()))
    main()
    items = read_labeled_poly_items(tmp_path / "datasets" / "wiktionary" / "dev.csv")
    assert [row.item.modern_spelling for row in items if row.item.variety == "mandarin"] == ["cháng", "fān"]



def test_rebuild_downloads_then_reuses_the_verified_snapshot(
    dump_bytes: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Rebuild downloads then reuses the verified snapshot."""
    pytest.importorskip("mwparserfromhell")
    from sinitic.data import rebuild

    requests = []

    def download(request: Request, *, timeout: float) -> BytesIO:
        """Record the snapshot URL and return a verified fixture download."""
        requests.append(request.full_url)
        return BytesIO(dump_bytes)

    monkeypatch.setattr(rebuild, "urlopen", download)
    monkeypatch.setattr(rebuild, "SNAPSHOT_SHA256", hashlib.sha256(dump_bytes).hexdigest())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["sinitic", "rebuild-data", "--output-dir", "rebuilt"])
    main()
    first = json.loads(capsys.readouterr().out)

    assert first["snapshot"] == "downloaded"
    assert first["source"]["characters"] == 2
    assert requests == [rebuild.SNAPSHOT_URL]
    assert (tmp_path / "datasets" / "wiktionary" / rebuild.SNAPSHOT_FILENAME).read_bytes() == dump_bytes
    assert (tmp_path / "rebuilt" / "readings.jsonl").is_file()
    assert len(list((tmp_path / "rebuilt").rglob("*.csv"))) == 24

    main()
    second = json.loads(capsys.readouterr().out)
    assert second == {**first, "snapshot": "verified_cached"}
    assert requests == [rebuild.SNAPSHOT_URL]


def test_rebuild_rejects_an_unverified_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Rebuild rejects an unverified snapshot."""
    pytest.importorskip("mwparserfromhell")
    from sinitic.data import rebuild

    def corrupt_download(request: Request, *, timeout: float) -> BytesIO:
        """Provide invalid bytes in place of the requested snapshot."""
        return BytesIO(b"unexpected snapshot contents")

    monkeypatch.setattr(rebuild, "urlopen", corrupt_download)
    dump = tmp_path / "cache" / rebuild.SNAPSHOT_FILENAME
    output = tmp_path / "existing"
    output.mkdir()
    split = output / "test.csv"
    split.write_bytes(b"existing split contents")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        rebuild.rebuild(dump, output)
    assert not dump.exists()
    assert split.read_bytes() == b"existing split contents"
    assert not (output / "readings.jsonl").exists()


@pytest.mark.parametrize(("reference", "status", "numbers"), [
    ("2+1,2<!-- ignore 3 -->", "linked", ["2", "1"]),
    ("y,2", "unindexed_mc", ["2"]),
    ("2,maybe", "unparsed_mc", ["2"]),
    ("n", "no_mc_reference", []),
    ("", "no_mc_reference", []),
    ("1,0,3", "missing_rime", ["1", "0", "3"]),
])
def test_link_groups_classifies_references_without_inventing_links(
    reference: str, status: MCReferenceStatus, numbers: list[str]
) -> None:
    """Link groups classifies references without inventing links."""
    pytest.importorskip("mwparserfromhell")
    from sinitic.data.extract_wiktionary import _link_groups

    readings: dict[Variety, str] = {"mandarin": "mā"}
    assert _link_groups([{"pronunciation_group_number": 1, "mc_reference": reference, "readings": readings}], 2) == [
        {"pronunciation_group_number": 1, "rime_link_status": status, "mc_reading_numbers": numbers, "readings": readings},
    ]


def test_pronunciation_groups_respect_language_and_template_boundaries() -> None:
    """Pronunciation groups respect language and template boundaries."""
    pytest.importorskip("mwparserfromhell")
    from sinitic.data.extract_wiktionary import _extract_raw_pronunciation_groups

    content = (
        "==English==\n===Pronunciation===\n{{zh-pron|m=outside}}\n"
        "==Chinese==\n===Etymology 1===\n====Pronunciation====\n{{IPA|x}}\n"
        "=====Derived terms=====\n{{zh-pron|m=nested under a child heading}}\n"
        "===Etymology 2===\n====Pronunciation 2====\n"
        "{{zh-pron|m=mā|mc=1}}{{zh-pron|m=second template}}\n"
        "==Japanese==\n===Pronunciation===\n{{zh-pron|m=outside}}\n"
    )
    assert _extract_raw_pronunciation_groups(content) == [
        {"pronunciation_group_number": 2, "mc_reference": "1", "readings": {"mandarin": "mā"}},
    ]
    assert _extract_raw_pronunciation_groups("==Japanese==\n===Pronunciation===\n{{zh-pron|m=outside}}") == []


@pytest.mark.parametrize("code", ["missing-space", "未知一開 平", "明未知一開 平", "明歌五開 平", "明歌一開"])
def test_malformed_rime_codes_report_character_and_inventory_position(code: str) -> None:
    """Malformed rime codes report character and inventory position."""
    pytest.importorskip("mwparserfromhell")
    from sinitic.data.extract_wiktionary import _build_meta, _mc_readings

    meta = _build_meta(
        'init_type = { ["明"] = 1 }\nfin_type = { ["歌"] = 1 }\ntone_symbol = { ["平"] = "" }',
        'baxter_initial = { [1] = "m" }\nbaxter_final = { [1] = "a" }',
    )
    with pytest.raises(ValueError, match="Could not parse Wiktionary rime 甲 #2") as error:
        _mc_readings("甲", ["明歌一開 平", code], meta)
    assert repr(code) in str(error.value)


def test_extract_requires_lookup_modules(tmp_path: Path) -> None:
    """Extract requires lookup modules."""
    pytest.importorskip("mwparserfromhell")
    from sinitic.data.extract_wiktionary import extract

    dump = tmp_path / "empty.xml.bz2"
    dump.write_bytes(bz2.compress(b"<mediawiki />"))
    output = tmp_path / "readings.jsonl"
    with pytest.raises(ValueError, match="Missing Wiktionary lookup modules"):
        extract(dump, output)
    assert not output.exists()


def test_rime_decoding_handles_checked_finals_and_chongniu_fallback() -> None:
    """Rime decoding handles checked finals and chongniu fallback."""
    pytest.importorskip("mwparserfromhell")
    from sinitic.data.extract_wiktionary import _build_meta, _mc_readings
    from sinitic.data.source_schema import MCReading

    meta = _build_meta(
        'init_type = { ["明"] = 1, ["章"] = 23 }\n'
        'fin_conv = { ["東"] = "屋" }\n'
        'fin_type = { ["屋"] = 1, ["支重鈕四開"] = 2, ["歌"] = 42 }\n'
        'tone_symbol = { ["平"] = "", ["入"] = "", ["上"] = "X" }',
        'baxter_initial = { [1] = "m", [23] = "tsy" }\n'
        'baxter_final = { [1] = "wuk", [2] = "jɛɨ", [42] = "wa" }\n'
        'reverse_drjowngX_nrjuwX = { [2] = "jɨ" }',
    )
    assert _mc_readings("甲", ["明東一開 入莫木", "章支三開 上之是-重鈕", "明歌一開 平莫何"], meta) == [
        MCReading("1", "muk"),
        MCReading("2", "tsy+X"),
        MCReading("3", "mwa"),
    ]
