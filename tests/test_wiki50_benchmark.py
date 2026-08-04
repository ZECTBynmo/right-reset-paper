import io
import tarfile

from experiments.build_wiki50_benchmark import (
    clean_official_sentence,
    load_wiki50,
    parse_official_article,
    segment_lengths,
)

ARTICLE = """========,1,preface.
Summary one.
Summary two.
========,2,First.
First one.
First two.
========,3,Nested.
Nested one.
========,2,Second.
Second one.
Second two.
"""


def test_segment_lengths_from_internal_sentence_ends() -> None:
    assert segment_lengths(10, [1, 5]) == [2, 4, 4]


def test_special_placeholders_match_official_loader() -> None:
    assert clean_official_sentence("***LIST***.") is None
    assert clean_official_sentence("***formula***.") is None
    assert clean_official_sentence("The value is ***formula*** here.") == (
        "The value is here."
    )


def test_official_parser_removes_preface_and_flattens_subsections() -> None:
    parsed = parse_official_article(
        ARTICLE,
        document_id="7",
        archive_member="data/7",
    )
    assert parsed["sentences"] == [
        "First one.",
        "First two.",
        "Nested one.",
        "Second one.",
        "Second two.",
    ]
    assert parsed["internal_boundary_sentences"] == [2]
    assert parsed["segment_sentence_lengths"] == [3, 2]


def test_load_wiki50_sorts_numeric_ids(tmp_path) -> None:
    path = tmp_path / "wiki_test_50.tar.bz2"
    with tarfile.open(path, "w:bz2") as archive:
        for name in ("data/10", "data/2"):
            data = ARTICLE.encode("utf-8")
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
        for number in range(3, 51):
            data = ARTICLE.encode("utf-8")
            member = tarfile.TarInfo(f"data/{number + 10}")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    documents = load_wiki50(path)
    assert documents[0]["document_id"] == "2"
    assert documents[1]["document_id"] == "10"
