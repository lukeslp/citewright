from unittest import mock

from citewright import aggregator as ag
from citewright.aggregator import MetadataAggregator, titles_match
from citewright.api.clients import PaperMetadata, SemanticScholarClient
from citewright.utils.config import get_config


def _hit(title, **kw):
    kw.setdefault("source", "crossref")
    kw.setdefault("confidence", 0.95)
    return PaperMetadata(title=title, **kw)


def test_doi_is_looked_up_with_the_full_doi(tmp_path, pdf):
    f = pdf(tmp_path / "235680_download.pdf", text="doi:10.1038/nature14539")
    found = _hit("Deep learning", authors=["Yann LeCun"], year=2015, doi="10.1038/nature14539")
    with mock.patch.object(ag.CrossrefClient, "get_by_doi", return_value=found) as lookup:
        result = MetadataAggregator().aggregate(f)
    lookup.assert_called_once_with("10.1038/nature14539")
    assert result.strategy == "doi_lookup"


def test_unrelated_search_hit_is_rejected(tmp_path, pdf):
    f = pdf(tmp_path / "draft.pdf", title="Transformer attention in small models", author="Jane Smith")
    unrelated = _hit("Soil bacteria community structure in alpine meadows", doi="10.1/x")
    with mock.patch.object(ag.SemanticScholarClient, "search", return_value=[]), \
         mock.patch.object(ag.ArxivClient, "search", return_value=[]), \
         mock.patch.object(ag.CrossrefClient, "search", return_value=[unrelated]):
        result = MetadataAggregator().aggregate(f)
    assert result.strategy == "local_metadata"
    assert result.metadata.title == "Transformer attention in small models"


def test_matching_search_hit_is_used(tmp_path, pdf):
    f = pdf(tmp_path / "draft.pdf", title="Attention is all you need")
    match = _hit("Attention Is All You Need", authors=["Ashish Vaswani"], year=2017, doi="10.5555/x")
    with mock.patch.object(ag.SemanticScholarClient, "search", return_value=[]), \
         mock.patch.object(ag.ArxivClient, "search", return_value=[]), \
         mock.patch.object(ag.CrossrefClient, "search", return_value=[match]):
        result = MetadataAggregator().aggregate(f)
    assert result.strategy == "title_search"
    assert result.metadata.year == 2017


def test_titles_match():
    assert titles_match("Deep learning", "Deep Learning.")
    assert titles_match("Deep Residual Learning for Image Recognition",
                        "Deep Residual Learning for Image Recognition: extended version")
    assert not titles_match("BERT", "BERTology meets biology")
    assert not titles_match("Dry Run Flag Check Paper", "2018 Skeleton Offense 5on0 Dry Run")


def test_llm_tier_runs_only_when_enabled(tmp_path, pdf):
    f = pdf(tmp_path / "scan0001.pdf", text="No identifiers here, just prose about soil.")
    answer = PaperMetadata(title="Soil microbes", authors=["Pat Doe"], year=2011,
                           source="ai_analysis", confidence=0.6)
    with mock.patch("citewright.ai_analyzer.AIAnalyzer.analyze_text", return_value=answer) as llm:
        assert MetadataAggregator().aggregate(f).strategy == "failed"
        llm.assert_not_called()

        get_config().ai_enabled = True
        result = MetadataAggregator().aggregate(f)
    assert llm.call_count == 1
    assert result.strategy == "llm_analysis"
    assert result.metadata.title == "Soil microbes"


def test_semantic_scholar_reads_doi_from_external_ids():
    paper = {"title": "Attention Is All You Need", "authors": [{"name": "Ashish Vaswani"}],
             "year": 2017, "externalIds": {"DOI": "10.5555/x", "ArXiv": "1706.03762"}}
    parsed = SemanticScholarClient()._parse_paper(paper)
    assert parsed.doi == "10.5555/x"
    assert parsed.arxiv_id == "1706.03762"
    assert "externalIds" in SemanticScholarClient.DEFAULT_FIELDS
    assert "doi" not in SemanticScholarClient.DEFAULT_FIELDS


def test_verified_arxiv_lookup_without_doi_is_used(tmp_path):
    document = tmp_path / "paper.txt"
    document.write_text("arXiv:1706.03762v7")
    paper = {"title": "Ocean Study", "externalIds": {"ArXiv": "1706.03762"}}
    with mock.patch.object(ag.ArxivClient, "get_by_id", return_value=None), \
         mock.patch.object(SemanticScholarClient, "_get", return_value=paper) as lookup:
        result = MetadataAggregator().aggregate(document)

    assert result.strategy == "arxiv_lookup"
    assert result.metadata.doi is None
    assert result.metadata.arxiv_id == "1706.03762"
    assert result.confidence >= 0.9
    assert lookup.call_args.args[0].endswith("/paper/arXiv:1706.03762v7")


def test_arxiv_lookup_confidence_requires_matching_identifier():
    client = SemanticScholarClient()
    for identifier, expected in (("1706.03762v2", 0.9), ("1706.00001", 0.75), (None, 0.75)):
        paper = {"title": "Ocean Study", "externalIds": {"ArXiv": identifier}}
        with mock.patch.object(client, "_get", return_value=paper):
            assert client.get_by_arxiv_id("1706.03762").confidence == expected
        assert client._parse_paper(paper).confidence == 0.75
