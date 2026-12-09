from falakdocs.bm25 import BM25, tokens
from falakdocs.retrieval import rrf


def test_tokens_fold_accents_and_drop_stopwords():
    assert tokens("Les Pièces Rebutées de la référence GA-10442") == ["pieces", "rebutees",
                                                                       "reference", "ga", "10442"]


def test_bm25_finds_exact_references():
    bm = BM25(["délais de livraison", "masque FFP3 pour le ponçage", "mutuelle"])
    assert bm.top("quel masque FFP3 ?", 1)[0][0] == 1


def test_rrf_rewards_agreement():
    fused = rrf([["a", "b", "c"], ["b", "d"]])
    assert max(fused, key=fused.get) == "b"


def test_hybrid_search_on_corpus(assistant):
    hits = assistant.retrieve("Qui décide de rebuter une pièce non conforme ?")
    assert hits[0].chunk.source == "procedure-non-conformites.md"


def test_keyword_only_match(assistant):
    hits = assistant.retrieve("EBITDA")
    assert hits and hits[0].chunk.source == "rapport-financier-s1-2026.html"
