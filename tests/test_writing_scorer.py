import numpy as np

from ielts_tutor.importers.textquality import Vocab
from ielts_tutor.writing.evaluate import fit_weights
from ielts_tutor.writing.features import extract
from ielts_tutor.writing.scorer import overall_band, qwk, round_half


def test_overall_band_follows_ielts_rounding():
    assert overall_band({"TR": 6, "CC": 6, "LR": 6, "GRA": 6.5}) == 6.0  # 6.125
    assert overall_band({"TR": 6, "CC": 6, "LR": 6.5, "GRA": 6.5}) == 6.5  # 6.25 -> 6.5
    assert overall_band({"TR": 6.5, "CC": 6.5, "LR": 7, "GRA": 7}) == 7.0  # 6.75 -> 7
    assert round_half(6.74) == 6.5 and round_half(9.7) == 9.0


def test_qwk_perfect_and_off_by_one():
    y = [5, 5.5, 6, 6.5, 7, 7.5, 8]
    assert qwk(y, y) == 1.0
    assert 0.8 < qwk(y, [v + 0.5 for v in y]) < 1.0
    assert qwk(y, y[::-1]) < 0


def test_features_count_linkers_paragraphs_and_spelling():
    essay = ("Firstly, cities are crowded. However, people still move there.\n\n"
             "Moreover, jobs are concentrated in cities. In conclusion, I agre with this view.")
    f = extract(essay, "Why do people move to cities?", "task2", Vocab(set(
        "firstly cities are crowded however people still move there moreover jobs concentrated in conclusion i with "
        "this view".split())))
    assert f.paragraphs == 2 and f.sentences == 4
    assert f.linker_types == 4  # firstly, however, moreover, in conclusion
    assert f.unknown_word_ratio > 0  # "agre"
    assert f.prompt_overlap > 0.5 and f.words_vs_min < 0.2


def test_fit_weights_prefers_the_accurate_source():
    y = np.array([5, 6, 7, 8, 6.5, 5.5])
    w = fit_weights(y + 0.05, np.full(6, 6.5), y + np.array([1, -1, 1, -1, 1, -1]), y)
    assert w[0] >= 0.9


def test_mazlumi_import_splits_dedups_and_excludes_official(tmp_path):
    from ielts_tutor.datasets import load_mazlumi

    essay = " ".join(["The chart shows how waste is treated in three countries."] * 6)
    other = " ".join(["Some people think cities are better places to live in."] * 6)
    official = " ".join(["Official examiner sample essay text about public transport."] * 7)
    head = "ID,Task_Type,Question,Essay,Examiner_Comments,Overall_Score\n"
    (tmp_path / "train.csv").write_text(head + f'1,1,Q1,"{essay}",None,6.5\n2,2,Q2,"{other}",Good,7.0\n'
                                        f'3,2,Q3,"{official}",None,6.0\n')
    (tmp_path / "validation.csv").write_text(head + f'4,1,Q1,"{essay}",None,6.5\n')  # duplicate of a train essay
    train, hold, report = load_mazlumi(tmp_path, [official])
    assert [(s.task, s.scores) for s in train] == [("task1", {"overall": 6.5}), ("task2", {"overall": 7.0})]
    assert hold == [] and report["dropped"] == {"duplicate": 1, "official": 1, "bad": 0}
    assert train[1].comments == "Good" and train[0].comments is None


def test_overall_target_predicts_one_band_for_every_criterion():
    from ielts_tutor.rag.embed import HashingEmbedder
    from ielts_tutor.rag.schema import ScoredSample
    from ielts_tutor.writing.scorer import CRITERIA, EmbeddingCache, WritingScorer

    words = "students learn online at home because it is cheap flexible and modern".split()
    samples = [ScoredSample(sample_id=f"s{i}", skill="writing", task="task1" if i % 2 else "task2", prompt_text="Q",
                            response_text=" ".join(words * (2 + int(b))), scores={"overall": b})
               for i, b in enumerate([5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0] * 6)]
    cache = EmbeddingCache(HashingEmbedder(), None)
    scorer = WritingScorer(target="overall", feature_set="hand", k=5)
    scorer.fit(samples, cache, Vocab(set(words)), folds=3)
    p = scorer.predict(" ".join(words * 9), "Q", "task1", cache, Vocab(set(words)))
    assert len({p.model[c] for c in CRITERIA}) == 1 and 6.0 <= p.model["TR"] <= 8.0
