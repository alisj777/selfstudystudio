from ielts_tutor.importers.explanations import explanation_books, find_explanation, segment, to_records

# OCRed pages, simplified: no running headers, headings garbled the way OCR garbles them.
PAGES = {
    0: "目 录 CONTENTS\nTest 1 ...... 1\nTest 2 ...... 40",
    1: "Section I\n场景介绍\n一位学生致电询问。\n答案速查: 1.litter 2.dogs 3.insects 4.wall\n\n"
       "2. 题干词 dog 易定位，原文 dogs must be kept on a lead，注意填复数，答案为 dogs。",
    2: "Section 2\n12. 本题定位词 bus，原文 the bus leaves at 10，答案为 B 选项。\nSection 3\n讨论。\nSection 4\n讲座。",
    3: "© Rath A\n难度系数: ***\n题号 定位词 文中对应点 题目解析\nQuestions 1~6\n"
       "3. 题干: The railway was built in 1863. 定位第二段，答案为 TRUE。",
    4: "Reading Passage 2\nQuestions 14~19\n15. 题干词 tunnel 定位第五段，答案为 tunnels。",
    5: "Task 1\n考生作文点评。\n\nTask 2\n本文立场清楚。",
    6: "Part 1\nWhere do you live?\n\nPart 2\nDescribe a place.\n\nPart 3\nDiscussion.",
    7: "Part 1\n场景介绍\n第二套听力。\n\n5. 原文 the fee is 35 pounds，答案为 35。",
    8: "Part 2\n导游介绍。\nReading Passage 1\n第二套阅读。",
}


def _records():
    return to_records(segment(PAGES), [17], "17.pdf")


def test_segment_follows_listening_reading_writing_speaking_order():
    ids = [r.section_id for r in _records()]
    assert ids == [
        "cam17-t1-listening-p1", "cam17-t1-listening-p2", "cam17-t1-listening-p3", "cam17-t1-listening-p4",
        "cam17-t1-reading-p1", "cam17-t1-reading-p2",
        "cam17-t1-writing-p1", "cam17-t1-writing-p2",
        "cam17-t1-speaking-p1", "cam17-t1-speaking-p2", "cam17-t1-speaking-p3",
        "cam17-t2-listening-p1",  # "Part 1" after Speaking starts the next test
        "cam17-t2-listening-p2", "cam17-t2-reading-p1",
    ]
    reading2 = next(r for r in _records() if r.section_id == "cam17-t1-reading-p2")
    assert reading2.questions == [[14, 19]] and reading2.pages == [5]


def test_find_explanation_skips_the_answer_list_and_matches_number_or_answer():
    recs = _records()
    sec, para = find_explanation(recs, 17, "1", "listening", 2, ["dogs"])
    assert sec.part == 1 and para.startswith("2. 题干词 dog")
    sec, para = find_explanation(recs, 17, "1", "reading", 15, ["tunnels"])
    assert sec.section_id == "cam17-t1-reading-p2"
    assert find_explanation(recs, 17, "1", "listening", 9, ["wall"]) is None


def test_multi_book_file_is_split_and_general_training_relabelled():
    acad = "Section 1\n听力\nSection 2\n听力\nReading Passage 1\n阅读\nTask 1\n写作"
    gt = "Section 1\nGT 阅读\nSection 2\nGT 阅读\nTask 1\n书信"
    book = [acad] * 4 + [gt] * 2
    pages = dict(enumerate(["前言\nTask 2\n序"] + book + book))  # two books in one file
    recs = to_records(segment(pages), [4, 5], "4-5.pdf")
    tests = {(r.book, r.test) for r in recs}
    assert tests == {(b, t) for b in (4, 5) for t in ("1", "2", "3", "4", "A", "B")}
    assert {r.skill for r in recs if r.test == "A"} == {"reading", "writing"}


def test_explanation_books_from_file_names():
    assert explanation_books("4-5-6.pdf") == [4, 5, 6]
    assert explanation_books("17.pdf") == [17]
    assert explanation_books("剑19解析（A类）.pdf①.pdf") == [19]
    assert explanation_books("剑桥雅思真题精讲20学术类.pdf") == [20]


def _section(text: str, part: int = 1):
    from ielts_tutor.importers.explanations import ExplanationSection

    return ExplanationSection(section_id="cam5-t1-listening-p1", book=5, test="1", skill="listening", part=part,
                              pages=[1], text=text, source="x")


def test_script_sentence_numbers_and_other_questions_are_not_matched():
    sec = _section("2. It's a less common spelling of the name. 这个名字的拼写不太常见。\n\n"
                   "1~10题都是笔记填空。第4题注意答案后面有迷惑信息 a month。\n\n"
                   "3，题干词 address 原文重现。本题定位简单。")
    assert find_explanation([sec], 5, "1", "listening", 2, ["27.01.1973"]) is None  # script sentence 2
    assert find_explanation([sec], 5, "1", "listening", 9, ["month"]) is None  # paragraph is about question 4
    assert find_explanation([sec], 5, "1", "listening", 3, ["Hardie"])[1].startswith("3，题干词")


def test_group_discussion_names_the_question():
    sec = _section("1一4题为笔记填空题。其中第1题答案前面有迷惑性信息; 第2题答案后面有两个信息。")
    assert find_explanation([sec], 5, "1", "listening", 2, ["15"]) is not None


def test_quick_answer_lists_fill_missing_keys_and_check_agreement():
    from ielts_tutor.importers.answer_keys import AnswerKey
    from ielts_tutor.importers.explanations import fill_missing_keys

    sec = _section("答案速查: 1.litter 2.dogs 3.insects\n4.butterflies 10. 35/ thirty five\n\n本节的题型为笔记填空题。")
    keys = [AnswerKey(key_id=f"k{q}", book=5, test="1", module="both", skill="listening", question=q, answers=[a])
            for q, a in ((1, "litter"), (2, "cats"), (4, "butterflies"))]
    fills, rep = fill_missing_keys(keys, [sec])
    assert sorted((k.question, k.answers) for k in fills) == [(3, ["insects"]), (10, ["35", "thirty five"])]
    assert rep["compared"] == 3 and rep["agree"] == 2


def test_ocr_passes_vote_per_question():
    from ielts_tutor.importers.answer_keys import AnswerKey, _vote

    def k(q, a):
        return AnswerKey(key_id="x", book=14, test="1", module="both", skill="listening", question=q, answers=[a])

    out = _vote([[k(4, "2850 (sterling)")], [k(4, "250 (sterling)"), k(5, "phone")], [k(4, "250 (sterling)")]])
    assert [(x.question, x.answers) for x in out] == [(4, ["250 (sterling)"]), (5, ["phone"])]
