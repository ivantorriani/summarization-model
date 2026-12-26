from summarization_model.factcheck import fact_check, sentences

SUMMARY = """# Goal
Cats sleep a lot. Nobody knew why.

# Context
- Sleep matters. [stated: "sleep matters"]

# Summary
They tested 10 cats. All of them slept.

The cats dreamed."""


def test_splits_into_sentences_but_keeps_a_bullet_and_its_label_together():
    assert sentences(SUMMARY) == [
        "Cats sleep a lot.",
        "Nobody knew why.",
        '- Sleep matters. [stated: "sleep matters"]',
        "They tested 10 cats.",
        "All of them slept.",
        "The cats dreamed.",
    ]


def test_only_the_wrong_sentences_change():
    reply = '1 | "cats sleep" | none | OK\n4 | "we tested 12 cats" | 12, not 10 | FIX | They tested 12 cats.\n5 | "slept" | none | OK'
    result = fact_check("paper", SUMMARY, lambda prompt: reply)
    assert result.text == SUMMARY.replace("10 cats", "12 cats")
    assert result.fixes == [("They tested 10 cats.", "They tested 12 cats.")]


def test_a_fixed_bullet_stays_a_bullet():
    result = fact_check("paper", SUMMARY, lambda prompt: "3 | none | not in the paper | FIX | Sleep may matter. [inferred]")
    assert "- Sleep may matter. [inferred]\n" in result.text


def test_the_model_sees_the_paper_and_the_numbered_sentences():
    seen = []
    fact_check("THE PAPER", SUMMARY, lambda prompt: seen.append(prompt) or "")
    assert "THE PAPER" in seen[0] and "4. They tested 10 cats." in seen[0]


def test_reports_sentences_the_model_skipped():
    result = fact_check("paper", SUMMARY, lambda prompt: '1 | "x" | none | OK\n2 | "x" | none | OK')
    assert result.unchecked == 4


def test_a_fixed_bullet_that_lost_its_label_gets_the_old_one_back():
    result = fact_check("paper", SUMMARY, lambda prompt: "3 | none | too strong | FIX | - Sleep may matter.")
    assert '- Sleep may matter. [stated: "sleep matters"]\n' in result.text
