"""Tests at the one agreed seam: paper text in, four-part summary out.

The language model is the only thing replaced, because it is external and slow.
"""

from summarization_model.summarize import build_prompt, summarize

PAPER = (
    "Sleep loss harms memory. How sleep protects new memories in older mice "
    "has not been studied. We recorded brain activity in 40 mice. Mice that "
    "slept after training remembered the maze twice as well. These results "
    "suggest that sleep could be a target for treating memory loss."
)

FILLER = " ".join(["The mice that slept did better on the maze."] * 28)

GOOD = f"""# Goal
The team wanted to learn how sleep protects new memories in older mice. Memory often fades with age. They hoped to find out whether lost sleep is part of the reason.

# Context
- Nobody had looked at this in older mice. [stated: "How sleep protects new memories in older mice has not been studied."]
- Earlier work probably relied on young animals. [inferred]
- Poor sleep is bad for memory. [stated: "Sleep loss harms memory."]

# Summary
{FILLER}

# Conclusion
- Sleep might one day be used to treat memory loss. [stated: "sleep could be a target for treating memory loss"]
- The paper gives no timeline for treatment. [not stated]
- Mice are not people, so the result may not carry over. [inferred]
"""


def run(output, paper=PAPER):
    return summarize(paper, generate=lambda prompt: output)


def test_well_formed_summary_has_no_problems():
    result = run(GOOD)
    assert result.problems == []
    assert result.sections["Goal"].startswith("The team wanted")


def test_paper_text_reaches_the_model():
    seen = []
    summarize(PAPER, generate=lambda prompt: seen.append(prompt) or GOOD)
    assert PAPER in seen[0]


def test_missing_section_is_reported():
    result = run(GOOD.replace("# Conclusion", "# Final thoughts"))
    assert any("Conclusion" in p for p in result.problems)


def test_sections_out_of_order_are_reported():
    goal, rest = GOOD.split("# Context", 1)
    result = run("# Context" + rest + "\n" + goal)
    assert any("order" in p for p in result.problems)


def test_unlabelled_claim_is_reported():
    result = run(GOOD.replace(" [inferred]", "", 1))
    assert any("no label" in p and "young animals" in p for p in result.problems)


def test_claims_written_as_a_paragraph_are_reported():
    result = run(GOOD.replace("- Earlier work", "Earlier work"))
    assert any("bullet" in p for p in result.problems)


def test_invented_quote_is_reported():
    result = run(GOOD.replace("has not been studied.", "is a billion dollar gap."))
    assert any("not in the paper" in p for p in result.problems)


def test_quote_matches_despite_line_breaks_and_curly_punctuation():
    paper = PAPER.replace("older mice has not", "older\nmice has not")
    paper = paper.replace("Sleep loss harms", "The brain’s sleep loss harms")
    output = GOOD.replace(
        "How sleep protects new memories in older mice has not been studied.",
        "The brain's sleep loss harms memory.",
    )
    assert run(output, paper).problems == []


def test_stated_claim_without_a_quote_is_reported():
    result = run(GOOD.replace('[stated: "sleep could be a target for treating memory loss"]', "[stated]"))
    assert any("no label" in p for p in result.problems)


def test_too_long_and_too_short_are_reported():
    assert any("words" in p for p in run(GOOD.replace(FILLER, FILLER * 2)).problems)
    assert any("words" in p for p in run(GOOD.replace(FILLER, "Short.")).problems)


def test_supporting_quotes_do_not_count_towards_length():
    long_paper = PAPER + " " + "word " * 300
    output = GOOD.replace(
        "sleep could be a target for treating memory loss", ("word " * 300).strip()
    )
    assert run(output, long_paper).problems == []


def test_model_thinking_is_dropped():
    result = run("<think>\n# Goal\nhmm\n</think>\n" + GOOD)
    assert result.problems == []
    assert "hmm" not in result.text


def test_empty_paper_is_refused():
    import pytest

    with pytest.raises(ValueError):
        run(GOOD, paper="  \n")


def test_two_labels_on_one_claim_are_reported():
    result = run(GOOD.replace("[inferred]", '[stated: "made up"] [inferred]'))
    assert any("more than one label" in p for p in result.problems)
    assert any("not in the paper" in p for p in result.problems)


def test_instructions_copied_from_the_prompt_are_reported():
    for line in build_prompt("").splitlines():
        if line.startswith("- "):
            copied = line.split(" [")[0].removeprefix("- ")
            result = run(GOOD.replace("Earlier work probably relied on young animals.", copied))
            assert any("copied from the prompt" in p for p in result.problems), copied


def test_malformed_label_is_reported():
    result = run(GOOD.replace("[inferred]", '[inferred: "a hunch"] [not stated]'))
    assert any("malformed label" in p for p in result.problems)


def test_goal_shorter_than_three_sentences_is_reported():
    result = run(GOOD.replace(" Memory often fades with age.", ""))
    assert any("Goal" in p and "2 sentences" in p for p in result.problems)


def test_abbreviations_and_decimals_do_not_count_as_sentences():
    result = run(GOOD.replace("Memory often fades with age. They", "In E. coli, 2.5 times more, e.g. at night, they"))
    assert any("Goal" in p and "2 sentences" in p for p in result.problems)


def test_wrong_number_of_bullets_is_reported():
    result = run(GOOD.replace("- Earlier work probably relied on young animals. [inferred]\n", ""))
    assert any("Context" in p and "2 bullets" in p for p in result.problems)


def test_a_faulty_summary_is_retried_until_one_is_clean():
    replies = iter(["# Goal\nToo short.", GOOD, "never reached"])
    result = summarize(PAPER, generate=lambda prompt: next(replies), attempts=3)
    assert result.problems == []
    assert next(replies) == "never reached"


def test_the_least_faulty_summary_is_kept_when_none_is_clean():
    one_problem = GOOD.replace("[inferred]", "", 1)
    replies = iter(["# Goal\nToo short.", one_problem, "nothing"])
    result = summarize(PAPER, generate=lambda prompt: next(replies), attempts=3)
    assert len(result.problems) == 1


def test_style_examples_reach_the_model_before_the_paper():
    seen = []
    summarize(PAPER, generate=lambda prompt: seen.append(prompt) or GOOD, examples=["EDITED EXAMPLE"])
    assert seen[0].index("EDITED EXAMPLE") < seen[0].index(PAPER)
