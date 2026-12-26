from scripts.prepare_training_data import build

EXAMPLES = [{"id": str(n), "summary": f"summary {n}", "checked_by_hand": n == 0} for n in range(40)]


def rows():
    return build(EXAMPLES, practice=[{"id": "p"}], test=[{"id": "t"}], text_of=lambda id: f"paper {id}")


def test_only_training_examples_carry_a_summary_to_learn_from():
    by_split = {}
    for row in rows():
        by_split.setdefault(row["split"], []).append(row)
    assert len(by_split["train"]) + len(by_split["validation"]) == 40
    assert by_split["validation"] and len(by_split["train"]) > len(by_split["validation"])
    assert [r["summary"] for r in by_split["test"] + by_split["practice"]] == ["", ""]


def test_the_model_trains_on_the_same_prompt_it_is_used_with():
    from summarization_model.summarize import build_prompt

    assert next(r for r in rows() if r["id"] == "7")["prompt"] == build_prompt("paper 7")


def test_refuses_a_test_paper_among_the_training_examples():
    import pytest

    with pytest.raises(ValueError, match="held-out"):
        build(EXAMPLES, practice=[], test=[{"id": "3"}], text_of=str)
