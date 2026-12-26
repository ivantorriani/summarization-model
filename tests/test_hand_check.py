import json

from scripts.hand_check import export, save

ROWS = [
    {"id": "1", "title": "Cats", "doi": "10.1/1", "summary": "Cats sleep.", "fixes": [], "checked_by_hand": False},
    {"id": "2", "title": "Dogs", "doi": "10.1/2", "summary": "Dogs bark.", "fixes": [], "checked_by_hand": False},
]


def test_only_files_marked_checked_are_saved_back(tmp_path):
    data = tmp_path / "examples.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    export(data, tmp_path / "review", count=2)

    cats = tmp_path / "review" / "1.md"
    cats.write_text(cats.read_text().replace("Checked: no", "Checked: yes").replace("Cats sleep.", "Cats nap."))
    assert save(data, tmp_path / "review") == 1

    first, second = map(json.loads, data.read_text().splitlines())
    assert (first["summary"], first["checked_by_hand"]) == ("Cats nap.", True)
    assert second == ROWS[1]


def test_export_never_overwrites_a_file_being_edited(tmp_path):
    data = tmp_path / "examples.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    export(data, tmp_path / "review", count=2)
    (tmp_path / "review" / "1.md").write_text("my edits")
    export(data, tmp_path / "review", count=2)
    assert (tmp_path / "review" / "1.md").read_text() == "my edits"
