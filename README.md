# summarization-model

Plain, high-level summaries of research papers for smart readers outside the field. In progress: no model has been trained or published yet. See [spec.txt](spec.txt) for the plan.

## Use

Needs Python 3.10+ and [Ollama](https://ollama.com) with a model installed.

```bash
python3 -m scripts.run_baseline gemma3:4b --set practice --limit 1
```

This summarizes a paper and checks the format: four sections, length, a label on each claim, and that every quote really is in the paper. It does not check whether the summary is true. That is judged by hand with [SCORING.md](SCORING.md).

## Papers

`data/test_papers.json` lists 20 held-out eLife papers and `data/practice_papers.json` lists 5 for adjusting prompts. All are CC BY, and authors and DOIs are recorded in the files. Never train on either set.

Methods sections, references, figures and tables are left out of the text sent to the model.

## Training examples

`data/training_papers.json` lists 300 CC BY or CC0 eLife papers, none of them in the test, practice or style example sets. A larger open model drafts a summary of each. This needs a Hugging Face account with inference credit.

```bash
hf auth login
python3 -m scripts.draft_training_examples
```

The model then fact-checks each draft against its paper. That misses some mistakes, so at least 50 are also checked by hand:

```bash
python3 -m scripts.hand_check export   # puts 50 in review/ to edit
python3 -m scripts.hand_check save     # saves the ones marked "Checked: yes"
```

## Train

`colab/train.ipynb` fine-tunes Qwen3-4B-Instruct-2507 on Google Colab's free T4 GPU. Write its data file, then upload both files at [colab.research.google.com](https://colab.research.google.com) and follow the steps at the top of the notebook. The data file goes in the Files pane, not through the in-cell prompt, which a browser agent cannot reach:

```bash
python3 -m scripts.prepare_training_data
```

Run it with `TEST_RUN = True` first. The practice and test papers are in the data file without summaries. The notebook never trains on them, only writes summaries of them afterwards.

## Test

```bash
python3 -m pytest
```
