# graph_mllm

This repository contains the code, data and results of my master's thesis at the Technical University of Munich. The thesis evaluates how well a multimodal large language model (Qwen3.8-Flash-Next) counts the edges of graph images. It uses the VGCure benchmark and our own generated graphs, drawn under different layouts, labels and arrowheads, and tests different prompts.

## Contents

- `src/graph_mllm/`: graph generation, drawing, questions, model queries and scoring
- `scripts/`: the scripts that run each step
- `configs/`: one file per dataset or experiment. The first lines say which thesis section it belongs to.
- `data/generated/`: the generated graphs, layouts and questions
- `results/`: all model answers, scores, statistics and figures

The code uses letters for the conditions: A Default, B Readable, C No-Edge-Labels, D Letters, E Letters-No-Edge-Labels, F Same-Edge-Label, G Numbered-Edges, M No-Arrows, N Big-Arrows, O Hub-Last, I Isolated.

The graph images and the official VGCure test set are not included. The images can be drawn again from the saved graphs (`scripts/generate_*.py`). The VGCure data can be downloaded from https://github.com/AAAndy-Zhu/VGCure.

## Usage

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The results can be recomputed from the saved answers without querying the model:

```powershell
.venv\Scripts\python scripts\evaluate_experiment.py configs\exp_readability_B_en.yaml
.venv\Scripts\python scripts\compute_statistics.py
.venv\Scripts\python scripts\make_thesis_figures.py
```

New queries need an API key in a `.env` file (see `.env.example`).
