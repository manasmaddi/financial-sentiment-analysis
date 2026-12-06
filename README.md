# Financial Sentiment Analysis

Academic Track B6 project comparing TF-IDF + Logistic Regression, zero-shot Qwen3-1.7B, and QLoRA fine-tuning on Financial PhraseBank.



```text
financial-sentiment-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── 01_TFIDF_Baseline.ipynb
│   ├── 02_ZeroShot.ipynb
│   └── 03_QLoRA.ipynb
├── data/
│   └── dataset_splits.csv
└── results/
    ├── tfidf_artifacts/
    ├── zero_shot/
    └── qlora/
```

## Experiment

The saved stratified split contains 790 training, 170 validation, and 169 test sentences. Labels are 0 = negative, 1 = neutral, and 2 = positive. Reuse `data/dataset_splits.csv`; do not generate different splits for each approach.

Validation is used for baseline hyperparameter and zero-shot prompt selection. QLoRA uses one fixed three-epoch run with seed 42. The notebooks do not perform the final test comparison. An early baseline version inspected test results; those results did not guide the revised selection procedure.

## Run locally or with VS Code and Colab

Use Python 3.11 or newer. For a local environment, install dependencies with `python -m pip install -r requirements.txt`. Open notebooks from this project root or the `notebooks/` directory.

For Qwen GPU work, select a Colab T4 server's Python kernel in VS Code. Use the notebook's installation cell and restart the kernel afterward. Right-click the local **data folder** in Explorer and select **Upload to Colab**, choosing the same server. It should create `/content/data/dataset_splits.csv`.

The notebooks use the local project root when run locally and `/content` when run on Colab. Results go into `results/tfidf_artifacts/`, `results/zero_shot/`, or `results/qlora/` in that environment. The QLoRA notebook already includes the prompt and revision selected by the zero-shot experiment.

## Bring Colab results into this local folder

Colab cannot write directly to your Mac's `ml` directory. A printed `/content/...` path belongs to the remote server.

1. In the QLoRA notebook, run only the final ZIP export cell after results have been saved. It also works with the `output_dir` from an existing completed session; no retraining is needed.
2. In VS Code's Colab **Contents** panel, refresh and locate the ZIP at the printed path.
3. Right-click **qlora.zip → Download** and choose this project's local **results/** folder.
4. Extract the ZIP there. Its adapter files and evaluation files belong under **results/qlora/**. On macOS, opening `qlora.zip` normally creates the `qlora` folder; merge its contents with the existing empty folder if prompted.

Similarly, download the zero-shot CSV files into `results/zero_shot/`. Local baseline artifacts have already been moved into `results/tfidf_artifacts/`. Result directories may be empty until remote files are downloaded; saved notebook outputs alone do not copy remote artifacts to your computer.

Keep adapter weights backed up locally. Large model files and ZIP downloads are excluded by `.gitignore`; evaluation CSV/JSON files can be committed.
