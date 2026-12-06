# Financial Sentiment Analysis

**Track B6: TF-IDF vs. Zero-Shot Prompting vs. LoRA Fine-Tuning**

This academic project classifies English financial news sentences as negative,
neutral, or positive. The research question is whether adapting Qwen3-1.7B with
QLoRA improves on a traditional classifier and whether zero-shot prompting is
sufficient on the same dataset split.

## Dataset

The experiment uses the **1,129 records loaded from a Financial PhraseBank
`sentences_allagree` mirror**, rather than the full original corpus.
The saved [dataset split](data/dataset_splits.csv) contains original sentences,
numeric labels, row IDs, partition assignments, and within-partition positions.

| Label | Class | Sentences |
|---|---|---:|
| 0 | Negative | 152 |
| 1 | Neutral | 692 |
| 2 | Positive | 285 |
| | Total | 1,129 |

The fixed stratified 70/15/15 split contains **790 training, 170 validation, and
169 test sentences**, with seed 42. All models reuse this membership and order.
Financial PhraseBank is attributed to Malo et al.; its dataset license is
**CC BY-NC-SA 3.0**, including attribution and noncommercial restrictions.
See [DATA_LICENSE.md](DATA_LICENSE.md) for sources, scope, and license details.

## Methodology

1. **TF-IDF + Logistic Regression.** Compare 24 configurations covering
   regularization, class weights, n-grams, and minimum document frequency.
   Select by validation macro F1. The selected pipeline uses `C=10`, balanced
   class weights, unigrams, and `min_df=1`; it is fitted on training data only.
   Five-fold stratified cross-validation on the training partition reports
   variability with the selected settings fixed.
2. **Zero-shot Qwen3-1.7B.** Compare three instruction prompts on validation
   data without training or labelled examples in the prompt. Select the label
   definitions prompt by validation macro F1. Load the model in FP16.
3. **QLoRA Qwen3-1.7B.** Reuse the selected prompt with a frozen NF4 4-bit base,
   double quantization, and FP16 computation. Train LoRA adapters with rank 8,
   alpha 16, dropout 0.05, and all linear layers targeted. One seed-42 run uses
   three epochs, learning rate `1e-4`, batch size 2, accumulation 8, and 5% warmup.
   Loss applies only to the target response, with prompt and padding masked.

Both Qwen approaches use checkpoint
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, disabled thinking, and greedy decoding
with at most eight new tokens. Responses are cleaned and mapped to the same
three labels; invalid responses receive -1 and count as errors. Final evaluation
loads the saved models sequentially to limit GPU memory use, without refitting.

## Recorded results

Accuracy is the proportion correct. Macro F1 gives equal weight to each class,
which matters because neutral sentences are the majority.

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 | Test errors |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | 0.8882 | 0.8487 | 0.8580 | 0.8045 | 24 |
| Zero-shot Qwen3 | 0.8765 | 0.8266 | 0.8521 | 0.8164 | 25 |
| QLoRA Qwen3 | 0.9882 | 0.9794 | 0.9645 | 0.9547 | 6 |

All three models produced zero invalid test predictions. The baseline's
training-fold mean and sample standard deviation are **0.7877 ± 0.0597 macro
F1** and **0.8481 ± 0.0307 accuracy**. These fold summaries are descriptive,
not confidence intervals or an unbiased evaluation of the tuning procedure.

QLoRA has the highest scores on this split and reduces errors by **75%** relative
to TF-IDF and **76%** relative to zero-shot. Zero-shot has slightly higher test
macro F1 but slightly lower accuracy than TF-IDF; it does not clearly dominate
the baseline. QLoRA's six mistakes include understated positive statements and
profit-to-loss comparisons. These observations do not establish statistical
significance or performance on other datasets.

## Project structure

```text
notebooks/
  01_TFIDF_Baseline.ipynb
  02_ZeroShot.ipynb
  03_QLoRA.ipynb
  04_FinalEvaluation.ipynb
data/
  dataset_splits.csv
results/
  tfidf_artifacts/                       # Pipeline, configuration, tuning and CV
  zero_shot/zero_shot/                   # Prompt comparison and validation predictions
  qlora/qlora_artifacts/                 # Validation files and adapter/ with weights
  final_evaluation/
    evaluation_artifacts/               # Predictions, metrics and two figures
    error_analysis.csv                  # Six QLoRA errors and all model predictions
```

The nested folders reflect downloaded artifacts and are intentionally retained.
Notebook-generated paths and submitted artifact locations differ as follows:

| Experiment | Generated path relative to runtime/project root | Submitted location |
|---|---|---|
| TF-IDF | `results/tfidf_artifacts/` | Same |
| Zero-shot | `results/zero_shot/` | `results/zero_shot/zero_shot/` |
| QLoRA | `results/qlora/` | `results/qlora/qlora_artifacts/` |
| Final evaluation | `evaluation_artifacts/` | `results/final_evaluation/evaluation_artifacts/` |

The final-evaluation notebook reads the submitted nested model paths. When
repeating earlier experiments, place downloaded outputs at those locations
before final evaluation. The error-analysis section also accepts the submitted
test prediction path. Preserve the published results separately before rerunning.

## Reproduction and environment

Use a Python notebook kernel. The baseline runs on CPU; Qwen inference and
QLoRA training require a CUDA GPU for these notebooks, developed for a Colab T4.
See [ENVIRONMENT.md](ENVIRONMENT.md) for dependencies and the environments
actually recorded. `requirements.txt` is a shared dependency list, not a claim
that every experiment used one identical environment.

1. Obtain this repository including the saved pipeline and adapter weights.
   For Colab or VS Code's Colab extension, upload `data/` and `results/` to the
   same runtime, preserving their folder structure under `/content`.
2. Use the notebook installation cell; restart the kernel if required by a
   package update. Retain the runtime's CUDA-enabled PyTorch installation.
3. To reproduce the full workflow, run notebooks 01–04 in order, keeping the
   saved splits and selected settings fixed. To evaluate existing models only,
   use notebook 04; retraining is unnecessary. Its error analysis can read saved
   predictions without rerunning inference.
4. Download remote results separately: Colab files are not automatically saved
   into the local repository. Preserve the locations in the table above.

The required trained files are
`results/tfidf_artifacts/tfidf_logistic_regression.joblib` and
`results/qlora/qlora_artifacts/adapter/adapter_model.safetensors`, alongside the
adapter configuration and tokenizer. Selective `.gitignore` exceptions allow
these two final model files to be committed while excluding temporary weights.
The adapter is about 33.3 MiB; include it with Git rather than GitHub's
25 MiB browser upload. The full pretrained Qwen weights are downloaded from
Hugging Face at the fixed revision and are not stored in this repository.

## Limitations

- Financial PhraseBank is public, so overlap with Qwen's pretraining data
  cannot be ruled out and has not been audited.
- An earlier baseline version inspected test results. Subsequent selection used
  validation only, but the test set was not completely untouched in development.
- QLoRA was trained once with seed 42; training-seed uncertainty is unmeasured.
- Zero-shot uses FP16 weights, whereas QLoRA uses a 4-bit base with FP16
  computation. The comparison includes this precision difference.
- Results concern a small, imbalanced subset and one fixed split. Validation
  results used for selection are not independent final performance estimates.

## References and licensing

- Malo et al. (2014), *Good Debt or Bad Debt: Detecting Semantic Orientations in
  Economic Texts* ([paper](https://arxiv.org/abs/1307.5336));
  [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank)
  and the [MTEB mirror](https://huggingface.co/datasets/mteb/financial_phrasebank).
- Qwen Team, [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) and
  [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).

Dataset licensing (CC BY-NC-SA 3.0) is separate from Qwen's model/tokenizer
licensing (Apache 2.0). See [third-party notices](THIRD_PARTY_NOTICES.md) and the
[adapter model card](results/qlora/qlora_artifacts/adapter/README.md).
No separate license has been assigned to the original project code or adapter
contributions; the authors should choose appropriate terms before granting
reuse permissions. Upstream licenses do not automatically license all project work.
