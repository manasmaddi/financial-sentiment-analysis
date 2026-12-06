---
base_model: Qwen/Qwen3-1.7B
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- financial-sentiment
---

# Qwen3-1.7B Financial Sentiment Adapter

This adapter classifies English financial news sentences as negative, neutral,
or positive for an academic comparison with TF-IDF and zero-shot prompting.
It requires [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`; it is not a standalone full model.

## Training

- Data: 790 training sentences from the project's fixed Financial PhraseBank
  split; 170 validation and 169 test sentences remain separate.
- Prompt: the validation-selected zero-shot label definitions prompt, saved
  in `../validation_results.json`. Thinking is disabled.
- Base: frozen 4-bit NF4 weights, double quantization, FP16 computation.
- LoRA: rank 8, alpha 16, dropout 0.05, all linear layers targeted, no bias
  adaptation; PEFT 0.22.0.
- One run: seed 42, three epochs, learning rate `1e-4`, batch size 2,
  gradient accumulation 8, 5% warmup, linear decay, and AdamW.
- Loss: target response and EOS only; prompt and padding are masked. Inputs
  are padded to 256 tokens; the recorded longest training example is 150 tokens.

## Evaluation

| Partition | Sentences | Accuracy | Macro F1 | Invalid responses |
|---|---:|---:|---:|---:|
| Validation | 170 | 0.9882 | 0.9794 | 0 |
| Test | 169 | 0.9645 | 0.9547 | 0 |

Evaluation uses the saved prompt, greedy decoding, and at most eight new tokens.
Responses are cleaned and matched to the three labels; invalid responses count
as errors. The final test run loads adapters with `is_trainable=False`.

## Intended use and limitations

Intended for reproducing this academic sentiment experiment, rather than making
financial decisions. Results concern a small, imbalanced subset and one seed.
Possible pretraining overlap is unaudited, an earlier baseline inspected test
results, and zero-shot FP16 versus QLoRA 4-bit precision complicates attribution
of the performance difference solely to fine-tuning.

## Attribution and licensing

Base model and tokenizer: Qwen Team, Apache 2.0; see
[third-party notices](../../../../THIRD_PARTY_NOTICES.md) and the
[upstream license copy](../../../../LICENSES/Qwen-Apache-2.0.txt).
Training dataset: Financial PhraseBank, Malo et al., CC BY-NC-SA 3.0; see
[dataset attribution](../../../../DATA_LICENSE.md). No separate license for
original adapter contributions has been assigned; do not infer blanket licensing
from the base model or dataset license.
