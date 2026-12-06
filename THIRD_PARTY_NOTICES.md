# Third-party attribution and license scope

## Financial PhraseBank

Dataset: Financial PhraseBank, Malo et al., *Good Debt or Bad Debt: Detecting
Semantic Orientations in Economic Texts* (2014).
The dataset is distributed under **CC BY-NC-SA 3.0**; see
[DATA_LICENSE.md](DATA_LICENSE.md) for attribution, sources, and changes made
to the saved dataset representation.

## Qwen3-1.7B

Base model: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), Qwen Team.
All Qwen experiments use revision
`70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`.
Reference: [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).

The upstream model repository uses **Apache License 2.0**. An unmodified copy
of its LICENSE at this revision is included as
[LICENSES/Qwen-Apache-2.0.txt](LICENSES/Qwen-Apache-2.0.txt), including its original
Alibaba Cloud copyright notice. The saved tokenizer and chat template originate
from that checkpoint; the project also distributes newly trained LoRA adapter
weights, not the full pretrained model. The adapter configuration and weights
are described in the [model card](results/qlora/qlora_artifacts/adapter/README.md).

## Original project contributions

No blanket repository license or separate license for original code and adapter
contributions has been selected. Dataset and upstream model licenses do not
automatically grant permissions for all new work in this repository. The authors
should settle those terms before granting broader reuse rights, while retaining
the separate third-party notices and dataset restrictions.
