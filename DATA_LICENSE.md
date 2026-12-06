# Financial PhraseBank attribution and licensing

Financial PhraseBank was introduced by Malo et al. in *Good Debt or Bad Debt:
Detecting Semantic Orientations in Economic Texts* (2014;
[paper/preprint](https://arxiv.org/abs/1307.5336)). Credit belongs to the original
dataset authors and annotators.

Sources:

- [Financial PhraseBank dataset card](https://huggingface.co/datasets/takala/financial_phrasebank)
- [MTEB Financial PhraseBank mirror](https://huggingface.co/datasets/mteb/financial_phrasebank),
  used by the baseline loading code for the `sentences_allagree` data

The dataset card identifies the license as **Creative Commons Attribution-
NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)**:
[license summary](https://creativecommons.org/licenses/by-nc-sa/3.0/) and
[legal text](https://creativecommons.org/licenses/by-nc-sa/3.0/legalcode).
Reuse must follow those terms, including attribution, noncommercial use,
identifying changes, and ShareAlike requirements for adaptations.

This project uses the 1,129 records actually loaded and saved during the
experiment, not a claim to redistribute the complete original corpus.
`data/dataset_splits.csv` retains sentence text and sentiment labels and adds
row IDs, fixed split assignments, and within-split positions. The numerical
mapping is 0 = negative, 1 = neutral, 2 = positive. Prediction and error-analysis
tables, and some notebook outputs, also reproduce dataset sentences.
These copies of dataset content retain the dataset's licensing obligations.

This notice does not assign a license to original project code, Qwen's pretrained
model, or new adapter contributions. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for the separate model license. Training on a dataset does not justify assuming
that every artifact has the same license; clarify the applicable terms before
downstream redistribution or commercial use.
