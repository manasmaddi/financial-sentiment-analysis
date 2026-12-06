# Experimental environments

The completed notebooks were run in Colab environments at different times.
They do not contain a complete environment freeze for every run. Do not treat
`requirements.txt` as a single tested lockfile for all experiments.

## Recorded versions

The zero-shot `prompt_comparison.csv` records the following environment:

| Component | Recorded version |
|---|---|
| PyTorch | 2.11.0+cu130 |
| CUDA reported by PyTorch | 13.0 |
| GPU | Tesla T4 |
| NumPy | 2.1.3 |
| Transformers | 5.24.1 |
| Hugging Face Hub | 1.33.0 |
| Accelerate | 1.16.0 |
| Tokenizers | 0.23.3 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| tqdm | 4.70.1 |

The baseline configuration records scikit-learn 1.6.1. The saved adapter
configuration records PEFT 0.22.0. The QLoRA installation cell requests
bitsandbytes 0.50.2 and Datasets 4.8.5, alongside the pinned shared libraries.
These installation requests are not a complete record of resolved runtime
dependencies. Full runtime versions for QLoRA and final evaluation were not saved.

## Dependency choices

- `requirements.txt` retains the shared versions requested by the notebooks
  and adds Matplotlib, which final evaluation imports.
- The previous global PyTorch 2.14.1 and NumPy 2.4.6 pins did not match the
  recorded zero-shot environment. They are removed rather than presented as
  versions used by every experiment. PyTorch and NumPy remain dependencies;
  their recorded zero-shot versions are listed above for reference.
- Hugging Face Hub 1.33.0 satisfies the Datasets 4.8.5 requirement
  `>=0.25.0,<2.0`. Avoid separately upgrading Hub to 2.x with that Datasets version.
- Matplotlib, joblib, PyArrow, tiktoken, and ipykernel were not fully versioned
  in the saved run records. Their entries are dependencies, not reconstructed
  exact versions. Tokenizers is installed through Transformers.

## Running the notebooks

Use the notebook installation cells with the CUDA-enabled PyTorch supplied by
the Colab runtime, restarting the kernel after package changes if necessary.
Select a Python GPU kernel for Qwen; the baseline does not require a GPU.
For a local environment, install an appropriate CUDA-enabled PyTorch build
before `python -m pip install -r requirements.txt`. No package installation or
new environment compatibility test was performed during repository cleanup.

Keep scikit-learn 1.6.1 when loading the saved baseline pipeline. Different
hardware, CUDA builds, or numerical-library versions can change results despite
seed 42 and deterministic generation. Consult recorded outputs and saved CSVs
for the original experiment; rerunning is not required to inspect those results.
