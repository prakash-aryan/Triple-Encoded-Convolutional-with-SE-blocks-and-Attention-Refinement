# TECSAR

Code for the article "TECSAR: a triple-encoded convolutional architecture with squeeze-excitation and attention refinement for IoT botnet detection" by Prakash Aryan, Aimy Acksa Shaji, Pranav M. Pawar, Mithun Mukherjee and Raja Muthalagu, International Journal of Machine Learning and Cybernetics, DOI 10.1007/s13042-026-03460-3.

TECSAR classifies records of IoT network traffic as benign or as one of the attack classes. The model reads one record of tabular features. A per-feature tokeniser gives every input feature its own learned embedding, so the convolutional and attention stages work on a sequence with one token per feature.

## Branches

| Branch | Content |
|---|---|
| `main` | Code of the article: the tokenised model, the baseline architectures and the experiment scripts. Start here. |
| `linear-projection` | Earlier implementation, in which a linear projection gives the convolutional and attention stages a sequence of length one. |

`git diff linear-projection main` lists everything that `main` adds.

## Getting started

- [ ] Clone the repository.

  ```bash
  git clone https://github.com/prakash-aryan/Triple-Encoded-Convolutional-with-SE-blocks-and-Attention-Refinement.git
  cd Triple-Encoded-Convolutional-with-SE-blocks-and-Attention-Refinement
  ```

- [ ] Create an environment and install the packages with [uv](https://docs.astral.sh/uv/).

  ```bash
  uv venv --python 3.10
  source .venv/bin/activate
  uv pip install -r requirements.txt
  ```

- [ ] Run the self-test of the model. It needs no data.

  ```bash
  python experiments/tecsar_tokenized.py
  ```

  It prints the sequence length, the number of attention tokens and the parameter count for both datasets and ends with `all assertions passed`.

- [ ] Download the datasets and place them as described under [Data](#data).
- [ ] Run an experiment, for example the comparison of the seven architectures on CIC-IoT-2023.

  ```bash
  python experiments/equal_budget_tuning.py --dataset cic --rows 2170176 --final-seeds 0 1 2 --out cic_equal_budget.json
  ```

  The call writes `cic_equal_budget_search.csv` and `cic_equal_budget_final.csv`. `experiments/seed_extend.py` reads the second file.

Every script writes its results as CSV or JSON files into the current folder. `experiments/interpret_tokenized.py` is the exception and writes `interpret_tokenized.npz` next to itself. `--help` lists the options of each script in `experiments/`.

## Data

The four datasets are public. None of them is stored in this repository.

| Dataset | Source | Expected location |
|---|---|---|
| N-BaIoT | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot) | `combined_data.csv` in the repository root |
| CIC-IoT-2023 | [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/iotdataset-2023.html) | `Merged01.csv`, `Merged15.csv` and `Merged22.csv` in `datasets/ciciot2023/` |
| UNSW-NB15 | University of New South Wales | `datasets/unsw/UNSW_NB15_training-set.csv` and `datasets/unsw/UNSW_NB15_testing-set.csv` |
| TON_IoT | UNSW Canberra, IoT/IIoT datasets collection | `datasets/toniot/train_test_network.csv` |

The three CIC-IoT-2023 files hold 2,170,176 records together. The loader reads every CSV file in the folder, so other files of the dataset are kept out of it.

`combined_data.csv` is the merge of all N-BaIoT files into one table with 7,062,606 rows. It holds the 115 feature columns of N-BaIoT followed by one column `source_device`. This column gives the device number from 1 to 9 and the traffic class, for example `1.benign`, `1.mirai.scan` or `1.gafgyt.combo`. The scripts derive the labels from it.

The scripts in the repository root read `combined_data.csv` from the current folder, so they are started from the repository root. The scripts in `experiments/` locate the repository root from their own path. The variable `TECSAR_REPO` points them to another folder. `experiments/feature_overlap.py` also reads the header of the raw N-BaIoT files under `datasets/nbaiot/`.

## Scripts

Table numbers refer to the article.

| Script | Content |
|---|---|
| `experiments/tecsar_tokenized.py` | Tokenised model and its self-test |
| `sota_comparison.py` | Linear-projection model and five baseline architectures, loaded by the experiment scripts |
| `experiments/equal_budget_tuning.py` | Tables 7 and 8: seven architectures under one tuning budget |
| `experiments/seed_extend.py` | Table 9: tokenised against linear-projection model over ten paired seeds |
| `experiments/se_ablation.py` | Table 10: squeeze-and-excitation and attention ablation |
| `experiments/depth_ablation.py` | Table 11: one, two and three encoding stages |
| `experiments/feature_overlap.py` | Table 13: feature and class names shared between datasets |
| `experiments/xdom_trunks.py` with `xdom_data.py`, `xdom_model.py` and `xdom_model2.py` | Table 14: transfer to a held-out domain. The script writes one row per run. |
| `experiments/noise_robustness.py` | Table 15: additive Gaussian noise |
| `adversarial_robustness.py` | Tables 16 and 17: FGSM and PGD attacks |
| `experiments/mitigations.py` | Tables 18 and 23: wider attack suite and class imbalance |
| `computational_analysis.py` | Tables 19 and 20: model size, operations, memory and latency |
| `experiments/latency_variants.py` | Table 21: cost of the three input representations |
| `experiments/deployment_experiments.py` | Table 22: pruning and quantisation. It also holds the encrypted-traffic simulation. |
| `experiments/grad_health.py` | Table 24: completeness of integrated gradients. It also measures the input-gradient norms. |
| `experiments/interpret_tokenized.py` | Tables 25 and 26: feature attributions and attention statistics |
| `proposed_model.py` | Tables 5 and 6: three-class N-BaIoT pipeline with the linear-projection model |
| `compare_models.ipynb` | Table 5: logistic regression, histogram gradient boosting, XGBoost and a CNN |
| `experiments/nbaiot_comparison.py`, `experiments/headline_replication.py` | N-BaIoT under two feature scalings |
| `eda.ipynb` | Exploration of N-BaIoT with PySpark and first baseline models |
| `xai.py`, `models_noise_analysis.py` | Attributions and noise analysis for the three-class pipeline |
| `experiments/cic_data.py`, `experiments/fastgpu.py` | Data loading and training loop shared by the experiment scripts |

## Terms

- **N-BaIoT**: traffic statistics of nine IoT devices, benign and under Mirai and Gafgyt attacks, with 115 features per record.
- **CIC-IoT-2023**: flow records in 34 classes.
- **Token**: the embedding vector of one input feature. A record with F features becomes a sequence of F tokens.
- **Squeeze-and-excitation (SE) block**: a gate that rescales every channel with a weight computed from the channel averages.
- **Balanced accuracy**: the mean of the recalls of all classes. It is reported because the classes differ strongly in size.
- **Rank transform**: `QuantileTransformer` of scikit-learn with a normal output distribution, fitted on the training rows.
- **Equal tuning budget**: every architecture receives the same grid of learning rates and weight decays, the same split and the same seeds.
- **Seed**: fixes the initial weights and the batch order of a run.

## Architecture

```
record with F features
  -> per-feature tokeniser: token_i = x_i * W_i + B_i, 256 values per token
  -> layer normalisation
  -> three stages, each one:
       Conv1d (kernel 3), batch normalisation, ReLU, SE block, dropout
       self-attention with 8 heads and an SE block, added to the stage output
  -> average pooling and maximum pooling over the tokens, concatenated to 512 values
  -> classifier 512 -> 256 -> 128 -> number of classes
```

An auxiliary classifier after every stage is used during training only. `TokenizedTECSAR` in `experiments/tecsar_tokenized.py` wraps `EnhancedTECSAR` from `sota_comparison.py` and replaces its input stage. All later modules are unchanged.

## Troubleshooting

- **`combined_data.csv` is not found.** The file belongs in the repository root and the scripts in the repository root are started from there.
- **PySpark does not find Java.** The scripts in the repository root and the notebooks set `JAVA_HOME` in their first lines to `/usr/lib/jvm/java-17-openjdk-amd64`. Change the line to the Java path of the machine.
- **`best_enhanced_tecsar_model.pth` is not found.** `xai.py`, `models_noise_analysis.py`, `adversarial_robustness.py` and `computational_analysis.py` load the weights that `proposed_model.py` saves. Run `proposed_model.py` first.
- **`compare_models.ipynb` does not find the TECSAR results.** It reads `enhanced_tecsar_results_20241207_164421.csv`. Replace the name with the results file written by `proposed_model.py`.
- **`experiments/latency_variants.py` prints a load warning.** The timings are only usable on an idle machine.
