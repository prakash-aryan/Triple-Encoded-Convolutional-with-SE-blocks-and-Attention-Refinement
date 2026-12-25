# TECSAR, linear-projection implementation

Earlier implementation of TECSAR, a convolutional network with squeeze-and-excitation blocks and attention for IoT botnet detection on N-BaIoT. A linear projection maps the 13 selected features of a record to one vector, so the convolutional and attention stages work on a sequence of length one.

The code of the article "TECSAR: a triple-encoded convolutional architecture with squeeze-excitation and attention refinement for IoT botnet detection" (International Journal of Machine Learning and Cybernetics, DOI 10.1007/s13042-026-03460-3) is on the `main` branch.

## Branches

| Branch | Content |
|---|---|
| `main` | Code of the article: the tokenised model, the baseline architectures and the experiment scripts. Start there. |
| `linear-projection` | This branch: the earlier implementation. |

## Getting started

- [ ] Clone the repository and switch to this branch.

  ```bash
  git clone https://github.com/prakash-aryan/Triple-Encoded-Convolutional-with-SE-blocks-and-Attention-Refinement.git
  cd Triple-Encoded-Convolutional-with-SE-blocks-and-Attention-Refinement
  git switch linear-projection
  ```

- [ ] Create an environment and install the packages with [uv](https://docs.astral.sh/uv/).

  ```bash
  uv venv --python 3.10
  source .venv/bin/activate
  uv pip install -r requirements.txt
  ```

- [ ] Place `combined_data.csv` in the repository root. It is the merge of all files of [N-BaIoT](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot) with the 115 feature columns followed by one column `source_device`, which holds values such as `1.benign`, `1.mirai.scan` or `1.gafgyt.combo`.
- [ ] Train and evaluate the model. The script saves the weights as `best_enhanced_tecsar_model.pth`.

  ```bash
  python proposed_model.py
  ```

- [ ] Run the two analyses, which load the saved weights.

  ```bash
  python models_noise_analysis.py
  python xai.py
  ```

## Files

| File | Content |
|---|---|
| `proposed_model.py` | Model, training and evaluation for the three classes benign, Mirai and Gafgyt |
| `eda.ipynb` | Exploration of N-BaIoT with PySpark and first baseline models |
| `compare_models.ipynb` | Logistic regression, histogram gradient boosting, XGBoost and a CNN on the same features |
| `models_noise_analysis.py` | Accuracy of TECSAR, histogram gradient boosting and XGBoost under input noise |
| `xai.py` | Integrated gradients and layer attributions with Captum |

## Troubleshooting

- **PySpark does not find Java.** The scripts and the notebooks set `JAVA_HOME` in their first lines to `/usr/lib/jvm/java-17-openjdk-amd64`. Change the line to the Java path of the machine.
- **`compare_models.ipynb` does not find the TECSAR results.** It reads `enhanced_tecsar_results_20241207_164421.csv`. Replace the name with the results file written by `proposed_model.py`.
