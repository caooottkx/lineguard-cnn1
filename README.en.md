# LineGuard CNN

[简体中文](README.md) · [Research report in Chinese](docs/report/LineGuardCNN-Report.pdf) · [Results](results/comparison.csv) · [Detector](lineguard/innovation.py)

Can a digit classifier benefit from an estimated occlusion mask after it has already trained on occluded images? This NumPy implementation tests that question on UCI Optdigits. The CNN gains **2.84 percentage points** over a matched augmentation baseline. A nearest-neighbor classifier using the same detector achieves the highest accuracy in this comparison.

![Two gradient-stripe examples. The model corrects a 9 to a 5, but misreads a 2 as a 1.](docs/preview.svg)

The detector checks the intensity range along each row and column before and after fitting a straight line. It marks adjacent candidates, fills suspected damage with midgray and adds a binary mask as the second channel. Both examples have correctly localized stripes. The second prediction still fails because the stripe hides a distinctive stroke.

## Run locally

From the repository root, using Python 3.12 on macOS or Linux:

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lineguard verify
python -m lineguard predict --model full --index 33 --fill gradient
~~~

On Windows, create the environment with `py -3.12 -m venv .venv` and replace `python` in the last three commands with `.venv\Scripts\python.exe`. NumPy is the only runtime dependency. The data, weights and reference predictions are included. Open `docs/index.html` and `docs/demo.html` locally for the interactive results and individual examples in Chinese.

## Results

| Method | Clean | Linear gradient | Mean across six stripe types |
|---|---:|---:|---:|
| CNN with stripe augmentation | 97.10% | 89.43% | 88.43% |
| CNN retrained without detrending | 96.84% | 84.22% | 88.90% |
| **LineGuard CNN** | **96.75%** | **91.56%** | **91.27%** |
| 1-NN with range and adjacency checks | 97.94% | 87.62% | 92.02% |
| 1-NN with detrending | 97.94% | 94.40% | 94.25% |

The main benchmark uses six synthetic two-line stripe types and 14 positions per test image. Each stripe covers 25% of the 8×8 grid. CNN results average five seeds. Nearest-neighbor results are deterministic. The train and test sets contain different writers. Variants from the same original image are paired.

On single-line occlusions, removing the adjacency rule improves accuracy from 91.20% to 94.89%. The results do not establish robustness to physical sensor failures. See [paired estimates](results/contrasts.csv), [additional conditions](results/stress.csv) and [mask errors](results/localization.csv).

## Reproduce

~~~bash
python -m unittest discover -s tests -v
python -m lineguard summary
python -m lineguard evaluate
python -m lineguard train
~~~

These commands run tests, recompute published metrics, evaluate saved models, and retrain 105 CNNs, respectively. Each experiment writes to a new directory under `runs/`. Use `--out runs/trial-02` to repeat a command. To try a retrained checkpoint, pass `--weights-dir runs/train/models` to `predict`.

The [training loop](lineguard/run.py), [ablation suite](lineguard/ablations.py), [nearest-neighbor baselines](lineguard/classical.py), [stress tests](lineguard/stress.py) and [statistical analysis](lineguard/compare.py) share the same test inputs where conditions match. The [experiment guide](docs/experiments.md) lists all evaluation modes.

## Data attribution

E. Alpaydin and C. Kaynak (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49). UCI Machine Learning Repository. The [original dataset](data/README.md) is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project generates synthetic occlusions, masks and visual examples from these data. No open-source license has been selected for the code.
