# Real-time data-driven credit card fraud detection

Python implementation of the data-driven methods studied by **Phuong Hanh Tran, Kim Phuc Tran, Truong Thu Huong, Cédric Heuchenne, Phuong HienTran and Thi Minh Huong Le (2018)**, *Real Time Data-Driven Approaches for Credit Card Fraud Detection*, ICEBA 2018. [DOI: 10.1145/3194188.3194196](https://doi.org/10.1145/3194188.3194196).

## ULB / Worldline credit card benchmark

The [Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains 284,807 European credit-card transactions from September 2013, including 492 labelled frauds. The CSV distributed for the [TensorFlow imbalanced-data tutorial](https://www.tensorflow.org/tutorials/structured_data/imbalanced_data) is byte-identical to the reference file (SHA-256 recorded in [the evaluation record](results/ulb/summary.json)).

[Open the offline dashboard](docs/results-dashboard.html) after cloning or downloading the repository.

![Balanced ULB evaluation dashboard](docs/images/interface.webp)

### Balanced evaluation: 200 frauds and 200 legitimate transactions

At the 5% normal-calibration level:

| Method | Recall | FPR | Precision | Accuracy | F1 | ROC AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| OCSVM | 84.50% | 4.00% | 95.48% | 90.25% | 0.8966 | 0.9481 | 0.9621 |
| Hotelling T² | 84.50% | 4.50% | 94.94% | 90.00% | 0.8942 | 0.9560 | 0.9666 |

### Chronological evaluation

The final time block contains 56,962 transactions, including 75 labelled frauds, and retains the observed class prevalence.

![Chronological ULB evaluation dashboard](docs/images/chronological-interface.webp)

| Method | Recall | FPR | Precision | Accuracy | F1 | ROC AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| OCSVM | 84.00% | 4.03% | 2.67% | 95.95% | 0.0518 | 0.9438 | 0.0653 |
| Hotelling T² | 84.00% | 4.01% | 2.68% | 95.97% | 0.0520 | 0.9620 | 0.1533 |

[Complete metrics CSV](results/ulb/metrics.csv) · [Evaluation record and parameters](results/ulb/summary.json) · [ROC and precision–recall figures](results/ulb/)

### Evaluation protocols

- **Chronological:** approximately 60/20/20 percent by time, keeping identical timestamps together. The normal fit block contains 170,522 legitimate rows and the normal calibration block contains 56,906 rows.
- **Randomized:** 142,157 legitimate fit rows, 28,432 legitimate calibration rows, 113,726 legitimate test rows and 200 genuine fraud test rows; the remaining frauds are not used in that protocol. Exact duplicate model-feature groups are assigned to a single partition.
- **Balanced:** 200 predetermined legitimate test rows and the same 200 genuine frauds from the randomized holdout (seed 2026).
- Model inputs are PCA features V1–V28 and log(1 + Amount), standardized using legitimate fit rows. Time defines partitions, not model inputs. The OCSVM uses a seeded cap of 12,000 legitimate fit rows and a normal-data Gaussian kernel-width heuristic; Hotelling T² uses a shrinkage covariance estimate from the full legitimate fit partition.
- Calibration thresholds are determined solely on legitimate calibration rows at 1%, 5%, 8.5% and 16%. The dashboard defaults to 5%. All reported metrics follow standard confusion-matrix definitions, with fraud treated as positive.

Balanced-test precision and accuracy depend on the 50% class prevalence and are not estimates of real-world payment-stream performance. The chronological evaluation preserves class prevalence and allows repeated input patterns occurring at different timestamps. The randomized protocol excludes input-group overlap. The original paper's illustrative evaluation used generated fraud examples, whereas these evaluations use the dataset's observed class labels.

## Reproduce

Python 3.11+.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python benchmark_ulb.py --download
python render_dashboard.py
```

The download command obtains and checks the public ULB CSV before using it. To use an existing identical file:

```bash
python benchmark_ulb.py --csv /path/to/creditcard.csv --output results/ulb
python render_dashboard.py
```

The raw dataset is deliberately not redistributed. The published artefacts contain aggregate metrics and figures only; model alerts are statistical review signals, not instructions to automatically block payment.

**Data attribution:** Worldline and the Machine Learning Group, Université Libre de Bruxelles. See Dal Pozzolo, A., Caelen, O., Johnson, R. A., and Bontempi, G. (2015), *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM, and the linked dataset's attribution and license.
