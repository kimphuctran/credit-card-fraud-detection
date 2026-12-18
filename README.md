# Real-time data-driven credit card fraud detection

Python implementation accompanying the research direction of **Phuong Hanh Tran, Kim Phuc Tran, Truong Thu Huong, Cédric Heuchenne, Phuong HienTran and Thi Minh Huong Le (2018)**, *Real Time Data-Driven Approaches for Credit Card Fraud Detection*, ICEBA 2018. [DOI: 10.1145/3194188.3194196](https://doi.org/10.1145/3194188.3194196).

## Results dashboard

[Open the offline dashboard](docs/results-dashboard.html) after cloning or downloading the repository. The report runs in a local browser without a server.

![Running results dashboard](docs/images/interface.webp)

The two detectors score incoming transactions using a frozen model and a fixed threshold. OCSVM uses a normal-only Gaussian bandwidth heuristic; Hotelling T² uses a shrinkage covariance estimate for numerical stability. Independent normal calibration determines finite-sample thresholds. The synthetic benchmark uses 6,000 fit rows, 3,000 calibration rows and 6,000 test rows with 120 simulated fraud cases.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python fraud.py --output runs/example
```

For a local Kaggle-style dataset (`Time`, `Amount`, `V1`–`V28`, `Class`), use:

```bash
python fraud.py --csv /path/to/creditcard.csv --output runs/creditcard
```

The CSV path splits chronologically, keeps equal timestamps together, fits and calibrates using only known legitimate records, and computes metrics on the labelled final segment. The repository does not distribute cardholder or transaction information. Model decisions are research alerts rather than automatic payment blocks. Latency and deployment performance have not been certified.

[Example numeric results](examples/summary.json) · [Synthetic transaction scores](examples/scores.csv) · [ROC and precision–recall curves](docs/images/synthetic-benchmark.png)

The example is a new synthetic benchmark, not a reproduction of the 2018 study's dataset or reported metrics. Accuracy, precision, recall, FPR, F1, ROC AUC and average precision are calculated from test predictions using their standard definitions.

