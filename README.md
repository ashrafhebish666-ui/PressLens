# PressLens | News Categorization Model

Route AI/ML · Final project 3.11 · Ashraf Mohamed Hebish

A Streamlit editorial assistant that assigns English headlines and leads to World, Sports, Business or Sci/Tech. Compare the first two desks, inspect individual words and route up to 200 stories from a CSV. The app runs offline after dependency installation.

## Run locally

Use Python 3.12 from this directory. The trained pipeline is included. Only load trusted model files.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux users run source .venv/bin/activate instead
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Select **Mixed** and compare the contributions of “profits” and “software”. In Batch review, download the sample CSV, upload it and export the decisions. Each row is identified by its position, starting at 1. Inputs shorter than three known distinct terms require review.

An optional [standalone demo](PressLens.html) opens locally after download. Run `python build_demo.py` to regenerate it from the supplied linear model. It handles common HTML escapes and matched Python's predicted labels on the 7,600 test cases. Python remains the reference implementation.

## Data and reproduction

[AG News CSV files and documentation](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv) · Zhang, Zhao and LeCun, *Character-level Convolutional Networks for Text Classification* (2015), using the AG corpus collected by Antonio Gulli. Use for academic study. Article rights remain with their respective owners. Raw articles are excluded from the repository.

```bash
python -m pip install -r notebook-requirements.txt
python -m jupyter lab PressLens.ipynb
```

Run all cells in order from the repository root. The notebook retrieves missing CSVs into data/ over the internet and checks their hashes. Rerunning replaces the model and reports. Restart Streamlit after retraining. The supplied explanation code uses the winning linear SVM and must be adapted if a different model family wins.

## Results

| Measure | Value |
|---|---:|
| Source training rows | 120,000 |
| After cleaning and deduplication | 119,094 |
| Official test accuracy | 91.74% |
| Macro F1 | 91.73% |
| Bootstrap 95% accuracy interval | 91.08–92.33% |
| Accuracy excluding exact train matches | 91.78% |

Three-fold validation on 20,000 balanced training records selected TF-IDF + LinearSVC (C = 0.5). See [validation](reports/validation.csv) and [class metrics](reports/metrics.json). The top-two gap equals the intercept difference plus all word contributions. A word contributes its TF-IDF value times the difference in class coefficients. A small gap indicates competition between labels. Scores are uncalibrated.

![Test confusion matrix](reports/confusion.png)

Business and Sci/Tech swapped 272 times. Historical English articles may poorly represent current stories. The model cannot verify facts or detect unrelated topics. Review ambiguous decisions manually.

## Deployment

For Streamlit Community Cloud, connect the public GitHub repository, select app.py and Python 3.12, then add the resulting public URL to this README. No API keys required.

[Contributions](CONTRIBUTIONS.md) · [Executed notebook](PressLens.ipynb)
