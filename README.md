# PressLens · News Categorization Model

**[Open in Streamlit](https://presslens-ashraf.streamlit.app/)** · [Download the offline demo](https://github.com/ashrafhebish666-ui/PressLens/raw/refs/heads/main/PressLens.html) · [Explore the executed notebook](PressLens.ipynb)

PressLens reads an English headline and lead paragraph, suggests a news desk, and highlights the words that tipped the decision. It covers **World**, **Sports**, **Business** and **Sci/Tech**.

| Test accuracy | Macro F1 | Correct predictions | Model |
|---:|---:|---:|---|
| 91.74% | 91.73% | 6,972 of 7,600 | TF-IDF + Linear SVM |

![PressLens offline demo showing a software earnings story classified as Business, narrowly ahead of Sci/Tech](PressLens-preview.jpg)

### Why did Business win?

Select **Mixed** to try the story pictured above. The words *profits* and *quarterly* favor Business. The words *software* and *computing* favor Sci/Tech. After adding every word contribution and the intercept difference, Business wins by just **0.027**. Remove “quarterly profits” to see how the decision changes.

The gap measures the difference between two SVM scores. It has no percentage interpretation. A narrow gap is a good reason for an editor to review the story.

## Try it

- **One story** — Paste a headline and short lead into Story desk. Include at least three distinct words in the model vocabulary.
- **Up to 200 stories** — Open Batch review in Streamlit. Upload a UTF-8 CSV with a `text` column, up to 2 MB. Download the predicted desk, second choice and score gap for each row.
- **Offline** — If Streamlit is still loading, download [PressLens.html](PressLens.html) and open it in a browser. This single-story demo includes the trained weights and runs locally. It matched the Python predictions on all 7,600 test stories, though HTML entity handling can differ on new text.

## Run the Streamlit app locally

Clone the repository and create a virtual environment with Python 3.12.

```bash
git clone https://github.com/ashrafhebish666-ui/PressLens.git
cd PressLens
python -m venv .venv
```

Activate the environment using `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run these commands from the project root.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The app loads the [trained pipeline](model/presslens.pkl) and needs no API keys or training data. Only load model files from trusted sources.

## Training and evaluation

The [AG News dataset](https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv) contains 120,000 training stories and 7,600 test stories. The four test classes have 1,900 stories each.

1. Join the title and description. [Normalize the text](model/preprocess.py), remove empty or conflicting training examples and keep one copy of each remaining story. This leaves **119,094** training records.
2. Compare a majority baseline, Multinomial Naive Bayes and Linear SVM on a balanced sample of 20,000 training stories. Fit TF-IDF independently inside each fold of three-fold stratified cross-validation.
3. Select the highest mean macro F1 and refit on all eligible training records. Linear SVM with C = 0.5 scored **89.28%** in validation, only 0.09 percentage points ahead of the best Naive Bayes model.

### Where the model struggles

Business and Sci/Tech accounted for **272 of 628 errors** through swaps between those two desks. The software earnings example shows why a single label can be hard to assign.

![Confusion matrix for the official AG News test split](reports/confusion.png)

The 95% bootstrap interval for accuracy was **91.08–92.33%**. Excluding 81 exact normalized matches with training stories gave **91.78%** accuracy. Near-duplicates may remain. The historical English benchmark does not establish performance on current headlines or other languages. The classifier assigns one of four labels even to unrelated stories.

[Dataset profile](reports/profile.png) · [Validation results](reports/validation.csv) · [Per-class metrics](reports/metrics.json) · [Prediction code](model/predict.py)

## Reproduce the experiments

```bash
python -m pip install -r notebook-requirements.txt
python -m jupyter lab PressLens.ipynb
```

Run the cells in order from the repository root. The notebook downloads missing CSVs and checks them against [the recorded hashes](data/checksums.txt). Rerunning it replaces the trained model and reports. Restart Streamlit after retraining. If the selected model is still a linear SVM, run `python build_demo.py` to refresh the offline demo. A different model family would require changes to the explanation and export code.

**Data credit** — Zhang, Zhao and LeCun, *Character-level Convolutional Networks for Text Classification* (2015), using the AG corpus collected by Antonio Gulli. Raw news articles are excluded from the repository.

**Ashraf Mohamed Hebish** · Route AI/ML final project 3.11 · [Contributions](CONTRIBUTIONS.md)
