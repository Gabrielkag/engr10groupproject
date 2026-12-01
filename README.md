# 🛒 Consumer Purchasing Patterns: "What Kind of Shopper Are You?"

**ENGR 010 Group Project, Computer Science option: Data Analysis and Pattern Recognition Platform**
Team: Isioma · Gabe · Jeffrey

A Streamlit web app that cleans and explores two years of consumer shopping data
(14,556 items, 995 customers), finds patterns with three machine-learning algorithms,
and uses them in a personal **Shopper Quiz**.

---

## How to run

You need Python 3.10+ (the Anaconda install from class works).

```bash
git clone https://github.com/Gabrielkag/engr10groupproject.git
cd engr10groupproject
pip install -r requirements.txt
streamlit run app.py
```

The app opens in your browser at http://localhost:8501. Use the sidebar to switch pages.

The report notebook is in `notebook/project_report.ipynb`. Open it with Jupyter or VS Code and choose *Run All*.

---

## App pages

| Page | What it does |
|---|---|
| **Home** | Project summary and headline numbers |
| **Data** | Data preview, data types, missing values, outlier test, upload your own CSV / JSON / TXT |
| **Explore** | Interactive dashboard: filters, monthly trend with moving average, correlation matrix, group comparisons |
| **Segments** | k-means clustering of customers into shopper types, elbow method |
| **Predictions** | Decision tree (will an item be returned?) and linear regression (what will it cost?) |
| **Shopper Quiz** | 8 questions → all three models describe *your* shopping style |
| **Insights** | Our 8 key findings, with numbers calculated from the data |

---

## Project structure

```
app.py               Streamlit app: sidebar navigation + one function per page
config.py            All constants (file paths, MAX_QUANTITY, RANDOM_SEED, model settings)
data_loader.py       Loading + cleaning (Isioma's notebook as functions), file upload
stats_analysis.py    Statistics, filters, group comparisons, correlations, trends (NumPy)
clustering.py        Algorithm 1: k-means clustering + elbow method + cluster names
prediction.py        Algorithm 2: decision tree · Algorithm 3: linear regression
quiz.py              Turns quiz answers into model inputs and builds the result
visuals.py           Every chart (Matplotlib + one Plotly), each returns a figure
notebook/            project_report.ipynb: the submission notebook with explanations
data/                cleaned_consumer_data.csv (shared dataset, do not edit)
reference/           Class-provided generator script + Isioma's original cleaning notebook
outputs/             Anything the code saves goes here (never into data/)
REQUIREMENTS_CHECKLIST.md   Where each assignment requirement is met (file + line)
```

---

## The data

- `data/cleaned_consumer_data.csv` is the file everyone uses, so our results match.
- It was made by Isioma's cleaning notebook (`reference/Untitled.ipynb`) from the raw generator output:
  1. Converted `transaction_date` to a real date.
  2. Filled 3,007 missing `membership_level` values with `"No Membership"`. They weren't really
     missing: the generator writes the text `"None"`, and pandas reads `"None"` as a missing value.
  3. Outlier test: injected 10 fake outliers (quantity = 500, seed 42), then removed every row with
     quantity > `MAX_QUANTITY` (3). Result: 14,556 rows.
- **Don't re-run the generator.** It creates different random data every time.

## Reproducibility

Every random step (k-means, train/test split, decision tree) uses `RANDOM_SEED = 42`
from `config.py`, so all three of us get identical clusters and predictions.

---

## Who did what

| Team member | Contributions |
|---|---|
| Isioma | Data cleaning notebook (date conversion, "No Membership" fix for 3,007 values, outlier test) and the cleaned dataset everyone used · Raw data file for the Data page before/after demo · AI prompts log · AI reflection · Presents the Home and Data pages |
| Gabe | *fill in* |
| Jeffrey | *fill in* |

We used Claude Code (AI) to help write the app, as the assignment requires. All prompts and our
annotations are in our AI-prompt log.
