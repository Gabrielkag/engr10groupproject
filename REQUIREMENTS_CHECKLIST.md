# Requirements checklist

Where each ENGR 010 project requirement is met. Every item is also marked with a
`# REQUIREMENT:` comment in the code, so you can search for that text during the demo.
Line numbers were generated automatically from the current code; re-run the
generator if the files change a lot.

## Data management

| Requirement | Where | Notes |
|---|---|---|
| Import CSV | [data_loader.py:36](data_loader.py#L36), [data_loader.py:236](data_loader.py#L236) | `load_data()` + upload box |
| Import JSON | [data_loader.py:239](data_loader.py#L239) | Data page upload box |
| Import TXT (tab- or comma-delimited) | [data_loader.py:243](data_loader.py#L243) | delimiter detected by a while loop |
| Data cleaning & preprocessing | [data_loader.py:86](data_loader.py#L86), [clustering.py:80](clustering.py#L80) | dates, missing values, feature scaling |
| Store & organize datasets | [config.py:21](config.py#L21), [clustering.py:30](clustering.py#L30) | shared file paths; transactions → one row per customer |
| Handle missing values | [data_loader.py:121](data_loader.py#L121) | "None" → NaN explained in comments |
| Handle outliers | [data_loader.py:131](data_loader.py#L131), [data_loader.py:171](data_loader.py#L171) | toggle demo on Data page: [app.py:425](app.py#L425) |

## Analysis features

| Requirement | Where | Notes |
|---|---|---|
| Algorithm 1: Clustering (k-means) | [clustering.py:100](clustering.py#L100) | elbow method [clustering.py:106](clustering.py#L106) |
| Algorithm 2: Classification (decision tree) | [prediction.py:68](prediction.py#L68) | baseline + threshold [prediction.py:91](prediction.py#L91) |
| Algorithm 3: Regression | [prediction.py:222](prediction.py#L222) | log-price model recovers membership discounts |
| Statistical metrics | [stats_analysis.py:91](stats_analysis.py#L91), [stats_analysis.py:56](stats_analysis.py#L56) | NumPy mean/median/std/min/max, KPIs |
| Patterns & correlations | [stats_analysis.py:157](stats_analysis.py#L157), [stats_analysis.py:311](stats_analysis.py#L311) | correlation matrix + Insights page |
| Comparative analysis | [stats_analysis.py:121](stats_analysis.py#L121), [stats_analysis.py:163](stats_analysis.py#L163) | by membership, income, age, location, category |

## Visualization features

| Requirement | Where | Notes |
|---|---|---|
| Static plots of distributions | [visuals.py:64](visuals.py#L64), [visuals.py:37](visuals.py#L37) | histograms |
| Correlation matrix | [visuals.py:172](visuals.py#L172) | heatmap with values in each cell |
| Trend analysis chart | [visuals.py:125](visuals.py#L125), [stats_analysis.py:222](stats_analysis.py#L222) | monthly line + 3-month moving average + z-score flags |
| Interactive dashboard | [app.py:504](app.py#L504), [app.py:456](app.py#L456) | 6 sidebar filters; Plotly chart [visuals.py:240](visuals.py#L240) |

## Technical requirements: Python concepts

| Requirement | Where | Notes |
|---|---|---|
| Constants (UPPER_CASE) | [config.py:7](config.py#L7), [config.py:27](config.py#L27) | all settings in config.py |
| Multiple if/elif/else | [data_loader.py:234](data_loader.py#L234), [stats_analysis.py:201](stats_analysis.py#L201), [clustering.py:150](clustering.py#L150), [quiz.py:122](quiz.py#L122), [app.py:909](app.py#L909) | file type, metric, cluster names, risk text, page routing |
| for loop | [data_loader.py:78](data_loader.py#L78), [stats_analysis.py:48](stats_analysis.py#L48) | many more throughout |
| while loop | [data_loader.py:206](data_loader.py#L206), [clustering.py:125](clustering.py#L125) | TXT delimiter; elbow method over k |
| try/except error handling | [data_loader.py:59](data_loader.py#L59), [data_loader.py:232](data_loader.py#L232), [app.py:820](app.py#L820) | missing file, bad uploads, quiz prediction |
| ≥ 5 custom functions with parameters, return values, docstrings | 78 functions across 7 files | every function has a docstring |
| Code in multiple Python files | `app.py`, `clustering.py`, `config.py`, `data_loader.py`, `prediction.py`, `quiz.py`, `stats_analysis.py`, `visuals.py` | 8 files |
| Lists (time-series data) | [stats_analysis.py:216](stats_analysis.py#L216), [app.py:784](app.py#L784) | monthly series; quiz options |
| Dictionaries | [stats_analysis.py:67](stats_analysis.py#L67), [app.py:803](app.py#L803), [config.py:97](config.py#L97) | KPIs, quiz answers, shopper types |
| NumPy arrays / signal processing | [stats_analysis.py:239](stats_analysis.py#L239), [stats_analysis.py:250](stats_analysis.py#L250), [clustering.py:291](clustering.py#L291) | np.convolve moving average, z-scores, distances |
| Data manipulation with Pandas | [stats_analysis.py:107](stats_analysis.py#L107), [clustering.py:45](clustering.py#L45) | groupby, crosstab, get_dummies, merges |
| ≥ 3 Matplotlib plot types | [visuals.py:48](visuals.py#L48), [visuals.py:111](visuals.py#L111), [visuals.py:140](visuals.py#L140), [visuals.py:182](visuals.py#L182), [visuals.py:313](visuals.py#L313) | histogram, bar, line, heatmap, scatter (5 types) |
| Statistical analysis | [stats_analysis.py:79](stats_analysis.py#L79), [stats_analysis.py:267](stats_analysis.py#L267) |  |

## Creativity

| Requirement | Where | Notes |
|---|---|---|
| Web app instead of a notebook | [app.py:891](app.py#L891) | Streamlit, 7 pages |
| Fun feature: "What Kind of Shopper Are You?" quiz | [app.py:779](app.py#L779), [quiz.py:132](quiz.py#L132) | chains all three models, shopper twin, upgrade tip |

## Submission

| Requirement | Where | Notes |
|---|---|---|
| Jupyter notebook with code + written explanations | [notebook/project_report.ipynb](notebook/project_report.ipynb) | runs top to bottom, 15 charts |
| AI prompts with annotations | *team to submit* | use the "what this code does" summaries from each step |
| Reflection on using AI | notebook section 10 | *team to write in your own words* |
| 5-minute presentation + Q&A | *see presentation plan* | every member speaks |
