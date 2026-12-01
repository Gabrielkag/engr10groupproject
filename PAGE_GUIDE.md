# App Page Guide

A walkthrough of every page in the app: what it shows, how to use it, which code runs it,
and which assignment requirements it covers. Use this to learn the app before the demo and
to prepare for Q&A.

**Run the app:** `streamlit run app.py` → opens at http://localhost:8501. Pick pages in the left sidebar.

| # | Page | One-line summary | Main files |
|---|---|---|---|
| 1 | 🛒 Home | What the project is + headline numbers | `app.py`, `stats_analysis.py` |
| 2 | 📂 Data | How we loaded, cleaned and checked the data | `data_loader.py` |
| 3 | 📊 Explore | Interactive dashboard with filters | `stats_analysis.py`, `visuals.py` |
| 4 | 👥 Segments | Algorithm 1: k-means shopper types | `clustering.py` |
| 5 | 🔮 Predictions | Algorithms 2 & 3: decision tree + regression | `prediction.py` |
| 6 | 🛍️ Shopper Quiz | All three models describe *you* | `quiz.py` |
| 7 | 💡 Insights | Our 8 key findings, numbers computed live | `stats_analysis.py` |

---

## 1. 🛒 Home

**Purpose:** the landing page. It tells the audience what the project is in 30 seconds.

**What's on screen**
- Project title, course name, team names (Isioma · Gabe · Jeffrey).
- A one-paragraph description of the project.
- 5 KPI tiles: **total revenue (~$3.13M)**, **items sold (14,556)**, **customers (995)**,
  **average satisfaction (2.40 / 5)**, **return rate (23.5%)**.
- A table describing every page.

**Code:** `show_home_page()` in `app.py` → `stats_analysis.calculate_kpis()` returns the 5 numbers as a **dictionary**.

**Requirements covered:** statistical metrics, dictionaries.

**Possible Q&A**
- *Why is average satisfaction so low (2.4)?* The generator gives each product a random rating from 1 to 5, then
  rounds customer scores *down* (`int()` truncates), which pulls the average down.

---

## 2. 📂 Data

**Purpose:** shows the data management work: loading, cleaning, missing values, outliers and file import.

**What's on screen**
1. **Overview:** row/column/customer/product counts and the date range (2024-11-10 → 2026-11-10).
2. **Preview:** the first 50 rows.
3. **Column data types** and **membership level counts**.
4. **Missing values:** the cleaned data has none. (If the raw file `consumer_purchasing_patterns.csv` is put
   in `data/`, this section also shows a before/after table.)
5. **Outlier test** (toggle): injects 10 fake outliers (quantity = 500) into a *copy* of the data, then removes
   them. Two histograms show before and after.
6. **Upload box:** accepts CSV, JSON or TXT files and shows a preview, or a friendly error if the file is bad.

**How to use it:** flip the **"Run outlier demo"** toggle. To test the upload, drag in any CSV/JSON/TXT
(try a broken one to show the error handling).

**Code** (`data_loader.py`)

| Function | What it does |
|---|---|
| `load_data()` | Reads the cleaned CSV, converts dates |
| `clean_data()` | Converts dates, fills missing membership with "No Membership" |
| `count_missing()` | **for loop** over columns, returns a dictionary of missing counts |
| `inject_outliers()` / `remove_outliers()` | The outlier test (`MAX_QUANTITY = 3`) |
| `load_uploaded_file()` | **if/elif/else** on the file type, **try/except** for bad files |
| `_guess_txt_delimiter()` | **while loop** that tries tab, comma, semicolon |

**Requirements covered:** import CSV/JSON/TXT, cleaning, missing values, outliers, if/elif/else, for loop,
while loop, try/except, constants, histogram (Matplotlib plot type 1).

**Possible Q&A**
- *Why were 3,007 membership values missing?* The generator writes the text `"None"` for no membership, and
  pandas reads `"None"` as a missing value by default. They weren't really missing, so we filled them with
  `"No Membership"` instead of deleting rows.
- *Why is MAX_QUANTITY 3?* The generator script only ever creates quantities 1, 2 or 3, so anything higher is an error.
- *Why does the demo end with 14,546 rows and not 14,556?* The demo runs on the already-cleaned file, so it
  removes 10 more rows. The real cleaning went from 14,566 → 14,556.

---

## 3. 📊 Explore (interactive dashboard)

**Purpose:** lets anyone explore the data. **Every chart updates when you change a sidebar filter.**

**Sidebar filters:** date range, category, age group, location, membership, channel. Leave a box empty to include everything.

**What's on screen**
1. **KPI tiles** for the filtered data.
2. **Trend over time (line chart):** monthly values with a **3-month moving average**. Nov/Dec are shaded;
   unusual months (|z-score| > 1.5) are circled. Switch between *Revenue*, *Items sold* and *Average unit price*.
3. **Revenue by category (bar chart):** Electronics dominates.
4. **Price distribution (histogram):** with a log-scale option, because prices go from ~$2 to ~$3,000.
5. **Correlation matrix (heatmap):** satisfaction vs returned = **−0.40**; `days_since_last_purchase` ≈ 0 with everything.
6. **Payment method by age (stacked bar)** and **channel by location (interactive Plotly chart)**.
7. **Compare groups table:** pick membership, income, age, location or category.
8. Expanders: NumPy summary statistics, holiday price effect by category.

**How to use it (demo ideas)**
- Trend chart → switch to **Items sold**: Dec 2024 and Nov 2025 are circled as unusually busy.
- Switch to **Average unit price**: Nov/Dec dip (holiday sales).
- Compare by **Income bracket**: items per order rises from 1.36 to 4.54.
- Filter Category = **Electronics** and watch everything update.

**Code**

| Function | File | What it does |
|---|---|---|
| `sidebar_filters()` | `app.py` | Builds a **dictionary** of selections |
| `filter_data()` | `stats_analysis.py` | **for loop** over that dictionary |
| `monthly_trend()` | `stats_analysis.py` | Returns **lists** (time-series), skips the partial last month |
| `moving_average()` | `stats_analysis.py` | **NumPy `np.convolve`** (signal processing) |
| `z_scores()` / `unusual_months()` | `stats_analysis.py` | NumPy z-scores to flag unusual months |
| `compare_groups()`, `percent_crosstab()` | `stats_analysis.py` | Comparative analysis |
| `correlation_matrix()` | `stats_analysis.py` | Pearson correlations |
| `trend_line_chart()`, `correlation_heatmap()`, ... | `visuals.py` | Line, heatmap, bar, histogram, stacked bar, Plotly |

**Requirements covered:** interactive dashboard, trend analysis, correlation matrix, distribution plots,
comparative analysis, statistical metrics, NumPy signal processing, lists, dictionaries, 4 Matplotlib plot types.

**Possible Q&A**
- *What does the moving average do?* Each point is the average of 3 neighbouring months. `np.convolve` slides a
  window of equal weights (1/3 each) along the data. It smooths out noise so the trend shows, like a low-pass filter.
- *Why is November 2026 missing?* The data stops on Nov 10, so that month only has 10 days and would look like a
  fake crash.
- *Why are there average-price spikes in May and Sep 2026?* Those months happened to include more expensive
  Electronics (15.5% and 14.3% vs 12.4% normally).

---

## 4. 👥 Segments (Algorithm 1: k-means clustering)

**Purpose:** groups the 995 customers into "shopper types" based on how they shop.

**What's on screen**
1. **Elbow chart (line):** inertia for k = 2 to 8.
2. **k slider:** try different numbers of clusters (default 4).
3. **Shopper types table:** size and average of every feature for each group.
4. **Scatter plot:** every customer colored by type; choose the X and Y axes.
5. **"How the names are chosen"** expander.

**The 4 shopper types (k = 4)**

| Type | Customers | Avg spend | What makes them different |
|---|---|---|---|
| 💎 The Big Spender | 300 | $5,959 | Most trips, biggest baskets |
| 🎧 The Tech Lover | 152 | $3,013 | 28% of items are Electronics |
| 🔄 The Serial Returner | 271 | $1,768 | 36% return rate |
| 😊 The Happy Customer | 272 | $1,490 | 13% return rate, highest satisfaction |

**How it works (4 steps)**
1. **One row per customer:** 14,556 transactions → 995 customers, each described by 7 numbers: total spend,
   trips, items per trip, average item price, average satisfaction, return rate, Electronics share.
2. **Scale** with `StandardScaler` (mean 0, std 1) so every feature counts equally.
3. **Elbow method:** a **while loop** runs k-means for k = 2…8; we chose k = 4 where the curve bends.
4. **Name the clusters** with **if** rules, e.g. spend > 0.75 std above average → "Big Spender".

**Code** (`clustering.py`): `build_customer_features()`, `scale_features()`, `elbow_inertias()`, `run_kmeans()`,
`pick_name()`, `name_clusters()`, `segment_customers()`.

**Requirements covered:** clustering algorithm, data preprocessing, while loop, if/elif/else, line chart, scatter
plot (Matplotlib plot type 5).

**Possible Q&A**
- *Why scale the features?* k-means uses distance. Total spend is in the thousands and return rate is 0–1, so
  without scaling spend would decide everything.
- *Why did you leave out account age and days since last purchase?* The generator script makes them random,
  so they'd only add noise.
- *Why k = 4?* The elbow chart bends there, and 4 groups are easy to describe. At k = 2 the groups aren't distinct
  enough to name.
- *Why do the clusters overlap on the scatter plot?* Clusters use all 7 features at once; the chart only shows 2.
  Put Electronics share on an axis and the Tech Lovers separate.

---

## 5. 🔮 Predictions (Algorithms 2 & 3)

Two tabs.

### Tab 1: 🌳 Decision tree: will an item be returned?

**What's on screen**
- **Cut-off slider:** predict "returned" when the chance is at least X% (default 30%).
- 4 tiles: **baseline accuracy (76.6%)**, tree accuracy, **recall** (returns caught), **precision**.
- An explanation box about class imbalance.
- **Confusion matrix (heatmap)** and **feature importance (bar chart)**: satisfaction ≈ 98%.
- **Tree diagram:** the top 2 levels; the first question is *"satisfaction ≤ 2.5?"*

**Key story: class imbalance**
- 77% of items are kept, so a lazy model that always says "not returned" is already 76.6% accurate, and catches **zero** returns.
- At the normal 50% cut-off our tree also catches 0% of returns, because even unhappy customers only return ~40% of items.
- At a **30% cut-off** it catches **96.6% of returns**. Accuracy drops to ~66%, but catching returns is what a store wants.

**Code** (`prediction.py`): `make_tree_inputs()` (one-hot encoding), `train_return_tree()`, `evaluate_threshold()`,
`grouped_importance()`, `predict_return_probability()`.

### Tab 2: 📈 Regression: what will it cost?

**What's on screen**
- **R² = 0.996** and **mean absolute error ≈ $5.38**.
- **Predicted vs actual (scatter):** points hug the diagonal.
- **Discount comparison (grouped bar):** discounts the model found vs the generator's true discounts.
- Coefficient table.

**Key story:** without being told, the regression found membership discounts of **1.9 / 4.8 / 7.7 / 12.1%**
(true: 2 / 5 / 8 / 12%) and prices **~9% lower in Nov/Dec**.

**Code** (`prediction.py`): `make_price_inputs()`, `train_price_regression()`, `predict_unit_price()`, `predict_category_price()`.

**Requirements covered:** classification algorithm, regression algorithm, heatmap, bar chart, scatter plot.

**Possible Q&A**
- *Why predict log(price)?* Discounts are percentages. 12% off a $500 TV is $60 but off a $10 book is $1.20.
  On a log scale both are the same size, so one coefficient per membership level captures the discount.
- *Why min 300 items per leaf?* With 50, the tree made tiny branches on random noise and gave a 1-star shopper
  only a 24% return chance. With 300 it matches the true ~40%.
- *What's one-hot encoding?* Trees need numbers, so `category = "Books"` becomes a column `category_Books = 1`
  (all other category columns = 0).
- *Why train/test split?* We train on 75% and test on 25% the model hasn't seen, so the scores show how it does on new data.

---

## 6. 🛍️ Shopper Quiz ("What Kind of Shopper Are You?")

**Purpose:** the creativity feature. Answer 8 questions and **all three models** describe your shopping style.

**The 8 questions:** age, income, location, membership, favorite category, trips in 2 years, items per trip,
star rating of what you buy.

**The result card**
- **Shopper type** with emoji and description (k-means).
- **Chance you'd return an item** vs the average (decision tree).
- **Typical price** of an item in your favorite category, plus the Nov/Dec sale price (regression).
- **Upgrade tip:** how much Platinum would save per trip.
- **Scatter plot** with a gold ⭐ for you among the 995 real customers.
- **Shopper twin:** the most similar real customer.
- **You vs your income bracket:** average items per trip for people like you.
- **"How did we work this out?"** expander showing your 7 estimated features.

**How the models chain together**
1. **Regression** → predicts each product's price in your favorite category for your membership, then averages them (for loop).
2. **Decision tree** → uses your star rating + that price + category, age and location → return chance.
3. **k-means** → uses trips, items, stars, the price and the return chance → shopper type.
   Values are clipped to where 90% of real customers fall (`np.percentile`, `np.clip`).
4. **Shopper twin** → NumPy distance (`np.linalg.norm`) to all 995 customers, pick the closest.

**Demo moment:** take the quiz with 4 stars (≈1% return risk), then change **only** the stars to 1 and submit
again: return risk jumps to **~41%** and the shopper type changes.

**Code:** `show_quiz_page()` in `app.py` (form, answers **dictionary**, **try/except**); `quiz.py`:
`reference_values()`, `answers_to_cluster_features()`, `describe_risk()` (**if/elif/else**), `build_result()`.

**Requirements covered:** creativity, dictionaries, lists, try/except, if/elif/else, NumPy arrays, all 3 algorithms.

**Possible Q&A**
- *How can you put a new person into a cluster?* We scale their 7 numbers with the same scaler, and k-means
  assigns them to the nearest cluster centre (`model.predict`).
- *Why clip the values?* So one extreme answer (like 5 stars, when the real average is 2.4) can't overpower everything else.
- *Why ask for star rating?* It's the strongest return predictor in our tree, so it makes the result change visibly.

---

## 7. 💡 Insights

**Purpose:** our conclusions. **Every number is calculated live from the data**, including the headings.
This page is the backbone of the presentation.

| # | Finding | Number | Chart |
|---|---|---|---|
| 1 | Unhappy customers return far more | 40.4% vs 1.9% (21×) | Return rate by star rating |
| 2 | Regression found the hidden membership discounts | 1.9 / 4.8 / 7.7 / 12.1% | Found vs true discounts |
| 3 | Everything is cheaper in Nov/Dec | 5.1–9.3% cheaper | Price change by category |
| 4 | Higher income → bigger baskets | 4.54 vs 1.36 items (3.3×) | Items per trip by income |
| 5 | Under 45 → pay with your phone | 40% vs 10% mobile | Payment by age (stacked) |
| 6 | Location changes how you shop | Rural phone orders 15% vs 5% | Channel by location (Plotly) |
| 7 | Big Spenders drive revenue | 30% of customers, 57% of revenue | Revenue share by type |
| 8 | Not every column means something | days_since correlation ≤ 0.009 | (text) |

**Code:** `show_insights_page()` in `app.py`; `stats_analysis.insight_numbers()` computes every number.

**Requirements covered:** patterns & correlations, comparative analysis, statistical metrics, bar charts.

**Possible Q&A**
- *Are these patterns real?* They're the patterns the class generator script built in. Our models
  *rediscovered* them from the data alone, which shows the methods work. With real data, these are the same
  techniques we'd use to find unknown patterns.

---

## Where everything lives

| File | Role |
|---|---|
| `app.py` | Streamlit app: sidebar navigation + one function per page |
| `config.py` | All constants (`MAX_QUANTITY`, `RANDOM_SEED = 42`, `DEFAULT_K`, ...) |
| `data_loader.py` | Loading, cleaning, outliers, file upload |
| `stats_analysis.py` | Statistics, filters, comparisons, correlations, trends |
| `clustering.py` | k-means |
| `prediction.py` | Decision tree + regression |
| `quiz.py` | Quiz logic |
| `visuals.py` | Every chart (each function returns a figure) |
| `notebook/project_report.ipynb` | Submission notebook with written explanations |
| `REQUIREMENTS_CHECKLIST.md` | File + line for every requirement |

**Tip:** search the code for `# REQUIREMENT:` to jump to every rubric item during Q&A.
