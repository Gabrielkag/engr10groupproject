# Prompt for Claude Code — Consumer Purchasing Patterns Web App

> **How to use:** Make a new project folder, put the files listed under "Starting files" into `data/` and `reference/`, open Claude Code in that folder, and paste everything below the line. (Or save it as `CLAUDE.md` in the folder so Claude Code always has it.)

---

## Context

We're a 3-person team (Isioma, Gabe, Jeffrey) doing the **ENGR 010 Computer Science group project: "Data Analysis and Pattern Recognition Platform."** We want to turn it into a **Python web app built with Streamlit** (the assignment says making a web app counts toward the "creativity" requirement).

We are required to use AI and must **understand every line of code you write** — we'll be asked about it in a 5-minute demo and Q&A. So:
- Keep the code beginner-readable (intro Python course level). Prefer clear loops/ifs over clever one-liners.
- Every function needs a docstring explaining what it does, its parameters, and what it returns.
- Add short comments explaining *why*, especially for the ML parts.
- Don't use libraries beyond: `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `streamlit`, `seaborn` (optional), `plotly` (optional, for interactive charts).

## Starting files (already made by Isioma — build on these, don't redo them)

| File | What it is |
|---|---|
| `data/cleaned_consumer_data.csv` | **The dataset the app should use.** 14,556 rows × 22 cols. Already cleaned. Everyone on the team uses this exact file so results match. |
| `data/consumer_purchasing_patterns.csv` | Raw output from the generator (14,566 rows). Used only to demo the cleaning step. |
| `reference/generate-consumer-data.py` | The generator script the class provided. **Do not re-run it to make new data** — it produces different random data each time. Read it to understand the built-in patterns (listed below). |
| `reference/Untitled.ipynb` | Isioma's cleaning notebook. Port its logic into `data_loader.py` (see below). |

### What Isioma's cleaning did (port this exactly)
1. Load CSV, print shape/columns/head, count missing values per column.
2. Convert `transaction_date` to datetime.
3. `membership_level` had 3,007 missing values → filled with `"No Membership"`.
   *(Why: the generator writes the string `"None"` for no membership, and pandas reads `"None"` as NaN by default. Mention this in a comment — it's a good Q&A talking point.)*
4. Outlier test: with `np.random.seed(42)`, injected 10 fake outliers (`quantity = 500`), then removed rows where `quantity > MAX_QUANTITY` (constant `MAX_QUANTITY = 3`). Result: 14,556 rows.
   *Note: the injection overwrote 10 real rows, so those 10 transactions were dropped. Keep it as-is for consistency with the shared cleaned CSV, but in the app make the outlier demo a **toggle on the Data page** that runs on a copy and shows before/after, so the main analysis always reads `cleaned_consumer_data.csv`.*

**Important when loading the cleaned CSV:** it now contains the literal text `"No Membership"`, so it's fine — but if you ever load the *raw* file, use `keep_default_na=False` or the fill step.

### Dataset columns
`transaction_id, customer_id, product_id, product_name, category, transaction_date, day_of_week, time_of_day, quantity, unit_price, payment_method, purchase_channel, customer_satisfaction, days_since_last_purchase, was_returned, age_group, gender, income_bracket, location, membership_level, account_age_days, total_price`

Facts about the cleaned file: 995 unique customers, 80 products (8 categories × 10), dates 2024-11-10 → 2026-11-10, quantity ∈ {1,2,3}, membership: No Membership 3,004 / Gold 2,948 / Platinum 2,891 / Silver 2,864 / Bronze 2,849.

### Patterns the generator built in (the app should be able to "discover" these)
- Higher **income bracket** → more items per transaction.
- **Membership discount** on price: None 0%, Bronze 2%, Silver 5%, Gold 8%, Platinum 12%.
- **November/December** prices are discounted more (holiday sales); ~10% of transactions cluster near holidays.
- **Age 18–44** use Mobile Payment much more; 45+ prefer Credit/Debit card.
- **Location** affects channel: Rural → more Online/Phone Order; Suburban → more In-store.
- **Satisfaction ≤ 2** → 40% return rate vs 2% otherwise (strong signal for the classifier).
- Electronics are by far the most expensive category.
- `days_since_last_purchase` is purely random (good example of a feature with no signal).

## Assignment requirements the code must visibly satisfy

Put a comment like `# REQUIREMENT: while loop` next to each one so we can point to it in the demo.

- **Data management:** import CSV, **JSON, and TXT** (add an upload widget that accepts all three; TXT = tab- or comma-delimited); cleaning; missing values; outliers.
- **≥ 3 algorithms:** we're doing **k-means clustering**, **decision tree classification**, and **regression**. (Optional 4th: correlation/network or simple text analysis on product names — only if time allows.)
- **Statistics, patterns/correlations, comparative analysis** (e.g. compare groups by membership, age, location).
- **Visualizations:** distributions, **correlation matrix**, **trend chart over time**, and an **interactive dashboard**. At least **3 different Matplotlib plot types** (e.g. histogram, bar, line, scatter, heatmap) — Matplotlib specifically, even if we also use Plotly.
- **Python concepts:** constants (UPPER_CASE), multiple `if/elif/else`, **both a `for` and a `while` loop**, `try/except` error handling, **≥ 5 custom functions** with docstrings, **multiple .py files**, lists, dictionaries, NumPy arrays (use NumPy for real calculations, e.g. a moving average with `np.convolve` for the trend chart, z-scores, or the elbow-method distances).

## Project structure

```
consumer-app/
├── app.py                 # Streamlit entry point: sidebar nav + page routing
├── config.py              # Constants: file paths, MAX_QUANTITY, RANDOM_SEED=42, colors, membership order, etc.
├── data_loader.py         # Isioma's cleaning, as functions: load_data(), clean_data(), inject_outliers(), remove_outliers(), load_uploaded_file()
├── stats_analysis.py      # summary stats, group comparisons, correlation matrix, trends over time
├── clustering.py          # customer-level features + k-means + elbow method
├── prediction.py          # decision tree (predict was_returned) + regression (predict total_price or spend)
├── visuals.py             # all Matplotlib/Plotly figure functions — each returns a fig, never calls plt.show()
├── requirements.txt
├── README.md              # how to run, who did what
├── data/
├── reference/
└── notebook/
    └── project_report.ipynb   # submission notebook that imports the modules and explains each step
```

## App pages (Streamlit sidebar)

1. **Home** — project title, team names, one-paragraph description, KPI tiles (total revenue, # transactions, # customers, avg satisfaction, return rate).
2. **Data** — preview table, missing-value counts before/after, dtypes, the outlier-injection demo toggle (before/after quantity histogram), file uploader for CSV/JSON/TXT with `try/except` and friendly error messages.
3. **Explore (dashboard)** — sidebar filters (date range, category, age group, location, membership, channel). All charts on this page update with the filters:
   - revenue by category (bar)
   - monthly revenue trend with moving average (line) — Nov/Dec should stand out
   - total_price distribution (histogram)
   - correlation matrix of numeric columns (heatmap)
   - payment method by age group (grouped/stacked bar)
   - channel by location
4. **Customer Segments (clustering)** — aggregate to one row per customer (total spend, # transactions, avg basket size, avg satisfaction, return rate, account_age_days, etc.), scale with `StandardScaler`, show elbow chart for k=2..8, slider to pick k, scatter plot of clusters, and a table describing each cluster in plain English (e.g. "High spenders, frequent buyers"). Give clusters friendly names using if/elif rules on their averages.
5. **Predictions**
   - *Decision tree:* predict `was_returned` from satisfaction, category, price, channel, etc. Show accuracy, confusion matrix, feature importance bar chart, and a small tree diagram (`max_depth` 3–4 so it's readable). Explain the class imbalance (most items aren't returned) and show accuracy vs. a "always predict not returned" baseline.
   - *Regression:* linear regression predicting `unit_price` or `total_price` from category, membership, month, quantity. Show R², MAE, predicted-vs-actual scatter, and coefficients — the membership coefficients should roughly reflect the built-in discounts.
   - *Interactive "try it" form:* user picks inputs → app shows predicted return probability and predicted price.
6. **Insights** — 5–8 plain-English findings with the numbers the app computed (not hard-coded), each linked to a chart. This is our presentation script.
7. **Fun extra (pick one, keep it small):** e.g. "Which customer are you?" quiz that assigns a cluster, or a "holiday shopping simulator".

Use `@st.cache_data` for loading and for model training so the app is fast.

## How to work

Build in this order and **stop after each step so we can run it and check it** (tell us the exact command to run):
1. `config.py` + `data_loader.py` + minimal `app.py` with the Data page. Verify it reproduces 14,556 rows and the membership counts above.
2. `stats_analysis.py` + `visuals.py` + Explore dashboard.
3. `clustering.py` + Segments page.
4. `prediction.py` + Predictions page.
5. Home, Insights, fun extra, README, `requirements.txt`.
6. `notebook/project_report.ipynb` that imports the modules, runs each step, and has markdown cells explaining our thought process (the submission requires a notebook with written explanations).
7. A final checklist mapping each assignment requirement to the file + line where it's satisfied.

Other rules:
- Set `random_state=42` everywhere (k-means, train/test split, tree) so the three of us get identical results.
- Don't modify anything in `data/` — write any outputs to a new `outputs/` folder.
- If something in the requirements is ambiguous, ask instead of guessing.
- After each step, give a 3–5 bullet "what this code does" summary we can paste into our AI-prompt log (we have to submit all prompts with annotations).

Run with: `pip install -r requirements.txt` then `streamlit run app.py`.
