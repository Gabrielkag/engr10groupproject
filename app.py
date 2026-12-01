"""
app.py
------
Streamlit entry point. Run with:   streamlit run app.py

The sidebar picks a page; each page is its own function below.
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import clustering
import data_loader
import prediction
import quiz
import stats_analysis
import visuals
from config import (
    DEFAULT_K,
    K_MIN,
    K_MAX,
    CLUSTER_FEATURES,
    FEATURE_LABELS,
    RETURN_THRESHOLD,
    TREE_MAX_DEPTH,
    TREE_MIN_LEAF,
    TRUE_MEMBERSHIP_DISCOUNT,
    MAX_QUANTITY,
    NUM_FAKE_OUTLIERS,
    OUTLIER_VALUE,
    ALLOWED_UPLOAD_TYPES,
    CATEGORY_LIST,
    AGE_ORDER,
    LOCATION_ORDER,
    MEMBERSHIP_ORDER,
    INCOME_ORDER,
    CHANNEL_LIST,
    MOVING_AVERAGE_WINDOW,
)

st.set_page_config(page_title="Consumer Purchasing Patterns", page_icon="🛒",
                   layout="wide")


# ---------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------
# @st.cache_data means the CSV is only read once, not every time a user
# clicks something - this keeps the app fast.
@st.cache_data
def get_data():
    """
    Load the shared cleaned dataset (cached).

    Returns:
        pandas.DataFrame: the cleaned data.
    """
    return data_loader.load_data()


@st.cache_data
def get_raw_data():
    """
    Load the raw generator file if it is in data/ (cached).

    Returns:
        pandas.DataFrame or None: raw data, or None if the file is missing.
    """
    return data_loader.load_raw_data()


# @st.cache_resource is like cache_data but for objects such as trained
# models: each model is trained once and then reused, instead of
# re-training every time someone clicks a button.
@st.cache_resource
def get_segmentation(k):
    """
    Cluster the customers into k shopper types (cached for each k).

    Parameters:
        k (int): number of clusters.

    Returns:
        dict: output of clustering.segment_customers.
    """
    return clustering.segment_customers(get_data(), k)


@st.cache_resource
def get_elbow():
    """
    Inertia for k = K_MIN..K_MAX for the elbow chart (cached).

    Returns:
        tuple: (list of k values, list of inertias).
    """
    scaled = get_segmentation(DEFAULT_K)["scaled"]
    return clustering.elbow_inertias(scaled)


@st.cache_resource
def get_tree():
    """
    Train the return-prediction decision tree (cached).

    Returns:
        dict: output of prediction.train_return_tree.
    """
    return prediction.train_return_tree(get_data())


@st.cache_resource
def get_regression():
    """
    Train the price regression (cached).

    Returns:
        dict: output of prediction.train_price_regression.
    """
    return prediction.train_price_regression(get_data())


@st.cache_resource
def get_quiz_models():
    """
    Everything the quiz needs: all three models plus reference values.

    Returns:
        dict: "segmentation", "tree", "regression", "reference".
    """
    segmentation = get_segmentation(DEFAULT_K)
    return {
        "segmentation": segmentation,
        "tree": get_tree(),
        "regression": get_regression(),
        "reference": quiz.reference_values(get_data(), segmentation["customers"]),
    }


def format_profile(profile):
    """
    Make the cluster profile table easier to read (friendly column names,
    percentages instead of fractions).

    Parameters:
        profile (pandas.DataFrame): output of clustering.cluster_profile.

    Returns:
        pandas.DataFrame: a formatted copy.
    """
    table = profile.copy()
    table["return_rate"] = table["return_rate"] * 100
    table["electronics_share"] = table["electronics_share"] * 100
    table = table.round(2)
    renamed = {}
    for column in CLUSTER_FEATURES:
        renamed[column] = FEATURE_LABELS[column]
    renamed["return_rate"] = "Return rate (%)"
    renamed["electronics_share"] = "Electronics share (%)"
    return table.rename(columns=renamed)


def show_figure(fig):
    """
    Display a Matplotlib figure in Streamlit, then close it to free memory
    (otherwise every rerun of the page leaves old figures in memory).

    Parameters:
        fig (matplotlib.figure.Figure): the chart to show.

    Returns:
        None
    """
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------------
# Pages
# ---------------------------------------------------------------
def show_home_page(df):
    """
    Draw the Home page: title, team, project description and KPI tiles.

    Parameters:
        df (pandas.DataFrame): the cleaned dataset.

    Returns:
        None
    """
    st.title("🛒 Consumer Purchasing Patterns")
    st.markdown("### ENGR 010 · Data Analysis and Pattern Recognition Platform")
    st.write("**Team:** Isioma · Gabe · Jeffrey")

    st.write(
        "We analysed two years of shopping data (14,556 items bought by 995 "
        "customers) to find out **who buys what, how, and why**. The app cleans "
        "the data, lets you explore it with an interactive dashboard, groups "
        "customers into shopper types with **k-means clustering**, predicts "
        "returns with a **decision tree** and prices with **linear regression**, "
        "and then uses all three models to tell *you* what kind of shopper you are.")

    kpis = stats_analysis.calculate_kpis(df)
    tiles = st.columns(5)
    tiles[0].metric("Total revenue", f"${kpis['total_revenue']:,.0f}")
    tiles[1].metric("Items sold", f"{kpis['transactions']:,}")
    tiles[2].metric("Customers", f"{kpis['customers']:,}")
    tiles[3].metric("Avg satisfaction", f"{kpis['avg_satisfaction']:.2f} / 5")
    tiles[4].metric("Return rate", f"{kpis['return_rate'] * 100:.1f}%")

    st.subheader("What's in the app")
    st.markdown(
        "| Page | What it shows |\n"
        "|---|---|\n"
        "| 📂 **Data** | Cleaning steps, missing values, outlier test, upload your own CSV/JSON/TXT |\n"
        "| 📊 **Explore** | Interactive dashboard with filters, trends, correlations |\n"
        "| 👥 **Segments** | k-means clustering into shopper types + elbow method |\n"
        "| 🔮 **Predictions** | Decision tree (returns) and regression (prices) |\n"
        "| 🛍️ **Shopper Quiz** | Find out what kind of shopper *you* are |\n"
        "| 💡 **Insights** | Our key findings, with the numbers behind them |")
    st.info("👈 Pick a page in the sidebar. Short on time? Jump straight to the "
            "**Shopper Quiz**.")


def show_insights_page(df):
    """
    Draw the Insights page: our key findings, each with numbers calculated
    from the data and a supporting chart.

    Parameters:
        df (pandas.DataFrame): the cleaned dataset.

    Returns:
        None
    """
    st.title("💡 Key insights")
    st.write("Every number below is calculated live from the data, not typed in by hand.")
    numbers = stats_analysis.insight_numbers(df)

    # --- 1. Satisfaction drives returns ---------------------------
    return_ratio = numbers["return_low_rating"] / numbers["return_high_rating"]
    st.subheader(f"1. Unhappy customers return {return_ratio:.0f}× more")
    left, right = st.columns([3, 2])
    with left:
        rates = numbers["returns_by_rating"]
        show_figure(visuals.simple_bar_chart(
            list(rates.index), list(rates.values), "Return rate by star rating",
            "% of items returned", "{:.1f}%", highlight=[1, 2]))
    with right:
        st.write(f"Items rated 1-2 stars are returned **{numbers['return_low_rating']:.1f}%** "
                 f"of the time, vs **{numbers['return_high_rating']:.1f}%** for 3-5 stars "
                 f"(correlation {numbers['satisfaction_return_corr']:.2f}). Our decision "
                 "tree discovered this on its own: satisfaction makes up almost all of "
                 "its decisions.")

    # --- 2. Membership discounts ---------------------------------
    st.subheader("2. Our regression found the hidden membership discounts")
    regression = get_regression()
    left, right = st.columns([3, 2])
    with left:
        show_figure(visuals.discount_comparison_chart(regression["coefficients"]))
    with right:
        found = {}
        for _, row in regression["coefficients"].iterrows():
            found[row["input"]] = -row["price_effect_%"]
        st.write(f"Without being told, the regression estimated discounts of "
                 f"**{found['Membership: Bronze']:.1f}% / {found['Membership: Silver']:.1f}% / "
                 f"{found['Membership: Gold']:.1f}% / {found['Membership: Platinum']:.1f}%** "
                 "for Bronze / Silver / Gold / Platinum. The generator script used "
                 "2 / 5 / 8 / 12%. (R² = "
                 f"{regression['r2']:.3f})")

    # --- 3. Holiday sales -----------------------------------------
    st.subheader("3. Everything is cheaper in November and December")
    left, right = st.columns([3, 2])
    with left:
        holiday = numbers["holiday_table"].sort_values("change_%")
        show_figure(visuals.simple_bar_chart(
            list(holiday.index), list(holiday["change_%"]),
            "Nov/Dec price vs rest of year", "Price change (%)", "{:.1f}%"))
    with right:
        st.write(f"Every category is between **{abs(numbers['holiday_max_change']):.1f}%** and "
                 f"**{abs(numbers['holiday_min_change']):.1f}%** cheaper in Nov/Dec. Holiday "
                 "months also sell more items: see the trend chart on the Explore page.")

    # --- 4. Income and basket size --------------------------------
    st.subheader("4. Higher income → bigger baskets")
    left, right = st.columns([3, 2])
    with left:
        income = stats_analysis.compare_groups(df, "income_bracket", INCOME_ORDER)
        show_figure(visuals.simple_bar_chart(
            list(income.index), list(income["items_per_order"]),
            "Items per shopping trip by income", "Items per trip", "{:.2f}"))
    with right:
        ratio = numbers["items_high_income"] / numbers["items_low_income"]
        st.write(f"Shoppers earning 100K+ buy **{numbers['items_high_income']:.2f}** items per "
                 f"trip vs **{numbers['items_low_income']:.2f}** for 0-25K: about "
                 f"{ratio:.1f}× as many.")

    # --- 5. Age and payment ---------------------------------------
    st.subheader("5. Under 45? You probably pay with your phone")
    left, right = st.columns([3, 2])
    with left:
        payment = stats_analysis.percent_crosstab(df, "age_group", "payment_method", AGE_ORDER)
        show_figure(visuals.stacked_percent_bar(payment, "Payment method by age group",
                                                "Age group"))
    with right:
        st.write(f"**{numbers['mobile_young']:.0f}%** of purchases by 18-44 year-olds use "
                 f"mobile payment, vs only **{numbers['mobile_older']:.0f}%** for 45+, who "
                 "prefer credit and debit cards.")

    # --- 6. Location and channel ----------------------------------
    st.subheader("6. Where you live changes how you shop")
    left, right = st.columns([3, 2])
    with left:
        channel = stats_analysis.percent_crosstab(df, "location", "purchase_channel",
                                                  LOCATION_ORDER)
        st.plotly_chart(visuals.interactive_grouped_bar(channel, "Purchase channel by location",
                                                        "Location", "Channel"),
                        width="stretch")
    with right:
        st.write(f"Rural shoppers phone in **{numbers['phone_rural']:.0f}%** of orders "
                 f"(vs {numbers['phone_other']:.0f}% elsewhere). Suburban shoppers go "
                 f"in-store most: **{numbers['instore_suburban']:.0f}%** vs "
                 f"{numbers['instore_urban']:.0f}% for urban.")

    # --- 7. Shopper types -----------------------------------------
    st.subheader("7. Big Spenders bring in a big share of revenue")
    customers = get_segmentation(DEFAULT_K)["customers"]
    spend_by_type = customers.groupby("shopper_type")["total_spend"].sum()
    share_by_type = spend_by_type / spend_by_type.sum() * 100
    count_share = customers["shopper_type"].value_counts(normalize=True) * 100
    left, right = st.columns([3, 2])
    with left:
        share_by_type = share_by_type.sort_values(ascending=False)
        show_figure(visuals.simple_bar_chart(
            list(share_by_type.index), list(share_by_type.values),
            "Share of total revenue by shopper type", "% of revenue", "{:.0f}%",
            highlight=["The Big Spender"]))
    with right:
        st.write(f"Big Spenders are **{count_share['The Big Spender']:.0f}%** of customers "
                 f"but bring in **{share_by_type['The Big Spender']:.0f}%** of revenue. "
                 "Those are the customers a store most wants to keep happy.")

    # --- 8. A column with no signal -------------------------------
    st.subheader("8. Not every column means something")
    st.write(f"`days_since_last_purchase` has a correlation of at most "
             f"**{numbers['days_max_abs_corr']:.3f}** with any other column, which is basically "
             "zero. Reading the generator script confirmed it's purely random, so we left "
             "it out of the clustering. Electronics, on the other hand, cost "
             f"**{numbers['electronics_vs_next']:.1f}×** as much as the next most expensive "
             f"category ({numbers['category_price'].index[1]}), so a handful of electronics "
             "purchases can dominate a customer's total spend.")


def show_data_page(df):
    """
    Draw the Data page: preview, data types, missing values,
    outlier demo and file uploader.

    Parameters:
        df (pandas.DataFrame): the cleaned dataset.

    Returns:
        None
    """
    st.title("📂 Data")

    # --- Overview -------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", len(df.columns))
    col3.metric("Customers", f"{df['customer_id'].nunique():,}")
    col4.metric("Products", df["product_id"].nunique())
    st.caption(f"Dates: {df['transaction_date'].min().date()} → "
               f"{df['transaction_date'].max().date()}")

    st.subheader("Preview")
    st.dataframe(df.head(50), width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Column data types")
        dtype_table = pd.DataFrame({"column": df.columns,
                                    "dtype": df.dtypes.astype(str).values})
        st.dataframe(dtype_table, width="stretch", hide_index=True)
    with right:
        st.subheader("Membership levels")
        st.dataframe(df["membership_level"].value_counts().rename("rows"),
                     width="stretch")

    # --- Missing values -----------------------------------------
    st.subheader("Missing values: before vs after cleaning")
    raw_df = get_raw_data()
    if raw_df is None:
        st.info("The raw file `data/consumer_purchasing_patterns.csv` isn't in "
                "the data folder, so we can only show the *after* view. "
                "Add the raw file to see the before/after comparison.")
        after_missing = data_loader.count_missing(df)
        if len(after_missing) == 0:
            st.success("Cleaned data: 0 missing values in every column.")
        else:
            st.write(after_missing)
    else:
        before = data_loader.count_missing(raw_df)
        after = data_loader.count_missing(data_loader.clean_data(raw_df))
        table = pd.DataFrame({"missing before": pd.Series(before),
                              "missing after": pd.Series(after)}).fillna(0).astype(int)
        st.dataframe(table, width="stretch")
        st.caption("Why? The generator writes the text \"None\" for customers "
                   "without a membership, and pandas reads \"None\" as a missing "
                   "value. We fill those with \"No Membership\".")

        rebuilt = data_loader.full_cleaning_pipeline(raw_df)
        st.write(f"Re-running the full cleaning on the raw file gives "
                 f"**{len(rebuilt):,} rows** (shared cleaned file: {len(df):,}).")

    # --- Outlier demo -------------------------------------------
    st.subheader("Outlier test")
    st.write(f"To prove our cleaning catches bad data, we overwrite "
             f"{NUM_FAKE_OUTLIERS} random rows with quantity = {OUTLIER_VALUE}, "
             f"then remove every row with quantity > MAX_QUANTITY ({MAX_QUANTITY}). "
             f"This runs on a **copy**, so the rest of the app is unaffected.")
    run_demo = st.toggle("Run outlier demo")
    if run_demo:
        with_outliers, changed_rows = data_loader.inject_outliers(df)
        after_removal = data_loader.remove_outliers(with_outliers)

        demo_left, demo_right = st.columns(2)
        with demo_left:
            show_figure(visuals.quantity_histogram(with_outliers, "Before: with fake outliers"))
            st.write(f"Rows: {len(with_outliers):,} · max quantity: "
                     f"{with_outliers['quantity'].max()}")
        with demo_right:
            show_figure(visuals.quantity_histogram(after_removal, "After: outliers removed"))
            st.write(f"Rows: {len(after_removal):,} · max quantity: "
                     f"{after_removal['quantity'].max()}")
        st.caption(f"Rows that were changed: {changed_rows}")

    # --- Upload -------------------------------------------------
    st.subheader("Upload your own file (CSV, JSON or TXT)")
    uploaded = st.file_uploader("Choose a file", type=ALLOWED_UPLOAD_TYPES)
    if uploaded is not None:
        uploaded_df, message = data_loader.load_uploaded_file(uploaded)
        if uploaded_df is None:
            st.error(message)
        else:
            uploaded_df = data_loader.clean_data(uploaded_df)
            st.success(message)
            st.dataframe(uploaded_df.head(50), width="stretch")
            st.write("Missing values per column:",
                     data_loader.count_missing(uploaded_df) or "none")


def sidebar_filters(df):
    """
    Draw the dashboard filters in the sidebar and apply them.

    Parameters:
        df (pandas.DataFrame): the full dataset.

    Returns:
        pandas.DataFrame: only the rows matching the chosen filters.
    """
    st.sidebar.header("Filters")
    first_day = df["transaction_date"].min().date()
    last_day = df["transaction_date"].max().date()
    date_range = st.sidebar.date_input("Date range", value=(first_day, last_day),
                                       min_value=first_day, max_value=last_day)

    # While the user is picking dates, date_input briefly returns only
    # one date - in that case use it for both ends.
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_date, end_date = date_range
    elif isinstance(date_range, (list, tuple)) and len(date_range) == 1:
        start_date = end_date = date_range[0]
    else:
        start_date = end_date = date_range

    st.sidebar.caption("Leave a box empty to include everything.")
    # REQUIREMENT: dictionary (column name -> chosen values)
    selections = {
        "category": st.sidebar.multiselect("Category", CATEGORY_LIST),
        "age_group": st.sidebar.multiselect("Age group", AGE_ORDER),
        "location": st.sidebar.multiselect("Location", LOCATION_ORDER),
        "membership_level": st.sidebar.multiselect("Membership", MEMBERSHIP_ORDER),
        "purchase_channel": st.sidebar.multiselect("Channel", CHANNEL_LIST),
    }
    return stats_analysis.filter_data(df, start_date, end_date, selections)


def show_explore_page(df):
    """
    Draw the interactive dashboard. Every chart uses the filtered data,
    so changing a sidebar filter updates the whole page.

    Parameters:
        df (pandas.DataFrame): the full dataset.

    Returns:
        None
    """
    # REQUIREMENT: interactive dashboard (every chart follows the sidebar filters)
    st.title("📊 Explore the data")
    filtered = sidebar_filters(df)

    if len(filtered) == 0:
        st.warning("No transactions match these filters - try removing some.")
        return

    # --- KPI tiles ------------------------------------------------
    kpis = stats_analysis.calculate_kpis(filtered)
    tiles = st.columns(5)
    tiles[0].metric("Revenue", f"${kpis['total_revenue']:,.0f}")
    tiles[1].metric("Items sold", f"{kpis['transactions']:,}")
    tiles[2].metric("Customers", f"{kpis['customers']:,}")
    tiles[3].metric("Avg satisfaction", f"{kpis['avg_satisfaction']:.2f} / 5")
    tiles[4].metric("Return rate", f"{kpis['return_rate'] * 100:.1f}%")
    st.caption(f"Showing {len(filtered):,} of {len(df):,} rows.")

    # --- Trend over time -----------------------------------------
    st.subheader("Trend over time")
    # dictionary: what the user sees -> the metric name stats_analysis expects
    metric_options = {
        "Revenue ($)": "revenue",
        "Items sold": "transactions",
        "Average unit price ($)": "avg_price",
    }
    metric_label = st.radio("Show", list(metric_options.keys()), horizontal=True)
    months, values = stats_analysis.monthly_trend(filtered, metric_options[metric_label])

    if len(months) < MOVING_AVERAGE_WINDOW:
        st.info("Pick a longer date range to see a trend.")
    else:
        smoothed = stats_analysis.moving_average(values)
        flagged = stats_analysis.unusual_months(months, values)
        show_figure(visuals.trend_line_chart(months, values, smoothed, flagged, metric_label))
        if len(flagged) > 0:
            flagged_text = ", ".join(f"{month} (z = {score})" for month, value, score in flagged)
            st.caption(f"Unusual months (more than 1.5 standard deviations from average): {flagged_text}")
        st.caption("About 10% of purchases happen within 3 days of a holiday "
                   "(New Year, Valentine's, July 4, Black Friday, Christmas), so those "
                   "months sell more items. Switch to *Average unit price* to see "
                   "Nov/Dec holiday discounts (sharp spikes in that view usually mean "
                   "the month happened to include more expensive Electronics).")

    # --- Category revenue + price distribution ---------------------
    left, right = st.columns(2)
    with left:
        st.subheader("Revenue by category")
        revenue_by_category = filtered.groupby("category")["total_price"].sum()
        show_figure(visuals.category_bar_chart(revenue_by_category,
                                               "Revenue by category", "Revenue ($)"))
    with right:
        st.subheader("Price distribution")
        use_log = st.checkbox("Log scale (spreads out cheap vs expensive items)", value=True)
        show_figure(visuals.price_histogram(filtered["total_price"], use_log))

    # --- Correlation matrix --------------------------------------
    st.subheader("Correlation matrix")
    left, right = st.columns([3, 2])
    with left:
        corr = stats_analysis.correlation_matrix(filtered)
        show_figure(visuals.correlation_heatmap(corr))
    with right:
        st.markdown(
            "**How to read it:** +1 means two columns rise together, −1 means one "
            "rises as the other falls, 0 means no linear relationship.\n\n"
            f"- Satisfaction vs. returned: **{corr.loc['customer_satisfaction', 'was_returned']:.2f}**: "
            "unhappy customers return more.\n"
            f"- Unit price vs. total price: **{corr.loc['unit_price', 'total_price']:.2f}**: "
            "expensive items make expensive orders.\n"
            f"- Days since last purchase vs. anything: close to 0. The generator "
            "made this column purely random, so it carries no signal."
        )

    # --- Behaviour by demographic ---------------------------------
    st.subheader("Who pays how, and who shops where?")
    left, right = st.columns(2)
    with left:
        payment_table = stats_analysis.percent_crosstab(filtered, "age_group",
                                                        "payment_method", AGE_ORDER)
        show_figure(visuals.stacked_percent_bar(payment_table,
                                                "Payment method by age group", "Age group"))
    with right:
        channel_table = stats_analysis.percent_crosstab(filtered, "location",
                                                        "purchase_channel", LOCATION_ORDER)
        st.plotly_chart(visuals.interactive_grouped_bar(channel_table,
                                                        "Purchase channel by location",
                                                        "Location", "Channel"),
                        width="stretch")

    # --- Comparative analysis ------------------------------------
    st.subheader("Compare groups")
    # dictionary: label -> (column name, display order)
    group_options = {
        "Membership level": ("membership_level", MEMBERSHIP_ORDER),
        "Income bracket": ("income_bracket", INCOME_ORDER),
        "Age group": ("age_group", AGE_ORDER),
        "Location": ("location", LOCATION_ORDER),
        "Category": ("category", CATEGORY_LIST),
    }
    group_label = st.selectbox("Compare by", list(group_options.keys()))
    column, order = group_options[group_label]
    st.dataframe(stats_analysis.compare_groups(filtered, column, order), width="stretch")
    st.caption("Things to look for: average unit price drops as membership rises "
               "(member discounts), and items per order rises with income.")

    with st.expander("Summary statistics (NumPy)"):
        st.dataframe(stats_analysis.summary_stats(filtered).round(2), width="stretch")
    with st.expander("Holiday price effect by category"):
        st.dataframe(stats_analysis.holiday_price_effect(filtered), width="stretch")


def show_segments_page():
    """
    Draw the Customer Segments page: elbow chart, k slider, cluster table
    and scatter plot.

    Returns:
        None
    """
    st.title("👥 Customer Segments (k-means clustering)")
    st.write("We turned 14,556 transactions into **one row per customer** (995 "
             "customers) describing how they shop, scaled every feature to the same "
             "units, then let k-means group similar customers together.")

    left, right = st.columns([3, 2])
    with right:
        k = st.slider("Number of shopper types (k)", K_MIN, K_MAX, DEFAULT_K)
        st.markdown(
            "**How to choose k:** inertia measures how far customers are from "
            "their cluster's centre. It always drops as k grows, so we look for "
            f"the *elbow* where the drop slows down. We use **k = {DEFAULT_K}**: "
            "beyond that the improvement gets smaller and the groups become "
            "harder to tell apart.")
    with left:
        k_values, inertias = get_elbow()
        show_figure(visuals.elbow_chart(k_values, inertias, k))

    segmentation = get_segmentation(k)
    customers = segmentation["customers"]

    st.subheader(f"The {k} shopper types")
    st.dataframe(format_profile(segmentation["profile"]), width="stretch")
    st.caption("Each row shows the average customer in that group. Names are given "
               "automatically by if/elif rules on how far each group is above or "
               "below the average customer.")

    st.subheader("See the clusters")
    feature_names = list(CLUSTER_FEATURES)
    col1, col2 = st.columns(2)
    x_feature = col1.selectbox("X axis", feature_names,
                               index=feature_names.index("return_rate"),
                               format_func=lambda name: FEATURE_LABELS[name])
    y_feature = col2.selectbox("Y axis", feature_names,
                               index=feature_names.index("total_spend"),
                               format_func=lambda name: FEATURE_LABELS[name])
    show_figure(visuals.cluster_scatter(customers, x_feature, y_feature))
    st.caption("Clusters use all 7 features at once, so two groups can overlap on "
               "any single 2-D view. Try *Share of Electronics* on an axis to separate "
               "the Tech Lovers.")

    with st.expander("How the names are chosen"):
        st.markdown(
            "For each cluster we look at its centre in scaled units "
            "(0 = average customer, +1 = one standard deviation above):\n"
            "- total spend > 0.75 → 💎 The Big Spender\n"
            "- electronics share > 0.75 → 🎧 The Tech Lover\n"
            "- return rate > 0.5 → 🔄 The Serial Returner\n"
            "- items per trip > 0.5 → 🛒 The Bulk Buyer\n"
            "- shopping trips > 0.5 → 🏃 The Frequent Shopper\n"
            "- satisfaction > 0.5 or return rate < −0.5 → 😊 The Happy Customer\n"
            "- otherwise → 🌱 The Casual Browser\n\n"
            "If a name is already taken by another cluster, the next matching rule is used.")


def show_predictions_page():
    """
    Draw the Predictions page: decision tree (returns) and regression (price).

    Returns:
        None
    """
    st.title("🔮 Predictions")
    tree_tab, regression_tab = st.tabs(["🌳 Decision tree: will it be returned?",
                                        "📈 Regression: what will it cost?"])

    # --- Decision tree --------------------------------------------
    with tree_tab:
        tree_result = get_tree()
        st.write(f"A decision tree (max depth {TREE_MAX_DEPTH}, at least "
                 f"{TREE_MIN_LEAF} items per leaf) learns yes/no questions that split "
                 "items into 'kept' and 'returned'. It was trained on 75% of the rows "
                 "and tested on the other 25%.")

        threshold = st.slider("Predict 'returned' when the chance is at least",
                              0.05, 0.95, RETURN_THRESHOLD, 0.05)
        default_scores = prediction.evaluate_threshold(
            tree_result["y_test"], tree_result["test_probabilities"], 0.5)
        scores = prediction.evaluate_threshold(
            tree_result["y_test"], tree_result["test_probabilities"], threshold)

        tiles = st.columns(4)
        tiles[0].metric("Baseline accuracy", f"{tree_result['baseline_accuracy'] * 100:.1f}%",
                        help="Always guessing 'not returned'")
        tiles[1].metric("Tree accuracy", f"{scores['accuracy'] * 100:.1f}%")
        tiles[2].metric("Returns caught (recall)", f"{scores['recall'] * 100:.1f}%")
        tiles[3].metric("Correct 'returned' guesses (precision)",
                        f"{scores['precision'] * 100:.1f}%")

        st.info(
            "**Why not just use accuracy?** Most items (~77%) are kept, so a lazy model "
            "that always says *not returned* already scores "
            f"{tree_result['baseline_accuracy'] * 100:.1f}% while catching zero returns. "
            "With the usual 50% cut-off our tree behaves almost the same way "
            f"(it only catches {default_scores['recall'] * 100:.1f}% of returns), because "
            "even unhappy customers return 'only' ~40% of items. Lowering the cut-off "
            f"to {RETURN_THRESHOLD:.0%} trades some accuracy for catching almost every "
            "return, which is what a store would actually want.")

        left, right = st.columns(2)
        with left:
            show_figure(visuals.confusion_matrix_chart(scores["matrix"]))
        with right:
            show_figure(visuals.importance_bar_chart(prediction.grouped_importance(tree_result)))
            st.caption("Satisfaction does almost all the work: the generator gives items "
                       "rated 1-2 a 40% return chance and everything else 2%. "
                       "Days since last purchase is random, so it should be near 0%.")

        show_figure(visuals.tree_diagram(tree_result["model"], tree_result["columns"]))

    # --- Regression -----------------------------------------------
    with regression_tab:
        regression = get_regression()
        st.write("Linear regression predicts **log(unit price)** from the product, the "
                 "customer's membership level, whether it's Nov/Dec, and quantity. "
                 "Using log means each coefficient is a *percentage* change, which is "
                 "exactly how discounts work.")

        tiles = st.columns(2)
        tiles[0].metric("R² (test data)", f"{regression['r2']:.3f}",
                        help="Share of price variation explained (1 = perfect)")
        tiles[1].metric("Mean absolute error", f"${regression['mae_dollars']:.2f}")

        left, right = st.columns(2)
        with left:
            show_figure(visuals.predicted_vs_actual(regression["actual"], regression["predicted"]))
        with right:
            show_figure(visuals.discount_comparison_chart(regression["coefficients"]))

        table = regression["coefficients"].copy()
        true_effects = []
        for label in table["input"]:
            level = label.replace("Membership: ", "")
            if level in TRUE_MEMBERSHIP_DISCOUNT:
                true_effects.append(f"-{TRUE_MEMBERSHIP_DISCOUNT[level] * 100:.0f}%")
            elif label == "holiday_season":
                true_effects.append("random 0.7-1.1x instead of 0.9-1.05x")
            else:
                true_effects.append("no effect")
        table["true_effect_in_generator"] = true_effects
        st.dataframe(table.round(3), width="stretch", hide_index=True)
        st.caption("The 80 product coefficients aren't shown (they just encode each "
                   "product's base price). Quantity's effect is ~0%: buying more units "
                   "doesn't change the unit price.")
        st.success("👉 Want to see these models make predictions about **you**? "
                   "Take the **Shopper Quiz** in the sidebar.")


def show_quiz_page():
    """
    Draw the "What Kind of Shopper Are You?" quiz and its result card.

    Returns:
        None
    """
    # REQUIREMENT: creativity - personalised quiz using all three models
    st.title("🛍️ What Kind of Shopper Are You?")
    st.write("Answer 8 quick questions. All three of our models (clustering, "
             "decision tree and regression) team up to describe your shopping style.")

    # REQUIREMENT: lists (options for each question)
    trip_options = list(range(1, 14))
    with st.form("shopper_quiz"):
        left, right = st.columns(2)
        with left:
            age_group = st.selectbox("1. How old are you?", AGE_ORDER, index=1)
            income = st.selectbox("2. What's your income bracket?", INCOME_ORDER, index=2)
            location = st.radio("3. Where do you live?", LOCATION_ORDER, horizontal=True)
            membership = st.selectbox("4. Store membership level?", MEMBERSHIP_ORDER)
        with right:
            favorite = st.selectbox("5. Favorite category to shop?", CATEGORY_LIST, index=1)
            trips = st.select_slider("6. Shopping trips in the last 2 years?",
                                     trip_options, value=5)
            items = st.slider("7. Items in a typical trip?", 1, 7, 3)
            satisfaction = st.slider("8. How do you usually rate what you buy? (stars)",
                                     1, 5, 4)
        submitted = st.form_submit_button("Reveal my shopper type! ✨", type="primary")

    if submitted:
        # REQUIREMENT: dictionary storing the user's answers
        st.session_state["quiz_answers"] = {
            "age_group": age_group,
            "income_bracket": income,
            "location": location,
            "membership_level": membership,
            "favorite_category": favorite,
            "trips": trips,
            "items_per_trip": items,
            "satisfaction": satisfaction,
        }
        st.balloons()

    if "quiz_answers" not in st.session_state:
        return
    answers = st.session_state["quiz_answers"]

    # REQUIREMENT: try/except error handling
    try:
        models = get_quiz_models()
        result = quiz.build_result(answers, models)
    except Exception as error:
        st.error(f"Sorry, something went wrong making your prediction: {error}")
        return

    # --- Result card ---------------------------------------------
    st.divider()
    st.markdown(f"## {result['emoji']} You are **{result['shopper_type']}**!")
    st.markdown(f"#### {result['description']}")

    avg_return = models["reference"]["avg_return_rate"]
    tiles = st.columns(3)
    tiles[0].metric("Chance you'd return an item", f"{result['return_probability'] * 100:.0f}%",
                    delta=f"{(result['return_probability'] - avg_return) * 100:+.0f} pts vs average",
                    delta_color="inverse")
    tiles[1].metric(f"Typical {answers['favorite_category']} item for you",
                    f"${result['category_price']:,.2f}")
    tiles[2].metric("Same item in Nov/Dec sales", f"${result['holiday_price']:,.2f}",
                    delta=f"-${result['category_price'] - result['holiday_price']:,.2f}",
                    delta_color="off")

    st.write(f"**Return risk:** {result['risk_text']}")
    if answers["membership_level"] == "Platinum":
        st.write("**Membership:** you're Platinum - you already get the best prices! 🏆")
    else:
        st.write(f"**Upgrade tip:** going Platinum would save you about "
                 f"**${result['savings_per_trip']:,.2f} per shopping trip**.")

    left, right = st.columns([3, 2])
    with left:
        customers = models["segmentation"]["customers"]
        show_figure(visuals.cluster_scatter(customers, "return_rate", "total_spend",
                                            user_point=result["features"]))
    with right:
        twin = result["twin"]
        st.markdown("### 👯 Your shopper twin")
        st.write(f"The most similar of our 995 real customers (id `{twin.name}`):")
        st.markdown(
            f"- {twin['age_group']}, income {twin['income_bracket']}, {twin['location']}\n"
            f"- Membership: {twin['membership_level']}\n"
            f"- Spent **${twin['total_spend']:,.0f}** over {twin['n_orders']} trips\n"
            f"- Returned {twin['return_rate'] * 100:.0f}% of items")
        st.markdown("### 💰 You vs your income bracket")
        st.write(f"Shoppers earning {answers['income_bracket']} buy "
                 f"**{result['income_items']:.1f} items per trip** on average - you said "
                 f"{answers['items_per_trip']}.")

    with st.expander("🔍 How did we work this out?"):
        st.markdown(
            "- **Regression** predicted the price of each product in your favorite "
            "category for your membership level, then averaged them.\n"
            "- **Decision tree** used your star rating (question 8), that price, your "
            "category, age and location to estimate your return chance.\n"
            "- **k-means** placed you in a shopper type using the 7 features below. "
            "Values are kept inside the range where 90% of real customers fall, so "
            "one extreme answer can't overpower the others.")
        feature_table = pd.DataFrame({
            "feature": [FEATURE_LABELS[name] for name in CLUSTER_FEATURES],
            "your value": [round(result["features"][name], 2) for name in CLUSTER_FEATURES],
        })
        st.dataframe(feature_table, hide_index=True, width="stretch")
        st.caption("Tip: change only question 8 to 1 star and submit again - watch "
                   "your return risk jump.")


# ---------------------------------------------------------------
# Main: sidebar navigation
# ---------------------------------------------------------------
def main():
    """
    Load the data, draw the sidebar menu and show the chosen page.

    Returns:
        None
    """
    try:
        df = get_data()
    except FileNotFoundError:
        st.error("Couldn't find data/cleaned_consumer_data.csv. "
                 "Make sure the data folder is next to app.py.")
        return

    # REQUIREMENT: list
    pages = ["Home", "Data", "Explore", "Segments", "Predictions", "Shopper Quiz", "Insights"]
    page = st.sidebar.radio("Go to", pages)

    # REQUIREMENT: if/elif/else (page routing)
    if page == "Home":
        show_home_page(df)
    elif page == "Data":
        show_data_page(df)
    elif page == "Explore":
        show_explore_page(df)
    elif page == "Segments":
        show_segments_page()
    elif page == "Predictions":
        show_predictions_page()
    elif page == "Shopper Quiz":
        show_quiz_page()
    elif page == "Insights":
        show_insights_page(df)
    else:
        st.error("Unknown page")


main()
