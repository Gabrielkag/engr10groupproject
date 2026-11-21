"""
app.py
------
Streamlit entry point. Run with:   streamlit run app.py

The sidebar picks a page; each page is its own function below.
"""

import pandas as pd
import streamlit as st

import data_loader
import visuals
from config import (
    MAX_QUANTITY,
    NUM_FAKE_OUTLIERS,
    OUTLIER_VALUE,
    ALLOWED_UPLOAD_TYPES,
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


# ---------------------------------------------------------------
# Pages
# ---------------------------------------------------------------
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
            st.pyplot(visuals.quantity_histogram(with_outliers, "Before: with fake outliers"))
            st.write(f"Rows: {len(with_outliers):,} · max quantity: "
                     f"{with_outliers['quantity'].max()}")
        with demo_right:
            st.pyplot(visuals.quantity_histogram(after_removal, "After: outliers removed"))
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

    pages = ["Data"]  # more pages get added in later steps
    page = st.sidebar.radio("Go to", pages)

    if page == "Data":
        show_data_page(df)


main()
