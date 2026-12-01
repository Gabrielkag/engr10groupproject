"""
data_loader.py
--------------
Loading and cleaning the consumer purchasing data.

This is Isioma's cleaning notebook (reference/Untitled.ipynb) turned into
reusable functions so the app, the report notebook and all three of us
run exactly the same steps.
"""

import io

import pandas as pd

from config import (
    CLEANED_DATA_PATH,
    RAW_DATA_PATH,
    MAX_QUANTITY,
    OUTLIER_VALUE,
    NUM_FAKE_OUTLIERS,
    NO_MEMBERSHIP_LABEL,
    RANDOM_SEED,
)


def load_data(path=CLEANED_DATA_PATH):
    """
    Load the shared, already-cleaned dataset that the whole app analyzes.

    Parameters:
        path (str): location of the CSV file. Defaults to the cleaned file.

    Returns:
        pandas.DataFrame: the data, with transaction_date as a real date.
    """
    # REQUIREMENT: import CSV
    df = pd.read_csv(path)

    # CSV files store dates as plain text, so convert them back into dates
    # (needed for monthly trends and filtering by date range).
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    return df


def load_raw_data(path=RAW_DATA_PATH):
    """
    Load the raw generator output (before any cleaning).

    We deliberately keep pandas' default behaviour here so the app can
    SHOW the missing-value problem that Isioma fixed.

    Parameters:
        path (str): location of the raw CSV file.

    Returns:
        pandas.DataFrame or None: the raw data, or None if the file
        is not in the data/ folder.
    """
    # REQUIREMENT: try/except error handling
    try:
        return pd.read_csv(path)
    except FileNotFoundError:
        return None


def count_missing(df):
    """
    Count how many missing (NaN) values each column has.

    Parameters:
        df (pandas.DataFrame): any dataset.

    Returns:
        dict: column name -> number of missing values, only for columns
        that actually have missing values.
    """
    missing = {}
    # REQUIREMENT: for loop
    for column in df.columns:
        number_missing = int(df[column].isnull().sum())
        if number_missing > 0:
            missing[column] = number_missing
    return missing


def clean_data(df, verbose=False):
    """
    Apply Isioma's cleaning steps (dates + missing membership values).

    This does NOT remove outliers - that is a separate step
    (inject_outliers / remove_outliers) so we can demo it on its own.

    Parameters:
        df (pandas.DataFrame): raw data.
        verbose (bool): if True, print shape, columns and missing counts
                        like the original notebook did.

    Returns:
        pandas.DataFrame: a cleaned copy (the original is not changed).
    """
    df = df.copy()

    if verbose:
        print(df.shape)
        print(list(df.columns))
        print(df.head())
        print("missing values per column:")
        print(df.isnull().sum())

    # Step 2: text dates -> real datetime values
    if "transaction_date" in df.columns:
        df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    # Step 3: fill missing membership levels.
    # WHY are there missing values at all? The generator writes the word
    # "None" for customers without a membership. pandas treats the text
    # "None" as a missing value (NaN) by default when reading a CSV, so
    # about 3,000 rows *looked* empty even though the data was fine.
    # Filling them with "No Membership" restores the real meaning.
    if "membership_level" in df.columns:
        # REQUIREMENT: handle missing values
        df["membership_level"] = df["membership_level"].fillna(NO_MEMBERSHIP_LABEL)

    if verbose:
        print("missing values after cleaning:")
        print(df.isnull().sum())

    return df


def inject_outliers(df, number_of_outliers=NUM_FAKE_OUTLIERS,
                    outlier_value=OUTLIER_VALUE, seed=RANDOM_SEED):
    """
    Overwrite the quantity of a few random rows with an impossible value,
    to test that our outlier removal actually works.

    Parameters:
        df (pandas.DataFrame): the data.
        number_of_outliers (int): how many rows to corrupt.
        outlier_value (int): the fake quantity to write (default 500).
        seed (int): random seed so the same rows are picked every time.

    Returns:
        tuple: (copy of the data with outliers, list of the row labels
        that were changed).
    """
    df = df.copy()

    # Isioma's notebook did np.random.seed(42) and then df.sample(n=10).
    # Passing random_state=seed picks exactly the same rows, without
    # changing NumPy's global random state for the rest of the app.
    outlier_rows = df.sample(n=number_of_outliers, random_state=seed).index
    df.loc[outlier_rows, "quantity"] = outlier_value
    return df, list(outlier_rows)


def remove_outliers(df, max_quantity=MAX_QUANTITY):
    """
    Remove rows whose quantity is bigger than the largest real value.

    We know from the generator script that quantity is always 1, 2 or 3,
    so anything above MAX_QUANTITY must be an error.

    Parameters:
        df (pandas.DataFrame): the data.
        max_quantity (int): largest allowed quantity.

    Returns:
        pandas.DataFrame: only the rows with a valid quantity.
    """
    # REQUIREMENT: handle outliers
    return df[df["quantity"] <= max_quantity].copy()


def full_cleaning_pipeline(raw_df):
    """
    Run every one of Isioma's steps in order: clean, inject outliers,
    remove outliers. Used to check we reproduce the shared cleaned CSV.

    Parameters:
        raw_df (pandas.DataFrame): the raw generator output.

    Returns:
        pandas.DataFrame: the fully cleaned data (should be 14,556 rows).
    """
    cleaned = clean_data(raw_df)
    with_outliers, _ = inject_outliers(cleaned)
    # Note: the injection overwrites 10 REAL rows, so those 10 real
    # transactions get removed too. We keep it this way so our results
    # match the shared cleaned_consumer_data.csv file.
    return remove_outliers(with_outliers)


def _guess_txt_delimiter(first_line):
    """
    Work out whether a TXT file is tab-separated or comma-separated.

    Parameters:
        first_line (str): the first line (header) of the file.

    Returns:
        str: the delimiter to use, either a tab or a comma.
    """
    possible_delimiters = ["\t", ",", ";"]
    index = 0
    # REQUIREMENT: while loop
    # Keep trying delimiters until we find one that appears in the header.
    while index < len(possible_delimiters):
        delimiter = possible_delimiters[index]
        if delimiter in first_line:
            return delimiter
        index = index + 1
    # Nothing matched: fall back to a comma (pandas will give 1 column).
    return ","


def load_uploaded_file(uploaded_file):
    """
    Read a file a user uploaded in the app (CSV, JSON or TXT).

    Parameters:
        uploaded_file: the object returned by st.file_uploader. It has a
                       .name (e.g. "data.json") and can be read like a file.

    Returns:
        tuple: (DataFrame or None, message string). If anything goes wrong
        the DataFrame is None and the message explains the problem in
        plain English instead of crashing the app.
    """
    file_name = uploaded_file.name.lower()

    # REQUIREMENT: try/except error handling
    try:
        # REQUIREMENT: if/elif/else
        if file_name.endswith(".csv"):
            # REQUIREMENT: import CSV
            df = pd.read_csv(uploaded_file)
        elif file_name.endswith(".json"):
            # REQUIREMENT: import JSON
            # Works for a list of records: [{"col": value, ...}, ...]
            df = pd.read_json(uploaded_file)
        elif file_name.endswith(".txt"):
            # REQUIREMENT: import TXT (tab- or comma-delimited)
            text = uploaded_file.getvalue().decode("utf-8")
            first_line = text.split("\n")[0]
            delimiter = _guess_txt_delimiter(first_line)
            df = pd.read_csv(io.StringIO(text), sep=delimiter)
        else:
            return None, "Sorry, only .csv, .json and .txt files are supported."
    except UnicodeDecodeError:
        return None, "That file isn't plain text - is it really a CSV/JSON/TXT file?"
    except ValueError as error:
        # pd.read_json raises ValueError for badly formatted JSON
        return None, f"The file couldn't be read as a table: {error}"
    except pd.errors.EmptyDataError:
        return None, "The file is empty."
    except Exception as error:
        return None, f"Something went wrong reading the file: {error}"

    if df.empty:
        return None, "The file was read, but it has no rows."

    return df, f"Loaded {len(df):,} rows and {len(df.columns)} columns."
