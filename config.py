"""
config.py
---------
All the project's constants live in one place so every file uses the
same values (and so the three of us get identical results).

REQUIREMENT: constants (UPPER_CASE names)
"""

import os

# ---------------------------------------------------------------
# File paths
# ---------------------------------------------------------------
# os.path.dirname(__file__) is the folder this file lives in, so the
# paths work no matter which folder you run "streamlit run" from.
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

CLEANED_DATA_PATH = os.path.join(DATA_DIR, "cleaned_consumer_data.csv")
RAW_DATA_PATH = os.path.join(DATA_DIR, "consumer_purchasing_patterns.csv")

# ---------------------------------------------------------------
# Cleaning settings (copied from Isioma's notebook)
# ---------------------------------------------------------------
MAX_QUANTITY = 3            # the generator only makes quantities 1, 2 or 3
OUTLIER_VALUE = 500         # fake "bad" quantity we inject to test the cleaning
NUM_FAKE_OUTLIERS = 10      # how many fake outliers to inject
NO_MEMBERSHIP_LABEL = "No Membership"

# ---------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------
RANDOM_SEED = 42            # used for k-means, train/test split, decision tree

# ---------------------------------------------------------------
# Category orders (so charts list groups in a sensible order)
# ---------------------------------------------------------------
MEMBERSHIP_ORDER = ["No Membership", "Bronze", "Silver", "Gold", "Platinum"]
AGE_ORDER = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
INCOME_ORDER = ["0-25K", "25K-50K", "50K-75K", "75K-100K", "100K+"]
LOCATION_ORDER = ["Urban", "Suburban", "Rural"]
CATEGORY_LIST = ["Electronics", "Clothing", "Home Goods", "Groceries",
                 "Beauty", "Sports", "Books", "Toys"]
CHANNEL_LIST = ["Online", "In-store", "Mobile App", "Phone Order"]
PAYMENT_LIST = ["Credit Card", "Debit Card", "Mobile Payment", "Cash", "Gift Card"]

# The membership discounts the generator used (dictionary: level -> discount).
# We do NOT use these in any model - they are only here so we can compare
# what our regression "discovers" against the true answer.
TRUE_MEMBERSHIP_DISCOUNT = {
    "No Membership": 0.00,
    "Bronze": 0.02,
    "Silver": 0.05,
    "Gold": 0.08,
    "Platinum": 0.12,
}

# Numeric columns we use for statistics and the correlation matrix
NUMERIC_COLUMNS = ["quantity", "unit_price", "total_price",
                   "customer_satisfaction", "days_since_last_purchase",
                   "account_age_days"]

# ---------------------------------------------------------------
# Upload settings
# ---------------------------------------------------------------
ALLOWED_UPLOAD_TYPES = ["csv", "json", "txt"]

# ---------------------------------------------------------------
# Colors (used by visuals.py so all charts match)
# ---------------------------------------------------------------
PRIMARY_COLOR = "#2E86AB"
ACCENT_COLOR = "#F18F01"
HIGHLIGHT_COLOR = "#C73E1D"
