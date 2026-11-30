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
# Trend analysis settings
# ---------------------------------------------------------------
MOVING_AVERAGE_WINDOW = 3   # months averaged together in the trend line
UNUSUAL_Z_SCORE = 1.5       # months further than this from the mean get flagged

# ---------------------------------------------------------------
# Clustering (k-means) settings
# ---------------------------------------------------------------
DEFAULT_K = 4               # number of shopper types (chosen with the elbow chart)
K_MIN = 2                   # smallest k tried in the elbow method
K_MAX = 8                   # largest k tried in the elbow method

# One row per customer is described by these numbers. We leave out
# account_age_days and days_since_last_purchase on purpose: the generator
# made them random, so they would only add noise to the clusters.
CLUSTER_FEATURES = ["total_spend", "n_orders", "items_per_order",
                    "avg_item_price", "avg_satisfaction", "return_rate",
                    "electronics_share"]

# Friendly labels for the cluster features (used in charts and tables)
FEATURE_LABELS = {
    "total_spend": "Total spend ($)",
    "n_orders": "Shopping trips",
    "items_per_order": "Items per trip",
    "avg_item_price": "Average item price ($)",
    "avg_satisfaction": "Average satisfaction (1-5)",
    "return_rate": "Return rate",
    "electronics_share": "Share of Electronics",
}

# Each shopper type: emoji + a one-line description (a dictionary of dictionaries)
SHOPPER_TYPES = {
    "The Big Spender": {"emoji": "💎",
                        "description": "You shop often, fill your cart and spend the most."},
    "The Tech Lover": {"emoji": "🎧",
                       "description": "Gadgets are your thing - a big share of your cart is Electronics."},
    "The Serial Returner": {"emoji": "🔄",
                            "description": "You're picky! If it's not perfect, back it goes."},
    "The Bulk Buyer": {"emoji": "🛒",
                       "description": "Few trips, but you stock up every time."},
    "The Frequent Shopper": {"emoji": "🏃",
                             "description": "You're always popping in for a few things."},
    "The Happy Customer": {"emoji": "😊",
                           "description": "Easy to please - you love what you buy and rarely return it."},
    "The Casual Browser": {"emoji": "🌱",
                           "description": "You shop now and then and keep it simple."},
}

# How far (in standard deviations) a cluster's average must be above the
# overall average before we give it that name.
STRONG_DIFFERENCE = 0.75
CLEAR_DIFFERENCE = 0.5

# ---------------------------------------------------------------
# Prediction settings
# ---------------------------------------------------------------
TEST_SIZE = 0.25            # 25% of rows are kept aside to test the models
TREE_MAX_DEPTH = 4          # shallow tree = readable diagram, less overfitting
# Every leaf must contain 300+ rows. With smaller leaves (we tried 50) the
# tree made tiny branches on random noise - e.g. a 55-row leaf of cheap
# items - and gave a 1-star shopper only a 24% return chance instead of ~40%.
TREE_MIN_LEAF = 300
RETURN_THRESHOLD = 0.30     # predict "returned" when the chance is 30% or more

# Columns the decision tree uses to predict was_returned.
# days_since_last_purchase is included on purpose: it is random, so the
# tree should give it (almost) zero importance - a nice sanity check.
TREE_NUMERIC_FEATURES = ["customer_satisfaction", "unit_price", "quantity",
                         "days_since_last_purchase"]
TREE_CATEGORY_FEATURES = ["category", "purchase_channel", "age_group", "location"]

# ---------------------------------------------------------------
# Quiz settings
# ---------------------------------------------------------------
FAVORITE_CATEGORY_SHARE = 0.30  # assume 30% of a quiz-taker's items are their favorite category
TYPICAL_QUANTITY = 2            # average quantity per item line (quantity is 1, 2 or 3)
TYPICAL_DAYS_SINCE = 90         # middle of the 0-180 range (random column)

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
