"""
Project configuration (constants).

Keep this file small and boring: paths, column lists, and default hyperparams.
"""

USECOLS = [
    # target-ish / identifiers
    "loan_status", "issue_d",
    # numeric
    "loan_amnt", "int_rate", "installment", "annual_inc", "dti",
    "delinq_2yrs", "inq_last_6mths", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc",
    # categorical
    "grade", "sub_grade", "emp_length", "home_ownership",
    "verification_status", "purpose", "addr_state",
    # credit history date
    "earliest_cr_line",
]

GOOD_STATUSES = ["Fully Paid"]
BAD_STATUSES = ["Charged Off", "Default"]

# Finance best practice: train on earlier loans, test on later loans
DEFAULT_CUTOFF_DATE = "2017-01-01"

# Business-driven decision threshold (tune this!)
DEFAULT_THRESHOLD = 0.30
THRESHOLDS_TO_TRY = [0.20, 0.30, 0.40, 0.50]

RANDOM_STATE = 42
