TARGET_COLUMN = "Churn"
IDENTIFIER_COLUMN = "customerID"

NUMERICAL_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "TotalChargesLog"]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_bins",
]

CATEGORICAL_WITHOUT_SENIOR = [
    column
    for column in CATEGORICAL_FEATURES
    if column not in {"SeniorCitizen", "tenure_bins"}
]

CATEGORICAL_ORDINAL_ENCODED = [
    column
    for column in CATEGORICAL_WITHOUT_SENIOR
    if column not in {"gender", "InternetService", "PaymentMethod"}
]

CATEGORICAL_CATBOOST_ENCODED = ["gender", "InternetService", "PaymentMethod"]

ORDINAL_MAPPING = [
    {"col": "Partner", "mapping": {"No": 0, "Yes": 1}},
    {"col": "Dependents", "mapping": {"No": 0, "Yes": 1}},
    {"col": "PhoneService", "mapping": {"No": 0, "Yes": 1}},
    {"col": "MultipleLines", "mapping": {"No phone service": 0, "No": 1, "Yes": 2}},
    {"col": "OnlineSecurity", "mapping": {"No internet service": 0, "No": 1, "Yes": 2}},
    {"col": "OnlineBackup", "mapping": {"No internet service": 0, "No": 1, "Yes": 2}},
    {"col": "DeviceProtection", "mapping": {"No internet service": 0, "No": 1, "Yes": 2}},
    {"col": "TechSupport", "mapping": {"No internet service": 0, "No": 1, "Yes": 2}},
    {"col": "StreamingTV", "mapping": {"No internet service": 0, "No": 1, "Yes": 2}},
    {"col": "StreamingMovies", "mapping": {"No internet service": 0, "No": 1, "Yes": 2}},
    {"col": "Contract", "mapping": {"Month-to-month": 0, "One year": 1, "Two year": 2}},
    {"col": "PaperlessBilling", "mapping": {"No": 0, "Yes": 1}},
]
