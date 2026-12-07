"""The shapes of the API's requests and responses, checked by Pydantic.

FastAPI reads these classes to:
  - reject bad input with a clear 422 error before it reaches the model
    (a wrong category, a negative age, a missing or misspelled field),
  - convert JSON into Python objects and back,
  - build the interactive documentation at /docs, including the example customers.

The allowed categories are exactly the ones in the training data (see the Day 1 EDA). The model
has never seen any other value, so accepting one would quietly give a meaningless prediction.
Number ranges are a bit wider than the training data, but they still reject impossible values.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_CUSTOMERS_PER_REQUEST = 1000

YesNo = Literal["Yes", "No"]
InternetAddOn = Literal["Yes", "No", "No internet service"]  # only exists with internet service

TELCO_EXAMPLE = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
    "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 190.0,
}

BANK_EXAMPLE = {
    "CreditScore": 620, "Geography": "Germany", "Gender": "Female", "Age": 52, "Tenure": 3,
    "Balance": 110000.0, "NumOfProducts": 3, "HasCrCard": 1, "IsActiveMember": 0,
    "EstimatedSalary": 85000.0,
}


class TelcoCustomer(BaseModel):
    # extra="forbid": an unknown field (e.g. "Tenure" instead of "tenure") is an error instead of
    # being silently ignored, which would leave the real field missing.
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [TELCO_EXAMPLE]})

    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    # ge = "greater than or equal", le = "less than or equal"
    tenure: int = Field(ge=0, le=120, description="Months as a customer")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddOn
    OnlineBackup: InternetAddOn
    DeviceProtection: InternetAddOn
    TechSupport: InternetAddOn
    StreamingTV: InternetAddOn
    StreamingMovies: InternetAddOn
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)",
    ]
    MonthlyCharges: float = Field(ge=0, le=500)
    TotalCharges: float = Field(ge=0, le=100_000, description="Total billed so far; 0 if new")


class BankCustomer(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [BANK_EXAMPLE]})

    CreditScore: int = Field(ge=300, le=900)
    Geography: Literal["France", "Germany", "Spain"]
    Gender: Literal["Female", "Male"]
    Age: int = Field(ge=18, le=100)
    Tenure: int = Field(ge=0, le=50, description="Years as a customer")
    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1, le=10)
    HasCrCard: Literal[0, 1]
    IsActiveMember: Literal[0, 1]
    EstimatedSalary: float = Field(ge=0)


# Requests: a list of customers, so one call can score a whole CRM export.
class TelcoRequest(BaseModel):
    customers: list[TelcoCustomer] = Field(min_length=1, max_length=MAX_CUSTOMERS_PER_REQUEST)


class BankRequest(BaseModel):
    customers: list[BankCustomer] = Field(min_length=1, max_length=MAX_CUSTOMERS_PER_REQUEST)


# Responses
class Reason(BaseModel):
    feature: str                 # original column, e.g. "Contract"
    value: str | int | float     # this customer's value, e.g. "Month-to-month"
    impact: float                # SHAP impact: + pushes toward churn, - away from it


class Prediction(BaseModel):
    churn_probability: float
    will_churn: bool             # churn_probability >= threshold
    threshold: float
    top_reasons: list[Reason]


class PredictResponse(BaseModel):
    dataset: str
    predictions: list[Prediction]  # same order as the customers in the request


class ModelInfo(BaseModel):
    dataset: str
    threshold: float
    costs: dict[str, float]
    feature_columns: list[str]
    test_metrics: dict[str, float]
