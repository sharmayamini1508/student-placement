?variant="document" id="83162" title="app.py – Student Placement Prediction"}
```python
import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓"
)

st.title("🎓 Student Placement Prediction System")
st.write("Predict whether a student is likely to get placed.")

# Load dataset
@st.cache_resource
def train_model():
    df = pd.read_csv("Placement_Data_Full_Class.csv")

    # Remove unnecessary columns
    df = df.drop(columns=["sl_no", "salary"], errors="ignore")
    df = df.dropna(subset=["status"])

    X = df.drop("status", axis=1)
    y = df["status"]

    categorical = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical = X.select_dtypes(
        exclude=["object"]
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical)
    ], remainder="passthrough")

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            criterion="entropy",
            max_depth=3,
            random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model.fit(X_train, y_train)

    accuracy = accuracy_score(
        y_test,
        model.predict(X_test)
    )

    model.fit(X, y)

    return model, accuracy, categorical, numerical


try:
    model, accuracy, categorical, numerical = train_model()

    st.success("Model loaded successfully!")

    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

    st.subheader("Enter Student Details")

    df = pd.read_csv("Placement_Data_Full_Class.csv")

    input_data = {}

    for col in numerical:
        input_data[col] = st.number_input(
            col,
            value=float(df[col].median())
        )

    for col in categorical:
        options = sorted(df[col].dropna().unique().tolist())

        input_data[col] = st.selectbox(
            col,
            options
        )

    if st.button("Predict Placement"):

        student = pd.DataFrame([input_data])

        prediction = model.predict(student)[0]

        st.subheader("Prediction Result")

        if str(prediction).lower() == "placed":
            st.success("Congratulations! Student is likely to get placed. 🎉")
        else:
            st.warning("Student is predicted as not placed.")

except FileNotFoundError:
    st.error(
        "Dataset not found! Please upload "
        "Placement_Data_Full_Class.csv "
        "in the project folder."
    )

except Exception as e:
    st.error(f"Error: {e}")
```