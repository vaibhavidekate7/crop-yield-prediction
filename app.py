import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

DATA_PATH = "yield_df.csv"
TARGET = "hg/ha_yield"
FEATURES = [
    "Area", "Item", "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes", "avg_temp"
]

st.set_page_config(
    page_title="CropYield | Smart Agriculture",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background: #f7faf7; }
    [data-testid="stSidebar"] { background: #edf5ed; }
    .hero {
        padding: 1.4rem 1.6rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #174c32, #32845a);
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 { color: white; margin-bottom: .25rem; }
    .hero p { color: #e5f3e9; margin-bottom: 0; }
    div[data-testid="stMetric"] {
        background: white; padding: 14px; border-radius: 12px;
        border: 1px solid #e3ece4;
    }
    .small-note { color: #637568; font-size: .9rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    # Remove the exported dataframe index, which is not a meaningful model feature.
    data = data.loc[:, ~data.columns.astype(str).str.startswith("Unnamed:")]
    missing = [c for c in FEATURES + [TARGET] if c not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    data = data.dropna(subset=FEATURES + [TARGET]).copy()
    return data


@st.cache_resource
def train_model():
    data = load_data()
    X = data[FEATURES].copy()
    y = data[TARGET].copy()

    # One-hot encode the two categorical inputs, as in the notebook.
    X_encoded = pd.get_dummies(X, columns=["Area", "Item"], drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "mae": mean_absolute_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
        "X_columns": X_encoded.columns.tolist(),
        "test_actual": y_test.reset_index(drop=True),
        "test_predicted": predictions
    }
    return model, metrics


try:
    df = load_data()
    model, metrics = train_model()
except Exception as exc:
    st.error(f"Could not load the dataset or train the model: {exc}")
    st.info("Keep yield_df.csv in the same folder as app.py, then restart the app.")
    st.stop()


def predict_yield(area, crop, year, rainfall, pesticides, temperature):
    new_row = pd.DataFrame([{
        "Area": area,
        "Item": crop,
        "Year": year,
        "average_rain_fall_mm_per_year": rainfall,
        "pesticides_tonnes": pesticides,
        "avg_temp": temperature
    }])
    encoded = pd.get_dummies(new_row, columns=["Area", "Item"], drop_first=True)
    encoded = encoded.reindex(columns=metrics["X_columns"], fill_value=0)
    return float(model.predict(encoded)[0])


st.sidebar.title("🌱 CropYield")
st.sidebar.caption("Smart agricultural insights")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Predict Yield", "Explore Dataset", "Model Details"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Machine learning project · Linear Regression")


if page == "Overview":
    st.markdown("""
    <div class="hero">
      <h1>CropYield 🌾</h1>
      <p>Explore agricultural data and estimate crop yield using machine learning.</p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c, d = st.columns(4)
    a.metric("Dataset records", f"{len(df):,}")
    b.metric("Countries / areas", f"{df['Area'].nunique():,}")
    c.metric("Crop types", f"{df['Item'].nunique():,}")
    d.metric("Model R²", f"{metrics['r2']:.3f}")

    st.subheader("Dataset at a glance")
    left, right = st.columns(2)
    with left:
        st.markdown("**Average yield by crop**")
        crop_yield = df.groupby("Item")[TARGET].mean().sort_values(ascending=False)
        st.bar_chart(crop_yield)
    with right:
        st.markdown("**Average yield over the years**")
        yearly = df.groupby("Year")[TARGET].mean().sort_index()
        st.line_chart(yearly)

    st.caption("Yield is measured in hectograms per hectare (hg/ha).")

elif page == "Predict Yield":
    st.markdown("""
    <div class="hero">
      <h1>Predict crop yield</h1>
      <p>Enter the growing conditions to generate an estimated yield.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("prediction_form"):
        c1, c2 = st.columns(2)
        with c1:
            area = st.selectbox("Country / Area", sorted(df["Area"].unique()))
            crop = st.selectbox("Crop", sorted(df["Item"].unique()))
            year = st.number_input(
                "Year", min_value=int(df["Year"].min()),
                max_value=int(df["Year"].max()) + 10,
                value=int(df["Year"].max()), step=1
            )
        with c2:
            rainfall = st.number_input(
                "Average annual rainfall (mm)",
                min_value=0.0, value=float(df["average_rain_fall_mm_per_year"].median()),
                step=10.0
            )
            pesticides = st.number_input(
                "Pesticides used (tonnes)", min_value=0.0,
                value=float(df["pesticides_tonnes"].median()), step=10.0
            )
            temperature = st.number_input(
                "Average temperature (°C)",
                value=float(df["avg_temp"].median()), step=0.5
            )
        submitted = st.form_submit_button("🌱 Predict crop yield", use_container_width=True)

    if submitted:
        result = predict_yield(area, crop, int(year), rainfall, pesticides, temperature)
        st.session_state["last_prediction"] = {
            "yield": result, "area": area, "crop": crop, "year": int(year)
        }

    if "last_prediction" in st.session_state:
        result = st.session_state["last_prediction"]
        st.success("Prediction generated")
        st.metric(
            f"Estimated yield for {result['crop']} in {result['area']}",
            f"{result['yield']:,.2f} hg/ha"
        )
        st.caption(
            f"Year: {result['year']} · This is a model estimate, not a guaranteed actual yield."
        )
        if result["yield"] < 0:
            st.warning("The model produced a negative estimate. This indicates a limitation of the Linear Regression model for these input values.")

elif page == "Explore Dataset":
    st.markdown("""
    <div class="hero">
      <h1>Explore the dataset</h1>
      <p>Filter and inspect the agricultural records used by the model.</p>
    </div>
    """, unsafe_allow_html=True)

    f1, f2 = st.columns(2)
    with f1:
        areas = st.multiselect("Filter by country / area", sorted(df["Area"].unique()))
    with f2:
        crops = st.multiselect("Filter by crop", sorted(df["Item"].unique()))

    filtered = df.copy()
    if areas:
        filtered = filtered[filtered["Area"].isin(areas)]
    if crops:
        filtered = filtered[filtered["Item"].isin(crops)]

    st.write(f"Showing **{len(filtered):,}** records")
    st.dataframe(filtered, use_container_width=True, hide_index=True)

    st.subheader("Explore relationships")
    chart_choice = st.selectbox(
        "Choose a variable to compare with crop yield",
        {
            "Rainfall (mm/year)": "average_rain_fall_mm_per_year",
            "Temperature (°C)": "avg_temp",
            "Pesticides (tonnes)": "pesticides_tonnes"
        }
    )
    st.scatter_chart(
        filtered,
        x=chart_choice,
        y=TARGET,
        color="Item"
    )

elif page == "Model Details":
    st.markdown("""
    <div class="hero">
      <h1>About the ML model</h1>
      <p>Model performance and information about the prediction method.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Linear Regression")
    st.write(
        "The model estimates crop yield from the selected area, crop, year, "
        "average annual rainfall, pesticide usage and average temperature. "
        "Country and crop categories are converted into one-hot encoded features."
    )

    m1, m2 = st.columns(2)
    m1.metric("R² score", f"{metrics['r2']:.4f}")
    m2.metric("Mean Absolute Error", f"{metrics['mae']:,.2f} hg/ha")

    st.info(
        "The notebook's original dataset included an Unnamed index column. "
        "This app excludes that column because it is a row index, not a meaningful "
        "agricultural predictor. Therefore, the metrics may differ slightly from "
        "the values displayed in the original notebook."
    )

    comparison = pd.DataFrame({
        "Actual yield": metrics["test_actual"],
        "Predicted yield": metrics["test_predicted"]
    })
    st.subheader("Actual vs predicted (sample)")
    st.dataframe(comparison.head(20), use_container_width=True, hide_index=True)

st.markdown("---")
st.markdown(
    "<p class='small-note'>CropYield · Educational machine learning demonstration. "
    "Predictions depend on the dataset and model limitations.</p>",
    unsafe_allow_html=True
)
