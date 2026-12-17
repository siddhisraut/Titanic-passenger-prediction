
import streamlit as st
import pandas as pd
import requests
import plotly.express as px

# Page Configuration
st.set_page_config(
    page_title="Titanic Passenger Analytics",
    page_icon="🚢",
    layout="wide"
)

# Load Dataset
df = pd.read_csv("titanic.csv")

# Sidebar
st.sidebar.title("🚢 TITANIC ANALYTICS")
st.sidebar.caption("PASSENGER SURVIVAL SYSTEM")

page = st.sidebar.radio(
    "Select Module",
    ["Dashboard", "Survival Prediction", "Passenger Records"]
)

st.sidebar.divider()
st.sidebar.info("Machine Learning: Random Forest Classifier")


# DASHBOARD PAGE
if page == "Dashboard":

    st.title("🚢 Titanic Passenger Dashboard")
    st.write("Explore passenger information and survival statistics.")

    st.divider()

    # Key Statistics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Passengers", len(df))

    col2.metric(
        "Survived",
        int(df["Survived"].sum())
    )

    col3.metric(
        "Not Survived",
        int((df["Survived"] == 0).sum())
    )

    col4.metric(
        "Average Fare",
        f"${df['Fare'].mean():.2f}"
    )

    st.divider()

    # Survival Analysis
    st.subheader("Passenger Survival Analysis")

    survival = df["Survived"].value_counts().reset_index()
    survival.columns = ["Survival Status", "Passengers"]
    survival["Survival Status"] = survival["Survival Status"].map({
        0: "Not Survived",
        1: "Survived"
    })

    fig1 = px.pie(
        survival,
        names="Survival Status",
        values="Passengers",
        hole=0.45,
        title="Survival Distribution"
    )

    st.plotly_chart(fig1, width="stretch")

    # Passenger Insights
    left, right = st.columns(2)

    with left:

        st.subheader("Passengers by Class")

        fig2 = px.bar(
            df,
            x="Pclass",
            color="Survived",
            title="Class-wise Survival",
            labels={
                "Pclass": "Passenger Class",
                "Survived": "Survival (0 = No, 1 = Yes)"
            }
        )

        st.plotly_chart(fig2, width="stretch")

    with right:

        st.subheader("Survival by Gender")

        gender_data = df.groupby(
            ["Sex", "Survived"]
        ).size().reset_index(name="Passengers")

        fig3 = px.bar(
            gender_data,
            x="Sex",
            y="Passengers",
            color="Survived",
            barmode="group",
            title="Gender-wise Survival"
        )

        st.plotly_chart(fig3, width="stretch")

    st.divider()

    st.subheader("Passenger Age Distribution")

    fig4 = px.histogram(
        df,
        x="Age",
        color="Survived",
        marginal="box",
        title="Age and Survival Distribution"
    )

    st.plotly_chart(fig4, width="stretch")


# SURVIVAL PREDICTION PAGE
elif page == "Survival Prediction":

    st.title("🔮 Titanic Survival Predictor")

    st.write("Enter passenger details to predict the survival result.")

    st.divider()

    with st.form("survival_form"):

        st.subheader("Passenger Information")

        col1, col2 = st.columns(2)

        with col1:

            pclass = st.selectbox(
                "Passenger Class",
                [1, 2, 3]
            )

            sex = st.selectbox(
                "Gender",
                ["male", "female"]
            )

            parch = st.number_input(
                "Parents / Children",
                min_value=0,
                max_value=10,
                value=0
            )

        with col2:

            fare = st.number_input(
                "Ticket Fare",
                min_value=0.0,
                value=30.0
            )

            ticket = st.selectbox(
                "Ticket Number",
                sorted(df["Ticket"].dropna().astype(str).unique())
            )

            cabin = st.selectbox(
                "Cabin Number",
                sorted(df["Cabin"].fillna("Unknown").astype(str).unique())
            )

        predict = st.form_submit_button(
            "Predict Passenger Survival",
            use_container_width=True
        )

    if predict:

        passenger_data = {
            "pclass": pclass,
            "sex": sex,
            "parch": parch,
            "ticket": ticket,
            "fare": fare,
            "cabin": cabin
        }

        try:

            response = requests.post(
                "http://127.0.0.1:8000/titanic-prediction",
                json=passenger_data,
                timeout=30
            )

            response.raise_for_status()

            result = response.json()

            st.divider()
            st.subheader("Prediction Result")

            if result["Prediction"] == 1:

                st.success("YES - Passenger Survived")

                st.markdown("## 🎉 Survival Predicted")

            else:

                st.error("NO - Passenger Not Survived")

                st.markdown("## Passenger Survival Not Predicted")

            st.write("Passenger Class:", pclass)
            st.write("Gender:", sex)
            st.write("Prediction Status:", result["Status"])

        except requests.exceptions.RequestException as error:

            st.error(f"API Error: {error}")

        except (KeyError, ValueError):

            st.error("Unable to read prediction result.")


# PASSENGER RECORDS PAGE
elif page == "Passenger Records":

    st.title("📋 Titanic Passenger Records")

    st.write("Search, filter and explore passenger information.")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        selected_class = st.selectbox(
            "Filter by Passenger Class",
            ["All", 1, 2, 3]
        )

    with col2:

        selected_gender = st.selectbox(
            "Filter by Gender",
            ["All", "male", "female"]
        )

    records = df.copy()

    if selected_class != "All":

        records = records[
            records["Pclass"] == selected_class
        ]

    if selected_gender != "All":

        records = records[
            records["Sex"] == selected_gender
        ]

    status = st.selectbox(
        "Survival Status",
        ["All", "Survived", "Not Survived"]
    )

    if status == "Survived":

        records = records[records["Survived"] == 1]

    elif status == "Not Survived":

        records = records[records["Survived"] == 0]

    st.divider()

    st.metric("Matching Passengers", len(records))

    st.dataframe(
        records,
        use_container_width=True,
        hide_index=True
    )

    csv = records.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Passenger Records",
        data=csv,
        file_name="titanic_passenger_records.csv",
        mime="text/csv"
    )
