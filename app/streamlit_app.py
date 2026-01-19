import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Policy Lapse Predictor", layout="wide")

st.title("Policy Lapse Predictor Dashboard")
st.markdown("Use this tool to upload insurance policy data and predict potential lapses using a trained machine learning model.")

model = joblib.load('models/lapse_model.pkl')

st.sidebar.header("Upload & Settings")
uploaded_file = st.sidebar.file_uploader("Upload a policies CSV file", type=["csv"])
show_data = st.sidebar.checkbox("Show Processed Data Table", value=True)
show_viz = st.sidebar.checkbox("Show Visualizations", value=True)
risk_threshold = st.sidebar.slider("Engagement Risk Threshold", 0.0, 1.0, 0.6, 0.01)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    original_df = df.copy()

    original_df['payment_freq'] = original_df['payment_freq'].astype('category').cat.codes
    X = original_df[['premium', 'payment_freq', 'total_claims']]
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    original_df['Lapse Risk (0-1)'] = probabilities
    original_df['Prediction'] = predictions
    original_df['Recommended Action'] = ['Engage' if prob > risk_threshold else 'Normal Follow-Up' for prob in probabilities]

    st.success("Predictions generated successfully.")

    st.subheader("Key Insights")
    avg_risk = original_df['Lapse Risk (0-1)'].mean()
    high_risk_pct = (original_df['Lapse Risk (0-1)'] > risk_threshold).mean() * 100
    total_to_engage = (original_df['Recommended Action'] == 'Engage').sum()

    st.markdown(f'''
**Average Lapse Risk**: `{avg_risk:.2f}`  
**Policies Exceeding Risk Threshold ({risk_threshold})**: `{high_risk_pct:.1f}%`  
**Recommended for Engagement**: `{total_to_engage}` out of `{len(original_df)}`  
''')

    if show_viz:
        st.subheader("Visual Analysis")

        col1, col2 = st.columns(2)

        with col1:
            fig1 = px.histogram(
                original_df,
                x='Lapse Risk (0-1)',
                nbins=30,
                title='Distribution of Lapse Risk',
                labels={'Lapse Risk (0-1)': 'Predicted Risk'},
                hover_data=original_df.columns
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = px.pie(
                original_df,
                names='Recommended Action',
                title='Recommended Action Breakdown',
                hole=0.4
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Risk vs. Premium Scatter")
        fig3 = px.scatter(
            original_df,
            x='premium',
            y='Lapse Risk (0-1)',
            color='Recommended Action',
            hover_data=['policy_id', 'total_claims'],
            title="Risk vs. Premium with Engagement Overlay"
        )
        st.plotly_chart(fig3, use_container_width=True)

    if show_data:
        st.subheader("Processed Policy Data")
        st.dataframe(original_df)

    st.download_button(
        label="Download Predictions CSV",
        data=original_df.to_csv(index=False).encode('utf-8'),
        file_name="lapse_predictions.csv",
        mime="text/csv"
    )

else:
    st.info("Upload a CSV file to get started.")
