import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objs as go
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# ------------------------ Setup ------------------------
st.set_page_config(layout='wide', page_title="Stock Forecasting Dashboard")

# ------------------------ Login ------------------------
USERS = {"admin": "admin123", "user": "user123"}
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    st.markdown("""<h1 style='text-align:center;'>🔐 Login</h1>""", unsafe_allow_html=True)
    username = st.text_input("Username")
    password = st.text_input("Password", type="password")
    if st.button("Login"):
        if USERS.get(username) == password:
            st.session_state.logged_in = True
            st.experimental_rerun()
        else:
            st.error("Invalid username or password")
    st.stop()

if st.button("Logout"):
    st.session_state.logged_in = False
    st.experimental_rerun()

# ------------------------ Upload Data ------------------------
st.markdown("""<h1 style='text-align:center;'>📈 Stock Forecasting Dashboard</h1>""", unsafe_allow_html=True)
uploaded_file = st.file_uploader("Upload Excel File", type="xlsx")
if not uploaded_file:
    st.warning("Upload a stock Excel file to proceed.")
    st.stop()

# ------------------------ Load Dataset ------------------------
df = pd.read_excel(uploaded_file, sheet_name='stock_dataset')
df['Date'] = pd.to_datetime(df['Date'])
df.sort_values("Date", inplace=True)
stock_list = df['Source.Name'].unique()
selected_stock = st.selectbox("Select a Stock to Forecast", stock_list)
data = df[df['Source.Name'] == selected_stock].copy()
data.set_index('Date', inplace=True)

# ------------------------ EDA ------------------------
st.subheader("📊 Exploratory Data Analysis")
col1, col2 = st.columns(2)

with col1:
    st.write("### Close Price Over Time")
    st.line_chart(data['Close'])

with col2:
    st.write("### Volume Over Time")
    st.line_chart(data['Volume'])

st.write("### Candlestick Chart")
candle = go.Figure(data=[
    go.Candlestick(x=data.index,
                   open=data['Open'],
                   high=data['High'],
                   low=data['Low'],
                   close=data['Close'])
])
st.plotly_chart(candle, use_container_width=True)

# ------------------------ Forecasting ------------------------
st.subheader("📌 Forecasting")
forecast_days = st.slider("Select Days to Forecast", 5, 90, 30)
data_train = data[['Close']].copy()

# 1. ARIMA Model
from statsmodels.tsa.arima.model import ARIMA  # Add this import at the top

st.markdown("### 🔸 ARIMA Forecast")
try:
    arima_model = ARIMA(data_train['Close'], order=(5, 1, 0))
    arima_result = arima_model.fit()
    arima_forecast = arima_result.forecast(steps=forecast_days)
    st.line_chart(pd.concat([data_train['Close'], arima_forecast.rename('ARIMA')]))
except Exception as e:
    st.error(f"ARIMA Error: {e}")


# 2. SARIMA Model
st.markdown("### 🔸 SARIMA Forecast")
try:
    sarima_model = SARIMAX(data_train['Close'], order=(2, 1, 2), seasonal_order=(1, 1, 1, 12))
    sarima_result = sarima_model.fit(disp=False)
    sarima_forecast = sarima_result.forecast(steps=forecast_days)
    st.line_chart(pd.concat([data_train['Close'], sarima_forecast.rename('SARIMA')]))
except Exception as e:
    st.error(f"SARIMA Error: {e}")

# 3. Prophet Model
st.markdown("### 🔸 Prophet Forecast")
try:
    prophet_df = data_train.reset_index().rename(columns={"Date": "ds", "Close": "y"})
    prophet_model = Prophet()
    prophet_model.fit(prophet_df)
    future = prophet_model.make_future_dataframe(periods=forecast_days)
    forecast = prophet_model.predict(future)
    fig1 = prophet_model.plot(forecast)
    st.pyplot(fig1)
except Exception as e:
    st.error(f"Prophet Error: {e}")

# 4. LSTM Model
st.markdown("### 🔸 LSTM Forecast")
try:
    lstm_data = data_train['Close'].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(lstm_data)

    X, y = [], []
    for i in range(60, len(scaled_data)):
        X.append(scaled_data[i - 60:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    model = Sequential([
        LSTM(50, return_sequences=False, input_shape=(X.shape[1], 1)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X, y, epochs=5, batch_size=32, verbose=0)

    test_input = scaled_data[-60:]
    preds = []
    for _ in range(forecast_days):
        inp = test_input[-60:].reshape(1, 60, 1)
        pred = model.predict(inp, verbose=0)[0][0]
        preds.append(pred)
        test_input = np.append(test_input, [[pred]], axis=0)

    lstm_forecast = scaler.inverse_transform(np.array(preds).reshape(-1, 1)).flatten()
    forecast_dates = pd.date_range(start=data_train.index[-1] + pd.Timedelta(days=1), periods=forecast_days)
    forecast_df = pd.Series(lstm_forecast, index=forecast_dates)
    st.line_chart(pd.concat([data_train['Close'], forecast_df.rename('LSTM')]))
except Exception as e:
    st.error(f"LSTM Error: {e}")

# ------------------------ News Section ------------------------
st.subheader("📰 Latest Indian Market News")
st.write(
    "- Sensex and Nifty dip after RBI holds repo rate steady.\n"
    "- India's corporate earnings disappoint in Q1 FY26.\n"
    "- Tata Motors to acquire Iveco for $4.36B; stock dips.\n"
    "- Retail investors reshuffle: Tata Motors, Yes Bank become most widely held."
)

# ------------------------ Chatbot Assistant ------------------------
st.subheader("🧵 Stock Assistant")

responses = {
    "what is arima": "ARIMA stands for AutoRegressive Integrated Moving Average. It models time series based on its own past values.",
    "what is sarima": "SARIMA adds seasonality to ARIMA. It's suitable for data with seasonal patterns.",
    "what is prophet": "Prophet is a forecasting tool by Facebook that handles seasonality, holidays, and trend changes.",
    "what is lstm": "LSTM is a deep learning model that can learn long-term dependencies in sequence data like stock prices.",
    "best model": "Based on RMSE, LSTM often performs better for non-linear data. But it depends on the dataset."
}

user_question = st.text_input("Ask the assistant about models:")
if user_question:
    matched = False
    for key in responses:
        if key in user_question.lower():
            st.info(responses[key])
            matched = True
            break
    if not matched:
        st.warning("Sorry, I don't have an answer for that yet.")

st.success("\u2705 Forecasts generated successfully!")
