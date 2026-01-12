import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title="Tesla AI Dashboard", layout="wide")

st.title("🚗 Tesla Stock Analysis & Prediction Dashboard")

# Load Data
df = pd.read_csv("TSLA.csv")
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

data = df[['Adj Close']]

# Scale
scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)

# Last 30 days window
def get_last_window(data, window=30):
    return data[-window:].reshape(1, window, 1)

X_input = get_last_window(scaled)

# Load models
model_1 = load_model("lstm_1day.h5", compile=False)
model_5 = load_model("lstm_5day.h5", compile=False)
model_10 = load_model("lstm_10day.h5", compile=False)

# Sidebar
menu = st.sidebar.radio("Select View", ["📊 EDA Dashboard", "📈 Stock Prediction"])

# ===================== EDA =====================
if menu == "📊 EDA Dashboard":
    st.header("Exploratory Data Analysis")

    st.subheader("Tesla Adjusted Close Price")
    st.line_chart(df['Adj Close'])

    st.subheader("Trading Volume")
    st.line_chart(df['Volume'])

    st.subheader("Open vs Close")
    st.line_chart(df[['Open', 'Adj Close']])

    st.subheader("High vs Low")
    st.line_chart(df[['High','Low']])

    # Returns
    df['Returns'] = df['Adj Close'].pct_change()
    st.subheader("Daily Returns")
    st.line_chart(df['Returns'])

    st.subheader("Returns Distribution")
    fig, ax = plt.subplots()
    ax.hist(df['Returns'].dropna(), bins=50)
    st.pyplot(fig)

    # Moving Average
    df['MA30'] = df['Adj Close'].rolling(30).mean()
    st.subheader("30-Day Moving Average")
    st.line_chart(df[['Adj Close','MA30']])

    # Volatility
    df['Volatility'] = df['Returns'].rolling(30).std()
    st.subheader("30-Day Volatility")
    st.line_chart(df['Volatility'])

    # Volume vs Price
    fig, ax = plt.subplots()
    ax.scatter(df['Volume'], df['Adj Close'], alpha=0.4)
    ax.set_title("Volume vs Price")
    st.pyplot(fig)

    # Yearly trend
    df['Year'] = df.index.year
    yearly = df.groupby('Year')['Adj Close'].mean()
    st.subheader("Yearly Average Price")
    st.bar_chart(yearly)

    # Monthly trend
    df['Month'] = df.index.month
    monthly = df.groupby('Month')['Adj Close'].mean()
    st.subheader("Monthly Average Price")
    st.line_chart(monthly)

    # Boxplot
    fig, ax = plt.subplots()
    ax.boxplot(df['Adj Close'])
    ax.set_title("Price Distribution")
    st.pyplot(fig)

    # Cumulative Returns
    cum = (1 + df['Returns']).cumprod()
    st.subheader("Cumulative Returns")
    st.line_chart(cum)

    # Lag Plot
    fig, ax = plt.subplots()
    ax.scatter(df['Adj Close'][:-1], df['Adj Close'][1:])
    ax.set_title("Lag Plot")
    st.pyplot(fig)

# ===================== PREDICTION =====================
else:
    st.header("Tesla Stock Price Prediction")

    horizon = st.selectbox("Select Forecast Horizon", [1, 5, 10])

    if st.button("Predict"):
        if horizon == 1:
            pred = model_1.predict(X_input)
        elif horizon == 5:
            pred = model_5.predict(X_input)
        else:
            pred = model_10.predict(X_input)

        pred_prices = scaler.inverse_transform(pred.reshape(-1,1))

        st.subheader("Predicted Prices")
        st.write(pred_prices.flatten())

        fig, ax = plt.subplots()
        last_dates = data.index[-30:]
        future_dates = pd.date_range(last_dates[-1], periods=horizon+1)[1:]

        ax.plot(last_dates, data[-30:], label="Last 30 Days")
        ax.plot(future_dates, pred_prices, label="Prediction", marker="o")
        ax.legend()
        ax.set_title("Tesla Price Forecast")
        st.pyplot(fig)