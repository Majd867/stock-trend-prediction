# 📈 Stock Trend Prediction with Deep Learning (CNN + LSTM)

A deep learning project that predicts whether a stock's price will **increase after 30 days** using historical market data.

This project was built using a dataset from a **Kaggle competition** and explores how neural networks can learn patterns from financial time-series data.

Instead of predicting the exact future price, the model answers a simpler but practical question:

> **Will the stock go up or down in the next 30 days?**

The solution combines **feature engineering**, **time-series windowing**, and a **CNN + LSTM neural network** to capture both short-term and long-term patterns in stock data.

---

# 🧠 Project Idea

Financial markets generate large amounts of historical data.  
While markets are noisy and difficult to predict, patterns sometimes exist in:

- price momentum
- volatility
- trading activity
- recent trends

This project tries to learn these patterns from the **last 90 days of trading activity** and predict the **direction of the price movement 30 days into the future**.

---

# 📊 Dataset

### ---NOTE--- ###
### You need to download the dataset from kaggle and place it inside the /data folder.

The dataset comes from a **Kaggle stock prediction competition**.

It includes two files:
  -train.csv
  -test.csv


### Training Data

The training dataset contains historical daily data for multiple stocks.

Each row represents **one trading day for one ticker**.

| Column | Description |
|------|------|
| Ticker | Stock symbol |
| Date | Trading date |
| Open | Opening price |
| High | Highest price of the day |
| Low | Lowest price of the day |
| Close | Closing price |
| Volume | Number of shares traded |
| Dividends | Dividend payments |
| Stock Splits | Stock split events |

The dataset contains **multiple independent time series**, one for each stock ticker.

---

# 🎯 Prediction Target

Instead of predicting exact prices, we define a binary target:
  label = future_close_price > current_close_price


Meaning:

| Label | Interpretation |
|------|------|
| 1 | Price increased after 30 days |
| 0 | Price stayed the same or decreased |

This simplifies the problem into a **binary classification task**.

---

# ⚙️ Feature Engineering

Raw stock prices alone often do not capture useful patterns for machine learning models.

To better represent market behavior, several derived features are created.

### Engineered Features

| Feature | Purpose |
|------|------|
| Close_return | Daily percentage change in closing price |
| Close_Open_return | Intraday price movement |
| High_low_range | Daily volatility |
| Volume_return | Change in trading activity |
| LogVolume | Log-scaled trading volume |

These features help the model detect:

- momentum
- volatility spikes
- unusual trading activity

---

# ⏳ Time-Series Windowing

Neural networks require fixed-size inputs.

To represent time-series behavior, we create **rolling windows of historical data**.

Each training sample consists of:
  90 days of historical data → predict price movement after 30 days


Input shape:
  [sequence_length = 90, number_of_features]


This allows the model to learn **temporal patterns** in stock behavior.

---

# 🛑 Preventing Data Leakage

Time-series models must avoid **future information leaking into training**.

To ensure realistic evaluation:

1. Data is split **chronologically per ticker**
2. Training data always comes **before validation data**
3. A **purge gap** is applied between train and validation windows

Example:
  TRAIN -------- PURGE GAP -------- VALIDATION


This prevents overlapping windows from accidentally leaking information about future price movements.

---

# 🤖 Model Architecture

The model combines **Convolutional Neural Networks (CNN)** and **LSTM layers**.

Each component captures different patterns:

### CNN (Convolution Layer)

Detects **local patterns in time**, such as:

- short bursts of volatility
- momentum shifts

### LSTM (Long Short-Term Memory)

Captures **longer-term dependencies**, such as:

- trends across weeks
- delayed effects in price movement

---

### Architecture Overview
Input (90 days × features)
│
1D Convolution
│
ReLU activation
│
Max Pooling
│
LSTM layer
│
Dropout
│
Fully Connected Layer
│
Sigmoid output


The output represents the **probability that the stock price will increase**.

---

# 🏋️ Training Setup

The model is trained using:

- **Binary Cross Entropy Loss**
- **Adam optimizer**
- **class weighting** to handle imbalanced labels

Prediction rule:
  P(up) ≥ 0.60 → predict upward movement


This threshold is slightly conservative to reduce false positives.

---

# 📉 Model Evaluation

During training we monitor:

- training loss
- validation loss
- training accuracy
- validation accuracy

This helps determine whether the model is:

- learning useful patterns
- overfitting the training data

---

# 🔮 Generating Predictions

After training, the model is used to predict the **test dataset**.

Steps:

1. Extract the last **90 days of data** for each ticker
2. Feed the window into the trained model
3. Compute probability of price increase
4. Convert probability into binary prediction

Results are saved into:
  submission.csv

_________________________________

# 📂 Project Structure
stock-trend-prediction/
│
├── data/
│ ├── train.csv
│ └── test.csv
│
├── notebook.ipynb
│
├── submission.csv
│
└── README.md


---

# 🛠 Technologies Used

- Python
- Pandas
- NumPy
- PyTorch
- Scikit-learn
- Jupyter Notebook

---

# 🚀 Possible Improvements

This project can be extended in many ways:

- transformer-based time series models
- attention mechanisms
- additional technical indicators
- cross-validation across time blocks
- hyperparameter tuning
- ensemble models

---

# ⚠️ Disclaimer

Financial markets are highly complex and unpredictable.  
This project is intended for **educational and research purposes only**, not financial advice.

---
