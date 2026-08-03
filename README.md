# 📈 Bitcoin Market Sentiment vs Trader Performance Analysis

## Overview

This project investigates the relationship between Bitcoin market sentiment and trader performance using historical trading data from Hyperliquid and the Bitcoin Fear & Greed Index.

The objective is to determine whether market sentiment influences trading behavior, profitability, trade size, and overall trader performance.

---

## Objective

The analysis aims to:

- Study trading activity under different market sentiments
- Compare trader profitability across Fear and Greed periods
- Analyze Buy vs Sell behavior
- Identify top-performing traders and cryptocurrencies
- Evaluate transaction fees and trade sizes
- Perform statistical testing to validate observations

---

## Dataset

### 1. Bitcoin Fear & Greed Index

Columns include:

- Date
- Value
- Classification

### 2. Hyperliquid Historical Trading Data

Columns include:

- Account
- Coin
- Execution Price
- Size USD
- Size Tokens
- Side
- Direction
- Closed PnL
- Fee
- Timestamp

---

## Methodology

The project follows a standard data analytics workflow.

### Data Cleaning

- Removed duplicate records
- Converted timestamps
- Standardized date format
- Merged datasets using trade date

### Feature Engineering

Created:

- Profit Indicator
- Trade Value
- Sentiment Labels

### Exploratory Data Analysis

Performed analysis on:

- Trading frequency
- Average Closed PnL
- Win Rate
- Buy vs Sell distribution
- Coin-wise profitability
- Top traders
- Trade size
- Fees
- Correlation Matrix

### Statistical Testing

Independent t-test comparing Fear and Greed profitability.

---

## Key Findings

- Fear recorded the highest trading activity.
- Extreme Greed produced the highest average Closed PnL.
- Extreme Greed also achieved the highest win rate.
- Fear traders placed the largest average trades.
- Fear resulted in the highest average transaction fees.
- Trade size showed a strong positive correlation with transaction fees.
- Closed PnL displayed weak direct correlation with individual numerical variables, indicating that profitability depends on multiple interacting factors.

---

## Statistical Results

| Metric | Value |
|---------|-------|
| T Statistic | 1.8847 |
| P-value | 0.0595 |

Since the p-value is greater than 0.05, the difference in profitability between Fear and Greed is **not statistically significant** at the 95% confidence level.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- SciPy

---

## Repository Structure

```
Bitcoin-Market-Sentiment-Analysis
│
├── data
├── images
├── notebook
├── report
├── requirements.txt
└── README.md
```

---

## Results

### Trading Activity

Fear market conditions generated the highest trading activity.

### Profitability

Extreme Greed produced the highest average trader profit.

### Win Rate

Extreme Greed achieved the highest percentage of profitable trades.

### Correlation

Trade Value and Size USD were almost perfectly correlated.

Fees increased with larger trade sizes.

---

## Future Improvements

- Machine Learning model for profitability prediction
- Interactive dashboard using Power BI or Streamlit
- Time-series analysis of sentiment trends
- Risk-adjusted performance metrics
- Strategy backtesting

---

## Author

**Priyanshi Makkar**

Computer Science Graduate | Data Analytics | Machine Learning
