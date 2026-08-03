import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind

plt.style.use('ggplot')
plt.rcParams['figure.figsize'] = (10,6)


# LOAD DATASETS

sentiment = pd.read_csv("fear_greed_index.csv")
trades = pd.read_csv("historical_data.csv")

# DATA OVERVIEW
 
print("\nSentiment Dataset")
print(sentiment.head())

print("\nTrader Dataset")
print(trades.head())

print("\nSentiment Info")
print(sentiment.info())

print("\nTrader Info")
print(trades.info())

# MISSING VALUES

print("\nMissing Values - Sentiment")
print(sentiment.isnull().sum())

print("\nMissing Values - Trades")
print(trades.isnull().sum())

# REMOVE DUPLICATES


sentiment.drop_duplicates(inplace=True)
trades.drop_duplicates(inplace=True)

# DATE CONVERSION

sentiment['date'] = pd.to_datetime(sentiment['date']).dt.date
trades['Timestamp IST'] = pd.to_datetime(
    trades['Timestamp IST'],
    dayfirst=True
)
trades['date'] = trades['Timestamp IST'].dt.date

# MERGE DATASETS

df = pd.merge(
    trades,
    sentiment[['date','classification']],
    on='date',
    how='left'
)

print("\nMerged Dataset")
print(df.head())

# FEATURE ENGINEERING

df['Profit'] = np.where(df['Closed PnL'] > 0,1,0)

df['Trade Value'] = df['Size USD']

# SUMMARY STATISTICS

print("\nSummary Statistics")
print(df.describe())

# GRAPH 1 : NUMBER OF TRADES


trade_counts = df['classification'].value_counts()

plt.figure(figsize=(8,5))
plt.bar(trade_counts.index, trade_counts.values)
plt.title("Number of Trades by Market Sentiment")
plt.xlabel("Market Sentiment")
plt.ylabel("Number of Trades")
plt.show()


# GRAPH 2 : AVERAGE PNL


avg_pnl = df.groupby('classification')['Closed PnL'].mean()

print("\nAverage Closed PnL")
print(avg_pnl)

plt.figure(figsize=(8,5))
plt.bar(avg_pnl.index, avg_pnl.values)
plt.title("Average Closed PnL")
plt.ylabel("Average Closed PnL")
plt.show()

# GRAPH 3 : TOTAL PNL


total_pnl = df.groupby('classification')['Closed PnL'].sum()

print("\nTotal Closed PnL")
print(total_pnl)

plt.figure(figsize=(8,5))
plt.bar(total_pnl.index,total_pnl.values)
plt.title("Total Closed PnL")
plt.ylabel("Total Closed PnL")
plt.show()


# GRAPH 4 : WIN RATE


win_rate = df.groupby('classification')['Profit'].mean()*100

print("\nWin Rate")
print(win_rate)

plt.figure(figsize=(8,5))
plt.bar(win_rate.index,win_rate.values)
plt.title("Win Rate")
plt.ylabel("Win Rate (%)")
plt.show()

# GRAPH 5 : PNL DISTRIBUTION


plt.figure(figsize=(10,6))

for sentiment_name in df['classification'].dropna().unique():

    subset = df[df['classification']==sentiment_name]

    plt.hist(
        subset['Closed PnL'],
        bins=40,
        alpha=0.5,
        label=sentiment_name
    )

plt.legend()
plt.title("Closed PnL Distribution")
plt.xlabel("Closed PnL")
plt.ylabel("Frequency")
plt.show()

# GRAPH 6 : BOXPLOT

groups=[]
labels=[]

for sentiment_name in df['classification'].dropna().unique():

    groups.append(
        df[df['classification']==sentiment_name]['Closed PnL']
    )

    labels.append(sentiment_name)

plt.figure(figsize=(8,5))
plt.boxplot(groups, tick_labels=labels)
plt.title("Closed PnL by Sentiment")
plt.ylabel("Closed PnL")
plt.show()

# GRAPH 7 : BUY VS SELL

side = pd.crosstab(
    df['classification'],
    df['Side']
)

print("\nBuy vs Sell")
print(side)

side.plot(kind='bar',stacked=True)

plt.title("Buy vs Sell")
plt.ylabel("Trades")
plt.show()

# GRAPH 8 : TOP 10 COINS

coin_profit = df.groupby('Coin')['Closed PnL'].sum()

coin_profit = coin_profit.sort_values(
    ascending=False
).head(10)

print("\nTop Coins")
print(coin_profit)

plt.figure(figsize=(10,5))
plt.bar(coin_profit.index,coin_profit.values)

plt.xticks(rotation=45)

plt.title("Top 10 Coins")

plt.ylabel("Total Closed PnL")

plt.show()

# GRAPH 9 : TOP 10 TRADERS

top_accounts = df.groupby('Account')['Closed PnL'].sum()

top_accounts = top_accounts.sort_values(
    ascending=False
).head(10)

print("\nTop Traders")
print(top_accounts)

plt.figure(figsize=(10,5))

plt.bar(
    top_accounts.index.astype(str),
    top_accounts.values
)

plt.xticks(rotation=90)

plt.title("Top 10 Traders")

plt.ylabel("Total Closed PnL")

plt.show()

# GRAPH 10 : AVERAGE TRADE SIZE

trade_size = df.groupby(
    'classification'
)['Size USD'].mean()

plt.figure(figsize=(8,5))

plt.bar(
    trade_size.index,
    trade_size.values
)

plt.title("Average Trade Size")

plt.ylabel("USD")

plt.show()

# GRAPH 11 : AVERAGE FEES

fees = df.groupby(
    'classification'
)['Fee'].mean()

plt.figure(figsize=(8,5))

plt.bar(
    fees.index,
    fees.values
)

plt.title("Average Fees")

plt.ylabel("Fee")

plt.show()

# GRAPH 12 : CORRELATION MATRIX

corr = df[
[
'Execution Price',
'Size Tokens',
'Size USD',
'Closed PnL',
'Fee',
'Trade Value'
]
].corr()

plt.figure(figsize=(8,6))

plt.imshow(
    corr,
    cmap='coolwarm'
)

plt.colorbar()

plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=90
)

plt.yticks(
    range(len(corr.columns)),
    corr.columns
)

for i in range(len(corr.columns)):
    for j in range(len(corr.columns)):
        plt.text(
            j,
            i,
            round(corr.iloc[i,j],2),
            ha='center',
            va='center'
        )

plt.title("Correlation Matrix")

plt.show()

# GRAPH 13 : DIRECTION ANALYSIS

direction = df.groupby(
    'Direction'
)['Closed PnL'].mean()

plt.figure(figsize=(8,5))

plt.bar(
    direction.index,
    direction.values
)

plt.title("Average PnL by Direction")

plt.ylabel("Closed PnL")

plt.show()

# GRAPH 14 : BEST COINS DURING FEAR

fear = df[df['classification']=="Fear"]

fear_coin = fear.groupby(
    'Coin'
)['Closed PnL'].mean().sort_values(
    ascending=False
).head(10)

print("\nBest Coins During Fear")
print(fear_coin)


# GRAPH 15 : BEST COINS DURING GREED

greed = df[df['classification']=="Greed"]

greed_coin = greed.groupby(
    'Coin'
)['Closed PnL'].mean().sort_values(
    ascending=False
).head(10)

print("\nBest Coins During Greed")
print(greed_coin)


# T TEST

fear_pnl = df[
df['classification']=="Fear"
]['Closed PnL']

greed_pnl = df[
df['classification']=="Greed"
]['Closed PnL']

t,p = ttest_ind(
    fear_pnl,
    greed_pnl,
    nan_policy='omit'
)

print("\nT-Test")

print("T Statistic :",t)

print("P Value :",p)


# FINAL SUMMARY

summary = df.groupby(
'classification'
).agg({

'Closed PnL':['mean','median','sum'],

'Profit':'mean',

'Size USD':'mean',

'Fee':'mean'

})

print("\nSummary Table")

print(summary)

print("\nAnalysis Completed Successfully!")