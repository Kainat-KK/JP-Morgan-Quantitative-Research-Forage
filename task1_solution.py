import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

df=pd.read_csv("Nat_Gas.csv")
df["Dates"]=pd.to_datetime(df["Dates"])
df["Month"]=df["Dates"].dt.month
df["t"]=np.arange(len(df))

X=df[["t"]]
trend=LinearRegression().fit(X,df["Prices"])
df["trend"]=trend.predict(X)
season=df.groupby("Month").apply(lambda g:(g["Prices"]-g["trend"]).mean()).to_dict()

def estimate_price(date_str):
    d=pd.to_datetime(date_str)
    t=((d.year-df["Dates"].dt.year.iloc[0])*12+(d.month-df["Dates"].dt.month.iloc[0]))
    base=trend.predict([[t]])[0]
    return round(base+season[d.month],2)

print(estimate_price("2025-06-15"))

plt.figure(figsize=(10,5))
plt.plot(df["Dates"],df["Prices"],marker="o",label="Actual")
future=pd.date_range(df["Dates"].max()+pd.offsets.MonthEnd(),periods=12,freq="M")
pred=[estimate_price(str(x.date())) for x in future]
plt.plot(future,pred,marker="x",label="Forecast")
plt.legend();plt.grid();plt.tight_layout()
plt.savefig("forecast.png")
plt.show()

