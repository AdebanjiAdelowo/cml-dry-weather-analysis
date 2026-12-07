import pandas as pd, numpy as np, sys
R=sys.argv[1]
rd=lambda p: pd.read_csv(f"{R}/{p}",sep=";",parse_dates=["time"],index_col="time")
c=rd("data_metedata/commercial_microwave_link_total_loss/cml_total_loss.csv")
w=rd("data_metedata/meteo_observations/wet_weather_classifier.csv")["value"]
k=rd("performance_evaluation/k_theoretical_averaged.csv")
T=rd("performance_evaluation/temperature.csv")["avg"]
print(c.index.min(),c.index.max(),len(c), c.index.to_series().diff().value_counts().head(3))
print(c.describe()); print("NaN",c.isna().sum().to_dict(), "wet NaN",w.isna().sum(), "wet frac",w.mean())
d=c[w==0].dropna()
print("dry n",len(d), d.describe())
print("dry corr pearson",d.corr().iloc[0,1],"spearman",d.corr("spearman").iloc[0,1])
wt=c[w==1].dropna(); print("wet corr",wt.corr().iloc[0,1])
# monthly
print(c.resample("MS").agg(["median","std","count"]))
# run lengths of dry
r=(w!=w.shift()).cumsum(); g=w.groupby(r).agg(["first","size"]); print(g[g["first"]==0]["size"].describe()*5/60)
# k theor stats
print(k.describe()); print(T.describe())
# jumps
dd=c.diff().abs(); print((dd>3).sum())
print(c[(c.s73<40)|(c.s83<40)|(c.s73>70)|(c.s83>70)].head(20))
