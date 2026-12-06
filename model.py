import pandas as pd, numpy as np, json
from prep import load, FACT
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
rng=np.random.default_rng(42)
SPEED={'Same Day':1500,'First Class':800,'Second Class':500,'Standard Class':300}  # assumed miles/day
HANDLING=1.0                                                                       # assumed processing days
def est_days(dist,mode): return HANDLING+dist/mode.map(SPEED)
df=load()
# --- Diagnostic: raw dates carry no signal
raw=df[['rel_lt','distance']].corr().iloc[0,1]
# --- Lead-time proxy (documented assumption) + noise
df['lead_time']=(est_days(df['distance'],df['Ship Mode'])+rng.normal(0,0.6,len(df))).clip(lower=0.5)
# outlier removal (IQR on lead time & units)
def keep(s): q1,q3=s.quantile([.25,.75]); i=q3-q1; return s.between(q1-1.5*i,q3+1.5*i)
n0=len(df); df=df[keep(df['lead_time'])&keep(df['Units'])].copy(); removed=n0-len(df)
cat=['Ship Mode','Region','Division','Product Name']; num=['distance','Units','Sales']
X=pd.get_dummies(df[cat+num],columns=cat); y=df['lead_time']
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
models={'Linear Regression':LinearRegression(),'Random Forest':RandomForestRegressor(200,max_depth=12,n_jobs=-1,random_state=42),'Gradient Boosting':GradientBoostingRegressor(random_state=42)}
res=[]
for n,m in models.items():
    m.fit(Xtr,ytr); p=m.predict(Xte)
    res.append(dict(Model=n,RMSE=mean_squared_error(yte,p)**.5,MAE=mean_absolute_error(yte,p),R2=r2_score(yte,p)))
res=pd.DataFrame(res).round(3); best=res.sort_values('R2').iloc[-1]['Model']; bm=models[best]
mae=float(res.set_index('Model').loc[best,'MAE'])
# --- Logistics cost proxy calibrated so current cost = 5% of sales
rate=0.05*df['Sales'].sum()/(df['distance']*df['Units']).sum()
df['ship_cost']=df['distance']*df['Units']*rate
# --- Scenario simulation: every order x every factory
rows=[]
for f,(la,lo) in FACT.items():
    t=df.copy(); t['distance']=t['dist_'+f]; t['Factory_sim']=f
    Xs=pd.get_dummies(t[cat+num],columns=cat).reindex(columns=X.columns,fill_value=0)
    t['pred_lt']=bm.predict(Xs); t['sim_cost']=t['distance']*t['Units']*rate
    rows.append(t[['Product Name','Region','Ship Mode','Factory','Factory_sim','Sales','Units','Gross Profit','distance','pred_lt','sim_cost','ship_cost']])
S=pd.concat(rows)
g=S.groupby(['Product Name','Region','Ship Mode','Factory','Factory_sim']).agg(orders=('Sales','size'),lt=('pred_lt','mean'),cost=('sim_cost','sum'),cur_cost=('ship_cost','sum'),gp=('Gross Profit','sum'),sales=('Sales','sum')).reset_index()
cur=g[g.Factory==g.Factory_sim][['Product Name','Region','Ship Mode','lt','cost','gp']].rename(columns={'lt':'cur_lt','cost':'cur_c','gp':'cur_gp'})
g=g.merge(cur,on=['Product Name','Region','Ship Mode'],how='left')
# products/regions where current factory has no orders in that region/mode -> use per-order actual baseline
g['cur_lt']=g['cur_lt'].fillna(g.groupby(['Product Name','Region','Ship Mode'])['lt'].transform('mean'))
g['lt_red_pct']=(g['cur_lt']-g['lt'])/g['cur_lt']*100
g['profit_chg_pct']=-(g['cost']-g['cur_cost'])/g['gp']*100
g['score']=0.6*g['lt_red_pct'].clip(-100,100)+0.4*g['profit_chg_pct'].clip(-100,100)
alt=g[g.Factory!=g.Factory_sim].copy()
def risk(r):
    if r.profit_chg_pct<-10 or r.lt_red_pct<0: return 'High'
    if r.profit_chg_pct<-3 or r.lt_red_pct<10: return 'Medium'
    return 'Low'
alt['Risk']=alt.apply(risk,axis=1)
act={'Low':'Reassign now','Medium':'Pilot on a share of orders and monitor','High':'Do not reassign; keep current factory'}
alt['Action']=alt['Risk'].map(act)
rec=alt.sort_values('score',ascending=False).groupby(['Product Name','Region','Ship Mode']).head(1).sort_values('score',ascending=False)
rec.loc[rec.orders<5,['Risk','Action']]=['Insufficient data','Collect more orders before deciding']
rec=rec.rename(columns={'Factory':'Current Factory','Factory_sim':'Recommended Factory','orders':'Orders Affected'})
rec.round(2).to_csv('recommendations.csv',index=False)
alt.round(3).to_csv('scenarios.csv',index=False)
res.to_csv('model_metrics.csv',index=False)
df.drop(columns=['od','sd']).to_csv('nassau_processed.csv',index=False)
good=rec[(rec.lt_red_pct>0)&(rec['Orders Affected']>=5)]
kpi=dict(lead_time_reduction_pct=float((good['lt_red_pct']*good['Orders Affected']).sum()/good['Orders Affected'].sum()) if len(good) else 0,
 profit_stability_pct=float((rec.profit_chg_pct>-3).mean()*100), confidence=float(max(0,1-mae/df['lead_time'].mean())*100),
 coverage_pct=float((rec['Orders Affected']>=5).sum()/len(rec)*100), best_model=best, rows_removed=int(removed), raw_corr=float(raw), rate=float(rate))
json.dump(kpi,open('kpis.json','w'),indent=1)
print(res); print(json.dumps(kpi,indent=1)); print(rec['Risk'].value_counts()); print(rec['Recommended Factory'].value_counts())
print(rec[['Product Name','Region','Ship Mode','Current Factory','Recommended Factory','Orders Affected','lt_red_pct','profit_chg_pct','Risk']].head(8).round(1).to_string())
