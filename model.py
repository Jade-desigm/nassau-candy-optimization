import pandas as pd, numpy as np, json
from prep import FACT
from prep3 import build
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
SIG=0.1   # lead-time changes smaller than this many days are treated as zero (model noise)
df,neg=build()                       # real lead time = ship date - order date - fixed date shift per Order-ID year
df['lead_time']=df['lead_time'].astype(float)
def keep(s): q1,q3=s.quantile([.25,.75]); i=q3-q1; return s.between(q1-1.5*i,q3+1.5*i)
n0=len(df); df=df[keep(df['lead_time'])&keep(df['Units'])].copy(); removed=n0-len(df)+neg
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
# which inputs drive lead time? (feature importance of the best model, grouped)
imp=pd.Series(models['Random Forest'].feature_importances_,index=X.columns)
grp={'Ship Mode':imp[[c for c in X.columns if c.startswith('Ship Mode_')]].sum(),'Distance':imp['distance'],'Units':imp['Units'],'Sales':imp['Sales'],'Region':imp[[c for c in X.columns if c.startswith('Region_')]].sum(),'Division':imp[[c for c in X.columns if c.startswith('Division_')]].sum(),'Product':imp[[c for c in X.columns if c.startswith('Product Name_')]].sum()}
pd.Series(grp).round(4).rename('importance').to_csv('feature_importance.csv')
corr_dist=float(df[['lead_time','distance']].corr().iloc[0,1])
rate=0.05*df['Sales'].sum()/(df['distance']*df['Units']).sum()   # assumed shipping cost per mile per unit, calibrated to 5% of sales
rows=[]
for f in FACT:
    t=df.copy(); t['distance']=t['dist_'+f]; t['Factory_sim']=f
    Xs=pd.get_dummies(t[cat+num],columns=cat).reindex(columns=X.columns,fill_value=0)
    t['pred_lt']=bm.predict(Xs); t['sim_cost']=t['distance']*t['Units']*rate; t['cur_cost_o']=df['distance']*df['Units']*rate
    rows.append(t[['Product Name','Region','Ship Mode','Factory','Factory_sim','Sales','Units','Gross Profit','distance','pred_lt','sim_cost','cur_cost_o']])
S=pd.concat(rows)
g=S.groupby(['Product Name','Region','Ship Mode','Factory','Factory_sim']).agg(orders=('Sales','size'),lt=('pred_lt','mean'),cost=('sim_cost','sum'),cur_cost=('cur_cost_o','sum'),gp=('Gross Profit','sum'),sales=('Sales','sum')).reset_index()
cur=g[g.Factory==g.Factory_sim][['Product Name','Region','Ship Mode','lt','cost','gp']].rename(columns={'lt':'cur_lt','cost':'cur_c','gp':'cur_gp'})
g=g.merge(cur,on=['Product Name','Region','Ship Mode'],how='left')
g['cur_lt']=g['cur_lt'].fillna(g.groupby(['Product Name','Region','Ship Mode'])['lt'].transform('mean'))
d_lt=(g['cur_lt']-g['lt']); d_lt=d_lt.where(d_lt.abs()>=SIG,0.0)
g['lt_red_pct']=d_lt/g['cur_lt']*100
g['profit_chg_pct']=-(g['cost']-g['cur_cost'])/g['gp']*100
g['score']=0.6*g['lt_red_pct'].clip(-100,100)+0.4*g['profit_chg_pct'].clip(-100,100)
alt=g[g.Factory!=g.Factory_sim].copy()
def risk(r):
    if r.lt_red_pct<0 or r.profit_chg_pct<-3: return 'High'
    if r.profit_chg_pct>=3: return 'Low'
    return 'Medium'
alt['Risk']=alt.apply(risk,axis=1)
ACT={'Low':'Reassign now','Medium':'Pilot on a share of orders and monitor','High':'Do not reassign; keep current factory'}
alt['Action']=alt['Risk'].map(ACT)
rec=alt.sort_values('score',ascending=False).groupby(['Product Name','Region','Ship Mode']).head(1).sort_values('score',ascending=False)
rec.loc[rec.orders<5,['Risk','Action']]=['Insufficient data','Collect more orders before deciding']
rec=rec.rename(columns={'Factory':'Current Factory','Factory_sim':'Recommended Factory','orders':'Orders Affected'})
rec.round(3).to_csv('recommendations.csv',index=False); alt.round(3).to_csv('scenarios.csv',index=False); res.to_csv('model_metrics.csv',index=False)
rel=rec[rec['Orders Affected']>=5]; act=rel[rel.Risk=='Low']
kpi=dict(lead_time_reduction_pct=float((act['lt_red_pct']*act['Orders Affected']).sum()/act['Orders Affected'].sum()) if len(act) else 0.0,
 avg_profit_impact_pct=float((act['profit_chg_pct']*act['Orders Affected']).sum()/act['Orders Affected'].sum()) if len(act) else 0.0,
 profit_stability_pct=float((act['profit_chg_pct']>=0).mean()*100) if len(act) else 0.0,
 confidence=float(max(0,1-mae/df['lead_time'].mean())*100), coverage_pct=float(len(rel)/len(rec)*100),
 best_model=best, rows_removed=int(removed), neg_removed=int(neg), corr_distance=corr_dist, rate=float(rate), actionable_routes=int(len(act)), actionable_orders=int(act['Orders Affected'].sum()), reliable_routes=int(len(rel)), total_routes=int(len(rec)), mean_lead_time=float(df['lead_time'].mean()))
json.dump(kpi,open('kpis.json','w'),indent=1)
if __name__=='__main__':
    print(res); print(json.dumps(kpi,indent=1)); print(pd.Series(grp).round(3)); print(rec['Risk'].value_counts()); print(rec.groupby('Risk')['Orders Affected'].sum())
    print(act.groupby('Recommended Factory')['Orders Affected'].sum()); print(act[['Product Name','Region','Ship Mode','Current Factory','Recommended Factory','Orders Affected','lt_red_pct','profit_chg_pct']].head(8).round(2).to_string())
