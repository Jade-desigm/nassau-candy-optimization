import streamlit as st, pandas as pd, json
st.set_page_config(page_title="Nassau Candy – Factory Optimization", layout="wide")
@st.cache_data
def load():
    s=pd.read_csv('scenarios.csv'); m=pd.read_csv('model_metrics.csv'); return s,m
S,M=load()
S=S.rename(columns={'Factory':'Current Factory','Factory_sim':'Alternative Factory','orders':'Orders'})
def risk(r):
    if r['lt_red_pct']<0 or r['profit_chg_pct']<-3: return 'High'
    if r['profit_chg_pct']>=3: return 'Low'
    return 'Medium'
ACT={'Low':'Reassign now','Medium':'Pilot on a share of orders and monitor','High':'Do not reassign; keep current factory'}
st.title("Nassau Candy Distributor – Factory Reallocation & Shipping Optimization")
st.caption("Lead time = Ship Date − Order Date after removing the fixed date shift in the raw file. Profit impact uses an assumed shipping-cost rate (the data has no shipping cost), so treat it as indicative.")
with st.sidebar:
    st.header("Controls")
    prods=sorted(S['Product Name'].unique()); prod=st.selectbox("Product",["All"]+prods)
    reg=st.selectbox("Region",["All"]+sorted(S['Region'].unique()))
    mode=st.selectbox("Ship mode",["All"]+sorted(S['Ship Mode'].unique()))
    w=st.slider("Priority: Profit  ←→  Speed",0,100,60,help="100 = only lead-time reduction matters; 0 = only profit impact")
    min_orders=st.number_input("Minimum orders for a reliable recommendation",1,50,5)
D=S.copy()
if prod!="All": D=D[D['Product Name']==prod]
if reg!="All": D=D[D['Region']==reg]
if mode!="All": D=D[D['Ship Mode']==mode]
D['Score']=w/100*D['lt_red_pct'].clip(-100,100)+(1-w/100)*D['profit_chg_pct'].clip(-100,100)
D['Risk']=D.apply(risk,axis=1); D['Action']=D['Risk'].map(ACT)
keys=['Product Name','Region','Ship Mode']
best=D.sort_values('Score',ascending=False).groupby(keys).head(1)
best=best.assign(Reliable=best['Orders']>=min_orders)
rel=best[best.Reliable]
imp=rel[rel['Risk']=='Low']   # reliable routes where moving the product saves cost with no lead-time penalty
t1,t2,t3,t4=st.tabs(["Recommendation Dashboard","Factory Optimization Simulator","What-If Analysis","Risk & Impact Panel"])
with t1:
    c=st.columns(4)
    lt=(imp['lt_red_pct']*imp['Orders']).sum()/imp['Orders'].sum() if len(imp) else 0
    pi=(imp['profit_chg_pct']*imp['Orders']).sum()/imp['Orders'].sum() if len(imp) else 0
    c[0].metric("Lead Time Reduction %",f"{lt:.1f}%",f"lead time unchanged on {int(imp['Orders'].sum()):,} orders",delta_color="off")
    c[1].metric("Profit Impact Stability",f"{(imp['profit_chg_pct']>=0).mean()*100 if len(imp) else 0:.0f}%",f"{int((imp['profit_chg_pct']>=0).sum())} of {len(imp)} routes; avg {pi:+.1f}% profit")
    conf=json.load(open('kpis.json'))['confidence']
    c[2].metric("Scenario Confidence Score",f"{conf:.0f}%",f"best model MAE {M['MAE'].min():.2f} days")
    c[3].metric("Recommendation Coverage",f"{len(rel)/max(len(best),1)*100:.0f}%",f"{len(rel)} of {len(best)} combinations")
    st.info("Lead time is set by the ship mode, not by which factory ships the order. Moving a product leaves lead time unchanged, so the gain from reassignment is lower shipping distance and cost.")
    st.subheader("Top recommendations")
    cols=['Product Name','Region','Ship Mode','Current Factory','Alternative Factory','Orders','lt_red_pct','profit_chg_pct','Score','Risk','Action']
    top=imp.sort_values('Score',ascending=False)[cols].rename(columns={'lt_red_pct':'Lead time cut %','profit_chg_pct':'Profit change %','Alternative Factory':'To Factory','Current Factory':'From Factory'}).round(1)
    st.dataframe(top.head(15),width='stretch',hide_index=True)
    st.download_button("Download all recommendations (CSV)",top.to_csv(index=False),"recommendations.csv")
    st.subheader("Model comparison"); st.dataframe(M,hide_index=True)
    try:
        FI=pd.read_csv("feature_importance.csv",index_col=0)["importance"].sort_values(ascending=False); st.subheader("What drives lead time? (Random Forest importance)"); st.bar_chart(FI)
    except Exception: pass
with t2:
    st.subheader("Simulate moving a product to another factory")
    p=st.selectbox("Product to simulate",prods,key='sp')
    sub=S[S['Product Name']==p].copy()
    sub=sub.groupby('Alternative Factory').agg(Orders=('Orders','sum'),est_lt=('lt','mean'),cur_lt=('cur_lt','mean'),cost=('cost','sum'),cur_cost=('cur_cost','sum'),gp=('gp','sum')).reset_index()
    sub['Lead time reduction %']=((sub['cur_lt']-sub['est_lt'])/sub['cur_lt']*100).round(1)
    sub['Profit change %']=(-(sub['cost']-sub['cur_cost'])/sub['gp']*100).round(1)
    sub[['est_lt','cur_lt']]=sub[['est_lt','cur_lt']].round(2)
    st.write(f"Current factory: **{S[S['Product Name']==p]['Current Factory'].iloc[0]}**")
    st.dataframe(sub.rename(columns={'est_lt':'Est. lead time (days)','cur_lt':'Current lead time (days)'})[['Alternative Factory','Orders','Current lead time (days)','Est. lead time (days)','Lead time reduction %','Profit change %']],hide_index=True,width='stretch')
    st.bar_chart(sub.set_index('Alternative Factory')[['Lead time reduction %','Profit change %']])
with t3:
    st.subheader("Current vs recommended factory (your selected filters)")
    if len(imp):
        a=imp.groupby('Alternative Factory').agg(Orders=('Orders','sum'),Combinations=('Score','size'),AvgLT=('lt_red_pct','mean'),AvgProfit=('profit_chg_pct','mean')).round(1).reset_index()
        st.dataframe(a.rename(columns={'Alternative Factory':'Recommended Factory','AvgLT':'Avg lead time reduction %','AvgProfit':'Avg profit change %'}),hide_index=True,width='stretch')
        st.write("Move the speed-vs-profit slider in the sidebar to see how the recommended factory changes.")
    else: st.info("No combination meets the minimum order count for these filters.")
with t4:
    st.subheader("Risk classification of recommendations")
    r=best.assign(Risk=best.apply(lambda x: risk(x) if x['Reliable'] else 'Insufficient data',axis=1))
    cnt=r.groupby('Risk').agg(Combinations=('Score','size'),Orders=('Orders','sum')).reset_index()
    cnt['Share of combinations %']=(cnt['Combinations']/cnt['Combinations'].sum()*100).round(1)
    cnt['Action']=cnt['Risk'].map({**ACT,'Insufficient data':'Collect more orders before deciding'})
    st.dataframe(cnt,hide_index=True,width='stretch'); st.bar_chart(cnt.set_index('Risk')['Combinations'])
    st.caption("High: profit falls >10% or lead time worsens. Medium: profit falls 3–10% or lead time gain <10%. Low: profit gain of 3% or more with no lead-time penalty. Medium: change under 3%. High: profit loss over 3% or slower lead time.")
