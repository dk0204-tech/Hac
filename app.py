import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.express as px
import plotly.graph_objects as go
import time


st.set_page_config(
    page_title="Hospital Resource Command Center",
    page_icon=None,
    layout="wide"
)


st.markdown("""
<style>

/* Animated gradient background */
.stApp {
    background: linear-gradient(-45deg,#1e3c72,#2a5298,#0f2027,#203a43);
    background-size: 400% 400%;
    animation: gradient 12s ease infinite;
    color:white;
}
@keyframes gradient {
    0%{background-position:0% 50%;}
    50%{background-position:100% 50%;}
    100%{background-position:0% 50%;}
}

/* Particle grid motion */
.stApp::before{
content:"";
position:fixed;
width:200%;
height:200%;
background-image: radial-gradient(circle,rgba(255,255,255,0.05) 1px, transparent 1px);
background-size:50px 50px;
animation:move 40s linear infinite;
z-index:-1;
}
@keyframes move{
from{transform:translate(0,0);}
to{transform:translate(-200px,-200px);}
}

/* Glass cards */
.glass {
    background: rgba(255,255,255,0.1);
    backdrop-filter: blur(10px);
    border-radius:20px;
    padding:20px;
    transition:0.3s;
}
.glass:hover { transform: translateY(-6px); }

/* Glow */
.glow {
    animation: glow 3s infinite alternate;
}
@keyframes glow {
    from {box-shadow: 0 0 5px #00c6ff;}
    to {box-shadow: 0 0 25px #00c6ff;}
}

/* Neon title */
@keyframes glowText {
from {filter: drop-shadow(0 0 5px cyan);}
to {filter: drop-shadow(0 0 20px cyan);}
}

/* Button */
.stButton>button {
    background: linear-gradient(90deg,#00c6ff,#0072ff);
    color:white;
    border:none;
    border-radius:25px;
    font-weight:600;
}

/* Pulse alert */
@keyframes pulse {
0% {opacity:1;}
50% {opacity:0.4;}
100% {opacity:1;}
}

</style>
""", unsafe_allow_html=True)

st.image(
    "https://images.unsplash.com/photo-1538108149393-fbbd81895907?q=80&w=2070",
    use_container_width=True
)

st.markdown("""
<h1 style='text-align:center;
font-size:48px;
background: linear-gradient(90deg,#00c6ff,#ffffff,#00c6ff);
-webkit-background-clip: text;
-webkit-text-fill-color: transparent;
animation: glowText 3s infinite alternate;'>
Hospital Resource Command Center
</h1>
""", unsafe_allow_html=True)

st.caption("Predict shortages, prevent overload, and optimize healthcare capacity")

# ==============================
# SIDEBAR
# ==============================
st.sidebar.title("Scenario Simulator")

bed = st.sidebar.slider("Bed Occupancy (%)",0,100,70)
icu = st.sidebar.slider("ICU Occupancy (%)",0,100,60)
vent = st.sidebar.slider("Ventilator Utilization (%)",0,100,50)
em = st.sidebar.slider("Emergency Demand Index",0,100,40)

# ==============================
# DATA
# ==============================
@st.cache_data
def load():
    d = pd.read_csv("hospital_resource_shortage_dataset_1000_rows_cleaned.csv")
    d['Date']=pd.to_datetime(d['Date'])
    return d

data = load()

# ==============================
# LIVE HSI
# ==============================
hsi = 0.35*bed + 0.25*icu + 0.20*vent + 0.20*em

# ==============================
# KPI ROW
# ==============================
c1,c2,c3,c4 = st.columns(4)

for col,label,val in zip(
    [c1,c2,c3,c4],
    ["Bed Occupancy","ICU Occupancy","Ventilator Usage","Hospital Stress Index"],
    [f"{bed}%",f"{icu}%",f"{vent}%",f"{hsi:.1f}"]
):
    with col:
        st.markdown("<div class='glass glow'>",unsafe_allow_html=True)
        st.metric(label,val)
        st.markdown("</div>",unsafe_allow_html=True)

# ==============================
# GAUGE
# ==============================
gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=hsi,
    title={'text':"Hospital Stress Index"},
    gauge={
        'axis':{'range':[0,100]},
        'bar':{'color':"cyan"},
        'steps':[
            {'range':[0,50],'color':'green'},
            {'range':[50,70],'color':'yellow'},
            {'range':[70,85],'color':'orange'},
            {'range':[85,100],'color':'red'}
        ]
    }
))
st.plotly_chart(gauge,use_container_width=True)

# ==============================
# ALERT
# ==============================
if hsi>80:
    st.markdown("<div style='animation:pulse 1.5s infinite;color:red;font-weight:700;'>CRITICAL SHORTAGE RISK</div>",unsafe_allow_html=True)
elif hsi>60:
    st.markdown("<div style='animation:pulse 1.5s infinite;color:orange;font-weight:700;'>HIGH STRESS LEVEL</div>",unsafe_allow_html=True)
else:
    st.success("System operating within normal limits")

# ==============================
# TABS
# ==============================
tab1,tab2,tab3 = st.tabs(["Trends","Forecast","Model Explanation"])

with tab1:
    fig = px.line(data,x='Date',
                  y=['Bed_Occupancy_Rate','ICU_Occupancy_Rate','Ventilator_Utilization_Rate'])
    st.plotly_chart(fig,use_container_width=True)

with tab2:
    if st.button("Run Forecast"):
        with st.spinner("Processing predictive model..."):
            progress = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress.progress(i+1)

            data['Emergency_Pressure']=data['Emergency_Admissions']/data['Emergency_Admissions'].max()*100
            data['HSI']=0.35*data['Bed_Occupancy_Rate']+0.25*data['ICU_Occupancy_Rate']+0.20*data['Ventilator_Utilization_Rate']+0.20*data['Emergency_Pressure']
            df=data[['Date','HSI']].rename(columns={'Date':'ds','HSI':'y'})
            m=Prophet()
            m.fit(df)
            fut=m.make_future_dataframe(30)
            fc=m.predict(fut)
            fig2=px.line(fc,x='ds',y='yhat')
            st.plotly_chart(fig2,use_container_width=True)

with tab3:
    text="The system combines occupancy, ICU demand, ventilator usage, and emergency pressure to compute operational stress. Temporal forecasting anticipates capacity peaks to enable proactive decision-making."
    placeholder=st.empty()
    typed=""
    for char in text:
        typed+=char
        placeholder.markdown(typed)
        time.sleep(0.02)

# ==============================
# AREA
# ==============================
fig3=px.area(data,x='Date',
             y=['Bed_Occupancy_Rate','ICU_Occupancy_Rate','Ventilator_Utilization_Rate'])
st.plotly_chart(fig3,use_container_width=True)

# ==============================
# FOOTER
# ==============================
st.markdown("---")
st.caption("Hospital Resource Command Center • Predictive Analytics Prototype")