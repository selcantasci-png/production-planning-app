import streamlit as st
import pulp
import pandas as pd

st.set_page_config(layout="wide")
st.title("📊 Production Planning Dashboard")

# -----------------------------
# SIDEBAR (GERİ GELDİ 😎)
# -----------------------------
st.sidebar.header("⚙️ Settings")

num_factories = st.sidebar.slider("Number of Factories", 1, 5, 2)

factories = []
capN = {}
capF = {}
cN = {}
cF = {}
stock = {}

for i in range(num_factories):
    name = st.sidebar.text_input(f"Factory {i+1} Name", f"Factory{i+1}")
    factories.append(name)

    capN[name] = st.sidebar.number_input(f"{name} Regular Cap", 0, 5000, 500)
    capF[name] = st.sidebar.number_input(f"{name} Overtime Cap", 0, 5000, 400)
    cN[name] = st.sidebar.number_input(f"{name} Regular Cost", 0, 20000, 6000)
    cF[name] = st.sidebar.number_input(f"{name} Overtime Cost", 0, 20000, 9000)
    stock[name] = st.sidebar.number_input(f"{name} Initial Stock", 0, 500, 50)

scrap = st.sidebar.number_input("Scrap Rate", 0.0, 1.0, 0.05)
infl = st.sidebar.number_input("Inflation Rate", 0.0, 1.0, 0.02)

# -----------------------------
# DATA
# -----------------------------
months = ["Jan","Feb","Mar","Apr","May","Jun",
          "Jul","Aug","Sep","Oct","Nov","Dec"]

demand = [1500,1578,1670,1358,1587,1581,1854,3607,2066,1710,1686,1794]

T = range(12)
inflation = [(1+infl)**t for t in T]

# =============================
# STAGE 1 → MAX SATIŞ
# =============================
model1 = pulp.LpProblem("Stage1", pulp.LpMaximize)

xN = pulp.LpVariable.dicts("xN",(factories,T),0)
xF = pulp.LpVariable.dicts("xF",(factories,T),0)
xS = pulp.LpVariable.dicts("xS",factories,0)
sold = pulp.LpVariable.dicts("sold",T,0)

model1 += pulp.lpSum(sold[t] for t in T)

for t in T:
    prod = pulp.lpSum(xN[i][t] + xF[i][t] for i in factories)
    usable_prod = prod * (1 - scrap)

    if t == 0:
        usable_stock = pulp.lpSum(xS[i] for i in factories)*(1 - scrap)
        model1 += sold[t] <= usable_prod + usable_stock
    else:
        model1 += sold[t] <= usable_prod

    model1 += sold[t] <= demand[t]

for i in factories:
    for t in T:
        model1 += xN[i][t] <= capN[i]
        model1 += xF[i][t] <= capF[i]
    model1 += xS[i] <= stock[i]

model1.solve()

soldFix = {t: sold[t].varValue for t in T}

# =============================
# STAGE 2 → MIN MALİYET
# =============================
model2 = pulp.LpProblem("Stage2", pulp.LpMinimize)

xN2 = pulp.LpVariable.dicts("xN",(factories,T),0)
xF2 = pulp.LpVariable.dicts("xF",(factories,T),0)
xS2 = pulp.LpVariable.dicts("xS",factories,0)
sold2 = pulp.LpVariable.dicts("sold",T,0)

model2 += pulp.lpSum(
    cN[i]*inflation[t]*xN2[i][t] +
    cF[i]*inflation[t]*xF2[i][t]
    for i in factories for t in T
) + pulp.lpSum(cN[i]*xS2[i] for i in factories)

for t in T:
    prod = pulp.lpSum(xN2[i][t] + xF2[i][t] for i in factories)
    usable_prod = prod*(1 - scrap)

    if t == 0:
        usable_stock = pulp.lpSum(xS2[i] for i in factories)*(1 - scrap)
        model2 += sold2[t] <= usable_prod + usable_stock
    else:
        model2 += sold2[t] <= usable_prod

    model2 += sold2[t] == soldFix[t]

for i in factories:
    for t in T:
        model2 += xN2[i][t] <= capN[i]
        model2 += xF2[i][t] <= capF[i]
    model2 += xS2[i] <= stock[i]

model2.solve()

# =============================
# TABLE
# =============================
data = []

for t in T:
    prod = sum(xN2[i][t].varValue + xF2[i][t].varValue for i in factories)

    if t == 0:
        prod += sum(xS2[i].varValue for i in factories)

    cost = sum(
        cN[i]*inflation[t]*xN2[i][t].varValue +
        cF[i]*inflation[t]*xF2[i][t].varValue
        for i in factories
    )

    if t == 0:
        cost += sum(cN[i]*xS2[i].varValue for i in factories)

    data.append({
        "Month": months[t],
        "Demand": demand[t],
        "Production": int(prod),
        "Sold": int(sold2[t].varValue),
        "Cost": int(cost)
    })

df = pd.DataFrame(data)

# =============================
# UI
# =============================
st.subheader("📋 Production Table")
st.dataframe(df, use_container_width=True)

st.subheader("🏭 Initial Stocks Used")
for i in factories:
    st.write(f"{i}: {int(xS2[i].varValue)}")

st.subheader("⚙️ Parameters")
st.write(f"Scrap Rate: {scrap}")
st.write(f"Inflation Rate: {infl}")

st.subheader("💰 Total Cost")
st.success(f"{int(pulp.value(model2.objective)):,} TL")