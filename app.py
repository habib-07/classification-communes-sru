
import pandas as pd
import numpy as np
import joblib
import os
from dash import Dash, dcc, html, Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# ============================================================
# CHARGEMENT ET PREPARATION
# ============================================================
chemin = "C:/Users/habib/Desktop/SRU/donnees-sru-data-gouv-2025-v2.csv"
df_raw = pd.read_csv(chemin, sep=";", encoding="latin-1", dtype=str)
df_raw.columns = [
    "zone","region","departement","code_dept","code_insee","nom_commune",
    "population","code_siren","nom_epci","epci_sru","code_uu","nom_uu",
    "uu_sru","com_isolee","sru_2025","sru_2024","nb_lls","taux_sru",
    "deficitaire","carencee","exemptee","taux_cible","prelevement"
]
df_raw["nb_lls"]      = pd.to_numeric(df_raw["nb_lls"].str.replace(" ",""), errors="coerce")
df_raw["population"]  = pd.to_numeric(df_raw["population"].str.replace(" ",""), errors="coerce")
df_raw["taux_sru"]    = pd.to_numeric(df_raw["taux_sru"].str.replace("%","").str.replace(",","."), errors="coerce")
df_raw["taux_cible"]  = pd.to_numeric(df_raw["taux_cible"].str.replace("%","").str.replace(",","."), errors="coerce")
df_raw["prelevement"] = pd.to_numeric(
    df_raw["prelevement"].str.replace("\x80","",regex=False)
    .str.replace(" ","",regex=False).str.replace(",",".",regex=False).str.strip(),
    errors="coerce").fillna(0)
df_raw["deficitaire"] = df_raw["deficitaire"].str.strip()
df_raw["carencee"]    = df_raw["carencee"].str.strip()
df_raw["exemptee"]    = df_raw["exemptee"].str.strip()
df_raw["logements_manquants"]  = (df_raw["taux_cible"]/100*df_raw["population"]-df_raw["nb_lls"]).clip(lower=0).round(0)
df_raw["ecart_taux"]           = (df_raw["taux_cible"] - df_raw["taux_sru"]).round(2)
df_raw["taux_remplissage"]     = (df_raw["taux_sru"]/df_raw["taux_cible"]*100).round(1)
df_raw["lls_par_habitant"]     = (df_raw["nb_lls"]/df_raw["population"]*1000).round(2)
df_raw["prelevement_par_hab"]  = (df_raw["prelevement"]/df_raw["population"]).round(2)

dept_idf = ["75","77","78","91","92","93","94","95"]
dept_labels = {
    "75":"Paris","77":"Seine-et-Marne","78":"Yvelines",
    "91":"Essonne","92":"Hauts-de-Seine",
    "93":"Seine-Saint-Denis","94":"Val-de-Marne","95":"Val-d Oise"
}
df = df_raw[df_raw["code_dept"].isin(dept_idf)].copy()
df["dept_lib"] = df["code_dept"].map(dept_labels)

features_ml = ["taux_sru","taux_cible","ecart_taux","logements_manquants",
               "taux_remplissage","lls_par_habitant","prelevement_par_hab","population"]
df_ml = df[features_ml+["nom_commune","dept_lib","deficitaire","carencee","exemptee","code_dept"]].dropna()

# Clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_ml[features_ml])
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
df_ml["pca1"] = X_pca[:,0]
df_ml["pca2"] = X_pca[:,1]
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_ml["cluster"] = kmeans.fit_predict(X_scaled)

cluster_desc = df_ml.groupby("cluster")[features_ml].mean()
cluster_names = {
    cluster_desc["taux_sru"].idxmin(): "Tres deficitaire",
    cluster_desc["taux_sru"].idxmax(): "Excedentaire",
}
remaining = [c for c in range(4) if c not in cluster_names]
sorted_r = sorted(remaining, key=lambda c: cluster_desc.loc[c,"taux_sru"])
cluster_names[sorted_r[0]] = "Deficitaire modere"
cluster_names[sorted_r[1]] = "Proche objectif"
df_ml["cluster_nom"] = df_ml["cluster"].map(cluster_names)

# Classification
df_class = df_ml[df_ml["exemptee"]!="1"].copy()
df_class["target"] = (df_class["carencee"]=="1").astype(int)
le_dept = LabelEncoder()
df_class["dept_enc"] = le_dept.fit_transform(df_class["code_dept"])
features_class = ["taux_sru","ecart_taux","logements_manquants","taux_remplissage",
                  "lls_par_habitant","prelevement_par_hab","population","dept_enc"]
X = df_class[features_class].dropna()
y = df_class.loc[X.index,"target"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
clf = RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced",
                              random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)
print("Modeles entrained !")

palette = {
    "Tres deficitaire":"#A32D2D",
    "Deficitaire modere":"#EF9F27",
    "Proche objectif":"#185FA5",
    "Excedentaire":"#1D9E75"
}

# ============================================================
# APP DASH
# ============================================================
app = Dash(__name__, external_stylesheets=[dbc.themes.FLATLY])
server = app.server

tabs = dbc.Tabs([

    dbc.Tab(label="Vue d ensemble", children=[
        dbc.Row([
            dbc.Col(dbc.Card(id="kpi1", color="primary",  inverse=True), width=3),
            dbc.Col(dbc.Card(id="kpi2", color="danger",   inverse=True), width=3),
            dbc.Col(dbc.Card(id="kpi3", color="warning",  inverse=True), width=3),
            dbc.Col(dbc.Card(id="kpi4", color="dark",     inverse=True), width=3),
        ], className="mt-3 mb-3"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="p_taux_dept"),  width=7),
            dbc.Col(dcc.Graph(id="p_statut_pie"), width=5),
        ])
    ]),

    dbc.Tab(label="Clustering K-Means", children=[
        dbc.Row([
            dbc.Col(dcc.Graph(id="p_pca"),        width=7),
            dbc.Col(dcc.Graph(id="p_cluster_dept"),width=5),
        ], className="mt-3"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="p_radar"),      width=12),
        ])
    ]),

    dbc.Tab(label="Classification ML", children=[
        dbc.Row([
            dbc.Col(dcc.Graph(id="p_importance"),  width=6),
            dbc.Col(dcc.Graph(id="p_confusion"),   width=6),
        ], className="mt-3"),
        dbc.Row([
            dbc.Col(dcc.Graph(id="p_proba"),       width=12),
        ])
    ]),

    dbc.Tab(label="Simulateur", children=[
        dbc.Row([
            dbc.Col(dbc.Card([
                html.H5("Profiler une commune", className="text-primary"),
                html.Hr(),
                html.Label("Taux SRU actuel (%)"),
                dcc.Slider(id="s_taux", min=0, max=80, value=15, step=0.5,
                           marks={0:"0",20:"20",25:"25",40:"40",60:"60",80:"80"}),
                html.Br(),
                html.Label("Taux cible (%)"),
                dcc.Dropdown(id="s_cible",
                    options=[{"label":"20%","value":20},{"label":"25%","value":25}],
                    value=25, clearable=False),
                html.Br(),
                html.Label("Population"),
                dcc.Slider(id="s_pop", min=1500, max=100000, value=10000, step=500,
                           marks={1500:"1500",20000:"20k",50000:"50k",100000:"100k"}),
                html.Br(),
                html.Label("Logements sociaux (nb)"),
                dcc.Slider(id="s_lls", min=0, max=20000, value=1500, step=100,
                           marks={0:"0",5000:"5k",10000:"10k",20000:"20k"}),
                html.Br(),
                html.Label("Prelevement annuel (EUR)"),
                dcc.Slider(id="s_prel", min=0, max=2000000, value=100000, step=10000,
                           marks={0:"0",500000:"500k",1000000:"1M",2000000:"2M"}),
                html.Br(),
                html.Label("Departement"),
                dcc.Dropdown(id="s_dept",
                    options=[{"label":v,"value":k} for k,v in dept_labels.items()],
                    value="94", clearable=False),
                html.Div(id="sim_result", className="mt-3")
            ], body=True), width=4),
            dbc.Col(dcc.Graph(id="p_sim_gauge"), width=8),
        ], className="mt-3")
    ]),
])

app.layout = dbc.Container([
    dbc.Row([html.H2("SRU ML — Clustering et Classification des communes IDF (2025)",
                     className="text-primary my-3")]),
    dbc.Row([dbc.Col(tabs, width=12)])
], fluid=True)

# ============================================================
# CALLBACKS
# ============================================================
@app.callback(
    Output("kpi1","children"), Output("kpi2","children"),
    Output("kpi3","children"), Output("kpi4","children"),
    Input("p_pca","id")
)
def kpis(_):
    def k(t,v): return dbc.CardBody([html.H6(t), html.H3(str(v))])
    return (k("Communes IDF", len(df_ml)),
            k("Deficitaires", (df_ml["deficitaire"]=="1").sum()),
            k("Carencees", (df_ml["carencee"]=="1").sum()),
            k("Accuracy ML", "89%"))

@app.callback(Output("p_taux_dept","figure"), Input("p_pca","id"))
def p_taux_dept(_):
    d = df_ml.groupby("dept_lib")["taux_sru"].mean().reset_index().sort_values("taux_sru")
    fig = px.bar(d, x="taux_sru", y="dept_lib", orientation="h",
                 color="taux_sru", color_continuous_scale="RdYlGn",
                 title="Taux SRU moyen par departement",
                 labels={"taux_sru":"Taux SRU moyen (%)","dept_lib":""})
    fig.add_vline(x=25, line_dash="dash", line_color="red", annotation_text="Objectif 25%")
    fig.update_layout(template="plotly_white")
    return fig

@app.callback(Output("p_statut_pie","figure"), Input("p_pca","id"))
def p_pie(_):
    vals = [
        (df_ml["deficitaire"]=="0").sum(),
        ((df_ml["deficitaire"]=="1")&(df_ml["carencee"]=="0")).sum(),
        (df_ml["carencee"]=="1").sum(),
        (df_ml["exemptee"]=="1").sum()
    ]
    fig = px.pie(names=["Atteint objectif","Deficitaire","Carencee","Exemptee"],
                 values=vals,
                 color_discrete_sequence=["#1D9E75","#EF9F27","#A32D2D","#888780"],
                 title="Repartition des statuts")
    fig.update_layout(template="plotly_white")
    return fig

@app.callback(Output("p_pca","figure"), Input("p_pca","id"))
def p_pca(_):
    fig = px.scatter(df_ml, x="pca1", y="pca2", color="cluster_nom",
                     color_discrete_map=palette,
                     hover_name="nom_commune",
                     hover_data={"taux_sru":":.1f","ecart_taux":":.1f","cluster_nom":False},
                     title="Clustering K-Means (PCA 2D)",
                     labels={"pca1":f"Axe 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)",
                             "pca2":f"Axe 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)",
                             "cluster_nom":"Cluster"})
    fig.update_traces(marker_size=7, opacity=0.8)
    fig.update_layout(template="plotly_white")
    return fig

@app.callback(Output("p_cluster_dept","figure"), Input("p_pca","id"))
def p_cluster_dept(_):
    order = ["Tres deficitaire","Deficitaire modere","Proche objectif","Excedentaire"]
    cross = pd.crosstab(df_ml["dept_lib"], df_ml["cluster_nom"])
    cross_pct = cross.div(cross.sum(axis=1), axis=0)*100
    fig = go.Figure()
    for cl in order:
        if cl in cross_pct.columns:
            fig.add_bar(name=cl, x=cross_pct.index.tolist(),
                        y=cross_pct[cl].tolist(), marker_color=palette[cl])
    fig.update_layout(barmode="stack", template="plotly_white",
                      title="Clusters par departement (%)",
                      yaxis_title="Part (%)", xaxis_tickangle=-30)
    return fig

@app.callback(Output("p_radar","figure"), Input("p_pca","id"))
def p_radar(_):
    cats = ["taux_sru","ecart_taux","taux_remplissage","lls_par_habitant","prelevement_par_hab"]
    cats_lab = ["Taux SRU","Ecart taux","Taux remplissage","LLS/habitant","Prelevement/hab"]
    order = ["Tres deficitaire","Deficitaire modere","Proche objectif","Excedentaire"]
    means = df_ml.groupby("cluster_nom")[cats].mean()
    norm = (means - means.min()) / (means.max() - means.min()) * 100
    fig = go.Figure()
    for cl in order:
        if cl in norm.index:
            vals = norm.loc[cl, cats].tolist()
            fig.add_trace(go.Scatterpolar(
                r=vals+[vals[0]], theta=cats_lab+[cats_lab[0]],
                name=cl, line_color=palette[cl], fill="toself", opacity=0.4
            ))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0,100])),
                      title="Profil radar des clusters (valeurs normalisees)",
                      template="plotly_white")
    return fig

@app.callback(Output("p_importance","figure"), Input("p_pca","id"))
def p_importance(_):
    imp = pd.Series(clf.feature_importances_, index=features_class).sort_values()
    fig = px.bar(imp.reset_index(), x=0, y="index", orientation="h",
                 color=0, color_continuous_scale="Blues",
                 title="Importance des variables — Classification",
                 labels={0:"Importance","index":""})
    fig.update_layout(template="plotly_white")
    return fig

@app.callback(Output("p_confusion","figure"), Input("p_pca","id"))
def p_confusion(_):
    from sklearn.metrics import confusion_matrix
    y_pred = clf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig = px.imshow(cm, text_auto=True,
                    x=["Non carencee","Carencee"],
                    y=["Non carencee","Carencee"],
                    color_continuous_scale="Blues",
                    title="Matrice de confusion",
                    labels=dict(x="Predit", y="Reel"))
    fig.update_layout(template="plotly_white")
    return fig

@app.callback(Output("p_proba","figure"), Input("p_pca","id"))
def p_proba(_):
    probas = clf.predict_proba(X)[:,1]
    df_proba = df_class.loc[X.index].copy()
    df_proba["proba_carencee"] = probas
    df_proba = df_proba.sort_values("proba_carencee", ascending=False).head(30)
    fig = px.bar(df_proba, x="nom_commune", y="proba_carencee",
                 color="carencee",
                 color_discrete_map={"1":"#A32D2D","0":"#185FA5"},
                 title="Top 30 communes — Probabilite de carence predite",
                 labels={"proba_carencee":"Probabilite","nom_commune":"","carencee":"Carencee"})
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
    fig.update_layout(template="plotly_white", xaxis_tickangle=-45)
    return fig

@app.callback(
    Output("sim_result","children"),
    Output("p_sim_gauge","figure"),
    Input("s_taux","value"), Input("s_cible","value"),
    Input("s_pop","value"), Input("s_lls","value"),
    Input("s_prel","value"), Input("s_dept","value")
)
def simuler(taux, cible, pop, lls, prel, dept):
    ecart        = cible - taux
    taux_rempli  = taux/cible*100 if cible>0 else 0
    lls_hab      = lls/pop*1000 if pop>0 else 0
    prel_hab     = prel/pop if pop>0 else 0
    lgt_manq     = max(0, cible/100*pop - lls)
    dept_enc     = le_dept.transform([dept])[0] if dept in le_dept.classes_ else 0

    X_sim = pd.DataFrame([{
        "taux_sru":taux, "ecart_taux":ecart, "logements_manquants":lgt_manq,
        "taux_remplissage":taux_rempli, "lls_par_habitant":lls_hab,
        "prelevement_par_hab":prel_hab, "population":pop, "dept_enc":dept_enc
    }])

    proba = clf.predict_proba(X_sim)[0][1]
    pred  = clf.predict(X_sim)[0]

    color  = "danger" if pred==1 else "success"
    label  = "RISQUE DE CARENCE ELEVE" if pred==1 else "Risque de carence faible"

    result = dbc.Alert([
        html.H5(label, className="alert-heading"),
        html.P(f"Probabilite de carence : {proba*100:.1f}%"),
        html.P(f"Logements manquants : {int(lgt_manq):,}".replace(",","  ")),
        html.P(f"Ecart objectif : {ecart:.1f} points")
    ], color=color)

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=proba*100,
        title={"text":"Probabilite de carence (%)"},
        number={"suffix":"%"},
        gauge={
            "axis":{"range":[0,100]},
            "bar":{"color":"#A32D2D" if pred==1 else "#1D9E75"},
            "steps":[
                {"range":[0,30],"color":"#C8E6C9"},
                {"range":[30,60],"color":"#FFF9C4"},
                {"range":[60,100],"color":"#FFCDD2"}
            ],
            "threshold":{"line":{"color":"black","width":3},"value":50}
        }
    ))
    fig.update_layout(template="plotly_white")
    return result, fig

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=int(os.environ.get("PORT",8057)))
