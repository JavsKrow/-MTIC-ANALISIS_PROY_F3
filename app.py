"""MAGA · Observatorio de precios agrícolas — Fase 3 (Streamlit)."""
from __future__ import annotations

import hmac
import json
import os
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pipeline import (ORDEN, MESES, FUENTE, DataQualityError,
                      ejecutar_todo, preparar_zip, archivos_para_descarga)

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "precios_preparados.csv"
COLORS = {"Tomate": "#D78483", "Papa Loman": "#81AF83", "Chile pimiento": "#16A9A6"}
DARK, TEAL, MINT, LIME = "#322D39", "#169F9D", "#69D6C4", "#C7F384"
PAPER, MUTED, LIGHT = "#FFFFFF", "#67737B", "#E6ECE8"
FUTURO = "#45525A"

st.set_page_config(
    page_title="MAGA | Observatorio de precios agrícolas",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={"About": "Proyecto de Análisis de la Información · USAC · Datos públicos del MAGA."},
)

STYLE = r"""
<style>
:root {color-scheme: light;}
html, body, [data-testid="stApp"] {font-family: 'Inter','Arial',sans-serif; background:#F6F8F5; color:#322D39;}
[data-testid="stSidebar"] {background:#F0F4F0; border-right:1px solid #E3E9E3;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {line-height:1.45;}
[data-testid="block-container"] {padding-top:1.25rem; max-width:1420px; padding-bottom:2rem;}
#MainMenu, footer {visibility:hidden;}
[data-testid="stHeader"] {background:transparent;}
h1,h2,h3 {letter-spacing:-.035em !important; color:#322D39;}
h1 {font-size:2.15rem !important; font-weight:800 !important;}
h2 {font-size:1.55rem !important; font-weight:800 !important;}
h3 {font-size:1.15rem !important; font-weight:750 !important;}
[data-testid="stMetric"] {background:#FFFFFF; border:1px solid #E4EBE6; padding:1rem; border-radius:18px;}
[data-testid="stMetricLabel"] {color:#637279;}
[data-testid="stMetricValue"] {color:#322D39; font-size:1.8rem; letter-spacing:-.04em;}
.stButton button[kind="primary"], [data-testid="stDownloadButton"] button[kind="primary"] {background:#168F8C;border-color:#168F8C;color:#fff;border-radius:12px;}
.stButton button, [data-testid="stDownloadButton"] button {border-radius:12px;}
[data-testid="stRadio"] div[role="radiogroup"] {gap:.35rem;}
[data-testid="stRadio"] div[role="radiogroup"] label {border:1px solid #DFE7E1;background:#fff;padding:.33rem .8rem;border-radius:11px;}
[data-testid="stTabs"] button {font-weight:650;}
[data-testid="stDataFrame"] {border:1px solid #E5EAE7;border-radius:12px;overflow:hidden;}
[data-testid="stExpander"] {border:1px solid #E2E9E4;border-radius:16px;background:#fff;}
[data-testid="stAlert"] {border-radius:14px;}
/* Text-only visual identity; does not replace accessible Streamlit controls. */
.brandline{font-size:.75rem;letter-spacing:.18em;font-weight:800;color:#087B78;margin:0 0 4px;}
.brandtitle{font-size:1.57rem;font-weight:850;line-height:1.12;color:#322D39;letter-spacing:-.045em;}
.brandnote{font-size:.83rem;color:#77817E;margin-top:.35rem;}
.hero{position:relative;overflow:hidden;border-radius:25px;padding:2rem 2.25rem; min-height:206px; background:radial-gradient(circle at 90% 25%,#61D5C1 0 10%,transparent 10.3%),radial-gradient(circle at 104% 87%,#C6F17D 0 21%,transparent 21.2%),linear-gradient(113deg,#302B37,#3B3541 64%,#168F8B 110%);color:white;}
.hero .kicker{font-size:.75rem;letter-spacing:.18em;font-weight:780;color:#C7F384;text-transform:uppercase;}
.hero h1{color:white !important;font-size:2.12rem !important;line-height:1.15;letter-spacing:-.045em;margin:12px 0 8px;font-weight:850;max-width:760px;}
.hero p{font-size:.94rem;line-height:1.5;color:#E2EAE5;max-width:770px;margin:0;}
.hero .sticker{display:inline-flex; margin-top:16px; padding:7px 12px; border:1px solid #A2DAD0; border-radius:40px;color:#D8F2DE;font-size:.73rem;letter-spacing:.035em;background:#ffffff12;}
.section-head{font-size:1.33rem;font-weight:825;letter-spacing:-.03em;margin-top:.8rem;margin-bottom:.13rem;color:#322D39;}
.section-sub{font-size:.85rem;color:#74807D;margin-bottom:1.2rem;line-height:1.6;}
.eyebrow{color:#138986;font-weight:800;font-size:.74rem;letter-spacing:.12em;margin:1.2rem 0 .3rem;}
.kpi-card{background:#fff;border:1px solid #E5EBE6;border-radius:18px;padding:1.06rem 1.2rem;min-height:116px;box-shadow:0 3px 16px #344b3b08;}
.kpi-card .label{font-size:.78rem;color:#78827E;font-weight:650;}
.kpi-card .number{font-size:1.65rem;font-weight:830;letter-spacing:-.05em;color:#322D39;margin-top:.20rem;}
.kpi-card .support{font-size:.75rem;color:#63817B;margin-top:.22rem;}
.insight{background:#E7F5ED;border:1px solid #D4EBDD;border-radius:17px;padding:1.1rem 1.25rem;color:#355652;font-size:.89rem;line-height:1.55;}
.insight strong{color:#126E69;}
.soft-panel{background:#fff;border:1px solid #E3EBE6;border-radius:18px;padding:1.15rem 1.32rem;}
.soft-panel .small{font-size:.76rem;color:#7B8782;letter-spacing:.085em;font-weight:750;text-transform:uppercase;}
.soft-panel .lead{font-size:1.1rem;font-weight:780;color:#332D3B;margin:.42rem 0;}
.soft-panel .copy{font-size:.86rem;color:#5F6D6A;line-height:1.62;}
.chip{display:inline-block;font-size:.75rem;padding:.38rem .67rem;margin:.17rem .13rem .15rem 0;background:#DFF2EA;color:#156C69;border-radius:8px;font-weight:700;}
.hint{font-size:.78rem;color:#79847E;margin-top:.5rem;line-height:1.5;}
.herofoot{font-size:.75rem;color:#75817B;padding:1rem 0;border-top:1px solid #E2E8E3;margin-top:1.2rem;}
.kpi-card .number, .soft-panel .lead, .soft-panel .copy {overflow-wrap:anywhere;}
@media (max-width: 780px) {
  [data-testid="block-container"] {padding-top:.7rem; padding-left:1rem; padding-right:1rem;}
  .hero {padding:1.25rem 1.1rem; min-height:auto; border-radius:18px; background:linear-gradient(115deg,#302B37,#177F7F);}
  .hero h1 {font-size:1.58rem !important; line-height:1.22; max-width:100%;}
  .hero p {font-size:.86rem; max-width:100%;}
  .hero .sticker {white-space:normal; line-height:1.5; font-size:.67rem;}
  .kpi-card {padding:.84rem .9rem; min-height:99px;}
  .kpi-card .number {font-size:1.45rem;}
  .soft-panel {padding:.95rem 1rem;}
  .section-head {font-size:1.18rem;}
}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


def html_block(title: str, body: str, small: str = "") -> None:
    st.markdown(f'<div class="soft-panel"><div class="small">{small}</div><div class="lead">{title}</div><div class="copy">{body}</div></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, caption: str) -> None:
    st.markdown(f'<div class="kpi-card"><div class="label">{label}</div><div class="number">{value}</div><div class="support">{caption}</div></div>', unsafe_allow_html=True)


def heading(name: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-head">{name}</div><div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def plot_style(fig: go.Figure, height: int = 385, ylabel: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, template="plotly_white", plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, Arial, sans-serif", color=DARK, size=12),
        margin=dict(l=10, r=18, t=25, b=16), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    bgcolor="rgba(255,255,255,0)", font=dict(size=11)),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E4E9E6", zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#EDF1EE", zeroline=False, tickfont=dict(color=MUTED))
    if ylabel:
        fig.update_yaxes(title_text=ylabel)
    return fig


def show_plot(fig, key: str) -> None:
    st.plotly_chart(fig, use_container_width=True, theme=None, key=key,
                    config={"displaylogo": False, "responsive": True,
                            "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def dinero(v: float) -> str:
    return f"Q{v:,.2f}"


def porcentaje(v: float) -> str:
    return f"{v:+.1f} %"


@st.cache_data(show_spinner=False)
def datos_iniciales() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE, encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def calcular_analisis(data: pd.DataFrame) -> dict:
    return ejecutar_todo(data)


def clave_admin() -> str | None:
    # Nunca publicar una contraseña dentro del código ni del repositorio.
    try:
        secreto = st.secrets.get("ADMIN_PASSWORD", None)
    except Exception:
        secreto = None
    return secreto or os.environ.get("MAGA_ADMIN_PASSWORD")


def zip_resultados(analisis: dict) -> bytes:
    archivos = archivos_para_descarga(analisis)
    memoria = BytesIO()
    with ZipFile(memoria, "w", compression=ZIP_DEFLATED) as z:
        for nombre, datos in archivos.items():
            z.writestr(nombre, datos)
        z.writestr("metadatos.json", json.dumps({
            "fuente": FUENTE,
            "ultimo_mes_observado": analisis["corte"].strftime("%Y-%m"),
            "observaciones": len(analisis["datos"]),
            "modelo": "Regresión Lineal Múltiple",
            "configuracion": analisis["modelo"]["configuracion"],
            "predicciones": "Cinco meses consecutivos desde el mes posterior al corte",
            "advertencia": "Las estimaciones no son cotizaciones oficiales del MAGA.",
        }, ensure_ascii=False, indent=2))
    return memoria.getvalue()


# ------------------------------ SIDEBAR ------------------------------
with st.sidebar:
    st.markdown('<div class="brandline">MAGA · USAC / FASE 3</div><div class="brandtitle">Observatorio<br>de precios agrícolas</div><div class="brandnote">Mercado La Terminal, Guatemala</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown("**Explorar el estudio**")
    vista = st.radio("Sección", ["Panorama", "Comportamiento", "Predicciones", "Metodología"],
                    label_visibility="collapsed", index=0)
    st.divider()
    st.markdown("**Filtros históricos**")
    producto = st.selectbox("Producto", ["Tomate", "Papa Loman", "Chile pimiento", "Todos los productos"], index=0)
    st.caption("Los filtros afectan la exploración histórica. Las métricas del modelo conservan su período de evaluación.")

if "datos_cargados" in st.session_state:
    df_inicial = st.session_state["datos_cargados"].copy()
    fuente_label = "ARCHIVO CARGADO · SESIÓN ACTUAL"
else:
    df_inicial = datos_iniciales()
    fuente_label = "DATOS DE REFERENCIA · FASE 2"
try:
    with st.spinner("Validando datos y reproduciendo el análisis..."):
        info = calcular_analisis(df_inicial)
except (DataQualityError, ValueError) as error:
    st.error("No fue posible procesar los datos: " + str(error))
    st.stop()

hist, eda, mod = info["series"], info["eda"], info["modelo"]
cutoff = info["corte"]
ultimo = cutoff.strftime("%B de %Y")
miny, maxy = int(hist["Anio"].min()), int(hist["Anio"].max())
with st.sidebar:
    intervalo = st.slider("Años para explorar", min_value=miny, max_value=maxy,
                          value=(miny, maxy), step=1)
    st.caption(f"**Corte observado:** {cutoff.strftime('%m/%Y')} · MAGA, precios mayoristas mensuales")
    st.divider()
    with st.expander("↻ Actualización controlada", expanded=False):
        st.caption("La versión pública es de consulta. Para cargar un nuevo ZIP hace falta una contraseña de administración, configurada fuera del código.")
        password = clave_admin()
        if password:
            if not st.session_state.get("admin_verificado", False):
                intento = st.text_input("Clave de administración", type="password", key="admin_password_input")
                if st.button("Desbloquear", use_container_width=True):
                    if hmac.compare_digest(intento, password):
                        st.session_state["admin_verificado"] = True
                        st.rerun()
                    else:
                        st.error("Clave incorrecta.")
            else:
                st.success("Modo administrador habilitado en esta sesión")
                archivo = st.file_uploader("Nuevo ZIP mensual CSV del MAGA", type=["zip"])
                if archivo and st.button("Validar y recalcular", type="primary", use_container_width=True):
                    try:
                        preparado = preparar_zip(archivo.getvalue())
                        # Ejecutar antes de reemplazar la vista: fallos no corrompen lo anterior.
                        calcular_analisis(preparado)
                        st.session_state["datos_cargados"] = preparado
                        st.rerun()
                    except (DataQualityError, ValueError, OSError, KeyError) as exc:
                        st.error(str(exc))
                st.download_button("Descargar resultados de esta sesión", data=zip_resultados(info),
                                   file_name=f"MAGA_resultados_{cutoff.strftime('%Y-%m')}.zip",
                                   mime="application/zip", use_container_width=True)
                if st.button("Restaurar datos originales", use_container_width=True):
                    st.session_state.pop("datos_cargados", None)
                    st.rerun()
                st.caption("La actualización es temporal hasta guardar el nuevo CSV en el repositorio. No modifica datos para otros usuarios.")
        else:
            st.info("Habilita ADMIN_PASSWORD en los secretos de Streamlit para permitir actualizaciones administrativas.")
    st.caption("Fuente: MAGA · Sistema de Información de Mercados")

filtrado = hist.loc[hist["Anio"].between(*intervalo)].copy()
seleccion = ORDEN if producto == "Todos los productos" else [producto]
visible = filtrado[filtrado["Producto_corto"].isin(seleccion)].copy()
metric = mod["metricas"].set_index("Producto")
var = eda["variabilidad"].set_index("Producto_corto")

st.markdown(f"""<div class="hero"><div class="kicker">{fuente_label}</div>
<h1>Los precios cuentan una historia.<br>Los datos nos ayudan a entenderla.</h1>
<p>Exploramos tres productos agrícolas del mercado La Terminal, sus variaciones históricas y los límites de un modelo predictivo construido con información oficial.</p>
<span class="sticker">1998 → {cutoff.year} &nbsp;·&nbsp; {len(info['datos']):,} observaciones &nbsp;·&nbsp; tres productos</span></div>""", unsafe_allow_html=True)
st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

if vista == "Panorama":
    st.markdown('<div class="eyebrow">01 / HISTORIA DE LOS PRECIOS</div>', unsafe_allow_html=True)
    heading("¿Qué ha pasado con los precios?", "Comportamiento observado, no estimado. La fecha y el producto se pueden modificar desde el panel lateral.")
    primeras = filtrado[filtrado["Producto_corto"].isin(seleccion)]
    if len(seleccion) == 1:
        r = visible.sort_values("Fecha")
        precio_final = float(r["Precio"].iloc[-1]);cambio = float(r["Cambio_pct"].iloc[-1]);desv = float(r["Cambio_abs_pct"].mean())
        unidades = r["Medida"].iloc[0]
        a,b,c,d = st.columns(4)
        with a:kpi("Último precio observado", dinero(precio_final), unidades)
        with b:kpi("Cambio respecto al mes previo", porcentaje(cambio), "Variación mensual")
        with c:kpi("Variación absoluta media", f"{desv:.1f} %", "En el rango seleccionado")
        with d:kpi("Meses observados", str(len(r)), f"{r['Fecha'].iloc[0]:%Y-%m} a {r['Fecha'].iloc[-1]:%Y-%m}")
    else:
        a,b,c,d = st.columns(4)
        with a:kpi("Productos analizados", "03", "Tres presentaciones comerciales")
        with b:kpi("Meses por producto", str(visible.groupby("Producto_corto").size().min()), "En el período seleccionado")
        with c:kpi("Cambios registrados", f"{len(visible):,}", "Observaciones filtradas")
        with d:kpi("Último mes", cutoff.strftime("%b %Y"), "Fecha de corte original")
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    left,right = st.columns([2.17, .93], gap="large")
    with left:
        heading("Evolución histórica", "Precios en quetzales por unidad comercial; si seleccionas todos, se utiliza un índice comparable.")
        fig = go.Figure()
        if len(seleccion) == 1:
            p = visible.sort_values("Fecha")
            color = COLORS[seleccion[0]]
            fig.add_trace(go.Scatter(x=p["Fecha"], y=p["Precio"], name="Precio observado", mode="lines",
                                     line=dict(color=color, width=2.5), fill="tozeroy", fillcolor="rgba(22,159,157,0.045)",
                                     hovertemplate="%{x|%b %Y}<br>Q%{y:,.2f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=p["Fecha"], y=p["Media_movil_12"], name="Media móvil (12 meses)", mode="lines",
                                     line=dict(color=DARK, width=2.1, dash="dot"),
                                     hovertemplate="%{x|%b %Y}<br>Q%{y:,.2f}<extra></extra>"))
            fig.update_yaxes(tickprefix="Q", tickformat=",.0f")
        else:
            for n in ORDEN:
                p=visible.loc[visible["Producto_corto"].eq(n)].sort_values("Fecha")
                idx=(p["Precio"] / p["Precio"].iloc[0]) * 100
                fig.add_trace(go.Scatter(x=p["Fecha"], y=idx, name=n, line=dict(color=COLORS[n], width=2.6),
                                         hovertemplate="%{x|%b %Y}<br>Índice %{y:.1f}<extra></extra>"))
            fig.add_hline(y=100, line_dash="dot", line_color="#AAB6B0")
            fig.update_yaxes(title_text="Índice (inicio del rango = 100)")
        show_plot(plot_style(fig,450),"historical_chart")
    with right:
        end = visible["Fecha"].max()
        html_block("Dato importante", "El tomate y el chile pimiento muestran oscilaciones relativas más frecuentes que la papa Loman. Por ello, los precios aislados necesitan contexto histórico.", "LO QUE REVELA LA SERIE")
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        html_block("Comparar sin confundir", "Una caja de tomate, un quintal de papa y una caja de chile pimiento no representan unidades equivalentes. Para comparar comportamientos es preferible utilizar porcentajes.", "INTERPRETACIÓN RESPONSABLE")
        st.markdown(f"<div class='hint'>Período visualizado: {visible['Fecha'].min():%Y-%m} a {end:%Y-%m}. Última fecha publicada en el archivo del estudio: {cutoff:%Y-%m}.</div>",unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">EN CONTEXTO</div>',unsafe_allow_html=True)
    heading("Tres productos, comportamientos distintos", "Los indicadores porcentuales permiten una lectura comparable.")
    v = eda["variabilidad"].set_index("Producto_corto")
    cols=st.columns(3)
    for idx,n in enumerate(ORDEN):
        with cols[idx]:
            st.markdown(f"<div class='soft-panel'><div class='small'>{n.upper()}</div><div class='lead'>{v.loc[n,'Cambio_absoluto_medio_pct']:.1f} %</div><div class='copy'>Variación absoluta media mensual · historial completo</div></div>",unsafe_allow_html=True)

elif vista == "Comportamiento":
    st.markdown('<div class="eyebrow">02 / HALLAZGOS DEL ANÁLISIS</div>', unsafe_allow_html=True)
    heading("¿Cuándo y cuánto cambian los precios?", "Variaciones relativas, patrones mensuales y vínculos entre productos.")
    scope = filtrado.copy()
    scope = scope[scope["Fecha"].dt.year.between(*intervalo)]
    b1,b2 = st.columns([1.0,1.0],gap="large")
    with b1:
        heading("Magnitud de los cambios", "Cambio porcentual absoluto medio por producto · intervalo seleccionado")
        res = scope.groupby("Producto_corto")["Cambio_abs_pct"].mean().reindex(ORDEN).reset_index()
        bar = go.Figure(go.Bar(x=res["Cambio_abs_pct"], y=res["Producto_corto"], orientation="h",
                marker=dict(color=[COLORS[p] for p in res["Producto_corto"]]),text=[f"{v:.1f} %" for v in res["Cambio_abs_pct"]],
                textposition="outside", hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
        bar.update_layout(showlegend=False)
        bar.update_yaxes(categoryorder="array",categoryarray=list(reversed(ORDEN)))
        bar.update_xaxes(ticksuffix=" %", range=[0,max(res["Cambio_abs_pct"])*1.30])
        show_plot(plot_style(bar,330),"variability_chart")
    with b2:
        heading("Frecuencia de cambios importantes", "Proporción de meses con variaciones absolutas de al menos 20 %")
        freq=(scope.groupby("Producto_corto")["Cambio_abs_pct"].agg(lambda x:100*(x>=20).sum()/x.count()).reindex(ORDEN))
        fig=go.Figure()
        for p in ORDEN:
            val=freq.loc[p]
            fig.add_trace(go.Bar(x=[p],y=[val],name=p,marker_color=COLORS[p],text=[f"{val:.1f}%"],textposition="outside",hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
        fig.update_layout(showlegend=False,bargap=.38)
        fig.update_yaxes(range=[0,max(freq)*1.29],ticksuffix=" %")
        show_plot(plot_style(fig,330),"frequency_chart")
    st.markdown('<div class="insight"><strong>Lectura principal.</strong> Los productos de mayor variabilidad porcentual no son necesariamente los de mayor precio. El análisis compara la intensidad de sus cambios dentro de cada presentación comercial.</div>',unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>",unsafe_allow_html=True)
    heading("Señales por mes del calendario", "Medianas históricas de la variación mensual. Son indicios descriptivos, no reglas que se repitan necesariamente cada año.")
    est=(scope.groupby(["Producto_corto","Mes"])["Cambio_pct"].median().unstack("Mes").reindex(ORDEN))
    mapa=go.Figure(go.Heatmap(z=est.values,x=MESES,y=ORDEN,zmid=0,zmin=-40,zmax=40,
            colorscale=[[0,"#D78885"],[.50,"#F8F9F6"],[1,"#33AAA1"]],
            text=np.round(est.values,1),texttemplate="%{text:.0f}%",textfont=dict(size=12),
            colorbar=dict(title="Variación",ticksuffix=" %",thickness=11,len=.76),
            hovertemplate="%{y} · %{x}<br>Mediana: %{z:.1f}%<extra></extra>"))
    mapa.update_layout(yaxis_autorange="reversed")
    show_plot(plot_style(mapa,280),"seasonality_heatmap")
    with st.expander("Explorar relaciones, fluctuaciones y agrupaciones",expanded=False):
        tab1,tab2,tab3=st.tabs(["Movimientos destacados","Relaciones","Perfiles anuales"])
        with tab1:
            ext=scope.dropna(subset=["Cambio_pct"]).sort_values("Cambio_abs_pct",ascending=False).groupby("Producto_corto").head(4)
            if producto!="Todos los productos":ext=ext[ext["Producto_corto"].eq(producto)]
            ext=ext[["Fecha","Producto_corto","Cambio_pct","Precio"]].copy()
            ext["Fecha"]=ext["Fecha"].dt.strftime("%b %Y")
            st.dataframe(ext.rename(columns={"Fecha":"Mes", "Producto_corto":"Producto","Cambio_pct":"Variación (%)", "Precio":"Precio (Q)"}),
                         hide_index=True,use_container_width=True,
                         column_config={"Variación (%)":st.column_config.NumberColumn(format="%.1f %%"),"Precio (Q)":st.column_config.NumberColumn(format="Q %.2f")})
            st.caption("Se muestran los mayores cambios absolutos. No se atribuyen causas ni se clasifican como anomalías causales.")
        with tab2:
            cor=scope.pivot(index="Fecha",columns="Producto_corto",values="Cambio_pct")[ORDEN].corr(method="spearman")
            matriz=go.Figure(go.Heatmap(z=cor.values,x=ORDEN,y=ORDEN,zmin=-1,zmax=1,zmid=0,
                    colorscale=[[0,"#D78885"],[.5,"#F9FAF7"],[1,"#37B1A3"]],
                    text=np.round(cor.values,2),texttemplate="%{text:.2f}",
                    hovertemplate="%{y} / %{x}<br>Spearman: %{z:.2f}<extra></extra>"))
            show_plot(plot_style(matriz,290),"correlation_heatmap")
            st.caption("Una correlación indica asociación entre variaciones, no causalidad ni una relación entre los niveles de precio.")
        with tab3:
            grupos=eda["perfiles_grupos"].copy()
            st.dataframe(grupos[["Perfil","Observaciones","Cambio_abs_medio_pct"]].rename(
                columns={"Perfil":"Perfil anual", "Observaciones":"Producto-año", "Cambio_abs_medio_pct":"Cambio mensual absoluto medio (%)"}),
                hide_index=True,use_container_width=True)
            st.caption("K-means agrupa perfiles producto-año completos. Se calcula con todo el historial disponible, no con los filtros de fecha de la vista.")

elif vista == "Predicciones":
    st.markdown('<div class="eyebrow">03 / MODELO Y PRONÓSTICOS</div>',unsafe_allow_html=True)
    heading("¿Qué podemos anticipar y con qué prudencia?", "Regresión Lineal Múltiple · datos observados separados de estimaciones · horizonte de cinco meses")
    elegido = producto if producto != "Todos los productos" else "Tomate"
    st.caption(f"Producto mostrado en las gráficas: **{elegido}**. Las métricas se calculan para el período de evaluación completo, independientemente del filtro histórico.")
    m=metric.loc[elegido]
    a,b,c,d=st.columns(4)
    with a:kpi("MAPE (1 mes)",f"{m['MAPE_pct']:.1f} %","Error porcentual medio")
    with b:kpi("MAE (1 mes)",dinero(m["MAE_Q"]),"Error absoluto en la unidad comercial")
    with c:kpi("Mejora vs. referencia",f"{m['Mejora_MAE_pct']:+.1f} %","Comparación del MAE")
    with d:kpi("Modelo seleccionado",mod["configuracion"].split(" · ")[0],"Mismas variables para los tres productos")
    st.markdown("<div style='height:14px'></div>",unsafe_allow_html=True)
    col1,col2=st.columns([1.64,1],gap="large")
    with col1:
        heading("Observado frente a proyectado",f"Corte real: {cutoff:%B %Y}. Los cinco meses siguientes son estimaciones recursivas.")
        serie=hist[hist["Producto_corto"].eq(elegido)].sort_values("Fecha").tail(30)
        prev=mod["pronosticos"].loc[mod["pronosticos"]["Producto"].eq(elegido)].sort_values("Fecha")
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=serie["Fecha"],y=serie["Precio"],name="Observado",mode="lines",
                                 line=dict(color=COLORS[elegido],width=3),hovertemplate="%{x|%b %Y}<br>Q%{y:,.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[serie["Fecha"].iloc[-1],*prev["Fecha"].to_list()],
                                 y=[serie["Precio"].iloc[-1],*prev["Estimacion_Q"].to_list()],
                                 name="Pronóstico recursivo",mode="lines+markers",
                                 line=dict(color=DARK,width=2.8,dash="dash"),marker=dict(size=6,color=LIME,line=dict(color=DARK,width=1.4)),
                                 hovertemplate="%{x|%b %Y}<br>Q%{y:,.2f}<extra></extra>"))
        fig.add_vline(x=cutoff.timestamp()*1000,line_color="#9EAAA5",line_dash="dot")
        fig.update_yaxes(tickprefix="Q",tickformat=",.0f")
        show_plot(plot_style(fig,410),"forecast_chart")
    with col2:
        html_block("El horizonte importa", "El error puede acumularse porque, desde el segundo mes, parte del historial de entrada se construye con precios previamente estimados.","LÍMITE DEL MODELO")
        st.markdown("<div style='height:12px'></div>",unsafe_allow_html=True)
        serie_h=mod["horizontes"].loc[mod["horizontes"]["Producto"].eq(elegido)].sort_values("Horizonte")
        eh=go.Figure(go.Scatter(x=serie_h["Horizonte"],y=serie_h["MAPE_pct"],mode="lines+markers",
                      line=dict(color=TEAL,width=3),marker=dict(size=9,color=LIME,line=dict(color=TEAL,width=2)),
                      hovertemplate="Horizonte: %{x} meses<br>MAPE: %{y:.1f}%<extra></extra>"))
        eh.update_xaxes(dtick=1,title_text="Meses de anticipación")
        eh.update_yaxes(ticksuffix=" %",title_text="MAPE")
        show_plot(plot_style(eh,250),"horizon_error")
    heading("Estimaciones mensuales",f"Quetzales por la presentación comercial original · del {(cutoff + pd.offsets.MonthBegin(1)):%m/%Y} en adelante")
    future=mod["pronosticos"].copy()
    tabla=future.pivot(index="Fecha",columns="Producto",values="Estimacion_Q")[ORDEN]
    tabla.index=tabla.index.strftime("%b %Y")
    st.dataframe(tabla,use_container_width=True,
                 column_config={p:st.column_config.NumberColumn(p,format="Q %.2f") for p in ORDEN})
    st.caption("Todas las cifras de esta tabla son estimaciones, no precios oficiales del MAGA. El corte cambia solamente si se carga y valida un nuevo archivo fuente.")
    with st.expander("Comprobar la precisión histórica del modelo",expanded=False):
        st.markdown("**Evaluación retrospectiva · desde enero de 2024**")
        fig=go.Figure()
        ev=mod["predicciones"].loc[mod["predicciones"]["Producto"].eq(elegido)]
        fig.add_trace(go.Scatter(x=ev["Fecha"],y=ev["Precio_real_Q"],name="Precio real",line=dict(color=COLORS[elegido],width=2.5)))
        fig.add_trace(go.Scatter(x=ev["Fecha"],y=ev["Precio_estimado_Q"],name="Regresión (1 mes)",line=dict(color=DARK,dash="dot",width=2)))
        fig.update_yaxes(tickprefix="Q")
        show_plot(plot_style(fig,300),"evaluation_comparison")
        compara=mod["comparacion"].copy()
        d_mejor=compara.loc[compara["Configuracion"].eq(mod["configuracion"]),"Razon_MAE_media"].iloc[0]
        st.warning(f"En la validación de 2022–2023, la configuración elegida obtuvo una razón MAE de {d_mejor:.3f}. "
                   "Al ser mayor que 1, **no superó la referencia** durante ese período. "
                   "La mejora observada en 2024 en adelante no garantiza resultados futuros.")
    st.markdown("<div class='hint'>Variables: precios de 1, 2, 3, 6 y 12 meses anteriores, más dos componentes del calendario. No incluye clima, costos logísticos ni producción.</div>",unsafe_allow_html=True)

else:
    st.markdown('<div class="eyebrow">04 / ALCANCE Y DECISIONES</div>',unsafe_allow_html=True)
    heading("¿Qué significan estos hallazgos?", "De las cifras a recomendaciones posibles para sus grupos de interés.")
    c1,c2,c3=st.columns(3,gap="medium")
    with c1:html_block("Comerciantes", "Consultar la variación histórica antes de tratar un movimiento reciente como excepcional. No usar la predicción como precio garantizado.","USO PRÁCTICO")
    with c2:html_block("Distribuidores y compradores", "Considerar la volatilidad al planificar compras y abastecimiento. Contrastar siempre con cotizaciones actualizadas.","USO PRÁCTICO")
    with c3:html_block("Productores e instituciones", "Utilizar las señales mayoristas como contexto y promover datos abiertos trazables. No equiparar precios mayoristas con precios al productor.","USO PRÁCTICO")
    st.markdown('<div class="eyebrow">TRANSPARENCIA METODOLÓGICA</div>',unsafe_allow_html=True)
    heading("Qué hicimos y qué no podemos afirmar", "El proyecto responde a cinco preguntas, con un alcance explícito y resultados reproducibles.")
    a,b=st.columns([1.05,.95],gap="large")
    with a:
        st.markdown("**Sí podemos sostener**")
        st.markdown("- Tres series completas desde enero de 1998 hasta la fecha de corte.\n- Diferencias entre productos en evolución y variabilidad mensual.\n- Asociaciones descriptivas, agrupaciones de perfiles anuales y patrones exploratorios.\n- Evaluación cronológica del modelo, comparada con conservar el último precio conocido.\n- Proyecciones recursivas de cinco meses, con medición retrospectiva del error.")
    with b:
        st.markdown("**No se puede deducir de estos datos**")
        st.markdown("- Que un producto cause cambios de precio en otro.\n- Que los patrones del calendario se repitan cada año.\n- Que una predicción equivale a una cotización oficial.\n- Que la precisión será igual para todos los períodos.\n- Que estos precios representan ventas minoristas o precios recibidos por productores.")
    with st.expander("Cinco lecciones del proyecto",expanded=False):
        for item in [
            "La información oficial también necesita validación.",
            "Una preparación consistente es tan importante como los algoritmos.",
            "Las variaciones deben interpretarse con unidades y períodos comparables.",
            "Un modelo complejo no siempre supera una referencia sencilla.",
            "Los resultados aportan valor cuando se comunican junto con sus límites.",
        ]:st.markdown("• "+item)
    st.markdown("**Fuente y trazabilidad**")
    st.markdown(f"Datos: [{FUENTE}](https://precios.maga.gob.gt/otros/datos-abiertos/).  "
                "Método: Python, Pandas, K-means y Regresión Lineal Múltiple.  "
                "La aplicación reproduce la lógica de los Notebooks 01, 02 y 03.")
    st.markdown("<div class='hint'>El estudio se restringe al mercado mayorista La Terminal y a tres presentaciones comerciales. La actualización desde un ZIP nuevo requiere revisión de calidad y recálculo explícito; no se presenta como información en tiempo real.</div>",unsafe_allow_html=True)

st.markdown("<div class='herofoot'>USAC · Maestría en Tecnologías de la Información y la Comunicación &nbsp; | &nbsp; Proyecto de Análisis de la Información · Fase 3 &nbsp; | &nbsp; Fuente: MAGA (SIM) &nbsp; | &nbsp; Precios expresados en GTQ</div>",unsafe_allow_html=True)
