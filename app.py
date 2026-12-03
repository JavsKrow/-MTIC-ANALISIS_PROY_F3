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

# Estilos de la aplicación: colores, tarjetas y distribución adaptable sin una hoja CSS externa.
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
.hero h1{color:white !important;font-size:2.12rem !important;line-height:1.15;letter-spacing:-.045em;margin:12px 0 8px;font-weight:850;max-width:min(75%,760px);position:relative;z-index:1;}
.hero p{font-size:.94rem;line-height:1.5;color:#E2EAE5;max-width:min(75%,770px);margin:0;position:relative;z-index:1;}
.hero .sticker{display:inline-flex; margin-top:16px; padding:7px 12px; border:1px solid #A2DAD0; border-radius:40px;color:#D8F2DE;font-size:.73rem;letter-spacing:.035em;background:#ffffff12;}
.section-head{font-size:1.33rem;font-weight:825;letter-spacing:-.03em;margin-top:.8rem;margin-bottom:.13rem;color:#322D39;}
.section-sub{font-size:.88rem;color:#64746D;margin-bottom:1.05rem;line-height:1.65;max-width:1080px;}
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
.soft-panel .copy{font-size:.87rem;color:#51615B;line-height:1.65;}
.chip{display:inline-block;font-size:.75rem;padding:.38rem .67rem;margin:.17rem .13rem .15rem 0;background:#DFF2EA;color:#156C69;border-radius:8px;font-weight:700;}
.hint{font-size:.78rem;color:#79847E;margin-top:.5rem;line-height:1.5;}
.herofoot{font-size:.75rem;color:#75817B;padding:1rem 0;border-top:1px solid #E2E8E3;margin-top:1.2rem;}
.hero-slim {min-height:0;padding:1.08rem 1.55rem;border-radius:18px;}
.hero-slim h1{font-size:1.34rem !important;max-width:100%;margin:.35rem 0 0;}
.hero-slim .sticker,.hero-slim p{display:none;}
.context-note{font-size:.9rem;color:#4C625A;line-height:1.68;margin:0 0 .8rem;max-width:1100px;}
.context-note strong{color:#286C62;}
.decision-row{display:grid;grid-template-columns:minmax(160px,23%) 1fr;gap:1.1rem;border-bottom:1px solid #E4EAE5;padding:.92rem .12rem;align-items:start;}
.decision-row:last-child{border-bottom:0;}
.decision-row .who{font-weight:780;color:#322D39;font-size:.91rem;}
.decision-row .why{color:#53635C;font-size:.89rem;line-height:1.62;}
.scope-label{font-size:.93rem;color:#2C655B;font-weight:800;margin-bottom:.55rem;}
.kpi-card .number, .soft-panel .lead, .soft-panel .copy {overflow-wrap:anywhere;}
@media (max-width: 780px) {
  [data-testid="block-container"] {padding-top:.7rem; padding-left:1rem; padding-right:1rem;}
  .hero {padding:1.25rem 1.1rem; min-height:auto; border-radius:18px; background:linear-gradient(115deg,#302B37,#177F7F);}
  .hero h1 {font-size:1.58rem !important; line-height:1.22; max-width:100%;}
  .hero p {font-size:.86rem; max-width:100%;}
  .hero-slim {padding:1rem 1.05rem;}
  .hero-slim h1 {font-size:1.25rem !important;}
  .decision-row{grid-template-columns:1fr;gap:.35rem;}
  .hero h1{max-width:100%;}
  .hero .sticker {white-space:normal; line-height:1.5; font-size:.67rem;}
  .kpi-card {padding:.84rem .9rem; min-height:99px;}
  .kpi-card .number {font-size:1.45rem;}
  .soft-panel {padding:.95rem 1rem;}
  .section-head {font-size:1.18rem;}
}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


# Funciones de presentación compartidas para mantener el mismo formato en todas las secciones.
def html_block(title: str, body: str, small: str = "") -> None:
    st.markdown(f'<div class="soft-panel"><div class="small">{small}</div><div class="lead">{title}</div><div class="copy">{body}</div></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, caption: str) -> None:
    st.markdown(f'<div class="kpi-card"><div class="label">{label}</div><div class="number">{value}</div><div class="support">{caption}</div></div>', unsafe_allow_html=True)


def heading(name: str, subtitle: str = "") -> None:
    detalle = f'<div class="section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="section-head">{name}</div>{detalle}', unsafe_allow_html=True)


def plot_style(fig: go.Figure, height: int = 385, ylabel: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, template="plotly_white", plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, Arial, sans-serif", color=DARK, size=12),
        margin=dict(l=10, r=18, t=25, b=16), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    bgcolor="rgba(255,255,255,0)", font=dict(size=11)),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E4E9E6", zeroline=False,
                     tickfont=dict(color=MUTED), automargin=True)
    fig.update_yaxes(gridcolor="#EDF1EE", zeroline=False,
                     tickfont=dict(color=MUTED), automargin=True)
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


MESES_LARGOS = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
                "agosto", "septiembre", "octubre", "noviembre", "diciembre")


def mes_anio(fecha: pd.Timestamp) -> str:
    fecha = pd.Timestamp(fecha)
    return f"{MESES_LARGOS[fecha.month - 1]} de {fecha.year}"


# Streamlit ejecuta nuevamente el archivo al cambiar un control; la caché evita repetir cálculos con los mismos datos.
@st.cache_data(show_spinner=False)
def datos_iniciales() -> pd.DataFrame:
    return pd.read_csv(DATA_FILE, encoding="utf-8-sig")


@st.cache_data(show_spinner=False)
def calcular_analisis(data: pd.DataFrame) -> dict:
    return ejecutar_todo(data)


# La clave se obtiene de los secretos de Streamlit o de una variable de entorno; nunca se guarda en el código.
def clave_admin() -> str | None:
    try:
        secreto = st.secrets.get("ADMIN_PASSWORD", None)
    except Exception:
        secreto = None
    return secreto or os.environ.get("MAGA_ADMIN_PASSWORD")


# El ZIP reúne los resultados en CSV y un archivo de metadatos con la fecha de corte y el modelo utilizado.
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


# La barra lateral define la vista y el producto; en Predicciones se analiza un producto a la vez.
with st.sidebar:
    st.markdown('<div class="brandline">MAGA · USAC / FASE 3</div><div class="brandtitle">Observatorio<br>de precios agrícolas</div><div class="brandnote">Mercado La Terminal, Guatemala</div>', unsafe_allow_html=True)
    st.divider()
    st.markdown("**Explorar el estudio**")
    vista = st.radio("Sección", ["Panorama", "Comportamiento", "Predicciones", "Metodología"],
                    label_visibility="collapsed", index=0)
    if vista != "Metodología":
        st.divider()
        st.markdown("**Producto a analizar**")
        opciones = ORDEN if vista == "Predicciones" else [*ORDEN, "Todos los productos"]
        producto = st.selectbox("Producto", opciones, index=0)
    else:
        producto = "Todos los productos"

# El CSV del repositorio es la fuente inicial; una carga administrativa solo reemplaza los datos de la sesión actual.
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
    if vista in ("Panorama", "Comportamiento"):
        intervalo = st.slider("Años para explorar", min_value=miny, max_value=maxy,
                              value=(miny, maxy), step=1)
    else:
        intervalo = (miny, maxy)
    st.caption(f"**Datos hasta:** {mes_anio(cutoff)} · mercado La Terminal")
    # La actualización administrativa solo se habilita con una clave configurada y el parámetro ?admin=1.

    password = clave_admin()
    if password and st.query_params.get("admin") == "1":
        st.divider()
        with st.expander("Administración de datos", expanded=True):
            st.caption("Acceso reservado para actualizar los registros del MAGA.")
            if not st.session_state.get("admin_verificado", False):
                intento = st.text_input("Clave de administración", type="password", key="admin_password_input")
                if st.button("Desbloquear", use_container_width=True):
                    if hmac.compare_digest(intento, password):
                        st.session_state["admin_verificado"] = True
                        st.rerun()
                    else:
                        st.error("Clave incorrecta.")
            else:
                st.success("Administración habilitada en esta sesión")
                archivo = st.file_uploader("Nuevo ZIP mensual CSV del MAGA", type=["zip"])
                if archivo and st.button("Validar y recalcular", type="primary", use_container_width=True):
                    try:
                        preparado = preparar_zip(archivo.getvalue())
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
                st.caption("La actualización de esta sesión no modifica la versión pública.")
    st.caption("Fuente: MAGA · Sistema de Información de Mercados")

# El filtro de años afecta la exploración histórica, pero no modifica el período de evaluación del modelo.
filtrado = hist.loc[hist["Anio"].between(*intervalo)].copy()
seleccion = ORDEN if producto == "Todos los productos" else [producto]
visible = filtrado[filtrado["Producto_corto"].isin(seleccion)].copy()
metric = mod["metricas"].set_index("Producto")
var = eda["variabilidad"].set_index("Producto_corto")

# Panorama muestra una portada completa; las otras vistas utilizan un encabezado corto para dar prioridad al contenido.
if vista == "Panorama":
    st.markdown(f"""<div class="hero"><div class="kicker">{fuente_label}</div>
    <h1>Los precios cuentan una historia.<br>Los datos nos ayudan a entenderla.</h1>
    <p>Precios mayoristas de tomate, papa Loman y chile pimiento en La Terminal, Guatemala.
    Evolución mensual, hallazgos y estimaciones sustentadas en registros del MAGA.</p>
    <span class="sticker">1998 → {cutoff.year} &nbsp;·&nbsp; {len(info['datos']):,} observaciones &nbsp;·&nbsp; tres productos</span></div>""", unsafe_allow_html=True)
else:
    st.markdown(f"""<div class="hero hero-slim"><div class="kicker">{fuente_label}</div>
    <h1>Observatorio de precios agrícolas · La Terminal</h1></div>""", unsafe_allow_html=True)
st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

# Los indicadores de Panorama se calculan únicamente con los registros del producto y período seleccionados.
if vista == "Panorama":
    st.markdown('<div class="eyebrow">01 / HISTORIA DE LOS PRECIOS</div>', unsafe_allow_html=True)
    heading("¿Qué ha pasado con los precios?",
            f"Precios mayoristas mensuales de La Terminal, entre {mes_anio(visible['Fecha'].min())} "
            f"y {mes_anio(visible['Fecha'].max())}.")
    if len(seleccion) == 1:
        r = visible.sort_values("Fecha")
        precio_final = float(r["Precio"].iloc[-1])
        cambio = float(r["Cambio_pct"].iloc[-1])
        desv = float(r["Cambio_abs_pct"].mean())
        unidades = r["Medida"].iloc[0]
        a,b,c,d = st.columns(4)
        with a:kpi("Último precio del período", dinero(precio_final), unidades)
        with b:kpi("Cambio en el último mes", porcentaje(cambio), "Respecto al mes previo")
        with c:kpi("Cambio mensual medio", f"{desv:.1f} %", "Magnitud absoluta · rango elegido")
        with d:kpi("Meses observados", str(len(r)), f"{r['Fecha'].iloc[0]:%Y-%m} a {r['Fecha'].iloc[-1]:%Y-%m}")
    else:
        a,b,c,d = st.columns(4)
        with a:kpi("Productos analizados", "03", "Presentaciones comerciales distintas")
        with b:kpi("Meses por producto", str(visible.groupby("Producto_corto").size().min()), "En el período seleccionado")
        with c:kpi("Registros observados", f"{len(visible):,}", "Tres series mensuales")
        with d:kpi("Último mes del período", f"{visible['Fecha'].max():%m/%Y}", "Hasta la fecha seleccionada")
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    if len(seleccion) == 1:
        heading("Evolución histórica")
    else:
        heading("Evolución histórica", "Índice base 100: cada producto parte del mismo punto para comparar su evolución relativa, no su precio en quetzales.")
    # Una serie se grafica en quetzales; al comparar productos, cada precio se expresa como índice base 100 desde su primer mes visible.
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
        primero, ultimo_precio = float(p["Precio"].iloc[0]), float(p["Precio"].iloc[-1])
        cambio_acumulado = 100 * (ultimo_precio / primero - 1)
        lectura = (f"Entre {mes_anio(p['Fecha'].iloc[0])} y {mes_anio(p['Fecha'].iloc[-1])}, "
                   f"el precio pasó de <strong>{dinero(primero)}</strong> a <strong>{dinero(ultimo_precio)}</strong> "
                   f"({porcentaje(cambio_acumulado)} en el período). Este cambio acumulado no fue uniforme: "
                   "la línea registra alzas y bajas mensuales, mientras que la línea punteada "
                   "resume la tendencia mediante el promedio de los últimos doce meses.")
    else:
        indices_finales = {}
        for n in ORDEN:
            p = visible.loc[visible["Producto_corto"].eq(n)].sort_values("Fecha")
            idx = (p["Precio"] / p["Precio"].iloc[0]) * 100
            indices_finales[n] = float(idx.iloc[-1])
            fig.add_trace(go.Scatter(x=p["Fecha"], y=idx, name=n,
                                     line=dict(color=COLORS[n], width=2.6),
                                     hovertemplate="%{x|%b %Y}<br>Índice %{y:.1f}<extra></extra>"))
        fig.add_hline(y=100, line_dash="dot", line_color="#AAB6B0")
        fig.update_yaxes(title_text="Índice (base 100)")
        mayor_indice = max(indices_finales, key=indices_finales.get)
        lectura = (f"Todas las series empiezan en 100 al inicio del período elegido. "
                   f"Al cierre, <strong>{mayor_indice}</strong> tiene el índice más alto "
                   f"(<strong>{indices_finales[mayor_indice]:.1f}</strong>). "
                   "Esto muestra qué precio cambió más respecto a su propio punto de partida; "
                   "no implica que su presentación comercial cueste más que las otras.")
    show_plot(plot_style(fig,430),"historical_chart")
    st.markdown(f'<p class="context-note"><strong>Lectura de la gráfica.</strong> {lectura}</p>',
                unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">EN CONTEXTO</div>',unsafe_allow_html=True)
    heading("Tres productos, comportamientos distintos", "Los indicadores porcentuales permiten una lectura comparable.")
    v = eda["variabilidad"].set_index("Producto_corto")
    cols=st.columns(3)
    for idx,n in enumerate(ORDEN):
        with cols[idx]:
            st.markdown(f"<div class='soft-panel'><div class='small'>{n.upper()}</div><div class='lead'>{v.loc[n,'Cambio_absoluto_medio_pct']:.1f} %</div><div class='copy'>Variación absoluta media mensual · historial completo</div></div>",unsafe_allow_html=True)

# La variabilidad distingue la magnitud media de los cambios y la proporción de meses con variaciones de al menos 20 %.
elif vista == "Comportamiento":
    st.markdown('<div class="eyebrow">02 / HALLAZGOS DEL ANÁLISIS</div>', unsafe_allow_html=True)
    heading("¿Cuánto se mueven los precios?", "Se analizan dos aspectos: cuánto cambia un precio de un mes a otro "
            "y con qué frecuencia registra movimientos de al menos 20 %. Ambas medidas ayudan a valorar su estabilidad.")
    scope = filtrado.copy()
    scope = scope[scope["Fecha"].dt.year.between(*intervalo)]
    b1,b2 = st.columns([1.0,1.0],gap="large")
    with b1:
        heading("Magnitud de los cambios")
        res = scope.groupby("Producto_corto")["Cambio_abs_pct"].mean().reindex(ORDEN).reset_index()
        bar = go.Figure(go.Bar(x=res["Cambio_abs_pct"], y=res["Producto_corto"], orientation="h",
                marker=dict(color=[COLORS[p] for p in res["Producto_corto"]]),text=[f"{v:.1f} %" for v in res["Cambio_abs_pct"]],
                textposition="outside", hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
        bar.update_layout(showlegend=False)
        bar.update_yaxes(categoryorder="array",categoryarray=list(reversed(ORDEN)))
        bar.update_xaxes(ticksuffix=" %", range=[0,max(res["Cambio_abs_pct"])*1.30])
        show_plot(plot_style(bar,330),"variability_chart")
    with b2:
        heading("Meses con cambios del 20 % o más")
        freq=(scope.groupby("Producto_corto")["Cambio_abs_pct"].agg(lambda x:100*(x>=20).sum()/x.count()).reindex(ORDEN))
        fig=go.Figure()
        for p in ORDEN:
            val=freq.loc[p]
            fig.add_trace(go.Bar(x=[p],y=[val],name=p,marker_color=COLORS[p],text=[f"{val:.1f}%"],textposition="outside",hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
        fig.update_layout(showlegend=False,bargap=.38)
        fig.update_yaxes(range=[0,max(freq)*1.29],ticksuffix=" %")
        show_plot(plot_style(fig,330),"frequency_chart")
    mayor_cambio = res.set_index("Producto_corto")["Cambio_abs_pct"].idxmax()
    menor_cambio = res.set_index("Producto_corto")["Cambio_abs_pct"].idxmin()
    st.markdown(
        f'<p class="context-note"><strong>Lectura de los resultados.</strong> '
        f'<strong>{mayor_cambio}</strong> presenta los movimientos mensuales más amplios '
        f'({res.set_index("Producto_corto").loc[mayor_cambio, "Cambio_abs_pct"]:.1f} % en promedio), '
        f'mientras que <strong>{menor_cambio}</strong> muestra los menores '
        f'({res.set_index("Producto_corto").loc[menor_cambio, "Cambio_abs_pct"]:.1f} %). '
        f'En {mayor_cambio}, el {freq.loc[mayor_cambio]:.1f} % de los meses registra cambios de al menos 20 %. '
        'Esta frecuencia importa al planificar compras: un precio de referencia puede cambiar considerablemente al mes siguiente.</p>',
        unsafe_allow_html=True)
    st.markdown("<div style='height:12px'></div>",unsafe_allow_html=True)
    heading("Cambios según el mes del año",
            "Cada casilla representa el cambio mensual típico (mediana) de ese mes en los años elegidos. "
            "Los tonos verdes señalan aumentos y los rojizos, disminuciones. "
            "Son comportamientos observados en el pasado, no una regla que necesariamente se repita.")
    est=(scope.groupby(["Producto_corto","Mes"])["Cambio_pct"].median().unstack("Mes").reindex(ORDEN))
    mapa=go.Figure(go.Heatmap(z=est.values,x=MESES,y=ORDEN,zmid=0,zmin=-40,zmax=40,
            colorscale=[[0,"#D78885"],[.50,"#F8F9F6"],[1,"#33AAA1"]],
            text=np.round(est.values,1),texttemplate="%{text:.0f}%",textfont=dict(size=10),
            colorbar=dict(title="Variación",ticksuffix=" %",thickness=11,len=.76),
            hovertemplate="%{y} · %{x}<br>Mediana: %{z:.1f}%<extra></extra>"))
    mapa.update_layout(yaxis_autorange="reversed")
    show_plot(plot_style(mapa,280),"seasonality_heatmap")
    # Las relaciones y perfiles anuales quedan en pestañas secundarias; K-means utiliza el historial completo, sin aplicar el filtro de años.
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

# Las métricas corresponden a la evaluación histórica; la línea discontinua muestra los cinco meses posteriores al último dato real.
elif vista == "Predicciones":
    st.markdown('<div class="eyebrow">03 / MODELO Y PRONÓSTICOS</div>',unsafe_allow_html=True)
    heading("¿Qué tan útiles son las predicciones?",
            f"El modelo se evaluó con precios observados desde enero de 2024 hasta {mes_anio(cutoff)}. "
            "Primero se mide cuánto se equivocó al anticipar un mes y luego se muestran los cinco meses siguientes "
            "al último dato disponible. Las estimaciones no reemplazan los precios reales.")
    elegido = producto
    m=metric.loc[elegido]
    a,b,c,d=st.columns(4)
    with a:kpi("Error medio (MAPE)",f"{m['MAPE_pct']:.1f} %","Predicción de un mes")
    with b:kpi("Diferencia media (MAE)",dinero(m["MAE_Q"]),"Quetzales por presentación")
    base_lectura = ("Menor error que repetir el último precio" if m["Mejora_MAE_pct"] >= 0
                    else "Mayor error que repetir el último precio")
    with c:kpi("Resultado vs. referencia",f"{m['Mejora_MAE_pct']:+.1f} %",base_lectura)
    with d:kpi("Variables del modelo",str(len(mod["variables"])),"Regresión lineal por producto")
    st.markdown("<div style='height:14px'></div>",unsafe_allow_html=True)
    col1,col2=st.columns([1.64,1],gap="large")
    with col1:
        heading("Precios observados y estimados",
                f"La línea continua muestra los últimos 30 meses con precios registrados, hasta {mes_anio(cutoff)}. "
                "La punteada presenta una posible trayectoria para los próximos cinco meses, calculada sin nuevos precios reales.")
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
        serie_h=mod["horizontes"].loc[mod["horizontes"]["Producto"].eq(elegido)].sort_values("Horizonte")
        e1 = float(serie_h["MAPE_pct"].iloc[0])
        e5 = float(serie_h["MAPE_pct"].iloc[-1])
        html_block("El error cambia con el plazo",
                   f"En evaluaciones con meses ya conocidos, el error porcentual medio de {elegido.lower()} "
                   f"fue <strong>{e1:.1f} %</strong> al anticipar uno y <strong>{e5:.1f} %</strong> "
                   "al anticipar cinco. A mayor plazo se reutilizan precios estimados. "
                   "Son errores medios históricos, no márgenes garantizados para futuras predicciones.",
                   "LECTURA DEL GRÁFICO")
        st.markdown("<div style='height:12px'></div>",unsafe_allow_html=True)
        eh=go.Figure(go.Scatter(x=serie_h["Horizonte"],y=serie_h["MAPE_pct"],mode="lines+markers",
                      line=dict(color=TEAL,width=3),marker=dict(size=9,color=LIME,line=dict(color=TEAL,width=2)),
                      hovertemplate="Horizonte: %{x} meses<br>MAPE: %{y:.1f}%<extra></extra>"))
        eh.update_xaxes(dtick=1,title_text="Meses de anticipación")
        eh.update_yaxes(ticksuffix=" %",title_text="MAPE")
        show_plot(plot_style(eh,250),"horizon_error")
    heading("Estimaciones de los próximos cinco meses",
            f"Proyecciones a partir de {mes_anio(cutoff + pd.offsets.MonthBegin(1))}. "
            "Cada columna conserva la presentación comercial con la que se registró el producto.")
    future=mod["pronosticos"].copy()
    tabla=future.pivot(index="Fecha",columns="Producto",values="Estimacion_Q")[ORDEN]
    tabla.index=tabla.index.strftime("%b %Y")
    st.dataframe(tabla,use_container_width=True,
                 column_config={p:st.column_config.NumberColumn(p,format="Q %.2f") for p in ORDEN})
    st.caption("Las cifras de la tabla son pronósticos y no precios oficiales del MAGA. "
               "Pueden cambiar cuando se incorporan nuevos meses y se recalcula el modelo.")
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

# Esta sección reúne los hallazgos del estudio y aclara qué conclusiones permiten los datos y cuáles no.
else:
    st.markdown('<div class="eyebrow">04 / CONCLUSIONES Y RECOMENDACIONES</div>',unsafe_allow_html=True)
    heading("¿Qué conclusiones deja el análisis?",
            "Los datos muestran diferencias entre productos, movimientos que coinciden y un modelo que "
            "funciona mejor en unos casos que en otros. Estas son las conclusiones que respaldan los resultados.")
    v = eda["variabilidad"].set_index("Producto_corto")
    valores = v["Cambio_absoluto_medio_pct"].sort_values(ascending=False)
    mas_variable, menos_variable = valores.index[0], valores.index[-1]
    corr = eda["correlaciones"]
    eval_mape = metric["MAPE_pct"].sort_values()
    mas_preciso, menos_preciso = eval_mape.index[0], eval_mape.index[-1]
    c1,c2,c3 = st.columns(3, gap="medium")
    with c1:
        html_block("No todos los precios varían igual",
                   f"<strong>{mas_variable}</strong> registró la mayor variación absoluta media mensual "
                   f"(<strong>{valores.iloc[0]:.1f} %</strong>), frente al <strong>{valores.iloc[-1]:.1f} %</strong> "
                   f"de {menos_variable}. Esto indica que los productos no tienen la misma estabilidad "
                   "y requieren seguimiento diferente al planificar compras.", "01 / VARIABILIDAD")
    with c2:
        html_block("Algunos movimientos coinciden",
                   f"Los cambios del tomate y del chile pimiento tienen una correlación de Spearman de "
                   f"<strong>{corr.loc['Tomate','Chile pimiento']:.2f}</strong>, frente a "
                   f"<strong>{corr.loc['Tomate','Papa Loman']:.2f}</strong> entre tomate y papa Loman. "
                   "Existe cierto movimiento conjunto, pero no evidencia de que el precio de un producto cause el de otro.",
                   "02 / RELACIONES")
    with c3:
        html_block("La precisión depende del producto",
                   f"En la prueba de un mes, <strong>{mas_preciso}</strong> registró el menor error porcentual "
                   f"medio (<strong>{eval_mape.iloc[0]:.1f} %</strong>) y <strong>{menos_preciso}</strong> "
                   f"el mayor (<strong>{eval_mape.iloc[-1]:.1f} %</strong>). El modelo aporta una referencia, "
                   "pero su error debe considerarse antes de utilizar una estimación.", "03 / PREDICCIÓN")

    # Las recomendaciones se presentan por grupo de interés, de acuerdo con las decisiones que cada uno puede tomar con esta información.
    st.markdown('<div class="eyebrow">APLICACIÓN DE LOS RESULTADOS</div>',unsafe_allow_html=True)
    heading("¿Cómo puede aprovecharse esta información?",
            "Las decisiones deben apoyarse en datos observados y cotizaciones vigentes. "
            "Las predicciones sirven para explorar escenarios, no para fijar precios por sí solas.")
    st.markdown("""<div class="soft-panel">
      <div class="decision-row"><div class="who">Comerciantes mayoristas</div>
      <div class="why">Contrastar el precio actual con los meses anteriores y con la magnitud habitual de sus cambios. En productos con variaciones frecuentes, una sola cotización no ofrece suficiente contexto para valorar un aumento o una caída.</div></div>
      <div class="decision-row"><div class="who">Distribuidores y compradores</div>
      <div class="why">Preparar escenarios de compra y abastecimiento que contemplen aumentos y reducciones de precio, especialmente en los productos más variables. Antes de comprometer una operación, confirmar los valores del mercado y no sustituirlos por el pronóstico.</div></div>
      <div class="decision-row"><div class="who">Productores e instituciones</div>
      <div class="why">Utilizar las series mayoristas como referencia para seguimiento y análisis de mercados. Para explicar causas o estudiar ingresos de productores se necesitan otras fuentes, pues estos registros no describen directamente los precios en origen.</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="eyebrow">ALCANCE DE LAS CONCLUSIONES</div>',unsafe_allow_html=True)
    heading("Qué muestran los datos y qué queda fuera",
            "La interpretación se limita a tres presentaciones mayoristas de La Terminal. "
            "Distinguir las evidencias de lo que todavía no se puede explicar evita conclusiones equivocadas.")
    a,b=st.columns(2,gap="large")
    with a:
        st.markdown('<div class="scope-label">Lo que sí se puede afirmar</div>',unsafe_allow_html=True)
        st.markdown(
            f"- Las tres series tienen registros mensuales continuos desde enero de 1998 hasta {mes_anio(cutoff)}.\n"
            "- Hay diferencias medibles en la magnitud y frecuencia de las variaciones de cada producto.\n"
            "- Se pueden describir patrones del calendario y asociaciones entre cambios de precio, "
            "además de agrupar perfiles anuales de comportamiento.\n"
            "- La regresión fue comparada con usar el último precio conocido y se midió su error "
            "en períodos posteriores al entrenamiento.\n"
            "- Las proyecciones incluyen cinco meses futuros y se presentan separadas de los datos observados.")
    with b:
        st.markdown('<div class="scope-label">Lo que no permiten afirmar</div>',unsafe_allow_html=True)
        st.markdown(
            "- **No explican las causas** de las alzas o bajas: no se analizaron directamente clima, cosechas, "
            "costos de transporte ni demanda.\n"
            "- **No prueban causalidad** entre productos: que dos precios cambien al mismo tiempo "
            "no significa que uno provoque el movimiento del otro.\n"
            "- **No garantizan patrones estacionales**: un comportamiento frecuente en enero, "
            "por ejemplo, puede no repetirse el próximo año.\n"
            "- **No garantizan aciertos futuros**: el error varía por producto y aumenta o cambia "
            "cuando se estiman varios meses seguidos.\n"
            "- **No representan a todo el país** ni precios al consumidor o al productor: "
            "se trabaja únicamente con el mercado y las unidades definidos.")
    with st.expander("Cinco lecciones del proyecto", expanded=False):
        for item in [
            "Un dato oficial también requiere revisar fechas, unidades comerciales y continuidad de los registros.",
            "Mantener una presentación fija por producto evita confundir cambios de precio con cambios de unidad.",
            "Los porcentajes ayudan a comparar comportamientos cuando las cantidades comerciales son distintas.",
            "La precisión se debe medir con meses posteriores al entrenamiento y contrastarse con una referencia sencilla.",
            "Un resultado predictivo es más útil cuando se comunica junto con su error y sus límites.",
        ]:
            st.markdown("• " + item)
    st.markdown("**Fuente y trazabilidad**")
    st.markdown(f"Datos: [{FUENTE}](https://precios.maga.gob.gt/otros/datos-abiertos/).  "
                "Procesamiento: Python, Pandas, K-means y Regresión Lineal Múltiple.  "
                "El análisis reproduce la lógica de los Notebooks 01, 02 y 03 de la Fase 2.")
    st.markdown("<div class='hint'>Las cifras corresponden a precios mayoristas mensuales, no a cotizaciones en tiempo real. "
                "La incorporación de un nuevo archivo requiere validarlo y recalcular los resultados.</div>",
                unsafe_allow_html=True)

st.markdown("<div class='herofoot'>USAC · Maestría en Tecnologías de la Información y la Comunicación &nbsp; | &nbsp; Proyecto de Análisis de la Información · Fase 3 &nbsp; | &nbsp; Fuente: MAGA (SIM) &nbsp; | &nbsp; Precios expresados en GTQ</div>",unsafe_allow_html=True)
