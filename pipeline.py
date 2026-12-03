"""Cálculos de la Fase 3: portados y comprobables frente a los Notebooks 01–03.

No mezcla datos observados con predicciones ni actualiza archivos del repositorio.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, BadZipFile

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.preprocessing import StandardScaler

# Estos son los nombres y las presentaciones exactas que usamos al seleccionar los datos del MAGA.
PRODUCTOS = {
    "Tomate de cocina, grande, de primera": "Caja (45 - 50 lb)",
    "Papa Loman, lavada, grande, de primera": "Quintal",
    "Chile Pimiento, grande, de primera": "Caja (90 -100 unidades)",
}
NOMBRES = {
    "Tomate de cocina, grande, de primera": "Tomate",
    "Papa Loman, lavada, grande, de primera": "Papa Loman",
    "Chile Pimiento, grande, de primera": "Chile pimiento",
}
ORDEN = list(NOMBRES.values())
MESES = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
COLUMNAS = ["Actor", "Periodicidad", "Mercado", "Producto", "Medida", "Fecha", "Moneda", "Precio"]
REZAGOS = [1, 2, 3, 6, 12]
CANDIDATOS = {
    "A · Reciente": ["lag_1", "lag_2", "lag_3"],
    "B · Reciente y anual": ["lag_1", "lag_2", "lag_3", "lag_12"],
    "C · Calendario": ["lag_1", "lag_2", "lag_3", "lag_12", "mes_sin", "mes_cos"],
    "D · Medio plazo": ["lag_1", "lag_2", "lag_3", "lag_6", "lag_12", "mes_sin", "mes_cos"],
}
FUENTE = "MAGA · Sistema de Información de Mercados · precios mayoristas mensuales"


class DataQualityError(ValueError):
    """El archivo no cumple las reglas de validación del estudio."""


# Antes de calcular nada, revisamos que el mercado, las fechas y los precios sean los correctos.
def _normalizar_datos(df: pd.DataFrame, *, desde_zip: bool = False) -> pd.DataFrame:
    faltantes = set(COLUMNAS).difference(df.columns)
    if faltantes:
        raise DataQualityError("Faltan columnas del MAGA: " + ", ".join(sorted(faltantes)))
    work = df.copy()
    if desde_zip:
        # El archivo trae más mercados y productos; aquí nos quedamos con los tres de La Terminal.
        target = (
            work["Actor"].eq("Mayorista")
            & work["Periodicidad"].eq("Mensual")
            & work["Mercado"].eq("La Terminal")
            & work["Moneda"].eq("GTQ")
            & work["Producto"].isin(PRODUCTOS)
            & work["Medida"].eq(work["Producto"].map(PRODUCTOS))
        )
        work = work.loc[target, COLUMNAS].copy()
    if work.empty:
        raise DataQualityError("No hay registros que cumplan los filtros de producto, mercado y unidad.")
    if not work["Producto"].isin(PRODUCTOS).all() or set(work["Producto"]) != set(PRODUCTOS):
        raise DataQualityError("Faltan productos o existen productos no contemplados en la Fase 1.")
    if not (
        work["Actor"].eq("Mayorista").all()
        and work["Periodicidad"].eq("Mensual").all()
        and work["Mercado"].eq("La Terminal").all()
        and work["Moneda"].eq("GTQ").all()
        and work["Medida"].eq(work["Producto"].map(PRODUCTOS)).all()
    ):
        raise DataQualityError("Los registros seleccionados tienen mercado, moneda o unidad distintos de los acordados.")

    # Revisamos las fechas antes de recortar el período para no dejar pasar registros mal escritos.
    work["Fecha"] = pd.to_datetime(work["Fecha"], format="%Y-%m-%d", errors="coerce")
    work["Precio"] = pd.to_numeric(work["Precio"], errors="coerce")
    if work["Fecha"].isna().any():
        raise DataQualityError(f"Se detectaron {work['Fecha'].isna().sum()} fechas incorrectas en las series seleccionadas.")
    if work["Precio"].isna().any():
        raise DataQualityError(f"Se detectaron {work['Precio'].isna().sum()} precios faltantes/no numéricos.")
    if not np.isfinite(work["Precio"]).all() or (work["Precio"] <= 0).any():
        raise DataQualityError("Existen precios no finitos, iguales a cero o negativos.")
    if not work["Fecha"].dt.day.eq(1).all():
        raise DataQualityError("Se encontraron fechas que no corresponden al primer día del mes.")
    if work.duplicated(["Producto", "Fecha"]).any():
        raise DataQualityError("Existen registros duplicados para el mismo producto y mes.")

    start = pd.Timestamp("1998-01-01")
    # El historial arranca en 1998, pero puede crecer si el MAGA publica meses nuevos.
    work = work.loc[work["Fecha"] >= start].copy()
    cutoffs = work.groupby("Producto")["Fecha"].max()
    if len(cutoffs) != 3 or cutoffs.nunique() != 1:
        raise DataQualityError("Los tres productos deben tener el mismo mes final observado.")
    end = cutoffs.iloc[0]
    if end < pd.Timestamp("2026-07-01"):
        raise DataQualityError("El archivo termina antes del corte validado en la Fase 2 (julio 2026).")
    expected = pd.date_range(start, end, freq="MS")
    for producto in PRODUCTOS:
        found = pd.DatetimeIndex(work.loc[work["Producto"].eq(producto), "Fecha"].sort_values())
        if not found.equals(expected):
            missing = expected.difference(found)
            raise DataQualityError(f"La serie de {NOMBRES[producto]} está incompleta: {len(missing)} meses faltantes.")

    work = work.sort_values(["Producto", "Fecha"]).reset_index(drop=True)
    work["Anio"] = work["Fecha"].dt.year
    work["Mes"] = work["Fecha"].dt.month
    work["Periodo"] = work["Fecha"].dt.strftime("%Y-%m")
    return work[COLUMNAS + ["Anio", "Mes", "Periodo"]]


def validar_preparados(df: pd.DataFrame) -> pd.DataFrame:
    """Valida el CSV preparado por el Notebook 01 (sin alterar el original)."""
    return _normalizar_datos(df, desde_zip=False)


# El ZIP debe traer un solo CSV mensual; primero lo abrimos y luego aplicamos los filtros.
def preparar_zip(contenido: bytes, limite_mb: int = 30) -> pd.DataFrame:
    """Carga el ZIP mensual sin extraer rutas ni permitir archivos demasiado grandes."""
    if len(contenido) > limite_mb * 1024 * 1024:
        raise DataQualityError(f"El ZIP supera el límite de {limite_mb} MB.")
    try:
        with ZipFile(BytesIO(contenido)) as arc:
            items = [i for i in arc.infolist() if not i.is_dir() and i.filename.lower().endswith('.csv')]
            if len(items) != 1:
                raise DataQualityError("El ZIP debe contener exactamente un CSV de precios mensuales.")
            if items[0].file_size > limite_mb * 1024 * 1024:
                raise DataQualityError("El CSV sin comprimir excede el tamaño admitido.")
            with arc.open(items[0]) as csv:
                df = pd.read_csv(csv, encoding="utf-8-sig", low_memory=False)
    except (BadZipFile, UnicodeError) as exc:
        raise DataQualityError("El archivo no es un ZIP CSV válido del MAGA.") from exc
    return _normalizar_datos(df, desde_zip=True)


# A cada producto le sacamos el cambio frente al mes anterior y el promedio de los últimos 12 meses.
def preparar_series(datos: pd.DataFrame) -> pd.DataFrame:
    base = datos.copy()
    base["Producto_corto"] = base["Producto"].map(NOMBRES)
    base = base.sort_values(["Producto_corto", "Fecha"]).reset_index(drop=True)
    grupo = base.groupby("Producto_corto")["Precio"]
    base["Cambio_pct"] = grupo.pct_change(fill_method=None) * 100
    base["Cambio_abs_pct"] = base["Cambio_pct"].abs()
    base["Media_movil_12"] = grupo.transform(lambda s: s.rolling(12, min_periods=12).mean())
    return base


# De aquí salen los resúmenes, los patrones por mes y las relaciones entre los productos.
def calcular_eda(series: pd.DataFrame) -> dict:
    resumen = (series.groupby("Producto_corto")["Precio"].agg(
        Meses="size", Media="mean", Mediana="median", Minimo="min", Maximo="max", Desviacion="std",
        Inicial="first", Final="last").reset_index())
    resumen["Variacion_periodo_pct"] = (resumen["Final"] / resumen["Inicial"] - 1) * 100
    variabilidad = (series.groupby("Producto_corto").agg(
        Cambios=("Cambio_pct", "count"), Cambio_medio_pct=("Cambio_pct", "mean"),
        Desviacion_pct=("Cambio_pct", "std"),
        Cambio_absoluto_medio_pct=("Cambio_abs_pct", "mean"),
        Frecuencia_20pct=("Cambio_abs_pct", lambda v: 100 * (v >= 20).sum() / v.count())).reset_index())
    estacionalidad = series.groupby(["Producto_corto", "Mes"])["Cambio_pct"].agg(
        Meses="count", Mediana_pct="median", Media_pct="mean").reset_index()
    extremos = (series.dropna(subset=["Cambio_pct"]).sort_values("Cambio_abs_pct", ascending=False)
               .groupby("Producto_corto").head(5)
               .sort_values(["Producto_corto", "Cambio_abs_pct"], ascending=[True, False])
               [["Producto_corto", "Fecha", "Precio", "Cambio_pct", "Medida"]].reset_index(drop=True))
    cambios = series.pivot(index="Fecha", columns="Producto_corto", values="Cambio_pct")
    corr = cambios[ORDEN].corr(method="spearman")
    # Para comparar años completos, dejamos fuera el año que todavía no tenga sus 12 meses.
    full_end = series["Fecha"].max().year - (0 if series["Fecha"].max().month == 12 else 1)
    base = series[series["Anio"].between(1999, full_end)]
    perfiles = (base.groupby(["Producto_corto", "Anio"]).agg(
        Meses=("Cambio_pct", "count"), Cambio_abs_medio_pct=("Cambio_abs_pct", "mean"),
        Desv_cambios_pct=("Cambio_pct", "std"), Mediana_cambio_pct=("Cambio_pct", "median")
    ).reset_index())
    if len(perfiles) < 15 or not perfiles["Meses"].eq(12).all():
        raise DataQualityError("No hay suficientes años completos para identificar los grupos.")
    rasgos = ["Cambio_abs_medio_pct", "Desv_cambios_pct", "Mediana_cambio_pct"]
    X = StandardScaler().fit_transform(perfiles[rasgos])
    pruebas = []
    for k in range(2, min(6, len(perfiles) - 1)):
        tags = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(X)
        pruebas.append((k, silhouette_score(X, tags), np.bincount(tags).min()))
    prueba = pd.DataFrame(pruebas, columns=["k", "Silueta", "Grupo_minimo"])
    opciones = prueba.loc[prueba["Grupo_minimo"] >= 5]
    eleccion = (opciones if not opciones.empty else prueba).sort_values(
        ["Silueta", "k"], ascending=[False, True]).iloc[0]
    k = int(eleccion["k"])
    perfiles["Grupo"] = KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(X) + 1
    centros = (perfiles.groupby("Grupo")[rasgos].median().round(2))
    centros["Observaciones"] = perfiles.groupby("Grupo").size()
    centros = centros.reset_index()
    orden_g = centros.sort_values("Cambio_abs_medio_pct")["Grupo"].to_list()
    nombres_g = {v: ("Menor variabilidad" if i == 0 else "Mayor variabilidad" if i == len(orden_g) - 1 else "Variabilidad intermedia") for i, v in enumerate(orden_g)}
    perfiles["Perfil"] = perfiles["Grupo"].map(nombres_g)
    centros["Perfil"] = centros["Grupo"].map(nombres_g)
    return dict(estadisticas=resumen, variabilidad=variabilidad, estacionalidad=estacionalidad,
                fluctuaciones=extremos, correlaciones=corr, grupos=perfiles, perfiles_grupos=centros,
                seleccion_grupos=prueba)


# Para estimar un mes usamos precios anteriores y dos variables que representan el calendario.
def generar_matriz_modelo(series: pd.DataFrame) -> pd.DataFrame:
    partes = []
    for _, p in series.groupby("Producto_corto", sort=False):
        d = p.sort_values("Fecha").copy()
        for lag in REZAGOS:
            d[f"lag_{lag}"] = d["Precio"].shift(lag)
        ang = 2 * np.pi * (d["Mes"] - 1) / 12
        d["mes_sin"], d["mes_cos"] = np.sin(ang), np.cos(ang)
        partes.append(d)
    return pd.concat(partes, ignore_index=True).dropna(subset=["lag_12"]).reset_index(drop=True)


# Comparamos el precio real con el estimado para medir cuánto se equivocó el modelo.
def metricas(y, pron) -> tuple[float, float, float]:
    real, estimado = np.asarray(y, dtype=float), np.asarray(pron, dtype=float)
    return (float(mean_absolute_error(real, estimado)),
            float(np.sqrt(mean_squared_error(real, estimado))),
            float(100 * np.mean(np.abs(real - estimado) / real)))


# Al proyectar varios meses, el siguiente cálculo puede necesitar lo que estimamos en el anterior.
def pronosticar_recursivo(modelo, precios: np.ndarray, siguiente_mes: pd.Timestamp, meses: int, variables: list[str]):
    historial = list(np.asarray(precios, dtype=float))
    resultado = []
    for paso in range(meses):
        fecha = pd.Timestamp(siguiente_mes) + pd.DateOffset(months=paso)
        entrada = {f"lag_{i}": historial[-i] for i in REZAGOS}
        angulo = 2 * np.pi * (fecha.month - 1) / 12
        entrada.update(mes_sin=np.sin(angulo), mes_cos=np.cos(angulo))
        estimado = float(modelo.predict(pd.DataFrame([entrada])[variables])[0])
        resultado.append((fecha, estimado))
        historial.append(estimado)
    return resultado


# Probamos cuatro combinaciones de variables con 2022 y 2023 antes de escoger una.
def calcular_modelo(series: pd.DataFrame) -> dict:
    modelables = generar_matriz_modelo(series)
    folds = [("2022", "2021-12-01", "2022-01-01", "2022-12-01"),
             ("2023", "2022-12-01", "2023-01-01", "2023-12-01")]
    filas = []
    for configuracion, variables in CANDIDATOS.items():
        for producto in ORDEN:
            d = modelables[modelables["Producto_corto"].eq(producto)]
            for anio, hasta, desde, fin in folds:
                train = d[d["Fecha"].le(hasta)]
                val = d[d["Fecha"].between(desde, fin)]
                if len(val) != 12 or len(train) < 48:
                    raise DataQualityError("Faltan observaciones para validar los períodos 2022 y 2023.")
                y = LinearRegression().fit(train[variables], train["Precio"]).predict(val[variables])
                mae = mean_absolute_error(val["Precio"], y)
                ref = mean_absolute_error(val["Precio"], val["lag_1"])
                filas.append((configuracion, producto, anio, mae, ref, mae / ref, len(variables)))
    validacion = pd.DataFrame(filas, columns=["Configuracion", "Producto", "Anio", "MAE_Q", "MAE_referencia_Q", "Razon_MAE", "Variables"])
    comp = (validacion.groupby("Configuracion").agg(
        Razon_MAE_media=("Razon_MAE", "mean"), Variables=("Variables", "first")
    ).sort_values(["Razon_MAE_media", "Variables"]).reset_index())
    min_razon = comp["Razon_MAE_media"].min()
    elegido = comp.loc[comp["Razon_MAE_media"].le(min_razon + .01)].sort_values(
        ["Variables", "Razon_MAE_media"]).iloc[0]["Configuracion"]
    variables = CANDIDATOS[elegido]
    # Luego comprobamos cómo funciona con meses desde 2024, que no entraron al entrenamiento.
    filas_pred = []
    for producto in ORDEN:
        d = modelables[modelables["Producto_corto"].eq(producto)]
        train = d[d["Fecha"].le("2023-12-01")]
        test = d[d["Fecha"].ge("2024-01-01")]
        reg = LinearRegression().fit(train[variables], train["Precio"])
        pred = reg.predict(test[variables])
        for (_, r), val in zip(test.iterrows(), pred):
            filas_pred.append((producto, r["Medida"], r["Fecha"], r["Precio"], val, r["lag_1"]))
    predic = pd.DataFrame(filas_pred, columns=["Producto", "Medida", "Fecha", "Precio_real_Q", "Precio_estimado_Q", "Referencia_Q"])
    predic["Error_Q"] = predic["Precio_real_Q"] - predic["Precio_estimado_Q"]
    predic["Error_abs_Q"] = predic["Error_Q"].abs()
    res = []
    for producto in ORDEN:
        d = predic[predic["Producto"].eq(producto)]
        mae, rmse, mape = metricas(d["Precio_real_Q"], d["Precio_estimado_Q"])
        maer, rmser, maper = metricas(d["Precio_real_Q"], d["Referencia_Q"])
        res.append((producto, d["Medida"].iloc[0], len(d), mae, maer, rmse, rmser, mape, maper, 100 * (1 - mae / maer)))
    metrics = pd.DataFrame(res, columns=["Producto", "Unidad", "Meses", "MAE_Q", "MAE_referencia_Q", "RMSE_Q", "RMSE_referencia_Q", "MAPE_pct", "MAPE_referencia_pct", "Mejora_MAE_pct"])

    # También miramos cómo cambia el error si adelantamos la predicción de uno a cinco meses.
    filas_h = []
    last = series["Fecha"].max()
    for producto in ORDEN:
        d = modelables[modelables["Producto_corto"].eq(producto)]
        serie = series[series["Producto_corto"].eq(producto)].set_index("Fecha")["Precio"].sort_index()
        train = d[d["Fecha"].le("2023-12-01")]
        reg = LinearRegression().fit(train[variables], train["Precio"])
        for corte in pd.date_range("2023-12-01", last - pd.offsets.MonthBegin(1), freq="MS"):
            conocido = serie.loc[:corte]
            futuro = pronosticar_recursivo(reg, conocido.to_numpy(), corte + pd.offsets.MonthBegin(1), 5, variables)
            for horizonte, (fecha, estimado) in enumerate(futuro, start=1):
                if fecha > last:
                    break
                filas_h.append((producto, horizonte, fecha, float(serie.loc[fecha]), estimado, float(conocido.iloc[-1])))
    comp_h = pd.DataFrame(filas_h, columns=["Producto", "Horizonte", "Fecha", "Precio_real_Q", "Precio_estimado_Q", "Referencia_Q"])
    comp_h["Error_abs_Q"] = (comp_h["Precio_real_Q"] - comp_h["Precio_estimado_Q"]).abs()
    comp_h["Error_referencia_Q"] = (comp_h["Precio_real_Q"] - comp_h["Referencia_Q"]).abs()
    comp_h["Error_pct"] = 100 * comp_h["Error_abs_Q"] / comp_h["Precio_real_Q"]
    horizontes = (comp_h.groupby(["Producto", "Horizonte"], as_index=False).agg(
        Meses=("Fecha", "size"), MAE_Q=("Error_abs_Q", "mean"),
        MAE_referencia_Q=("Error_referencia_Q", "mean"), MAPE_pct=("Error_pct", "mean")))
    horizontes["Mejora_MAE_pct"] = 100 * (1 - horizontes["MAE_Q"] / horizontes["MAE_referencia_Q"])

    # Para el pronóstico final sí usamos todos los precios reales disponibles hasta el último corte.
    next_date = last + pd.offsets.MonthBegin(1)
    futuro_filas = []
    for producto in ORDEN:
        d = modelables[modelables["Producto_corto"].eq(producto)]
        reg = LinearRegression().fit(d[variables], d["Precio"])
        historial = series[series["Producto_corto"].eq(producto)].sort_values("Fecha")
        for paso, (fecha, val) in enumerate(pronosticar_recursivo(reg, historial["Precio"].to_numpy(), next_date, 5, variables), start=1):
            futuro_filas.append((producto, historial["Medida"].iloc[0], fecha, paso, val))
    pronosticos = pd.DataFrame(futuro_filas, columns=["Producto", "Medida", "Fecha", "Horizonte", "Estimacion_Q"])
    if (pronosticos["Estimacion_Q"] <= 0).any() or not np.isfinite(pronosticos["Estimacion_Q"]).all():
        raise DataQualityError("El modelo produjo predicciones inválidas. Se requiere revisión antes de mostrarlas.")
    return dict(configuracion=elegido, variables=variables, validacion=validacion,
                comparacion=comp, predicciones=predic, metricas=metrics,
                horizontes=horizontes, comparacion_horizontes=comp_h, pronosticos=pronosticos)


# Este es el recorrido completo: validar los datos, sacar los indicadores y ejecutar el modelo.
def ejecutar_todo(preparados: pd.DataFrame) -> dict:
    """No guarda nada ni modifica los archivos originales."""
    datos = validar_preparados(preparados)
    series = preparar_series(datos)
    eda = calcular_eda(series)
    modelo = calcular_modelo(series)
    return {"datos": datos, "series": series, "eda": eda, "modelo": modelo, "corte": datos["Fecha"].max()}


# Preparamos cada resultado como CSV para descargarlo sin modificar los archivos de origen.
def archivos_para_descarga(resultado: dict) -> dict[str, bytes]:
    """Entrega fuentes, hallazgos y predicciones con fecha de corte explícita."""
    csvs = {"01_datos_preparados.csv": resultado["datos"]}
    csvs.update({f"02_{k}.csv": v.reset_index() if k == 'correlaciones' else v
                 for k, v in resultado["eda"].items() if isinstance(v, pd.DataFrame)})
    csvs.update({f"03_{k}.csv": v for k, v in resultado["modelo"].items() if isinstance(v, pd.DataFrame)})
    files = {}
    for name, table in csvs.items():
        copy = table.copy()
        for column in copy.columns:
            if pd.api.types.is_datetime64_any_dtype(copy[column]):
                copy[column] = copy[column].dt.strftime('%Y-%m-%d')
        files[name] = copy.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')
    return files
