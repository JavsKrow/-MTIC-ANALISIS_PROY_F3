"""Pruebas de regresión de resultados del proyecto de la Fase 2."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline import DataQualityError, ejecutar_todo, preparar_zip, validar_preparados, PRODUCTOS

ROOT = Path(__file__).resolve().parents[1]


# Se reutiliza la misma base durante las pruebas para comparar resultados de forma consistente.
@pytest.fixture(scope="module")
def original():
    return pd.read_csv(ROOT / "data" / "precios_preparados.csv")


@pytest.fixture(scope="module")
def result(original):
    return ejecutar_todo(original)


# Estas pruebas confirman que la muestra y los cálculos siguen coincidiendo con la Fase 2.
def test_misma_muestra_del_estudio(result):
    df=result["datos"]
    assert len(df)==1029
    assert df["Producto"].nunique()==3
    assert df.groupby("Producto").size().eq(343).all()
    assert df["Fecha"].max()==pd.Timestamp("2026-07-01")


def test_estadisticas_y_variabilidad_del_notebook(result):
    for name, expected in [("estadisticas", "02_estadisticas.csv"), ("variabilidad", "02_variabilidad.csv")]:
        # Resultado comparable mediante valores verificados de la Fase 2.
        d = result["eda"][name].set_index("Producto_corto")
        if name == "estadisticas":
            assert d.loc["Tomate", "Meses"] == 343
            assert np.isclose(d.loc["Tomate", "Media"], 111.907872)
            assert np.isclose(d.loc["Papa Loman", "Media"], 193.699242)
        else:
            assert np.isclose(d.loc["Tomate", "Cambio_absoluto_medio_pct"], 27.529825)
            assert np.isclose(d.loc["Chile pimiento", "Frecuencia_20pct"], 48.245614)
    centros=result["eda"]["perfiles_grupos"]
    assert centros["Observaciones"].sum()==81
    assert sorted(centros["Observaciones"].tolist())==[22,59]


def test_modelo_identico_a_fase_dos(result):
    m = result["modelo"]
    assert m["configuracion"] == "D · Medio plazo"
    assert m["variables"] == ["lag_1", "lag_2", "lag_3", "lag_6", "lag_12", "mes_sin", "mes_cos"]
    original = pd.read_csv(ROOT / "data" / "metricas_fase2.csv")
    p = m["metricas"].set_index("Producto")
    r = original.set_index("Producto")
    for col in ["MAE_Q", "RMSE_Q", "MAPE_pct", "Mejora_MAE_pct"]:
        assert np.allclose(p.loc[r.index,col],r[col],atol=1e-9), col
    original_futuro=pd.read_csv(ROOT/"data"/"proyecciones_fase2.csv")
    pred=m["pronosticos"].sort_values(["Producto","Horizonte"]).reset_index(drop=True)
    raw=original_futuro.sort_values(["Producto","Horizonte"]).reset_index(drop=True)
    assert np.allclose(pred["Estimacion_Q"],raw["Estimacion_Q"],atol=1e-9)
    assert m["horizontes"].groupby("Horizonte")["Meses"].min().to_list()==[31,30,29,28,27]


# También se comprueba que los datos incorrectos no pasen a las gráficas ni al modelo.
def test_rechaza_precio_no_numerico(original):
    broken=original.copy()
    broken["Precio"]=broken["Precio"].astype(object)
    broken.loc[0,"Precio"]="no disponible"
    with pytest.raises(DataQualityError,match="faltantes"):
        validar_preparados(broken)


def test_rechaza_fecha_invalida(original):
    broken=original.copy()
    broken.loc[0,"Fecha"]="2026-14-90"
    with pytest.raises(DataQualityError,match="fechas incorrectas"):
        validar_preparados(broken)


def test_rechaza_duplicados(original):
    broken=pd.concat([original,original.iloc[:1]],ignore_index=True)
    with pytest.raises(DataQualityError,match="duplicados"):
        validar_preparados(broken)


def test_rechaza_gaps(original):
    broken=original.iloc[1:].copy()
    with pytest.raises(DataQualityError,match="incompleta"):
        validar_preparados(broken)


# Se agrega un mes de prueba para verificar que las nuevas proyecciones avancen correctamente.
def test_actualizacion_zip_hasta_agosto(original):
    add=original[original["Periodo"].eq("2026-07")].copy()
    add["Fecha"]="2026-08-01"
    add["Periodo"]="2026-08"
    add["Mes"]=8
    add["Precio"]=[float(x)*1.02 for x in add["Precio"]]
    enriched=pd.concat([original,add],ignore_index=True)
    buffer=BytesIO()
    with ZipFile(buffer,"w") as z:
        z.writestr("precios_mensuales.csv",enriched.to_csv(index=False))
    updated=preparar_zip(buffer.getvalue())
    assert updated.groupby("Producto").size().eq(344).all()
    r=ejecutar_todo(updated)
    assert len(r["modelo"]["pronosticos"])==15
    assert set(r["modelo"]["pronosticos"]["Fecha"].dt.strftime("%Y-%m"))=={
        "2026-09","2026-10","2026-11","2026-12","2027-01"
    }
    assert r["modelo"]["horizontes"].groupby("Horizonte")["Meses"].min().to_list()==[32,31,30,29,28]
