# Observatorio de precios agrícolas — MAGA

**Proyecto académico · Fase 3: Despliegue de resultados**  
Maestría en Tecnologías de la Información y la Comunicación · Universidad de San Carlos de Guatemala  
Curso: Análisis de la Información

Aplicación interactiva para consultar el comportamiento histórico de los precios mayoristas de tres productos agrícolas en el mercado La Terminal, Guatemala. El tablero reúne los hallazgos del análisis exploratorio, las predicciones del modelo estadístico y sus principales limitaciones.

El proyecto utiliza **Python, Streamlit y Plotly**. Los datos proceden del Sistema de Información de Mercados del Ministerio de Agricultura, Ganadería y Alimentación (MAGA).

## Alcance del estudio

Se analizan registros **mensuales** de tres productos, conservando las presentaciones comerciales utilizadas por el MAGA:

| Producto | Presentación |
|---|---|
| Tomate de cocina, grande, de primera | Caja de 45–50 lb |
| Papa Loman, lavada, grande, de primera | Quintal |
| Chile pimiento, grande, de primera | Caja de 90–100 unidades |

La base de referencia contiene **1,029 observaciones**, distribuidas en **343 meses por producto**, desde enero de 1998 hasta julio de 2026. Los valores están expresados en quetzales (GTQ).

Las comparaciones entre productos se realizan mediante indicadores porcentuales. Los precios nominales no son directamente comparables porque corresponden a unidades comerciales distintas.

## Contenido del dashboard

| Sección | Información presentada |
|---|---|
| **Panorama** | Evolución mensual, media móvil, indicadores generales y selección de períodos |
| **Comportamiento** | Variabilidad, cambios destacados, patrones por mes, correlaciones y perfiles anuales |
| **Predicciones** | Precios observados frente a estimados, errores del modelo y proyecciones a cinco meses |
| **Metodología** | Procedimiento de análisis, alcance, conclusiones, recomendaciones y lecciones aprendidas |

Los filtros permiten explorar productos y períodos históricos. Las métricas predictivas mantienen su propio período de evaluación y no se recalculan al cambiar los filtros visuales.

## Modelo predictivo

Se utiliza una **Regresión Lineal Múltiple independiente para cada producto**, con precios de meses anteriores y variables de calendario. La selección de variables compara cuatro configuraciones mediante validación cronológica de 2022 y 2023.

Para la base original, la configuración seleccionada incorpora precios de **1, 2, 3, 6 y 12 meses anteriores**, junto con dos variables que representan el mes del año.

La evaluación retrospectiva de un mes comprende **enero de 2024 a julio de 2026**. Se utilizan las métricas MAE, RMSE y MAPE, además de una referencia sencilla: conservar el precio del mes anterior. También se examinan errores para horizontes de uno a cinco meses.

Las proyecciones se generan desde el último mes observado y se identifican de forma separada de los registros oficiales. Una predicción a varios meses puede utilizar estimaciones previas como entradas, por lo que su incertidumbre aumenta.

**Consideración importante:** durante la validación de 2022–2023 el modelo no superó, en promedio, a la referencia sencilla. Su desempeño varía entre productos, períodos y horizontes. Las estimaciones no representan precios oficiales ni constituyen recomendaciones automáticas de compra o venta.

## Estructura del repositorio

```text
.
├── app.py                         # Interfaz y visualizaciones de Streamlit
├── pipeline.py                    # Preparación, análisis y modelo estadístico
├── data/
│   ├── precios_preparados.csv      # Base mensual utilizada por la aplicación
│   ├── metricas_fase2.csv          # Resultados de referencia del modelo
│   ├── validacion_fase2.csv
│   ├── proyecciones_fase2.csv
│   └── evaluacion_horizontes_fase2.csv
├── tests/
│   └── test_pipeline.py           # Pruebas de integridad y reproducción
├── .github/workflows/tests.yml    # Ejecución automática de pruebas
├── .streamlit/config.toml         # Configuración visual
├── .streamlit/secrets.toml.example
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Ejecución local

Se requiere Python 3.11 o 3.12.

```bash
python -m venv .venv
source .venv/bin/activate       # macOS o Linux
pip install -r requirements.txt
streamlit run app.py
```

En Windows PowerShell, el entorno virtual se activa con `.venv\Scripts\Activate.ps1`.

La aplicación se abre en la dirección local proporcionada por Streamlit, habitualmente `http://localhost:8501`.

## Despliegue en Streamlit Community Cloud

El repositorio está organizado para desplegarse directamente desde la rama principal:

| Parámetro | Valor |
|---|---|
| Repositorio | `JavsKrow/-MTIC-ANALISIS_PROY_F3` |
| Rama | `main` |
| Archivo principal | `app.py` |
| Versión de Python | `3.12` |

Las dependencias están declaradas en `requirements.txt`. El despliegue se realiza desde [Streamlit Community Cloud](https://share.streamlit.io/), mediante la conexión del repositorio de GitHub. Para la consulta pública no es necesario configurar credenciales de administración.

## Actualización de información

El tablero admite la incorporación de un nuevo **ZIP de precios mensuales del MAGA**, mediante una función administrativa con acceso restringido.

El proceso:

1. Selecciona los registros de los tres productos y sus presentaciones comerciales.
2. Valida estructura, fechas, precios, duplicados y continuidad mensual.
3. Recalcula indicadores, relaciones y agrupaciones.
4. Ejecuta nuevamente el procedimiento predictivo y genera estimaciones desde el último mes observado.
5. Permite descargar los datos procesados y los resultados.

**La actualización dentro de la aplicación es temporal y afecta únicamente a la sesión activa.** Para que los datos nuevos queden disponibles públicamente, debe reemplazarse el archivo `data/precios_preparados.csv` por el CSV validado y registrar el cambio en GitHub. El siguiente despliegue utilizará esa base.

La función administrativa está oculta en la navegación pública. Para habilitarla se configura `ADMIN_PASSWORD` en los secretos de Streamlit o `MAGA_ADMIN_PASSWORD` como variable de entorno local. El acceso se realiza mediante la dirección de la aplicación seguida de `?admin=1` y requiere la contraseña correspondiente. El parámetro de la URL no sustituye la autenticación. No deben almacenarse contraseñas en el repositorio.

El tablero no consulta automáticamente nuevas publicaciones del MAGA. La frecuencia de actualización depende de la disponibilidad de datos oficiales y de la incorporación de una nueva versión validada.

## Pruebas

Las pruebas comprueban la integridad de la muestra, la concordancia de las principales métricas con la Fase 2, la validación de registros incorrectos y el desplazamiento de las proyecciones al agregar un mes de información.

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests/test_pipeline.py
```

El flujo de GitHub Actions ejecuta estas pruebas en cambios enviados a `main` y en solicitudes de integración.

## Limitaciones

- El estudio se restringe a **La Terminal**, tres productos y precios **mayoristas mensuales**; no representa el precio al consumidor ni todos los mercados de Guatemala.
- Los indicadores de asociación y estacionalidad describen comportamientos históricos; no demuestran relaciones causales.
- El modelo se basa en precios anteriores y calendario. No incorpora directamente variables climáticas, producción, demanda o costos logísticos.
- No se han estimado intervalos de predicción calibrados. Las cifras futuras deben interpretarse como referencias sujetas a error.
- Las actualizaciones requieren validación y publicación de los nuevos datos; no constituyen un servicio de precios en tiempo real.

## Fuentes y documentación

- [MAGA — Sistema de Información de Mercados, datos abiertos](https://precios.maga.gob.gt/otros/datos-abiertos/)
- [Streamlit — Documentación](https://docs.streamlit.io/)
- [Plotly — Python](https://plotly.com/python/)
- [Scikit-learn — Regresión lineal](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- Hyndman, R. J., y Athanasopoulos, G. (2021). [*Forecasting: Principles and Practice*](https://otexts.com/fpp3/), 3.ª edición.

Este repositorio corresponde al componente de visualización y despliegue de resultados del proyecto académico. El alcance metodológico, la interpretación de hallazgos y la declaración de herramientas utilizadas se desarrollan en el informe de la Fase 3.
