# MAGA · Observatorio de precios agrícolas

**Proyecto de Análisis de la Información · Fase 3**  
Maestría en Tecnologías de la Información y la Comunicación — USAC

Aplicación interactiva en **Streamlit + Plotly** para contar la historia del comportamiento de los precios mayoristas de tomate, papa Loman y chile pimiento en el mercado **La Terminal** (Guatemala). Conserva el alcance, las unidades comerciales y la metodología de las Fases 1 y 2.

## Lo que incluye

| Sección | Contenido | Relación con los objetivos |
|---|---|---|
| **Panorama** | Historia mensual, media móvil, KPI y comparaciones en índice base 100 | Evolución histórica |
| **Comportamiento** | Volatilidad, frecuencia de cambios, heatmap estacional, correlaciones y K-means | Variación, patrones, relaciones y perfiles |
| **Predicciones** | Regresión Lineal Múltiple, evaluación temporal, línea observado/proyectado, MAPE según horizonte | Capacidad de estimación y límites |
| **Metodología** | Alcance, conclusiones responsables, recomendaciones y cinco lecciones | Comunicación y discusión de resultados |

La app tiene filtros de producto y de años. Este repositorio está dedicado exclusivamente al dashboard de la Fase 3, sin modificar el repositorio académico de la Fase 2. Los filtros de historia **no modifican** las métricas fijas de la evaluación cronológica del modelo; cuando se carga un nuevo archivo validado, las métricas se recalculan de manera explícita.

## 1. Ejecutar en tu equipo

Requiere Python 3.11 o 3.12 y conexión a Internet para instalar dependencias la primera vez.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

pip install -r requirements.txt
streamlit run app.py
```

Abre la dirección que indica Streamlit, normalmente `http://localhost:8501`.

**Vista previa sin instalación:** se entrega como archivo HTML independiente en Google Drive (no se publica dentro del repositorio para evitar duplicar datos y archivos grandes). Contiene las cifras originales, permite recorrer las secciones, elegir productos y modificar el período, pero no procesa archivos nuevos. La versión completa es `app.py`.

## 2. Publicar en Streamlit Community Cloud

1. Utiliza el repositorio que ya creaste: **[`JavsKrow/-MTIC-ANALISIS_PROY_F3`](https://github.com/JavsKrow/-MTIC-ANALISIS_PROY_F3)**. No necesitas crear otro.
2. Descomprime `MAGA_Fase3_JavsKrow_Streamlit.zip` y sube **su contenido al nivel raíz** del repositorio existente (debe verse `app.py` directamente al abrir la página principal de GitHub, no dentro de otra carpeta). También puedes hacerlo con Git desde la terminal.
3. Entra a [share.streamlit.io](https://share.streamlit.io/) con GitHub y selecciona **Create app → Yup, I have an app**.
4. Configura estos valores:
   - **Repository:** `JavsKrow/-MTIC-ANALISIS_PROY_F3`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Python:** `3.12`
5. Deja **Secrets vacío** para desplegar inicialmente el dashboard público en modo consulta, sin activar carga administrativa de datos. Tras el primer despliegue, verifica las cuatro secciones, los filtros y los resultados con corte a **julio de 2026**.

**Seguridad y publicación:** no publiques contraseñas ni tokens en GitHub. La autenticación administrativa se configura posteriormente en Streamlit Cloud > Settings > Secrets. Mantén `.streamlit/secrets.toml` excluido, como indica `.gitignore`.

**Repositorio público:** los datos del MAGA son públicos. Nunca introduzcas contraseñas reales en GitHub. Mantén `.streamlit/secrets.toml` fuera del repositorio.

El despliegue necesita una autorización inicial del dueño de la cuenta. Con las herramientas actuales de este chat no se puede realizar el inicio de sesión o la publicación final por ti.

## 3. Actualizar los resultados con un nuevo ZIP del MAGA

La app incorpora una actualización **protegida por contraseña**, diferente de los filtros públicos:

1. Configura en los **Secrets** de Streamlit Community Cloud el valor `ADMIN_PASSWORD` usando una contraseña larga, única y privada. En local puedes definir `MAGA_ADMIN_PASSWORD` como variable de entorno.
2. Abre la app, entra en **Actualización controlada** y escribe la clave.
3. Sube el **ZIP CSV mensual oficial** del MAGA. El sistema valida los tres productos, sus unidades, fechas, precios, continuidad y duplicados **antes** de recalcular.
4. Tras aprobarse la validación, la app recalcula estadísticas, patrones, correlaciones, grupos, métricas y predicciones de cinco meses desde el **último mes observado**.
5. Descarga el ZIP de resultados. **Importante:** esta actualización es solo para tu sesión. Para actualizar la app pública de forma permanente reemplaza `data/precios_preparados.csv` en el repositorio con `01_datos_preparados.csv` generado y publícalo mediante GitHub.

### ¿Por qué no se guardan automáticamente los cambios públicos?

Community Cloud no garantiza la persistencia de los archivos locales de la aplicación. Además, permitir una carga pública sin autenticación generaría riesgos de integridad. La publicación permanente se realiza mediante el repositorio, con revisión humana. Esta decisión hace que la app sea reproducible y segura para compartir.

Si deseas una actualización **totalmente automática**, se puede incorporar una etapa posterior con GitHub Actions o almacenamiento persistente, pero requiere credenciales, programación y controles adicionales. **No se anuncia como tiempo real**: el ritmo de datos depende de la publicación oficial del MAGA.

## 4. Integridad y trazabilidad

- Datos originales de referencia: **enero de 1998 a julio de 2026**, **1,029 observaciones** (343 por producto).
- Moneda: **GTQ**, actor **Mayorista**, periodicidad **Mensual**, mercado **La Terminal**.
- **Tomate:** caja de 45–50 lb; **papa Loman:** quintal; **chile pimiento:** caja de 90–100 unidades.
- Los datos observados y las estimaciones se distinguen visualmente y nunca se combinan como si fueran observaciones.
- La regresión usa rezagos de 1, 2, 3, 6 y 12 meses más `mes_sin` y `mes_cos`, tras comparar cuatro configuraciones mediante validación cronológica de 2022–2023.
- Las métricas originales se evaluaron de enero de 2024 a julio de 2026 contra la referencia de conservar el último precio conocido.
- Se comprueba retrospectivamente la precisión para horizontes de 1–5 meses.
- K-means agrupa perfiles **producto-año** completos; el valor de Spearman describe asociación, no causalidad.

**Advertencia:** durante la validación 2022–2023, el modelo elegido no superó en promedio a la referencia sencilla. Los errores de un mes no son representativos de todos los horizontes. No hay intervalos de confianza calibrados y no se incluyen variables climáticas ni logísticas. No utilizar los pronósticos como cotizaciones oficiales ni como recomendaciones automáticas de compra/venta.

## 5. Pruebas y estructura

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests/test_pipeline.py
```

Se comprueba la concordancia con las métricas y predicciones originales de Fase 2, la calidad de fechas y precios, la detección de duplicados y una actualización simulada hasta agosto de 2026.

```text
-MTIC-ANALISIS_PROY_F3/
├── app.py                     # Dashboard completo en Streamlit
├── pipeline.py                # Preparación, EDA, K-means y regresión
├── data/
│   ├── precios_preparados.csv  # Base pública validada (corte julio 2026)
│   ├── metricas_fase2.csv      # Archivo de verificación
│   └── ...                     # Referencias predictivas de la Fase 2
├── tests/test_pipeline.py     # Pruebas reproducibles
├── requirements.txt
├── .streamlit/config.toml
├── .streamlit/secrets.toml.example
├── requirements-dev.txt        # pytest, solo para pruebas locales
└── README.md
```

## Fuentes

- [MAGA — Sistema de Información de Mercados / datos abiertos](https://precios.maga.gob.gt/otros/datos-abiertos/)
- [Documentación oficial de Streamlit](https://docs.streamlit.io/)
- [Documentación oficial de Plotly](https://plotly.com/python/)
- [scikit-learn: LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
- [Hyndman y Athanasopoulos, *Forecasting: Principles and Practice*](https://otexts.com/fpp3/)

---

**Declaración de responsabilidad:** desarrollo académico basado en datos oficiales. Las conclusiones, limitaciones, fuentes y cambios del modelo deben revisarse antes de cualquier uso fuera de esta investigación.
