# Proyecto #3 — API de Predicción y Web App · Predict Future Sales

> **Para Claude Code:** este documento es el plan de trabajo de la fase 3. Léelo completo antes de empezar.
> **Primero ejecuta la verificación de la sección 1** en el repositorio de investigación y reporta el resultado; no
> crees repositorios nuevos hasta que el usuario confirme. Después avanza **una fase a la vez**, en orden
> (Fase A → B → C → D). Al terminar cada fase, ejecuta sus pruebas, muestra el resultado y espera confirmación del
> usuario antes de pasar a la siguiente.

- **Curso:** Product Development — Maestría en Business Intelligence
- **Equipo:** Jorge Perez (`Jorge25001019`) · Liza Alvarado (`lizaalvarado`)
- **Repositorio de investigación (Proyectos #1 y #2):** https://github.com/lizaalvarado/proyecto_product_development
- **Repositorios nuevos:** `predict_future_sales_api` y `predict_future_sales_webapp`. **La cuenta de GitHub donde se
  publican la indicará el usuario**; preguntarla antes de crear los remotos.
- **Enunciado:** `references/Proyecto_3_API_WebApp_Predict_Future_Sales.pdf` (guardar ahí el PDF)
- **Modelo ganador del Proyecto #2:** `LGBMRegressor` · RMSE de validación **0.8087** · RMSE público en Kaggle
  **0.90107** · archivo `models/full_pipeline.pkl`

---

## 0. Objetivo, arquitectura y reglas generales

**Objetivo:** poner el modelo del Proyecto #2 a disposición de un equipo de negocio mediante:

1. Una **API de predicción** (FastAPI + Uvicorn + Pydantic, puerto **8000**) que carga `full_pipeline.pkl` una sola vez
   y predice `item_cnt_month` para uno o varios pares tienda-producto.
2. Una **web app** (Streamlit + Plotly + pandas + requests, puerto **8501**) con un **Dashboard** de analítica de ventas
   y una sección de **Predicción** que consume la API.

```
Repositorio de investigación ──(full_pipeline.pkl + archivos exportados)──┐
                                                                          ▼
        Web app (Streamlit :8501)  ──── HTTP / JSON ────►  API (FastAPI :8000) ── full_pipeline.pkl
        └─ Dashboard: lee data/ (no necesita la API)
        └─ Predicción: arma el JSON y llama a la API
```

**Regla clave del enunciado:** la web app **no carga el modelo**; solo lo usa a través de la API.

### Reglas que aplican a todo el proyecto

1. **Idioma:** código, comentarios, docstrings, textos de la interfaz, README y commits en **español**.
2. **Estilo:** **PEP 8** con líneas de **máximo 79 caracteres**, **tipos** en parámetros y retornos, y **docstrings estilo
   Google**. Revisar con `ruff check .` (o `flake8 --max-line-length 79`) antes de cada commit; agregar la
   herramienta al `requirements-dev.txt` o documentarla en el README.
3. **Dependencias:** versiones fijas (`paquete==x.y.z`) en `requirements.txt`. En la API, las versiones de
   `scikit-learn`, `lightgbm`, `pandas`, `numpy` y `joblib` deben ser **exactamente** las del entorno donde se entrenó
   el `.pkl` (obtenerlas con `pip freeze` en el `.venv` del repositorio de investigación).
4. **Commits pequeños**, con título corto y viñetas en el cuerpo. Ejemplo:
   ```
   Agrega endpoint /predict_one_row

   - Esquema Pydantic de entrada con columnas obligatorias
   - Respuesta con uuid, item_cnt_month y timestamp
   ```
5. **Rutas relativas** con `pathlib` (el equipo trabaja en Windows; nunca rutas absolutas).
6. **Archivos grandes:** GitHub rechaza archivos de más de 100 MB. `sales_train.csv` **no se sube** a ningún repo nuevo.
   Revisar el tamaño de cada `.pkl` y `.parquet` antes de hacer commit.
7. **Predicciones recortadas a [0, 20]**, igual que en el Proyecto #2.

---

## 1. Verificación previa (obligatoria, solo lectura)

Correr en el **repositorio de investigación**, con su `.venv` activo. Presentar al usuario una tabla
`Revisión | Estado (✅ / ⚠️ / ❌) | Detalle` y esperar confirmación.

| # | Revisión | Qué se espera |
|---|---|---|
| 1 | `.pkl` | Existe `models/full_pipeline.pkl`; reportar su tamaño (debe ser < 100 MB) |
| 2 | Carga | `joblib.load("models/full_pipeline.pkl")` funciona e imprime los pasos del `Pipeline` |
| 3 | **Columnas de entrada** | Imprimir `pipeline.feature_names_in_` (o, si no existe, las columnas del `ColumnTransformer`). **Esta lista es el contrato de la API** |
| 4 | Tipos | Para cada columna: tipo (int, float, categórica) y si el pipeline la imputa (puede venir `null`) |
| 5 | Clases propias | Listar las clases de `predict_future_sales.features` que contiene el `.pkl` (`Mapper`, `CategoryMedianImputer`, `Clipper`, …) |
| 6 | Versiones | `pip freeze` de `scikit-learn`, `lightgbm`, `pandas`, `numpy`, `joblib`, `pyarrow` y versión de Python |
| 7 | Prueba de humo | Predecir 5 filas del mes 34 construidas con `build_feature_matrix` y comparar con `submissions/submission.csv` (deben coincidir) |
| 8 | Datos crudos | Están los 5 CSV en `data/raw/` (se necesitan para exportar los datos de la web app) |

**Columnas esperadas** (según `PROYECTO_2_PLAN.md`; **la revisión 3 manda** si hay diferencias):

| Grupo | Columnas |
|---|---|
| Identificadores | `shop_id`, `item_id`, `item_category_id` |
| Atributos (pueden derivarse dentro del `.pkl` con el `Mapper`) | `city`, `shop_type`, `cat_group`, `subcategory` |
| Calendario | `date_block_num`, `month`, `year`, `is_december`, `days_in_month`, `n_weekend_days` |
| Lags del par | `item_cnt_month_lag_1`, `_lag_2`, `_lag_3`, `_lag_6`, `_lag_12` |
| Lags de medias | `item_mean_cnt_lag_1..3`, `shop_mean_cnt_lag_1`, `cat_mean_cnt_lag_1`, `shop_cat_mean_cnt_lag_1`, `city_mean_cnt_lag_1` |
| Precio | `item_avg_price_lag_1`, `delta_price` |
| Ciclo de vida | `item_age`, `pair_age`, `is_new_item`, `months_since_last_sale` |

> ⚠️ **Punto crítico:** el `.pkl` guarda referencias a `predict_future_sales.features`. Si la API no puede importar
> ese módulo **con la misma ruta**, `joblib.load` falla. Solución (Fase B): copiar `predict_future_sales/__init__.py`
> y `predict_future_sales/features.py` al repo de la API, en la misma ruta de paquete, sin cambiar nombres de clases.

---

## 2. Fase A — Exportar artefactos desde el repositorio de investigación

Crear `notebooks/06_export_artifacts.ipynb` (o el script `predict_future_sales/export.py`) en el repo de investigación.
Reutiliza `clean_sales` y `build_feature_matrix`, así los lags se calculan **con el mismo código** del entrenamiento.
Las salidas van a `exports/` (agregar las excepciones necesarias al `.gitignore`).

| Archivo | Destino | Contenido | Uso |
|---|---|---|---|
| `full_pipeline.pkl` | API `models/` | Copia del modelo | Predicción |
| `model_metadata.json` | API `models/` | Columnas obligatorias y su tipo; IDs de tienda, producto y categoría vistos en el entrenamiento; rango (p1–p99, min, max) de cada numérica; rango esperado de la predicción; versión del modelo, RMSE | Validación de tipos y **advertencias en el log** |
| `features_mes34.parquet` | Web app `data/` | Una fila por par de `test.csv` (214,200) con **todas** las columnas de entrada del modelo para `date_block_num = 34`, con *downcast* | **Lags automáticos** en la Predicción |
| `ventas_mensuales.parquet` | Web app `data/` | Ventas agregadas por `date_block_num`, `shop_id`, `item_id`: unidades (`item_cnt_month`) e ingresos (`Σ item_cnt_day × item_price`), más `item_category_id` | Dashboard |
| `catalogo_tiendas.parquet` | Web app `data/` | `shop_id`, `shop_name` (ruso), `city`, `shop_type` | Nombres "ID – nombre" |
| `catalogo_productos.parquet` | Web app `data/` | `item_id`, `item_name`, `item_category_id`, `item_category_name`, `cat_group` | Nombres y búsqueda |
| `valores_tipicos.json` | Web app `data/` | Mediana de numéricas y moda de categóricas; rango de cada variable continua | Valores iniciales y rangos de sliders |

Validaciones antes de cerrar la fase: cada archivo < 100 MB (objetivo: < 25 MB); `features_mes34.parquet` predice lo
mismo que `submission.csv` al pasarlo por el `.pkl`; sin columnas `int64`/`float64` innecesarias.

### Decisión de diseño: lags automáticos (documentarla en ambos README)

- Un *lag* son las ventas del mismo par tienda-producto en meses anteriores (`lag_1` = mes anterior). Son las
  variables más importantes del modelo, pero un usuario de negocio no las conoce de memoria.
- Por eso la web app **no pide los lags**: el usuario elige tienda y producto, y la app toma los lags y las demás
  variables históricas de `features_mes34.parquet`, que se generó con `build_feature_matrix` (el mismo código del
  entrenamiento). Así no hay riesgo de que el usuario o la app calculen los lags de otra manera.
- **Mes a predecir:** noviembre 2015 (`date_block_num = 34`), que es el objetivo de la competencia. Se muestra en el
  formulario como valor fijo. Las variables de calendario (`month = 11`, `year = 2015`, etc.) se derivan de ahí.
- **Tiendas y productos seleccionables:** solo los de `test.csv` (42 tiendas × 5,100 productos). Como `test` es un
  producto cartesiano, cualquier combinación elegida existe en el archivo y nunca se arma una combinación imposible.
- Los lags y variables históricas se **muestran** al usuario (solo lectura) para que entienda la predicción.
- Variables que el usuario **sí puede modificar** (análisis "¿qué pasaría si…?"): precio (`item_avg_price_lag_1`, con
  `delta_price` recalculado en la app) y, si aplica, las que el equipo decida. Cada una con opción **"No disponible"**
  que se envía como `null`.

---

## 3. Fase B — API de predicción (`predict_future_sales_api`)

### 3.1 Estructura

```
predict_future_sales_api/
├── app/
│   ├── __init__.py
│   ├── main.py            # FastAPI: lifespan (carga del modelo), endpoints
│   ├── schemas.py         # Modelos Pydantic de entrada y salida
│   ├── model.py           # Carga del .pkl y función de predicción
│   ├── validation.py      # Advertencias: IDs no vistos, nulos, rangos
│   └── logging_config.py  # Logger hacia logs/api.log
├── predict_future_sales/  # Copia de features.py para poder cargar el .pkl
│   ├── __init__.py
│   └── features.py
├── models/
│   ├── full_pipeline.pkl  # (o instrucciones para descargarlo)
│   └── model_metadata.json
├── tests/
│   └── test_api.py        # pytest + TestClient
├── logs/                  # ignorado por git (dejar .gitkeep)
├── .gitignore             # .venv/, venv/, __pycache__/, logs/*.log, .env
├── requirements.txt
└── README.md
```

### 3.2 Pasos

1. `git init`, `.gitignore`, entorno (`python -m venv .venv`) y `requirements.txt` con versiones fijas: `fastapi`,
   `uvicorn[standard]`, `pydantic`, `joblib`, `scikit-learn`, `lightgbm`, `pandas`, `numpy`, `pyarrow` (si el pipeline
   lo usa), `pytest`, `httpx` (para `TestClient`). Las del pipeline, **iguales** a las de la revisión 6.
2. **Carga única del modelo** con `lifespan` de FastAPI: `joblib.load` al iniciar y guardar en `app.state`. Si falla,
   registrar el error; `/health` debe reportarlo.
3. Levantar con:
   ```bash
   cd predict_future_sales_api
   pip install -r requirements.txt
   uvicorn app.main:app --reload   # http://127.0.0.1:8000  ·  Swagger en /docs
   ```

### 3.3 Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/predict_one_row` | Predice las ventas mensuales de un par tienda-producto |
| `POST` | `/predict_multiple_rows` | Predice de 1 a 1,000 pares tienda-producto |
| `GET` | `/health` | API activa y modelo cargado (`{"status": "ok", "model_loaded": true, "model": "LGBMRegressor"}`) |

### 3.4 Entrada (`schemas.py`)

- JSON **plano** con los nombres de columna del pipeline (revisión 3).
- Cada columna obligatoria es un campo **requerido sin valor por defecto** pero que acepta `null`
  (`lag_3: float | None` sin `= None`). Así, si falta la llave → **422**; si viene `null` → el pipeline la imputa.
- Columnas adicionales se **ignoran**: `model_config = ConfigDict(extra="ignore")`.
- Texto en una columna numérica (`"abc"`) → **422** con `detail` indicando la columna (lo hace Pydantic).
- Incluir en el esquema un ejemplo (`json_schema_extra`) con una fila real del mes 34, para que Swagger lo muestre.

### 3.5 Respuestas

`/predict_one_row` (200):
```json
{
  "uuid": "d52a0ebc-db86-4a21-85a2-a0028d111b5d",
  "item_cnt_month": 2.37,
  "timestamp": "2026-12-04 20:10:36"
}
```
- `uuid` con `uuid.uuid4()`; `timestamp` con `datetime.now().strftime("%Y-%m-%d %H:%M:%S")`.
- Predicción recortada a [0, 20] y redondeada a 2 decimales.

`/predict_multiple_rows`:
- Cuerpo = **arreglo JSON sin llave contenedora**, de 1 a 1,000 objetos. Si no es arreglo, está vacío o tiene más de
  1,000 → **422 para todo el lote**.
- Recibir el cuerpo como `list[dict]` y **validar cada fila por separado** con el esquema de `schemas.py`, para que
  una fila inválida no detenga el lote.
- Respuesta: lista **en el mismo orden** de la entrada, un elemento por fila, con el **mismo `timestamp`** para todo el
  lote:
  ```json
  [
    {"uuid": "…", "item_cnt_month": 1.12, "timestamp": "2026-12-04 20:10:36", "error": null},
    {"uuid": "…", "item_cnt_month": null, "timestamp": "2026-12-04 20:10:36",
     "error": "Falta la columna obligatoria 'shop_id'"}
  ]
  ```
- Predecir las filas válidas **en un solo `predict`** (un DataFrame), no fila por fila.

### 3.6 Errores

| Caso | Código | Detalle |
|---|---|---|
| Falta una columna obligatoria / texto en columna numérica | 422 | `detail` con la causa (en español si se personaliza el manejador) |
| Lote no es arreglo, vacío o > 1,000 | 422 | Todo el lote |
| El modelo devuelve `NaN` o infinito | 500 | `detail: "El modelo generó un valor no numérico"` (en lote: esa fila con `error`) |
| Modelo no cargado | 503 | Recomendado; documentarlo |

### 3.7 Registro (`logs/api.log`)

- `logging` con `RotatingFileHandler`, formato `fecha | nivel | uuid | mensaje`.
- Registrar **cada solicitud** con su `uuid` y la predicción.
- **Advertencias** (nivel `WARNING`), usando `model_metadata.json`:
  - `shop_id`, `item_id` o `item_category_id` **no vistos** en el entrenamiento.
  - Columnas que llegaron en `null` y **serán imputadas**.
  - Valores numéricos fuera del rango observado.
  - Predicción cruda fuera del rango esperado (antes del recorte a [0, 20]).
- La API **no rechaza** valores raros ni valida la coherencia entre columnas: advierte y responde igual.

### 3.8 Pruebas (`tests/test_api.py`)

`/health` responde 200; una fila válida responde 200 con los tres campos; falta columna → 422; texto en numérica → 422;
lote de 3 con una fila mala → 200, la fila mala con `error` y `item_cnt_month: null`; lote vacío y lote de 1,001 → 422;
columnas extra se ignoran; el log contiene el `uuid`.

### 3.9 README de la API

Descripción, requisitos (versión de Python), instalación y arranque, **cómo obtener el `.pkl`** (si no se incluye),
tabla de endpoints, **tabla de columnas de entrada** (`nombre | descripción | tipo | valores válidos | ¿acepta null?`),
ejemplos de `curl` para ambos endpoints y ejemplos de respuesta y errores.

```bash
curl -X POST http://127.0.0.1:8000/predict_one_row \
     -H "Content-Type: application/json" \
     -d @ejemplos/una_fila.json
```

---

## 4. Fase C — Web app (`predict_future_sales_webapp`)

### 4.1 Estructura y regla de capas

```
predict_future_sales_webapp/
├── app.py                 # Configuración de página, menú y vista activa
├── .streamlit/config.toml # Tema claro y oscuro
├── core/config.py         # Rutas, URL del API, menú, nombres en español, paleta
├── services/data.py       # Carga con @st.cache_data, filtros, agregaciones, lookup de features
├── services/api.py        # Cliente HTTP y manejo de errores (no dibuja nada)
├── components/            # menu.py, filtros.py, kpis.py, graficas.py, formularios.py, modales.py
├── views/dashboard.py     # Vista Dashboard
├── views/prediccion.py    # Vista Predicción (una y varias combinaciones)
├── data/                  # Archivos de la Fase A
├── requirements.txt       # streamlit, plotly, pandas, requests, pyarrow (versiones fijas)
└── README.md
```

**Regla:** `views/` arma la pantalla, `components/` dibuja piezas reutilizables, `services/` obtiene datos (archivo o
API) sin dibujar nada y `core/` guarda la configuración.

- Ejecutar con `streamlit run app.py` (puerto 8501).
- URL del API: variable de entorno `SALES_API_URL`, con respaldo en `core/config.py` (`http://127.0.0.1:8000`).
- El **Dashboard funciona sin la API**; la Predicción la necesita.

### 4.2 Navegación

Menú en la barra lateral con **dos tarjetas** (ícono, nombre y frase):
- 📊 **Dashboard** — Analítica de las ventas históricas.
- 🔮 **Predicción** — Estimación con el API, una o varias combinaciones tienda-producto.

Mostrar debajo del menú el estado del API (llamada a `/health` con `timeout` corto): 🟢 conectado / 🔴 sin conexión.

### 4.3 Dashboard

- **Datos:** `ventas_mensuales.parquet` + catálogos, cargados con `@st.cache_data`.
- **Filtros** en una fila horizontal (`st.columns`): tienda (multiselect), categoría (multiselect), rango de fechas
  (año o mes, p. ej. `st.select_slider` de ene-2013 a oct-2015).
- **KPIs** (`st.metric`): unidades vendidas, ingresos, ventas mensuales promedio, tienda o producto con más ventas.
  Con filtros activos, cada KPI muestra su **porcentaje respecto al total** (documentar la fórmula en el README).
- **Gráficas** (una por fila, `use_container_width=True`), apoyadas en los hallazgos del EDA:
  1. Evolución mensual (serie de tiempo; marcar diciembre y la tendencia de −22 % anual).
  2. Ventas por tienda (barras ordenadas).
  3. Ventas por categoría y top 10–20 productos (barras horizontales).
  4. Heatmap tienda (o categoría) × mes.
  5. Estacionalidad: promedio por mes del año. Si se muestran unidades e ingresos, **dos paneles**
     (`make_subplots`), **no doble eje Y**.
- **Tabla desplegable** (`st.expander` + `st.dataframe`) con los datos filtrados.
- **Nombres en español** para columnas (`Unidades`, `Ingresos`, `Tienda`, `Categoría`, `Mes`) en `core/config.py`.
  Tiendas y productos en ruso se muestran como **"ID – nombre"** (p. ej. `25 – Москва ТРК "Атриум"`). Para
  `cat_group` agregar traducción al español en un diccionario.

### 4.4 Predicción — una combinación

- **Formulario** con secciones plegables (`st.expander`):
  1. *Tienda y producto:* selectbox con búsqueda (`format_func` muestra "ID – nombre", se envía el ID). Categoría,
     ciudad y tipo de tienda se muestran como **solo lectura** (se derivan del producto/tienda).
  2. *Mes a predecir:* noviembre 2015, fijo (con variables de calendario derivadas).
  3. *Historial de ventas:* lags y medias de `features_mes34.parquet`, **solo lectura** (métricas o tabla pequeña).
  4. *Precio:* slider con el rango observado y valor inicial = precio del par (o mediana); opción **"No disponible"**
     → `null`.
- **Controles por tipo de variable** (para las variables editables):

  | Tipo | Control |
  |---|---|
  | Continua (precio, ventas previas) | `st.slider` con rango observado |
  | Discreta de conteo | `st.number_input` con flechas |
  | Categórica / identificador | `st.selectbox` con búsqueda; muestra nombre, envía ID |

- **Valores iniciales:** combinación típica (mediana de numéricas y moda de categóricas, de `valores_tipicos.json`).
- **Opción nula:** usar el código explícito `"NA"` en los selectbox, no `None`, y convertirlo a `null` al armar el JSON.
- **Botón "Predecir"** → `/predict_one_row` → **modal** (`@st.dialog`) con: unidades estimadas del mes, fecha y hora
  en formato `dd/mm/aaaa - HH:mm:ss` y el UUID.

### 4.5 Predicción — varias combinaciones

- **Matriz**: cada **fila** es una variable y cada **columna** un par ("Par 1", "Par 2", …), con las mismas secciones
  plegables. Implementar con `st.columns` dentro de cada `expander`; los pares viven en `st.session_state`.
- Mismos controles, pero las continuas usan `st.number_input` (un slider no cabe en una columna angosta).
- Botones **+** (agrega un par típico al final) y **−** (quita el último). Mínimo 1, máximo **8** pares.
- Botón **"Predecir n pares"** → `/predict_multiple_rows` → modal con tabla: par, predicción, fecha, UUID y error.

### 4.6 Cliente del API y manejo de errores (`services/api.py`)

- `requests.post(..., json=payload, timeout=10)`.
- Convertir `numpy.int64` / `numpy.float32` a `int` / `float` de Python antes de serializar; `NaN` → `None`.
- Devolver un resultado con tipo de error, para que la vista muestre un mensaje claro en español:

  | Excepción / código | Mensaje |
  |---|---|
  | `requests.ConnectionError` | "No se pudo conectar con el API. Verifica que esté corriendo en {url}." |
  | `requests.Timeout` | "El API tardó demasiado en responder. Intenta de nuevo." |
  | 422 | "El API rechazó los datos: {detail}" |
  | 500 | "El modelo no pudo generar una predicción válida." |

- Fechas: `datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").strftime("%d/%m/%Y - %H:%M:%S")`.

### 4.7 Validaciones de coherencia (las hace la web app, no la API)

- Solo tiendas y productos de `test.csv` → toda combinación existe.
- Atributos derivados (categoría, ciudad, tipo de tienda, calendario) no editables → no se contradicen con el ID.
- Precio dentro del rango observado (> 0). `delta_price` se recalcula si el usuario cambia el precio.
- Lags fijos desde el histórico (no editables).

### 4.8 Identidad visual — paleta propuesta (el equipo puede ajustarla)

Sobria (azul petróleo + ámbar), con buen contraste y distinguible para daltonismo.

| Uso | Tema claro | Tema oscuro |
|---|---|---|
| Color principal (`primaryColor`) | `#1F6F8B` azul petróleo | `#4FA3C7` |
| Fondo (`backgroundColor`) | `#FFFFFF` | `#0F1720` |
| Fondo secundario (`secondaryBackgroundColor`) | `#F1F4F7` | `#1A2430` |
| Texto (`textColor`) | `#1F2933` | `#E5E9EF` |
| Acento / resaltado | `#D9822B` ámbar | `#E8A85C` |

Serie categórica para gráficas (en este orden): `#1F6F8B`, `#D9822B`, `#5B8E7D`, `#8C6BB1`, `#C8553D`, `#7A8B99`
(versión oscura: aclarar ~15 %). Escala secuencial para el heatmap: de `#E6F0F4` a `#1F6F8B` (oscuro: de `#1A2430` a
`#4FA3C7`).

- `.streamlit/config.toml` con `[theme]` (claro por defecto). En Streamlit ≥ 1.46 se pueden definir ambos temas con
  `[theme.light]` y `[theme.dark]`; verificar con la versión instalada.
- Las gráficas detectan el tema con `st.context.theme.type` (`"light"` / `"dark"`) y eligen la plantilla de Plotly y la
  paleta correspondiente (funciones en `components/graficas.py`, colores en `core/config.py`).

### 4.9 README de la web app

Descripción, instalación, cómo configurar `SALES_API_URL`, cómo correr API + web app juntas, origen de los archivos de
`data/` (Fase A), **decisión de lags automáticos**, fórmula de los KPIs y capturas de pantalla.

---

## 5. Fase D — Integración, evidencia y video

1. Levantar la API (terminal 1) y la web app (terminal 2). Probar: Dashboard con y sin API; una predicción; varias
   predicciones (incluir un caso con error); API apagada → mensaje de conexión.
2. **Capturas** (guardar en `docs/capturas/` de la web app y enlazar en el README): Dashboard (claro y oscuro),
   formulario de una combinación + modal, matriz de varias combinaciones + modal, Swagger `/docs`.
3. **Video (5–12 min, todos los integrantes hablan y aparecen):**
   - Proyecto #1: hallazgos del EDA (tendencia, estacionalidad, tiendas duplicadas, outliers).
   - Proyecto #2: pipeline, lags, 15 modelos, ganador LightGBM (RMSE 0.8087 val / 0.90107 Kaggle).
   - Proyecto #3: arquitectura, demo en vivo (una predicción y varias) y logs de la API.
   - Sugerencia de guion en `docs/guion_video.md` con tiempos y quién presenta cada parte.

---

## 6. Entregables y checklist final

- [ ] Repo `predict_future_sales_api` en GitHub con README, `requirements.txt` y pruebas pasando
- [ ] Repo `predict_future_sales_webapp` en GitHub con README y `requirements.txt`
- [ ] Ningún archivo > 100 MB; `sales_train.csv` no subido; `logs/` y `.venv/` ignorados
- [ ] Versiones del pipeline en la API iguales a las del entrenamiento
- [ ] `ruff`/`flake8` sin errores (79 caracteres), tipos y docstrings Google en todas las funciones
- [ ] Capturas: Dashboard, Predicción de una y de varias combinaciones con su modal
- [ ] Video de 5 a 12 minutos con todos los integrantes
- [ ] Notebook/script de exportación (Fase A) en el repo de investigación

## 7. Decisiones tomadas

| Tema | Decisión |
|---|---|
| Columnas de entrada | Las del `PROYECTO_2_PLAN.md`, **verificadas contra el `.pkl`** en la revisión 3 |
| Lags | **Automáticos**: la web app los toma de `features_mes34.parquet` (generado con `build_feature_matrix`) |
| Mes a predecir | Noviembre 2015 (`date_block_num = 34`), fijo |
| Pares seleccionables | Tiendas y productos de `test.csv` |
| Clases propias del `.pkl` | Se copia `predict_future_sales/features.py` al repo de la API |
| Paleta | Azul petróleo `#1F6F8B` + ámbar `#D9822B` (propuesta, ajustable) |
| Cuenta de GitHub | La indicará el usuario a Claude Code |
| Modelo | LightGBM · RMSE val 0.8087 · Kaggle 0.90107 |
