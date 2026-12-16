# Predict Future Sales — EDA, Pipeline de Machine Learning, API y Web App

Proyecto del curso **Product Development** (Maestría). Se basa en la competencia de Kaggle
[Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales).

El dataset contiene las **ventas diarias** de una cadena de tiendas rusas (1C Company), de enero de 2013 a octubre de 2015.
El objetivo final de la competencia es **predecir las ventas mensuales (`item_cnt_month`) de cada par tienda-producto para noviembre de 2015**.
El proyecto tiene tres fases:

| Fase | Contenido | Dónde |
|---|---|---|
| **Proyecto #1** | Análisis exploratorio (EDA) | Este repositorio: `01_exploratory_data_analysis.ipynb` |
| **Proyecto #2** | Pipeline de ML: ingeniería de características, entrenamiento e inferencia ([ver sección](#proyecto-2--pipeline-de-machine-learning)) | Este repositorio: notebooks `02` a `05` |
| **Proyecto #3** | API de predicción y web app para el equipo de negocio ([ver sección](#proyecto-3--api-de-predicción-y-web-app)) | Este repositorio (notebook `06`) + [API](https://github.com/lizaalvarado/predict_future_sales_api) + [web app](https://github.com/lizaalvarado/predict_future_sales_webapp) |

---

## Equipo

| Integrante | Usuario de GitHub |
|---|---|
| Jorge Perez | [`@Jorge25001019`](https://github.com/Jorge25001019) |
| Liza Alvarado | [`@lizaalvarado`](https://github.com/lizaalvarado) |

**Repositorio:** [https://github.com/lizaalvarado/proyecto_product_development](https://github.com/lizaalvarado/proyecto_product_development)

> Uso de IA: el proyecto permite el uso de herramientas de IA, específicamente Claude Code dentro de VSCode.

---

## Estructura del proyecto (Cookiecutter Data Science)

La estructura se generó con la plantilla [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/):

```bash
pipx install cookiecutter-data-science   # o: pip install cookiecutter-data-science
ccds                                     # responder las preguntas de la plantilla
```

```
proyecto_product_development/
├── LICENSE
├── Makefile
├── README.md                <- Este archivo
├── pyproject.toml
├── requirements.txt         <- Dependencias del proyecto
├── data/                    <- NO se versiona (ver .gitignore)
│   ├── external/
│   ├── interim/             <- Datos intermedios (p. ej. ventas agregadas a nivel mensual)
│   ├── processed/           <- Datos finales para modelado
│   │   └── features.parquet <- Matriz tienda × producto × mes con lags (notebook 02)
│   └── raw/                 <- Archivos originales de Kaggle (inmutables)
├── docs/
│   └── PROYECTO_2_PLAN.md   <- Plan de trabajo de la fase 2
├── models/
│   ├── preprocessing_pipeline.pkl  <- Pipeline de ingeniería de características (notebook 03)
│   └── full_pipeline.pkl           <- Preprocesamiento + modelo ganador (notebook 04)
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_feature_exploration.ipynb
│   ├── 03_feature_creation.ipynb
│   ├── 04_model_training_n_tunning.ipynb
│   └── 05_inference_calculation.ipynb
├── references/              <- Enunciados de los proyectos 1 y 2
├── reports/
│   ├── model_results.csv    <- RMSE de los 15 modelos (notebook 04)
│   └── figures/             <- Gráficas exportadas de los notebooks
│       └── screenshots/     <- Screenshots del pull de cada integrante
├── submissions/
│   └── submission.csv       <- Predicciones de noviembre 2015 (notebook 05)
└── predict_future_sales/    <- Código fuente del proyecto (módulo Python)
    ├── __init__.py
    ├── config.py            <- Rutas del proyecto
    ├── dataset.py           <- load_raw, category_group
    ├── features.py          <- Limpieza, grilla, lags y transformadores propios (Mapper, etc.)
    └── plots.py
```

---

## Dataset

Los archivos se descargan de
[kaggle.com/competitions/competitive-data-science-predict-future-sales/data](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales/data)
(requiere cuenta gratuita de Kaggle y aceptar las reglas de la competencia). Se colocan en `data/raw/` y **no se suben al repositorio** (~100 MB).

| Archivo | Contenido | Columnas |
|---|---|---|
| `sales_train.csv` | Ventas diarias históricas: una fila por producto vendido en una tienda un día | `date`, `date_block_num`, `shop_id`, `item_id`, `item_price`, `item_cnt_day` |
| `items.csv` | Catálogo de productos | `item_name`, `item_id`, `item_category_id` |
| `item_categories.csv` | Catálogo de categorías | `item_category_name`, `item_category_id` |
| `shops.csv` | Catálogo de tiendas (sucursales) | `shop_name`, `shop_id` |
| `test.csv` | Pares tienda-producto a predecir (noviembre 2015) | `ID`, `shop_id`, `item_id` |

**Notas importantes**

- `date_block_num` es el número de mes consecutivo: `0` = enero 2013, …, `33` = octubre 2015.
- `item_cnt_day` es la cantidad vendida en el día; los **valores negativos son devoluciones**.
- `date` viene como texto con formato `dd.mm.aaaa` y debe convertirse a `datetime`.
- El dataset **no trae ventas en dinero**: se construye la columna `revenue = item_price × item_cnt_day`.

### Descarga con la API de Kaggle (opcional)

```bash
pip install kaggle
# Colocar kaggle.json en ~/.kaggle/ (NO dentro del repo)
kaggle competitions download -c competitive-data-science-predict-future-sales -p data/raw
unzip data/raw/competitive-data-science-predict-future-sales.zip -d data/raw
```

---

## Configuración del entorno local

```bash
# 1. Clonar el repositorio
git clone https://github.com/lizaalvarado/proyecto_product_development.git
cd proyecto_product_development

# 2. Crear y activar entorno virtual
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Descargar los datos de Kaggle a data/raw/ (ver sección Dataset)

# 5. Abrir los notebooks (en orden: 01 → 02 → 03 → 04 → 05)
jupyter lab notebooks/
```

Dependencias principales (`requirements.txt`):

```
pandas
numpy
matplotlib
seaborn
statsmodels
jupyterlab
ipykernel
nbconvert
scikit-learn, lightgbm, xgboost      # modelos (fase 2)
pyarrow, joblib                      # parquet y serialización de los .pkl (fase 2)
loguru, python-dotenv, typer, tqdm   # de la plantilla cookiecutter
-e .                                 # instala el módulo predict_future_sales
```

---

## `.gitignore`

Además del `.gitignore` que genera cookiecutter, se agregan/confirman estas reglas para no versionar los datos de Kaggle ni credenciales:

```gitignore
# Datos (los archivos de Kaggle pesan ~100 MB)
/data/
*.csv
*.zip
*.parquet
*.pkl

# Credenciales de Kaggle
kaggle.json

# Entornos y cachés
.venv/
venv/
__pycache__/
.ipynb_checkpoints/

# Sistema / editor
.DS_Store
.vscode/
```

> Si cookiecutter crea archivos `.gitkeep` dentro de `data/`, se puede usar `data/**/*` + `!data/**/.gitkeep` para conservar las carpetas vacías sin subir los datos.

---

## Flujo de trabajo (Git)

1. Crear el proyecto con cookiecutter, inicializar el repo local y publicarlo en GitHub:
   ```bash
   git init
   git add .
   git commit -m "Estructura inicial con cookiecutter data science"
   git branch -M main
   git remote add origin https://github.com/lizaalvarado/proyecto_product_development.git
   git push -u origin main
   ```
2. Agregar al compañero como colaborador (*Settings → Collaborators*).
3. **Cada integrante** clona o hace pull del repositorio en su computadora y toma su screenshot (entregable 3):
   ```bash
   git clone https://github.com/lizaalvarado/proyecto_product_development.git   # la primera vez
   git pull origin main                                                               # para actualizar
   ```
4. Durante el desarrollo, hacer commits frecuentes en `main` con mensajes descriptivos (p. ej. `EDA: sección 4 faltantes y duplicados`).
5. Antes del commit final del notebook: *Restart Kernel & Run All* para que quede ejecutado en orden.

---

## Contenido del EDA (`notebooks/01_exploratory_data_analysis.ipynb`)

Lista de verificación alineada con el enunciado. Cada sección del notebook debe incluir código, gráficas **e interpretación escrita** en celdas Markdown.

### 1. Estructura del proyecto y repositorio
- [x] a. Plantilla cookiecutter (Data Science) descargada y estructura creada
- [x] b. Notebook `01_exploratory_data_analysis.ipynb` creado
- [x] c. Repositorio local con git
- [x] d. `.gitignore` configurado (datos de Kaggle excluidos)
- [x] e. Repositorio publicado en GitHub
- [x] f. Screenshot del pull de **cada** integrante (cada quien en su computadora)

### 2. Comprensión inicial del dataset
- [x] a. Cargar los 5 archivos y mostrar las primeras filas (`head()`)
- [x] b. Tamaño de cada tabla (`shape`)
- [x] c. Diccionario de datos: descripción de `date`, `date_block_num`, `shop_id`, `item_id`, `item_price`, `item_cnt_day`, `item_name`, `item_category_id`, `item_category_name`, `shop_name`
- [x] c. Definir la variable objetivo: `item_cnt_month` (suma mensual de `item_cnt_day` por par tienda-producto)
- [x] d. Rango temporal (fecha mínima y máxima) y número de meses cubiertos (34)

### 3. Validación de la estructura de los datos
- [x] a. Tipos de datos por variable (fecha, numérica, categórica); IDs tratados como categóricos
- [x] b. Conversión de `date` a `datetime` con `format="%d.%m.%Y"`
- [x] c. Frecuencia temporal: revisar días sin ventas (comparar contra `pd.date_range`)
- [x] c. Consistencia de `date_block_num` vs. fecha (`(año − 2013) × 12 + mes − 1`)
- [x] c. Conclusión sobre la frecuencia de agregación (diaria / semanal / **mensual**)

### 4. Valores faltantes y duplicados
- [x] a. Nulos por columna y porcentaje
- [x] b. Estrategia de tratamiento (eliminación, imputación, etc.)
- [x] b. Valores inválidos no nulos: precios ≤ 0 y cantidades negativas (devoluciones)
- [x] c. Registros duplicados: cantidad, decisión y justificación
- [x] c. Tiendas repetidas en `shops.csv` (mismo nombre con distinto ID) y cómo se unificarán

### 5. Análisis descriptivo general
- [x] a. Media, mediana, mínimo, máximo y desviación estándar de `item_price`, `item_cnt_day` y `revenue`
- [x] b.i. Distribución de ventas por producto y por categoría
- [x] b.ii. Distribución de ventas por sucursal
- [x] b.iii. Distribución de ventas por periodo (día, semana, mes, año)

### 6. Exploración temporal
- [x] a. Evolución de las ventas en el tiempo
- [x] b.i. Tendencia
- [x] b.ii. Estacionalidad
- [x] b.iii. Picos o caídas abruptas (p. ej. diciembre)
- [x] b.iv. Ciclos por día de la semana y por mes del año

### 7. Análisis comparativo entre sucursales y productos
- [x] a. Productos y categorías más y menos vendidos
- [x] b. Comparación de desempeño entre sucursales
- [x] c. Outliers / comportamientos anómalos (cantidades o precios extremadamente altos) por sucursal o producto

### 8. Visualizaciones clave (obligatorias)
- [x] a. Serie de tiempo de ventas totales
- [x] b. Gráfico de barras de ventas por sucursal
- [x] c. Gráfico de barras de ventas por producto (top N) y por categoría
- [x] d. Heatmap de ventas en el tiempo × sucursal y/o tiempo × categoría

> Exportar las figuras a `reports/figures/`.

### 9. Autocorrelación (ACF) y autocorrelación parcial (PACF)
Selección representativa (series con más ventas), agregadas a nivel **mensual** (34 observaciones); la serie total también a nivel **diario**.

| Serie | Agregación | ACF | PACF | Interpretación |
|---|---|---|---|---|
| Ventas totales | Mensual | [x] | [x] | [x] |
| Ventas totales | Diaria | [x] | [x] | [x] |
| Ventas por sucursal (top tiendas) | Mensual | [x] | [x] | [x] |
| Ventas por producto (top productos) | Mensual | [x] | [x] | [x] |
| Ventas por sucursal-producto (top pares) | Mensual | [x] | [x] | [x] |

- [x] b.i. ¿Existen correlaciones significativas a diferentes rezagos?
- [x] b.ii. ¿Se observa estacionalidad en patrones repetitivos (rezago 12 en mensual, rezago 7 en diaria)?

> Con 34 observaciones mensuales, usar como máximo `lags=16` en PACF (`statsmodels` exige menos de la mitad de la muestra).

### 10. Insights y conclusiones del EDA
- [x] a. Variables que afectan directamente las ventas
- [x] b. Patrones útiles para el modelo de forecasting
- [x] b. Porcentaje de pares tienda-producto de `test.csv` con historial en el train (y % de productos nuevos)
- [x] c. Conclusión sobre la calidad y preparación del dataset para las siguientes etapas

---

## Hallazgos principales

- **Calidad de datos alta:** 0 nulos, 0 días sin ventas y `date_block_num` 100 % consistente con la fecha. Sólo se corrigieron
  6 duplicados exactos, 1 precio negativo y 3 tiendas duplicadas (0→57, 1→58, 11→10).
- **Tendencia decreciente fuerte:** las unidades caen ≈22 % por año (ene–oct 2015 fue 26 % menor que en 2014). El ingreso no cae igual
  porque sube el precio promedio (inflación y consolas PS4/Xbox One).
- **Estacionalidad anual marcada:** diciembre está +64 mil unidades sobre la tendencia y abril–julio −15 mil; noviembre ya repunta.
  Hay además un ciclo semanal claro (sábado 141 vs. lunes 77, con promedio = 100).
- **Ventas muy concentradas:** el 20 % de los productos genera el 82 % de las unidades, y la tienda líder (31, Moscú) vende 5.8 veces
  la mediana. Los picos diarios coinciden con lanzamientos de videojuegos (GTA V PC, The Witcher 3).
- **ACF/PACF:** el rezago 1 es el más informativo en casi todas las series, que se comportan como AR(1). La serie diaria muestra
  periodicidad de 7 días. El rezago 12 es positivo pero no significativo con 34 meses, así que la estacionalidad debe modelarse
  con variables de calendario.
- **Cobertura de `test`:** el 52 % de los pares tiene historial, el 41 % es un par nuevo de un producto conocido y el 7 % son productos
  nuevos (363). El modelo necesita *features* de categoría y tienda, y debe predecir muchos ceros.

---

## Entregables del Proyecto #1

| # | Entregable | Estado |
|---|---|---|
| 1 | Enlace al repositorio de GitHub con la estructura de cookiecutter | [x] |
| 2 | Notebook `01_exploratory_data_analysis.ipynb` **ejecutado**, con gráficas e interpretaciones escritas | [x] |
| 3 | Screenshots del pull de cada integrante | [x] |

### Screenshots del pull

**Integrante 1 — Jorge Perez**

`git clone` del repositorio:

![Clone Jorge Perez](reports/figures/screenshots/clone_jorge_perez.jpeg)

`git pull origin main` dentro del proyecto:

![Pull Jorge Perez](reports/figures/screenshots/pull_jorge_perez.jpeg)

**Integrante 2 — Liza Alvarado**

![Pull Liza Alvarado](reports/figures/screenshots/pull_liza_alvarado.png)

> En el screenshot debe verse la terminal con `git pull origin main` (o `git clone`) y la carpeta del proyecto en la computadora de cada integrante.

---

## Proyecto #2 — Pipeline de Machine Learning

Pipeline completo de **preprocesamiento → entrenamiento → inferencia** para predecir `item_cnt_month` de noviembre 2015
(`date_block_num = 34`). Métrica: **RMSE**. Enunciado: `references/Proyecto_2_Pipeline_Predict_Future_Sales.pdf`;
plan de trabajo: [`docs/PROYECTO_2_PLAN.md`](docs/PROYECTO_2_PLAN.md).

### Enfoque
- **Modelo global con variables exógenas:** una sola regresión para todas las series tienda-producto. La tienda y el producto
  entran como variables exógenas: códigos (`shop_id`, `item_category_id`), atributos (`city`, `shop_type`, `cat_group`,
  `subcategory`) y medias del mes anterior por tienda, producto, categoría y ciudad (*target encoding* temporal).
- **Grilla mensual con ceros:** para cada mes, tiendas activas × productos vendidos. Es la misma estructura de `test.csv`.
- **Lags sin fuga de información:** toda variable del mes *t* usa solo meses < *t*. Una sola función,
  `predict_future_sales.features.build_feature_matrix`, genera los lags en los notebooks 02, 04 y 05.
- **Validación temporal:** meses 0–26 para entrenar (≈80 %) y 27–33 para validar (≈20 %), sin mezclar. El objetivo y las
  predicciones se recortan a [0, 20].

### Notebooks
| Notebook | Contenido | Salida |
|---|---|---|
| `02_feature_exploration.ipynb` | Selección de lags (1, 2, 3, 6, 12) y de las operaciones de los seis procesos de ingeniería de características | Especificación escrita y `data/processed/features.parquet` |
| `03_feature_creation.ipynb` | Pipeline de sklearn: `Mapper` → imputación → outliers → `log1p` → one-hot/ordinal → `StandardScaler` | `models/preprocessing_pipeline.pkl` |
| `04_model_training_n_tunning.ipynb` | 5 modelos × 3 configuraciones = 15 modelos; selección por RMSE de validación | `models/full_pipeline.pkl`, `reports/model_results.csv` |
| `05_inference_calculation.ipynb` | Predicción de los 214,200 pares de `test.csv` con el pipeline completo | `submissions/submission.csv` |

**Cómo ejecutarlos:** con los datos en `data/raw/` y el entorno instalado, correrlos en orden (02 → 03 → 04 → 05). El 02 crea
`features.parquet`, que usan el 03 y el 04. Desde la terminal:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/02_feature_exploration.ipynb
```

El notebook 04 tarda unos 25 minutos en una laptop de 16 GB de RAM; el resto, entre 1 y 3 minutos cada uno.

### Resultados
| Modelo | RMSE validación (meses 27–33) |
|---|---|
| Línea base `pred = 0` | 1.1159 |
| Línea base `pred = lag_1` | 1.0373 |
| Ridge (mejor de 3) | 0.8604 |
| RandomForest (mejor de 3, muestra de 2 M filas) | 0.8137 |
| XGBoost (mejor de 3) | 0.8132 |
| HistGradientBoosting (mejor de 3) | 0.8125 |
| **LightGBM A — ganador** (`lr=0.1`, `num_leaves=31`, 300 árboles) | **0.8087** |

- El ganador mejora un **22 %** sobre la línea base `lag_1`. La tabla completa de los 15 modelos está en `reports/model_results.csv`.
- Variable más importante: `item_cnt_month_lag_1` (56 % de la ganancia). Las variables exógenas de tienda y producto suman el 24.5 %.
- Punto débil: los productos en su primer mes de venta son el 5.4 % de las filas de validación y aportan el 31 % del error.
- Predicción de noviembre 2015: 62 mil unidades para los pares de `test`, con una media de 0.29 por par.
- **Kaggle:** RMSE público **0.90107** y privado **0.90012**. Es mayor que el de validación (0.81) pero muy cercano al del mes de
  validación más reciente (octubre 2015: 0.88). `test.csv` tiene más productos nuevos (7.1 %), que son el principal punto débil
  del modelo.

### Entregables del Proyecto #2
| # | Entregable | Estado |
|---|---|---|
| 1 | Notebooks 02 a 05 ejecutados, con explicaciones escritas | [x] |
| 2 | `models/preprocessing_pipeline.pkl` | [x] |
| 3 | `models/full_pipeline.pkl` | [x] |
| 4 | `submissions/submission.csv` (`ID`, `item_cnt_month`; 214,200 filas) | [x] |

---

## Proyecto #3 — API de predicción y web app

El modelo del Proyecto #2 se pone a disposición de un equipo de negocio con dos repositorios nuevos e independientes:

```
Este repositorio ──(notebook 06: full_pipeline.pkl + archivos exportados)──┐
                                                                           ▼
   Web app (Streamlit :8501)  ──── HTTP / JSON ────►  API (FastAPI :8000) ── full_pipeline.pkl
   ├─ Dashboard: lee data/ (no necesita el API)
   └─ Predicción: arma el JSON y llama al API
```

| Pieza | Repositorio | Tecnología |
|---|---|---|
| Investigación (Proyectos #1 y #2) | Este repositorio | Jupyter, scikit-learn, LightGBM |
| **API de predicción** | https://github.com/lizaalvarado/predict_future_sales_api | FastAPI, Uvicorn, Pydantic |
| **Web app** | https://github.com/lizaalvarado/predict_future_sales_webapp | Streamlit, Plotly, pandas, requests |

**La web app no carga el modelo:** solo lo usa a través del API.

### Exportación de artefactos (`notebooks/06_export_artifacts.ipynb`)
Genera `exports/` con el **mismo código del entrenamiento** (`clean_sales` y `build_feature_matrix`):

| Archivo | Destino | Uso |
|---|---|---|
| `full_pipeline.pkl` | API `models/` | Predicción |
| `model_metadata.json` | API `models/` | 31 columnas obligatorias (30 del modelo + `item_id`), IDs vistos, rangos y versiones, para las advertencias del log |
| `features_mes34.parquet` | Web app `data/` | Las 31 columnas de los 214,200 pares de noviembre 2015 (**lags automáticos**); reproduce exactamente `submission.csv` |
| `ventas_mensuales.parquet` y catálogos | Web app `data/` | Dashboard y nombres "ID – nombre" (sin subir `sales_train.csv`, de más de 100 MB) |
| `valores_tipicos.json` | Web app `data/` | Valores iniciales y rango del precio |

### Decisión de lags automáticos
La web app **no pide los lags**: el usuario elige tienda y producto de `test.csv`, y la app toma los lags y el historial de
`features_mes34.parquet`. El mes a predecir es fijo (noviembre 2015) y el único dato editable es el **precio** (análisis de
"¿qué pasaría si…?", con la opción "No disponible" = `null`). Así no se pueden armar combinaciones imposibles.

### Cómo correr el producto
```bash
# Terminal 1 — API
cd predict_future_sales_api && .venv\Scripts\activate
uvicorn app.main:app --reload          # http://127.0.0.1:8000/docs

# Terminal 2 — web app
cd predict_future_sales_webapp && .venv\Scripts\activate
streamlit run app.py                   # http://localhost:8501
```
Las instrucciones completas, la tabla de columnas de entrada y las capturas están en el README de cada repositorio.

---

## Referencias

- Competencia de Kaggle: https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales
- Cookiecutter Data Science: https://cookiecutter-data-science.drivendata.org/
- Enunciados: `references/Proyecto_1_EDA_Predict_Future_Sales.pdf`, `references/Proyecto_2_Pipeline_Predict_Future_Sales.pdf`
  y `references/Proyecto_3_API_WebApp_Predict_Future_Sales.pdf`
