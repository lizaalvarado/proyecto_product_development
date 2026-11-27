# Proyecto #2 — Pipeline de Machine Learning · Predict Future Sales

> **Para Claude Code:** este documento es el plan de trabajo de la fase 2. Léelo completo antes de empezar.
> **Primero ejecuta la verificación de la sección 1.1** y reporta el resultado; no crees notebooks hasta que el usuario
> confirme que la estructura está bien. Después, avanza **un notebook a la vez**, en orden (02 → 03 → 04 → 05). Al terminar cada uno, ejecútalo completo,
> verifica sus salidas y espera confirmación del usuario antes de pasar al siguiente.

- **Curso:** Product Development — Maestría en Business Intelligence
- **Equipo:** Jorge Perez (`Jorge25001019`) · Liza Alvarado (`lizaalvarado`)
- **Repositorio:** https://github.com/lizaalvarado/proyecto_product_development
- **Fase anterior:** `notebooks/01_exploratory_data_analysis.ipynb` (EDA)
- **Enunciado:** `references/Proyecto_2_Pipeline_Predict_Future_Sales.pdf` (guardar ahí el PDF)

---

## 0. Objetivo y reglas generales

**Objetivo:** construir el pipeline completo de **preprocesamiento → entrenamiento → inferencia** para predecir
`item_cnt_month` (unidades vendidas en el mes por par tienda-producto) de **noviembre 2015** (`date_block_num = 34`).
**Métrica:** RMSE.

**Requisito central del enunciado:** los valores de **tienda y producto** deben entrar al modelo como **variables
exógenas / banderas**, es decir, como parte de la estructura del modelo. Se usa un **modelo global** (una sola regresión
para todas las series tienda-producto), no un modelo por serie.

### Reglas que aplican a todos los notebooks

1. **Idioma:** todo el texto de los notebooks (markdown, comentarios, títulos de gráficas) va en **español**.
2. **Estilo:** igual que el notebook 01. Cada sección lleva un título, el código y una celda **"Interpretación"** o
   **"Decisión"** que explica el resultado y el criterio. El enunciado pide los notebooks *con sus explicaciones escritas*.
3. **Rutas:** usar siempre `predict_future_sales.config` (`RAW_DATA_DIR`, `INTERIM_DATA_DIR`, `PROCESSED_DATA_DIR`,
   `MODELS_DIR`, `FIGURES_DIR`). Nunca rutas absolutas: el equipo trabaja en Windows y cada integrante tiene otra ruta.
4. **No modificar** `data/raw/`.
5. **Fuga de información (regla de oro):** cualquier variable del mes *t* se construye **solo con meses < t**. Para
   `date_block_num = 34`, los lags salen de los meses 33, 32, 31… Ningún encoder, imputador ni escalador se ajusta con
   datos de validación o de test.
6. **Validación temporal, no aleatoria:** el objetivo de los meses **0–26** se usa para entrenar (≈80 %) y el de los meses
   **27–33** para validar (≈20 %). Prohibido usar `train_test_split` aleatorio o `KFold` con `shuffle`.
7. **Recorte del objetivo:** `item_cnt_month` se recorta a **[0, 20]** (regla de la competencia), y las predicciones
   también se recortan a [0, 20] antes de calcular el RMSE.
8. **Reproducibilidad:** `RANDOM_STATE = 42` en todo lo que tenga aleatoriedad.
9. **Clases personalizadas fuera del notebook:** todo transformador propio (Mapper, Clipper, constructor de lags, etc.)
   va en `predict_future_sales/features.py` y se importa desde ahí. **Si se define dentro de un notebook, el `.pkl` no se
   podrá cargar en el notebook 05.**
10. **Memoria (equipo con 16 GB de RAM):** la matriz mensual completa tiene ~11 millones de filas. Es manejable con 16 GB
    si se cuida lo siguiente:
    - *Downcast* inmediato al crear cada columna (`int8` para mes y lags recortados a [0, 20], `int16` para IDs,
      `float32` para precios y medias). Nunca dejar columnas en `int64`/`float64`.
    - Guardar intermedios en **parquet** (`data/processed/`) y liberar memoria con `del df; gc.collect()` entre pasos.
    - Calcular los lags con *merge* por `(date_block_num, shop_id, item_id)`, un lag a la vez, no todos en una sola operación.
    - En el notebook 04, **Ridge y RandomForest** se entrenan con una muestra estratificada por mes de ~2 M filas de
      train; HistGradientBoosting, XGBoost y LightGBM con todo el train. La validación (27–33) siempre se hace completa.
      Documentar el tamaño de muestra usado.
    - Si algún paso supera la memoria disponible, avisar al usuario antes de reducir variables.
11. **Ejecución:** al cerrar cada notebook, ejecutarlo de principio a fin (`jupyter nbconvert --to notebook --execute --inplace`)
    para que las salidas queden guardadas en el repositorio.

---

## 1. Estructura del repositorio (Cookiecutter Data Science v2)

Estado actual y archivos que se agregan en esta fase (marcados con ⊕):

```
proyecto_product_development/
├── data/
│   ├── raw/                     # CSV originales de Kaggle (no se versiona)
│   ├── interim/sales_monthly.csv  # salida del notebook 01
│   └── processed/               # ⊕ features.parquet (matriz con lags)
├── models/
│   ├── ⊕ preprocessing_pipeline.pkl   # salida del notebook 03
│   └── ⊕ full_pipeline.pkl            # salida del notebook 04
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── ⊕ 02_feature_exploration.ipynb
│   ├── ⊕ 03_feature_creation.ipynb
│   ├── ⊕ 04_model_training_n_tunning.ipynb
│   └── ⊕ 05_inference_calculation.ipynb
├── predict_future_sales/
│   ├── config.py
│   ├── dataset.py               # load_raw, category_group (ya existen)
│   ├── features.py              # ⊕ limpieza, grilla mensual, lags, transformadores propios
│   └── modeling/ (train.py, predict.py)
├── references/                  # ⊕ PDF del Proyecto 2
├── reports/
│   ├── figures/
│   └── ⊕ model_results.csv      # tabla de los 15+ modelos con su RMSE
└── ⊕ submissions/submission.csv # salida del notebook 05
```

### ⚠️ `.gitignore` y entregables

El `.gitignore` actual excluye `*.pkl` y `*.csv`, pero **los entregables 2, 3 y 4 son justamente un `.pkl` y un `.csv`**.
Agregar estas excepciones al final del `.gitignore`:

```gitignore
!models/preprocessing_pipeline.pkl
!models/full_pipeline.pkl
!submissions/submission.csv
!reports/model_results.csv
```

- GitHub rechaza archivos de **más de 100 MB**. Guardar los `.pkl` con `joblib.dump(obj, path, compress=3)` y revisar su
  tamaño. Un RandomForest profundo puede pasar de 100 MB; si gana, limitar `max_depth`/`n_estimators` o avisar al usuario.
- Agregar a `requirements.txt` (si no están): `lightgbm`, `xgboost`, `pyarrow`, `joblib`.

### 1.1 Verificación de la estructura antes de iniciar (obligatoria)

**Objetivo:** confirmar que el repositorio está completo y que el entorno funciona **antes** de escribir código nuevo.
Este paso **solo revisa, no modifica nada**. Claude Code debe correr las revisiones, presentar al usuario una tabla
`Revisión | Estado (✅ / ⚠️ / ❌) | Detalle` y esperar su confirmación. Si algo falla, proponer la corrección y
aplicarla solo cuando el usuario la apruebe.

| # | Revisión | Qué se espera |
|---|---|---|
| 1 | Raíz del proyecto | Se está trabajando en `proyecto_product_development/` |
| 2 | Carpetas | Existen `data/raw`, `data/interim`, `data/processed`, `models`, `notebooks`, `predict_future_sales`, `references`, `reports`, `docs` |
| 3 | Datos crudos | En `data/raw/` están los 5 CSV: `sales_train.csv`, `items.csv`, `item_categories.csv`, `shops.csv`, `test.csv` |
| 4 | Salida del EDA | Existe `data/interim/sales_monthly.csv` (≈1,609,124 filas) |
| 5 | Notebook 01 | Existe `notebooks/01_exploratory_data_analysis.ipynb` |
| 6 | Paquete del proyecto | `from predict_future_sales.config import ...` y `from predict_future_sales.dataset import load_raw, category_group` funcionan |
| 7 | Rutas en `config.py` | Existen `RAW_DATA_DIR`, `INTERIM_DATA_DIR`, `PROCESSED_DATA_DIR`, `MODELS_DIR`, `FIGURES_DIR` |
| 8 | `features.py` | Existe `predict_future_sales/features.py`; informar si está vacío (plantilla) o si ya tiene código |
| 9 | Librerías | Se importan `pandas`, `numpy`, `sklearn`, `joblib`, `pyarrow`, `lightgbm`, `xgboost`, `statsmodels`, `matplotlib`, `seaborn`; reportar versiones y las que falten |
| 10 | Entorno virtual | El kernel/intérprete activo es el `.venv` del proyecto |
| 11 | Git | `git status` sin errores y `git remote -v` apunta a `lizaalvarado/proyecto_product_development` |
| 12 | `.gitignore` | `data/` está ignorado; informar si faltan las excepciones de la sección 1 para `.pkl` y `.csv` |
| 13 | Enunciado | `references/Proyecto_2_Pipeline_Predict_Future_Sales.pdf` existe |
| 14 | Plan | `docs/PROYECTO_2_PLAN.md` (este archivo) existe |
| 15 | Carga rápida | `load_raw(RAW_DATA_DIR)` carga sin error y `sales_train` tiene 2,935,849 filas y `test` 214,200 |

Script sugerido (multiplataforma, el equipo usa Windows; correrlo desde la raíz con el `.venv` activo):

```python
# verificar_estructura.py  — solo lectura, no modifica nada
from importlib import import_module
from pathlib import Path
import subprocess

root = Path.cwd()
ok = lambda c: "✅" if c else "❌"
print("Raíz:", root.name)

for d in ["data/raw", "data/interim", "data/processed", "models", "notebooks",
          "predict_future_sales", "references", "reports", "docs"]:
    print(ok((root / d).is_dir()), "carpeta", d)

for f in ["data/raw/sales_train.csv", "data/raw/items.csv", "data/raw/item_categories.csv",
          "data/raw/shops.csv", "data/raw/test.csv", "data/interim/sales_monthly.csv",
          "notebooks/01_exploratory_data_analysis.ipynb", "predict_future_sales/features.py",
          "references/Proyecto_2_Pipeline_Predict_Future_Sales.pdf", "docs/PROYECTO_2_PLAN.md"]:
    print(ok((root / f).is_file()), "archivo", f)

cfg = import_module("predict_future_sales.config")
for name in ["RAW_DATA_DIR", "INTERIM_DATA_DIR", "PROCESSED_DATA_DIR", "MODELS_DIR", "FIGURES_DIR"]:
    print(ok(hasattr(cfg, name)), "config", name)

for lib in ["pandas", "numpy", "sklearn", "joblib", "pyarrow", "lightgbm", "xgboost",
            "statsmodels", "matplotlib", "seaborn"]:
    try:
        m = import_module(lib); print("✅", lib, getattr(m, "__version__", ""))
    except ImportError:
        print("❌", lib, "NO instalado")

for cmd in (["git", "remote", "-v"], ["git", "check-ignore", "data/raw/sales_train.csv"]):
    print("$", " ".join(cmd)); print(subprocess.run(cmd, capture_output=True, text=True).stdout.strip())
```

El script se ejecuta desde la terminal y **no se guarda en el repositorio** (o se borra al terminar). Las revisiones 10
y 15 se hacen aparte: la 10 con `python -c "import sys; print(sys.executable)"` y la 15 cargando los datos con `load_raw`.

---

## 2. Hallazgos del EDA que condicionan esta fase

| Hallazgo (notebook 01) | Consecuencia en el pipeline |
|---|---|
| 0 nulos en todas las tablas | La imputación se debe **forzar** (ver 3.b) además de imputar los NaN naturales de los lags |
| 6 duplicados exactos, 1 precio = −1 | Se eliminan en la limpieza (`drop_duplicates`, `item_price > 0`) |
| Tiendas duplicadas: **0→57, 1→58, 11→10** | Mapeo `SHOP_MAP` aplicado a train **y a test** |
| Devoluciones (0.25 % de filas) | Se conservan: el objetivo es la venta **neta** |
| Outliers: `item_cnt_day` hasta 2,169 (envíos, bolsas); `item_price` hasta 307,980 (licencia corporativa) | Filtrar `item_cnt_day > 1000` y `item_price > 100000` antes de agregar |
| `item_cnt_month`: mediana 1, p99 = 17, asimetría 69 | Recortar objetivo y lags a [0, 20] |
| `item_price`: asimetría 10.75 | Transformación `log1p` del precio |
| PACF significativa solo en **rezago 1**; ACF en 1 y 2 | `lag_1` es el predictor principal; agregar `lag_2`, `lag_3` |
| Estacionalidad anual visible (rezago 12 ≈ 0.26–0.31), no significativa con 34 obs. | `lag_12` + `month` + bandera `is_december` |
| Tendencia de −22 % anual; ene–oct 2015 −26 % vs. 2014 | Variables de tendencia (`date_block_num`, medias móviles recientes); si no, se sobreestima nov-2015 |
| Noviembre +10 mil unidades sobre la tendencia | `month` como variable exógena |
| Ventas de lanzamientos concentradas en el primer mes | `item_age` (meses desde la primera venta), bandera `is_new_item` |
| Ciclo semanal (sábado 141 vs. lunes 77) | `n_weekend_days` y `days_in_month` del mes |
| `test` = 42 tiendas × 5,100 productos (producto cartesiano) | Entrenar sobre una **grilla** tienda × producto × mes con ceros |
| 40.8 % pares sin historial; 7.1 % productos nuevos (363) | Necesarias variables a nivel **categoría, tienda y ciudad** |
| 13 tiendas cerradas, ninguna en test; tiendas de evento 9 y 20 | La grilla mensual solo incluye tiendas activas en ese mes |
| Bolsa de compra (item 20949) vende 11× el segundo lugar | Revisar que no domine el error; analizar en el notebook 04 |

**Mecanismos de mapeo ya definidos en el EDA** (reutilizar, no reinventar):
- `SHOP_MAP = {0: 57, 1: 58, 11: 10}`
- `city` = primera palabra de `shop_name` sin `!`
- `cat_group` = `predict_future_sales.dataset.category_group(item_category_name)`
- Nuevos en esta fase: `shop_type` (ТЦ, ТРК, ТРЦ, ТК, Интернет-магазин, Цифровой, otros) y `subcategory`
  (parte de `item_category_name` después de `" - "`, p. ej. PS3, DVD, Blu-Ray).

---

## 3. Notebook `02_feature_exploration.ipynb`

**Salida:** lista escrita de variables y transformaciones, y `data/processed/features.parquet`.

### 3.a Carga y matriz mensual con lags

1. Cargar `data/raw` con `load_raw` y aplicar la **limpieza del EDA** (duplicados, precio ≤ 0, `SHOP_MAP`) más el
   **filtro de outliers** (`item_cnt_day > 1000`, `item_price > 100000`). Pasar esta lógica a `features.py`
   (`clean_sales(...)`) porque el notebook 05 la va a necesitar igual.
2. **Construir la grilla:** para cada mes, el producto cartesiano de *tiendas con venta ese mes × productos con venta ese
   mes*. Unir las ventas mensuales y **rellenar con 0** los meses sin venta. Recortar el objetivo a [0, 20].
3. **Agregar el mes 34:** las filas de `test.csv` (con `SHOP_MAP` aplicado y `date_block_num = 34`, objetivo `NaN`), para
   que sus lags se calculen con el mismo código.
4. Unir los atributos: `item_category_id`, `cat_group`, `subcategory`, `city`, `shop_type`.
5. **Determinar los lags adecuados:**
   - Mostrar la correlación de `item_cnt_month` con `lag_k` para k = 1…12 (sobre la grilla de los meses 12–33). Graficarla.
   - Reutilizar la evidencia del EDA (PACF/ACF).
   - **Propuesta inicial:** lags **1, 2, 3, 6 y 12** a nivel par; lag 1 (y opcionalmente 2–3) de los agregados.
   - Justificar en el markdown qué lags se quedan y por qué.

**Lags y variables propuestas** (todas calculadas con meses < t; para cada lag usar `shift` sobre `date_block_num` vía *merge*, nunca un `shift` de filas sin ordenar):

| Variable | Nivel | Lags |
|---|---|---|
| `item_cnt_month` | par tienda-producto | 1, 2, 3, 6, 12 |
| `item_mean_cnt` (media del producto en todas las tiendas) | producto | 1, 2, 3 |
| `shop_mean_cnt` | tienda | 1 |
| `cat_mean_cnt` | categoría | 1 |
| `shop_cat_mean_cnt` | tienda × categoría | 1 |
| `city_mean_cnt` | ciudad | 1 |
| `item_avg_price` | producto | 1 (+ `delta_price` = precio lag_1 vs. precio medio histórico) |
| `date_block_num`, `month`, `year`, `is_december`, `days_in_month`, `n_weekend_days` | calendario | — |
| `item_age` (meses desde la primera venta del producto), `pair_age`, `is_new_item` | ciclo de vida | — |
| `months_since_last_sale` del par | ciclo de vida | — |

Las medias por tienda / categoría / ciudad del mes anterior funcionan como **target encoding temporal** sin fuga.

Guardar la matriz (con *downcast*) en `data/processed/features.parquet`.

### 3.b Los seis procesos de ingeniería de características

Para cada proceso: (1) mostrar el problema en los datos, (2) aplicar al menos una operación **de forma exploratoria**
(sin crear operadores todavía) y (3) escribir el **criterio de selección**.

| # | Proceso | Variables | Operación propuesta | Criterio |
|---|---|---|---|---|
| i | Imputación numérica | `*_lag_k`, `*_mean_cnt_lag_1` | Constante **0** | NaN = no hubo venta en ese mes (o par sin historial) → 0 tiene significado real |
| i | Imputación numérica | `item_avg_price_lag_1`, `delta_price` | **Mediana por categoría** (y mediana global como respaldo) | Productos nuevos no tienen precio previo; la categoría aproxima su nivel de precio. Mediana por la asimetría (10.75) |
| ii | Imputación categórica | `city`, `shop_type`, `cat_group` | **Forzado:** borrar al azar ~2 % de los valores (`RANDOM_STATE`) e imputar con **moda** (o categoría `"Desconocido"`) | El dataset no tiene nulos; el enunciado pide forzarlo. Comparar ambas opciones y elegir |
| iii | Codificación categórica | `city`, `shop_type`, `cat_group`, `subcategory` | **One-Hot** (baja cardinalidad) para modelos lineales; **Ordinal** para árboles | — |
| iii | Codificación categórica | `shop_id`, `item_category_id` | Ordinal (como categórica nativa en LightGBM) + target encoding temporal (lags de medias) | Son las variables exógenas de **tienda/producto** que pide el enunciado |
| iii | Codificación categórica | `item_id` (~22 mil valores) | **No** usar one-hot; codificar con frecuencia o con los lags de `item_mean_cnt` | Alta cardinalidad |
| iv | Outliers | `item_cnt_day`, `item_price` (crudos) | Filtrado `>1000` / `>100000` | Decisión documentada en el EDA (7.c) |
| iv | Outliers | objetivo y lags de conteo | **Capping** a [0, 20] | Regla de la competencia; >99 % de las observaciones ya está en ese rango |
| v | Transformación numérica | `item_avg_price_lag_1` | `log1p` (comparar con Yeo-Johnson) | Asimetría 10.75; mostrar el histograma antes y después |
| v | Transformación numérica | lags de conteo | `log1p` (opcional, mostrar efecto) | Útil para modelos lineales |
| vi | Escalado | todas las numéricas | `StandardScaler` (comparar con `MinMaxScaler`) | Necesario para Ridge; neutral para árboles |

### 3.c Cierre: lista escrita del proceso

Terminar con una tabla final, en palabras, que indique **paso → variables → transformación → parámetros**, más los
mecanismos de mapeo (`SHOP_MAP`, `city`, `shop_type`, `cat_group`, `subcategory`). Esta tabla es la especificación que
implementa el notebook 03.

---

## 4. Notebook `03_feature_creation.ipynb`

**Salida:** `models/preprocessing_pipeline.pkl`.

1. Implementar en `predict_future_sales/features.py` los operadores necesarios (todos heredan de
   `BaseEstimator, TransformerMixin`, aprenden en `fit` y aplican en `transform`):
   - **`Mapper`**: no se cuenta con el código del Mapper visto en clase, así que se crea uno propio con esta firma
     (simple y documentada en el notebook):
     ```python
     class Mapper(BaseEstimator, TransformerMixin):
         """Reemplaza los valores de las columnas indicadas usando un diccionario."""
         def __init__(self, variables, mappings, default=None):
             self.variables = variables   # lista de columnas
             self.mappings = mappings     # dict {valor_original: valor_nuevo}
             self.default = default       # None = conservar los valores que no estén en el dict

         def fit(self, X, y=None):
             return self

         def transform(self, X):
             X = X.copy()
             for var in self.variables:
                 mapped = X[var].map(self.mappings)
                 X[var] = mapped.fillna(X[var] if self.default is None else self.default)
             return X
     ```
     Usos: `SHOP_MAP` (`shop_id`), `shop_id → city`, `shop_id → shop_type`, `item_category_id → cat_group`
     y codificación ordinal manual de `shop_type`. Si el equipo consigue después el Mapper de clase, se reemplaza
     esta clase por esa versión manteniendo los mismos usos.
   - `CategoryMedianImputer` (mediana por categoría, aprendida en `fit`).
   - `Clipper` (capping a [0, 20]).
   - Los demás se resuelven con sklearn: `SimpleImputer`, `OneHotEncoder(handle_unknown="ignore")`, `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`,
     `FunctionTransformer(np.log1p)`, `StandardScaler`, `ColumnTransformer`.
   - En el markdown del notebook, explicar qué hace el `Mapper` y por qué va dentro del pipeline (para que el mismo
     mapeo se aplique automáticamente a `test.csv` al cargar el `.pkl`).
2. Ensamblar el `Pipeline` de sklearn en el orden definido en 3.c (mapeo → imputación → outliers → transformación →
   codificación → escalado). Usar `set_output(transform="pandas")` para conservar los nombres de columnas.
3. **Ajustar (`fit`) solo con los meses 0–26.** Aplicar `transform` a 27–33 y mostrar el `shape`, las columnas resultantes
   y que no quedan NaN.
4. Guardar con `joblib.dump(pipeline, MODELS_DIR / "preprocessing_pipeline.pkl", compress=3)`. Volver a cargarlo y
   verificar que produce exactamente la misma salida.

**Decisión de diseño (definitiva): los lags se construyen FUERA del `.pkl`.** La grilla y los lags se generan con
funciones de `features.py` (`build_feature_matrix(sales, test)`), que usan **el mismo código** en los notebooks 02, 04
y 05. El `.pkl` contiene el `Mapper` y los seis procesos de ingeniería de características.

El notebook 03 debe incluir una celda markdown **"Decisión de diseño: lags fuera del pipeline"** que explique:
- Un lag no es una transformación fila a fila: para calcular `lag_1` del mes *t* se necesitan las ventas del mes *t−1*
  del mismo par, es decir, la **historia** de la serie. Los transformadores de sklearn procesan cada fila por separado.
- Meter los lags al `.pkl` obligaría a guardar dentro del archivo todo el historial de ventas (más peso, más complejidad
  y más riesgo de fuga de información si el historial incluye el mes que se predice).
- Es la práctica habitual en forecasting con modelos globales: primero se construye la matriz de lags respetando el
  orden temporal y después se aplica el pipeline de preprocesamiento.
- La coherencia entre entrenamiento e inferencia está garantizada porque **una sola función** (`build_feature_matrix`)
  genera los lags en todos los notebooks.
- Incluir un diagrama simple del flujo:
  `datos crudos → build_feature_matrix (limpieza + grilla + lags) → preprocessing_pipeline.pkl → modelo → predicción`.

---

## 5. Notebook `04_model_training_n_tunning.ipynb`

**Salida:** `models/full_pipeline.pkl` y `reports/model_results.csv`.

### Split
- Train: filas con `date_block_num` 0–26. Validación: 27–33. (Las filas 0–11 tienen `lag_12` NaN → lo resuelve la imputación.)
- Opcional y documentado: además, validar *walk-forward* en el mes 33, que es el más parecido al escenario real.

### Línea base (no cuenta entre los 15)
- `pred = lag_1` (ventas del mes anterior) y `pred = 0`. Su RMSE es la referencia a superar.

### Modelos (5 modelos × 3 configuraciones = 15)

| Modelo | Config A | Config B | Config C |
|---|---|---|---|
| `Ridge` | `alpha=0.1` | `alpha=1` | `alpha=10` |
| `RandomForestRegressor` *(entrenar con una muestra de ~1–2 M filas)* | `n_estimators=50, max_depth=10` | `100, 15` | `100, 20, min_samples_leaf=5` |
| `HistGradientBoostingRegressor` | `lr=0.1, max_iter=200, max_leaf_nodes=31` | `0.05, 400, 63` | `0.1, 300, 127, l2=1.0` |
| `XGBRegressor` (`tree_method="hist"`) | `lr=0.1, max_depth=6, n_estimators=300` | `0.05, 8, 600, subsample=0.8, colsample=0.8` | `0.1, 10, 300, min_child_weight=300` |
| `LGBMRegressor` | `lr=0.1, num_leaves=31, n_estimators=300` | `0.05, 63, 800, feature_fraction=0.8` | `0.03, 127, 1500, bagging_fraction=0.8, early stopping` |

- Cada modelo se entrena como `Pipeline([("prep", preprocessing_pipeline), ("model", estimador)])`. Ridge usa la rama
  con one-hot + escalado; los árboles pueden usar la rama ordinal (documentarlo).
- El *grid* se recorre con un bucle explícito sobre el split temporal (o `GridSearchCV` con `PredefinedSplit`), **nunca**
  con validación cruzada aleatoria.
- Para cada uno de los 15 registrar en `model_results.csv`: modelo, hiperparámetros, RMSE de train, RMSE de validación y
  tiempo de entrenamiento. Mostrar la tabla ordenada y una gráfica de barras del RMSE de validación.

### Selección y análisis del ganador
- Ganador = menor **RMSE de validación** (predicciones recortadas a [0, 20]).
- Mostrar **importancia de variables** y confirmar que `shop_id`, `item_category_id`, `city`, `shop_type` y las medias
  por tienda/producto están entre las variables usadas → evidencia de que **tienda y producto actúan como variables exógenas**.
- Analizar el error del ganador por `cat_group`, por tienda y para pares sin historial y productos nuevos.

### Pipeline final
1. **Reentrenar** la configuración ganadora con los meses **0–33** (más datos y la historia más reciente). Documentar el
   cambio y usar el número de iteraciones del *early stopping* si aplica.
2. Guardar `Pipeline([preprocesamiento, modelo_ganador])` en `models/full_pipeline.pkl` (`compress=3`) y revisar su tamaño (< 100 MB).

---

## 6. Notebook `05_inference_calculation.ipynb`

**Salida:** `submissions/submission.csv` (columnas `ID`, `item_cnt_month`).

1. Cargar `test.csv` y la historia (`sales_train.csv`). Construir las filas del **mes 34** con
   `features.build_feature_matrix` (mismo código del notebook 02; los lags salen de los meses 33, 32, 31…).
2. Cargar `models/full_pipeline.pkl` con `joblib.load` y llamar `predict`.
3. Recortar las predicciones a [0, 20].
4. **Validaciones antes de guardar:** 214,200 filas; `ID` único y en el mismo orden que `test.csv`; sin NaN; rango [0, 20].
   Mostrar la distribución de las predicciones y compararla con la del mes 33.
5. Guardar el CSV sin índice. Opcional: enviarlo a Kaggle
   (`kaggle competitions submit -c competitive-data-science-predict-future-sales -f submissions/submission.csv -m "..."`)
   y anotar el RMSE público en el notebook.

---

## 7. Entregables y checklist final

- [ ] `notebooks/02_feature_exploration.ipynb` ejecutado y con explicaciones
- [ ] `notebooks/03_feature_creation.ipynb` ejecutado y con explicaciones
- [ ] `notebooks/04_model_training_n_tunning.ipynb` ejecutado, con 15 modelos y la tabla de RMSE
- [ ] `notebooks/05_inference_calculation.ipynb` ejecutado
- [ ] `models/preprocessing_pipeline.pkl` (entregable 2)
- [ ] `models/full_pipeline.pkl` (entregable 3)
- [ ] `submissions/submission.csv` con `ID, item_cnt_month` y 214,200 filas (entregable 4)
- [ ] `.gitignore` con las excepciones de la sección 1; archivos < 100 MB
- [ ] `requirements.txt` actualizado
- [ ] `README.md` actualizado: descripción de la fase 2, cómo correr los notebooks, RMSE de validación del ganador
- [ ] Revisión de fuga de información: ningún lag usa el mes actual ni futuros; los transformadores se ajustaron solo con train
- [ ] Repositorio en GitHub actualizado (commits por notebook)

## 8. Decisiones tomadas

| Tema | Decisión |
|---|---|
| Operador Mapper | Se usa un `Mapper` **propio** en `features.py` (no se cuenta con el de clase) |
| Lags | Se construyen **fuera** del `.pkl` con `build_feature_matrix`; se explica en el notebook 03 |
| Hardware | 16 GB de RAM → *downcast*, parquet y muestreo para Ridge y RandomForest |
| Validación | Meses 0–26 train / 27–33 validación; reentrenar el ganador con 0–33 para el `.pkl` final |
| Objetivo | Recortado a [0, 20]; predicciones también |

Antes de empezar: copiar el PDF del enunciado a `references/` y revisar que `config.py` tenga `PROCESSED_DATA_DIR`
y `MODELS_DIR` (vienen por defecto en Cookiecutter Data Science v2).
