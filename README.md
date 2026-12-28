# Prevención Inteligente de Fraude en Tarjetas de Crédito (S6E11)

[![Portfolio Web](https://img.shields.io/badge/GitHub%20Pages-Gu%C3%ADa%20Interactiva%20Web-0284C7?style=flat-square&labelColor=0F1E36)](https://seb-glz22.github.io/kaggle-s6e11-credit-card-fraud/)
[![Documentación Zero-Black-Box](https://img.shields.io/badge/Documentaci%C3%B3n%20(ES)-Zero--Black--Box-6D28D9?style=flat-square&labelColor=0F1E36)](papers/documentacion-zero-black-box.md)
[![ROC-AUC 5-Fold](https://img.shields.io/badge/ROC--AUC%20CV-0.94783%20%C2%B1%200.00301-6D28D9?style=flat-square)](#resultados-validados-en-5-fold-cv)
[![PR-AUC OOF](https://img.shields.io/badge/PR--AUC%20OOF-0.51570%20(30.9%C3%97)-047857?style=flat-square)](#resultados-validados-en-5-fold-cv)
[![Descargar Data Archive](https://img.shields.io/badge/Data%20Archive-Descargar%20data.tar.xz%2035.23%20MiB%20%7C%20SHA--256-0F1E36?style=flat-square)](https://github.com/seb-glz22/kaggle-s6e11-credit-card-fraud/raw/main/outputs/data.tar.xz)

Proyecto integral de **Ciencia de Datos, Machine Learning Tabular y Riesgo Bancario** sobre **699,960 transacciones de entrenamiento** y **299,984 de calificación** (Kaggle Playground Series S6E11). Abarca desde ingeniería columnar en Apache Parquet y validación estratificada sin fuga de datos (*zero leakage*) hasta un **ensamble calibrado en espacio *log-odds*** (`40% LightGBM + 40% XGBoost + 20% HistGradientBoosting`), una **política operativa escalonada de tres bandas**, explicabilidad **SHAP** alineada con auditoría bancaria (Art. 22 GDPR) y hoja de ruta a producción bajo gobierno **SR 11-7**.

- **Documentación Zero-Black-Box (ES):** [`papers/documentacion-zero-black-box.md`](papers/documentacion-zero-black-box.md) *(guía pedagógica completa en 7 capítulos sin cajas negras: interiorización de la data, modelos y ensamble Log-Odds, métricas y 3 bandas, lectura de las 10 gráficas, GDPR, Fed SR 11-7 y glosario bilingüe)*.
- **Web interactiva Zero-Black-Box (GitHub Pages):** [`docs/index.html`](docs/index.html) *(resumen animado del ensamble ganador 40/40/20, mapa interactivo GDPR Art. 5/6/22/35, inspector ético SHAP y `customer_age`, comité GDPR/SR 11-7 de 20 casos, plan de vuelo SR 11-7 en 5 fases y simulador PSI; archivo histórico v1 en [`docs/v1/`](docs/v1/index.html))*.
- **Reporte corporativo completo:** [`outputs/reporte_corporativo_fraude_s6e11.md`](outputs/reporte_corporativo_fraude_s6e11.md) · [`outputs/reporte_corporativo_fraude_s6e11.pdf`](outputs/reporte_corporativo_fraude_s6e11.pdf).
- **Cuaderno técnico ejecutado (48 celdas, 0 errores):** [`s6e11_fraud_detection_pipeline.ipynb`](s6e11_fraud_detection_pipeline.ipynb).

---

## Impacto Ejecutivo y Métricas Clave

| Indicador de Negocio y Riesgo | Resultado Auditado | Lectura Ejecutiva |
| :--- | :---: | :--- |
| **ROC-AUC (5-Fold CV Estratificado)** | **`0.94783 ± 0.00301`** | Separación consistente entre fraude y compra legítima con varianza mínima (`OOF = 0.94778`). |
| **PR-AUC / Average Precision (OOF)** | **`0.51570`** | Multiplica por **30.9×** el azar (`0.0167`) y supera en `+0.0343` a un LightGBM por defecto. |
| **Calibración Probabilística** | **`LogLoss 0.04527` · `Brier 0.01094`** | Habilita decisiones financieras de pérdida esperada (`p̂ × monto`) sin distorsión por SMOTE. |
| **Cobertura en Top 5% de riesgo (`t = 0.057`)** | **`71.9%` fraudes · `74.4%` USD** | Captura `8,404` fraudes (**Lift `14.4×`**) manteniendo sin fricción al `96.1%` de clientes buenos. |
| **Escenario fricción mínima — Óptimo F1 (`t = 0.253`)** | **`55.8%` Prec · `46.2%` Rec** | Alerta solo `1.38%` del tráfico; `99.4%` de las compras legítimas pasan intactas. |
| **Beneficio neto simulado (`$15/FP`, `t = 0.109`)** | **`$637,937`** | Captura `61.7%` del fraude (`2.90%` alertas) bajo costo operativo proxy declarado. |
| **Ingeniería de Datos (Parquet + Downcasting)** | **`-88.5%` RAM · `24.2×` lectura** | Reduce `train` de `94.0 MB` a `13.6 MB` en disco y de `273.5 MB` a `31.4 MB` en memoria. |

### Política Operativa Recomendada (3 Bandas)

1. **Banda Verde (`p < 0.057` · `95.0%` del tráfico):** aprobación instantánea sin fricción (`96.1%` de compras legítimas intactas).
2. **Banda Ámbar (`0.057 ≤ p < 0.253` · `3.62%` del tráfico):** reto biométrico / OTP / 3D Secure (*step-up*), rescatando **`3,007` fraudes adicionales** (`+25.7 pp` de recall) sin bloqueos duros.
3. **Banda Roja (`p ≥ 0.253` · `1.38%` del tráfico):** bloqueo preventivo o revisión prioritaria (`55.8%` precisión; `65.2%` por encima de `p = 0.353`).

---

## Resultados Validados en 5-Fold CV

| Experimento | Familia | Vars | ROC-AUC CV | PR-AUC OOF | LogLoss OOF | Brier OOF |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1. LogisticRegression (Baseline) | Lineal (GLM) | 24 | `0.94139 ± 0.00348` | `0.48623` | `0.04725` | `0.01134` |
| 2. LightGBM Default (Raw) | LightGBM | 24 | `0.94420 ± 0.00360` | `0.48145` | `0.04708` | `0.01140` |
| 3. LightGBM Tuned `d=2` (Raw) | LightGBM | 24 | `0.94742 ± 0.00291` | `0.51423` | `0.04537` | `0.01096` |
| 4. LightGBM Tuned + FE | LightGBM | 34 | `0.94755 ± 0.00276` | `0.51366` | `0.04540` | `0.01097` |
| 5. XGBoost Tuned + FE | XGBoost | 34 | `0.94765 ± 0.00317` | `0.51489` | `0.04531` | `0.01095` |
| 6. HistGradientBoosting + FE | Sklearn HGB | 34 | `0.94728 ± 0.00301` | `0.51240` | `0.04550` | `0.01099` |
| **7A. Log-Odds Blend (40/40/20) ★** | **Ensamble** | **34** | **`0.94783 ± 0.00301`** | **`0.51570`** | **`0.04527`** | **`0.01094`** |
| 7B. Meta-Stacking Log-Odds (OOF) | Ensamble | 34 | `0.94777 ± 0.00302` | `0.51529` | `0.04528` | `0.01095` |

---

## Estructura del Repositorio

```text
.
├── README.md                                  # Resumen ejecutivo, métricas y guía de publicación
├── papers/
│   └── documentacion-zero-black-box.md        # Documentación Zero-Black-Box completa (7 capítulos)
├── assets/diagrams/                           # 5 diagramas vectoriales SVG (Light + Dark GitHub)
├── .gitignore                                 # Excluye datasets pesados, archivos comprimidos y cachés
├── s6e11_fraud_detection_pipeline.ipynb       # Pipeline completo reproducible (48 celdas, SEED=42)
├── docs/                                      # Sitio estático listo para GitHub Pages (/docs)
│   ├── .nojekyll
│   ├── index.html                             # Portafolio interactivo (0 dependencias CDN)
│   ├── styles.css
│   ├── app.js
│   └── assets/                                # PDF ejecutivo, manifiesto SHA-256 y 10 figuras 300 DPI
├── outputs/
│   ├── data.tar.xz                            # 35.23 MiB (archivo único LZMA2-9 con raw/ + data_optimized/)
│   ├── reporte_corporativo_fraude_s6e11.md    # Reporte corporativo fuente
│   ├── reporte_corporativo_fraude_s6e11.pdf   # Reporte corporativo PDF
│   ├── DATA_ARCHIVAL_REPORT.md                # Benchmark de compresión y auditoría SHA-256
│   ├── data_archive_verification.json         # Evidencia estructurada de descompresión y esquemas
│   ├── data_sha256_manifest.json / .sha256    # Manifiesto SHA-256 de los 6 archivos originales
│   └── figures/                               # Biblioteca visual 01..10 (300 DPI)
└── [excluidos por .gitignore]
    ├── raw/                                   # 148.00 MB (CSV originales — incluidos en outputs/data.tar.xz)
    ├── data_optimized/                        # 22.44 MB (Parquet optimizados — incluidos en outputs/data.tar.xz)
    └── submission.csv                         # 8.55 MB (299,984 predicciones verificadas)
```

---

## Datos Empaquetados Sin Pérdida y Verificación SHA-256

Los 6 archivos de `raw/` y `data_optimized/` (`162.54 MiB` sin comprimir; `45.80 MiB` en el ZIP original) están empaquetados y versionados directamente en **[`outputs/data.tar.xz`](https://github.com/seb-glz22/kaggle-s6e11-credit-card-fraud/raw/main/outputs/data.tar.xz)** (`tar` + XZ/LZMA2 nivel 9 sólido), seleccionado tras superar empíricamente a `data.tar.zst` nivel 22 (`37.33 MiB`, `382.02 s`) y a `data.7z` nivel 9 (`35.23 MiB`, `+6 KB`):

- **Descarga directa:** [`outputs/data.tar.xz`](https://github.com/seb-glz22/kaggle-s6e11-credit-card-fraud/raw/main/outputs/data.tar.xz) (`35.23 MiB` · `36,937,844` bytes) — **ratio `4.61×` (`-78.33%`)**, ahorrando `10.57 MiB` frente al ZIP original.
- **Tiempos auditados:** `93.07 s` de compresión · **`1.98 s`** de extracción completa en directorio temporal.
- **Integridad verificada:** `6/6` coincidencias exactas de **SHA-256**, bytes, número de filas (`699,960` train · `299,984` test/sample) y esquemas (CSV + Parquet v2). Detalle completo en [`outputs/DATA_ARCHIVAL_REPORT.md`](outputs/DATA_ARCHIVAL_REPORT.md).
- **SHA-256 de `outputs/data.tar.xz`:** `d5674d3d31bc19cc3ba035b3bd410f6c8991ca919652690a3557b7c535835ce0`

```bash
# Extraer raw/ y data_optimized/ en la raíz del repositorio y verificar integridad SHA-256
tar -J -xf outputs/data.tar.xz -C .
sha256sum -c outputs/data_sha256_manifest.sha256
```

---

## Publicación en GitHub Pages y Gestión de Datos Pesados

### 1. Publicar el sitio interactivo en GitHub Pages
1. En el repositorio de GitHub acceder a **Settings → Pages → Build and deployment**.
2. Seleccionar **Source:** `Deploy from a branch`, **Branch:** `main`, **Folder:** `/docs` y pulsar **Save**.
3. El portafolio quedará disponible en `https://seb-glz22.github.io/kaggle-s6e11-credit-card-fraud/` (el archivo `docs/.nojekyll` asegura el servicio estático directo sin reprocesado Jekyll).

### 2. Higiene del repositorio y alojamiento de `outputs/data.tar.xz`
- **Incluido en `main` (sin Git LFS):** [`outputs/data.tar.xz`](outputs/data.tar.xz) (`35.23 MiB`, por debajo del umbral de 50 MB / límite de 100 MB de GitHub) se versiona directamente mediante la excepción `!outputs/data.tar.xz` en `.gitignore`, permitiendo clonar o descargar el dataset íntegro sin cuotas de Git LFS.
- **Excluido de Git (`.gitignore`):** carpetas descomprimidas (`raw/`, `data_optimized/`), otros archivos comprimidos (`*.tar.*`, `*.7z`, `*.zip`), `*.csv`, `*.parquet`, `submission.csv` y cachés de entorno/ejecución.

---

## Stack Técnico y Metodología Aplicada

- **Ingeniería y optimización de datos:** Python 3.13, Pandas, PyArrow / Apache Parquet (Snappy) con *downcasting* estricto de tipos y empaquetado sin pérdida XZ/LZMA2 con manifiesto SHA-256.
- **Modelado tabular y validación:** Scikit-Learn (`StratifiedKFold`, `ColumnTransformer`, `LogisticRegression`, `HistGradientBoostingClassifier`), LightGBM, XGBoost y ensamble calibrado en espacio *log-odds* (`SEED = 42`, cero fuga de datos entre folds).
- **Explicabilidad y gobierno bancario:** `shap.TreeExplainer` (importancia global y *reason codes* locales auditables bajo Art. 22 GDPR), análisis costo-beneficio de umbrales, monitoreo de deriva (PSI) y marco de gestión de riesgo de modelos (SR 11-7).
- **Visualización y portafolio web:** Matplotlib/Seaborn (300 DPI) y sitio estático responsivo en HTML5/CSS3/JS puro sin dependencias externas.
