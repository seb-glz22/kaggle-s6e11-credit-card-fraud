# Prevención Inteligente de Fraude en Tarjetas de Crédito
## Reporte Corporativo Ejecutivo, Análisis de Riesgo y Hoja de Ruta a Producción

| Campo | Detalle |
| :--- | :--- |
| **Iniciativa / Caso Analizado** | Motor Predictivo de Fraude Transaccional — Kaggle Playground Series S6E11 |
| **Audiencia Objetivo** | Dirección de Riesgos, Banca de Consumo, Medios de Pago, Cumplimiento y Tecnología |
| **Fuente Auditada (100% trazable)** | `outputs/s6e11_fraud_detection_pipeline.ipynb` (48 celdas ejecutadas sin errores) |
| **Volumen Evaluado** | `699,960` transacciones de entrenamiento · `299,984` transacciones de calificación |
| **Solución Recomendada** | Ensamble calibrado *Log-Odds* (`40% LightGBM + 40% XGBoost + 20% HistGradientBoosting`) |
| **Desempeño Validado (5-Fold CV)** | **ROC-AUC `0.94783 ± 0.00301`** · **PR-AUC `0.51570`** · **LogLoss `0.04527`** |
| **Fecha de Emisión** | Diciembre 2026 |

---

## 1. Resumen Ejecutivo

En una cartera emisora de tarjetas, el fraude no se resuelve bloqueando más transacciones, sino **bloqueando mejor**. Sobre las `699,960` operaciones analizadas en este estudio, apenas `11,689` son fraudulentas (`1.67%`, una por cada `58.88` compras legítimas), pero concentran **`$1,291,687.48`** en pérdida bruta con un ticket medio fraudulento de **`$110.50`** frente a una mediana general de `$27.25`. Un sistema impreciso destruye margen por dos vías simultáneas: deja pasar pérdidas directas por contracargos o frena compras legítimas y empuja a buenos clientes a usar la tarjeta de otro banco.

La solución desarrollada y validada mediante validación cruzada estratificada de 5 folds —un **ensamble calibrado en espacio *log-odds* de tres familias independientes de árboles impulsados por gradiente (`LightGBM`, `XGBoost` y `HistGradientBoosting`)**— alcanza un **ROC-AUC de `0.94783 ± 0.00301`** (`OOF = 0.94778`) y un **PR-AUC de `0.51570`**, superando tanto a una Regresión Logística de referencia (`ROC-AUC 0.94139`, `PR-AUC 0.48623`) como a un modelo estándar de LightGBM sin ajuste estructural (`ROC-AUC 0.94420`, `PR-AUC 0.48145`).

| Indicador Clave de Negocio y Riesgo | Valor Auditado | Lectura para Dirección |
| :--- | :---: | :--- |
| **Capacidad de ordenamiento global (ROC-AUC 5-Fold)** | **`0.94783 ± 0.00301`** | Alta separación entre fraude y compra legítima con varianza mínima entre particiones. |
| **Precisión sobre clase minoritaria (PR-AUC OOF)** | **`0.51570`** | Multiplica por **30.9×** la tasa base aleatoria (`0.0167`) y supera en `+0.0343` a un GBDT por defecto. |
| **Cobertura operativa en Top 5% de riesgo (`t = 0.057`)** | **`71.9%` fraudes · `74.4%` USD** | Al retar solo al 5% más riesgoso se capturan `8,404` fraudes (**Lift `14.4×`**) sin fricción para el `96.1%` de clientes buenos. |
| **Escenario de fricción mínima — Óptimo F1 (`t = 0.253`)** | **`55.8%` Prec · `46.2%` Rec** | Alerta solo el `1.38%` del tráfico total; `99.4%` de las compras legítimas pasan intactas. |
| **Beneficio neto simulado (`$15 USD` por alerta FP, `t = 0.109`)** | **`$637,937`** | Captura `61.7%` del fraude (`2.90%` alertas) bajo costo operativo proxy declarado en el cuaderno. |
| **Eficiencia de datos (Parquet Snappy + tipos optimizados)** | **`-88.5%` RAM · `24.2×` lectura** | Reduce `train` de `94.0 MB` a `13.6 MB` en disco y de `273.5 MB` a `31.4 MB` en memoria. |

> **Decisión recomendada para el Comité de Riesgos:** aprobar el paso a **Fase 2 (piloto controlado y validación con costos reales)** utilizando la probabilidad calibrada del ensamble no para imponer un bloqueo binario único, sino para operar una **política escalonada de tres bandas**: aprobación sin fricción por debajo de `p = 0.057`, reto biométrico/OTP (*step-up authentication*) entre `0.057` y `0.253`, y bloqueo preventivo o revisión prioritaria por encima de `0.253`.

---

## 2. El Problema en el Día a Día Bancario

Quien gestiona un portafolio de tarjetas vive una tensión constante entre dos áreas del mismo banco: **Riesgo Antifraude**, que responde por las pérdidas de contracargos, y **Medios de Pago / Experiencia del Cliente**, que defiende la tasa de aprobación y la permanencia de la tarjeta como medio principal en la billetera del tarjetahabiente.

Cuando un cliente intenta pagar un vuelo o una compra en supermercado y recibe un rechazo falso (*false decline*), el daño excede el costo de una llamada al *call center*. En banca minorista, un rechazo injustificado suele traducirse en pérdida inmediata de comisión de intercambio y en sustitución permanente del plástico. Por eso, medir un detector de fraude con *Accuracy* sería un error operativo grave: aprobar ciegamente el 100% de las transacciones de esta base daría un `98.33%` de exactitud aparente mientras el banco absorbe el 100% de los `$1.29 millones` en fraude.

El análisis exploratorio sobre las `699,960` operaciones reveló cinco patrones concretos que reflejan cómo operan los ataques actuales:

1. **Dos modalidades distintas según el monto (`amount_usd`):** la tasa de fraude dibuja una **curva en U** por deciles. Las compras más bajas (`$1–$9`: **`1.63%`**) presentan mayor riesgo que el consumo diario habitual (`$27–$32`: **`1.20%`**) debido a pruebas rápidas de tarjetas comprometidas (*card testing*), antes de dispararse en el decil superior (`>$90`: **`2.92%`**), donde el atacante liquida el límite disponible.
2. **Brecha de `12.9×` según el método de autenticación:** operar sin autenticación (`No Authentication`) concentra un **`6.44%`** de fraude frente a **`1.47%`** en `3D Secure`, **`1.41%`** en `OTP`, **`0.87%`** en `PIN` y apenas **`0.50%`** en `Biometric`.
3. **Concentración en comercios de rápida conversión a efectivo:** `Gift Cards` (**`7.30%`**), `Crypto Exchange` (**`6.53%`**), `Gaming` (**`5.51%`**) y `Electronics` (**`3.08%`**) multiplican el riesgo frente a rubros cotidianos como `Groceries` (`1.11%`) u `Online Retail` (`1.11%`).
4. **Efecto multiplicativo al combinarse alertas de red y comportamiento:** cada bandera individual ya eleva el riesgo —`ip_country_mismatch` (`16.50%`, **Lift `9.88×`**), `is_ai_generated_scam_attempt` (`15.22%`, **Lift `9.12×`**), `billing_shipping_mismatch` (`12.99%`, **Lift `7.78×`**) y `is_foreign_transaction` (`12.57%`, **Lift `7.53×`**)—, pero cuando coinciden varias señales el riesgo escala de forma casi vertical: `0.70%` (0 banderas), `3.61%` (1), `18.18%` (2), `51.89%` (3), `83.93%` (4) y `100.0%` (5 banderas activas).
5. **Exposición creciente en clientes de mayor edad:** la tasa de fraude aumenta de manera monotónica con `customer_age`, pasando de **`0.41%`** en el segmento de 18 a 25 años a **`2.57%`** entre 66 y 75 años y **`2.82%`** en mayores de 75 años (casi 7× más incidencia), patrón consistente con campañas de ingeniería social y estafas dirigidas.

![Patrones comparativos de fraude frente a transacciones legítimas](figures/05_fraud_distributions_numeric_and_categorical.png)

*Figura 1. Anatomía del fraude en la cartera analizada: desplazamiento de riesgo de comercio y velocidad, patrón en U por monto, brechas por autenticación/rubro y escalada exponencial al coincidir banderas de red y comportamiento.*

---

## 3. Enfoque Analítico y Decisiones Clave Traducidas a Negocio

Cada decisión técnica del cuaderno `s6e11_fraud_detection_pipeline.ipynb` respondió a un criterio de confiabilidad, prevención de sesgos o eficiencia operativa. La siguiente matriz conecta las seis decisiones estructurales del proyecto con su efecto directo en el negocio:

| Decisión Técnica Ejecutada | Hallazgo que la Motivó | Impacto Directo en Negocio y Riesgo |
| :--- | :--- | :--- |
| **1. Conversión a Apache Parquet + *downcasting* de tipos** | Los CSV originales ocupaban `141.1 MB` en disco y `393.0 MB` en RAM con lecturas lentas y sin contrato de tipos. | Ahorro de **`85.6%`** en disco y **`88.5%`** en RAM (`train`: `273.5 → 31.4 MB`), lectura **`24.2×`** más rápida (`5.32 s → 0.22 s`) y tipos unificados train/test para evitar fallas en inferencia. |
| **2. Auditoría de integridad, deriva y privacidad antes de modelar** | Verificación previa a cualquier ETL: `0` nulos, `0` duplicados, `0` valores negativos, `0` solapamiento de IDs o registros train/test y `0` PII real. | Confirma deriva nula entre train y test (`|Δμ|/σ ≤ 0.0052` en todas las numéricas), garantizando que la validación cruzada estima fielmente el desempeño fuera de muestra. Se añadió imputación defensiva por fold para proteger futuros lotes productivos. |
| **3. Conservar el 100% de los valores extremos (*outliers*)** | Los puntos fuera del rango IQR concentran entre `1.5×` y **`10.6×`** más fraude (`cvv_retry_count ≥ 1`: `9.85%`; `merchant_risk_score` extremo: `10.00%`; `velocity_score` extremo: `9.24%`). | Evita el error clásico de limpiar o recortar (*clipping*) los casos donde precisamente se concentra el mayor riesgo financiero de la cartera. |
| **4. Restringir profundidad a `max_depth=2` (`num_leaves=4`) + L1/L2** | LightGBM por defecto (`num_leaves=31`) memorizó bolsas ruidosas del `1.67%` minoritario y empeoró el PR-AUC (`0.4814`) frente a una simple Regresión Logística (`0.4862`). | Al alinear el modelo a efectos principales escalonados + interacciones de 2 vías, **ROC-AUC saltó `+0.00322`** y **PR-AUC saltó `+0.03278`** en los 5 folds, reduciendo además la dispersión entre particiones. |
| **5. *Feature Engineering* selectivo sin fuga de datos (`FraudFoldPreprocessor`)** | Pruebas de ablación mostraron que ratios colineales y *target encoding* de pares diluían los splits en árboles de `d=2`, mientras que la densidad empírica y centavos sí aportaban señal limpia. | Solo entraron las **10 variables que ganaron su lugar empíricamente** (8 frecuencias relativas ajustadas *estrictamente dentro de cada fold de entrenamiento* + `amount_cents` e `is_round_dollar`), garantizando **cero *data leakage***. |
| **6. Ensamble en espacio *log-odds* de 3 familias GBDT independientes** | `LightGBM`, `XGBoost` y `HistGradientBoosting` comparten estructura óptima (`d=2`) pero difieren en discretización, particionado categórico y regularización (correlación *logit* `0.9923–0.9924`). | Combinar las tres familias en *log-odds* (`40/40/20`) bate a todo modelo individual en **las cuatro métricas a la vez** (ROC-AUC, PR-AUC, LogLoss y Brier), produciendo probabilidades bien calibradas sin alterar la tasa real (`1.67%`) con SMOTE ni *undersampling*. |

### Por qué una decisión de limpieza estándar habría salido cara

En proyectos tabulares genéricos suele aplicarse una regla automática para eliminar o acotar valores fuera de `Q3 + 1.5 × IQR`. En tarjetas de crédito, esa receta destruye exactamente la señal que paga el proyecto. Como documenta la Figura 2, en seis variables críticas los valores estadísticamente "anómalos" multiplican la tasa de fraude respecto al comportamiento normal, encabezados por los reintentos de CVV (`10.6×`), el riesgo extremo del comercio (`6.6×`) y picos de velocidad (`5.7×`).

![Evidencia empírica de outliers como señal de fraude](figures/03_outliers_fraud_signal.png)

*Figura 2. Contraste de tasa de fraude dentro frente a fuera de los límites IQR. En lugar de recortar colas pesadas, la arquitectura conserva íntegros los valores extremos y delega los cortes a árboles regularizados.*

### Significancia estadística frente a relevancia de negocio

Con casi `700,000` registros, incluso diferencias sin valor operativo arrojan `p < 0.001`. Variables como `card_type` (`p < 0.00001`) y `channel` (`p = 0.0006`) resultan estadísticamente significativas, pero su tamaño de efecto práctico es mínimo (**V de Cramér `0.0064` y `0.0053`**; la tasa de fraude en `Online` es `1.74%` frente a `1.55%` en `Contactless`). En contraste, `ip_country_mismatch` (`V = 0.1482`), `auth_method` (`V = 0.1243`) e `is_foreign_transaction` (`V = 0.1128`) mueven la aguja operativa. Priorizar por tamaño de efecto y *lift* evita diseñar reglas complejas sobre ruido estadístico.

---

## 4. Resultados, Impacto Operativo, Explicabilidad y Trade-offs

### 4.1 Desempeño validado en 5 Folds Estratificados

Todos los experimentos se entrenaron y evaluaron sobre exactamente las mismas cinco particiones estratificadas (`139,992` filas y `2,337–2,338` fraudes por fold de validación), asegurando comparaciones estrictamente homogéneas:

| Experimento | Familia | Variables | ROC-AUC CV (Media ± Std) | ROC-AUC OOF | PR-AUC (OOF) | LogLoss (OOF) | Brier (OOF) | Tiempo CPU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. LogisticRegression (Baseline)** | Lineal (GLM) | 24 (Raw) | `0.94139 ± 0.00348` | `0.94136` | `0.48623` | `0.04725` | `0.01134` | 79.8 s |
| **2. LightGBM Default (Raw)** | LightGBM | 24 (Raw) | `0.94420 ± 0.00360` | `0.94413` | `0.48145` | `0.04708` | `0.01140` | 157.5 s |
| **3. LightGBM Tuned `d=2` (Raw)** | LightGBM | 24 (Raw) | `0.94742 ± 0.00291` | `0.94738` | `0.51423` | `0.04537` | `0.01096` | 523.6 s |
| **4. LightGBM Tuned + FE** | LightGBM | 34 (FE) | `0.94755 ± 0.00276` | `0.94741` | `0.51366` | `0.04540` | `0.01097` | 415.6 s |
| **5. XGBoost Tuned + FE** | XGBoost | 34 (FE) | `0.94765 ± 0.00317` | `0.94765` | `0.51489` | `0.04531` | `0.01095` | 626.9 s |
| **6. HistGradientBoosting + FE** | Sklearn HGB | 34 (FE) | `0.94728 ± 0.00301` | `0.94725` | `0.51240` | `0.04550` | `0.01099` | 603.9 s |
| **7A. Log-Odds Blend (40/40/20) [Ganador]** | **Ensamble** | **34 (FE)** | **`0.94783 ± 0.00301`** | **`0.94778`** | **`0.51570`** | **`0.04527`** | **`0.01094`** | **0.1 s** |
| **7B. Meta-Stacking Log-Odds (OOF)** | Ensamble | 34 (FE) | `0.94777 ± 0.00302` | `0.94770` | `0.51529` | `0.04528` | `0.01095` | 7.7 s |

Dos hallazgos destacan en esta tabla. Primero, el **ensamble fijo `40/40/20` en espacio *log-odds* (`7A`)** superó levemente al meta-aprendiz logístico entrenado fuera de muestra (`7B`, que asignó pesos relativos `0.306 LGBM / 0.506 XGB / 0.188 HGB`), demostrando que la combinación parsimoniosa sin parámetros extra generaliza con menor varianza. Segundo, el diagrama de confiabilidad del cuaderno (`07_roc_pr_curves_and_calibration.png`) confirma que `7A` sigue de cerca la diagonal de calibración perfecta (`Brier = 0.01094`), lo que habilita decisiones financieras basadas en pérdida esperada (`p̂ × monto`).

![Comparación experimental en 5 folds](figures/06_model_comparison_cv.png)

*Figura 3. Progresión cuantitativa entre experimentos en validación cruzada estratificada de 5 folds. El salto principal surge al restringir la profundidad a interacciones de 2 vías (`d=2`), seguido por la ganancia del feature engineering y la reducción de varianza del ensamble de tres familias.*

### 4.2 Traducción a Escenarios Operativos y Política de Tres Bandas

Un puntaje de `0.9478` en ROC-AUC solo genera valor cuando se traduce a umbrales operativos acordes con la capacidad de monitoreo y el apetito de fricción del banco. Evaluando las predicciones OOF del ensamble ganador sobre el total de `699,960` transacciones (`$1,291,687.48` en fraude):

| Escenario / Banda de Revisión | Umbral t | Volumen Alertado | Fraudes Capturados | Recall Fraudes | Recall Monto USD | Precisión | Lift vs. Azar |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 1% más riesgoso** | `0.3533` | `6,999` (`1.00%`) | `4,566` | `39.06%` | `41.01%` | `65.24%` | `39.1×` |
| **Óptimo F1 (fricción mínima)** | `0.2530` | `9,672` (`1.38%`) | `5,397` | `46.20%` | *No tabulado* | `55.80%` | `33.4×` |
| **Top 2% más riesgoso** | `0.1693` | `13,999` (`2.00%`) | `6,308` | `53.97%` | `56.17%` | `45.06%` | `27.0×` |
| **Óptimo Costo (`$15/FP`)** | `0.1090` | `2.90%` del tráfico | *No tabulado* | `61.70%` | *Beneficio neto `$637,937`* | `35.50%` | `21.3×` |
| **Top 5% más riesgoso** | `0.0570` | `34,998` (`5.00%`) | `8,404` | **`71.90%`** | **`74.37%`** | `24.01%` | `14.4×` |
| **Top 10% más riesgoso** | `0.0238` | `69,996` (`10.00%`) | `9,707` | `83.04%` | `85.14%` | `13.87%` | `8.3×` |
| **Índice Youden (`J = 0.7493`)** | `0.0150` | `14.13%` del tráfico | *No tabulado* | `87.80%` | *No tabulado* | *FPR `12.88%`* | *No tabulado* |

> *Nota de trazabilidad:* Las celdas marcadas como *No tabulado* corresponden a desgloses que no fueron impresos explícitamente en la celda 39 del cuaderno; se conservan estrictamente las cifras auditadas sin aproximaciones.

Un resultado directo a favor del estado de resultados: en todas las bandas Top-K, el **Recall sobre monto en dólares supera al Recall sobre número de transacciones** (por ejemplo, `74.37%` del dinero frente a `71.90%` de casos en Top 5%), porque el modelo prioriza con mayor eficacia los ataques de ticket elevado.

**Política operativa recomendada en tres bandas:**

- **Banda Verde (`p < 0.057` — `95.0%` del tráfico):** aprobación instantánea sin fricción. Mantiene intacta la experiencia del `96.1%` de las compras legítimas.
- **Banda Ámbar (`0.057 ≤ p < 0.253` — `3.62%` del tráfico):** desafío dinámico de baja fricción (*step-up* biométrico, notificación *push* en app o 3D Secure). Permite rescatar `3,007` fraudes adicionales (`+25.7` puntos de recall) sin recurrir a bloqueos duros.
- **Banda Roja (`p ≥ 0.253` — `1.38%` del tráfico):** bloqueo preventivo automático o escalamiento inmediato a analista antifraude. Más de la mitad de estas alertas (`55.8%`, y `65.2%` por encima de `p = 0.353`) son fraude confirmado, afectando apenas al `0.6%` de las transacciones legítimas (`4,275` falsos positivos sobre `688,271` compras buenas).

![Análisis de umbral de decisión y matrices de confusión](figures/08_threshold_business_analysis_and_confusion.png)

*Figura 4. Compromiso entre precisión, recall y F1 a lo largo de los umbrales de probabilidad, junto con las matrices de confusión en el punto óptimo F1 (`t = 0.253`) y en la política operativa Top 5% (`t = 0.057`).*

### 4.3 Explicabilidad y Auditoría Regulatoria (SHAP)

Un motor antifraude desplegado en banca debe explicar sus decisiones ante clientes, analistas y auditores (en línea con requisitos de explicabilidad como el Art. 22 de GDPR y prácticas de *Model Risk Management*). El análisis con `shap.TreeExplainer` sobre una muestra estratificada de `5,000` transacciones de validación (`0.84 s` en CPU) confirma que el modelo aprende relaciones económicamente coherentes:

- **Top señales globales (impacto medio absoluto en *log-odds*):** `merchant_risk_score` (`0.836`), `velocity_score` (`0.733`), `cvv_retry_count` (`0.519`), `auth_method` (`0.440`), `is_new_merchant` (`0.410`) y `customer_age` (`0.409`), seguidas de `merchant_category` (`0.150`), `ip_country_mismatch` (`0.128`), `used_vpn` (`0.124`) y `hours_since_last_txn` (`0.123`).
- **Validación del *Feature Engineering*:** dos variables derivadas de densidad empírica —`freq_customer_age` (`#11`, `0.117`) y `freq_hours_since_last_txn` (`#15`, `0.096`)— ingresaron al Top 15 global.
- **Trazabilidad transacción por transacción (*Reason Codes*):** en el fraude real auditado (`Prob = 1.000`), el modelo descompone el riesgo en factores concretos que un analista entiende en segundos: 2 reintentos de CVV (`+3.83`), discrepancia facturación/envío (`+2.25`), país de IP inconsistente (`+2.13`), ausencia de autenticación (`+1.49`), uso de VPN (`+1.36`) y riesgo elevado del comercio (`+1.28`). En la transacción legítima auditada (`Prob = 0.0003`), cliente joven (`-0.98`), comercio normal (`-0.34`), comercio habitual (`-0.20`), cero fallos de CVV (`-0.19`) y rubro `Groceries` (`-0.18`) empujan el riesgo a cero.

![Interpretabilidad global y local mediante SHAP](figures/09_shap_interpretability.png)

*Figura 5. Descomposición SHAP global (Top 15, resaltando en púrpura las variables engineered) y explicaciones locales en log-odds para un fraude detectado y una compra legítima aprobada.*

### 4.4 Verificación de Salida (`submission.csv`), Limitaciones y Riesgos a Vigilar

La inferencia final sobre las `299,984` transacciones de `test.csv` (`outputs/submission.csv`, `8.16 MB`) superó todas las aserciones automáticas de integridad: columnas e IDs idénticos a `sample_submission.csv`, cero `NaN` o infinitos, probabilidades acotadas en `[0.000002, 0.999628]`, media predicha de **`0.016641`** (alineada con el `0.016700` real de entrenamiento) y estadístico **Kolmogorov-Smirnov de `0.00330`** frente a las predicciones OOF (`10_submission_sanity_distribution.png`).

Para tomar decisiones responsables, Dirección debe considerar **cinco limitaciones y riesgos explícitos** que hoy no están resueltos en este prototipo:

1. **Ausencia de identificador de tarjeta/cliente (`card_id`) y origen sintético:** el cuaderno trabaja con transacciones independientes de una competencia sintética (S6E11). En un banco real, gran parte del poder predictivo proviene del **comportamiento histórico propio de cada tarjeta** (ej. desviación del monto actual frente al promedio de los últimos 30 días de ese mismo cliente y secuencias de comercios en tiempo real).
2. **Matriz de costos financieros aún ilustrativa:** el cuaderno utilizó `$15 USD` por falso positivo como proxy operativo y asumió pérdida igual al `100%` de `amount_usd` por falso negativo. No incorpora todavía tasa real de recuperación de contracargos, costo de *churn* por rechazo falso ni margen de intercambio por segmento de cliente (Clásica vs. Black/Private).
3. **Riesgo regulatorio y de equidad en `customer_age`:** la edad del cliente ocupa el puesto `#6` en SHAP (`0.409`), reflejando que adultos mayores sufren más estafas en los datos. En producción bancaria, usar variables demográficas sensibles para **bloquear automáticamente** pagos puede activar restricciones normativas de trato justo/no discriminación. Se recomienda consultar con Cumplimiento y, en caso de mantenerla, destinar esa señal únicamente a alertas protectoras de *step-up* o advertencias educativas contra estafas, evaluando además un modelo retador sin variables demográficas.
4. **Sin prueba de latencia en tiempo real ni GPU:** el entrenamiento corrió en lote sobre 2 vCPUs sin GPU (41.7 minutos totales) y sin `CatBoost` instalado. Una pasarela de autorización exige responder en `< 50–100 ms` por transacción (P99), lo que requiere exportar el ensamble a un motor compilado (ONNX / Treelite) y medir latencia en estrés antes de producción.
5. **Deriva adversarial (*Concept Drift*):** en este dataset train y test no presentan deriva (`< 0.006σ`), pero en banca real los defraudadores adaptan sus tácticas en semanas (nuevos comercios pantalla, ataques asistidos por IA). Además, las tablas de *frequency encoding* deben recalcularse con ventanas móviles controladas para no degradar su señal cuando cambian los volúmenes del portafolio.

---

## 5. Visión de Project Management, Gobernanza y Hoja de Ruta a Producción

El proyecto cerró satisfactoriamente su **Fase 1 (Prueba de Concepto Validada)** con código modular reproducible (`SEED = 42`), almacén optimizado en Parquet, auditoría estadística, comparativa rigurosa de cuatro familias de modelos, explicabilidad SHAP y entrega verificada. Escalar esta solución a un sistema bancario crítico exige disciplina de gestión por etapas (*stage-gates*) y gobierno formal de riesgo de modelos (alineado con estándares como **SR 11-7** y requisitos de privacidad/explicabilidad tipo **GDPR**).

### 5.1 Hoja de Ruta por Fases y Criterios de Salida (*Stage-Gates*)

| Fase | Horizonte | Alcance Principal | Criterio Objetivo de Paso (*Go / No-Go*) |
| :--- | :---: | :--- | :--- |
| **Fase 1 (Completada)** | Cerrada | EDA, ETL sin fuga en Parquet, 5-Fold CV en 4 familias, ensamble *Log-Odds*, SHAP y `submission.csv`. | ROC-AUC `0.94783`, PR-AUC `0.51570`, `0` fugas, `100%` *sanity checks* aprobados. |
| **Fase 2: Refinamiento y Calibración Económica** | Semanas 1–4 | Conectar datos históricos internos con `card_id` (features secuenciales 1h/24h/30d), entrenar en GPU sumando **CatBoost** y redes tabulares, validar con costos contractuales reales y auditar equidad de `customer_age`. | Superar al motor antifraude actual (*champion*) en PR-AUC y beneficio neto esperado sobre corte temporal *out-of-time* (OOT) de 3 meses; dictamen favorable de Cumplimiento. |
| **Fase 3: Integración y *Shadow Mode*** | Semanas 5–8 | Productizar `FraudFoldPreprocessor` en un *Feature Store* de baja latencia, compilar el ensamble (ONNX/Treelite), exponer códigos de razón SHAP y puntuar el 100% del tráfico **en sombra** (sin bloquear clientes). | Latencia P99 `< 50 ms`, tasa de error técnico `< 0.01%`, PSI en vivo `< 0.10` y consistencia de calibración frente al *backtest* OOT. |
| **Fase 4: Despliegue *Canary* (Política 3 Bandas)** | Semanas 9–12 | Activación gradual sobre tráfico real (`5% → 25% → 100%`) con bandas Verde / Ámbar (*step-up*) / Roja, prueba A/B frente a reglas actuales y capacitación a analistas de monitoreo. | Reducción verificada de pérdidas por fraude en USD manteniendo la tasa de *false declines* dentro del techo aprobado por Medios de Pago. |
| **Fase 5: Operación Continua y MRM** | Permanente | Tableros de monitoreo semanal, recalibración programada, validación independiente anual y ciclo *champion-challenger*. | Cumplimiento continuo de SLAs, retención de auditoría de decisiones y reentrenamiento oportuno ante deriva. |

### 5.2 Gobernanza y Matriz de Responsabilidades (RACI Simplificada)

| Frente de Trabajo | Ciencia de Datos | Riesgo Antifraude | Ingeniería / Pagos | Cumplimiento / Legal | Operaciones / Call Center |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Diseño de features, entrenamiento y calibración | **R** | **A** | C | I | I |
| Definición de umbrales de 3 bandas y apetito de fricción | C | **A / R** | I | C | C |
| Revisión regulatoria (privacidad, Art. 22, uso de edad) | C | C | I | **A / R** | I |
| Latencia `< 50 ms`, *Feature Store* y despliegue *Canary* | C | I | **A / R** | I | I |
| Gestión de alertas Banda Roja y retroalimentación de etiquetas | I | **A** | I | I | **R** |

*(R = Responsable de ejecución · A = Aprobador / Accountable · C = Consultado · I = Informado)*

### 5.3 Plan de Monitoreo Continuo y Gatillos de Reentrenamiento

Una vez en producción, el rendimiento de un modelo antifraude se degrada si no se vigila de forma estructurada. Se proponen cinco métricas operativas con umbrales claros de acción:

- **Estabilidad de variables y puntajes (PSI — *Population Stability Index*):** `< 0.10` operación normal; `0.10–0.25` revisión diagnóstica semanal; `> 0.25` dispara recalibración o reentrenamiento inmediato (incluyendo actualización de tablas de *frequency encoding*).
- **Calibración real frente a predicha:** monitoreo semanal de *Brier Score* y razón `Fraude Real / Fraude Esperado` por decil (alerta si se desvía más de `±15%`).
- **Eficacia en clase minoritaria (PR-AUC y Recall por monto USD):** evaluado con ventana móvil conforme maduran los contracargos confirmados (usualmente 30–60 días en tarjetas).
- **Fricción al cliente (*False Decline Rate* y tasa de abandono de reto *step-up*):** seguimiento diario para asegurar que las bandas Ámbar y Roja no erosionen la tasa de aprobación comercial.
- **Salud de ingeniería:** latencia P95/P99 de inferencia, tasa de valores faltantes recibidos (protegidos por la imputación defensiva) y disponibilidad del servicio de *reason codes* SHAP.

---

## Anexo: Estándares Metodológicos y Mapa de Artefactos del Proyecto

Este reporte se elaboró aplicando criterios estrictos de auditoría analítica y comunicación ejecutiva bancaria:

- **Trazabilidad directa contra datos fuente:** todas las cifras, métricas de validación y umbrales se extrajeron directamente del cuaderno ejecutado (`s6e11_fraud_detection_pipeline.ipynb`), declarando explícitamente las brechas de información (*data gaps*) sin suposiciones ni promedios inventados.
- **Gobernanza, privacidad y explicabilidad:** validación explícita de minimización y ausencia de PII real en el dataset, combinada con explicabilidad SHAP local (*reason codes* por transacción) alineada con principios de transparencia en decisiones automatizadas (Art. 22 GDPR) y gestión de riesgo de modelos bancarios (SR 11-7).
- **Estructura ejecutiva orientada a decisión:** presentación por principio de pirámide (conclusión e impacto primero), contraste sistemático entre significancia estadística y valor económico, y hoja de ruta por *stage-gates* con responsabilidades claras.

**Mapa completo de artefactos verificados en el proyecto:**

- Cuaderno técnico ejecutado: `s6e11_fraud_detection_pipeline.ipynb` (48 celdas, 0 errores, `SEED = 42`).
- Archivo de predicciones validado: `submission.csv` (`299,984 × 2`, verificado con `KS = 0.00330` frente a OOF; excluido de Git por tamaño).
- Reporte corporativo: `outputs/reporte_corporativo_fraude_s6e11.md` y `outputs/reporte_corporativo_fraude_s6e11.pdf`.
- Datos optimizados y empaquetado sin pérdida: `data_optimized/` (`train.parquet`, `test.parquet`, `sample_submission.parquet`) y paquete único verificado `data.tar.xz` (`outputs/DATA_ARCHIVAL_REPORT.md` y `outputs/data_sha256_manifest.sha256`).
- Biblioteca visual (300 DPI): `outputs/figures/01_...png` a `10_...png` (5 integradas directamente en este documento y 5 de soporte técnico en el cuaderno: benchmark Parquet, desbalance de clases, mapa de correlación, curvas ROC/PR/Calibración y distribución de `submission.csv`).
