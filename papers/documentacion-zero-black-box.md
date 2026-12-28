<p align="center">
  <a href="../README.md">← Resumen Ejecutivo (README)</a> ·
  <a href="../outputs/reporte_corporativo_fraude_s6e11.md">Reporte Corporativo</a> ·
  <strong>Documentación Zero-Black-Box (ES)</strong> ·
  <a href="https://seb-glz22.github.io/kaggle-s6e11-credit-card-fraud/">Web Interactiva</a>
</p>

# Documentación Zero-Black-Box: Prevención Inteligente de Fraude en Tarjetas de Crédito (S6E11)

> **Propósito de esta guía:** Abrir todas las cajas negras —estadísticas, de *Machine Learning*, de lectura de gráficas y de cumplimiento legal/bancario (**GDPR** y **SR 11-7**)— detrás de este motor antifraude sobre **699.960 transacciones reales de entrenamiento**. Aquí no vamos a repasar líneas de código: vamos a entender **qué significa cada pieza, por qué se tomó cada decisión y cómo defenderla con criterio propio**.  
> **Metodología:** Documentación Zero-Black-Box · **Idioma:** Español · **Repositorio:** `kaggle-s6e11-credit-card-fraud`  
> **Artefactos auditados:** [Reporte Corporativo](../outputs/reporte_corporativo_fraude_s6e11.md) · [Cuaderno Ejecutado](../s6e11_fraud_detection_pipeline.ipynb) · [Auditoría SHA-256](../outputs/DATA_ARCHIVAL_REPORT.md)

---

## Mapa completo de esta guía (7 capítulos)

1. **[Bienvenida e Interiorización de la Data: entender el negocio y las variables antes de tocar un modelo](#1-bienvenida-e-interiorización-de-la-data-entender-el-negocio-y-las-variables-antes-de-tocar-un-modelo)** *(Publicado)*
2. **[Los modelos utilizados y el poder de los ensambles](#2-los-modelos-utilizados-y-el-poder-de-los-ensambles)** *(Publicado)*
3. **[Indicadores de medición de resultados y traducción a dinero y riesgo](#3-indicadores-de-medición-de-resultados-y-traducción-a-dinero-y-riesgo)** *(Publicado)*
4. **[Piedra Rosetta: cómo traducir los 10 jeroglíficos estadísticos del proyecto al español](#4-piedra-rosetta-cómo-traducir-los-10-jeroglíficos-estadísticos-del-proyecto-al-español)** *(Publicado)*
5. **[Marco legal europeo: GDPR aplicado al fraude con tarjetas](#5-marco-legal-europeo-gdpr-aplicado-al-fraude-con-tarjetas)** *(Publicado)*
6. **[Marco regulatorio bancario: Fed SR 11-7 (Model Risk Management)](#6-marco-regulatorio-bancario-fed-sr-11-7-model-risk-management)** *(Publicado)*
7. **[Semáforo de criterio práctico, limitaciones honestas y glosario bilingüe](#7-semáforo-de-criterio-práctico-limitaciones-honestas-y-glosario-bilingüe)** *(Publicado)*

---

## 1. Bienvenida e Interiorización de la Data: entender el negocio y las variables antes de tocar un modelo

### 1.1 Qué vas a lograr con esta guía (y qué NO necesitas saber antes de empezar)

Cuando alguien de negocio, riesgo, auditoría, derecho o un estudiante abre un proyecto de *Machine Learning* bancario suele chocar con una pared de tecnicismos en los primeros treinta segundos: *Apache Parquet*, *downcasting*, *IQR*, *covariate shift*, *log-odds*, *PR-AUC*, *Brier Score*, *SHAP*, *Art. 22 GDPR*, *SR 11-7*. Esa pared crea la ilusión de que entender cómo decide un algoritmo es territorio reservado para unos pocos.

**No lo es.** Detrás de casi cada término sofisticado hay una idea de sentido común bancario muy clara. En esta documentación no escondemos los nombres reales —porque conocer el vocabulario exacto te permite sentarte en la misma mesa con Ciencia de Datos, Riesgos y Cumplimiento—, pero **cada concepto se traduce primero a una situación cotidiana** y se conecta directamente con los datos reales de este proyecto.

**Qué vas a dominar al recorrer esta guía:**
- Entender con naturalidad qué datos describen una transacción con tarjeta y por qué algunas señales aparentemente "raras" son justamente lo que busca un banco.
- Saber explicar en lenguaje claro cómo piensa un modelo de fraude, cómo traducir sus 10 «jeroglíficos estadísticos» (gráficas) al español sin quedarte en blanco y qué exige la ley (**GDPR** y **SR 11-7**) antes de ponerlo a bloquear compras reales.
- Distinguir con criterio qué decisiones son **innegociables** (seguridad, equidad, no destruir señal) y cuáles son detalles de implementación que puedes delegar sin culpa.

**Qué NO necesitas saber antes de empezar:**
- **No necesitas saber programar en Python.** No vamos a leer código línea por línea; aquí nos enfocamos en las ideas, la evidencia y el criterio.
- **No necesitas haber cursado estadística avanzada ni derecho bancario.** Cada métrica y cada artículo legal se explica desde cero con ejemplos concretos.

---

### 1.2 El problema real en un banco: por qué «acertar el 98,33 %» sería un desastre

Antes de mirar una sola columna del archivo, ponte en los zapatos de la dirección de tarjetas de un banco. Cada segundo pasan miles de compras por tu pasarela de pagos y vives atrapado entre dos dolores opuestos:

- **Si eres demasiado permisivo:** dejas pasar transacciones fraudulentas y el banco absorbe pérdidas directas en dinero (*contracargos*). En los datos de este proyecto (`699.960` transacciones de entrenamiento), los fraudes suman **`$1.291.687,48`** en pérdida bruta.
- **Si eres demasiado estricto:** bloqueas por error a un buen cliente justo cuando está pagando el supermercado, un hotel o un vuelo (*falso positivo* o *false decline*). En banca minorista eso duele doble: pierdes la comisión de esa compra y, muy a menudo, el cliente se molesta y **cambia tu tarjeta por la de la competencia** para siempre.

> [!IMPORTANT]
> **La trampa del *Accuracy* (exactitud simple):** En nuestra cartera de `699.960` operaciones, `688.271` son compras legítimas (**`98,33 %`**) y solo `11.689` son fraudulentas (**`1,67 %`** — exactamente **1 fraude por cada 58,88 compras buenas**).
>
> Imagina a un guardia de seguridad que nunca revisa a nadie y aprueba el 100 % de las compras con los ojos cerrados. Su "porcentaje de aciertos" (*Accuracy*) sería **`98,33 %`** —suena brillante en un titular—, pero habría dejado escapar el **100 % del millón doscientos noventa mil dólares en fraude**.

Este fenómeno tiene un nombre técnico muy usado en ciencia de datos:

- **Tecnicismo ligero:** *Desbalance severo de clases* (`58,88 : 1`) y *tasa base* o *prior* (`1,6700 %`).
- **En palabras sencillas (Buscar una aguja en un pajar que además cuesta dinero revisar):** Si revisas todo el pajar molestas a 59 personas inocentes por cada delincuente; si no revisas nada, el delincuente vacía la caja. Además, el tamaño promedio de un fraude aquí es de **`$110,50`**, más de cuatro veces la compra mediana habitual de **`$27,25`**. Por eso el objetivo real no es "bloquear más", sino **ordenar las transacciones de mayor a menor sospecha para bloquear mejor**.

---

### 1.3 Interiorizar la data: las 24 variables originales agrupadas en 5 familias humanas

En metodologías ágiles de datos, el primer paso antes de elegir algoritmos se llama **interiorizar la data**: conocer el terreno como un médico conoce el historial de su paciente antes de recetar.

Nuestro dataset tiene **`699.960` transacciones de entrenamiento** (donde sí sabemos cuáles fueron fraude, `is_fraud = 1`, y cuáles no, `0`) y **`299.984` transacciones de prueba** (donde el modelo debe estimar la probabilidad de fraude sin conocer la respuesta). Cada transacción viene descrita por **24 variables predictoras** (más un número de fila `id` que se excluye del modelo porque es solo una etiqueta de archivo y nunca debe usarse para predecir).

En vez de memorizar una lista fría de 24 nombres en inglés, agrúpalas en **5 familias humanas** que describen exactamente la escena de cualquier compra:

![Mapa Zero-Black-Box de Interiorización de Datos — 5 Familias de Señales y 10 Pistas Derivadas](../assets/diagrams/01-mapa-interiorizacion-datos.svg)

| Familia humana | Variables reales del dataset | Qué pregunta responden sobre la compra | Por qué importan en fraude |
| :--- | :--- | :--- | :--- |
| **1. Dinero y presión monetaria (2)** | `amount_usd`, `account_balance_usd` | *¿Cuánto cuesta esta compra y cuánto saldo tiene la cuenta?* | Detecta tanto cobros diminutos de prueba (*card testing*) como intentos de vaciar el límite disponible. |
| **2. Velocidad, ritmo y distancia (4)** | `velocity_score`, `txn_count_last_24h`, `hours_since_last_txn`, `distance_from_home_km` | *¿Qué tan rápido está comprando esta tarjeta y qué tan lejos de casa?* | Un ladrón con datos robados suele disparar varias compras en minutos o aparecer a miles de kilómetros sin tiempo físico de viaje. |
| **3. Comercio, autenticación e historial (5)** | `merchant_risk_score`, `merchant_category` *(12 rubros)*, `auth_method` *(5 métodos)*, `cvv_retry_count` *(0–3)*, `prior_disputes` *(0–4)* | *¿Qué tan confiable es el comercio, cómo se identificó el cliente y falló el código de seguridad?* | Aquí viven las señales individuales más potentes de todo el proyecto (`merchant_risk_score` y `cvv_retry_count`). |
| **4. Banderas de alerta: red, geografía y estafa IA (6)** | `ip_country_mismatch`, `is_ai_generated_scam_attempt`, `billing_shipping_mismatch`, `is_foreign_transaction`, `is_new_merchant`, `used_vpn` | *¿Hay señales rojas técnicas encendidas al mismo tiempo?* | Son respuestas de tipo *Sí / No* (`bool`). Una sola ya eleva el riesgo; varias juntas lo disparan en cascada. |
| **5. Tiempo, canal y perfil de cliente (7)** | `customer_age` *(18–81)*, `card_age_months` *(24–73)*, `time_of_day_hour` *(0–23)*, `day_of_week` *(0–6)*, `card_type` *(5 redes)*, `channel` *(5 canales)*, `device_type` *(8 dispositivos)* | *¿Quién usa la tarjeta, cuándo y desde qué medio?* | Aporta contexto valioso (como la vulnerabilidad por edad ante estafas), aunque varias variables aquí apenas mueven la aguja por sí solas. |

> [!TIP]
> **Qué SÍ importa y qué NO importa dentro de estas 24 variables:**
> Con casi `700.000` filas, casi cualquier diferencia diminuta parece "matemáticamente real". Por ejemplo, la red de la tarjeta (`card_type`: Visa, Mastercard, etc.) y el canal (`channel`: Online `1,74 %` vs. Contactless `1,55 %`) apenas cambian el riesgo real (su fuerza práctica, medida con **V de Cramér**, es `0,005–0,006`, casi cero). En cambio, el riesgo del comercio (`merchant_risk_score`), la velocidad (`velocity_score`), los fallos de CVV (`cvv_retry_count`), el método de autenticación (`auth_method`) y las banderas de red/estafa son el verdadero corazón del problema.

---

### 1.4 Los 5 patrones humanos escondidos dentro de las 699.960 transacciones

Al explorar las 5 familias anteriores antes de entrenar ningún algoritmo, la data nos contó **cinco historias muy concretas** sobre cómo operan los ataques actuales:

1. **La curva en «U» del monto (`amount_usd`) — el truco del *card testing*:**
   Uno podría imaginar que el fraude solo ocurre en compras carísimas. Los datos muestran algo más astuto: las compras muy pequeñas (**`$1–$9`: `1,63 %` de fraude**) son **más riesgosas** que el consumo cotidiano mediano (**`$27–$32`: `1,20 %`**). ¿Por qué? Porque los atacantes primero prueban una tarjeta robada con un cobro pequeño para ver si sigue activa (*card testing*); una vez que pasa, liquidan el cupo en el tramo más alto (**`>$90`: `2,92 %`**).
2. **Una brecha de `12,9×` según cómo se autentica el pago (`auth_method`):**
   Cuando la transacción ocurre **sin autenticación (`No Authentication`)**, la tasa de fraude salta al **`6,44 %`**. Cuando el cliente valida con **biometría (`Biometric`)**, cae al **`0,50 %`** (seguida de `PIN` `0,87 %`, `OTP` `1,41 %` y `3D Secure` `1,47 %`). Es decir: pagar sin pedir verificación multiplica casi trece veces el riesgo.
3. **Los atacantes prefieren bienes fáciles de convertir en efectivo (`merchant_category`):**
   Un estafador rara vez roba una tarjeta para hacer mercado semanal (`Groceries` y `Online Retail`: **`1,11 %`**). Prefiere rubros líquidos o fáciles de revender: **tarjetas de regalo (`Gift Cards`: `7,30 %`)**, **casas de criptomonedas (`Crypto Exchange`: `6,53 %`)**, **videojuegos (`Gaming`: `5,51 %`)** y **electrónica (`Electronics`: `3,08 %`)**.
4. **El efecto avalancha cuando coinciden banderas rojas:**
   Cada bandera booleana por sí sola ya multiplica el riesgo frente al promedio (`1,67 %`): país de IP distinto al emisor (`ip_country_mismatch`: **`16,50 %`**, casi **10×** el promedio), intento de estafa asistido por IA (`is_ai_generated_scam_attempt`: **`15,22 %`**, **9,1×**), dirección de facturación distinta a la de envío (`billing_shipping_mismatch`: **`12,99 %`**, **7,8×**) y compra en el extranjero (`is_foreign_transaction`: **`12,57 %`**, **7,5×**). Pero lo impactante ocurre cuando se encienden varias a la vez:
   - `0` banderas encendidas → **`0,70 %`** de fraude
   - `1` bandera → **`3,61 %`**
   - `2` banderas → **`18,18 %`**
   - `3` banderas → **`51,89 %`** *(más de la mitad son fraude)*
   - `4` banderas → **`83,93 %`**
   - `5` banderas → **`100,0 %`**
5. **Mayor exposición en adultos mayores (`customer_age`):**
   La tasa de fraude crece de manera continua con la edad del tarjetahabiente: pasa de **`0,41 %`** entre 18 y 25 años a **`2,57 %`** entre 66 y 75 años y **`2,82 %`** en mayores de 75 años (**casi 7× más incidencia**). Este patrón refleja campañas dirigidas de ingeniería social y abre un dilema regulatorio clave que analizaremos en detalle en el **Capítulo 5 (GDPR)**.

---

### 1.5 ¿Qué es un *outlier* y por qué en fraude está PROHIBIDO borrarlo?

- **Tecnicismo ligero:** *Valores extremos (Outliers)* detectados por la regla del *Rango Intercuartílico (IQR)* o *Z-Score*.
- **En palabras sencillas (El termómetro roto frente a la fiebre real):**
  Imagina un hospital que registra temperaturas corporales. Si aparece un paciente con `410 °C`, sabes que el termómetro está roto y borras ese error. Pero si aparece alguien con `40,2 °C`, es un valor "extremo" frente a los `36,5 °C` habituales… **y borrarlo significaría ignorar justo al paciente que necesita urgencias**.
- **Qué ocurre realmente en nuestra data:**
  En tutoriales genéricos de ciencia de datos suele repetirse una receta automática: *"borra o recorta todo lo que se salga de los límites estadísticos normales (IQR)"*. Antes de obedecer esa receta a ciegas, medimos cuánto fraude había dentro y fuera de esos límites:

| Variable analizada | Fraude en rango «normal» | Fraude en valores extremos (*outliers*) | Cuánto multiplica el riesgo |
| :--- | :---: | :---: | :---: |
| **`cvv_retry_count`** *(≥ 1 reintento fallido)* | `0,93 %` | **`9,85 %`** | **`10,6×`** |
| **`merchant_risk_score`** *(cola alta)* | `1,51 %` | **`10,00 %`** | **`6,6×`** |
| **`velocity_score`** *(picos de velocidad)* | `1,62 %` | **`9,26 %`** | **`5,7×`** |
| **`txn_count_last_24h`** *(ráfagas en 24h)* | — | — | **`2,7×`** |
| **`amount_usd`** *(montos muy altos)* | — | — | **`2,0×`** |
| **`prior_disputes`** *(disputas previas)* | — | — | **`1,5×`** |

- **¿Por qué importa muchísimo? / ¿Cuándo NO importa?**
  - **Importa muchísimo** porque aplicar "limpieza automática" habría amputado exactamente la huella del ataque: un atacante que prueba el código CVV varias veces (`cvv_retry_count ≥ 1`) tiene **diez veces más probabilidad** de ser fraude. Por eso fijamos una regla explícita: **conservar el 100 % de los *outliers*** sin borrar filas ni recortar techos (*clipping*).
  - **No importa** memorizar la fórmula exacta de `Q3 + 1.5 × IQR`: lo importante es el criterio de negocio de preguntarte siempre *«¿este valor extremo es un error de captura o es precisamente la señal que quiero detectar?»*.

---

### 1.6 De 24 a 34 variables: las 10 pistas nuevas que sí se ganaron su lugar (y las que descartamos)

- **Tecnicismo ligero:** *Feature Engineering* (ingeniería de características), *Frequency Encoding* (densidad empírica) y *ablación controlada*.
- **En palabras sencillas (Darle al detective lupas útiles sin llenarle el escritorio de papeles repetidos):**
  A veces la información ya está en la data, pero expresarla de otra manera ayuda al algoritmo a ver patrones más nítidos. Sin embargo, inventar cincuenta columnas nuevas "por si acaso" suele empeorar los modelos porque distrae a los árboles con ruido repetido. En este proyecto aplicamos una regla estricta de disciplina empírica: **cada variable nueva tenía que demostrar con números que mejoraba las métricas; si no ayudaba, salía fuera.**

**Las 10 pistas que SÍ ganaron su lugar (llevando el total de 24 a 34 variables):**
1. **8 medidas de «qué tan común o raro es este valor» (*Frequency Encoding*):**
   Para ocho variables clave (`merchant_risk_score`, `velocity_score`, `amount_usd`, `customer_age`, `hours_since_last_txn`, `distance_from_home_km`, `account_balance_usd` y `card_age_months`), calculamos qué porcentaje de las transacciones comparte ese mismo valor.
   - *Analogía:* En una tienda habitual, un precio como `$19,99` aparece miles de veces (muy común), mientras que un comportamiento inusual aparece poquísimas veces (raro). Darle esa pista de densidad al modelo funcionó tan bien que **dos de estas variables (`freq_customer_age` y `freq_hours_since_last_txn`) entraron en el Top 15 de importancia global (SHAP)**.
2. **2 pistas escondidas en los centavos (`amount_cents` e `is_round_dollar`):**
   - `amount_cents` extrae los centavos del cobro (`0` a `99`) e `is_round_dollar` marca si el pago terminó en `.00` exactos.
   - *Analogía:* En el comercio real los precios suelen terminar en `.99`, `.95`, `.50` o `.00`. Las conversiones automáticas de divisas o ciertos cobros anómalos rompen esa micro-estructura de centavos.

**Lo que probamos y descartamos con honestidad científica:**
También probamos crear divisiones entre variables (como monto dividido entre saldo o velocidad implícita en km/h), sumar manualmente las banderas booleanas y usar *Target Encoding* de pares categóricos. Aunque suenan muy intuitivas sobre el papel, al medirlas en validación **empeoraron ligeramente el rendimiento** porque competían por atención contra las señales originales limpias. Descartarlas evitó inflar la complejidad sin beneficio real.

---

### 1.7 La higiene invisible que hace confiable el proyecto (sin hablar de código)

Antes de cerrar la interiorización de la data, vale la pena abrir **cuatro cajas negras de ingeniería** que rara vez se explican bien, pero que deciden si un modelo bancario es confiable o una trampa:

#### A. ¿Qué es la fuga de datos (*Data Leakage*) y cómo la evitamos?
- **Analogía (Estudiar con las respuestas del examen en la mano):** Si un estudiante memoriza la hoja de respuestas antes de entrar al examen, sacará un 10 hoy pero reprobará en la vida real. En *Machine Learning*, la fuga de datos ocurre cuando dejas que información del conjunto de examen (*validación/test*) se cuele en el entrenamiento —por ejemplo, calculando frecuencias o promedios usando todo el archivo junto en vez de solo la parte de entrenamiento.
- **Cómo se resolvió aquí:** Toda estadística derivada (medianas defensivas y las 8 frecuencias de *Frequency Encoding*) se calculó **exclusivamente dentro de cada bloque de entrenamiento**, nunca mirando los datos de validación ni de prueba.

#### B. ¿Qué es la auditoría de integridad, deriva (*Covariate Shift*) y privacidad?
Antes de modelar comprobamos cuatro preguntas fundamentales:
1. **¿Hay huecos o duplicados?** `0` valores vacíos (nulos), `0` filas repetidas, `0` montos negativos y `0` cruces de `id` entre entrenamiento y prueba. Aun así se dejó una **imputación defensiva** (relleno automático con mediana/moda) pensando en el día en que un lote real de producción llegue con un campo vacío.
2. **¿Los datos de examen se parecen a los de entrenamiento (*Covariate Shift*)?** Medimos cuánto se desplazaban los promedios entre entrenamiento y prueba: la diferencia máxima fue **`≤ 0,0052` desviaciones estándar** (deriva prácticamente cero). Eso nos da confianza de que las notas obtenidas en entrenamiento reflejan fielmente el desempeño fuera de muestra.
3. **¿Hay datos personales reales (*PII*)?** Se auditó la ausencia total de nombres, correos, números de tarjeta reales o direcciones físicas (`0` PII real), respetando desde el minuto uno el principio de minimización de datos que retomaremos en **GDPR**.

#### C. ¿Por qué cambiamos de CSV a Apache Parquet?
- **Analogía (Una sábana de texto sin índice frente a un archivador por columnas):** Un archivo **CSV** es texto plano fila tras fila: cada vez que lo abres, el ordenador tiene que volver a adivinar si cada columna es texto o número y reserva espacio de sobra. **Apache Parquet** guarda los datos ordenados **columna por columna** en formato binario comprimido, recordando el tamaño exacto de cada dato (*downcasting*: por ejemplo, la hora del día `0–23` cabe en 1 solo byte en lugar de 8).
- **Impacto real medido en este proyecto:**
  - Peso en disco del entrenamiento: **`-85,6 %`** (`94,0 MB → 13,6 MB`).
  - Consumo en memoria RAM: **`-88,5 %`** (`273,5 MB → 31,4 MB`).
  - Velocidad de lectura: **`24,2×` más rápida** (`5,32 s → 0,22 s`).
- **¿Por qué importa / cuándo NO importa?** Importa muchísimo cuando un banco reentrena modelos sobre millones de transacciones o comparte datos con un contrato estricto de tipos. No necesitas saber cómo funciona su compresión binaria *Snappy* por dentro: basta con saber que es el estándar profesional para mover datos tabulares sin desperdiciar memoria ni dinero en la nube.

#### D. ¿Por qué sellamos los datos con `SHA-256` (`data.tar.xz`)?
- **Analogía (El precinto de seguridad numerado de un camión blindado):** Al empaquetar los 6 archivos originales (`162,54 MiB` → `35,23 MiB` sin perder un solo bit), generamos una **huella digital matemática `SHA-256`** para cada archivo. Si alguien descarga el paquete dentro de un año y una sola coma se corrompió en el camino, la huella deja de coincidir al instante. En auditoría bancaria (**SR 11-7**), poder demostrar que dos personas analizaron **exactamente los mismos datos** es oro puro.

---

> [!NOTE]
> ### `UNBOXED` · Key Takeaways — Capítulo 1: Interiorización de la Data
>
> Sin haber escrito una sola línea de código, ya dominas las **cinco decisiones fundacionales** que sostienen todo este proyecto antifraude:
> 1. **El éxito no es *Accuracy* (`98,33 %`),** sino equilibrar pérdida por fraude (`$1,29M`) frente a la fricción de bloquear a clientes legítimos en una proporción de **`58,88` buenas por cada `1` fraudulenta**.
> 2. **Las 24 variables se entienden como 5 dimensiones humanas** (dinero, velocidad, comercio/autenticación, banderas rojas y perfil/canal) y revelan 5 patrones reales de ataque (*card testing*, brecha `12,9×` de autenticación, rubros líquidos, cascada de banderas hasta `100 %` y mayor vulnerabilidad en adultos mayores).
> 3. **Los *outliers* no se borran:** en fraude son la señal más rentable (hasta `10,6×` más riesgo).
> 4. **Solo 10 variables derivadas se ganaron su lugar** (8 frecuencias empíricas sin fuga + 2 pistas de centavos); el resto se descartó al no superar la prueba de validación.
> 5. **La higiene de datos (`0` fugas, deriva nula, Parquet `-88,5 %` RAM y sello `SHA-256`)** es lo que convierte un experimento de laboratorio en un caso auditable para banca.

---

## 2. Los modelos utilizados y el poder de los ensambles

En el Capítulo 1 dejamos las **34 variables limpias** sobre la mesa y entendimos cómo se comporta el fraude en nuestra cartera. Ahora llega la pregunta que más intimida cuando se abre un proyecto de *Machine Learning*: **¿qué hace realmente cada algoritmo por dentro y por qué combinamos tres modelos en vez de elegir uno solo?**

En este capítulo abrimos cada familia de algoritmos paso a paso —desde una simple báscula lineal hasta el comité ganador de tres familias en espacio *Log-Odds*— mostrando además **el giro inesperado** que descubrimos al entrenar: por qué un modelo complejo "fuera de la caja" perdió frente a una simple Regresión Logística y cómo restringir su complejidad multiplicó el resultado.

---

### 2.1 Antes de entrenar: el examen justo (`5-Fold CV Estratificado` y `OOF`)

Antes de comparar algoritmos, imagina a un profesor que quiere decidir cuál de cuatro alumnos sabe de verdad matemáticas. Si le pone a cada alumno un examen distinto —o peor, deja que uno estudie con las preguntas exactas del examen final—, la comparación no sirve para nada.

- **Tecnicismo ligero:** *Validación Cruzada Estratificada de 5 particiones (`StratifiedKFold`, K = 5)* y predicciones *Out-of-Fold (`OOF`)*.
- **En palabras sencillas (Los 5 exámenes rotativos con la misma proporción de preguntas difíciles):**
  Tomamos las `699.960` transacciones de entrenamiento y las dividimos en **5 bloques iguales** de `139.992` filas cada uno.
  - La palabra **«estratificada»** significa que garantizamos que en **cada uno de los 5 bloques** haya exactamente la misma tasa de fraude (`1,67 %`, es decir, **`2.337` o `2.338` fraudes por bloque**). Así ningún examen resulta artificialmente fácil ni imposible.
  - En la ronda 1, el modelo estudia con los bloques 2, 3, 4 y 5 (`559.968` compras) y rinde examen sobre el bloque 1 (`139.992` compras que jamás vio). Repetimos el proceso 5 veces rotando el bloque de examen.
  - Al terminar las 5 rondas, cada una de las `699.960` compras recibió una predicción honesta generada por un modelo que **nunca la vio al entrenar**. Ese vector completo de predicciones limpias se llama **`OOF` (*Out-of-Fold*)**.
- **Por qué es innegociable:** Todos los modelos de este proyecto (desde la Regresión Logística hasta XGBoost y el ensamble final) rindieron **exactamente los mismos 5 exámenes** (con la misma semilla `SEED = 42`). Por eso, cuando un modelo supera a otro en `+0,0003`, sabemos que es una mejora real y no suerte de sorteo. Reportamos siempre **media ± desviación estándar** entre los 5 folds para medir no solo cuánto acierta un modelo, sino qué tan estable es.

---

### 2.2 El punto de partida (*Baseline*): Regresión Logística (`LogisticRegression`)

En ciencia de datos profesional existe una regla de oro: **nunca saltes directo al algoritmo más sofisticado**. Primero entrena un modelo sencillo, rápido y transparente (*baseline*) para poner una vara mínima que justifique cualquier complejidad posterior.

- **Tecnicismo ligero:** *Regresión Logística* (modelo lineal generalizado, `GLM`, con regularización L2 `C = 1.0`).
- **En palabras sencillas (La báscula lineal de sumas y restas):**
  Imagina una hoja de puntuación fija: cada variable recibe un peso constante. Si la compra es en el extranjero suma ciertos puntos; si usa biometría resta puntos; si hubo fallos de CVV suma muchos puntos. Al final, la suma total se convierte en una probabilidad entre `0 %` y `100 %`.
- **Qué ocurrió en nuestro proyecto (Experimento 1):**
  - Entrenó en apenas **`79,8 segundos`** usando las 24 variables originales (con escalado y codificación ajustados estrictamente dentro de cada fold para mantener cero fuga).
  - Logró un sorprendente **`ROC-AUC = 0,94139 ± 0,00348`** y **`PR-AUC = 0,48623`** (`LogLoss = 0,04725`).
- **Su límite natural (por qué necesitamos ir más allá):**
  Una báscula lineal es muy buena sumando señales independientes, pero le cuesta capturar **curvas en «U»** (recuerda el *card testing* en `$1–$9` frente al gasto normal de `$30` y el salto en `>$90`) o **combinaciones explosivas** (por ejemplo, que un comercio riesgoso *además* opere sin autenticación y *además* tenga VPN). Para ver esas combinaciones hace falta otro tipo de cerebro: los árboles de decisión.

---

### 2.3 Qué es un Árbol de Decisión y qué es el *Gradient Boosting* (`GBDT`)

- **Tecnicismo ligero:** *Gradient Boosted Decision Trees (`GBDT`)* con *Early Stopping* (parada temprana).
- **En palabras sencillas (El juego «¿Quién es quién?» convertido en equipo de relevos):**
  1. **Un solo Árbol de Decisión** funciona exactamente como el juego *«¿Quién es quién?»*: hace una pequeña secuencia de preguntas de *Sí / No* —por ejemplo: *«¿El riesgo del comercio supera 70?»* → si es sí, *«¿Además pagó sin autenticación?»*— y según la hoja donde cae la compra asigna un puntaje de sospecha. A diferencia de una línea recta, un árbol captura curvas en «U» y saltos bruscos de forma completamente natural.
  2. **Gradient Boosting (`GBDT`)** no construye un árbol gigante aislado, sino **cientos de árboles pequeños en cadena, como un equipo de analistas trabajando por relevos**:
     - El **Árbol 1** hace un primer intento y deja algunos fraudes sin detectar o algunas alertas exageradas.
     - El **Árbol 2** no empieza de cero: estudia **únicamente los errores que cometió el Árbol 1** y añade una corrección pequeña (`learning_rate = 0,10`).
     - El **Árbol 3** corrige lo que todavía se les escapó a los dos anteriores… y así sucesivamente durante cientos de rondas.
  3. ***Early Stopping* (el freno automático):** mientras el equipo añade árboles, vigilamos cómo le va en el bloque de examen (validación). En cuanto deja de mejorar durante varias rondas seguidas, el entrenamiento **se detiene solo** para evitar que el modelo empiece a memorizar ruido.

---

### 2.4 El giro inesperado del proyecto: por qué «menos profundidad» (`max_depth=2`) derrotó al modelo por defecto

Aquí ocurrió una de las lecciones más valiosas —y más contraintuitivas— de todo el estudio. Muchas personas asumen que "más complejo y profundo = mejor modelo". Los números demostraron exactamente lo contrario:

- **Experimento 2 — LightGBM por defecto (`num_leaves = 31`, sin límite de profundidad):**
  Dejamos que cada árbol creciera libremente con hasta 31 hojas (reglas muy enrevesadas que encadenan 5 o 6 condiciones seguidas). ¿Qué pasó?
  - El ROC-AUC subió ligeramente a `0,94420`, **¡pero el PR-AUC cayó a `0,48145`, peor que la humilde Regresión Logística (`0,48623`)!**
  - Además, el freno automático (*Early Stopping*) tuvo que detener el entrenamiento muy pronto (`93` a `139` árboles).
  - **Por qué pasó esto (Analogía del memorizador):** cuando solo hay un `1,67 %` de fraudes, un árbol muy profundo empieza a inventar reglas hiper-específicas como *"si gastó $43,12 un martes a las 14h en Android..."* que solo memorizan coincidencias aisladas del entrenamiento (*sobreajuste* u ***overfitting***) y fallan con compras nuevas.

- **Experimento 3 — LightGBM regularizado de baja profundidad (`max_depth = 2`, `num_leaves = 4`):**
  Restringimos cada árbol a **máximo 2 preguntas de profundidad (4 hojas)**, exigimos al menos `100` transacciones por hoja (`min_child_samples = 100`), añadimos penalizaciones suaves **L1 (`2,0`) / L2 (`10,0`)** para evitar puntajes exagerados y le mostramos en cada ronda el `80 %` de filas y columnas (`subsample = 0,8`, `colsample_bytree = 0,8`).
  - **Qué significa `max_depth = 2` en lenguaje humano:** obliga al modelo a aprender únicamente **efectos principales con escalones** (como la curva en U del monto) e **interacciones limpias de 2 factores** (como *comercio riesgoso + sin autenticación*), prohibiéndole memorizar anécdotas de 5 variables.
  - **El salto inmediato (sobre las mismas 24 variables crudas):** pudo aprender pacientemente entre `550` y `1.113` árboles limpios y produjo **el mayor salto individual de todo el proyecto**:
    - **ROC-AUC:** `0,94420 → 0,94742` (**`+0,00322`**) y redujo la dispersión entre folds (`±0,00360 → ±0,00291`).
    - **PR-AUC:** `0,48145 → 0,51423` (**`+0,03278`** — un salto masivo sobre la clase fraude).
    - **LogLoss:** mejoró de `0,04708` a `0,04537`.

> [!TIP]
> **Lección de oro para negocio y entrevistas:** El mayor avance de este proyecto no salió de comprar un modelo más grande ni de añadir 100 columnas mágicas, sino de **diagnosticar la geometría del riesgo** y limitar la profundidad de los árboles a `max_depth = 2` para impedir que memorizaran ruido.

---

### 2.5 Las tres familias GBDT del proyecto, una por una

Una vez validada la estructura ganadora (`max_depth = 2` + las **34 variables** del Capítulo 1), no nos quedamos con una sola librería. Entrenamos **tres familias independientes** de árboles por histogramas sobre exactamente los mismos 5 folds. Aunque las tres pertenecen al mundo GBDT, **piensan y construyen sus cortes de manera distinta**:

1. **LightGBM (`Experimento 4` — *Leaf-wise*, crecimiento por hoja):**
   - *Cómo piensa:* en vez de crecer parejo, siempre busca **la hoja concreta que más reduce el error** y la divide primero, agrupando categorías de forma nativa.
   - *Cómo rindió:* **`ROC-AUC = 0,94755 ± 0,00276`** (**la menor variación entre folds de todo el proyecto**), `PR-AUC = 0,51366`, `LogLoss = 0,04540`.
2. **XGBoost (`Experimento 5` — *Depth-wise*, crecimiento por niveles):**
   - *Cómo piensa:* construye el árbol nivel por nivel de manera equilibrada usando histogramas rápidos (`tree_method = "hist"`), soporte categórico nativo y un criterio estricto de peso mínimo de segundo orden (`min_child_weight = 20`) junto con regularización L1/L2.
   - *Cómo rindió:* **Mejor modelo individual en las cuatro métricas a la vez** — **`ROC-AUC = 0,94765 ± 0,00317`**, **`PR-AUC = 0,51489`**, **`LogLoss = 0,04531`**, **`Brier = 0,01095`**.
3. **HistGradientBoostingClassifier (`Experimento 6` — Scikit-Learn nativo):**
   - *Cómo piensa:* implementación completamente independiente dentro de *scikit-learn*, con su propia forma de agrupar números en bloques (*cuantiles*), regularización L2 (`10,0`) y parada temprana interna.
   - *Cómo rindió:* **`ROC-AUC = 0,94728 ± 0,00301`**, `PR-AUC = 0,51240`, `LogLoss = 0,04550`. Aunque ligeramente detrás de XGBoost en solitario, al cometer micro-errores distintos resultó clave para estabilizar el comité final.

---

### 2.6 El poder de los ensambles: el comité `40 / 40 / 20` en espacio *Log-Odds*

Llegamos al corazón del modelo ganador: **¿qué es un ensamble y por qué funciona mejor que el mejor modelo individual?**

- **Tecnicismo ligero:** *Ensamble multi-familia (Log-Odds Blending vs. Meta-Stacking OOF)*.
- **En palabras sencillas (Un comité de tres especialistas formados en escuelas distintas):**
  Imagina que tienes que aprobar una cirugía compleja y pides opinión a tres especialistas igual de brillantes, pero formados en tres universidades distintas. Aunque coinciden en el 99 % del diagnóstico (la correlación entre nuestros tres modelos es `0,9923–0,9924`), en los casos límite donde uno duda o sobre-reacciona por un matiz, los otros dos lo equilibran. El resultado del comité casi siempre comete menos errores que cualquier especialista trabajando solo.

![Comité de 3 Familias GBDT en Espacio Log-Odds (40/40/20)](../assets/diagrams/02-modelos-y-ensamble-logodds.svg)

#### ¿Por qué combinamos en espacio *Log-Odds* y no con un promedio simple de probabilidades?
Esta es una de las cajas negras más comunes y más fáciles de aclarar con un ejemplo cotidiano:

- Supón que una transacción tiene riesgo muy bajo: el Modelo A dice **`0,1 %`** (`0,001`) y el Modelo B dice **`1,0 %`** (`0,010`). Fíjate que el Modelo B ve **10 veces más peligro** que el Modelo A. Sin embargo, si sacas un promedio simple, obtienes `0,55 %` — casi a mitad de camino de forma ciega, y lo mismo pasa en el otro extremo entre `99 %` y `99,9 %`, donde el promedio aplasta diferencias enormes de convicción.
- El **espacio *Log-Odds*** (`logit(p) = ln(p / (1 - p))`) traduce las probabilidades comprimidas entre `0 %` y `100 %` a una **escala abierta de «puntos de convicción»** (como la escala de decibelios en sonido o los momios de una casa de análisis), donde sumar pesos equivale a multiplicar razones de evidencia.
- Paso a paso, nuestro ensamble hace tres cosas limpias en apenas **`0,1 segundos`**:
  1. Convierte la probabilidad de cada familia (`LightGBM`, `XGBoost`, `HGB`) a su puntaje de convicción (*log-odds*).
  2. Suma **`40 % LightGBM + 40 % XGBoost + 20 % HistGradientBoosting`**.
  3. Regresa ese total a una probabilidad real entre `0 %` y `100 %` usando la curva **sigmoide**.

#### Dos detalles de rigor que marcan la diferencia en banca

1. **Por qué ganó el Blend fijo `40 / 40 / 20` (`7A`) frente al Meta-Stacking automático (`7B`):**
   También probamos entrenar un cuarto algoritmo "jefe" (*Meta-Stacking*, una Regresión Logística validada estrictamente fuera de muestra) para que eligiera los pesos automáticamente; aprendió `30,6 % LightGBM / 50,6 % XGBoost / 18,8 % HGB`. Sin embargo, la receta simple y equilibrada **`7A (40/40/20)`** la superó ligeramente en las cuatro métricas (`ROC-AUC 0,94783` vs. `0,94777`; `PR-AUC 0,51570` vs. `0,51529`). En ingeniería de riesgo esto se conoce como **principio de parsimonia**: cuando una solución más sencilla sin parámetros extra rinde igual o mejor, es más robusta y más fácil de auditar.
2. **Por qué dijimos NO a SMOTE y al *undersampling*:**
   En muchos cursos se enseña que si tienes solo `1,67 %` de fraudes debes inventar fraudes artificiales (*SMOTE*) o borrar el 90 % de las compras buenas (*undersampling*) para "equilibrar" el dataset al 50/50. **En banca moderna con 11.689 fraudes reales, eso suele ser contraproducente:** al falsificar la proporción real de fraude, el modelo te devolverá probabilidades infladas (te dirá `40 %` de riesgo cuando el riesgo real es `2 %`), destruyendo la **calibración** que necesitas para calcular pérdidas en dólares. Mantener la proporción natural nos permitió lograr un **`Brier Score = 0,01094`** prácticamente sobre la diagonal perfecta.

#### Tabla resumen de toda la carrera experimental (5-Fold CV)

| Experimento | Qué cambió respecto al anterior | ROC-AUC (5-Fold) | PR-AUC (OOF) | LogLoss (OOF) | Lectura rápida |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Regresión Logística** | Baseline lineal (24 vars) | `0,94139 ± 0,00348` | `0,48623` | `0,04725` | Piso honesto y rápido (`79,8 s`). |
| **2. LightGBM Default** | Árboles profundos (`31` hojas) | `0,94420 ± 0,00360` | `0,48145` | `0,04708` | **Trampa:** sobreajusta y empeora PR-AUC. |
| **3. LightGBM Tuned `d=2`** | Limita a `max_depth=2` + L1/L2 | `0,94742 ± 0,00291` | `0,51423` | `0,04537` | **Mayor salto del proyecto** (`+0,0328` PR). |
| **4. LightGBM Tuned + FE** | Activa las 10 vars derivadas (`34`) | `0,94755 ± 0,00276` | `0,51366` | `0,04540` | Menor varianza entre folds. |
| **5. XGBoost Tuned + FE** | Familia 2 (*depth-wise*, `34` vars) | `0,94765 ± 0,00317` | `0,51489` | `0,04531` | **Mejor modelo individual.** |
| **6. HistGradientBoosting + FE** | Familia 3 (*sklearn* nativo, `34` vars) | `0,94728 ± 0,00301` | `0,51240` | `0,04550` | Diversidad real independiente. |
| **7A. Log-Odds Blend (40/40/20) ★** | **Comité en *log-odds* (sin params extra)** | **`0,94783 ± 0,00301`** | **`0,51570`** | **`0,04527`** | **Ganador absoluto en las 4 métricas.** |
| **7B. Meta-Stacking OOF** | Comité con pesos aprendidos por fold | `0,94777 ± 0,00302` | `0,51529` | `0,04528` | Confirma solidez; 7A es más parsimonioso. |

---

> [!NOTE]
> ### `UNBOXED` · Key Takeaways — Capítulo 2: Modelos y Ensambles
>
> 1. **Por qué confiamos en los resultados:** cada algoritmo rindió los **mismos 5 exámenes estratificados** (`OOF`), midiendo media y estabilidad (`± std`).
> 2. **Por qué empezar simple salva tiempo y dinero:** la Regresión Logística marcó un piso de `0,94139` que incluso dejó en evidencia el sobreajuste de un LightGBM sin calibrar.
> 3. **Más profundo no es mejor:** limitar los árboles a **`max_depth = 2`** (interacciones limpias de 2 vías) fue la palanca técnica de mayor impacto de todo el proyecto.
> 4. **Por qué tres familias distintas en *Log-Odds* (`40/40/20`) ganan:** combinan sus puntos de convicción sin distorsionar extremos, cancelan errores individuales y baten a todo modelo solitario en las cuatro métricas sin tocar SMOTE.

---

## 3. Indicadores de medición de resultados y traducción a dinero y riesgo

Uno de los momentos en que más lectores se desconectan de un proyecto de ciencia de datos ocurre cuando aparece una cascada de siglas: `ROC-AUC`, `PR-AUC`, `LogLoss`, `Brier Score`, `F1`, `Lift`, `V de Cramér`, `KS`, `PSI`. Parece un idioma cifrado, pero en realidad **todas esas métricas responden únicamente a cuatro preguntas muy humanas** que cualquier director de riesgos o estudiante haría de forma natural.

### 3.1 Los cuatro sombreros de medición (mapa rápido antes de entrar en detalle)

| Pregunta real de negocio | Métricas que la responden | Resultado de nuestro ganador (`7A`) |
| :--- | :--- | :---: |
| **1. ¿Ordena bien las compras de la más sospechosa a la más segura?** | **ROC-AUC** y **PR-AUC** | `0,94783` · `0,51570` (`30,9×` azar) |
| **2. ¿Puedo creerle al porcentaje exacto para multiplicar por dólares?** | **Calibración**, **LogLoss** y **Brier Score** | `LogLoss 0,04527` · `Brier 0,01094` |
| **3. Al poner un corte, ¿cuánto fraude atrapo y a cuántos clientes molesto?** | **Precisión**, **Recall**, **F1**, **Lift** y **Youden `J`** | Top 5 %: `71,9 %` fraudes · `74,4 %` USD (`14,4×`) |
| **4. ¿Las variables importan de verdad y el modelo sigue sano en datos nuevos?** | **V de Cramér** (vs. *p-value*), **KS** y **PSI** | `KS = 0,00330` · Deriva `≤ 0,0052σ` |

Vamos a abrir cada sombrero sin fórmulas intimidantes y con ejemplos concretos de nuestra cartera.

---

### 3.2 Ordenamiento: ROC-AUC frente a PR-AUC (el panorámico y la lupa)

#### ROC-AUC (`0,94783 ± 0,00301`) — La prueba de los dos sobres
- **En palabras sencillas:** Imagina que metes todas las compras fraudulentas en una urna roja y todas las compras legítimas en una urna verde. Sacas un sobre de cada urna al azar y miras qué puntaje de riesgo les asignó el modelo. **ROC-AUC es simplemente la probabilidad de que el sobre rojo (fraude) tenga un puntaje mayor que el sobre verde (legítimo).**
  - `0,50` significa adivinar lanzando una moneda al aire.
  - `1,00` significa no equivocarse jamás.
  - Nuestro **`0,94783`** quiere decir que en casi **95 de cada 100 comparaciones aleatorias**, el modelo coloca el fraude por encima de la compra buena, con una estabilidad sobresaliente entre los 5 folds (`± 0,00301`).
- **¿Por qué importa / cuándo NO basta por sí solo?**
  Importa porque evalúa la calidad global del ordenamiento (*ranking*) sin casarse todavía con un único punto de corte. **Pero tiene un punto ciego en fraude:** como el `98,33 %` de las compras son buenas, el ROC-AUC puede lucir muy alto incluso cuando un modelo está disparando demasiadas falsas alarmas. Por eso necesitamos la lupa estricta: **PR-AUC**.

#### PR-AUC o *Average Precision* (`0,51570`) — El juez implacable de la clase rara
- **En palabras sencillas:** Mientras ROC-AUC mira toda la cartera junta, **PR-AUC ignora las compras fáciles de aprobar y apunta el foco exclusivamente sobre los fraudes y las alertas**. Resume cuánto aciertas cuando levantas la mano (*Precisión*) frente a cuántos fraudes totales logras cazar (*Recall*).
- **Cómo leer `0,51570` sin confundirse:** En ROC-AUC, el piso del azar siempre es `0,50`. En PR-AUC, **el piso del azar es la tasa real de fraude del dataset (`0,0167`, es decir, `1,67 %`)**. Pasar de `0,0167` a **`0,51570`** significa que nuestro ensamble es **`30,9` veces superior al azar**. Además, recuerda del Capítulo 2 que PR-AUC fue la métrica que delató al instante el sobreajuste de LightGBM por defecto (`0,48145`) cuando su ROC-AUC parecía haber subido.

---

### 3.3 Calibración: LogLoss (`0,04527`) y Brier Score (`0,01094`)

Un modelo puede ordenar muy bien a los clientes del más riesgoso al más seguro y, aun así, **mentir en el porcentaje exacto**.

- **Analogía cotidiana (El meteorólogo honesto):**
  Supón que un pronóstico dice *«hoy hay 30 % de probabilidad de lluvia»*. Para confiar en él cuando decides si llevar paraguas o cancelar un evento al aire libre, de cada 100 días en los que pronostica `30 %`, debería llover en aproximadamente **30 días**. Si llueve en 80, el pronóstico está **descalibrado**.
- **Cómo medimos esa honestidad numérica:**
  - **LogLoss (`0,04527` — menor es mejor):** castiga con mucha severidad la *arrogancia equivocada*. Si el modelo afirma estar `99 %` seguro de que una compra es buena y resulta ser fraude, LogLoss le aplica una multa enorme.
  - **Brier Score (`0,01094` — menor es mejor, `0` es perfección):** mide el error cuadrático medio entre la probabilidad predicha y lo que realmente pasó (`0` o `1`).
- **Por qué la calibración vale dinero real en banca:**
  Cuando la probabilidad `p̂` es honesta, el banco puede calcular la **Pérdida Esperada (*Expected Loss*)** de cada transacción antes de aprobarla:

  > **Pérdida Esperada = Probabilidad calibrada (`p̂`) × Monto de la compra (`amount_usd`)**

  Mira qué práctico es esto en la vida diaria:
  - **Compra A:** `$1.000` con `p̂ = 10 %` → pérdida esperada = **`$100`**. Si pedir verificación o revisar cuesta `$15`, **vale muchísimo la pena intervenir**.
  - **Compra B:** `$20` con el mismo `p̂ = 10 %` → pérdida esperada = **`$2`**. Si molestar al cliente cuesta `$15`, **intervenir aquí destruye valor**.

  Por esa razón, en el Capítulo 2 rechazamos alterar la base con SMOTE: preferimos conservar probabilidades calibradas listas para decisiones financieras.

---

### 3.4 Del puntaje a la acción: Umbral, Precisión, Recall, Lift y la Política de 3 Bandas

El modelo no devuelve un «Sí / No»; devuelve una probabilidad continua entre `0,000` y `1,000`. El banco elige uno o varios **umbrales (*thresholds* `t`)** para decidir qué hacer. Cada vez que fijas un umbral aparecen cuatro resultados posibles (la famosa **Matriz de Confusión**):

- **Verdadero Positivo (`TP`):** el modelo alertó y **sí era fraude** → dinero salvado.
- **Verdadero Negativo (`TN`):** el modelo aprobó y **sí era compra legítima** → cliente feliz y comisión ganada.
- **Falso Positivo (`FP`):** el modelo alertó, pero **era un buen cliente** → fricción, llamada al *call center* y riesgo de que abandone la tarjeta.
- **Falso Negativo (`FN`):** el modelo aprobó, pero **era fraude** → pérdida directa del monto (`amount_usd`).

A partir de esos cuatro cuadrantes nacen las cuatro métricas operativas más usadas en comités de riesgo:

- **Precisión (*Precision*):** de cada 100 alertas que dispara el sistema, ¿cuántas eran fraude real? *(Mide qué tan "limpias" son tus alertas y cuánto proteges al cliente bueno).*
- **Recall (*Sensibilidad*):** de cada 100 fraudes reales que ocurrieron en la cartera, ¿cuántos lograste atrapar? *(Mide cuánta fuga de dinero estás tapando).*
- **F1-Score:** promedio armónico que busca un equilibrio entre no desperdiciar alertas (Precisión) y no dejar escapar demasiado fraude (Recall).
- **Lift:** cuántas veces concentra más fraude el grupo alertado respecto al promedio de la cartera (`1,67 %`). Por ejemplo, un **Lift de `14,4×`** en el Top 5 % significa que en ese pequeño grupo el fraude es catorce veces más frecuente que en una compra cualquiera.
- **Índice de Youden (`J`):** punto matemático que maximiza la distancia entre atrapar fraudes y mantener bajos los falsos positivos (`TPR − FPR`). En nuestro proyecto da `J = 0,7493` en `t = 0,015` (`87,8 %` de Recall, pero alertando al `14,13 %` de toda la cartera: útil como referencia estadística, demasiado agresivo para bloquear directamente a clientes).

#### Qué ocurre al mover el umbral en nuestras 699.960 transacciones (cifras auditadas)

| Escenario operativo | Umbral `t` | Tráfico alertado | Fraudes atrapados | Recall (casos) | Recall (dinero USD) | Precisión | Lift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Top 1 % más riesgoso** | `0,3533` | `6.999` (`1,00 %`) | `4.566` | `39,06 %` | `41,01 %` | **`65,24 %`** | **`39,1×`** |
| **Óptimo F1 (fricción mínima)** | `0,2530` | `9.672` (`1,38 %`) | `5.397` | `46,20 %` | *No tabulado* | `55,80 %` | `33,4×` |
| **Top 2 % más riesgoso** | `0,1693` | `13.999` (`2,00 %`) | `6.308` | `53,97 %` | `56,17 %` | `45,06 %` | `27,0×` |
| **Óptimo Costo (`$15 / FP`)** | `0,1090` | `2,90 %` | *No tabulado* | `61,70 %` | *Beneficio neto `$637.937`* | `35,50 %` | `21,3×` |
| **Top 5 % más riesgoso** | `0,0570` | `34.998` (`5,00 %`) | `8.404` | **`71,90 %`** | **`74,37 %`** | `24,01 %` | `14,4×` |
| **Top 10 % más riesgoso** | `0,0238` | `69.996` (`10,00 %`) | `9.707` | `83,04 %` | `85,14 %` | `13,87 %` | `8,3×` |

> [!IMPORTANT]
> **Hallazgo directo para el estado de resultados:** Fíjate en las columnas *Recall (casos)* frente a *Recall (dinero USD)*. En todas las bandas, **el modelo captura un porcentaje mayor de dólares que de número de transacciones** (por ejemplo, `74,37 %` del dinero frente a `71,90 %` de los casos en el Top 5 %). Eso demuestra que el ensamble prioriza con mayor eficacia los ataques de ticket elevado.

#### Por qué un banco moderno no usa un solo corte, sino una Política de 3 Bandas

Elegir un único botón de «Aprobar o Bloquear» te obliga a elegir entre perder dinero (`t = 0,253` deja escapar la mitad del fraude) o enfadar a miles de clientes (`t = 0,057` tiene `24 %` de precisión: 3 de cada 4 alertas son compras buenas). La solución bancaria elegante usa el **mismo puntaje calibrado** para abrir **tres carriles de acción**:

![Política Operativa Escalonada en 3 Bandas sobre Probabilidad Calibrada](../assets/diagrams/03-politica-tres-bandas-riesgo.svg)

- **Banda Verde (`p̂ < 0,057` — `95,0 %` del tráfico):** aprobación automática instantánea. El **`96,1 %`** de todas las compras legítimas pasan sin sentir ninguna fricción.
- **Banda Ámbar (`0,057 ≤ p̂ < 0,253` — `3,62 %` del tráfico):** no se bloquea la tarjeta; se lanza un reto rápido de baja fricción (*step-up*: huella biométrica, notificación *push* en la app, OTP o 3D Secure). Esta banda intermedia rescata **`3.007` fraudes adicionales** (`+25,7` puntos de recall) sin rechazar injustamente a los clientes buenos que sí confirman su identidad.
- **Banda Roja (`p̂ ≥ 0,253` — `1,38 %` del tráfico):** bloqueo preventivo o revisión inmediata por analista antifraude. Más de la mitad de estas operaciones (`55,8 %`, y `65,2 %` sobre `p̂ = 0,353`) son fraude confirmado, tocando apenas al **`0,6 %`** de las compras legítimas (`4.275` sobre `688.271`).

---

### 3.5 Tres métricas silenciosas de rigor: `p-value` vs. V de Cramér, KS y PSI

Para cerrar el mapa de indicadores, conviene conocer tres medidas que casi nadie explica fuera de estadística aplicada, pero que te blindan frente a errores caros:

1. **Significancia estadística (*p-value*) vs. Tamaño de efecto (V de Cramér):**
   - *Analogía (El microscopio con demasiado aumento):* Si miras dos vasos de agua con un microscopio gigante (`700.000` filas), encontrarás diferencias "estadísticamente significativas" (`p < 0,001`) aunque para beber sean idénticos. En nuestros datos, `card_type` (`p < 0,00001`) y `channel` (`p = 0,0006`) pasaron la prueba de significancia, pero su **V de Cramér** (que mide la fuerza práctica de `0` a `1`) fue **`0,005–0,006`** — prácticamente nulo. En cambio, `ip_country_mismatch` (`V = 0,148`) y `auth_method` (`V = 0,124`) sí transforman la operación. **Regla práctica:** nunca tomes una decisión de negocio solo porque un *p-value* sea pequeño; pregunta siempre por el tamaño de efecto y el *Lift*.
2. **Prueba Kolmogorov-Smirnov (`KS = 0,00330` en `submission.csv`):**
   - *Analogía (Superponer dos radiografías):* Compara la forma completa de las probabilidades que produjo el modelo en entrenamiento (`OOF`) frente a las que produjo sobre los `299.984` casos nuevos de `test.csv`, midiendo la mayor separación vertical entre ambas curvas. Nuestro valor **`0,00330`** (con media predicha `0,016641` frente al `0,016700` real) demuestra que no hubo ningún fallo silencioso al pasar del laboratorio a la calificación final.
3. **PSI (*Population Stability Index*) — El termómetro de vida en producción:**
   - En un banco real, los atacantes cambian de táctica cada pocas semanas (*concept drift*). El **PSI** mide si la distribución de entradas o puntajes del mes actual se alejó de la base con la que se entrenó el modelo:
     - **`PSI < 0,10`:** población estable, operación normal.
     - **`0,10 ≤ PSI ≤ 0,25`:** cambio moderado, activar diagnóstico semanal.
     - **`PSI > 0,25`:** cambio severo, dispara recalibración o reentrenamiento (incluyendo actualizar las tablas de *Frequency Encoding*). Este indicador será pieza central en el **Capítulo 6 (SR 11-7)**.

> [!NOTE]
> ### `UNBOXED` · Key Takeaways — Capítulo 3: Métricas y Política de 3 Bandas
>
> 1. **ROC-AUC (`0,94783`)** mide el ordenamiento global y **PR-AUC (`0,51570`, `30,9×` el azar)** pone la lupa exigente sobre el `1,67 %` de fraude.
> 2. **La calibración (`LogLoss 0,04527` · `Brier 0,01094`)** es lo que permite convertir puntajes en dólares esperados (`p̂ × monto`).
> 3. **La Política de 3 Bandas (Verde / Ámbar / Roja)** resuelve el dilema entre pérdida y fricción: protege al `96,1 %` de compras buenas sin fricción mientras captura el `71,9 %` de fraudes (`74,4 %` del dinero) al combinar reto suave y bloqueo preventivo.
> 4. **Criterio adulto ante las estadísticas:** distinguir *p-value* de tamaño de efecto (`V de Cramér`), auditar entregas con `KS` y vigilar la vida real del modelo con `PSI`.

---

## 4. Piedra Rosetta: cómo traducir los 10 jeroglíficos estadísticos del proyecto al español

Cuando una persona que no vive rodeada de fórmulas abre un reporte de ciencia de datos, casi nunca se detiene por el texto: **se paraliza frente a los primeros «jeroglíficos estadísticos»** —gráficas llenas de curvas ROC, ejes en `log10`, barras de *outliers*, mapas de calor, matrices 2×2 y barras de *log-odds* que a primera vista parecen grabadas en la pared de un templo egipcio.

Y existe una segunda trampa igual de frustrante: a veces alguien te explica cada eje por separado —entendiste qué dice el Eje X, qué dice el Eje Y y qué color es cada barra—, pero cuando vuelves a mirar la gráfica completa sigues pensando: ***«Entiendo las piezas sueltas, pero… ¿y esto de qué me sirve? ¿Qué me está diciendo el dibujo entero?»***. En pedagogía llamamos a eso **ver el árbol, pero no el bosque**.

Lo que permitió a la humanidad descifrar los jeroglíficos antiguos fue la **Piedra Rosetta**: una guía que traducía símbolos crípticos al idioma cotidiano con contexto completo. Este capítulo funciona exactamente como tu **Piedra Rosetta estadística**, construida con nuestro método **«Del Árbol al Bosque»**: antes de hablar de ejes o colores, primero verás **qué pregunta real responde cada gráfica usando una analogía cotidiana**, luego traduciremos **un número exacto del dibujo palabra por palabra al español**, uniremos **la suma de sus partes** y cerraremos con una **brújula transferible** para que sepas qué decidir si ves una gráfica parecida (o totalmente al revés) en cualquier otro proyecto.

### 4.1 Tu traductor portátil: el método Rosetta «Del Árbol al Bosque»

Antes de descifrar las 10 figuras (de la `01` a la `10`), guarda estas 5 preguntas en este orden exacto — funcionan con el 95 % de los jeroglíficos estadísticos que encontrarás en cualquier informe:

1. **Primero el bosque (¿Para qué dibujaron esto?):** antes de mirar ejes, lee el título y pregúntate *«¿qué duda de negocio o ingeniería intenta resolver esta imagen?»*.
2. **Traduce un solo número en voz alta:** elige una barra o una casilla concreta y dila en español cotidiano (por ejemplo: *«de cada 100 compras con este valor extremo, 10 fueron fraude»*). Si logras traducir un punto con exactitud, ya tienes la llave de todo el gráfico.
3. **Suma las partes entre paneles:** cuando una figura tiene 2 o 3 paneles lado a lado, casi nunca son adornos independientes; el panel derecho suele confirmar, corregir o completar lo que mostró el panel izquierdo.
4. **Revisa las referencias y las escalas:** busca siempre la línea punteada (el promedio global, el azar `0,50` o la diagonal `y = x`) y comprueba si el eje sube parejo (lineal) o multiplicándose por 10 (logarítmico).
5. **Pregunta de transferencia (*¿y si saliera al revés?*):** entiende qué decisión tomarías si la gráfica mostrara lo contrario; ahí es cuando dejas de memorizar y empiezas a tener criterio propio.

#### Clave rápida Rosetta · 4 símbolos que aparecen en casi todo paper de datos

| Jeroglífico en la gráfica | Traducción directa al español | Dónde aparece aquí |
| :--- | :--- | :--- |
| **`log10(p) = -1, -2, -3`** | No son números negativos: son potencias de 10 para comprimir mundos enormes (`-1` = `10 %`, `-2` = `1 %`, `-3` = `0,1 %`). | Fig. 02 y Fig. 10 |
| **Diagonal punteada `y = x`** | La línea de la verdad: en **ROC** representa adivinar al azar (quieres alejarte hacia arriba-izquierda); en **Calibración** representa honestidad perfecta (quieres pegarte a ella). | Fig. 07 |
| **Rayita con topes (`± std`)** | «Cuánto tembló la nota» entre los 5 exámenes: más corta = modelo más estable y confiable. | Fig. 06 |
| **Rojo (`+`) vs. Azul (`-`) en `0`** | Motivos **SHAP** de una sola compra: barras rojas empujan la sospecha hacia fraude; barras azules la calman hacia legítima. | Fig. 09 |

---

### Bloque A · Gráficas para entender los datos antes de modelar (Figuras 01 a 05)

#### 4.2 Figura 01 — Benchmark de ingeniería: CSV frente a Apache Parquet

![Figura 01 — Beneficio de Ingeniería de Datos: CSV vs. Apache Parquet Optimizado](../outputs/figures/01_csv_vs_parquet_benchmark.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  Antes de entrenar un solo algoritmo, un equipo de datos enfrenta una duda práctica: *«¿De verdad vale la pena perder diez minutos convirtiendo mis archivos CSV a Apache Parquet, o es puro perfeccionismo técnico?»*.
  - *Analogía (Una mudanza de oficina):* Guardar datos en **CSV** es como mudar una biblioteca llevando todas las hojas sueltas en carretillas de papel: ocupan muchísimo espacio, pesan una tonelada y tardas una eternidad en buscar un dato. **Apache Parquet + *downcasting*** es empacar esos mismos libros ordenados por tema en cajas selladas al vacío: **no se pierde ni una sola coma del contenido**, pero todo cabe en una sola furgoneta y se descarga en segundos.
- **Cómo se lee un número concreto en español:**
  Mira las dos primeras barras del panel central (*Uso de Memoria RAM*): `train` baja de **`273,5 MB` (gris)** a **`31,4 MB` (azul)**. Traducido al día a día: **en la misma memoria donde antes apenas cabía una copia de tus datos, ahora caben casi nueve copias trabajando a la vez** sin que el computador se congele.
- **La suma de las partes (cómo se conectan los 3 paneles):**
  No ahorras solo espacio en disco (panel izquierdo: `94,0 → 13,6 MB`); al mismo tiempo liberas memoria RAM para entrenar varios modelos en paralelo (panel central: `-88,5 %`) y aceleras la lectura `24,2×` (panel derecho: `5,32 s → 0,22 s`). Los tres ahorros multiplican la velocidad de experimentación y bajan la factura en la nube.
- **Brújula para cualquier otro proyecto:**
  Si trabajas con un Excel pequeño de `2 MB` y `5.000` filas, puedes quedarte en CSV sin culpa. En cuanto tu proyecto supera cientos de miles de filas, se lee muchas veces al día o corre en servidores donde pagas por RAM y segundos de cómputo, esta gráfica te recuerda por qué Parquet es un estándar profesional.
- **Trampa visual a evitar:** cada panel tiene su propia unidad en el Eje Y (MB de disco, MB de RAM y segundos). No compares alturas entre paneles distintos; compara siempre cada barra de color contra su vecina gris.
- **Decisión concreta en S6E11:** Estandarizar el almacenamiento interno en Apache Parquet optimizado antes de correr la validación cruzada en 5 folds.

---

#### 4.3 Figura 02 — Desbalance de clases: escala lineal frente a escala logarítmica

![Figura 02 — Distribución de la Variable Objetivo (is_fraud) en train.csv](../outputs/figures/02_target_distribution_imbalance.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  Lo primero que necesitas saber en cualquier problema de clasificación es **qué tan escaso es el fenómeno que buscas**.
  - *Analogía (Un rascacielos junto a una casita):* Si tomas una foto normal de un edificio de `59` pisos (compras legítimas) al lado de una casa de `1` piso (fraudes), la casita casi desaparece pegada al suelo (panel izquierdo). Eso te hace **sentir** el problema real del desbalance. Pero si además quieres poder leer el tamaño de la casita con claridad dentro de la misma foto, cambias a un lente especial donde cada escalón multiplica por 10 (panel derecho, escala logarítmica).
- **Cómo se lee un número concreto en español:**
  Ambos paneles muestran **exactamente los mismos dos conteos**: **`688.271` compras buenas (`98,33 %`)** frente a **`11.689` fraudes (`1,67 %`)**. En la derecha, la barra roja llega apenas encima de **`10⁴`** (`10.000`) porque `11.689` es un poco más de diez mil, mientras la azul se acerca a **`10⁶`** (`1.000.000`).
- **La suma de las partes:**
  El panel izquierdo te golpea con la realidad visual (*el fraude parece invisible* → de ahí nace la **Trampa del *Accuracy***: decir siempre «no es fraude» acierta el `98,33 %` sin atrapar a un solo delincuente). El panel derecho demuestra que ese «casi nada» en realidad son **`11.689` delitos reales** que suman **`$1,29` millones** en pérdidas.
- **Brújula para cualquier otro proyecto:**
  - Si al graficar tu variable objetivo las dos barras salen **parejas** (`50 % / 50 %` o `60 % / 40 %`), el *Accuracy* sí es una métrica honesta y el entrenamiento estándar funciona bien.
  - Si una barra aplasta a la otra (`> 90 %` vs. `< 10 %`, como fraude, cáncer, fuga de clientes o fallas de maquinaria), **descarta el *Accuracy* de inmediato** y activa validación estratificada + `PR-AUC` + calibración.
- **Trampa visual a evitar:** en el panel derecho, un ojo distraído podría creer que el fraude es «más de la mitad» de las compras buenas por el tamaño visual de la barra roja. **Cada vez que veas potencias (`10⁴`, `10⁵`, `10⁶`) en un eje, recuerda que bajar un solo escalón divide el número entre diez.**
- **Decisión concreta en S6E11:** Prohibir el *Accuracy* como criterio de selección y estructurar toda la evaluación alrededor de `ROC-AUC`, `PR-AUC` y `LogLoss` en 5 folds estratificados.

---

#### 4.4 Figura 03 — *Outliers* como señal de fraude y asimetría (*Skewness*)

![Figura 03 — Evidencia Empírica: Los Outliers en S6E11 son Señal de Fraude, NO Errores](../outputs/figures/03_outliers_fraud_signal.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  En casi todos los cursos introductorios de ciencia de datos se repite un reflejo automático: *«busca los valores extremos (outliers) con la regla IQR y bórralos o recórtalos para limpiar la tabla»*. **Esta gráfica es un juicio con pruebas antes de borrar un solo dato:** le preguntamos a la realidad si los valores "raros" de cada variable son **basura que ensucia el modelo** o **la alarma de incendio exacta que queremos escuchar**.
  - *Analogía (Dos salas de urgencias en un hospital):* Imagina que separas a todos los pacientes que llegan a una clínica en dos salas según su temperatura corporal:
    - **Sala Azul (Normal / dentro del rango IQR):** pacientes con temperatura habitual (`36 °C – 37,5 °C`).
    - **Sala Roja (Outlier / fuera del rango IQR):** pacientes con temperatura anormalmente extrema (`> 38,5 °C`).
    - Después haces una sola pregunta decisiva: ***«¿En qué sala hay mayor porcentaje de infecciones graves?»***. Si en la Sala Azul el `1,5 %` tiene infección y en la Sala Roja el **`10,0 %`** tiene infección, esa fiebre NO es un error de escritura del enfermero: ¡es el síntoma exacto que salva vidas! Borrar la Sala Roja sería la peor decisión médica posible.

- **Cómo se lee UN número concreto en español (la aclaración más importante de esta figura):**
  Fíjate en la barra roja más larga arriba a la izquierda: **`merchant_risk_score → 10.00% (6.6x)`**.
  > [!IMPORTANT]
  > **Cuidado con esta lectura — aquí suele nacer la confusión más común:** ese **`10,00 %` NO significa** que *"el 10 % de las transacciones del archivo sean outliers o irregulares"*. Mira el nombre del Eje X abajo: **`Tasa de Fraude (%)`**.
  >
  > Lo que la barra roja realmente dice en español es: ***«Si meto en una sala aparte SOLO las compras cuyo `merchant_risk_score` cayó fuera de lo normal (outliers), 10 de cada 100 de esas compras resultaron ser fraude»***. En cambio, en la barra azul (*compras con `merchant_risk_score` normal*), solo **`~1,5` de cada 100** fueron fraude (muy cerca de la línea punteada global de `1,67 %`). Por eso la etiqueta dice **`(6.6x)`**: caer en ese extremo multiplica por **6,6 veces** la probabilidad de fraude frente a una compra normal.

  Lo mismo ocurre con las siguientes dos barras rojas:
  - En **`cvv_retry_count` (`9,85 % · 10.6x`)**: entre las compras donde el cliente falló el código CVV (fuera de lo normal, porque lo normal es `0` fallos), **casi 10 de cada 100 son fraude** — **10,6 veces más** que cuando el CVV acierta a la primera (barra azul `< 1 %`).
  - En **`velocity_score` (`9,24 % · 5.7x`)**: entre las compras con velocidad anormalmente alta, **9,24 de cada 100 son fraude** (`5,7×` frente a la barra azul).

- **La suma de las partes (qué nos dicen las demás barras y por qué existe el panel derecho):**
  1. **Las filas de arriba (`merchant_risk_score`, `cvv_retry_count`, `velocity_score`, `txn_count_last_24h`, `amount_usd`, `prior_disputes`):** sus barras rojas se disparan muy por encima de la línea punteada (`1,67 %`) y de la barra azul. Aquí los *outliers* son **oro puro para detectar ataques**.
  2. **Las filas pegadas a la línea punteada (`account_balance_usd 1,1×` y `distance_from_home_km 1,0×`):** aquí la barra roja y la azul miden prácticamente lo mismo (`~1,7 %`). ¿Qué significa? Que tener un saldo altísimo o comprar muy lejos de casa, *por sí solo*, casi no cambia la probabilidad de fraude frente al promedio global.
  3. **Las dos filas de abajo (`hours_since_last_txn 0,8×` y `card_age_months 0,8×`):** la barra roja es incluso **más corta** que la azul (`1,40 %` y `1,33 %`). Tiene todo el sentido humano: un valor extremo alto de «horas desde la última compra» significa una tarjeta tranquila que llevaba mucho sin usarse, y una tarjeta muy antigua suele pertenecer a un cliente fiel. ¡Son extremos **protectores**, no sospechosos!
  4. **¿Y por qué pusimos el panel derecho (*Asimetría / Skewness*) pegado al izquierdo?** Porque si acabamos de decidir **NO borrar** los *outliers*, surge una pregunta técnica inmediata: *«¿y esas colas gigantes no van a marear a mi modelo?»*. Las **barras doradas** (`|Skew| > 1`, encabezadas por `account_balance_usd = 14,4` y `amount_usd = 7,0`) significan que hay unas pocas cuentas/compras descomunales frente a la mayoría —como meter a un multimillonario en la misma habitación que cien trabajadores—. Un modelo lineal clásico (como una Regresión Logística sin transformar) se desequilibra con esa asimetría, pero los **árboles de decisión (`LightGBM`, `XGBoost`, `HGB`)** solo hacen preguntas de corte (*«¿mayor que X?»*) y toleran `Skew = 14,4` sin inmutarse.

- **Brújula transferible a cualquier otro proyecto (respondiendo tus preguntas clave):**
  - **¿Es «óptimo» que los *outliers* queden cerca de la línea punteada global?** **No existe un «óptimo» universal; depende de tu objetivo.** Si la barra roja se aleja *muy por arriba* de la línea punteada, celebras: acabas de encontrar un imán potentísimo para predecir el evento. Si queda *pegada* a la línea punteada (`1,0×`), simplemente te informa de que los extremos de esa columna no aportan señal extra por sí solos.
  - **En cualquier otro estudio, ¿cuándo SÍ debo eliminar o imputar *outliers* y cuándo NO?** Usa esta regla de 3 pasos antes de tocar tus datos:
    1. **Primero pregunta por el origen físico:** ¿es un **error imposible de captura** (una persona de `999` años, una temperatura de `410 °C`, un precio de `-$500`) o un **hecho real del negocio** (una compra de `$6.800` o `3` fallos de CVV)? Si es un error imposible, **corrige, imputa o elimina siempre**.
    2. **Si es un hecho real, haz esta misma prueba (Normal vs. Outlier):** si la barra roja se despega de la azul (como `6,6×` o `10,6×` aquí), **PROHIBIDO borrar o recortar** — da igual cuán grande sea el porcentaje, estás mirando el corazón del problema.
    3. **Solo si es un valor real que NO concentra señal (`~1,0×`) Y además usas un modelo sensible a escalas** (Regresión Lineal, KNN, K-Means o red neuronal sin normalizar): en lugar de borrar filas (que destruye datos), aplica una transformación matemática suave (`log1p`) o un recorte moderado (*winsorizing*). Con árboles GBDT, casi nunca necesitas recortar valores reales.

- **Trampa visual a evitar:** no confundir el Eje X (*qué porcentaje de los outliers son fraude*) con *qué porcentaje de la tabla es outlier*. Una variable puede tener pocos *outliers*, pero si el `10 %` de ellos son fraude, eliminarlos te cuesta cientos de miles de dólares.
- **Decisión concreta en S6E11:** Conservar intacto el **100 %** de las colas extremas sin recortes ni imputaciones artificiales, y apostar por modelos basados en árboles GBDT que digieren la asimetría (`14,4`) de forma nativa.

---

#### 4.5 Figura 04 — Mapa de calor de correlación y fuerza predictiva individual

![Figura 04 — Correlaciones y Fuerza Discriminativa Univariada frente al Fraude](../outputs/figures/04_correlation_and_univariate_auc.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  Imagina que estás armando un **equipo de 14 detectives** (tus variables) para resolver robos bancarios. Antes de mandarlos a trabajar juntos, haces dos preguntas de jefe de equipo:
  1. **Panel izquierdo (*Mapa de Correlación de Pearson*):** *«¿Hay dos detectives que estén entrevistando al mismo testigo y trayéndome exactamente la misma declaración fotocopiada —o peor aún, contradiciéndose por un error de registro?»*.
  2. **Panel derecho (*ROC-AUC Univariado*):** *«Si dejo a cada detective investigar completamente solo, sin ayuda de los demás, ¿quién acierta más y quién prácticamente está lanzando una moneda al aire?»*.

- **Cómo se lee UN número concreto en español (el famoso `0,62` y el `-0,34`):**
  Busca la casilla rojo ladrillo en la fila `txn_count_last_24h` y la columna `velocity_score`: marca **`0,62`** (y justo debajo, `hours_since_last_txn` con `velocity_score` marca **`-0,34`** en azul).
  - **¿Qué significa ese `+0,62` en la vida real?** La correlación de Pearson (`r`) va de **`-1`** (opuestos exactos) pasando por **`0`** (no tienen nada que ver) hasta **`+1`** (gemelos idénticos). Un **`+0,62`** quiere decir: *«cuando sube el número de compras en las últimas 24 horas, el puntaje de velocidad tiende a subir en la misma dirección, pero NO son fotocopias exactas»*. ¿Por qué no llegan a `1,00`? Porque un cliente puede hacer `4` compras tranquilas espaciadas durante todo el día (muchas compras en 24h, velocidad moderada), mientras un ladrón hace `4` compras en noventa segundos (velocidad disparada). **Ambas variables comparten familia, pero cada una todavía aporta matices propios.**
  - **¿Qué significa el `-0,34` azul justo debajo?** Relación inversa con total lógica física: cuando pasan **muy pocas horas** desde la última compra (`hours_since_last_txn` baja), la velocidad (`velocity_score`) **sube**.

- **La suma de las partes (el bosque entero — para qué te sirve mirar el mapa completo):**
  Cuando miras el triángulo izquierdo como un todo y lo cruzas con el ranking derecho, descubres **cuatro conclusiones de oro que nunca verías mirando variables una por una**:
  1. **¡El triunfo del color blanco!** A primera vista alguien pensaría que un mapa casi todo blanco (`0,00`–`0,03`) es «aburrido». **Al contrario: en ciencia de datos es una noticia fantástica.** Significa que casi todas tus columnas son **testigos independientes** que no están repitiendo la misma información. No hay pares duplicados tóxicos (`> 0,85`).
  2. **Chequeo de sanidad física (auditoría anti-bugs):** las únicas tres parejas con color visible (`txn_count_last_24h ↔ velocity_score = +0,62`, `hours_since_last_txn ↔ velocity_score = -0,34` e `is_foreign_transaction ↔ ip_country_mismatch = +0,29`) coinciden con la lógica real de una tarjeta de crédito. Si apareciera una correlación absurda (por ejemplo, `day_of_week` correlacionado `0,90` con `customer_age`), sabrías de inmediato que el archivo vino corrupto.
  3. **El podio de detectives solitarios (panel derecho):** la línea punteada vertical en **`0,50`** equivale a lanzar una moneda al aire. De un vistazo ves tres ligas clarísimas:
     - **Liga estrella (rojo, `> 0,70`):** `merchant_risk_score` (`0,7489`), `velocity_score` (`0,7108`) y `cvv_retry_count` (`0,7081`) separan muchísimo fraude incluso trabajando solos.
     - **Liga de apoyo (dorado, `0,56–0,63`):** `customer_age` (`0,6247`), `txn_count_last_24h` (`0,6203`) y `hours_since_last_txn` (`0,5682 (-)` — el signo `(-)` avisa que *menos* horas = *más* fraude).
     - **Liga de complemento (gris, `~0,50–0,54`):** solas parecen casi azar (`time_of_day_hour 0,5002`, `card_age_months 0,5019`), pero ojo: algunas —como `amount_usd` (`0,5448`)— esconden formas no lineales o solo brillan cuando se combinan con otra variable.
  4. **El cruce mágico entre ambos paneles:** fíjate en la primera columna del mapa izquierdo (`is_fraud`): `merchant_risk_score` apenas marca `0,13` y `amount_usd` marca `0,02`. ¿Cómo puede `merchant_risk_score` parecer tan tibio en Pearson (`0,13`) y ser el **#1 absoluto en el panel derecho (`0,7489`)**? Porque **Pearson solo detecta líneas rectas** (y sufre cuando `is_fraud` es `0` o `1` ultra desbalanceado), mientras **ROC-AUC** evalúa si ordenar de menor a mayor separa el fraude sin importar si la curva hace escalones o dobleces. Ese contraste ya te anuncia que **los modelos no lineales (árboles) van a aplastar a una línea recta**.

- **Brújula transferible a cualquier otro proyecto (¿por qué SIEMPRE revisamos la correlación?):**
  - **Si ves varias casillas rojo/azul oscurísimo (`|r| > 0,85–0,95`) entre dos variables predictoras:** tienes **multicolinealidad** (detectives con declaraciones fotocopiadas). En modelos lineales (Regresión Lineal/Logística) eso desestabiliza los coeficientes y vuelve incomprensible qué variable pesa de verdad; debes eliminar una de las dos o aplicar regularización (Ridge/Lasso). En árboles GBDT afecta menos a la predicción final, pero reparte la importancia entre las dos gemelas y te hace perder velocidad y claridad.
  - **Si ves una variable predictora con `|r| > 0,90` contra tu objetivo (`is_fraud`):** ¡no celebres todavía! Casi siempre es una **alarma roja de fuga de datos (*data leakage*)** —una columna que en realidad solo se conoce *después* del fraude (como `chargeback_status` o `account_closed_by_fraud`).
  - **Si ves una correlación moderada (`0,50–0,70`, como nuestro `0,62`):** no es un error; te avisa que ambas columnas pertenecen al mismo fenómeno (velocidad de gasto), te explica por qué **no conviene inventar ratios redundantes** entre ellas (como probamos en nuestra ablación del Capítulo 2) y te recuerda regularizar (`L1/L2`) al entrenar.

- **Trampa visual a evitar:** creer que `r = 0,02` (Pearson entre `amount_usd` e `is_fraud`) significa «el monto no sirve». Una curva en **«U»** (riesgo alto en compras muy baratas *y* en muy caras, bajo en el medio) tiene correlación lineal cercana a cero porque las dos mitades se cancelan entre sí — justo lo que destaparemos en la siguiente figura.
- **Decisión concreta en S6E11:** Confirmar que no existe fuga ni redundancia tóxica, priorizar modelos no lineales alrededor del podio líder y descartar ratios colineales sobre velocidad/conteo.

---

#### 4.6 Figura 05 — Tablero de 6 patrones: curvas de densidad, forma en «U» y cascada de banderas

![Figura 05 — Patrones Comparativos: Transacciones Fraudulentas vs. Legítimas](../outputs/figures/05_fraud_distributions_numeric_and_categorical.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  En la Figura 04 supimos *quiénes* son los mejores detectives; ahora queremos ver **cómo se comporta el fraude en la calle** para entender qué reglas de negocio existen y por qué un árbol de decisión es superior a una lista rígida de reglas «Si pasa X, bloquea».
  - *Analogía (Seis cámaras de seguridad en un centro comercial):* Cada panel enfoca el mismo delito desde un ángulo distinto: las dos montañas de arriba miran cómo se distribuye el comportamiento normal frente al ladrón; la esquina superior derecha sigue el rastro del dinero; las dos de abajo revisan qué puertas de entrada están sin cerrojo; y la esquina inferior derecha cuenta qué pasa cuando saltan varias alarmas al mismo tiempo.

- **Cómo se lee UN número concreto en español:**
  - En las **montañas KDE (arriba izquierda y centro)**, la montaña azul (legítimas) y la roja (fraudes) están escaladas para tener **la misma superficie total (`1,0`)** —como si pusieras una lupa proporcional sobre el `1,67 %` de fraude para comparar su *silueta* sin que el `98,33 %` lo aplaste—. En `merchant_risk_score`, el pico azul se sienta alrededor de `30`, mientras la silueta roja se desplaza a la derecha y saca una «joroba» clara entre `60` y `85`: ahí vive el fraude.
  - En la **esquina inferior derecha (*Banderas Booleanas*)**, la barra `3` dice **`51.9% (n=1,268)`**: significa que de las `1.268` compras donde se encendieron exactamente 3 banderas rojas al mismo tiempo, **más de la mitad (`51,9 %`) fueron fraude real**.

- **La suma de las partes (el bosque entero de los 6 paneles):**
  Si miras los 6 paneles como una sola historia, descubres **por qué las reglas humanas simples fracasan y los árboles `d=2` triunfan**:
  - Mirando abajo-izquierda y abajo-centro, **`No Authentication` (`6,44 %`)** y **`Gift Cards` (`7,30 %`)** multiplican el riesgo, pero ¡cuidado!: aun en `Gift Cards`, **`92,7 %` de las compras siguen siendo clientes buenos** comprando un regalo. Bloquear por una sola regla castigaría a 9 inocentes de cada 10.
  - Mirando arriba-derecha (*curva en U por deciles de `amount_usd`*), confirmas el truco de dos actos que Pearson no vio: riesgo elevado en **`D1` (`$1–$9`: `1,63 %`, *card testing*)**, caída en el consumo cotidiano (**`D6` `$27–$32`: `1,20 %`**) y salto en **`D10` (`>$90`: `2,92 %`, liquidación del cupo)**.
  - Y al llegar abajo-derecha (*cascada de banderas*), todo cobra sentido: con `0` banderas el fraude es `0,7 %`, con `1` sube a `3,6 %`, con `2` salta a `18,2 %`, con `3` a `51,9 %` y con `4` a `83,9 %`. **El fraude no suma en línea recta: se multiplica cuando coinciden señales.**

- **Brújula transferible a cualquier otro proyecto:**
  - En cualquier par de curvas KDE (azul vs. roja): si ambas montañas caen exactamente una encima de la otra, esa variable no separa tus clases; cuanto más separadas estén sus cimas o colas, mayor poder predictivo tiene.
  - Ante cualquier porcentaje extremo (`83,9 %` o `100 %`), acostúmbrate a buscar siempre el tamaño de muestra **`n`**: un `100 %` sobre `n = 4` es una anécdota estadística; un `18,2 %` sobre `n = 11.455` es una palanca enorme de negocio.

- **Trampa visual a evitar:** no leer el Eje Y de las curvas KDE (*Density*) como «porcentaje directo»; su valor existe solo para comparar la **forma y separación** entre la montaña azul y la roja.
- **Decisión concreta en S6E11:** Adoptar modelos de árboles con interacciones (`max_depth = 2`) y diseñar controles *step-up* (biometría/OTP) dirigidos a rubros líquidos (`Gift Cards`, `Crypto`, `Gaming`) cuando se activan múltiples banderas.

---

### Bloque B · Gráficas para elegir el modelo ganador y fijar umbrales (Figuras 06 a 08)

#### 4.7 Figura 06 — Evolución experimental en 5 folds (barras de error y dirección de métricas)

![Figura 06 — Evolución Experimental en Validación Cruzada Estratificada (5 Folds)](../outputs/figures/06_model_comparison_cv.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  Cuando un equipo prueba 8 modelos distintos, elegir ganador mirando solo una cifra aislada es arriesgado: un modelo podría ordenar bien el ranking pero mentir sobre las probabilidades, o haber ganado solo por buena suerte en una partición. Esta figura es el **medallero completo** que cuenta qué experimento valió la pena de verdad y quién ganó en las tres dimensiones a la vez.
  - *Analogía (Un triatlón con 5 rondas eliminatorias):* Cada fila del Eje Y es un atleta (experimento) evaluado en **3 disciplinas** (los 3 paneles):
    - En **ROC-AUC** (izquierda) y **PR-AUC** (centro) gana quien salte más lejos → **barra más larga hacia la derecha = mejor**.
    - En **LogLoss** (derecha, que mide el error de las probabilidades) es como correr los 100 metros planos → **gana el número más pequeño (barra más corta hacia la izquierda = mejor)**.
    - Y la **rayita negra con topes (`± std`)** en el primer panel mide cuánto varió el atleta entre las 5 rondas: cuanto más corta, más constante y fiable es.

- **Cómo se lee UN número concreto en español:**
  Compara las filas 2 y 3 en el panel central (`PR-AUC`): `2. LightGBM Default (Raw)` da **`0,4814`** (¡incluso peor que la sencilla Regresión Logística de `0,4862`!) y al pasar a `3. LightGBM Tuned d=2 (Raw)` pega un salto brusco a **`0,5142`**, mientras en el panel derecho su error `LogLoss` se encoge de **`0,04708`** a **`0,04537`**. Traducido: **ponerle un límite de profundidad (`max_depth = 2`) para que dejara de memorizar ruido produjo el 90 % de toda la ganancia del proyecto.**

- **La suma de las partes (la historia completa de arriba abajo):**
  Leída de arriba abajo, la gráfica cuenta una película en 4 actos: (1) el *baseline* lineal fija el piso, (2) un LightGBM sin calibrar sobreajusta y empeora en alertas limpias, (3) regularizar a `d=2` + sumar 10 variables limpias hace saltar a las tres familias (`LightGBM`, `XGBoost`, `HGB`), y (4) la barra morada (**`7A. Log-Odds Blend 40/40/20`**) corona simultáneamente la barra **más larga** en ROC-AUC (`0,94783`) y PR-AUC (`0,5157`) y la barra **más corta** en LogLoss (`0,04527`), empatando o superando incluso al `7B Meta-Stacking` con menos complejidad.

- **Brújula transferible a cualquier otro proyecto:**
  - Si un modelo complejo apenas supera a otro simple por `0,0001` pero sus rayitas `± std` son enormes y se cruzan de lleno, **no hay un ganador real** — elige el modelo más sencillo, rápido y auditable (principio de parsimonia).
  - Mira siempre si la mejora se repite en **todas las métricas clave** (ordenamiento + precisión en minoría + calibración), no solo en una.

- **Trampa visual a evitar:** dos clásicos engaños de lectura: (1) creer que en `LogLoss` (panel derecho) ganó la barra más larga (`LogisticRegression`), cuando **menor error es mejor**; y (2) recordar que los ejes X tienen **zoom** (ROC-AUC arranca en `0,940`, no en `0`), necesario para distinguir diferencias finas pero importante para no exagerar visualmente la brecha.
- **Decisión concreta en S6E11:** Coronar oficialmente el ensamble **`7A. Log-Odds Blend (40/40/20)`** como modelo campeón de Fase 1.

---

#### 4.8 Figura 07 — El tríptico clásico de *Machine Learning*: ROC, Precision-Recall y Calibración

![Figura 07 — Evaluación Multimétrica del Mejor Modelo frente a Referencias (Out-of-Fold)](../outputs/figures/07_roc_pr_curves_and_calibration.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  La Figura 06 resumía cada modelo en un número promedio. La Figura 07 abre el telón para ver **cómo se comporta el campeón frente a sus rivales a lo largo de TODOS los posibles niveles de exigencia** —desde aprobar casi todo hasta bloquear con mano dura— respondiendo las **tres preguntas que exige un comité bancario antes de firmar el cheque**:
  - *Analogía de los 3 instrumentos de cabina:*
    1. **Panel 1 — Curva ROC (El radar panorámico):** muestra qué tan rápido atrapas casi todos los fraudes (subir en el Eje Y) antes de empezar a molestar a clientes buenos (avanzar a la derecha en el Eje X). La diagonal punteada es un radar apagado (adivinar al azar, `0,50`); el paraíso es la **esquina superior izquierda** (`100 %` fraudes atrapados, `0 %` clientes molestados).
    2. **Panel 2 — Curva Precision-Recall (La lupa exigente sobre el 1,67 %):** cuando el fraude es tan raro, las curvas ROC suelen verse «muy parecidas» (mira cuán pegadas están las tres líneas en el Panel 1). En Precision-Recall se caen las máscaras: el azar cae casi al suelo (`0,0167`), el paraíso es la **esquina superior derecha** (atrapar muchos fraudes con alertas muy limpias) y ahí ves con nitidez cómo la curva morada (`7A`) abre un margen real sobre la línea gris y la dorada justo entre Recall `0,30` y `0,70`, donde opera el banco día a día.
    3. **Panel 3 — Diagrama de Calibración (La prueba de honestidad del meteorólogo):** si un meteorólogo anuncia «`70 %` de probabilidad de lluvia», ¿llueve de verdad 7 de cada 10 veces? La diagonal punteada `y = x` es honestidad perfecta.

- **Cómo se lee UN punto concreto en español (Panel 3, calibración):**
  Mira el punto de la curva dorada (`LightGBM Default`) cuando el Eje X marca **`0,70`** (*el modelo predijo 70 % de probabilidad de fraude*): el punto dorado cae por debajo de la diagonal, alrededor de **`0,64`** en el Eje Y. Traducido: **ese modelo es un meteorólogo alarmista que grita «70 % de fraude» cuando en realidad solo ocurre un 64 %**. En cambio, los puntos morados de **`7A`** caminan abrazados a la diagonal (`Brier = 0,01094`): cuando dice `70 %`, ocurre prácticamente `70 %`.

- **La suma de las partes:**
  Si solo miraras el Panel 1 (ROC), pensarías *«qué poca diferencia hay entre los tres modelos»*. Al sumar el Panel 2 (Precision-Recall) y el Panel 3 (Calibración) ves el bosque entero: **`7A` no solo ordena mejor, sino que dispara alertas mucho más limpias en el rango operativo real y entrega probabilidades honestas para calcular pérdidas en dólares (`p̂ × monto`)**.

- **Brújula transferible a cualquier otro proyecto:**
  - En problemas muy desbalanceados, **desconfía de quien solo te muestre la curva ROC**: pide siempre la curva **Precision-Recall** y el **Diagrama de Calibración**.
  - Si en el Panel 3 tu curva cuelga sistemáticamente *debajo* de la diagonal, el modelo sobreestima el riesgo; si sube *por encima*, lo subestima — en ambos casos conviene calibrar (Platt / Isotónica) antes de tomar decisiones económicas.

- **Trampa visual a evitar:** olvidar que las esquinas «ideales» cambian de panel en panel: en **ROC** buscas arriba-izquierda, en **Precision-Recall** buscas arriba-derecha y en **Calibración** buscas pegarte a la diagonal central.
- **Decisión concreta en S6E11:** Validar que las probabilidades de `7A` son directamente aptas para la política financiera de 3 bandas sin necesidad de recalibración artificial adicional.

---

#### 4.9 Figura 08 — Análisis de umbral y lectura de las Matrices de Confusión 2×2

![Figura 08 — Análisis de Umbral de Decisión y Escenarios Operativos Antifraude](../outputs/figures/08_threshold_business_analysis_and_confusion.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  El modelo ya nos dio probabilidades honestas entre `0` y `1`, pero un banco no puede responderle a un datáfono «`0,18`»: tiene que decidir **en qué número exacto `t` (umbral) dispara una acción**. Esta figura demuestra visualmente por qué usar un único interruptor binario («Aprobar o Bloquear») te obliga siempre a elegir entre dos dolores —y cómo resolverlo.
  - *Analogía (La perilla de sensibilidad de una alarma de casa):*
    - El **panel izquierdo** muestra qué ocurre al girar la perilla (`Umbral t`) de izquierda a derecha: si la pones muy sensible a la izquierda (`t = 0,057`), atrapas a la mayoría de ladrones (**línea roja / Recall alta**), pero suena cada vez que pasa un gato (**línea azul / Precisión baja**). Si la giras a la derecha para exigir mucha certeza (`t = 0,253`), casi nunca molesta a los vecinos (**Precisión sube**), pero se te cuelan más ladrones (**Recall cae**).
    - Los **paneles central y derecho (Matrices de Confusión 2×2)** son la **fotografía exacta del resultado en dos posiciones concretas de esa perilla**: las **filas** dicen lo que pasó *en la realidad* (arriba legítima, abajo fraude) y las **columnas** dicen lo que *decidió el modelo* (izquierda aprobar, derecha alertar). Por eso la diagonal principal (arriba-izquierda y abajo-derecha) son los **aciertos**, y las otras dos esquinas son los **errores** (arriba-derecha = clientes buenos molestados `FP`; abajo-izquierda = fraudes escapados `FN`).

- **Cómo se lee UNA casilla concreta en español:**
  En la matriz derecha (*Política Top 5 %*, `t = 0,057`), mira la casilla inferior derecha: **`8,404 (71.9%)`**, y justo encima la casilla superior derecha: **`26,594 (3.9%)`**. Traducido a una reunión de directorio: ***«Si alertamos desde `p = 0,057`, atrapamos `8.404` de los `11.689` fraudes (`71,9 %`), pero al mismo tiempo levantamos una alerta sobre `26.594` compras buenas (`3,9 %` de los clientes legítimos)»***.

- **La suma de las partes (el momento «¡Ajá!» donde nace la Política de 3 Bandas):**
  Pon las dos matrices lado a lado y verás la jugada maestra del proyecto:
  - La **matriz central (`t = 0,253`)** es súper educada con los clientes buenos (solo `4.275` falsas alarmas = `0,6 %`), pero deja escapar **`6.292` fraudes (`53,8 %`)**.
  - La **matriz derecha (`t = 0,057`)** rescata **`+3.007` fraudes adicionales** (`5.397 → 8.404`), a cambio de tocar `22.319` compras legítimas adicionales (`4.275 → 26.594`).
  - **La solución brillante:** no tienes que renunciar a ninguna de las dos. Usas `t = 0,253` como puerta de **Banda Roja** (bloqueo preventivo duro, solo `4.275` FP) y conviertes la franja intermedia entre `0,057` y `0,253` en **Banda Ámbar** (verificación biométrica/OTP en el celular), rescatando esos `+3.007` fraudes **sin bloquearle la tarjeta** a los `22.319` clientes buenos.

- **Brújula transferible a cualquier otro proyecto:**
  En cualquier problema real (fraude, diagnóstico médico, mantenimiento predictivo, cobros), **nunca aceptes el umbral por defecto `0,50` sin mirar estas curvas**. Pregunta siempre cuánto cuesta un Falso Positivo frente a un Falso Negativo; si el costo es muy asimétrico, una política escalonada (2 umbrales / 3 bandas) casi siempre supera a un corte binario rígido.

- **Trampa visual a evitar:** el azul marino intenso de cada casilla se pinta según el **porcentaje de su fila**, no según la cantidad de dinero perdida. Un `53,8 %` celeste abajo-izquierda (`6.292` fraudes escapados) puede representar mucho más daño económico que un número grande en otra casilla.
- **Decisión concreta en S6E11:** Fijar oficialmente los dos umbrales operativos `t₁ = 0,057` (Verde → Ámbar) y `t₂ = 0,253` (Ámbar → Roja).

---

### Bloque C · Gráficas para auditar el porqué del modelo y la entrega final (Figuras 09 y 10)

#### 4.10 Figura 09 — Interpretabilidad SHAP: importancia global y *Reason Codes* locales

![Figura 09 — Interpretabilidad SHAP: Señales Globales e Impacto Local por Transacción](../outputs/figures/09_shap_interpretability.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  Un modelo que solo escupe «`99 %` de fraude» sin decir por qué es una caja negra que ningún cliente tolera y que el **Artículo 22 del GDPR** (Capítulo 5) prohíbe usar a ciegas. Esta figura demuestra que abrimos la caja negra en dos niveles distintos: **qué pistas pesan más en todo el año (izquierda)** y **por qué motivo exacto el modelo alertó o aprobó UNA compra puntual (centro y derecha)**.
  - *Analogía (Estadísticas anuales de tránsito vs. el acta individual de una multa):*
    - El **panel izquierdo (Importancia Global)** es el informe anual de la policía de tránsito: dice *«en toda la ciudad, el exceso de velocidad y saltarse semáforos explican la mayoría de accidentes»* — te dice **cuánto pesa** cada pista en promedio, pero todavía no te dice si en un caso concreto empujó hacia fraude o hacia legítima.
    - Los **paneles central y derecho (Explicación Local)** son la **boleta individual** de dos compras reales: la línea vertical negra en **`0`** es el punto neutro de la balanza; las **barras rojas hacia la derecha (`+`)** son testigos que acusan fraude y las **barras azules hacia la izquierda (`-`)** son testigos que defienden al cliente.

- **Cómo se lee UN número concreto en español:**
  En el panel central (*Fraude real auditado, `Prob = 1,000`*), la primera barra dice **`cvv_retry_count = 2 → +3.83`**.
  - **Traducción directa:** en esta compra concreta el usuario falló el CVV `2` veces, y ese solo hecho sumó **`+3,83` puntos de convicción (en escala *log-odds*)** hacia fraude — no significa «`+3,83 %`», sino un empujón descomunal hacia la zona roja, reforzado enseguida por discrepancia de dirección (`+2,25`), país de IP distinto (`+2,13`), sin autenticación (`+1,49`) y uso de VPN (`+1,36`).
  - Ahora mira el panel derecho (*Compra legítima, `Prob = 0,0003`*): casi todas las barras son **azules hacia la izquierda** (`customer_age = 24` `-0,98`, `merchant_risk_score = 30,50` `-0,34`, `hours_since_last_txn = 1,15` `-0,23`, `is_new_merchant = 0` `-0,20`, `cvv_retry_count = 0` `-0,19`, `Groceries` `-0,18`). Todos los testigos calman la balanza y la compra pasa al instante.

- **La suma de las partes (dos hallazgos invisibles en cualquier otra gráfica):**
  1. **Comprobación del *Feature Engineering*:** las dos **barras púrpuras** en el panel izquierdo (`freq_customer_age` `#11` y `freq_hours_since_last_txn` `#15`) confirman visualmente que las pistas derivadas que diseñamos en el Capítulo 1 sí se ganaron un lugar en el Top 15 real del modelo.
  2. **Alerta ética y legal inesperada:** el panel izquierdo revela que **`customer_age` ocupa el puesto `#6`** (`0,409`). Si no hubiéramos mirado SHAP, nunca habríamos detectado a tiempo que el modelo se apoya fuertemente en la edad — un hallazgo que obliga a abrir la auditoría de equidad y DPIA del Capítulo 5 antes de pasar a producción.

- **Brújula transferible a cualquier otro proyecto:**
  - Cada vez que un modelo tome decisiones que afecten a personas (crédito, fraude, seguros, contratación, salud), exige siempre **dos vistas de SHAP**: la **global** (para auditar si se coló una variable sesgada o una fuga) y la **local** (para generar motivos legibles ante un reclamo humano).
  - Si en la vista local ves que una variable irrelevante o un identificador técnico (`id`, fecha de carga) lidera las barras rojas, detén el modelo: está aprendiendo atajos espurios.

- **Trampa visual a evitar:** dos errores clásicos: (1) leer `+3,83` como porcentaje (`3,83 %`) cuando está en **escala *log-odds***; y (2) confundir **asociación predictiva** con **causalidad física** (cumplir 71 años no convierte a nadie en defraudador; refleja que las bandas de estafa eligen con más frecuencia a adultos mayores como víctimas).
- **Decisión concreta en S6E11:** Adoptar `shap.TreeExplainer` como motor oficial de *Reason Codes* para el *call center* (Art. 22 GDPR) y abrir dictamen de Cumplimiento sobre `customer_age` en Fase 2.

---

#### 4.11 Figura 10 — Auditoría de `submission.csv`: superposición en `log10` y cola de alto riesgo

![Figura 10 — Verificación de Calidad y Calibración de outputs/submission.csv](../outputs/figures/10_submission_sanity_distribution.png)

- **El bosque (¿Para qué existe esta gráfica?) + Analogía cotidiana:**
  Llegamos al último paso del laboratorio: el modelo ya calificó las `299.984` compras nuevas de `test.csv`, donde **no tenemos las etiquetas reales** para saber si acertamos. Antes de entregar ese archivo (o antes de encender un modelo en producción), hacemos una última auditoría vital: *«¿Se rompió algo silenciosamente en el camino —una columna desordenada, una unidad cambiada o un bug en el preprocesador—?»*.
  - *Analogía (Superponer dos radiografías a contraluz):* Tomas la silueta completa de cómo puntuó el modelo durante sus exámenes validados (**relleno azul = OOF**) y colocas encima el contorno de cómo puntuó las compras nuevas (**contorno rojo = Test / Submission**). Si ambas poblaciones provienen del mismo universo y el código no tiene bugs, **el trazo rojo debe calcar casi milimétricamente la silueta azul**.

- **Cómo se lee UN número concreto en español:**
  Mira el Eje X del panel izquierdo en **`-2`**, muy cerca de la línea punteada negra (*Prior real train `1.67%`*):
  - **`0`** = `100 %` (`1,0`), **`-1`** = `10 %` (`0,1`), **`-2`** = **`1 %` (`0,01`)**, **`-3`** = `0,1 %` (`0,001`), **`-4`** = `0,01 %`. La tasa global de fraude (`1,67 %`) cae exactamente alrededor de **`-1,78`**.
  - Y mira el título superior: **`KS = 0.0033`**. Significa que la mayor distancia vertical entre las dos distribuciones acumuladas (azul y roja) es de apenas **`0,33` puntos porcentuales** — prácticamente indistinguibles.

- **La suma de las partes (por qué necesitamos DOS paneles aquí):**
  - El **panel izquierdo (`log10`)** revisa el bosque entero de punta a punta, desde las compras ultra seguras (`0,001 %`) hasta las de máximo riesgo (`100 %`).
  - El **panel derecho (`p ≥ 0,05`)** abandona la escala logarítmica y pone una lupa lineal exactamente sobre la **zona crítica donde el banco actúa** (Bandas Ámbar y Roja, del `5 %` al `100 %`). Que el contorno rojo vuelva a calcar cada escalón azul incluso bajo esa lupa confirma que el porcentaje de alertas en vivo será idéntico al que simulamos.

- **Brújula transferible a cualquier otro proyecto:**
  Si al hacer este mismo chequeo en otro proyecto ves el **contorno rojo corrido a la derecha o a la izquierda** del azul, o ves un pico gigante pegado a `0` o `1`, **detén la entrega de inmediato**: casi siempre revela un bug de ingeniería (orden de columnas distinto, faltó escalar una variable, unidades mezcladas como centavos vs. dólares) o un cambio brusco de población en producción (*Data Drift*, que luego vigilarás mes a mes con el **PSI** del Capítulo 6).

- **Trampa visual a evitar:** no alarmarte por los números negativos (`-5`, `-4`, `-3`, `-2`, `-1`) en el Eje X izquierdo: no existen probabilidades negativas; son simplemente los exponentes de potencias de 10 para poder ver todas las magnitudes en un solo vistazo.
- **Decisión concreta en S6E11:** Dar luz verde oficial al archivo `outputs/submission.csv` (`299.984` filas, `0` nulos, media `0,016641` frente al `0,016700` real) y establecer esta misma superposición como protocolo obligatorio antes de *Shadow Mode*.

---

> [!NOTE]
> ### `UNBOXED` · Key Takeaways — Capítulo 4: Jeroglíficos Estadísticos Traducidos al Español
>
> 1. **Primero el bosque, luego el árbol:** antes de leer ejes, pregúntate *qué duda real resuelve la gráfica* y traduce en voz alta un solo número concreto (como `10,00 %` en la Fig. 03 = *10 de cada 100 outliers son fraude*, nunca «el 10 % del archivo es outlier»).
> 2. **La suma de las partes revela lo que un panel solo esconde:** en la Fig. 03 los *outliers* + la asimetría justifican usar árboles sin borrar datos; en la Fig. 04 un mapa casi blanco confirma independencia y contrastarlo con ROC-AUC destapa la no linealidad; en la Fig. 07 *Precision-Recall* y *Calibración* muestran diferencias invisibles en ROC.
> 3. **Criterio transferible a cualquier otro proyecto:** ya sabes cuándo conservar vs. recortar *outliers*, cómo leer una correlación (`0,62` = misma familia con matices propios; `> 0,90` = alerta de redundancia o fuga) y cómo detectar bugs de entrega superponiendo OOF vs. Test (`Fig. 10`).
> 4. **De la matriz a la explicación (`Fig. 08` y `Fig. 09`):** comparar dos Matrices de Confusión da origen visual a la **Política de 3 Bandas**, mientras los paneles locales de **SHAP** traducen cada alerta a *Reason Codes* legibles para negocio, auditoría y GDPR.

---

## 5. Marco legal europeo: GDPR aplicado al fraude con tarjetas

Hasta aquí hemos visto que nuestro ensamble `7A` separa el fraude con enorme precisión (`ROC-AUC 0,94783`, `PR-AUC 0,51570`) y traduce sus probabilidades en una política bancaria de tres bandas. Pero en la banca real existe una pregunta tan importante como el rendimiento matemático: **¿es legal poner este modelo a decidir sobre el dinero de personas reales?**

Muchos proyectos técnicos mencionan «cumplimos con GDPR» como si fuera una pegatina decorativa al final de una presentación. En este capítulo vamos a abrir esa caja negra por completo: veremos **qué es realmente el GDPR (Reglamento UE 2016/679)**, qué cuatro piezas legales impactan directamente a un motor antifraude, cómo encajan **SHAP** y la **Política de 3 Bandas** como respuestas técnicas a la ley, y enfrentaremos con honestidad **el dilema ético-legal real** que apareció en nuestros propios datos con la variable `customer_age`.

---

### 5.1 Qué es el GDPR en palabras sencillas (sin jerga jurídica)

- **Tecnicismo ligero:** *Reglamento General de Protección de Datos (GDPR / RGPD, Reglamento UE 2016/679)*.
- **En palabras sencillas (Las reglas de convivencia cuando manejas información de otra persona):**
  Cuando pagas con tu tarjeta, tus datos transaccionales (dónde compras, cuánto gastas, a qué hora, desde qué ciudad) **no pertenecen al banco: te pertenecen a ti**. El banco solo tiene un permiso prestado y acotado para usarlos con fines legítimos. El GDPR establece las reglas de respeto que cualquier organización que trate datos de residentes en Europa debe cumplir —y se ha convertido en el estándar de referencia mundial que inspira leyes de privacidad en Latinoamérica, Reino Unido y varios estados de EE. UU.—.

> [!TIP]
> **Por qué te conviene entender esto aunque no seas abogado:** Si trabajas en datos, negocio o producto, conocer estos cuatro pilares te evita diseñar un modelo brillante en laboratorio que el área de Cumplimiento (*Compliance*) tumbe en cinco minutos antes de salir a producción.

![Mapa GDPR Aplicado al Motor Antifraude S6E11](../assets/diagrams/04-gdpr-motor-antifraude.svg)

---

### 5.2 Artículo 5: Minimización, limitación de finalidad e integridad

El **Artículo 5** define los principios básicos que rigen todo tratamiento de datos personales. Tres de ellos aterrizan directamente en nuestras decisiones técnicas del Capítulo 1:

1. **Minimización de datos (`Art. 5.1.c`):** *«No recojas ni guardes más datos personales de los estrictamente necesarios para tu objetivo».*
   - **Analogía:** Si un portero solo necesita comprobar que eres mayor de 18 años para dejarte entrar, no tiene por qué fotocopiar tu historial médico ni tu dirección postal.
   - **En nuestro proyecto:** Realizamos una auditoría explícita verificando **`0` datos de identificación personal real (`PII`)** —ni nombres, ni correos, ni números reales de tarjeta (*PAN*), ni domicilios— y aplicamos disciplina empírica para conservar únicamente las **34 señales que demostraron aportar valor** en validación cruzada, descartando variables redundantes o ruidosas.
2. **Limitación de la finalidad (`Art. 5.1.b`):** *«Si recogiste datos para proteger al cliente contra el fraude, no los recicles a escondidas para otro propósito».*
   - **En un banco real:** El puntaje de fraude y señales como `used_vpn` o `cvv_retry_count` se utilizan exclusivamente para proteger pagos. Reciclar silenciosamente ese perfil para encarecerle un seguro al cliente o enviarle publicidad no solicitada violaría directamente este principio.
3. **Exactitud, integridad y confidencialidad (`Art. 5.1.d` y `5.1.f`):** *«Los datos deben mantenerse precisos, trazables y protegidos frente a alteraciones o filtraciones».*
   - **En nuestro proyecto:** Aquí cobran sentido corporativo el contrato estricto de tipos de **Apache Parquet**, la verificación de `0` duplicados/`0` nulos y el manifiesto criptográfico **`SHA-256`** sobre `data.tar.xz` (`6/6` coincidencias exactas).

---

### 5.3 Artículo 6 y Considerando 47: ¿puede el banco analizar mis compras sin pedirme permiso cada vez?

Esta es una duda muy común entre estudiantes y perfiles no técnicos: *«Si el GDPR protege mis datos, ¿por qué mi banco analiza mis compras en tiempo real sin mostrarme un botón de "Acepto" antes de cada pago?»*

- **La respuesta legal concreta:** El consentimiento es solo **una de seis bases legales** contempladas en el **Artículo 6**. En prevención de fraude bancario operan tres bases mucho más sólidas que un clic de consentimiento (un estafador jamás haría clic en *"acepto que analicen si soy un ladrón"*):
  1. **Ejecución de un contrato (`Art. 6.1.b`):** Al contratar una tarjeta, el banco se compromete a custodiar tus fondos y procesar pagos seguros.
  2. **Obligación legal (`Art. 6.1.c`):** Normativas europeas de pagos como **PSD2** (*Strong Customer Authentication*) obligan a los emisores a monitorizar transacciones para detectar fraude.
  3. **Interés legítimo (`Art. 6.1.f` + Considerando 47):** El propio texto oficial del GDPR dedica una frase explícita en su **Considerando (*Recital*) 47** a nuestro tema: *«El tratamiento de datos personales estrictamente necesario para la prevención del fraude constituye también un interés legítimo del responsable del tratamiento»*.
- **Qué límite impone:** La palabra clave es **«estrictamente necesario»**. Que el banco tenga interés legítimo para prevenir fraude **no** es un cheque en blanco: las medidas deben ser proporcionales y respetar los derechos del cliente.

---

### 5.4 Artículo 22: El corazón del problema — Decisiones automatizadas, SHAP y la Banda Ámbar

Si solo pudieras recordar un artículo del GDPR en toda tu vida profesional trabajando con inteligencia artificial, recuerda el **Artículo 22**.

- **Tecnicismo ligero:** *Decisiones individuales automatizadas, incluida la elaboración de perfiles (`Art. 22`, en conjunto con `Art. 13.2.f`, `14.2.g` y `15.1.h`)*.
- **En palabras sencillas (El derecho a no ser juzgado en silencio por una máquina):**
  El Artículo 22 parte de una idea profundamente humana: **ninguna persona debería sufrir una consecuencia importante (como que le bloqueen el acceso a su propio dinero) por la decisión puramente automática de un algoritmo sin poder entender qué ocurrió ni pedir que otro ser humano lo revise.**
- **Cómo funciona exactamente en prevención de fraude (`Art. 22.2` y `22.3`):**
  1. La ley **sí permite** usar motores automatizados de fraude cuando son necesarios para ejecutar el contrato de la tarjeta (`22.2.a`) o están respaldados por normativa de prevención de fraude (`22.2.b`) —sería físicamente imposible que una persona revisara a mano millones de pagos por minuto en `< 50 ms`—.
  2. **Pero a cambio exige tres salvaguardas obligatorias (`Art. 22.3` + transparencia de la lógica aplicada):**
     - **Derecho a intervención humana (*Human-in-the-Loop*):** si un cliente legítimo cae en un bloqueo, debe existir un canal real donde un analista humano con autoridad pueda revisar el caso y revertir la decisión.
     - **Derecho a expresar su punto de vista e impugnar la decisión.**
     - **Información significativa sobre la lógica aplicada:** no significa entregarle el código fuente ni fórmulas matemáticas de *log-odds* a un cliente; significa poder darle **motivos comprensibles, verídicos y específicos** de por qué se activó la alerta.

#### Cómo responde nuestra arquitectura a las exigencias del Artículo 22

Aquí ves por qué dos decisiones técnicas que tomamos en capítulos anteriores tienen en realidad un enorme valor jurídico:

| Exigencia del Artículo 22 | Cómo lo resuelve nuestro proyecto S6E11 |
| :--- | :--- |
| **Minimizar bloqueos automáticos adversos** | Nuestra **Política de 3 Bandas** no rechaza ciegamente al 5 % más riesgoso. En la **Banda Ámbar (`0,057 ≤ p̂ < 0,253` · `3,62 %` del tráfico)**, en lugar de bloquear la compra, le devuelve el control al cliente mediante un reto *step-up* (biometría, app *push* u OTP). El bloqueo duro (Banda Roja) queda acotado a solo el **`1,38 %`** del tráfico, dejando sin bloqueo automático al **`99,4 %`** de las compras legítimas. |
| **Explicar la lógica de forma significativa** | Con **`shap.TreeExplainer` (`Fig. 09`)**, cada alerta genera **códigos de motivo locales (*Reason Codes*)** en `< 1 s`. En el fraude auditado (`Prob = 1,000`), el analista ve al instante los detonantes reales (`2` reintentos de CVV `+3,83`, discrepancia facturación/envío `+2,25`, país de IP distinto `+2,13`, sin autenticación `+1,49`, VPN `+1,36`), nunca una respuesta vacía del tipo *"el sistema dijo 99 %"*. |
| **Habilitar revisión humana real** | En la matriz **RACI** del reporte corporativo, Operaciones / Call Center gestiona las alertas de Banda Roja apoyado en esos *Reason Codes* y retroalimenta etiquetas reales al equipo de Riesgos. |

> [!WARNING]
> **Matiz práctico importante en seguridad antifraude:** El derecho a transparencia **no** obliga al banco a revelarle a un atacante el umbral exacto (`t = 0,253`) ni las reglas precisas de evasión (lo que pondría en peligro la seguridad del sistema y los derechos de otros clientes). Se informa de forma clara y honesta sobre los factores de riesgo activados (por ejemplo: *"verificación de seguridad por ubicación inusual y reintentos de código CVV"*) sin entregarle un manual de hackeo al defraudador.

---

### 5.5 Artículo 35 (DPIA) y el dilema ético-legal real de `customer_age`

#### ¿Qué es una DPIA (*Evaluación de Impacto relativa a la Protección de Datos*)?
Cuando un banco planea desplegar un sistema que evalúa automáticamente a cientos de miles o millones de personas con potencial impacto financiero, el **Artículo 35 del GDPR** exige realizar una **DPIA** *antes* de encender el sistema en producción.

- **Analogía cotidiana (El estudio de impacto ambiental antes de construir una represa):** Antes de abrir la compuerta, un equipo multidisciplinario (Riesgos, Tecnología y el Delegado de Protección de Datos — *DPO*) documenta por escrito: *qué datos entran, qué podría salir mal para las personas, si existe una alternativa menos invasiva y qué controles técnicos mitigan cada riesgo*.

#### El caso real más valiente de nuestro proyecto: ¿qué hacemos con `customer_age`?

En el Capítulo 1 y en la **Figura 09 (SHAP)** descubrimos un dato incómodo pero completamente real dentro de las `699.960` transacciones: **`customer_age` ocupa el puesto `#6` en importancia global SHAP (`0,409`)**, porque la tasa de fraude pasa de **`0,41 %`** en clientes de 18–25 años a **`2,82 %`** en mayores de 75 años (**casi 7× más incidencia**).

Un enfoque puramente mecánico diría: *«¡Genial, sube el ROC-AUC, dejémosla tal cual y bloqueemos más seguido a los mayores de 70 años!»*. Un enfoque profesional con conciencia legal y ética se detiene y pregunta:

- **¿Por qué aparece ese patrón?** No porque las personas mayores cometan más delitos, sino porque son **víctimas más frecuentes de ingeniería social y estafas dirigidas**.
- **¿Qué riesgo legal y ético se dispara?** Usar la edad directamente para **denegar o bloquear automáticamente** pagos en Banda Roja puede generar un **impacto dispar / trato discriminatorio por edad**, chocando con el principio de **lealtad (*fairness*)** del `Art. 5.1.a` del GDPR y con las normas de protección al consumidor financiero.
- **Cómo proponemos resolverlo con rigor (documentado en la Fase 2 del proyecto):**
  1. **Dictamen obligatorio de Cumplimiento / Legal** dentro de la DPIA antes de pasar a producción.
  2. **Entrenar un modelo retador (*challenger*) sin variables demográficas:** cuando el banco conecte el historial propio de cada tarjeta (`card_id` — desviación de gasto en 30 días, comercios habituales), es muy probable que el comportamiento real absorba gran parte de la señal sin depender de la edad.
  3. **Uso estrictamente protector (nunca punitivo):** si Cumplimiento autoriza conservar una señal de vulnerabilidad etaria, **prohibir que empuje bloqueos duros** y destinarla exclusivamente a medidas benignas de protección al cliente (como avisos claros contra estafas telefónicas o confirmaciones amables antes de transferencias inusuales).

---

> [!NOTE]
> ### `UNBOXED` · Key Takeaways — Capítulo 5: GDPR Aplicado al Fraude
>
> 1. **El GDPR no prohíbe usar *Machine Learning* antifraude:** el **Art. 6 y el Considerando 47** reconocen explícitamente la prevención del fraude como interés legítimo y protección contractual —siempre bajo necesidad estricta y proporcionalidad.
> 2. **Minimización e integridad (`Art. 5`):** auditar `0` PII real, podar variables que no aportan valor y sellar datos con Parquet + `SHA-256` es privacidad desde el diseño.
> 3. **Artículo 22 en acción:** combinar **SHAP (*Reason Codes* comprensibles)** con la **Banda Ámbar (*step-up* humano)** evita bloqueos ciegos e inexplicables y habilita la intervención humana real.
> 4. **Ética por encima de una décima de métrica (`Art. 35 DPIA` y `customer_age`):** detectar que una variable demográfica pesa mucho (`#6` en SHAP) obliga a auditar equidad, probar modelos retadores sin edad y jamás usar la vulnerabilidad de un adulto mayor para castigar su acceso financiero.

---

## 6. Marco regulatorio bancario: Fed SR 11-7 (*Model Risk Management*)

Si el **GDPR** (Capítulo 5) protege los derechos de las personas frente a los algoritmos, **SR 11-7** protege al banco, a sus clientes y al sistema financiero frente a **confiar a ciegas en un modelo defectuoso o caducado**.

Para alguien que entra por primera vez al mundo financiero, escuchar *«esto debe cumplir SR 11-7»* suena a burocracia impenetrable. Sin embargo, su lógica es tan sensata y cotidiana como las normas de seguridad de la aviación comercial. Vamos a desarmarlo pieza por pieza y conectarlo con nuestro proyecto de fraude.

---

### 6.1 Qué es SR 11-7 y qué significa realmente «Riesgo de Modelo»

- **Tecnicismo ligero:** *Supervisory Guidance on Model Risk Management* (**SR 11-7** de la Reserva Federal de EE. UU. y **OCC 2011-12**, publicada en abril de 2011 tras la crisis financiera de 2008). Aunque nació en Estados Unidos, hoy es el estándar de referencia mundial que guía las auditorías de riesgo de modelos en bancos de Europa, Latinoamérica y Asia.
- **En palabras sencillas (El manual de vuelo y mantenimiento de una aerolínea):**
  Antes de 2008, muchas entidades trataban sus modelos cuantitativos como oráculos infalibles: se construían en un departamento cerrado, nadie ajeno al equipo cuestionaba sus supuestos y seguían corriendo en piloto automático aunque el mercado cambiara radicalmente. **SR 11-7** impuso la disciplina aeronáutica a la banca: ningún avión (modelo) despega con pasajeros reales sin diseño documentado, inspección independiente por mecánicos que no lo fabricaron, vuelos de prueba progresivos y alertas vivas en la cabina mientras está en el aire.
- **Las dos caras del «riesgo de modelo» según SR 11-7:**
  1. **El modelo tiene errores fundamentales:** fuga de datos (*data leakage*), sobreajuste (*overfitting* como vimos en LightGBM por defecto), bugs en el código o datos corruptos.
  2. **El modelo se usa mal o fuera de su terreno:** por ejemplo, usar probabilidades descalibradas para decidir bloqueos por monto, o seguir operando un motor entrenado hace dos años cuando los estafadores ya cambiaron completamente de táctica.

---

### 6.2 Los 3 pilares de SR 11-7 aterrizados en nuestro proyecto S6E11

Toda la guía SR 11-7 se sostiene sobre **tres pilares claros**. Aquí puedes ver cómo cada decisión de nuestro repositorio responde directamente a ellos:

![Marco Fed SR 11-7: Los 3 Pilares y las 5 Fases hacia Producción Bancaria](../assets/diagrams/05-sr11-7-gobierno-bancario.svg)

#### Pilar 1 · Desarrollo, implementación y uso sólidos
SR 11-7 exige que quien construye el modelo demuestre por escrito **de dónde vienen los datos, por qué eligió esa arquitectura, qué descartó y dónde están sus límites**, además de evitar diferencias entre lo que se entrena en laboratorio y lo que corre en producción (*training-serving skew*).

- **Evidencia en S6E11:** auditoría de datos limpia (`0` nulos, `0` duplicados, deriva `≤ 0,0052σ`), conservación empírica de *outliers*, transformador encapsulado `FraudFoldPreprocessor` con imputación defensiva, semilla fija `SEED = 42`, empaquetado verificado con `SHA-256`, tabla honesta de **qué funcionó y qué NO funcionó** y declaración abierta de las 5 limitaciones del prototipo.

#### Pilar 2 · Validación independiente y *Effective Challenge* (el concepto estrella)
- **Tecnicismo ligero:** *Effective Challenge* (desafío efectivo independiente).
- **En palabras sencillas (No te puedes corregir tu propio examen final):**
  En SR 11-7, el equipo que diseñó el modelo **no puede ser quien le dé el visto bueno definitivo para producción**. Un segundo equipo independiente —con conocimiento técnico real y autoridad para decir «No pasa»— somete al modelo a tres pruebas:
  1. **Solidez conceptual (*Conceptual Soundness*):** cuestiona las decisiones de diseño (*«¿por qué `max_depth = 2`?, ¿realmente `40/40/20` en log-odds supera al Meta-Stacking?, ¿es aceptable usar `customer_age`?»*).
  2. **Monitoreo continuo (*Ongoing Monitoring*):** revisa si las variables, la latencia y las predicciones se mantienen estables al cambiar los lotes.
  3. **Análisis de resultados (*Outcomes Analysis*):** contrasta lo que el modelo predijo con los contracargos reales que llegaron semanas después (*backtesting* en datos futuros *Out-of-Time*, y comparación constante contra un modelo retador).

#### Pilar 3 · Gobernanza, políticas y controles
Un modelo excelente sin dueño claro termina abandonado en un servidor. El tercer pilar exige un **inventario oficial de modelos**, políticas claras de aprobación por etapas (*Stage-Gates*), control de versiones y una división nítida de responsabilidades (**Matriz RACI**).

---

### 6.3 Del laboratorio a la banca real: las 5 Fases (*Stage-Gates*) traducidas sin jerga

En banca nunca se pasa de un cuaderno Jupyter (`Fase 1`) a bloquear el 100 % de las tarjetas de un país el lunes por la mañana. Se avanza cruzando puertas de aprobación objetivas (**Stage-Gates *Go / No-Go***) que incorporan tres mecanismos de seguridad muy inteligentes:

- ***Out-of-Time (OOT) Backtest* (Fase 2):** en vez de mezclar meses al azar, entrenas con meses pasados y evalúas en **los 3 meses siguientes** que el modelo nunca vio, sumando historial por tarjeta (`card_id`), costos reales del banco y nuevos retadores como **CatBoost**.
- ***Shadow Mode* — Modo Sombra (Fase 3):** el ensamble se compila a motores ultrarrápidos (**ONNX / Treelite**) conectados a un *Feature Store* para responder en **`< 50 ms` (P99)** y puntúa el **100 % de las compras reales en vivo, pero en silencio, sin bloquear a nadie**. Es exactamente como un copiloto en entrenamiento: registra todas sus decisiones para verificar que funciona perfecto en condiciones reales antes de tocar los controles.
- ***Canary Deployment* — Despliegue Canario (Fase 4):** inspirado en los canarios que avisaban a los mineros ante un escape de gas. La Política de 3 Bandas se enciende primero solo sobre el **`5 %`** del tráfico real; si todo va bien sube al **`25 %`**; y únicamente tras confirmar reducción real de pérdidas en USD sin disparar rechazos falsos llega al **`100 %`**.
- ***Champion-Challenger* (Fase 5):** el modelo titular en producción (*Champion*) compite permanentemente en sombra contra un retador más fresco (*Challenger*). Si las tácticas de fraude cambian y el retador demuestra ser mejor, releva al titular bajo control formal.

| Fase | Horizonte | Qué ocurre en palabras sencillas | Puerta objetiva de paso (*Go / No-Go*) |
| :--- | :---: | :--- | :--- |
| **Fase 1 *(Completada)*** | Cerrada | PoC validada en 5 folds, Parquet, ensamble `7A`, SHAP y entrega verificada. | ROC-AUC `0,94783`, PR-AUC `0,51570`, `0` fugas, `100 %` *sanity checks*. |
| **Fase 2 · Calibración real** | Sem. 1–4 | Sumar `card_id` (historial 1h/24h/30d), GPU + **CatBoost**, costos reales y auditoría de `customer_age`. | Batir al motor actual en PR-AUC y beneficio neto sobre **OOT de 3 meses** + dictamen de Cumplimiento. |
| **Fase 3 · *Shadow Mode*** | Sem. 5–8 | Compilar a ONNX/Treelite, conectar *Feature Store* y puntuar 100 % en sombra sin bloquear clientes. | Latencia P99 **`< 50 ms`**, error técnico `< 0,01 %`, **`PSI < 0,10`** y calibración consistente. |
| **Fase 4 · *Canary* 3 Bandas** | Sem. 9–12 | Activación gradual (`5 % → 25 % → 100 %`) con prueba A/B y formación de analistas. | Menor pérdida en USD manteniendo *false declines* dentro del techo aprobado por Medios de Pago. |
| **Fase 5 · MRM continuo** | Permanente | Tableros semanales, recalibración, validación independiente anual y ciclo *Champion-Challenger*. | SLAs cumplidos, bitácora de auditoría activa y reentrenamiento oportuno ante deriva. |

---

### 6.4 Quién responde por qué: la Matriz RACI sin burocracia

Una **Matriz RACI** evita que en una crisis nadie sepa quién decide. Usa cuatro letras muy simples (piensa en una cocina profesional):

- **`R` (Responsable):** quien ejecuta el trabajo con sus manos *(el chef que cocina el plato)*.
- **`A` (Aprobador / *Accountable*):** quien firma y responde por el resultado final *(el jefe de cocina que autoriza que salga a mesa)*.
- **`C` (Consultado):** especialista al que se escucha antes de decidir.
- **`I` (Informado):** área a la que se notifica el resultado.

| Frente de trabajo | Ciencia de Datos | Riesgo Antifraude | Ingeniería / Pagos | Cumplimiento / Legal | Operaciones / Call Center |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Diseño de variables, entrenamiento y calibración | **R** | **A** | C | I | I |
| Umbrales de 3 bandas y techo de fricción | C | **A / R** | I | C | C |
| Revisión legal (GDPR, Art. 22, uso de `customer_age`) | C | C | I | **A / R** | I |
| Latencia `< 50 ms`, *Feature Store* y despliegue *Canary* | C | I | **A / R** | I | I |
| Gestión de alertas Banda Roja y etiquetas reales | I | **A** | I | I | **R** |

> [!IMPORTANT]
> **Por qué esta separación es la esencia de SR 11-7:** Fíjate en quién tiene la **`A`** (aprobación final) en cada fila. Ciencia de Datos construye el modelo (`R`), pero **Riesgo Antifraude** aprueba los umbrales de negocio, **Cumplimiento** tiene poder de veto sobre GDPR y equidad (`customer_age`), e **Ingeniería** aprueba que soporte `< 50 ms` sin caerse. Ningún área se aprueba a sí misma.

---

### 6.5 Vigilar al modelo en el aire: *Data Drift*, *Concept Drift* y las 5 alertas vivas

A diferencia de un puente de acero que apenas cambia de un mes a otro, **el fraude es un juego adversarial del gato y el ratón**. Aunque en nuestro dataset la deriva entre entrenamiento y prueba fue prácticamente nula (`< 0,006σ`), en un banco real los modelos envejecen por dos fenómenos:

- ***Data Drift* (deriva de datos):** cambia el comportamiento habitual de las entradas (por ejemplo, en Black Friday o Navidad el monto promedio y la velocidad de compra suben para clientes completamente legítimos).
- ***Concept Drift* (deriva del concepto de fraude):** los atacantes descubren nuestras defensas e inventan rutas nuevas (nuevos comercios pantalla o ataques automatizados con IA distinta).

Para detectarlo antes de perder dinero, SR 11-7 y nuestro reporte corporativo definen **cinco signos vitales continuos**:

1. **Estabilidad poblacional (`PSI`):** `< 0,10` operación normal; `0,10–0,25` diagnóstico semanal; **`> 0,25` dispara recalibración o reentrenamiento inmediato** (incluyendo recalcular las tablas de *Frequency Encoding*, que envejecen si cambia el volumen del portafolio).
2. **Calibración real vs. predicha:** seguimiento semanal del *Brier Score* y de la razón `Fraude Real / Fraude Esperado` por decil (alerta inmediata si se desvía más de **`±15 %`**).
3. **Eficacia real en fraude (`PR-AUC` y Recall en USD):** evaluado en ventanas móviles de **30 a 60 días**, que es el tiempo real que tardan los tarjetahabientes y bancos en reportar y confirmar un contracargo.
4. **Fricción comercial:** vigilancia diaria de la tasa de rechazos falsos (*False Decline Rate*) y del porcentaje de clientes que abandonan la compra cuando reciben un reto *step-up* en Banda Ámbar.
5. **Salud de ingeniería:** latencia P95/P99 (`< 50 ms`), llegada inesperada de valores vacíos (amortiguada por nuestra imputación defensiva) y disponibilidad continua del servicio de *Reason Codes* SHAP.

---

> [!NOTE]
> ### `UNBOXED` · Key Takeaways — Capítulo 6: Gobierno Bancario (SR 11-7)
>
> 1. **SR 11-7 es el manual de seguridad aérea de la banca:** evita volar a ciegas con modelos que contengan errores o hayan quedado desactualizados ante nuevos ataques.
> 2. **Tres pilares indivisibles:** desarrollo sólido y reproducible (`SEED=42`, `SHA-256`, cero fugas), **validación independiente (*Effective Challenge*)** donde nadie se aprueba su propio modelo, y gobernanza con matriz **RACI**.
> 3. **Despegue progresivo sin arriesgar a los clientes:** primero **OOT** en meses futuros (Fase 2), luego **Shadow Mode** en silencio a `< 50 ms` (Fase 3), después **Canary** `5 % → 25 % → 100 %` (Fase 4) y finalmente competencia continua **Champion-Challenger** (Fase 5).
> 4. **Los modelos envejecen:** vigilar **PSI (`> 0,25`)**, desviación de calibración (`±15 %`), contracargos maduros (30–60 días) y fricción comercial mantiene vivo y rentable el sistema en producción.

---

## 7. Semáforo de criterio práctico, limitaciones honestas y glosario bilingüe

Llegaste al último capítulo. A estas alturas ya recorriste toda la historia del proyecto —desde una compra cotidiana con tarjeta hasta los ensambles *log-odds*, las 10 gráficas de 300 DPI, el **GDPR** y **Fed SR 11-7**— sin tener que memorizar código ni fórmulas pesadas.

Este cierre cumple el objetivo más práctico de la metodología **Zero-Black-Box**: darte una brújula clara para decidir **qué es innegociable**, **qué limitaciones reales debes reconocer con honestidad frente a un comité** y un **glosario de bolsillo** para tus conversaciones con equipos técnicos, de riesgos o legales.

---

### 7.1 Semáforo de criterio práctico: qué importa muchísimo y qué puedes delegar

No todas las piezas técnicas merecen el mismo nivel de atención de un perfil de negocio, riesgos, auditoría o de un estudiante. Usa este semáforo para enfocar tu criterio donde realmente se juega el éxito o el fracaso del proyecto:

| Nivel de atención | Decisiones y conceptos del proyecto | Por qué se ubica aquí |
| :--- | :--- | :--- |
| **🔴 Innegociable**<br>*(Nunca lo cedas ni lo pases por alto)* | • **No medir fraude con *Accuracy*** (`98,33 %` es una trampa en `58,88 : 1`).<br>• **No borrar *outliers* a ciegas** (aquí multiplican el fraude hasta `10,6×`).<br>• **Cero fuga de datos (*data leakage*)** al escalar o crear variables.<br>• **Conservar probabilidades calibradas** (sin SMOTE ciego) para calcular pérdidas en USD.<br>• **Explicabilidad SHAP + intervención humana (`Art. 22 GDPR`)** y **no discriminar por edad (`customer_age`)**.<br>• **Validación independiente (*Effective Challenge*, SR 11-7)** antes de bloquear tráfico real. | Un solo error en cualquiera de estos puntos invalida el modelo, genera pérdidas directas, daña clientes legítimos o expone al banco a sanciones regulatorias. |
| **🟡 Conviene entenderlo**<br>*(Te da criterio en comités y reuniones)* | • **Política de 3 Bandas** (Verde `< 0,057`, Ámbar *step-up* `0,057–0,253`, Roja `≥ 0,253`).<br>• **Por qué `max_depth = 2` venció a árboles profundos** (evitar memorizar ruido).<br>• **Diferencia entre *p-value* y tamaño de efecto (`V de Cramér`)** en bases grandes.<br>• **Cómo leer ROC, Precision-Recall, Matriz de Confusión y SHAP local (`Fig. 07–09`)**.<br>• **Despliegue gradual (*Shadow Mode* → *Canary*) y alertas vivas (`PSI > 0,25`)**. | No necesitas programarlos, pero entenderlos te permite hacer las preguntas correctas, detectar promesas vacías y liderar la conversación entre áreas. |
| **🟢 Delega sin culpa**<br>*(Detalle interno del equipo técnico)* | • Compresión binaria *Snappy* interna de Apache Parquet o sintaxis exacta de *downcasting*.<br>• Fórmulas exactas de regularización L1/L2 (`reg_alpha = 2,0`, `reg_lambda = 10,0`) o el optimizador `lbfgs`.<br>• Diferencias internas de C++ entre *leaf-wise* (LightGBM) y *depth-wise* (XGBoost).<br>• Compilación técnica a `ONNX / Treelite` para bajar la latencia por debajo de `50 ms`. | Son decisiones especializadas de ingeniería que el equipo de Datos y MLOps resuelve con estándares probados; tú solo necesitas auditar sus resultados medibles. |

---

### 7.2 Transparencia científica y bancaria: las 5 limitaciones honestas de esta Fase 1

En la filosofía **Zero-Black-Box** (y bajo el Pilar 1 de **SR 11-7**), ocultar lo que un proyecto **todavía no resuelve** es una mala práctica. Este repositorio completa con sobresaliente la **Fase 1 (Prueba de Concepto Validada)**, pero antes de operar dinero real en un banco debemos mirar de frente cinco limitaciones reales ya documentadas:

1. **Sin historial propio por tarjeta (`card_id`) y origen sintético (S6E11):**
   Cada fila del dataset actual se comporta como una transacción independiente sin identificador persistente de tarjeta o titular. En un banco real, gran parte del poder predictivo viene del **historial secuencial del propio cliente** (por ejemplo, comparar la compra actual frente al promedio de los últimos 30 días *de esa misma tarjeta* o ver si hace diez minutos compró físicamente en otra ciudad). Incorporar `card_id` es el paso central de la Fase 2.
2. **Matriz de costos financieros aún ilustrativa (proxy `$15 / FP`):**
   El beneficio neto simulado (`$637.937` en `t = 0,109`) asumió un costo ilustrativo de `$15 USD` por cada alerta sobre cliente legítimo y una pérdida del `100 %` del monto en cada fraude no detectado. En producción debe calibrarse con cifras contractuales reales: tasa de recuperación de contracargos, costo real de *call center*, abandono por rechazo falso (*churn*) y rentabilidad por gama de tarjeta (Clásica vs. Black/Private).
3. **Riesgo regulatorio y de equidad en `customer_age` (`#6` en SHAP):**
   Como analizamos en el Capítulo 5, el modelo detecta que los adultos mayores sufren casi `7×` más estafas. Usar la edad para **bloquear automáticamente** pagos podría activar restricciones de trato justo/no discriminación; requiere dictamen de Cumplimiento, prueba de un modelo retador sin variables demográficas y, en caso de mantenerse, uso exclusivamente protector (nunca punitivo).
4. **Sin prueba de latencia en vivo (`< 50 ms`) ni GPU / `CatBoost`:**
   El cuaderno se ejecutó en lote sobre 2 vCPUs (`41,7` minutos totales) sin GPU ni `CatBoost` instalado. Antes de autorizar compras en tiempo real hay que compilar el ensamble (`ONNX / Treelite`), conectarlo a un *Feature Store* de baja latencia y verificar `P99 < 50 ms` bajo estrés real.
5. **Deriva adversarial en el mundo real (*Concept Drift*):**
   Aunque aquí entrenamiento y prueba presentan deriva casi nula (`< 0,006σ`), en la calle los defraudadores adaptan sus ataques en cuestión de semanas. Además, nuestras tablas de *Frequency Encoding* deben recalcularse con ventanas móviles controladas para que su señal no caduque al cambiar los volúmenes del portafolio.

---

### 7.3 Glosario bilingüe completo (Negocio y Legal ↔ Ciencia de Datos y Riesgo)

Guarda esta tabla como referencia rápida cada vez que leas un informe de riesgo, una auditoría o una conversación con equipos de ingeniería:

| Término técnico / regulatorio | Traducción directa a lenguaje claro |
| :--- | :--- |
| ***Accuracy* (Exactitud)** | Porcentaje total de aciertos. En fraude (`1,67 %`) es engañosa porque aprobar todo a ciegas da `98,33 %` mientras pierdes todo el dinero. |
| **Apache Parquet** | Formato binario de almacenamiento por columnas que comprime datos, conserva tipos exactos y acelera la lectura (`-88,5 %` RAM y `24,2×` aquí). |
| **Artículo 22 (GDPR)** | Norma europea que protege a las personas frente a decisiones puramente automatizadas con impacto serio, exigiendo explicación significativa e intervención humana. |
| ***Baseline*** | Primer modelo sencillo y transparente (aquí Regresión Logística) que fija la vara mínima que cualquier algoritmo más complejo debe superar. |
| ***Brier Score*** | Medida de calibración (`0` = perfección; `0,01094` aquí): evalúa qué tan cerca están las probabilidades predichas de la realidad observada. |
| **Calibración probabilística** | Propiedad de un modelo honesto: cuando predice `30 %` de riesgo, alrededor de 3 de cada 10 casos en ese grupo son realmente fraude. |
| ***Canary Deployment*** | Despliegue gradual de un modelo en producción (`5 % → 25 % → 100 %` del tráfico) para detectar cualquier problema con exposición mínima. |
| ***Card Testing*** | Táctica fraudulenta consistente en hacer compras diminutas (`$1–$9`) para probar si una tarjeta robada sigue activa antes de vaciar el cupo. |
| ***Champion-Challenger*** | Práctica bancaria donde el modelo titular en producción (*Champion*) compite permanentemente en sombra contra un modelo retador (*Challenger*). |
| ***Concept Drift* / *Data Drift*** | Envejecimiento del modelo: *Data Drift* ocurre cuando cambian los hábitos de compra; *Concept Drift* cuando los atacantes cambian sus tácticas de fraude. |
| ***Data Leakage* (Fuga de datos)** | Error grave donde información del examen (validación/prueba) o del futuro se cuela en el entrenamiento, inflando falsamente los resultados. |
| ***Downcasting*** | Ajustar el tamaño en memoria de cada columna al rango real que necesita (ej. guardar la hora `0–23` en 1 byte en vez de 8) sin perder precisión útil. |
| **DPIA (`Art. 35 GDPR`)** | Evaluación de Impacto en Protección de Datos: análisis obligatorio previo a producción para detectar y mitigar riesgos sobre derechos de las personas. |
| ***Early Stopping*** | Freno automático que detiene el entrenamiento de árboles en cuanto dejan de mejorar en validación, evitando que memoricen ruido. |
| ***Effective Challenge* (SR 11-7)** | Desafío efectivo: principio bancario por el cual un equipo independiente y con autoridad revisa y cuestiona el modelo antes de aprobarlo. |
| **Ensamble (*Ensemble*)** | Combinación de varios modelos distintos (aquí `40 % LightGBM + 40 % XGBoost + 20 % HistGradientBoosting`) para cancelar errores individuales y ganar estabilidad. |
| **Falso Positivo (`FP`) / *False Decline*** | Compra completamente legítima que el sistema alerta o bloquea por error, generando fricción y riesgo de que el cliente deje de usar la tarjeta. |
| ***Feature Engineering*** | Creación de nuevas variables útiles (aquí 8 frecuencias empíricas y 2 pistas de centavos) que ayudan al modelo a ver patrones más claros. |
| ***Frequency Encoding*** | Reemplazar o acompañar un valor con la frecuencia con la que aparece en entrenamiento: distingue valores habituales de valores inusuales. |
| **GBDT** | *Gradient Boosted Decision Trees*: familia de modelos donde cientos de árboles pequeños trabajan en cadena corrigiendo los errores del anterior. |
| **GDPR / RGPD** | Reglamento General de Protección de Datos de la Unión Europea (`UE 2016/679`), referencia global de privacidad, minimización y transparencia algorítmica. |
| **IQR / *Outlier*** | Rango Intercuartílico y valores extremos fuera de lo habitual. En fraude bancario, los extremos suelen ser la huella del ataque (hasta `10,6×` más riesgo). |
| **KS (Kolmogorov-Smirnov)** | Prueba que mide la mayor diferencia entre dos distribuciones de puntajes (`0,00330` entre OOF y test aquí = consistencia casi perfecta). |
| ***Lift*** | Cuántas veces más concentrado está el fraude dentro de un grupo alertado frente al promedio de la cartera (ej. `14,4×` en el Top 5 %). |
| ***Log-Odds* (`Logit`)** | Escala abierta de «puntos de convicción» equivalente al logaritmo de las razones de momios; permite combinar probabilidades extremas sin aplastarlas. |
| ***LogLoss*** | Métrica de calidad probabilística (menor es mejor; `0,04527` aquí) que castiga con fuerza estar muy seguro y equivocarse. |
| **Matriz de Confusión** | Tabla 2×2 que cruza la realidad (filas) contra la predicción del modelo (columnas), mostrando aciertos (`TP`, `TN`) y errores (`FP`, `FN`). |
| ***OOF* / `StratifiedKFold`** | Validación en 5 bloques con la misma proporción de fraude (`1,67 %`); *Out-of-Fold* son las predicciones limpias sobre filas que el modelo nunca vio al entrenar. |
| ***Overfitting* (Sobreajuste)** | Cuando un modelo demasiado complejo (como árboles de 31 hojas aquí) memoriza anécdotas del entrenamiento y falla con compras nuevas. |
| **PII** | *Personally Identifiable Information*: datos que identifican directamente a una persona (nombre, documento, correo, número real de tarjeta). |
| **PR-AUC** | Área bajo la curva Precisión-Recall (`0,51570` = `30,9×` el azar): métrica exigente enfocada en la clase minoritaria (fraude). |
| **PSI** | *Population Stability Index*: termómetro en producción (`< 0,10` estable; `0,10–0,25` vigilar; `> 0,25` recalibrar o reentrenar). |
| **RACI** | Matriz que asigna quién ejecuta (**R**), quién aprueba y responde (**A**), a quién se consulta (**C**) y a quién se informa (**I**). |
| ***Reason Codes* (SHAP)** | Motivos concretos por transacción (`cvv_retry_count = 2`, `ip_country_mismatch = 1`) que explican una alerta ante analistas, clientes y auditores. |
| **ROC-AUC** | Probabilidad de que el modelo puntúe más alto a un fraude elegido al azar que a una compra legítima elegida al azar (`0,94783` aquí). |
| **SHA-256** | Huella digital criptográfica única de un archivo; sirve para comprobar que los datos descargados son idénticos bit a bit a los auditados. |
| ***Shadow Mode* (Modo Sombra)** | Fase en la que el modelo puntúa el 100 % del tráfico real en silencio sin bloquear compras, para comprobar latencia y desempeño antes de encenderlo. |
| **SMOTE** | Técnica que inventa ejemplos sintéticos de la clase minoritaria; aquí se evitó a propósito para no romper la calibración real (`1,67 %`). |
| **SR 11-7** | Guía de la Reserva Federal de EE. UU. (*Model Risk Management*), estándar mundial de gobierno, validación independiente y monitoreo de modelos bancarios. |
| ***Step-Up Authentication*** | Reto de verificación adicional de baja fricción (biometría, app *push*, OTP o 3D Secure) usado en la Banda Ámbar en lugar de bloquear la tarjeta. |
| **V de Cramér** | Medida de fuerza práctica (`0` a `1`) de una variable categórica frente al fraude; evita confundir *p-values* pequeños con impacto real de negocio. |

---

> [!NOTE]
> ### `UNBOXED` · Key Takeaways — Capítulo 7: Visión Completa
>
> 1. **Ya tienes criterio propio:** sabes qué principios son innegociables (calibración, *outliers*, cero fuga, Art. 22 + SHAP, validación independiente) y qué detalles técnicos puedes delegar con tranquilidad.
> 2. **Rigor también es transparencia:** declarar abiertamente las 5 brechas de la Fase 1 (`card_id`, costos proxy, `customer_age`, latencia `< 50 ms` y deriva adversarial) convierte un buen proyecto en un caso creíble frente a un comité bancario.
> 3. **Cero cajas negras:** ahora puedes traducir al español los 10 jeroglíficos estadísticos del proyecto, defender por qué ganó el ensamble `40/40/20` en *log-odds* y conversar de igual a igual con Ciencia de Datos, Riesgos, Ingeniería y Cumplimiento.

---

<p align="center">
  <a href="../README.md">← Resumen Ejecutivo (README)</a> ·
  <a href="../outputs/reporte_corporativo_fraude_s6e11.md">Reporte Corporativo</a> ·
  <a href="https://seb-glz22.github.io/kaggle-s6e11-credit-card-fraud/">Abrir Web Interactiva →</a>
</p>
