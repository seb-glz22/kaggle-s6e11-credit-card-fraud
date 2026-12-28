/* ==========================================================================
   Fraud Risk Intelligence — Zero-Black-Box Visual Guide (GDPR & SR 11-7)
   100% Static Vanilla JS — Animated Flow, GDPR Map, SHAP, 20-Case Committee
   ========================================================================== */
(function () {
  "use strict";

  const ZBB_BASE =
    "https://github.com/seb-glz22/kaggle-s6e11-credit-card-fraud/blob/main/papers/documentacion-zero-black-box.md";

  /* ------------------------------------------------------------------------
     1. HERO INTERACTIVE 4-STAGE FLOW & LIVE TRANSACTION ANIMATION
     ------------------------------------------------------------------------ */
  const STAGES = [
    {
      short: "1 · 34 señales sin fuga",
      x: 154,
      storyTitle: "Por qué no borramos los valores extremos",
      storyBody:
        "En una cartera con 1,67 % de fraude (58,88 compras buenas por cada fraude), aprobar todo daría 98,33 % de Accuracy perdiendo $1,29M. Conservamos el 100 % de los outliers (hasta 10,6× más fraude) y añadimos solo 10 pistas derivadas que probaron su valor sin fuga.",
      techTitle: "24 originales + 8 frecuencias por fold + 2 pistas de centavos",
      techBody:
        "Almacenado en Apache Parquet (-88,5 % RAM, 24,2× más rápido), auditado con 0 nulos, 0 duplicados, 0 PII real y sellado criptográficamente con SHA-256.",
      anchor: "#1-bienvenida-e-interiorizaci%C3%B3n-de-la-data-entender-el-negocio-y-las-variables-antes-de-tocar-un-modelo",
      anchorLabel: "Leer Cap. 1 · Interiorización de la Data"
    },
    {
      short: "2 · Comité 40/40/20 (Ganador)",
      x: 422,
      storyTitle: "Por qué ganó el ensamble Log-Odds frente a cada modelo solo",
      storyBody:
        "Un LightGBM profundo (31 hojas) memorizó ruido y cayó por debajo de la Regresión Logística en PR-AUC. Limitar la profundidad a max_depth=2 produjo el gran salto, y unir 3 familias independientes (LightGBM 40 % + XGBoost 40 % + HistGradientBoosting 20 %) en escala Log-Odds batió a todos en las 4 métricas.",
      techTitle: "7A Log-Odds Blend (5-Fold CV Estratificado)",
      techBody:
        "ROC-AUC 0,94783 ± 0,00301 · PR-AUC 0,51570 (30,9× azar) · LogLoss 0,04527 · Brier 0,01094. Superó incluso al Meta-Stacking OOF por principio de parsimonia.",
      anchor: "#2-los-modelos-utilizados-y-el-poder-de-los-ensambles",
      anchorLabel: "Leer Cap. 2 · Modelos y Ensambles"
    },
    {
      short: "3 · Política de 3 Bandas",
      x: 694,
      storyTitle: "Bloquear mejor en vez de castigar al cliente bueno",
      storyBody:
        "Como evitamos SMOTE, la probabilidad p̂ está calibrada y sirve para calcular pérdida esperada (p̂ × monto). En vez de un corte rígido, abrimos 3 carriles: Verde (< 0,057, 95 % sin fricción), Ámbar (reto biométrico/OTP que rescata +3.007 fraudes) y Roja (≥ 0,253, solo 1,38 % del tráfico).",
      techTitle: "Top 5 % captura 71,9 % fraudes y 74,4 % del dinero en USD",
      techBody:
        "El Recall en dólares supera al Recall en casos en todas las bandas porque el ensamble prioriza los ataques de ticket alto ($110,50 promedio vs. $27,25 mediana).",
      anchor: "#3-indicadores-de-medici%C3%B3n-de-resultados-y-traducci%C3%B3n-a-dinero-y-riesgo",
      anchorLabel: "Leer Cap. 3 · Métricas y 3 Bandas"
    },
    {
      short: "4 · GDPR & Fed SR 11-7",
      x: 964,
      storyTitle: "Sin ley ni gobierno bancario no hay producción",
      storyBody:
        "Cada alerta genera motivos humanos con SHAP (Art. 22 GDPR), la Banda Ámbar evita bloqueos ciegos y SR 11-7 exige validación independiente (Effective Challenge), despliegue Shadow Mode → Canary y alertas vivas de deriva (PSI > 0,25).",
      techTitle: "Explicabilidad auditable + Stage-Gates bancarios",
      techBody:
        "Incluye auditoría ética sobre customer_age (#6 en SHAP), matriz RACI con separación de aprobadores y control continuo Champion-Challenger.",
      anchor: "#5-marco-legal-europeo-gdpr-aplicado-al-fraude-con-tarjetas",
      anchorLabel: "Leer Cap. 5 y 6 · GDPR y SR 11-7"
    }
  ];

  const stageDetail = document.getElementById("stage-detail");
  const hudStage = document.getElementById("hud-stage");
  const hudState = document.getElementById("hud-state");
  const packetEl = document.getElementById("txn-packet");
  const telText = document.getElementById("sim-telemetry-text");

  function selectStage(idx) {
    const s = STAGES[idx];
    if (!s) return;
    document.querySelectorAll(".stage-node").forEach((n) => {
      n.classList.toggle("is-active", Number(n.dataset.stage) === idx);
    });
    hudStage.textContent = s.short;
    stageDetail.innerHTML = `
      <div class="sd-col">
        <span class="sd-tag">En palabras claras</span>
        <h3>${s.storyTitle}</h3>
        <p>${s.storyBody}</p>
      </div>
      <div class="sd-col">
        <span class="sd-tag is-tech">Evidencia auditada</span>
        <h3>${s.techTitle}</h3>
        <p>${s.techBody}</p>
        <div class="sd-foot">
          <a class="inline-link" href="${ZBB_BASE}${s.anchor}" target="_blank" rel="noopener">${s.anchorLabel}</a>
        </div>
      </div>
    `;
  }

  document.querySelectorAll(".stage-node").forEach((el) => {
    const go = () => selectStage(Number(el.dataset.stage));
    el.addEventListener("click", go);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); }
    });
  });
  selectStage(0);

  let flowTimers = [];
  const FLOW_STEPS = [
    { idx: 0, state: "Paso 1/4 · Señales", msg: "1) Llega una compra de $110: se leen sus 34 variables limpias (sin datos personales PII y conservando alertas extremas)." },
    { idx: 1, state: "Paso 2/4 · Comité 40/40/20", msg: "2) LightGBM (40%), XGBoost (40%) y HGB (20%) combinan sus puntos de convicción en espacio Log-Odds." },
    { idx: 2, state: "Paso 3/4 · Política 3 Bandas", msg: "3) La probabilidad calibrada p̂ ubica la compra en Banda Ámbar (reto biométrico) o Roja (revisión prioritaria)." },
    { idx: 3, state: "Paso 4/4 · GDPR + SR 11-7", msg: "4) SHAP emite Reason Codes auditables para Art. 22 GDPR y el sistema registra métricas para vigilancia PSI bajo SR 11-7." }
  ];

  document.getElementById("btn-sim-txn").addEventListener("click", () => {
    flowTimers.forEach((t) => clearTimeout(t));
    flowTimers = [];
    packetEl.setAttribute("opacity", "1");
    packetEl.setAttribute("transform", "translate(60, 212)");
    FLOW_STEPS.forEach((step, i) => {
      flowTimers.push(setTimeout(() => {
        selectStage(step.idx);
        hudState.textContent = step.state;
        packetEl.setAttribute("transform", `translate(${STAGES[step.idx].x}, 212)`);
        telText.textContent = step.msg;
      }, i * 950 + 80));
    });
    flowTimers.push(setTimeout(() => {
      hudState.textContent = "Decisión auditable completada";
    }, FLOW_STEPS.length * 950 + 250));
  });

  /* ------------------------------------------------------------------------
     2. CAPÍTULO 2 — INTERACTIVE GDPR 4-ARTICLE ARCHITECTURAL MAP
     ------------------------------------------------------------------------ */
  const GDPR_ARTICLES = {
    art5: {
      badge: "GDPR · ARTÍCULO 5 (PRINCIPIOS)",
      title: "Minimización, finalidad e integridad desde el diseño",
      desc: "La ley prohíbe acumular datos «por si acaso» y exige exactitud e integridad verificable. Si un portero solo necesita saber si eres mayor de edad, no tiene por qué guardar tu historial médico.",
      controlLabel: "CONTROL EN S6E11",
      controlVal: "Auditoría de 0 PII real, poda empírica a 34 señales justificadas en CV, Parquet con tipos estrictos y manifiesto SHA-256.",
      rightLabel: "DERECHO PROTEGIDO",
      rightVal: "Privacidad desde el diseño: reduce drásticamente el daño potencial ante incidentes.",
      anchor: "#52-art%C3%ADculo-5-minimizaci%C3%B3n-limitaci%C3%B3n-de-finalidad-e-integridad"
    },
    art6: {
      badge: "GDPR · ARTÍCULO 6 + CONSIDERANDO 47",
      title: "Base legal: por qué no pide un clic en cada pago",
      desc: "El consentimiento es solo una de seis bases legales. En pagos operan la ejecución del contrato (6.1.b), la obligación PSD2 (6.1.c) y el Considerando 47, que reconoce explícitamente prevenir fraude como interés legítimo.",
      controlLabel: "LÍMITE EN S6E11",
      controlVal: "Uso estrictamente acotado a protección antifraude: prohibido reciclar puntajes de fraude para marketing o precios de crédito.",
      rightLabel: "DERECHO PROTEGIDO",
      rightVal: "Tratamiento proporcional y transparente sin usos ocultos.",
      anchor: "#53-art%C3%ADculo-6-y-considerando-47-puede-el-banco-analizar-mis-compras-sin-pedirme-permiso-cada-vez"
    },
    art22: {
      badge: "GDPR · ARTÍCULO 22 (CORAZÓN DE LA IA)",
      title: "Ningún bloqueo automático ciego ni sin recurso humano",
      desc: "Cuando un algoritmo toma decisiones automatizadas con efecto significativo (como bloquear acceso al dinero), el cliente tiene derecho a explicación significativa, a expresar su punto de vista y a pedir intervención humana real.",
      controlLabel: "SOLUCIÓN EN S6E11",
      controlVal: "SHAP local genera Reason Codes comprensibles en < 1 s y la Banda Ámbar (step-up) deja al 99,4 % de compras legítimas sin bloqueo duro.",
      rightLabel: "DERECHO PROTEGIDO",
      rightVal: "Intervención humana real (Human-in-the-Loop) y explicación entendible sin revelar trucos de evasión.",
      anchor: "#54-art%C3%ADculo-22-el-coraz%C3%B3n-del-problema--decisiones-automatizadas-shap-y-la-banda-%C3%A1mbar"
    },
    art35: {
      badge: "GDPR · ARTÍCULO 35 (DPIA) + EQUIDAD",
      title: "Estudio previo de impacto y el dilema de customer_age",
      desc: "Antes de encender un motor de scoring masivo en producción, el Art. 35 exige una DPIA (Evaluación de Impacto). En nuestros datos, la edad pesa (#6 en SHAP) porque adultos mayores sufren 7× más estafas.",
      controlLabel: "POSTURA ÉTICA S6E11",
      controlVal: "Prohibir usar edad para bloqueos duros, entrenar modelo retador sin edad en Fase 2 y destinar la señal solo a protección benigna.",
      rightLabel: "DERECHO PROTEGIDO",
      rightVal: "Trato justo (Art. 5.1.a) y protección activa contra estafas sin discriminar acceso financiero.",
      anchor: "#55-art%C3%ADculo-35-dpia-y-el-dilema-%C3%A9tico-legal-real-de-customer_age"
    }
  };

  const gdprPanel = document.getElementById("gdpr-visual-panel");
  function showGdpr(key) {
    const g = GDPR_ARTICLES[key];
    if (!g) return;
    document.querySelectorAll(".gdpr-tab").forEach((b) => {
      const act = b.dataset.gdpr === key;
      b.classList.toggle("is-active", act);
      b.setAttribute("aria-selected", String(act));
    });
    gdprPanel.innerHTML = `
      <span class="gvp-badge">${g.badge}</span>
      <h3>${g.title}</h3>
      <p>${g.desc}</p>
      <div class="gvp-grid">
        <div class="gvp-box"><span>${g.controlLabel}</span><strong>${g.controlVal}</strong></div>
        <div class="gvp-box"><span>${g.rightLabel}</span><strong>${g.rightVal}</strong></div>
      </div>
      <a class="gvp-link" href="${ZBB_BASE}${g.anchor}" target="_blank" rel="noopener">Profundizar en Documentación Zero-Black-Box →</a>
    `;
  }
  document.querySelectorAll(".gdpr-tab").forEach((b) => b.addEventListener("click", () => showGdpr(b.dataset.gdpr)));
  showGdpr("art5");

  /* ------------------------------------------------------------------------
     3. CAPÍTULO 3 — SHAP REASON CODES & customer_age ETHICS EXPLORER
     ------------------------------------------------------------------------ */
  const SHAP_CASES = {
    fraud: {
      heading: "Motivos SHAP (log-odds) · Fraude real auditado (Prob = 1,000)",
      chipCls: "is-red",
      chipText: "BANDA ROJA · Bloqueo preventivo + Analista",
      noteTitle: "Transparencia Art. 22 sin revelar secretos del modelo",
      noteBody: "El analista ve en 2 segundos que confluyen múltiples señales objetivas de ataque (reintentos de CVV, IP inconsistente, ausencia de autenticación y VPN). Nunca se bloquea solo por la edad.",
      humanMsg: "<strong>Explicación al cliente:</strong> «Detuvimos preventivamente este pago por seguridad al detectar varios reintentos del código CVV, conexión desde una ubicación inusual y ausencia de verificación adicional. ¿Deseas que un asesor lo valide contigo?»",
      bars: [
        { name: "cvv_retry_count = 2", pct: 98, val: "+3.83", cls: "is-up" },
        { name: "billing_shipping_mismatch = 1", pct: 60, val: "+2.25", cls: "is-up" },
        { name: "ip_country_mismatch = 1", pct: 56, val: "+2.13", cls: "is-up" },
        { name: "auth = No Authentication", pct: 40, val: "+1.49", cls: "is-up" },
        { name: "used_vpn = 1", pct: 36, val: "+1.36", cls: "is-up" },
        { name: "merchant_risk = 56.80", pct: 34, val: "+1.28", cls: "is-up" }
      ]
    },
    senior: {
      heading: "Gobierno ético de customer_age · Adulto mayor ante posible estafa",
      chipCls: "is-amber",
      chipText: "BANDA ÁMBAR · Protección benigna (Step-Up)",
      noteTitle: "Cómo proteger sin discriminar por edad",
      noteBody: "En los datos, mayores de 75 años tienen 7× más incidencia por ingeniería social. Si una compra activa comercio líquido + edad alta, NO aplicamos bloqueo duro automático: enviamos un reto amable con aviso educativo anti-estafa.",
      humanMsg: "<strong>Mensaje protector al cliente:</strong> «Antes de confirmar esta compra en Gift Cards, recuerda que el banco nunca te pedirá comprar tarjetas regalo por teléfono. Confirma con tu huella o código OTP si reconoces esta operación.»",
      bars: [
        { name: "merchant_cat = Gift Cards", pct: 74, val: "Riesgo 7.3%", cls: "is-up" },
        { name: "auth = No Authentication", pct: 64, val: "12.9× riesgo", cls: "is-up" },
        { name: "customer_age = 71 (proteger)", pct: 42, val: "Solo aviso", cls: "is-warn" },
        { name: "cvv_retry_count = 0", pct: 22, val: "Sin fallos", cls: "is-down" },
        { name: "Política aplicada", pct: 50, val: "Step-Up", cls: "is-warn" }
      ]
    },
    legit: {
      heading: "Motivos SHAP (log-odds) · Compra legítima auditada (Prob = 0,0003)",
      chipCls: "is-green",
      chipText: "BANDA VERDE · Aprobación instantánea (< 50 ms)",
      noteTitle: "Cero fricción para el 96,1 % de compras buenas",
      noteBody: "Todas las señales principales empujan el puntaje hacia la izquierda (negativo en log-odds): comercio cotidiano (Groceries), comercio ya conocido por el cliente y cero errores de CVV.",
      humanMsg: "<strong>Experiencia del cliente:</strong> Pago aprobado al instante sin interrupciones, manteniendo la tarjeta como medio preferido en su billetera.",
      bars: [
        { name: "customer_age = 24", pct: 86, val: "-0.98", cls: "is-down" },
        { name: "merchant_risk = 30.50", pct: 34, val: "-0.34", cls: "is-down" },
        { name: "hours_since_last = 1.15", pct: 24, val: "-0.23", cls: "is-down" },
        { name: "is_new_merchant = 0", pct: 21, val: "-0.20", cls: "is-down" },
        { name: "cvv_retry_count = 0", pct: 20, val: "-0.19", cls: "is-down" },
        { name: "merchant_cat = Groceries", pct: 19, val: "-0.18", cls: "is-down" }
      ]
    }
  };

  const shapView = document.getElementById("shap-view");
  function showShap(key) {
    const c = SHAP_CASES[key];
    if (!c) return;
    document.querySelectorAll(".shap-pill").forEach((b) => b.classList.toggle("is-active", b.dataset.case === key));
    const barsHtml = c.bars.map((b) => `
      <div class="bar-row">
        <span class="bar-name" title="${b.name}">${b.name}</span>
        <div class="bar-track"><div class="bar-fill ${b.cls}" style="width:${b.pct}%"></div></div>
        <span class="bar-val ${b.cls}">${b.val}</span>
      </div>
    `).join("");
    shapView.innerHTML = `
      <div class="shap-bars-card">
        <h3>${c.heading}</h3>
        ${barsHtml}
      </div>
      <div class="shap-note-card">
        <span class="band-chip ${c.chipCls}">${c.chipText}</span>
        <h3>${c.noteTitle}</h3>
        <p>${c.noteBody}</p>
        <div class="human-msg">${c.humanMsg}</div>
      </div>
    `;
  }
  document.querySelectorAll(".shap-pill").forEach((b) => b.addEventListener("click", () => showShap(b.dataset.case)));
  showShap("fraud");

  /* ------------------------------------------------------------------------
     4. CAPÍTULO 4 — MINIJUEGO COMITÉ GDPR & SR 11-7 (BANCO DE 20 CASOS)
     ------------------------------------------------------------------------ */
  const COMITE_BANK = [
    {
      id: 1, fw: "GDPR · Art. 22", isSr: false,
      title: "Explicar un bloqueo usando Reason Codes de SHAP",
      desc: "Un cliente llama por un rechazo en Banda Roja. El asesor consulta los motivos SHAP (2 fallos de CVV + país IP inusual + sin autenticación) y puede revertir el bloqueo tras validar identidad.",
      expected: "approve",
      whyOk: "¡Correcto! Cumple de lleno el Art. 22: ofrece explicación significativa comprensible y garantiza intervención humana real sin revelar umbrales internos.",
      whyErr: "Esta práctica SÍ se aprueba: es exactamente lo que exige el Art. 22 (transparencia comprensible + derecho a revisión humana)."
    },
    {
      id: 2, fw: "GDPR · Art. 5", isSr: false,
      title: "Reutilizar puntajes antifraude para encarecer seguros",
      desc: "El área comercial propone usar las señales de used_vpn y el puntaje antifraude de los clientes para subir el precio de una póliza de seguros sin avisarles.",
      expected: "reject",
      whyOk: "¡Bien frenado! Viola el principio de limitación de finalidad (Art. 5.1.b): los datos recogidos para proteger contra fraude no pueden reciclarse a escondidas para otro fin comercial.",
      whyErr: "Debe frenarse: el Art. 5.1.b prohíbe reciclar datos antifraude para fines comerciales distintos sin base legal ni transparencia."
    },
    {
      id: 3, fw: "SR 11-7 · Pilar 2", isSr: true,
      title: "El mismo científico que entrenó el modelo firma su aprobación final",
      desc: "Para ahorrar dos semanas, el creador del ensamble 40/40/20 redacta y firma él mismo el dictamen de validación independiente para salir a producción.",
      expected: "reject",
      whyOk: "¡Exacto! Rompe la regla de oro de SR 11-7 (Effective Challenge): nadie puede corregirse su propio examen final; la validación exige un equipo independiente con autoridad.",
      whyErr: "Debe frenarse: SR 11-7 exige Effective Challenge — validación independiente por un equipo distinto al desarrollador."
    },
    {
      id: 4, fw: "SR 11-7 · Fase 3", isSr: true,
      title: "Correr 100 % del tráfico en Shadow Mode antes de bloquear",
      desc: "El ensamble compilado en ONNX puntúa todas las compras reales en silencio durante 4 semanas (< 50 ms) comparando sus alertas contra el motor actual sin bloquear clientes.",
      expected: "approve",
      whyOk: "¡Muy bien! Shadow Mode es la práctica ejemplar de SR 11-7 para medir latencia real, PSI y calibración en vivo sin arriesgar a ningún tarjetahabiente.",
      whyErr: "Esta práctica SÍ se aprueba: Shadow Mode valida el modelo en condiciones reales con cero fricción para el cliente antes de encender bloqueos."
    },
    {
      id: 5, fw: "GDPR · Art. 35 y Equidad", isSr: false,
      title: "Bloquear automáticamente compras de mayores de 75 años por edad",
      desc: "Como los mayores de 75 años tienen 7× más incidencia en el dataset, se configura una regla dura para enviar directamente a Banda Roja sus compras online.",
      expected: "reject",
      whyOk: "¡Bien detectado! Genera discriminación indirecta por edad (choca con el Art. 5.1.a y la DPIA). La edad solo podría inspirar medidas protectoras benignas o evaluarse con un retador sin edad.",
      whyErr: "Debe frenarse: usar una variable demográfica sensible para bloqueos punitivos automáticos dispara riesgos legales de trato injusto/discriminación."
    },
    {
      id: 6, fw: "GDPR · Art. 6 + Cons. 47", isSr: false,
      title: "Analizar compras en tiempo real sin pedir clic de consentimiento cada vez",
      desc: "El banco puntúa cada pago contra fraude amparado en ejecución de contrato (Art. 6.1.b), obligación PSD2 e interés legítimo antifraude (Considerando 47), informándolo en su política de privacidad.",
      expected: "approve",
      whyOk: "¡Correcto! El Considerando 47 reconoce explícitamente que prevenir fraude es un interés legítimo; pedir consentimiento a un defraudador sería inviable.",
      whyErr: "Sí se aprueba: el consentimiento no es la única base legal; Art. 6 y el Considerando 47 respaldan el monitoreo antifraude proporcional."
    },
    {
      id: 7, fw: "SR 11-7 · Pilar 1", isSr: true,
      title: "Calcular el Frequency Encoding usando todo train + test juntos",
      desc: "Para simplificar el script, se calculan las frecuencias relativas sobre las 999.944 filas combinadas antes de dividir en los 5 folds de validación.",
      expected: "reject",
      whyOk: "¡Atrapaste la fuga de datos (data leakage)! Bajo SR 11-7 Pilar 1, filtrar información del examen invalida la validación y produce un error fundamental de modelo.",
      whyErr: "Debe frenarse: es un caso clásico de data leakage. Toda estadística debe ajustarse estrictamente dentro de los folds de entrenamiento."
    },
    {
      id: 8, fw: "GDPR · Art. 5", isSr: false,
      title: "Auditar 0 PII real y sellar los datos con SHA-256",
      desc: "Antes de entrenar se verifica que no existen nombres, correos ni números de tarjeta (PAN) y se guarda un manifiesto SHA-256 para probar trazabilidad bit a bit.",
      expected: "approve",
      whyOk: "¡Excelente! Combina minimización de datos (Art. 5.1.c), integridad (Art. 5.1.f) y reproducibilidad auditable exigida también por SR 11-7.",
      whyErr: "Sí se aprueba: eliminar PII innecesaria y verificar integridad criptográfica es un estándar ejemplar de GDPR y SR 11-7."
    },
    {
      id: 9, fw: "SR 11-7 · Monitoreo", isSr: true,
      title: "Ignorar un PSI de 0,32 porque el ROC-AUC de hace 6 meses era alto",
      desc: "El tablero de producción marca PSI = 0,32 tras cambiar los patrones de ataque, pero el equipo decide no recalibrar hasta el próximo año.",
      expected: "reject",
      whyOk: "¡Bien frenado! Un PSI > 0,25 señala deriva severa que exige recalibración/reentrenamiento inmediato (incluyendo actualizar tablas de Frequency Encoding).",
      whyErr: "Debe frenarse: confiar en métricas de hace 6 meses con PSI = 0,32 es el ejemplo clásico de riesgo de modelo caducado bajo SR 11-7."
    },
    {
      id: 10, fw: "GDPR · Art. 22", isSr: false,
      title: "Usar Banda Ámbar (reto biométrico/OTP) en vez de bloqueo duro",
      desc: "Entre p̂ = 0,057 y 0,253 (3,62 % del tráfico), el sistema solicita confirmación biométrica en la app en lugar de rechazar automáticamente la tarjeta.",
      expected: "approve",
      whyOk: "¡Exacto! Devuelve el control al ser humano, rescata +3.007 fraudes adicionales y reduce drásticamente las decisiones adversas puramente automáticas.",
      whyErr: "Sí se aprueba: el step-up en Banda Ámbar protege al cliente reduciendo bloqueos duros innecesarios y alineándose con el espíritu del Art. 22."
    },
    {
      id: 11, fw: "SR 11-7 · Fase 4", isSr: true,
      title: "Despliegue Canary progresivo (5 % → 25 % → 100 %)",
      desc: "Tras superar Shadow Mode, el banco activa la Política de 3 Bandas primero en el 5 % del tráfico con prueba A/B y plan de reversión instantánea.",
      expected: "approve",
      whyOk: "¡Correcto! El despliegue Canary acota el radio de impacto si surge fricción inesperada y valida con evidencia real antes de escalar al 100 %.",
      whyErr: "Sí se aprueba: pasar gradualmente de 5 % a 25 % y luego a 100 % con pruebas A/B es una salvaguarda estándar de SR 11-7."
    },
    {
      id: 12, fw: "GDPR · Transparencia", isSr: false,
      title: "Publicar en la app el umbral exacto (0,253) y las reglas de evasión",
      desc: "Para cumplir la transparencia del Art. 22, alguien propone mostrar al usuario la fórmula exacta de log-odds y el umbral exacto a partir del cual se bloquea.",
      expected: "reject",
      whyOk: "¡Bien frenado! Explicar motivos comprensibles (Reason Codes) es obligatorio, pero publicar umbrales y reglas exactas entrega un manual de evasión a los atacantes.",
      whyErr: "Debe frenarse: GDPR exige explicar la lógica de forma significativa, no revelar parámetros de seguridad que permitan a defraudadores burlar controles."
    },
    {
      id: 13, fw: "SR 11-7 · Pilar 1", isSr: true,
      title: "Documentar abiertamente las 5 limitaciones y lo que NO funcionó",
      desc: "El reporte corporativo declara explícitamente la ausencia de card_id, los costos proxy de $15/FP y los experimentos descartados (SMOTE, árboles de 31 hojas).",
      expected: "approve",
      whyOk: "¡Muy bien! SR 11-7 premia la transparencia: declarar limitaciones y pruebas fallidas permite al comité evaluar con honestidad cuándo y dónde usar el modelo.",
      whyErr: "Sí se aprueba: documentar limitaciones y descartes empíricos es un requisito central del Pilar 1 de SR 11-7."
    },
    {
      id: 14, fw: "SR 11-7 · Calibración", isSr: true,
      title: "Aplicar SMOTE 50/50 y luego multiplicar p̂ × monto en dólares",
      desc: "Se equilibran los datos artificialmente al 50 % de fraude y se usan esas probabilidades infladas directamente en la fórmula de pérdida esperada sin recalibrar.",
      expected: "reject",
      whyOk: "¡Exacto! SMOTE distorsiona la tasa real (1,67 % → 50 %) y rompe la calibración; multiplicar probabilidades infladas por dólares destruye la toma de decisiones financieras.",
      whyErr: "Debe frenarse: usar probabilidades descalibradas para decisiones monetarias es un error de uso de modelo bajo SR 11-7."
    },
    {
      id: 15, fw: "GDPR · Art. 35", isSr: false,
      title: "Completar una DPIA con el DPO antes de encender el motor",
      desc: "Riesgos, Tecnología y el Delegado de Protección de Datos documentan riesgos sobre derechos de tarjetahabientes, plazos de retención y controles SHAP antes del lanzamiento.",
      expected: "approve",
      whyOk: "¡Correcto! Al tratarse de evaluación automatizada sistemática a gran escala, completar la DPIA antes de producción cumple exactamente el Art. 35.",
      whyErr: "Sí se aprueba: realizar la DPIA junto al DPO previo al despliegue es el procedimiento correcto y obligatorio del Art. 35."
    },
    {
      id: 16, fw: "SR 11-7 · RACI", isSr: true,
      title: "Separar quién desarrolla (R) de quien aprueba umbrales y GDPR (A)",
      desc: "Ciencia de Datos desarrolla el ensamble (R), pero Riesgo Antifraude aprueba los umbrales de 3 bandas (A) y Cumplimiento tiene veto sobre GDPR y uso de edad (A).",
      expected: "approve",
      whyOk: "¡Exacto! La separación de funciones en la matriz RACI es el núcleo del Pilar 3 de SR 11-7: evita conflictos de interés entre áreas.",
      whyErr: "Sí se aprueba: asignar aprobadores independientes por frente (Riesgo, Cumplimiento, Ingeniería) es gobernanza bancaria de libro."
    },
    {
      id: 17, fw: "GDPR · Art. 22", isSr: false,
      title: "Eliminar el botón de revisión humana porque el modelo tiene 95 % AUC",
      desc: "Dado que el ROC-AUC es 0,94783, se decide que los bloqueos en Banda Roja sean definitivos y automáticos sin posibilidad de apelar ante un analista.",
      expected: "reject",
      whyOk: "¡Bien frenado! Incluso con 0,94783 existen falsos positivos (4.275 en F1); eliminar el recurso humano viola directamente las salvaguardas del Art. 22.3.",
      whyErr: "Debe frenarse: ningún ROC-AUC justifica suprimir el derecho del ciudadano a impugnar un bloqueo y pedir revisión humana (Art. 22.3)."
    },
    {
      id: 18, fw: "SR 11-7 · Fase 2", isSr: true,
      title: "Evaluar el modelo en un corte temporal futuro (Out-of-Time 3 meses)",
      desc: "En Fase 2 se entrena con meses pasados y se valida sobre los 3 meses siguientes no vistos para comprobar cómo resiste el paso del tiempo real.",
      expected: "approve",
      whyOk: "¡Correcto! El backtest Out-of-Time (OOT) es esencial en SR 11-7 para detectar si el desempeño se sostiene cuando cambia el calendario real.",
      whyErr: "Sí se aprueba: validar en meses futuros (OOT) simula fielmente la producción y supera la validación aleatoria."
    },
    {
      id: 19, fw: "GDPR · Art. 5", isSr: false,
      title: "Guardar indefinidamente las grabaciones de ubicación y IP «por si acaso»",
      desc: "Aunque las disputas bancarias maduran en pocos meses, se guardan todos los registros detallados de IP y geolocalización de por vida sin política de borrado.",
      expected: "reject",
      whyOk: "¡Bien detectado! Viola la limitación del plazo de conservación (Art. 5.1.e): los datos personales deben retenerse solo durante el tiempo necesario y justificado.",
      whyErr: "Debe frenarse: conservar datos personales para siempre «por si acaso» incumple el principio de limitación de conservación del Art. 5.1.e."
    },
    {
      id: 20, fw: "SR 11-7 · Fase 5", isSr: true,
      title: "Mantener un ciclo Champion-Challenger y auditoría anual",
      desc: "El ensamble en producción (Champion) compite en sombra contra un modelo retador actualizado (Challenger) y pasa revisión independiente cada año.",
      expected: "approve",
      whyOk: "¡Excelente! El ciclo Champion-Challenger con validación periódica asegura que el banco siempre tenga listo un relevo auditado ante nuevas olas de fraude.",
      whyErr: "Sí se aprueba: mantener un retador en sombra y validación anual es el estándar de oro del Pilar 2 y Pilar 3 de SR 11-7."
    }
  ];

  const SET_SIZE = 5;
  let setNumber = 1;
  let currentSet = [];
  let cIdx = 0;
  let cScore = 0;
  let cResults = new Array(SET_SIZE).fill(null);

  const elStep = document.getElementById("c-step");
  const elTotal = document.getElementById("c-total");
  const elScore = document.getElementById("c-score");
  const elDots = document.getElementById("c-dots");
  const elFw = document.getElementById("c-framework");
  const elSetBadge = document.getElementById("c-set-badge");
  const elTitle = document.getElementById("c-title");
  const elDesc = document.getElementById("c-desc");
  const btnApprove = document.getElementById("btn-approve");
  const btnReject = document.getElementById("btn-reject");
  const btnReload = document.getElementById("btn-reload-comite");
  const elFb = document.getElementById("c-feedback");
  const elFbTitle = document.getElementById("c-fb-title");
  const elFbBody = document.getElementById("c-fb-body");
  const btnNext = document.getElementById("btn-c-next");
  const elHint = document.getElementById("c-replay-hint");

  elTotal.textContent = String(SET_SIZE);

  function shuffle(arr) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }

  function pickBalancedComiteSet(prevIds) {
    const fresh = COMITE_BANK.filter((x) => !prevIds.has(x.id));
    const pool = fresh.length >= SET_SIZE ? fresh : COMITE_BANK;
    const okPool = shuffle(pool.filter((x) => x.expected === "approve"));
    const stopPool = shuffle(pool.filter((x) => x.expected === "reject"));
    const picked = [];
    const okCount = Math.min(okPool.length, Math.random() < 0.5 ? 2 : 3);
    picked.push(...okPool.slice(0, okCount));
    picked.push(...stopPool.slice(0, SET_SIZE - picked.length));
    if (picked.length < SET_SIZE) {
      const used = new Set(picked.map((x) => x.id));
      picked.push(...shuffle(COMITE_BANK.filter((x) => !used.has(x.id))).slice(0, SET_SIZE - picked.length));
    }
    return shuffle(picked);
  }

  function renderDots() {
    elDots.innerHTML = currentSet.map((_, i) => {
      let cls = "c-dot";
      if (cResults[i] === true) cls += " is-ok";
      else if (cResults[i] === false) cls += " is-err";
      else if (i === cIdx) cls += " is-current";
      return `<span class="${cls}"></span>`;
    }).join("");
  }

  function loadComiteCase(idx) {
    const item = currentSet[idx];
    elStep.textContent = String(idx + 1);
    elFw.textContent = item.fw;
    elFw.className = "fw-pill" + (item.isSr ? " is-sr" : "");
    elSetBadge.textContent = `Bloque #${setNumber} · 5 de ${COMITE_BANK.length}`;
    elTitle.textContent = `Caso #${item.id} · ${item.title}`;
    elDesc.textContent = item.desc;
    btnApprove.disabled = false;
    btnReject.disabled = false;
    elFb.hidden = true;
    elHint.hidden = true;
    renderDots();
  }

  function resetComiteBlock() {
    cIdx = 0;
    cScore = 0;
    cResults = new Array(SET_SIZE).fill(null);
    elScore.textContent = "0";
    loadComiteCase(0);
  }

  function loadComiteSet(isInitial) {
    const prevIds = new Set(currentSet.map((x) => x.id));
    if (isInitial) {
      currentSet = COMITE_BANK.slice(0, SET_SIZE);
      setNumber = 1;
    } else {
      currentSet = pickBalancedComiteSet(prevIds);
      setNumber += 1;
      btnReload.classList.remove("is-spin");
      void btnReload.offsetWidth;
      btnReload.classList.add("is-spin");
    }
    resetComiteBlock();
  }

  function vote(choice) {
    const item = currentSet[cIdx];
    const right = choice === item.expected;
    cResults[cIdx] = right;
    if (right) cScore += 1;
    elScore.textContent = String(cScore);
    btnApprove.disabled = true;
    btnReject.disabled = true;

    elFb.hidden = false;
    elFb.className = "c-feedback " + (right ? "is-right" : "is-wrong");
    elFbTitle.textContent = right
      ? `¡Acertaste! · Criterio ${item.fw}`
      : `Ojo aquí · Bajo ${item.fw} esta práctica ${item.expected === "approve" ? "sí se aprueba" : "se frena"}`;
    elFbBody.textContent = right ? item.whyOk : item.whyErr;

    const isLast = cIdx === SET_SIZE - 1;
    btnNext.textContent = isLast ? `Volver a intentar este bloque (${cScore}/${SET_SIZE})` : "Siguiente caso";
    elHint.hidden = !isLast;
    renderDots();
  }

  btnApprove.addEventListener("click", () => vote("approve"));
  btnReject.addEventListener("click", () => vote("reject"));
  btnReload.addEventListener("click", () => loadComiteSet(false));
  btnNext.addEventListener("click", () => {
    if (cIdx < SET_SIZE - 1) { cIdx += 1; loadComiteCase(cIdx); }
    else { resetComiteBlock(); }
  });
  loadComiteSet(true);

  /* ------------------------------------------------------------------------
     5. CAPÍTULO 5 — INTERACTIVE 5-STAGE SR 11-7 FLIGHT PLAN
     ------------------------------------------------------------------------ */
  const PHASES = [
    {
      title: "Fase 1 · PoC Validada (Completada)",
      body: "Auditoría completa de 699.960 transacciones en Parquet, conservación de outliers, 5-Fold CV en 4 familias, ensamble Log-Odds 40/40/20, SHAP local y entrega verificada (KS = 0,0033).",
      gate: "ROC-AUC 0,94783 · PR-AUC 0,51570 · 0 fugas · 100 % sanity checks.",
      owner: "Ejecuta: Ciencia de Datos (R) · Aprueba: Riesgo Antifraude (A)"
    },
    {
      title: "Fase 2 · Calibración Económica y OOT (Semanas 1–4)",
      body: "Conectar historial real por tarjeta (card_id en ventanas 1h/24h/30d), entrenar en GPU sumando CatBoost, sustituir el proxy $15/FP por costos contractuales y completar la DPIA sobre customer_age.",
      gate: "Superar al Champion actual en PR-AUC y beneficio neto sobre 3 meses futuros (OOT) + dictamen favorable de Cumplimiento.",
      owner: "Aprueban: Riesgo Antifraude (A) y Cumplimiento / Legal (A)"
    },
    {
      title: "Fase 3 · Integración y Shadow Mode (Semanas 5–8)",
      body: "Llevar el preprocesador a un Feature Store de baja latencia, compilar el ensamble (ONNX/Treelite) con Reason Codes SHAP y puntuar el 100 % del tráfico real en silencio, sin bloquear clientes.",
      gate: "Latencia P99 < 50 ms · Error técnico < 0,01 % · PSI en vivo < 0,10.",
      owner: "Ejecuta y aprueba infraestructura: Ingeniería / Pagos (A/R)"
    },
    {
      title: "Fase 4 · Despliegue Canary en 3 Bandas (Semanas 9–12)",
      body: "Encender la Política de 3 Bandas gradualmente (5 % → 25 % → 100 % del tráfico) con prueba A/B controlada y analistas capacitados para interpretar los códigos SHAP de Banda Roja.",
      gate: "Reducción verificada de pérdidas en USD manteniendo los false declines bajo el techo aprobado por Medios de Pago.",
      owner: "Aprueba: Riesgo Antifraude (A) · Opera alertas: Operaciones (R)"
    },
    {
      title: "Fase 5 · Operación Continua y MRM (Permanente)",
      body: "Monitoreo semanal de PSI, calibración (±15 %) y contracargos maduros (30–60 días), validación independiente anual (Effective Challenge) y relevo controlado mediante Champion-Challenger.",
      gate: "SLAs cumplidos, auditoría de decisiones retenida y reentrenamiento automático al cruzar PSI > 0,25.",
      owner: "Gobierno continuo: Riesgo (A) + Validación Independiente"
    }
  ];

  const phaseDetail = document.getElementById("phase-detail");
  function showPhase(idx) {
    const p = PHASES[idx];
    if (!p) return;
    document.querySelectorAll(".phase-node").forEach((n) => n.classList.toggle("is-active", Number(n.dataset.phase) === idx));
    phaseDetail.innerHTML = `
      <div>
        <h4>${p.title}</h4>
        <p>${p.body}</p>
      </div>
      <div class="phase-meta-box">
        <strong>CRITERIO GO / NO-GO</strong>
        <div>${p.gate}</div>
        <strong style="margin-top:10px;">GOBIERNO RACI</strong>
        <div>${p.owner}</div>
      </div>
    `;
  }
  document.querySelectorAll(".phase-node").forEach((el) => {
    const go = () => showPhase(Number(el.dataset.phase));
    el.addEventListener("click", go);
    el.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } });
  });
  showPhase(0);

  /* ------------------------------------------------------------------------
     6. CAPÍTULO 6 — PSI DRIFT TELEMETRY SIMULATOR
     ------------------------------------------------------------------------ */
  const PSI_STATES = {
    green: {
      pct: 12, cls: "is-green",
      html: "<strong>PSI = 0,04 · Población estable (&lt; 0,10):</strong> Los datos en vivo se parecen mucho a los de entrenamiento (igual que nuestra auditoría KS = 0,0033). Operación normal con seguimiento semanal de calibración."
    },
    amber: {
      pct: 52, cls: "is-amber",
      html: "<strong>PSI = 0,16 · Cambio moderado (0,10–0,25 — ej. Black Friday):</strong> Sube la velocidad y el ticket promedio en clientes legítimos. Se activa diagnóstico semanal por variable y revisión de la tasa de abandono en Banda Ámbar."
    },
    red: {
      pct: 88, cls: "is-red",
      html: "<strong>PSI = 0,31 · Deriva severa (&gt; 0,25 — nueva ola adversarial):</strong> Gatillo automático de SR 11-7: recalibrar probabilidades, refrescar las tablas de Frequency Encoding con ventana móvil y promover un Challenger validado."
    }
  };
  const psiFill = document.getElementById("psi-fill");
  const psiVerdict = document.getElementById("psi-verdict");
  function showPsi(key) {
    const s = PSI_STATES[key];
    if (!s) return;
    document.querySelectorAll(".psi-btn").forEach((b) => b.classList.toggle("is-active", b.dataset.psi === key));
    psiFill.style.width = `${s.pct}%`;
    psiFill.className = `psi-fill ${s.cls}`;
    psiVerdict.className = `psi-verdict ${s.cls}`;
    psiVerdict.innerHTML = s.html;
  }
  document.querySelectorAll(".psi-btn").forEach((b) => b.addEventListener("click", () => showPsi(b.dataset.psi)));
  showPsi("green");

  /* ------------------------------------------------------------------------
     7. PIEDRA ROSETTA EXPRÉS — TRANSLATE STATISTICAL HIEROGLYPHS TO SPANISH
     ------------------------------------------------------------------------ */
  const ROSETTA = {
    log10: {
      glyphTitle: "Eje X con números negativos: -4, -3, -2, -1, 0",
      glyphDesc: "Suele asustar en histogramas de riesgo (Fig. 10) porque parece mostrar «probabilidades negativas», algo imposible.",
      esTitle: "Son potencias de 10 para ver lo diminuto y lo gigante en un solo mapa",
      esDesc: "0 es 100 %, -1 es 10 %, -2 es 1 % y -3 es 0,1 %. Así comprobamos si las 299.984 predicciones nuevas calcan a las de entrenamiento (KS = 0,0033).",
      anchor: "#411-figura-10--auditor%C3%ADa-de-submissioncsv-superposici%C3%B3n-en-log10-y-cola-de-alto-riesgo",
      linkText: "Ver traducción completa de la Fig. 10 →"
    },
    rocpr: {
      glyphTitle: "Dos curvas pegadas a esquinas opuestas + diagonal punteada",
      glyphDesc: "La figura clásica que paraliza en papers de ML (Fig. 07): ROC sube a la izquierda, Precision-Recall busca la derecha y Calibración abraza y = x.",
      esTitle: "Tres preguntas humanas: ¿ordena bien?, ¿las alertas son limpias? y ¿dice la verdad?",
      esDesc: "ROC (0,94783) mide orden global; PR-AUC (0,51570 · 30,9× azar) exige pureza sobre el 1,67 % de fraude; Calibración (Brier 0,01094) confirma si el «30 %» ocurre 3 de cada 10 veces.",
      anchor: "#48-figura-07--el-tr%C3%ADptico-cl%C3%A1sico-de-machine-learning-roc-precision-recall-y-calibraci%C3%B3n",
      linkText: "Ver traducción completa de la Fig. 07 →"
    },
    matrix: {
      glyphTitle: "Cuadrícula 2×2 con siglas TN, FP, FN, TP y colores azules",
      glyphDesc: "Aparece al fijar un umbral de decisión (Fig. 08): dos esquinas son aciertos y las otras dos esconden el costo real de equivocarse.",
      esTitle: "Filas = lo que pasó de verdad · Columnas = lo que decidió el motor",
      esDesc: "FP (arriba-derecha) son clientes buenos molestados; FN (abajo-izquierda) son fraudes escapados. Comparar dos matrices explica al instante por qué inventamos la Banda Ámbar.",
      anchor: "#49-figura-08--an%C3%A1lisis-de-umbral-y-lectura-de-las-matrices-de-confusi%C3%B3n-22",
      linkText: "Ver traducción completa de la Fig. 08 →"
    },
    shap: {
      glyphTitle: "Barras rojas hacia la derecha (+) y azules a la izquierda (-) en log-odds",
      glyphDesc: "Gráfica local de SHAP (Fig. 09) para auditar una compra puntual bajo el Artículo 22 del GDPR.",
      esTitle: "Cada barra es un testigo: rojo acusa fraude, azul defiende al cliente",
      esDesc: "+3,83 no es «3,83 %», sino fuerza en puntos de convicción (log-odds). En 3 segundos un asesor ve los motivos reales (2 fallos CVV, IP distinta, VPN) sin adivinar.",
      anchor: "#410-figura-09--interpretabilidad-shap-importancia-global-y-reason-codes-locales",
      linkText: "Ver traducción completa de la Fig. 09 →"
    }
  };

  const rosettaOut = document.getElementById("rosetta-out");
  function showGlyph(key) {
    const g = ROSETTA[key];
    if (!g || !rosettaOut) return;
    document.querySelectorAll(".rosetta-pill").forEach((b) => {
      const act = b.dataset.glyph === key;
      b.classList.toggle("is-active", act);
      b.setAttribute("aria-selected", String(act));
    });
    rosettaOut.innerHTML = `
      <div class="rosetta-col">
        <span>EL JEROGLÍFICO EN EL PAPER</span>
        <strong>${g.glyphTitle}</strong>
        <p>${g.glyphDesc}</p>
      </div>
      <div class="rosetta-col is-es">
        <span>TRADUCCIÓN AL ESPAÑOL</span>
        <strong>${g.esTitle}</strong>
        <p>${g.esDesc}</p>
        <div class="rosetta-foot">
          <a href="${ZBB_BASE}${g.anchor}" target="_blank" rel="noopener">${g.linkText}</a>
        </div>
      </div>
    `;
  }
  document.querySelectorAll(".rosetta-pill").forEach((b) => b.addEventListener("click", () => showGlyph(b.dataset.glyph)));
  showGlyph("log10");
})();
