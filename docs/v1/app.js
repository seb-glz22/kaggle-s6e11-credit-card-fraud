/* ==========================================================================
   Interactive Portfolio Controller — 100% Audited S6E11 Figures (Zero CDN)
   ========================================================================== */
(function () {
  "use strict";

  // 1. FRAUD PATTERN EXPLORER DATA (100% audited from reporte_corporativo_fraude_s6e11.md)
  const PATTERN_DATASETS = {
    auth: {
      title: "Tasa de fraude por método de autenticación (brecha de 12.9×)",
      max: 7.0,
      color: "#C53030",
      caption: "Hallazgo: operar sin autenticación (6.44%) multiplica por 12.9× el riesgo frente a Biometric (0.50%). Implicación: impulsar biometría/OTP como reto en Banda Ámbar ataca directamente la principal vulnerabilidad de canal.",
      items: [
        { label: "No Authentication", val: 6.44, disp: "6.44%", color: "#C53030" },
        { label: "3D Secure", val: 1.47, disp: "1.47%", color: "#2563EB" },
        { label: "OTP", val: 1.41, disp: "1.41%", color: "#2563EB" },
        { label: "PIN", val: 0.87, disp: "0.87%", color: "#0284C7" },
        { label: "Biometric", val: 0.50, disp: "0.50%", color: "#047857" },
      ],
    },
    merchant: {
      title: "Tasa de fraude por rubro del comercio (conversión rápida a efectivo)",
      max: 8.0,
      color: "#C53030",
      caption: "Hallazgo: Gift Cards (7.30%), Crypto Exchange (6.53%) y Gaming (5.51%) concentran las mayores tasas de fraude frente a rubros cotidianos como Groceries (1.11%). Implicación: priorizar controles dinámicos sobre rubros líquidos de alta conversión.",
      items: [
        { label: "Gift Cards", val: 7.30, disp: "7.30%", color: "#C53030" },
        { label: "Crypto Exchange", val: 6.53, disp: "6.53%", color: "#C53030" },
        { label: "Gaming", val: 5.51, disp: "5.51%", color: "#DC2626" },
        { label: "Electronics", val: 3.08, disp: "3.08%", color: "#D97706" },
        { label: "Streaming", val: 2.25, disp: "2.25%", color: "#D97706" },
        { label: "Travel", val: 1.86, disp: "1.86%", color: "#64748B" },
        { label: "Groceries / Online Retail", val: 1.11, disp: "1.11%", color: "#0284C7" },
      ],
    },
    flags: {
      title: "Efecto multiplicativo de banderas de riesgo simultáneas (0 a 5)",
      max: 100.0,
      color: "#C53030",
      caption: "Hallazgo: al pasar de 0 banderas activas (0.70%) a 3 (51.89%), 4 (83.93%) o 5 banderas simultáneas (100.0%), el riesgo escala de forma casi vertical. Implicación: las interacciones entre señales justifican árboles de profundidad d=2 frente a reglas aisladas.",
      items: [
        { label: "5 banderas activas (n=4)", val: 100.0, disp: "100.0%", color: "#991B1B" },
        { label: "4 banderas activas (n=112)", val: 83.93, disp: "83.93%", color: "#B91C1C" },
        { label: "3 banderas activas (n=1,268)", val: 51.89, disp: "51.89%", color: "#DC2626" },
        { label: "2 banderas activas (n=11,455)", val: 18.18, disp: "18.18%", color: "#D97706" },
        { label: "1 bandera activa (n=137,966)", val: 3.61, disp: "3.61%", color: "#2563EB" },
        { label: "0 banderas activas (n=549,155)", val: 0.70, disp: "0.70%", color: "#047857" },
      ],
    },
    age_amount: {
      title: "Exposición por edad del titular y modalidades por monto (curva en U)",
      max: 3.5,
      color: "#6D28D9",
      caption: "Hallazgo: la incidencia crece monotónicamente con la edad (0.41% en 18–25 años hasta 2.82% en >75 años) y dibuja una curva en U por monto (card testing en $1–$9: 1.63%, valle en $27–$32: 1.20%, liquidación en >$90: 2.92%). Implicación: evaluar sesgo/equidad regulatoria de customer_age antes de bloqueos automáticos.",
      items: [
        { label: "Monto decil superior (>$90)", val: 2.92, disp: "2.92%", color: "#C53030" },
        { label: "Edad > 75 años", val: 2.82, disp: "2.82%", color: "#6D28D9" },
        { label: "Edad 66–75 años", val: 2.57, disp: "2.57%", color: "#7C3AED" },
        { label: "Monto decil bajo ($1–$9, card testing)", val: 1.63, disp: "1.63%", color: "#D97706" },
        { label: "Consumo habitual ($27–$32)", val: 1.20, disp: "1.20%", color: "#0284C7" },
        { label: "Edad 18–25 años", val: 0.41, disp: "0.41%", color: "#047857" },
      ],
    },
  };

  function renderPatternChart(key) {
    const ds = PATTERN_DATASETS[key];
    const target = document.getElementById("pattern-chart");
    if (!ds || !target) return;
    let html = `<div style="font-weight:700;color:#0F172A;margin-bottom:14px;font-size:0.95rem;">${ds.title}</div><div class="bar-list">`;
    ds.items.forEach((it) => {
      const pct = Math.max(2, (it.val / ds.max) * 100).toFixed(1);
      html += `
        <div class="bar-row">
          <div class="bar-label" title="${it.label}">${it.label}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${it.color};"></div></div>
          <div class="bar-val">${it.disp}</div>
        </div>`;
    });
    html += `</div><div class="bar-caption">${ds.caption}</div>`;
    target.innerHTML = html;
  }

  document.querySelectorAll("[data-pattern]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-pattern]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderPatternChart(btn.dataset.pattern);
    });
  });
  renderPatternChart("auth");

  // 2. MODEL COMPARISON INTERACTIVE METRIC CHART (8 audited experiments)
  const MODELS = [
    { name: "1. LogisticRegression (Baseline)", family: "Lineal (GLM)", roc: 0.94139, rocStd: "± 0.00348", pr: 0.48623, logloss: 0.04725, brier: 0.01134, cpu: 79.8, winner: false, color: "#475569" },
    { name: "2. LightGBM Default (Raw)", family: "LightGBM", roc: 0.94420, rocStd: "± 0.00360", pr: 0.48145, logloss: 0.04708, brier: 0.01140, cpu: 157.5, winner: false, color: "#64748B" },
    { name: "3. LightGBM Tuned d=2 (Raw)", family: "LightGBM", roc: 0.94742, rocStd: "± 0.00291", pr: 0.51423, logloss: 0.04537, brier: 0.01096, cpu: 523.6, winner: false, color: "#2563EB" },
    { name: "4. LightGBM Tuned + FE", family: "LightGBM", roc: 0.94755, rocStd: "± 0.00276", pr: 0.51366, logloss: 0.04540, brier: 0.01097, cpu: 415.6, winner: false, color: "#2563EB" },
    { name: "5. XGBoost Tuned + FE", family: "XGBoost", roc: 0.94765, rocStd: "± 0.00317", pr: 0.51489, logloss: 0.04531, brier: 0.01095, cpu: 626.9, winner: false, color: "#0284C7" },
    { name: "6. HistGradientBoosting + FE", family: "Sklearn HGB", roc: 0.94728, rocStd: "± 0.00301", pr: 0.51240, logloss: 0.04550, brier: 0.01099, cpu: 603.9, winner: false, color: "#0284C7" },
    { name: "7A. Log-Odds Blend (40/40/20) ★", family: "Ensamble", roc: 0.94783, rocStd: "± 0.00301", pr: 0.51570, logloss: 0.04527, brier: 0.01094, cpu: 0.1, winner: true, color: "#6D28D9" },
    { name: "7B. Meta-Stacking Log-Odds (OOF)", family: "Ensamble", roc: 0.94777, rocStd: "± 0.00302", pr: 0.51529, logloss: 0.04528, brier: 0.01095, cpu: 7.7, winner: false, color: "#047857" },
  ];

  const METRIC_META = {
    roc: { label: "ROC-AUC CV (5 Folds) — mayor es mejor", min: 0.940, max: 0.9485, fmt: (m) => `${m.roc.toFixed(5)}`, note: "Restringir profundidad a max_depth=2 elevó el ROC-AUC en +0.00322 sobre LightGBM por defecto; el ensamble Log-Odds 40/40/20 lideró con 0.94783 ± 0.00301." },
    pr: { label: "PR-AUC / Average Precision (OOF) — mayor es mejor", min: 0.475, max: 0.520, fmt: (m) => `${m.pr.toFixed(5)}`, note: "El salto decisivo en clase minoritaria (1.67%) ocurrió al limitar profundidad a d=2 (+0.03278 PR-AUC). El ensamble 7A multiplicó por 30.9× el azar (0.0167)." },
    logloss: { label: "LogLoss (OOF) — menor implica mejor calibración", min: 0.0445, max: 0.0480, invert: true, fmt: (m) => `${m.logloss.toFixed(5)}`, note: "Menor LogLoss refleja probabilidades más confiables. 7A obtuvo el mínimo global (0.04527) sin distorsionar la prevalencia real con SMOTE." },
    brier: { label: "Brier Score (OOF) — menor implica mejor calibración cuadrática", min: 0.0108, max: 0.0115, invert: true, fmt: (m) => `${m.brier.toFixed(5)}`, note: "Con Brier = 0.01094, las probabilidades calibradas del ensamble permiten operar reglas de pérdida esperada (p̂ × monto)." },
  };

  function renderModelChart(metricKey) {
    const mm = METRIC_META[metricKey];
    const el = document.getElementById("model-metric-chart");
    if (!mm || !el) return;
    let html = `<div style="font-weight:700;color:#0F172A;margin-bottom:14px;font-size:0.93rem;">${mm.label}</div><div class="bar-list">`;
    MODELS.forEach((m) => {
      const raw = m[metricKey];
      const norm = mm.invert
        ? ((mm.max - raw) / (mm.max - mm.min)) * 88 + 10
        : ((raw - mm.min) / (mm.max - mm.min)) * 88 + 10;
      const pct = Math.max(8, Math.min(100, norm)).toFixed(1);
      html += `
        <div class="bar-row">
          <div class="bar-label" style="${m.winner ? "color:#6D28D9;font-weight:800;" : ""}" title="${m.name}">${m.name}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${m.color};"></div></div>
          <div class="bar-val" style="${m.winner ? "color:#6D28D9;" : ""}">${mm.fmt(m)}</div>
        </div>`;
    });
    html += `</div><div class="bar-caption">${mm.note}</div>`;
    el.innerHTML = html;
  }

  document.querySelectorAll("[data-metric]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-metric]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderModelChart(btn.dataset.metric);
    });
  });
  renderModelChart("roc");

  // 3. INTERACTIVE THREE-BAND THRESHOLD SIMULATOR (strictly audited table values!)
  const SCENARIOS = [
    {
      id: "top1", label: "Top 1% (t = 0.3533)", t: "0.3533",
      band: "Banda Roja — Bloqueo / Prioridad Máxima", badgeClass: "badge-red",
      vol: "6,999 (1.00%)", frauds: "4,566", recCases: "39.06%", recUsd: "41.01%",
      prec: "65.24%", lift: "39.1×",
      summary: "Máxima pureza de alerta: 2 de cada 3 operaciones alertadas son fraude confirmado, capturando 41.01% de la pérdida monetaria en apenas 1% del tráfico.",
    },
    {
      id: "optf1", label: "Óptimo F1 (t = 0.2530)", t: "0.2530",
      band: "Umbral Banda Roja (Fricción Mínima)", badgeClass: "badge-red",
      vol: "9,672 (1.38%)", frauds: "5,397", recCases: "46.20%", recUsd: "No tabulado*",
      prec: "55.80%", lift: "33.4×",
      summary: "Frontera recomendada para bloqueo automático o revisión prioritaria: deja intacto el 99.4% de las compras legítimas (solo 4,275 FP sobre 688,271 compras buenas).",
    },
    {
      id: "top2", label: "Top 2% (t = 0.1693)", t: "0.1693",
      band: "Banda Ámbar Alta — Step-Up Reforzado", badgeClass: "badge-amber",
      vol: "13,999 (2.00%)", frauds: "6,308", recCases: "53.97%", recUsd: "56.17%",
      prec: "45.06%", lift: "27.0×",
      summary: "Duplicando el volumen retado al 2%, la cobertura monetaria asciende a 56.17% de los dólares expuestos con casi la mitad de las alertas siendo fraude real.",
    },
    {
      id: "cost", label: "Óptimo Costo $15/FP (t = 0.1090)", t: "0.1090",
      band: "Banda Ámbar — Óptimo Económico Simulado", badgeClass: "badge-amber",
      vol: "2.90% del tráfico", frauds: "No tabulado*", recCases: "61.70%", recUsd: "Beneficio neto $637,937",
      prec: "35.50%", lift: "21.3×",
      summary: "Maximiza el beneficio neto simulado ($637,937) bajo costo proxy de $15 USD por alerta falsa y pérdida del 100% del monto en fraude no detectado.",
    },
    {
      id: "top5", label: "Top 5% (t = 0.0570) ★", t: "0.0570",
      band: "Umbral Banda Ámbar / Verde (Política Recomendada)", badgeClass: "badge-amber",
      vol: "34,998 (5.00%)", frauds: "8,404", recCases: "71.90%", recUsd: "74.37%",
      prec: "24.01%", lift: "14.4×",
      summary: "Frontera entre aprobación instantánea (95% del tráfico) y reto biométrico/OTP: captura 74.37% del dinero fraudulento (+3,007 fraudes extra sobre F1) manteniendo sin fricción al 96.1% de compras legítimas.",
    },
    {
      id: "top10", label: "Top 10% (t = 0.0238)", t: "0.0238",
      band: "Cobertura Amplia (Alta Fricción si se bloquea)", badgeClass: "badge-blue",
      vol: "69,996 (10.00%)", frauds: "9,707", recCases: "83.04%", recUsd: "85.14%",
      prec: "13.87%", lift: "8.3×",
      summary: "Solo viable mediante controles silenciosos o fricción mínima (ej. biometría pasiva), ya que la precisión desciende a 13.87% al escalar el volumen revisado.",
    },
    {
      id: "youden", label: "Índice Youden (t = 0.0150)", t: "0.0150",
      band: "Máximo J = 0.7493 (Referencia Estadística)", badgeClass: "badge-blue",
      vol: "14.13% del tráfico", frauds: "No tabulado*", recCases: "87.80%", recUsd: "No tabulado*",
      prec: "FPR 12.88%", lift: "No tabulado*",
      summary: "Punto que maximiza TPR − FPR (J = 0.7493). Útil como cota estadística superior, pero excesivo en fricción (12.88% de falsos positivos) para operación directa.",
    },
  ];

  const simBar = document.getElementById("sim-pills");
  function renderScenario(id) {
    const sc = SCENARIOS.find((s) => s.id === id) || SCENARIOS[4];
    document.querySelectorAll("[data-scen]").forEach((b) => {
      b.classList.toggle("active", b.dataset.scen === sc.id);
    });
    const out = document.getElementById("sim-output");
    if (!out) return;
    out.innerHTML = `
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px;">
        <div>
          <span class="badge ${sc.badgeClass}">${sc.band}</span>
          <h4 style="margin:8px 0 0;font-size:1.08rem;color:#0F172A;">Escenario: ${sc.label}</h4>
        </div>
        <div class="mono" style="font-size:0.9rem;font-weight:700;color:#0F1E36;background:#F1F5F9;padding:6px 12px;border-radius:8px;border:1px solid #CBD5E1;">
          Umbral t = ${sc.t}
        </div>
      </div>
      <div class="sim-grid">
        <div class="sim-stat"><div class="sim-stat-k">Volumen Alertado</div><div class="sim-stat-v">${sc.vol}</div></div>
        <div class="sim-stat"><div class="sim-stat-k">Recall Fraudes (Casos)</div><div class="sim-stat-v" style="color:#047857;">${sc.recCases}</div></div>
        <div class="sim-stat"><div class="sim-stat-k">Recall Monto / Beneficio</div><div class="sim-stat-v" style="color:#6D28D9;">${sc.recUsd}</div></div>
        <div class="sim-stat"><div class="sim-stat-k">Precisión · Lift</div><div class="sim-stat-v" style="color:#0284C7;">${sc.prec} · ${sc.lift}</div></div>
      </div>
      <p style="margin:14px 0 0;font-size:0.9rem;color:#334155;">${sc.summary}</p>
      <p style="margin:6px 0 0;font-size:0.78rem;color:#64748B;">*Las celdas marcadas como "No tabulado" respetan estrictamente la trazabilidad del reporte fuente sin extrapolar cifras no impresas en la celda 39 del cuaderno.</p>
    `;
  }

  if (simBar) {
    SCENARIOS.forEach((sc) => {
      const btn = document.createElement("button");
      btn.className = "pill-btn";
      btn.type = "button";
      btn.dataset.scen = sc.id;
      btn.textContent = sc.label;
      btn.addEventListener("click", () => renderScenario(sc.id));
      simBar.appendChild(btn);
    });
    renderScenario("top5");
  }

  // 4. SHAP GLOBAL & LOCAL INSPECTOR
  const SHAP_GLOBAL = [
    { name: "merchant_risk_score", val: 0.836, eng: false },
    { name: "velocity_score", val: 0.733, eng: false },
    { name: "cvv_retry_count", val: 0.519, eng: false },
    { name: "auth_method", val: 0.440, eng: false },
    { name: "is_new_merchant", val: 0.410, eng: false },
    { name: "customer_age", val: 0.409, eng: false },
    { name: "merchant_category", val: 0.150, eng: false },
    { name: "ip_country_mismatch", val: 0.128, eng: false },
    { name: "used_vpn", val: 0.124, eng: false },
    { name: "hours_since_last_txn", val: 0.123, eng: false },
    { name: "freq_customer_age (#11 · FE)", val: 0.117, eng: true },
    { name: "freq_hours_since_last_txn (#15 · FE)", val: 0.096, eng: true },
  ];

  const shapGlobalEl = document.getElementById("shap-global-bars");
  if (shapGlobalEl) {
    let html = '<div class="bar-list">';
    SHAP_GLOBAL.forEach((s) => {
      const pct = ((s.val / 0.88) * 100).toFixed(1);
      const col = s.eng ? "#6D28D9" : "#2563EB";
      html += `
        <div class="bar-row">
          <div class="bar-label mono" style="font-size:0.8rem;${s.eng ? "color:#6D28D9;" : ""}">${s.name}</div>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${col};"></div></div>
          <div class="bar-val">${s.val.toFixed(3)}</div>
        </div>`;
    });
    html += '</div><div class="bar-caption">Impacto medio absoluto |SHAP| en espacio log-odds sobre muestra estratificada de 5,000 transacciones (0.84 s en CPU). En púrpura se destacan las dos variables engineered que ingresaron al Top 15 global.</div>';
    shapGlobalEl.innerHTML = html;
  }

  const SHAP_LOCAL = {
    tp: {
      badge: '<span class="badge badge-red">Fraude Confirmado (TP) · Prob = 1.000</span>',
      note: "Descomposición auditable (Reason Codes Art. 22 GDPR): los reintentos de CVV, discrepancias de dirección/IP, falta de autenticación y uso de VPN empujan el riesgo al extremo superior.",
      maxAbs: 4.0,
      items: [
        { f: "cvv_retry_count = 2", v: +3.83 },
        { f: "billing_shipping_mismatch = 1", v: +2.25 },
        { f: "ip_country_mismatch = 1", v: +2.13 },
        { f: "auth_method = No Auth", v: +1.49 },
        { f: "used_vpn = 1", v: +1.36 },
        { f: "merchant_risk_score = 56.80", v: +1.28 },
        { f: "is_new_merchant = 0", v: -0.23 },
      ],
    },
    tn: {
      badge: '<span class="badge badge-green">Compra Legítima Aprobada (TN) · Prob = 0.0003</span>',
      note: "Perfil consistente de bajo riesgo: titular joven, comercio habitual con riesgo normal, cero reintentos de CVV y rubro cotidiano (Groceries) empujan el logit hacia cero.",
      maxAbs: 1.1,
      items: [
        { f: "customer_age = 24", v: -0.98 },
        { f: "merchant_risk_score = 30.50", v: -0.34 },
        { f: "is_new_merchant = 0", v: -0.20 },
        { f: "cvv_retry_count = 0", v: -0.19 },
        { f: "merchant_category = Groceries", v: -0.18 },
        { f: "freq_hours_since_last_txn", v: +0.15 },
      ],
    },
  };

  function renderLocalShap(mode) {
    const d = SHAP_LOCAL[mode];
    const el = document.getElementById("shap-local-box");
    if (!d || !el) return;
    let html = `<div style="margin-bottom:14px;">${d.badge}</div>`;
    d.items.forEach((it) => {
      const w = Math.min(48, (Math.abs(it.v) / d.maxAbs) * 48).toFixed(1);
      const isPos = it.v >= 0;
      const leftStyle = isPos ? `left:50%;width:${w}%;background:#C53030;` : `right:50%;width:${w}%;background:#0284C7;`;
      const sign = isPos ? `+${it.v.toFixed(2)}` : it.v.toFixed(2);
      html += `
        <div class="shap-local-row">
          <div class="mono" style="font-size:0.78rem;color:#0F172A;">${it.f}</div>
          <div class="shap-mid-track"><div class="shap-mid-zero"></div><div class="shap-mid-bar" style="${leftStyle}"></div></div>
          <div class="mono" style="text-align:right;font-weight:700;color:${isPos ? "#B91C1C" : "#0369A1"};">${sign}</div>
        </div>`;
    });
    html += `<div class="bar-caption">${d.note}</div>`;
    el.innerHTML = html;
  }

  document.querySelectorAll("[data-shap-local]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-shap-local]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderLocalShap(btn.dataset.shapLocal);
    });
  });
  renderLocalShap("tp");

  // 5. FULL 10-FIGURE SCIENTIFIC GALLERY + LIGHTBOX
  const FIGURES = [
    { src: "../assets/figures/01_csv_vs_parquet_benchmark.png", cat: "tech", title: "01 · Benchmark CSV vs. Apache Parquet Optimizado", desc: "Ahorro de 85.6% en disco (train: 94.0 → 13.6 MB), 88.5% en RAM (273.5 → 31.4 MB) y lectura 24.2× más rápida (5.32 s → 0.22 s)." },
    { src: "../assets/figures/02_target_distribution_imbalance.png", cat: "tech", title: "02 · Desbalance de Clases y Trampa del Accuracy", desc: "688,271 legítimas (98.33%) frente a 11,689 fraudes (1.67%, razón 58.88:1). Predecir siempre 0 daría 98.33% de Accuracy con 0% de detección." },
    { src: "../assets/figures/03_outliers_fraud_signal.png", cat: "exec", title: "03 · Outliers como Señal de Fraude (Contraste IQR)", desc: "Valores fuera de rango IQR concentran hasta 10.6× más fraude (reintentos CVV, riesgo de comercio, velocidad), justificando conservar el 100%." },
    { src: "../assets/figures/04_correlation_and_univariate_auc.png", cat: "tech", title: "04 · Correlaciones y ROC-AUC Univariado", desc: "Poder discriminativo individual liderado por merchant_risk_score (0.7489), velocity_score (0.7108) y cvv_retry_count (0.7081)." },
    { src: "../assets/figures/05_fraud_distributions_numeric_and_categorical.png", cat: "exec", title: "05 · Anatomía Comparativa del Fraude", desc: "Patrón en U por monto, brecha de 12.9× por autenticación, rubros líquidos (Gift Cards 7.30%, Crypto 6.53%) y efecto multiplicativo de banderas." },
    { src: "../assets/figures/06_model_comparison_cv.png", cat: "exec", title: "06 · Evolución Experimental en 5-Fold CV", desc: "Progresión desde LogisticRegression (0.94139) y LightGBM default (0.94420) hasta el ensamble Log-Odds 40/40/20 (ROC-AUC 0.94783, PR-AUC 0.51570)." },
    { src: "../assets/figures/07_roc_pr_curves_and_calibration.png", cat: "tech", title: "07 · Curvas ROC, Precision-Recall y Calibración OOF", desc: "Superioridad consistente del ensamble 7A en curva PR y adherencia a la diagonal de calibración perfecta (Brier Score 0.01094)." },
    { src: "../assets/figures/08_threshold_business_analysis_and_confusion.png", cat: "exec", title: "08 · Umbrales Operativos y Matrices de Confusión", desc: "Contraste entre Óptimo F1 (t=0.253, Prec 55.8%, Rec 46.2%) y política Top 5% (t=0.057, Rec 71.9%, 74.4% USD, Lift 14.4×)." },
    { src: "../assets/figures/09_shap_interpretability.png", cat: "exec", title: "09 · Interpretabilidad Global y Local (SHAP)", desc: "Top 15 señales globales en log-odds (incluidas freq_customer_age y freq_hours_since_last_txn) y Reason Codes locales para TP y TN." },
    { src: "../assets/figures/10_submission_sanity_distribution.png", cat: "tech", title: "10 · Verificación OOF vs. Test (submission.csv)", desc: "Consistencia global y en cola de alto riesgo (p ≥ 0.05) entre OOF y las 299,984 predicciones finales (KS = 0.00330, media 0.016641)." },
  ];

  const galGrid = document.getElementById("gallery-grid");
  let currentFilter = "all";
  let lbIndex = 0;

  function renderGallery(filter) {
    currentFilter = filter;
    if (!galGrid) return;
    const subset = filter === "all" ? FIGURES : FIGURES.filter((f) => f.cat === filter);
    galGrid.innerHTML = subset
      .map((f) => {
        const globalIdx = FIGURES.indexOf(f);
        const tag = f.cat === "exec" ? '<span class="badge badge-purple">Reporte Ejecutivo</span>' : '<span class="badge badge-blue">Soporte Técnico</span>';
        return `
          <article class="gallery-card" data-open-lb="${globalIdx}" tabindex="0" role="button" aria-label="Ampliar ${f.title}">
            <img src="${f.src}" alt="${f.title}" loading="lazy" />
            <div class="gallery-body">
              <div>${tag}</div>
              <h4>${f.title}</h4>
              <p>${f.desc}</p>
            </div>
          </article>`;
      })
      .join("");
  }

  document.querySelectorAll("[data-gal-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-gal-filter]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderGallery(btn.dataset.galFilter);
    });
  });
  renderGallery("all");

  // Lightbox logic (works for both gallery cards and embedded figures!)
  const lb = document.getElementById("lightbox");
  const lbImg = document.getElementById("lb-img");
  const lbTitle = document.getElementById("lb-title");
  const lbCap = document.getElementById("lb-cap");

  function openLightbox(idx) {
    lbIndex = (idx + FIGURES.length) % FIGURES.length;
    const f = FIGURES[lbIndex];
    lbImg.src = f.src;
    lbImg.alt = f.title;
    lbTitle.textContent = `${f.title} (${lbIndex + 1} / ${FIGURES.length})`;
    lbCap.textContent = f.desc;
    lb.classList.add("open");
    document.body.style.overflow = "hidden";
  }
  function closeLightbox() {
    lb.classList.remove("open");
    document.body.style.overflow = "";
  }

  document.addEventListener("click", (e) => {
    const trigger = e.target.closest("[data-open-lb]");
    if (trigger) {
      openLightbox(parseInt(trigger.dataset.openLb, 10));
    }
  });
  document.addEventListener("keydown", (e) => {
    if (!lb.classList.contains("open")) return;
    if (e.key === "Escape") closeLightbox();
    if (e.key === "ArrowRight") openLightbox(lbIndex + 1);
    if (e.key === "ArrowLeft") openLightbox(lbIndex - 1);
  });
  document.getElementById("lb-close")?.addEventListener("click", closeLightbox);
  document.getElementById("lb-prev")?.addEventListener("click", () => openLightbox(lbIndex - 1));
  document.getElementById("lb-next")?.addEventListener("click", () => openLightbox(lbIndex + 1));
  lb?.addEventListener("click", (e) => { if (e.target === lb) closeLightbox(); });

  // 6. COPY-TO-CLIPBOARD BUTTONS
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const code = btn.parentElement.querySelector("code")?.innerText || "";
      navigator.clipboard?.writeText(code).then(() => {
        const prev = btn.textContent;
        btn.textContent = "Copiado ✓";
        setTimeout(() => (btn.textContent = prev), 1500);
      });
    });
  });

  // 7. MOBILE NAV & SCROLL SPY
  const navToggle = document.getElementById("nav-toggle");
  const navLinks = document.getElementById("nav-links");
  navToggle?.addEventListener("click", () => navLinks.classList.toggle("open"));
  navLinks?.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => navLinks.classList.remove("open")));

  const sections = Array.from(document.querySelectorAll("section[id]"));
  const linkMap = new Map(Array.from(document.querySelectorAll(".nav-links a")).map((a) => [a.getAttribute("href"), a]));
  const obs = new IntersectionObserver(
    (entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) {
          linkMap.forEach((l) => l.classList.remove("active"));
          linkMap.get("#" + en.target.id)?.classList.add("active");
        }
      });
    },
    { rootMargin: "-25% 0px -65% 0px" }
  );
  sections.forEach((s) => obs.observe(s));
})();
