# 🛡️ MRM Credit Risk Framework: Validación, Monitoreo de Estabilidad y Explicabilidad (XAI)

Framework integral de **Model Risk Management (MRM)** diseñado bajo estándares regulatorios bancarios (**SR 11-7**, **Basilea** y lineamientos de gestión de riesgo de crédito) para auditar el ciclo de vida de un modelo de **Probability of Default (PD)** en carteras de consumo.

El proyecto separa de forma desacoplada el **motor cuantitativo en Python** (entrenamiento, simulación de cosechas, métricas de discriminación/estabilidad y explicabilidad SHAP) de la **capa de gobierno y alerta temprana en Power BI**.

---

## 🎯 Objetivos del Proyecto

1. **Validación Independiente y Monitoreo Continuo:** Evaluar discriminación (**AUC-ROC, Gini, KS**), calibración (**Brier Score**, contraste PD predicha vs. tasa de default observada por deciles) y estabilidad poblacional (**PSI** y **CSI**).
2. **Detección Temprana de Deterioro (Data & Concept Drift):** Simular 12 cosechas mensuales (`2026-01` a `2026-12`) incorporando un escenario de estrés macroeconómico en el último trimestre para validar la activación automática de semáforos de apetito por el riesgo.
3. **Explicabilidad y Auditoría (XAI):** Implementar **SHAP** (*TreeExplainer*) a nivel global (drivers principales del modelo) y local (*Reason Codes* individuales para justificación de rechazos crediticios).

---

## 🏗️ Arquitectura del Pipeline

```text
mrm-credit-risk-framework/
├── data_raw/                   # Carteras sintéticas de desarrollo y cosechas mensuales 2026
├── data_output/                # Tablas estructuradas exportadas para consumo de BI
├── models/                     # Artefacto serializado del modelo (pd_consumo_v1.joblib)
├── src/
│   ├── 01_train_model.py       # Generación de cartera, simulación de drift y entrenamiento PD
│   ├── 02_mrm_metrics.py       # Cálculo de KS, AUC, Gini, PSI, CSI y curvas de calibración
│   └── 03_explainability.py    # Cálculo de importancia global SHAP y Reason Codes locales
├── powerbi/
│   └── MRM_Cockpit.pbix        # Dashboard ejecutivo de monitoreo y diagnóstico MRM
└── README.md