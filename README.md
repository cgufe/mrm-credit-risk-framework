# 🛡️ MRM Credit Risk Framework: Validación, Monitoreo de Estabilidad y Explicabilidad (XAI)

![Python](https://shields.io)
![Scikit-Learn](https://shields.io)
![SHAP](https://shields.io)
![Power BI](https://shields.io)
![Compliance](https://shields.io)

Framework integral de **Model Risk Management (MRM)** diseñado bajo estándares regulatorios bancarios (**SR 11-7**, **Basilea** y lineamientos de gestión de riesgo de crédito) para auditar el ciclo de vida de un modelo de **Probability of Default (PD)** en carteras de consumo.

El proyecto separa de forma desacoplada el **motor cuantitativo en Python** (entrenamiento, simulación de cosechas, métricas de discriminación/estabilidad y explicabilidad SHAP) de la **capa de gobierno y alerta temprana en Power BI**.

---

## 🎯 Objetivos del Proyecto

1. **Validación Independiente y Monitoreo Continuo:** Evaluar discriminación (**AUC-ROC, Gini, KS**), calibración (**Brier Score**, contraste PD predicha vs. tasa de default observada por deciles) y estabilidad poblacional (**PSI** y **CSI**).
2. **Detección Temprana de Deterioro (Data & Concept Drift):** Simular 12 cosechas mensuales (`2026-01` a `2026-12`) incorporando un escenario de estrés macroeconómico en el último trimestre para validar la activación automática de semáforos de apetito por el riesgo.
3. **Explicabilidad y Auditoría (XAI):** Implementar **SHAP** (*TreeExplainer*) a nivel global (drivers principales del modelo) y local (*Reason Codes* individuales para justificación de rechazos crediticios).

---

## 📊 Resultados y Evidencia Visual (Power BI & XAI)

### 1. Mes de Cartera Normal (Operación Estable)
Monitoreo de una cosecha en régimen normal (`PSI < 0.10`), mostrando estabilidad en la distribución de scores, métricas de discriminación dentro de umbral y calibración alineada entre la PD estimada y la mora observada.

![Mes Cartera Normal](./assets/normal.JPG)

### 2. Mes de Cartera en Deterioro (Escenario de Estrés)
Activación de alertas tempranas frente al choque macroeconómico del último trimestre (`PSI > 0.25`). Se evidencia el desplazamiento poblacional (*Data Drift*), descalibración de probabilidades y deterioro en el poder discriminante del modelo.

![Mes Cartera Deterioro](./assets/deterioro.JPG)

### 3. Explicabilidad del Modelo (SHAP Global y Reason Codes)
Descomposición de las variables más influyentes en la predicción de default mediante *TreeExplainer*, permitiendo auditar el comportamiento del modelo a nivel de portafolio y fundamentar decisiones individuales de crédito.

![Explicabilidad SHAP](./assets/explicabilidad.JPG)

---

## 🚦 Marco de Gobierno y Umbrales MRM

El tablero ejecutivo traduce los indicadores estadísticos en reglas de decisión mediante un sistema de semáforos alineado a las mejores prácticas de validación interna:

| Dimensión | Métrica | 🟢 Óptimo (Verde) | 🟡 Alerta (Amarillo) | 🔴 Crítico (Rojo) | Acción de Gobierno |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Estabilidad Poblacional** | **PSI** (Population Stability Index) | `< 0.10` | `0.10 - 0.25` | `> 0.25` | Revisión de originación / Recalibración |
| **Estabilidad de Variables** | **CSI** (Characteristic Stability Index) | `< 0.10` | `0.10 - 0.25` | `> 0.25` | Auditoría de *Data Drift* por feature |
| **Poder Discriminante** | **KS** (Kolmogorov-Smirnov) | `> 40%` | `30% - 40%` | `< 30%` | Evaluación de reentrenamiento |
| **Poder Discriminante** | **Gini / AUC-ROC** | `Gini > 0.50` | `0.35 - 0.50` | `< 0.35` | Comité de Riesgos / Ajuste de corte |
| **Calibración** | **Brier Score & Desviación PD** | `< 2% desv.` | `2% - 5% desv.` | `> 5% desv.` | Ajuste de intercepto / *Scaling* |

---

## 🏗️ Arquitectura del Pipeline

```text
mrm-credit-risk-framework/
├── assets/                     # Capturas del dashboard y gráficos de explicabilidad
│   ├── normal.JPG
│   ├── deterioro.JPG
│   └── explicabilidad.JPG
├── data_raw/                   # Carteras sintéticas de desarrollo y cosechas mensuales 2026
├── data_output/                # Tablas estructuradas exportadas para consumo de BI
├── models/                     # Artefacto serializado del modelo (pd_consumo_v1.joblib)
├── src/
│   ├── 01_train_model.py       # Generación de cartera, simulación de drift y entrenamiento PD
│   ├── 02_mrm_metrics.py       # Cálculo de KS, AUC, Gini, PSI, CSI y curvas de calibración
│   └── 03_explainability.py    # Cálculo de importancia global SHAP y Reason Codes locales
├── powerbi/
│   └── MRM_Cockpit.pbix        # Dashboard ejecutivo de monitoreo y diagnóstico MRM
├── requirements.txt            # Dependencias del entorno Python
└── README.md
```

---

## 🚀 Instalación y Ejecución

### 1. Clonar el repositorio e instalar dependencias
```bash
git clone https://github.com
cd mrm-credit-risk-framework
pip install -r requirements.txt
```

### 2. Ejecutar el pipeline cuantitativo en orden
```bash
# Paso 1: Entrenar modelo base PD y generar cosechas 2026 (normal + estrés)
python src/01_train_model.py

# Paso 2: Calcular métricas de validación, calibración y drift (PSI/CSI)
python src/02_mrm_metrics.py

# Paso 3: Generar valores SHAP globales y Reason Codes locales
python src/03_explainability.py
```

### 3. Visualizar en Power BI
1. Abre el archivo `powerbi/MRM_Cockpit.pbix` en **Power BI Desktop**.
2. Haz clic en **Actualizar** (*Refresh*) para cargar los resultados generados en `data_output/`.

---

## 🛠️ Stack Tecnológico

* **Lenguaje & Procesamiento:** Python (`pandas`, `numpy`, `scipy`)
* **Modelado & Validación:** `scikit-learn`, `joblib`
* **Explicabilidad (XAI):** `shap` (*TreeExplainer*)
* **Visualización & Gobierno:** Microsoft Power BI (DAX, modelado estrella, alertas dinámicas)
