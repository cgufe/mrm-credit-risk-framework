import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

# Configuración de reproducibilidad
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

def ensure_directories():
    for folder in ['data_raw', 'data_output', 'models']:
        os.makedirs(folder, exist_ok=True)

def generate_realistic_credit_data(n_samples, is_drift_period=False, drift_severity=0.0):
    """
    Genera una cartera sintética de crédito de consumo con correlaciones bancarias realistas.
    Si is_drift_period=True, simula un deterioro macroeconómico (aumento de carga financiera y mora).
    """
    # 1. Variables demográficas y financieras base
    edad = np.random.normal(loc=41, scale=11, size=n_samples).clip(21, 75).astype(int)
    antiguedad_laboral_meses = np.random.gamma(shape=2.5, scale=24, size=n_samples).clip(3, 360).astype(int)
    ingreso_mensual_usd = np.random.lognormal(mean=7.4, sigma=0.55, size=n_samples).clip(600, 15000).round(2)
    
    # Carga financiera (Deuda / Ingreso) y Uso de línea de crédito (%)
    carga_financiera = np.random.beta(a=2.2, b=5.0, size=n_samples) * 0.85
    uso_linea_credito = np.random.beta(a=1.8, b=2.5, size=n_samples)
    
    # Consultas en buró últimos 6 meses y días de mora máxima histórica (12m)
    consultas_buro_6m = np.random.poisson(lam=1.2, size=n_samples)
    dias_mora_max_12m = np.random.choice(
        [0, 15, 30, 60, 90], 
        size=n_samples, 
        p=[0.76, 0.12, 0.06, 0.04, 0.02]
    )

    # Inyección de Drift Macroeconómico (simulando alza de tasas / inflación en meses finales)
    if is_drift_period and drift_severity > 0:
        carga_financiera = (carga_financiera * (1 + 0.35 * drift_severity)).clip(0, 0.98)
        uso_linea_credito = (uso_linea_credito + 0.18 * drift_severity).clip(0, 1.0)
        consultas_buro_6m = consultas_buro_6m + np.random.poisson(lam=0.8 * drift_severity, size=n_samples)

    # 2. Función latente de riesgo (Log-Odds) basada en lógica experta de riesgo de crédito
    logit = (
        -3.4
        + 2.8 * carga_financiera
        + 1.6 * uso_linea_credito
        + 0.035 * dias_mora_max_12m
        + 0.22 * consultas_buro_6m
        - 0.018 * edad
        - 0.005 * antiguedad_laboral_meses
        - 0.00008 * ingreso_mensual_usd
    )

    # Si hay Concept Drift severo, la sensibilidad al endeudamiento aumenta
    if is_drift_period and drift_severity > 0.5:
        logit += 0.45 * drift_severity * (carga_financiera > 0.45).astype(float)

    # Conversión a probabilidad real de default y simulación del evento binario (Default 90+ días a 12m)
    prob_default_real = 1 / (1 + np.exp(-logit))
    default_flag = np.random.binomial(n=1, p=prob_default_real)

    df = pd.DataFrame({
        'edad': edad,
        'antiguedad_laboral_meses': antiguedad_laboral_meses,
        'ingreso_mensual_usd': ingreso_mensual_usd,
        'carga_financiera': carga_financiera.round(4),
        'uso_linea_credito': uso_linea_credito.round(4),
        'consultas_buro_6m': consultas_buro_6m,
        'dias_mora_max_12m': dias_mora_max_12m,
        'default_flag': default_flag
    })
    return df

def main():
    print("--- INICIANDO PIPELINE DE ENTRENAMIENTO (CP1) ---")
    ensure_directories()

    # 1. Generar cohorte de desarrollo (Train / OOT Baseline)
    df_dev = generate_realistic_credit_data(n_samples=12000, is_drift_period=False)
    df_dev['periodo'] = '2025-00_DEV'
    
    # Split entrenamiento (80%) y validación interna (20%)
    train_idx = df_dev.sample(frac=0.8, random_state=RANDOM_SEED).index
    df_train = df_dev.loc[train_idx].copy()
    df_val = df_dev.drop(train_idx).copy()

    features = [
        'edad', 'antiguedad_laboral_meses', 'ingreso_mensual_usd',
        'carga_financiera', 'uso_linea_credito', 'consultas_buro_6m', 'dias_mora_max_12m'
    ]

    # 2. Entrenar modelo de Probability of Default (PD)
    # Se restringe profundidad y regularización (práctica estándar en banca para evitar overfitting)
    model = HistGradientBoostingClassifier(
        max_iter=150,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=5.0,
        random_state=RANDOM_SEED
    )
    model.fit(df_train[features], df_train['default_flag'])

    # Evaluación Baseline
    val_probs = model.predict_proba(df_val[features])[:, 1]
    auc_base = roc_auc_score(df_val['default_flag'], val_probs)
    brier_base = brier_score_loss(df_val['default_flag'], val_probs)
    print(f"Modelo PD entrenado exitosamente | Tasa Default Base: {df_train['default_flag'].mean():.2%}")
    print(f"Métricas Validación Interna -> AUC-ROC: {auc_base:.4f} | Brier Score: {brier_base:.4f}")

    # 3. Generar 12 cosechas mensuales de producción (2026-01 a 2026-12)
    # Meses 1-7: Estables | Meses 8-9: Deterioro leve | Meses 10-12: Estrés macroeconómico
    monitoring_cohorts = []
    drift_schedule = {
        1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0, 7: 0.05,
        8: 0.25, 9: 0.45, 10: 0.75, 11: 0.90, 12: 1.00
    }

    for month, severity in drift_schedule.items():
        periodo_str = f"2026-{month:02d}"
        df_month = generate_realistic_credit_data(
            n_samples=1500, 
            is_drift_period=(severity > 0), 
            drift_severity=severity
        )
        df_month['periodo'] = periodo_str
        monitoring_cohorts.append(df_month)

    df_production = pd.concat(monitoring_cohorts, ignore_index=True)

    # 4. Guardar artefactos y datos crudos
    joblib.dump({'model': model, 'features': features}, 'models/pd_consumo_v1.joblib')
    df_val.to_csv('data_raw/baseline_validation.csv', index=False)
    df_production.to_csv('data_raw/production_cohorts_2026.csv', index=False)
    print("Artefactos guardados en 'models/' y datasets en 'data_raw/'.")

if __name__ == "__main__":
    main()