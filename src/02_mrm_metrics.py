import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import ks_2samp

def calculate_ks(y_true, y_pred_prob):
    """Estadístico Kolmogorov-Smirnov (capacidad de separación buenos vs malos)."""
    prob_bad = y_pred_prob[y_true == 1]
    prob_good = y_pred_prob[y_true == 0]
    ks_stat, _ = ks_2samp(prob_bad, prob_good)
    return round(float(ks_stat), 4)

def calculate_psi(expected, actual, buckets=10):
    """Population Stability Index (PSI) para monitoreo de estabilidad."""
    breakpoints = np.quantile(expected, np.linspace(0, 1, buckets + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 3:
        return 0.0
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    expected_counts = np.histogram(expected, breakpoints)[0] / len(expected)
    actual_counts = np.histogram(actual, breakpoints)[0] / len(actual)

    expected_counts = np.where(expected_counts == 0, 0.0001, expected_counts)
    actual_counts = np.where(actual_counts == 0, 0.0001, actual_counts)

    psi = np.sum((actual_counts - expected_counts) * np.log(actual_counts / expected_counts))
    return round(float(psi), 4)

def assign_semaforo(metric, value):
    """Reglas de apetito por el riesgo (Risk Appetite Framework)."""
    if metric == 'PSI':
        if value < 0.10: return 'Verde'
        elif value < 0.25: return 'Ambar'
        else: return 'Rojo'
    elif metric == 'KS':
        if value >= 0.38: return 'Verde'
        elif value >= 0.30: return 'Ambar'
        else: return 'Rojo'
    elif metric == 'AUC':
        if value >= 0.75: return 'Verde'
        elif value >= 0.70: return 'Ambar'
        else: return 'Rojo'

def main():
    print("--- EJECUTANDO MOTOR DE VALIDACIÓN Y MONITOREO MRM ---")
    
    # 1. Cargar modelo y datos
    artifact = joblib.load('models/pd_consumo_v1.joblib')
    model = artifact['model']
    features = artifact['features']

    df_base = pd.read_csv('data_raw/baseline_validation.csv')
    df_prod = pd.read_csv('data_raw/production_cohorts_2026.csv')

    # Estandarizar nombre de columna para compatibilidad directa con Power BI
    if 'periodo' in df_prod.columns:
        df_prod = df_prod.rename(columns={'periodo': 'Periodo'})

    # Predicciones baseline (referencia esperada)
    df_base['pd_pred'] = model.predict_proba(df_base[features])[:, 1]
    df_prod['pd_pred'] = model.predict_proba(df_prod[features])[:, 1]

    monthly_results = []
    csi_results = []

    # 2. Evaluar cada cosecha mensual contra el Baseline
    for periodo, group in df_prod.groupby('Periodo'):
        y_true = group['default_flag'].values
        y_prob = group['pd_pred'].values

        auc = round(float(roc_auc_score(y_true, y_prob)), 4)
        gini = round(2 * auc - 1, 4)
        ks = calculate_ks(y_true, y_prob)
        brier = round(float(brier_score_loss(y_true, y_prob)), 4)
        psi_score = calculate_psi(df_base['pd_pred'].values, y_prob, buckets=10)

        pd_esperada_media = round(float(y_prob.mean()), 4)
        tasa_default_real = round(float(y_true.mean()), 4)
        error_calibracion = round(tasa_default_real - pd_esperada_media, 4)

        monthly_results.append({
            'Periodo': periodo,
            'Modelo_ID': 'PD_CONSUMO_V1',
            'Tier_Criticidad': 'Tier 1 - Alto Impacto',
            'N_Operaciones': len(group),
            'PD_Esperada_Media': pd_esperada_media,
            'Tasa_Default_Observada': tasa_default_real,
            'Error_Calibracion': error_calibracion,
            'AUC_ROC': auc,
            'Gini': gini,
            'KS': ks,
            'Brier_Score': brier,
            'PSI_Score': psi_score,
            'Semaforo_PSI': assign_semaforo('PSI', psi_score),
            'Semaforo_KS': assign_semaforo('KS', ks),
            'Semaforo_AUC': assign_semaforo('AUC', auc)
        })

        # 3. Calcular CSI (Characteristic Stability Index) por cada variable explicativa
        for feat in features:
            csi_val = calculate_psi(df_base[feat].values, group[feat].values, buckets=10)
            csi_results.append({
                'Periodo': periodo,
                'Variable': feat,
                'CSI': csi_val,
                'Semaforo_CSI': assign_semaforo('PSI', csi_val)
            })

    # 4. Generar tabla de calibración por deciles (para curva de calibración en Power BI)
    df_prod['Decil_Riesgo'] = pd.qcut(df_prod['pd_pred'], q=10, labels=[f"D{i}" for i in range(1, 11)])
    calibration_df = df_prod.groupby(['Periodo', 'Decil_Riesgo'], observed=False).agg(
        Clientes=('default_flag', 'count'),
        PD_Predicha=('pd_pred', 'mean'),
        Default_Observado=('default_flag', 'mean')
    ).reset_index()
    calibration_df['PD_Predicha'] = calibration_df['PD_Predicha'].round(4)
    calibration_df['Default_Observado'] = calibration_df['Default_Observado'].round(4)

    # 5. Exportar tablas finales para Power BI (formato regional español: sep=';', decimal=',')
    df_monthly_out = pd.DataFrame(monthly_results)
    df_csi_out = pd.DataFrame(csi_results)

    df_monthly_out.to_csv('data_output/mrm_monthly_monitoring.csv', index=False, sep=';', decimal=',')
    df_csi_out.to_csv('data_output/mrm_variable_csi.csv', index=False, sep=';', decimal=',')
    calibration_df.to_csv('data_output/mrm_calibration_deciles.csv', index=False, sep=';', decimal=',')

    print("Tablas exportadas exitosamente a 'data_output/':")
    print(df_monthly_out[['Periodo', 'AUC_ROC', 'KS', 'PSI_Score', 'Semaforo_PSI']].to_string(index=False))
    
if __name__ == "__main__":
    main()