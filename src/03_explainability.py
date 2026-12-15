import joblib
import shap
import numpy as np
import pandas as pd

def generate_reason_code(row, feature_labels):
    """Identifica las 2 variables que más empujaron al alza el riesgo de un cliente."""
    shap_cols = [f"shap_{f}" for f in feature_labels.keys()]
    vals = row[shap_cols].values.astype(float)
    
    # Ordenar índices de mayor contribución positiva al riesgo (SHAP > 0)
    top_indices = np.argsort(vals)[::-1][:2]
    reasons = []
    for idx in top_indices:
        if vals[idx] > 0:
            feat_key = list(feature_labels.keys())[idx]
            reasons.append(feature_labels[feat_key])
    return " + ".join(reasons) if reasons else "Perfil dentro de parámetros normales"

def main():
    print("--- EJECUTANDO MÓDULO DE EXPLICABILIDAD (XAI / SHAP) ---")

    # 1. Cargar modelo entrenado y datos de producción
    artifact = joblib.load('models/pd_consumo_v1.joblib')
    model = artifact['model']
    features = artifact['features']

    df_prod = pd.read_csv('data_raw/production_cohorts_2026.csv')
    if 'periodo' in df_prod.columns:
        df_prod = df_prod.rename(columns={'periodo': 'Periodo'})

    df_prod['pd_pred'] = model.predict_proba(df_prod[features])[:, 1]

    # Diccionario de nombres ejecutivos para Power BI y Auditoría
    feature_labels = {
        'carga_financiera': 'Carga Financiera (Deuda/Ingreso)',
        'uso_linea_credito': 'Uso de Línea de Crédito (%)',
        'dias_mora_max_12m': 'Mora Máxima Histórica (12m)',
        'consultas_buro_6m': 'Consultas en Buró (6m)',
        'edad': 'Edad del Titular',
        'antiguedad_laboral_meses': 'Antigüedad Laboral',
        'ingreso_mensual_usd': 'Ingreso Mensual'
    }

    # 2. Calcular valores SHAP (muestra estratificada de 2.400 casos: 200 por mes)
    df_sample = df_prod.groupby('Periodo', group_keys=False).sample(n=200, random_state=42).reset_index(drop=True)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df_sample[features])

    # Compatibilidad entre versiones de SHAP
    if isinstance(shap_values, list):
        shap_matrix = shap_values[1]
    elif len(shap_values.shape) == 3:
        shap_matrix = shap_values[:, :, 1]
    else:
        shap_matrix = shap_values

    # 3. Tabla A: Importancia Global de Variables por Periodo (Global XAI)
    shap_df = pd.DataFrame(shap_matrix, columns=features)
    shap_df['Periodo'] = df_sample['Periodo']

    global_importance = []
    for periodo, group in shap_df.groupby('Periodo'):
        mean_abs = group[features].abs().mean()
        total_impact = mean_abs.sum()
        for feat in features:
            global_importance.append({
                'Periodo': periodo,
                'Variable': feat,
                'Variable_Etiqueta': feature_labels[feat],
                'Mean_Abs_SHAP': round(float(mean_abs[feat]), 4),
                'Peso_Relativo_Pct': round(float(mean_abs[feat] / total_impact), 4)
            })

    df_global_xai = pd.DataFrame(global_importance)
    df_global_xai.to_csv('data_output/mrm_shap_global.csv', index=False, sep=';', decimal=',')

    # 4. Tabla B: Auditoría Local de Casos (Local XAI & Reason Codes)
    for i, feat in enumerate(features):
        df_sample[f"shap_{feat}"] = shap_matrix[:, i].round(4)

    df_sample['Cliente_ID'] = [f"CLI-{10000 + idx}" for idx in range(len(df_sample))]
    df_sample['Reason_Codes'] = df_sample.apply(lambda r: generate_reason_code(r, feature_labels), axis=1)

    audit_cases = (
        df_sample.sort_values(['Periodo', 'pd_pred'], ascending=[True, False])
        .groupby('Periodo')
        .head(10)
        .copy()
    )

    cols_export = [
        'Periodo', 'Cliente_ID', 'pd_pred', 'default_flag',
        'carga_financiera', 'uso_linea_credito', 'dias_mora_max_12m',
        'consultas_buro_6m', 'Reason_Codes'
    ]
    audit_cases['pd_pred'] = audit_cases['pd_pred'].round(4)
    audit_cases[cols_export].to_csv('data_output/mrm_shap_local_audit.csv', index=False, sep=';', decimal=',')

    print("Archivos de explicabilidad generados en 'data_output/' (formato regional ';' y ','):")
    print("1. mrm_shap_global.csv")
    print("2. mrm_shap_local_audit.csv\n")
    
    latest_xai = df_global_xai[df_global_xai['Periodo'] == '2026-12'].sort_values(by='Mean_Abs_SHAP', ascending=False)
    print("Ranking de Drivers del Modelo en 2026-12:")
    print(latest_xai[['Variable_Etiqueta', 'Mean_Abs_SHAP', 'Peso_Relativo_Pct']].to_string(index=False))

if __name__ == "__main__":
    main()