import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
TARGET = 'excluded'
REVIEW_SHARE = 0.01

CATEGORICAL_COLUMNS = ['state', 'provider_type']
TOTAL_COLUMNS = [
    'tot_hcpcs_cds', 'tot_benes', 'tot_srvcs',
    'tot_sbmtd_chrg', 'tot_mdcr_alowd_amt', 'tot_mdcr_pymt_amt',
]
PATIENT_COLUMNS = ['bene_avg_age', 'bene_avg_risk_scre']
SHARE_COLUMNS = {
    'dual_share': 'bene_dual_cnt',
    'female_share': 'bene_feml_cnt',
    'under_65_share': 'bene_age_lt_65_cnt',
}
CONDITION_COLUMNS = [
    'bene_cc_bh_adhd_othcd_v1_pct', 'bene_cc_bh_alcohol_drug_v1_pct', 'bene_cc_bh_tobacco_v1_pct',
    'bene_cc_bh_alz_nonalzdem_v2_pct', 'bene_cc_bh_anxiety_v1_pct', 'bene_cc_bh_bipolar_v1_pct',
    'bene_cc_bh_mood_v2_pct', 'bene_cc_bh_depress_v1_pct', 'bene_cc_bh_pd_v1_pct',
    'bene_cc_bh_ptsd_v1_pct', 'bene_cc_bh_schizo_othpsy_v1_pct', 'bene_cc_ph_asthma_v2_pct',
    'bene_cc_ph_afib_v2_pct', 'bene_cc_ph_cancer6_v2_pct', 'bene_cc_ph_ckd_v2_pct',
    'bene_cc_ph_copd_v2_pct', 'bene_cc_ph_diabetes_v2_pct', 'bene_cc_ph_hf_nonihd_v2_pct',
    'bene_cc_ph_hyperlipidemia_v2_pct', 'bene_cc_ph_hypertension_v2_pct', 'bene_cc_ph_ischemicheart_v2_pct',
    'bene_cc_ph_osteoporosis_v2_pct', 'bene_cc_ph_parkinson_v2_pct', 'bene_cc_ph_arthritis_v2_pct',
    'bene_cc_ph_stroke_tia_v2_pct',
]
RATIO_COLUMNS = ['srvcs_per_bene', 'pymt_per_bene', 'pymt_per_srvc', 'chrg_to_alowd', 'drug_share']
COMPARED_COLUMNS = [
    'tot_hcpcs_cds', 'tot_benes', 'tot_mdcr_pymt_amt',
    'srvcs_per_bene', 'pymt_per_bene', 'pymt_per_srvc',
]
FEATURES = (
    CATEGORICAL_COLUMNS + ['is_organization'] + TOTAL_COLUMNS + RATIO_COLUMNS
    + list(SHARE_COLUMNS) + [f'{share}_suppressed' for share in SHARE_COLUMNS]
    + PATIENT_COLUMNS + CONDITION_COLUMNS
    + [f'{column}_vs_specialty' for column in COMPARED_COLUMNS]
)

XGB_PARAMS = {
    'eta': 0.1,
    'max_depth': 2,
    'min_child_weight': 1,
    'objective': 'binary:logistic',
    'eval_metric': 'auc',
    'nthread': 8,
    'seed': 1,
    'verbosity': 1,
}
NUM_BOOST_ROUND = 259


def prepare_features(data):
    """Transform raw provider rows; reuse this function during inference."""
    df = data.copy()
    df['is_organization'] = df['entity_type'].eq('O').astype(int)
    df[CONDITION_COLUMNS] = df[CONDITION_COLUMNS].fillna(0)

    df['srvcs_per_bene'] = np.log1p(df['tot_srvcs'] / df['tot_benes'])
    df['pymt_per_bene'] = np.log1p(df['tot_mdcr_pymt_amt'] / df['tot_benes'])
    df['pymt_per_srvc'] = np.log1p(df['tot_mdcr_pymt_amt'] / df['tot_srvcs'])
    df['chrg_to_alowd'] = np.log1p(df['tot_sbmtd_chrg'] / df['tot_mdcr_alowd_amt'])
    df['drug_share'] = (
        df['drug_mdcr_pymt_amt'].fillna(0) / df['tot_mdcr_pymt_amt'].replace(0, np.nan)
    ).fillna(0)
    for share, count in SHARE_COLUMNS.items():
        df[f'{share}_suppressed'] = df[count].isna().astype(int)
        df[share] = df[count].fillna(0) / df['tot_benes']

    df[TOTAL_COLUMNS] = np.log1p(df[TOTAL_COLUMNS])
    return df


def specialty_medians(df):
    medians = df.groupby('provider_type')[COMPARED_COLUMNS].median()
    medians.loc['all'] = df[COMPARED_COLUMNS].median()
    return medians


def add_specialty_comparison(df, medians):
    df = df.copy()
    specialty = df['provider_type'].where(df['provider_type'].isin(medians.index), 'all')
    expected = medians.loc[specialty].set_index(df.index)
    for column in COMPARED_COLUMNS:
        df[f'{column}_vs_specialty'] = df[column] - expected[column]
    return df


def real_probability(y_pred, negative_weight):
    """Undo the negative sampling so the probability matches the real prevalence."""
    return y_pred / (y_pred + (1 - y_pred) * negative_weight)


def fit(df):
    medians = specialty_medians(df)
    dv = DictVectorizer(sparse=False)
    X = dv.fit_transform(add_specialty_comparison(df, medians)[FEATURES].to_dict(orient='records'))
    dtrain = xgb.DMatrix(X, label=df[TARGET].values, feature_names=list(dv.get_feature_names_out()))
    model = xgb.train(XGB_PARAMS, dtrain, num_boost_round=NUM_BOOST_ROUND)
    return medians, dv, model


def predict_probability(df, medians, dv, model, negative_weight):
    X = dv.transform(add_specialty_comparison(df, medians)[FEATURES].to_dict(orient='records'))
    if not np.isfinite(X).all():
        raise ValueError('Provider fields must produce finite features.')
    y_pred = model.predict(xgb.DMatrix(X, feature_names=list(dv.get_feature_names_out())))
    return real_probability(y_pred, negative_weight)


def top_share(y_pred, weights, share):
    """Select the highest scores until they cover the given share of real providers."""
    order = np.argsort(-y_pred, kind='stable')
    return order[np.cumsum(weights[order]) <= share * weights.sum()]


def train(data_path, output_path):
    df = pd.read_csv(data_path, dtype={'npi': str})
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError(f'Expected {TARGET} to contain 0 and 1.')
    negative_weight = float(df.loc[df[TARGET] == 0, 'sample_weight'].iloc[0])

    df = prepare_features(df)
    full_train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[TARGET])
    df_train, df_val = train_test_split(
        full_train, test_size=0.25, random_state=42, stratify=full_train[TARGET]
    )

    y_pred = predict_probability(df_val, *fit(df_train), negative_weight)
    threshold = float(y_pred[top_share(y_pred, df_val['sample_weight'].values, REVIEW_SHARE)].min())

    medians, dv, model = fit(full_train)
    y_pred = predict_probability(test, medians, dv, model, negative_weight)
    y_test = test[TARGET].values
    weights = test['sample_weight'].values
    print(f'Training rows: {len(full_train)} | Test rows: {len(test)}')
    print(f'Test PR AUC: {average_precision_score(y_test, y_pred, sample_weight=weights):.4f}')
    print(f'Test ROC AUC: {roc_auc_score(y_test, y_pred):.3f}')
    for share in [0.01, 0.05]:
        selected = top_share(y_pred, weights, share)
        found = y_test[selected].sum()
        print(f'Test top {share:.0%}: precision {found / weights[selected].sum():.4f} | '
              f'recall {found / y_test.sum():.3f}')
    print(f'Review threshold: {threshold:.6f}')

    artifact = {
        'dv': dv,
        'model': model,
        'medians': medians,
        'features': FEATURES,
        'negative_weight': negative_weight,
        'threshold': threshold,
        'model_type': 'xgboost',
        'xgb_params': XGB_PARAMS,
        'num_boost_round': NUM_BOOST_ROUND,
    }
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('wb') as f:
        pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Saved model and vectorizer to {output_path.resolve()}')


def main():
    parser = argparse.ArgumentParser(description='Train the exclusion model and save it.')
    parser.add_argument('--data', type=Path, default=BASE_DIR / 'data.csv')
    parser.add_argument('--output', type=Path, default=BASE_DIR / 'model.bin')
    args = parser.parse_args()
    train(args.data, args.output)


if __name__ == '__main__':
    main()
