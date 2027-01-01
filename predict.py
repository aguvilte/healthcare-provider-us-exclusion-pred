"""Serve the trained exclusion model with Flask."""

import hashlib
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
from werkzeug.exceptions import BadRequest

from train import (
    CATEGORICAL_COLUMNS, CONDITION_COLUMNS, PATIENT_COLUMNS, SHARE_COLUMNS, TOTAL_COLUMNS,
    predict_probability, prepare_features,
)

MODEL_PATH = Path(os.getenv('MODEL_PATH', Path(__file__).with_name('model.bin')))

with MODEL_PATH.open('rb') as model_file:
    artifact = pickle.load(model_file)
MODEL_SHA256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
if artifact.get('model_type') != 'xgboost':
    raise ValueError('Expected the XGBoost artifact. Run train.py to regenerate model.bin.')
threshold = artifact['threshold']

TEXT_FIELDS = ['entity_type'] + CATEGORICAL_COLUMNS
REQUIRED_NUMBERS = TOTAL_COLUMNS + PATIENT_COLUMNS
# CMS leaves these blank when they cover fewer than 11 patients.
OPTIONAL_NUMBERS = ['drug_mdcr_pymt_amt'] + list(SHARE_COLUMNS.values()) + CONDITION_COLUMNS
POSITIVE_FIELDS = ['tot_benes', 'tot_srvcs', 'tot_mdcr_alowd_amt']

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 64 * 1024


def normalize_record(record):
    """Validate one raw provider."""
    if not isinstance(record, dict):
        raise ValueError('Expected a JSON object representing one provider.')
    missing = [field for field in TEXT_FIELDS + REQUIRED_NUMBERS if record.get(field) is None]
    if missing:
        raise ValueError(f'Missing required fields: {", ".join(missing)}')
    record = {field: record.get(field) for field in TEXT_FIELDS + REQUIRED_NUMBERS + OPTIONAL_NUMBERS}
    for field in TEXT_FIELDS:
        if not isinstance(record[field], str) or not record[field].strip():
            raise ValueError(f'{field} must be a non-empty string.')
    if record['entity_type'] not in ('I', 'O'):
        raise ValueError('entity_type must be I (individual) or O (organization).')
    for field in REQUIRED_NUMBERS + OPTIONAL_NUMBERS:
        value = record[field]
        if value is None:
            record[field] = np.nan
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f'{field} must be a finite number, zero or greater.')
        record[field] = float(value)
    for field in POSITIVE_FIELDS:
        if record[field] == 0:
            raise ValueError(f'{field} must be greater than zero.')
    for field in SHARE_COLUMNS.values():
        if record[field] > record['tot_benes']:
            raise ValueError(f'{field} cannot be greater than tot_benes.')
    return record


def predict_provider(payload):
    features = prepare_features(pd.DataFrame([normalize_record(payload)]))
    probability = float(predict_probability(
        features, artifact['medians'], artifact['dv'], artifact['model'], artifact['negative_weight'],
    )[0])
    return {
        'exclusion_probability': round(probability, 6),
        'review': probability >= threshold,
    }


@app.get('/health')
def health():
    return jsonify(status='ok', model_sha256=MODEL_SHA256)


@app.post('/predict')
def predict():
    if not request.is_json:
        return jsonify(error='Content-Type must be application/json.'), 415
    try:
        payload = request.get_json()
    except BadRequest:
        return jsonify(error='Invalid JSON.'), 400
    try:
        return jsonify(predict_provider(payload))
    except (ValueError, TypeError, OverflowError) as exc:
        return jsonify(error=str(exc)), 400


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=9696)
