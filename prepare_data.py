"""Download the public sources and build data.csv, one row per Medicare provider.

Sources
  CMS   Medicare Physician & Other Practitioners - by Provider, calendar year 2019
  LEIE  HHS-OIG List of Excluded Individuals/Entities (exclusions currently in force)

Features come only from 2019. The target only looks at exclusions that took effect
from 2020-01-01 to 2024-12-31, so the label is always later than the features.

Usage
  python prepare_data.py              # sample of negatives, small enough for Git
  python prepare_data.py --full       # every provider, written to data_full.csv
"""

import argparse
import hashlib
import json
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / 'raw'
CMS_URL = (
    'https://data.cms.gov/sites/default/files/2025-11/'
    'ac110c46-3429-4f3c-9348-56f0a5312cb8/MUP_PHY_R25_P07_V20_D19_Prov.csv'
)
LEIE_URL = 'https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv'

WINDOW_START = pd.Timestamp('2020-01-01')
WINDOW_END = pd.Timestamp('2024-12-31')

# Rules that count as a positive (section 1128 of the Social Security Act).
# Strictly about fraud: program-related crimes, health care fraud, kickbacks.
FRAUD_RULES = ('1128a1', '1128a3', '1128b7')
# Also patient abuse, licence loss and repeat mandatory offences.
OTHER_RULES = ('1128a2', '1128b4', '1128c3g')

ID_COLUMNS = {
    'Rndrng_NPI': 'npi',
    'Rndrng_Prvdr_Crdntls': 'credentials',
    'Rndrng_Prvdr_Ent_Cd': 'entity_type',
    'Rndrng_Prvdr_State_Abrvtn': 'state',
    'Rndrng_Prvdr_RUCA': 'ruca',
    'Rndrng_Prvdr_Type': 'provider_type',
    'Rndrng_Prvdr_Mdcr_Prtcptg_Ind': 'medicare_participating',
    'Drug_Sprsn_Ind': 'drug_sprsn_ind',
    'Med_Sprsn_Ind': 'med_sprsn_ind',
}


def download(url, path):
    """Download once; an interrupted download never leaves a file that looks complete."""
    if path.exists():
        print(f'Using existing {path.name}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.part')
    print(f'Downloading {url}')
    request = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open('wb') as f:
        expected = response.headers.get('Content-Length')
        shutil.copyfileobj(response, f, length=1024 * 1024)
    size = partial.stat().st_size
    if expected and size != int(expected):
        raise OSError(f'Incomplete download of {url}: {size} of {expected} bytes. Run again.')
    partial.rename(path)
    print(f'  saved {size / 1e6:,.0f} MB')


def is_wanted(column):
    """Keep activity and patient-mix columns; skip names, addresses and patient race."""
    if column in ID_COLUMNS:
        return True
    return column.startswith(('Tot_', 'Drug_', 'Med_', 'Bene_')) and not column.startswith('Bene_Race_')


def load_providers(path):
    df = pd.read_csv(
        path, usecols=is_wanted, dtype={column: 'string' for column in ID_COLUMNS},
        thousands=',', encoding='utf-8', encoding_errors='replace', low_memory=False,
    )
    missing = set(ID_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f'CMS file is missing expected columns: {sorted(missing)}')
    df = df.rename(columns=ID_COLUMNS).rename(columns=str.lower)
    text = [c for c in df.columns.difference(list(ID_COLUMNS.values()))
            if not pd.api.types.is_numeric_dtype(df[c])]
    if text:
        raise ValueError(f'Expected numeric columns, found text in: {text}')
    df['npi'] = df['npi'].str.strip()
    if df['npi'].duplicated().any():
        raise ValueError('Expected one row per NPI in the CMS file.')
    return df


def load_exclusions(path):
    leie = pd.read_csv(path, dtype='string', encoding='latin-1',
                       usecols=['NPI', 'EXCLTYPE', 'EXCLDATE'])
    leie.columns = leie.columns.str.lower()
    total = len(leie)
    leie['npi'] = leie['npi'].str.strip()
    # Most records predate the NPI or have none: they are stored as zeros.
    leie = leie[leie['npi'].str.fullmatch(r'[1-9]\d{9}', na=False)].copy()
    leie['excltype'] = leie['excltype'].str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
    leie['excldate'] = pd.to_datetime(leie['excldate'], format='%Y%m%d')
    print(f'LEIE: {total:,} records, {len(leie):,} with a valid NPI')
    return leie


def add_target(providers, leie):
    """Label providers and drop those whose exclusion does not fit the question."""
    in_window = leie['excldate'].between(WINDOW_START, WINDOW_END)
    fraud = leie['excltype'].str.startswith(FRAUD_RULES)
    eligible = leie['excltype'].str.startswith(FRAUD_RULES + OTHER_RULES)

    # A provider with any record outside the window or rules is neither a clean
    # negative nor a clean positive (for example, already excluded before 2020).
    ambiguous = set(leie.loc[~(in_window & eligible), 'npi'])
    positives = leie[in_window & eligible & ~leie['npi'].isin(ambiguous)]
    fraud_npis = set(leie.loc[in_window & fraud, 'npi'])

    df = providers[~providers['npi'].isin(ambiguous)].copy()
    df['excluded'] = df['npi'].isin(set(positives['npi'])).astype(int)
    df['excluded_fraud'] = (df['excluded'].eq(1) & df['npi'].isin(fraud_npis)).astype(int)

    print(f'Dropped as ambiguous: {len(providers) - len(df):,} providers')
    print(f'Providers: {len(df):,}')
    print(f'Positives (excluded): {df["excluded"].sum():,} ({df["excluded"].mean():.4%})')
    print(f'  of which strictly fraud (excluded_fraud): {df["excluded_fraud"].sum():,}')
    found = positives[positives['npi'].isin(set(df['npi']))]
    print('Positive records by rule:')
    print(found['excltype'].value_counts().to_string())
    return df


def sample_negatives(df, negatives, seed):
    """Keep every positive and a random sample of negatives.

    sample_weight is how many real providers each row stands for. Pass it to the
    metrics to get results at the real prevalence instead of the sampled one.
    """
    positive = df[df['excluded'].eq(1)]
    negative = df[df['excluded'].eq(0)]
    weight = 1.0
    if negatives is not None and negatives < len(negative):
        weight = len(negative) / negatives
        negative = negative.sample(n=negatives, random_state=seed)
    out = pd.concat([positive.assign(sample_weight=1.0), negative.assign(sample_weight=weight)])
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--negatives', type=int, default=100_000,
                        help='providers without exclusion to keep (default: %(default)s)')
    parser.add_argument('--full', action='store_true', help='keep every provider')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--raw-dir', type=Path, default=RAW_DIR)
    args = parser.parse_args()
    output = args.output or BASE_DIR / ('data_full.csv' if args.full else 'data.csv')

    cms_path = args.raw_dir / 'medicare_by_provider_2019.csv'
    leie_path = args.raw_dir / 'leie.csv'
    download(CMS_URL, cms_path)
    download(LEIE_URL, leie_path)

    df = add_target(load_providers(cms_path), load_exclusions(leie_path))
    population = {'providers': len(df), 'excluded': int(df['excluded'].sum()),
                  'excluded_fraud': int(df['excluded_fraud'].sum())}
    if not population['excluded']:
        raise ValueError('No positives found: check the NPI and EXCLTYPE formats in the LEIE file.')

    data = sample_negatives(df, None if args.full else args.negatives, args.seed)
    data.to_csv(output, index=False)
    metadata = {
        'cms_url': CMS_URL, 'cms_sha256': sha256(cms_path),
        'leie_url': LEIE_URL, 'leie_sha256': sha256(leie_path),
        'target_window': [str(WINDOW_START.date()), str(WINDOW_END.date())],
        'population': population, 'rows_written': len(data), 'seed': args.seed,
    }
    output.with_suffix('.metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Wrote {output.name}: {len(data):,} rows, {data.shape[1]} columns, '
          f'{output.stat().st_size / 1e6:,.0f} MB')


if __name__ == '__main__':
    main()
