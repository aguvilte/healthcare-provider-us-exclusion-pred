# Medicare Provider Exclusion Prediction

## Problem description

Health insurers receive far more claims than they can audit by hand.
When a provider bills for services that were never delivered, or that patients did not need, the money is usually gone by the time someone notices.
In the United States, the Office of Inspector General (OIG) bans providers found guilty of this and other serious misconduct from every federal health program, and publishes the list.

This project uses one year of public Medicare billing data to estimate **how likely a provider is to be excluded in the following five years**.
An audit team could use the score to decide which providers to review first, since it can only investigate a small fraction of them.
The model ranks providers for human review. It does not prove fraud and should not be used to deny payments automatically.

This is a binary classification problem with extreme class imbalance: only a few providers in every ten thousand are positive.
Accuracy is therefore useless here, and models are compared with PR-AUC and precision among the top K providers.

## Dataset

`prepare_data.py` joins two public sources by NPI, the national provider identifier:

| Source | Content | Used for |
|---|---|---|
| [CMS Medicare Physician & Other Practitioners, by Provider](https://catalog.data.gov/dataset/medicare-physician-other-practitioners-by-provider) (2019) | One row per provider: services, patients, charges, payments and patient mix | Features |
| [OIG List of Excluded Individuals/Entities (LEIE)](https://oig.hhs.gov/exclusions/exclusions_list.asp) | Exclusions in force, with rule and date | Target |

### Target

| Column | Value 1 means |
|---|---|
| `excluded` | Excluded between 2020-01-01 and 2024-12-31 under rule 1128(a)(1), (a)(2), (a)(3), (b)(4), (b)(7) or (c)(3)(G). **Main target** |
| `excluded_fraud` | Same window, but only rules strictly about fraud: (a)(1) program-related crimes, (a)(3) felony health care fraud, (b)(7) fraud and kickbacks |

The main target also covers patient abuse (a)(2), licence loss (b)(4) and repeat offences (c)(3)(G). See the [OIG list of exclusion rules](https://oig.hhs.gov/exclusions/authorities.asp).
Providers whose exclusion falls outside that window or those rules are removed, because they are neither clean positives nor clean negatives.

### Columns

| Column | Description |
|---|---|
| `npi` | Provider identifier. For traceability only, not a feature |
| `credentials`, `entity_type` | Professional credentials (free text); `I` individual or `O` organization |
| `state`, `ruca` | State, and rural-urban code of the practice |
| `provider_type` | Specialty |
| `medicare_participating` | Whether the provider accepts Medicare's approved amounts |
| `tot_*` | Annual totals: `hcpcs_cds` distinct procedures, `benes` patients, `srvcs` services, `sbmtd_chrg` charges submitted, `mdcr_alowd_amt` amount allowed, `mdcr_pymt_amt` amount paid, `mdcr_stdzd_amt` payment adjusted for geography |
| `drug_*`, `med_*` | The same totals split into drugs and medical services; `*_sprsn_ind` marks suppressed values |
| `bene_*` | Patient mix: age, sex, dual Medicare-Medicaid eligibility, share with each chronic condition (`bene_cc_*`) and average risk score |
| `sample_weight` | Number of real providers the row stands for |

Names, addresses and patient race are left out on purpose.

### Sampling

`data.csv` keeps every positive and a random sample of 100,000 negatives.
Pass `sample_weight` to the metrics to get results at the real prevalence.
To work with every provider, run `python prepare_data.py --full`, which writes `data_full.csv` (not committed because of its size).

### Known limitations

- An exclusion is not the same as fraud: undetected fraud is labelled 0.
- The LEIE only lists exclusions still in force, so providers already reinstated are missing.
- Most LEIE records have no NPI and cannot be matched, so some excluded providers are labelled 0.
- CMS leaves counts blank when they cover fewer than 11 patients.

## Environment setup

Clone the repository first:

```bash
git clone https://github.com/aguvilte/healthcare-provider-us-fraud-detection.git
cd healthcare-provider-us-fraud-detection
```

Install Python 3.14 and Pipenv (`pip install pipenv`), then run these commands from this project directory:

```bash
# Keep this project's environment separate from any currently active environment.
export PIPENV_IGNORE_VIRTUALENVS=1
export PIPENV_VENV_IN_PROJECT=1

# Install the exact versions recorded in Pipfile.lock.
pipenv sync --dev

# Activate the environment (use `exit` to leave it).
pipenv shell
```

`pipenv run` also works without activating the environment.

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

## Running the project

```bash
# Download the sources and rebuild data.csv (only needed to recreate it).
pipenv run data

# Open the notebook.
pipenv run notebook

# Train on data.csv and save model.bin.
pipenv run train

# Start the Flask development server on port 9696.
pipenv run predict

# Alternatively, serve with Gunicorn (macOS/Linux).
pipenv run serve
```

With a server running, run `bash test.sh` in another terminal.

`data.metadata.json` records the source URLs, their hashes and the number of positives.
The LEIE is updated every month, so rebuilding later can change the labels slightly.
If a download fails, save the file by hand as `raw/medicare_by_provider_2019.csv` or `raw/leie.csv` and run the command again.

## Results

The parameters of each model were tuned with 5-fold cross-validation. The tuned models were then compared with 3 repetitions of 5 folds, using `sample_weight` to get PR-AUC and the top K metrics at the real prevalence (0.046%):

| Model | PR-AUC | ROC AUC | Precision top 1% | Recall top 1% | Recall top 5% |
|---|---|---|---|---|---|
| **XGBoost** | 0.0053 | 0.778 | 0.72% | 15.8% | 34.5% |
| Logistic Regression | 0.0040 | 0.786 | 0.75% | 16.2% | 34.4% |
| Random Forest | 0.0036 | 0.765 | 0.67% | 14.7% | 33.7% |
| Baseline: rank by payment | 0.0010 | 0.584 | 0.16% | 3.4% | 14.0% |

XGBoost was selected for its PR-AUC. The advantage over Logistic Regression is small compared with the variation between folds, so both are reasonable choices.

Results of the final model on the test set (20,106 providers, 106 excluded), with 95% bootstrap intervals:

| Metric | XGBoost | 95% interval | Baseline |
|---|---|---|---|
| PR-AUC | 0.0031 | 0.0021 - 0.0053 | 0.0005 |
| ROC AUC | 0.810 | 0.766 - 0.849 | 0.521 |
| Precision top 1% | 0.65% | 0.35% - 1.00% | 0.04% |
| Recall top 1% | 14.2% | 8.3% - 21.4% | 0.9% |
| Recall top 5% | 36.8% | 28.1% - 45.8% | 7.5% |

By reviewing the 1% of providers with the highest score, an audit team would find about 14 times more excluded providers than by choosing at random.
Still, more than 99% of the reviewed providers would not be excluded, so the score only sets the order of the review.

The most important features are services per patient compared with the same specialty, and the share of patients who are under 65 or eligible for Medicaid.
Patient mix can reflect the area where a provider works, so providers who treat vulnerable patients may get higher scores without having done anything wrong. This should be checked before any real use.

## API

| Endpoint | Response |
|---|---|
| `GET /health` | `status` and `model_sha256` |
| `POST /predict` | `exclusion_probability`, at the real prevalence, and `review`, true when the score reaches the top 1% threshold |

`provider.json` is a synthetic example of a request. The fields have the same names as in `data.csv`.
Patient counts, chronic conditions and `drug_mdcr_pymt_amt` can be null or missing, as in the CMS data. Invalid requests return a 400 error with the reason.

The service loads `model.bin` by default; override its location with the `MODEL_PATH` environment variable. Only load trusted pickle files.

## Running with Docker

```bash
# Build the inference image using the locked runtime dependencies.
docker build -t provider-exclusion .

# Serve locally (stop with Ctrl+C).
docker run --rm --name provider-exclusion -p 127.0.0.1:9696:9696 provider-exclusion

# In another terminal, test the service.
bash test.sh
```

The image includes `model.bin`, so rebuild it after retraining.

## Deploying to Kubernetes (local kind cluster)

The manifests are in `kube/`: a Deployment with health probes, a ClusterIP Service and a HorizontalPodAutoscaler from 1 to 3 replicas.
Requirements: Docker, `kubectl` and [kind](https://kind.sigs.k8s.io/).

```bash
# Build the image, create the cluster, install metrics-server and deploy.
bash kube/deploy.sh

# Expose the service locally (keep this terminal open).
kubectl --context kind-mlzoomcamp-capstone port-forward service/provider-exclusion 9696:80

# In another terminal, test the deployed service.
bash test.sh
```

Output of the deployed service:

```text
GET http://localhost:9696/health
{"model_sha256":"a4241d41...","status":"ok"}

POST http://localhost:9696/predict
{"exclusion_probability":0.034187,"review":true}
```

![Testing the service deployed on kind](images/kind-deployment-test.png)

The full test is recorded in [this video](images/kind-deployment-test.gif).

Remove the cluster when finished: `kind delete cluster --name mlzoomcamp-capstone`.

## Deploying to AWS Lambda

`aws/Dockerfile` packages the same model with the AWS Lambda base image. Test it locally first:

```bash
docker build --provenance=false -f aws/Dockerfile -t provider-exclusion-lambda .
docker run --rm -p 127.0.0.1:9000:8080 provider-exclusion-lambda

# In another terminal.
curl http://localhost:9000/2015-03-31/functions/function/invocations -d @provider.json
```

To deploy it, configure the AWS CLI with permissions for ECR, IAM and Lambda, and run:

```bash
# Push the image to ECR, create or update the function and invoke it (AWS_REGION defaults to us-east-1).
bash aws/deploy.sh

# Delete the function, the image repository and the role.
bash aws/delete.sh
```

The function has no public URL: it can only be invoked with AWS credentials. These resources may have a cost, so delete them when finished.
