# **Automated Pharmaceutical Vial Classification**

## **ITU Data Science BSc \| Data Science in Production: MLOps and Software Engineering**

&nbsp;

This project trains and packages a PyTorch Convolutional Neural Network (CNN) that classifies pharmaceutical vial images as **clean=** 0 or **defective** \= 1\. The dataset includes clean vials and vials containing glass, plastic, rubber, or sand impurities; the current model groups all impurity types into the defective class.

## **What the project does**

1\. Downloads versioned metadata and images from the course object store.

2\. Splits training data into train, validation, and test subsets, trains a CNN, tunes a classification threshold, calculates evaluation and drift-baseline metrics; and tracks the run with MLflow.

3\. Uses Dagger to validate the macro F1 score and prepare model artifacts. The GitHub workflow also runs the external course model-validator action on exports.

4\. Can package a serving image, smoke-test the API, and publish the image to GitHub Container Registry (GHCR).

5\. The serving image to GitHub Container Registry (GHCR) is then deployed  to Azure Container Apps.

# **Local setup and training**

## Prerequisites&nbsp;

You will need the following list of installs to run the train, validate, test and local serving. Due to the nature of pushing an image to GHCR.io on GitHub and to then serve it to Azure, some tokens and credentials are kept as secrets and won’t be available for you.&nbsp;

* [Dagger](https://docs.dagger.io/getting-started/install/) v0.21.12  
* [Docker](https://docs.docker.com/get-docker/), a recent version, running  
* [Go](https://go.dev/dl/) v1.27  
* Python 3.13, but this is only needed if you run the code outside of the dagger pipeline

There are two ways the pipeline can be executed when you have cloned the github locally. Via dagger commands, or via python directly. We will show both methods:

### Dagger Version:

Dagger and Docker needs to be running in your terminal

Run it from repo root

```sh

dagger -m ./dagger call validate --epochs=10 --min-macro-f1=0.8    
dagger -m ./dagger call deploy --epochs=10 export --path=./exported-model   
dagger -m ./dagger call test-endpoint --model=./exported-model
```

&nbsp;

### Python Version:

Run it from repo root

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r notebooks/requirements.txt

export PYTHONPATH="$PWD:$PWD/src"
python -m vial_classifier.data.fetch
python -m vial_classifier.training.cli --num_epochs 10
python scripts/deployment_cli.py deploy
python scripts/deployment_cli.py serve
```

&nbsp;

You can view the API in a new terminal, so long you use the same virtual environment and \`PYTHONPATH\`

```sh
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/src"
python scripts/test_predictions.py --url http://localhost:5001
```

&nbsp;

## **GitHub Actions**

1. **Vial Classifier Workflow (ci2.yaml):** the workflow separates testing, exporting and deploying so that routine checks do not automatically change the production model, runs on the following:

**pull requests**: trains and validates the model before changes are merged

**push to main:** runs helper tests, trains, exports and validates the model artifact

**manual run for publishing the image**: publishes and deploys a previously exported model selected by run ID

2. &nbsp;**Nightly Vial Model Export and Azure Deploy (ci4.yaml):** runs on a schedule but can also be started manually. It runs at **01:55 UTC every day**. Each scheduled run trains, validates, and exports a model. After a successful export, it publishes a uniquely tagged GHCR image (`model-<run_id>`) and deploys it to the configured Azure Container App.&nbsp;  
3. **Model artifact:** every push to the main branch and every nightly run uploads two artifacts on the workflow run page under **Artifacts:**  
- **model** containing a model.pkl file, checked by the course model-validator action in the same run  
- **vial-classifier-model-\<run id\>** containing the MLflow model, drift baseline and model.pkl, used to build the serving image

&nbsp;

## **Azure Deployment and Monitoring**

The trained and validated model is packaged into a Docker image using Dagger and published to GitHub Container Registry (GHCR). Azure Container Apps hosts the containerized FastAPI inference service, making the model accessible through a public HTTPS endpoint.

The deployment architecture is designed to integrate with GitHub Actions, allowing newly validated and published container images to be deployed to Azure. This separates model training and packaging from the infrastructure responsible for serving predictions.

The deployed application exposes three main endpoints:

* **/health** \- Reporting service availability  
* **/invocations** \- Accepting image classification requests  
* **/drift** Providing information about potential model drift.

The public Azure endpoint is registered with the course leaderboard, which independently monitors application uptime and evaluates prediction requests. This provides external verification of the deployed model’s availability and inference functionality.

Public HTTPS endpoint:  
[https\://vial-classifier-api.salmonflower-6dbd03f4.germanywestcentral.azurecontainerapps.io/](https://vial-classifier-api.salmonflower-6dbd03f4.germanywestcentral.azurecontainerapps.io/)

## **Repository Structure**

&nbsp;

| Path | Purpose |
| :---- | :---- |
| .github/workflows/ci2.yaml | Helper tests, pull-request validation, model export, and manually selected image publishing/deployment. |
| .github/workflows/ci4.yaml | Scheduled model export and Azure deployment, with a manual export option. |
| dagger/main.go | Dagger training, validation, export, image build, endpoint test, and publishing pipeline. |
| dagger/internal/helpers/ | Go helpers for building Dagger commands, with unit tests. |
| src/vial\_classifier/ | Dataset loading, preprocessing, CNN, training, evaluation, MLflow tracking, and model export. |
| src/classifier\_deployment/ | Model selection and promotion, export, and drift detection. |
| src/serving\_api.py, src/scoring\_server.py | HTTP API and MLflow scoring-server integration. |
| scripts/ | Deployment CLI, serving entry point, and API smoke test. |
| notebooks/ | Original exploratory and deployment notebooks, retained as references. |
| data/ | Dataset metadata and DVC pointers. Image data is fetched from the course object store. |
| notebooks/docs/ | Architecture, training/deployment diagrams, and dataset documentation. |
| infra/azure/app.yaml | Azure Container Apps manifest template for manual setup; the workflows deploy with Azure CLI. |

&nbsp;

## **Team**

| Name | ITU email |
| :---- | :---- |
| *Ana-Maria Deak* | [*anmd@itu.dk*](mailto:anmd@itu.dk) |
| *Angela Gal* | [*angg@itu.dk*](mailto:angg@itu.dk) |
| *Malene Kirkebjerg* | [*mcki@itu.dk*](mailto:mcki@itu.dk) |

---

## **Data and citation**

> G. Rosati, K. Marchesini, L. Lumetti, F. Sartori, B. Balboni, F. Begarani, L. Vescovi, F. Bolelli, C. Grana. *Identifying Impurities in Liquids of Pharmaceutical Vials.* 27th International Conference on Pattern Recognition (ICPR), 2024\. Dataset: [https\://ditto.ing.unimore.it/residual/](https://ditto.ing.unimore.it/residual/)

