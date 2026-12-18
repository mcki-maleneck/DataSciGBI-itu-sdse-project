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

&nbsp;

---
gdoc_comments:
  c1:
    status: ACTIVE
    token: AX5pRSmrPP6MjYzgRhTXk_JqcVD8-ocbGZzJacHOyu_7eBcOHiktnuM0wUKx9OI2jB2FPpH2KAdwINK35SgeXYU1oHhY82aoJr9UE2aAsEiTZlRNdIEv24uvqoie-qxs9O8K8G38l750Vo0lS9CUbjrVYXw_QJiqiKLYCNzO1tzUt61yHG2X31n_qq6JSO2NivWYuY7KBE8wFztpY2GP8xUpISaEIah4BY73iXrVhOnRPDeflr7e25evDyM0d7RR9vpLmohfFflj2-s5SV7NiqNKX6VMC9Y_tFrR6p7VIRnAOPrnfIzYyJSmHeKwrRV8m9D6Y6bb88ErVG9KNOVTljOBcXI-CZgR996XNFkKuTSItQtd-lwqMGaVjseJDz1jrB4klaVhNEQcucd8zkVlnmlxCY6KOFuto8YFY3WnjvDXFkldBoa1DVFfI71HbbMG3E6eP3Pb-I7sxJ9Wwtfj5Tt30Il3qVWIpDl1L0gbbmkX_51-13S4284MWQkHtUGb_JFIVsXX1zaHoxuI7Hc4i5ivKKodO6IDq5jUIaQ4Ee0mofxPYgdMlmKpmjOUdTRnStkN5ddghnIA2yu9ng
    head:
      author: Malene Kirkebjerg
      time: '2026-12-18T08:21:35.527Z'
      body: Delete, Just comment what is in there like &lt;- idk yet but we will figure
        it out
      quote: |-
        │   ├── deployment_cli.py              &lt;- CLI: deploy | serve | health
        │   ├── deploy_pipeline.py             &lt;- Deployment steps called by the CLI
        │   ├── serve.py                       &lt;- Starts the serving stack
        │   └── test_predictions.py            &lt;- Smoke test against a running endpoint
  c2:
    status: ACTIVE
    token: AX5pRSn1kLDgdB3WmsigAGF59B09_wcvyY_ey_QLDlOmH3M_6RGo7UD1TQn-Rr7_grp2Sqjz6BjVrH23VQUkdttRFNJWg8CVDifpRMIHDlQYfZ3Wp_vJf206KovU9A3OS6vujtDiEXDaPQuRX6gqX9PAn9MidHWsJfNFGuNtGQUEh8plZwZm6NiC7eTCDILRtclDsPduDeiwfQICN_IHJa-Dnf716_TQzYzN45f2n_hm3Ux6FvXd5DtfsJlsSGWdK-j_Q_W90enlpTWeiOZVR4JyOcySuEdV70P5FzPE4-IYcvI96uT5yGR3veCFF-qI5KB9PrOAn6QYy2NFK_XxXxCaeRftaAoJVuXMs1RnrpNR9LgUEEYTME3uR5_zEZ1WOEaC7d9PmhPqcJhzZRP1tRx2T5MnIotjZAtt_RUV9zBTM2Rj1ZOWGmnKXMRJA14n0nNP5eJwKDx-Pm2GT1DrEumS-IxwCvATuNjX9w
    head:
      author: Malene Kirkebjerg
      time: '2026-12-18T08:18:21.979Z'
      body: delete
      quote: |-
        ├── 01_training.ipynb              &lt;- Original training notebook
            ├── 02_deployment.ipynb            &lt;- Original deployment notebook
            ├── requirements.txt               &lt;- Pinned Python dependencies (used by Dagger)
            ├── README.md                      &lt;- Original assignment brief
  c3:
    status: ACTIVE
    token: AX5pRSmNcyX8Z8ND6_jj-aNcht5i1821P8M5TXCoLfc1gJA0dIAQXmGqq4F2Y4pR1VwMU6ZEWdE66C6q_gb-2HfJ7Y_83GI-XDU60j18SASWwqcn4csVRZS6kEWY6k_mEkigxnGXUvKwXSa4WhQOWJXJtdU5pZudz96UL0J81y31v1DDJ0a9Xp22WZ7QYYfGQmlV_iRxuiiswMWPVO4x6OFFLnCCO1uVtYtOitcbtR33bKF7auFC4uUTJnXVJkIA1ej6OMj6EpM0FSjSEUJxDZhD7KQP34L1cAzQTx-jBKLW2Uv-xEUSKWI2sAr3tj4UwlsgYR6VKGapDTzndjFlQso5-zmv-EN4O5ewutCEJ4xi3xLsCma3NvJOknT62L7PSf65O_5buRXdhS8b8lR9b5E9rOjmX2ED6y1U1j-UCZhbyZvj6F7q_OLuOKkDfAPYBt4I6jdWWno5shk_-udfFrnaKofuDOScCx7Husc3p2DCDaCEaA42nYSpPy7xV-cY-WXg
    head:
      author: Malene Kirkebjerg
      time: '2026-12-18T08:18:11.715Z'
      body: delete
      quote: |-
        ├── pharmaceutical-vial-dataset.md  &lt;- Dataset documentation
                ├── project-architecture.png        &lt;- Course architecture diagram
                ├── training-deploy.png             &lt;- Training and deployment flow diagram
                └── *.excalidraw                    &lt;- Editable diagram sources
  c4:
    status: ACTIVE
    token: AX5pRSnWObMQXbHNtg7QcmGOa0YetsfhKuJdgExsucZwLPEn88iUnF9hGgFp9GZaTkpvBig8Igja3AztSdJmGrsPEzmf4N48VgPWg3dDWks3n7EXCdYRCpxIlDeJFr4ffv6z8ZCF5Jve6Z4nx4oHVLi1p873YTdwW-erJNqnORQRQFf2GiwK94qWITvaNgSEgw7XwsTXCJ4satgywXq7D5LJg6NcRHgq3nQvVf3oASjUm-FBXTBF8tnr7mcSI358PcUCmmL6wfk1YSerZWOJ2E3FrxZpp82IMofgCDgM8CPRV2xt7Uj0VGjiEVFK99Nvtvrz0UGL4B-MXVCOnivBrGrPrWp-9C386CAWmTn8WRMR2vU
    head:
      author: Malene Kirkebjerg
      time: '2026-12-18T08:19:01.115Z'
      body: delete
      quote: │       └── app.yaml                   &lt;- Azure Container Apps spec
        (ingress, CPU/memory,
---
