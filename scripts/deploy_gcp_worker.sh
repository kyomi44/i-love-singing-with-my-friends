#!/usr/bin/env bash
# Deploy `deepcuts worker` to Google Cloud Run with a scale-to-zero NVIDIA L4 GPU.
#
# WORK-ACCOUNT SAFETY GUARD:
#   Always targets an isolated gcloud named configuration (default: `norae`, NEVER `default`)
#   so your work GCP credentials/projects are never touched.
#
# First-time personal GCP setup (one-off, leaves your work gcloud config intact):
#   gcloud config configurations create norae
#   gcloud auth login                                  # sign in with your PERSONAL Google account
#   gcloud config set project YOUR_PERSONAL_PROJECT_ID
#   gcloud config configurations activate default      # switch your shell back to work if desired
#
# Then deploy using that isolated personal profile:
#   DEEPCUTS_GCP_TOKEN="$(openssl rand -hex 24)" ./scripts/deploy_gcp_worker.sh
set -euo pipefail

GCLOUD_CONFIG="${GCLOUD_CONFIG:-norae}"
REGION="${GCP_REGION:-us-central1}"
SERVICE="${GCP_SERVICE:-deepcuts-gpu-worker}"
REPO="${GCP_AR_REPO:-deepcuts}"

if [[ "${GCLOUD_CONFIG}" == "default" ]]; then
  echo "Refusing to deploy using gcloud 'default' configuration (protects work GCP accounts)." >&2
  echo "Create an isolated personal config first: gcloud config configurations create norae" >&2
  exit 1
fi

if ! gcloud config configurations describe "${GCLOUD_CONFIG}" >/dev/null 2>&1; then
  cat >&2 <<EOF
gcloud configuration '${GCLOUD_CONFIG}' does not exist yet.
Create an isolated personal profile (keeps your work GCP untouched):

  gcloud config configurations create ${GCLOUD_CONFIG}
  gcloud auth login
  gcloud config set project YOUR_PERSONAL_PROJECT_ID
  gcloud config configurations activate default

Then re-run:
  DEEPCUTS_GCP_TOKEN="\$(openssl rand -hex 24)" ./scripts/deploy_gcp_worker.sh
EOF
  exit 1
fi

GC=(gcloud --configuration="${GCLOUD_CONFIG}")
PROJECT="$("${GC[@]}" config get-value project 2>/dev/null || true)"
ACCOUNT="$("${GC[@]}" config get-value account 2>/dev/null || true)"

if [[ -z "${PROJECT}" || "${PROJECT}" == "(unset)" ]]; then
  echo "No project set on gcloud config '${GCLOUD_CONFIG}'. Run:" >&2
  echo "  gcloud --configuration=${GCLOUD_CONFIG} config set project YOUR_PERSONAL_PROJECT_ID" >&2
  exit 1
fi

echo "==> Deploying to PERSONAL GCP config '${GCLOUD_CONFIG}'"
echo "    Account : ${ACCOUNT}"
echo "    Project : ${PROJECT}"
echo "    Region  : ${REGION}"
echo "    Service : ${SERVICE}"

if [[ -z "${DEEPCUTS_GCP_TOKEN:-}" ]]; then
  DEEPCUTS_GCP_TOKEN="$(openssl rand -hex 24)"
  echo "    Generated DEEPCUTS_GCP_TOKEN (save this in your shell profile!):"
  echo "    export DEEPCUTS_GCP_TOKEN='${DEEPCUTS_GCP_TOKEN}'"
fi

MODELS_BUCKET="${GCP_MODELS_BUCKET:-${PROJECT}-deepcuts-models}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/${REPO}/${SERVICE}:latest"

echo "==> Enabling Cloud Run, Artifact Registry, Cloud Build, and Storage APIs..."
"${GC[@]}" services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com storage.googleapis.com --quiet

echo "==> Ensuring Artifact Registry repo '${REPO}' and GCS weights bucket 'gs://${MODELS_BUCKET}'..."
"${GC[@]}" artifacts repositories describe "${REPO}" --location="${REGION}" >/dev/null 2>&1 || \
  "${GC[@]}" artifacts repositories create "${REPO}" --repository-format=docker --location="${REGION}" --quiet

"${GC[@]}" storage buckets describe "gs://${MODELS_BUCKET}" >/dev/null 2>&1 || \
  "${GC[@]}" storage buckets create "gs://${MODELS_BUCKET}" --location="${REGION}" --uniform-bucket-level-access --quiet

echo "==> Building GPU worker image via Cloud Build..."
"${GC[@]}" builds submit \
  --region="${REGION}" \
  --gcs-source-staging-dir="gs://${MODELS_BUCKET}/cloudbuild-source" \
  --config=<(cat <<YAML
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-f', 'docker/Dockerfile.gpu-worker', '-t', '${IMAGE}', '.']
images: ['${IMAGE}']
options:
  machineType: 'E2_HIGHCPU_8'
YAML
) .

echo "==> Deploying Cloud Run Gen2 L4 GPU service (scale-to-zero)..."
"${GC[@]}" run deploy "${SERVICE}" \
  --image="${IMAGE}" \
  --region="${REGION}" \
  --execution-environment=gen2 \
  --gpu=1 \
  --gpu-type=nvidia-l4 \
  --no-gpu-zonal-redundancy \
  --cpu=4 \
  --memory=16Gi \
  --timeout=900 \
  --concurrency=1 \
  --min-instances=0 \
  --max-instances=1 \
  --no-cpu-throttling \
  --allow-unauthenticated \
  --set-env-vars="DEEPCUTS_WORKER_TOKEN=${DEEPCUTS_GCP_TOKEN},HF_HOME=/models/hf,TORCH_HOME=/models/torch,DEEPCUTS_MODEL_DIR=/models/audio-separator" \
  --add-volume="name=models,type=cloud-storage,bucket=${MODELS_BUCKET}" \
  --add-volume-mount="volume=models,mount-path=/models" \
  --quiet

URL="$("${GC[@]}" run services describe "${SERVICE}" --region="${REGION}" --format='value(status.url)')"
cat <<EOF

Done! Cloud Run L4 GPU worker is live (scale-to-zero, \$0/hr when idle):
  URL: ${URL}

Add this to ~/.config/deepcuts/config.toml for automatic RTX 2080 -> Modal -> GCP failover:

  compute = "auto"
  compute_order = ["worker", "modal", "gcp"]

  [gcp]
  url = "${URL}"
  token_env = "DEEPCUTS_GCP_TOKEN"

And export your token in ~/.zshrc:
  export DEEPCUTS_GCP_TOKEN="${DEEPCUTS_GCP_TOKEN}"
EOF
