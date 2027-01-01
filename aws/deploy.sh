#!/usr/bin/env bash
# Push the Lambda image to ECR and create or update the function.
set -euo pipefail
cd "$(dirname "$0")/.."

NAME=provider-exclusion
ROLE="$NAME-lambda"
REGION="${AWS_REGION:-us-east-1}"
TAG="$(date +%Y%m%d%H%M%S)"
export AWS_REGION="$REGION" AWS_PAGER=""

case "$(uname -m)" in
  arm64 | aarch64) PLATFORM=linux/arm64 ARCH=arm64 ;;
  *) PLATFORM=linux/amd64 ARCH=x86_64 ;;
esac

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
REGISTRY="$ACCOUNT.dkr.ecr.$REGION.amazonaws.com"
IMAGE="$REGISTRY/$NAME:$TAG"

aws ecr describe-repositories --repository-names "$NAME" > /dev/null 2>&1 \
  || aws ecr create-repository --repository-name "$NAME" > /dev/null
aws ecr get-login-password | docker login --username AWS --password-stdin "$REGISTRY"

docker build --platform "$PLATFORM" --provenance=false -f aws/Dockerfile -t "$IMAGE" .
docker push "$IMAGE"

if ! aws iam get-role --role-name "$ROLE" > /dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}' > /dev/null
  aws iam attach-role-policy --role-name "$ROLE" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
  sleep 10
fi

if aws lambda get-function --function-name "$NAME" > /dev/null 2>&1; then
  aws lambda update-function-code --function-name "$NAME" --image-uri "$IMAGE" > /dev/null
  aws lambda wait function-updated-v2 --function-name "$NAME"
else
  aws lambda create-function --function-name "$NAME" --package-type Image \
    --code ImageUri="$IMAGE" --architectures "$ARCH" --memory-size 1024 --timeout 60 \
    --role "arn:aws:iam::$ACCOUNT:role/$ROLE" > /dev/null
  aws lambda wait function-active-v2 --function-name "$NAME"
fi

aws lambda invoke --function-name "$NAME" --cli-binary-format raw-in-base64-out \
  --payload file://provider.json /dev/stdout
