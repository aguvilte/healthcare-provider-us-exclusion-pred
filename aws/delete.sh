#!/usr/bin/env bash
# Remove everything created by aws/deploy.sh.
set -euo pipefail

NAME=provider-exclusion
ROLE="$NAME-lambda"
export AWS_REGION="${AWS_REGION:-us-east-1}" AWS_PAGER=""

aws lambda delete-function --function-name "$NAME"
aws ecr delete-repository --repository-name "$NAME" --force > /dev/null
aws iam detach-role-policy --role-name "$ROLE" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
aws iam delete-role --role-name "$ROLE"
