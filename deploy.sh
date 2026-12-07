#!/bin/bash
# Create the AWS resources the CI/CD pipeline deploys to:
#   1. ECR repository   finbert-api           (stores the Docker images)
#   2. Security group   finbert-sg            (inbound HTTP on port 80 from anywhere)
#   3. ECS cluster      finbert-cluster
#   4. Task definition  finbert-api           (runs the container on Fargate, port 80)
#   5. ECS service      finbert-api-service   (keeps the task running on the cluster)
#
# The image itself is NOT built here: the GitHub Actions pipeline builds it and
# pushes it to ECR. Safe to re-run: existing resources are reused, not recreated.
#
# Run from the project folder:  bash deploy.sh

set -euo pipefail

# AWS credentials (from the Codespaces secrets)
unset AWS_PROFILE    # the profile in the secret isn't in ~/.aws/config; use the key variables below
export AWS_PAGER=""  # print output directly instead of pausing in a pager
export AWS_ACCESS_KEY_ID="${AWS_ACCESS_KEY}"
export AWS_SECRET_ACCESS_KEY="${AWS_SECRET_ACCESS_KEY}"
export AWS_DEFAULT_REGION="${AWS_REGION}"

AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"

ECR_REPO=finbert-api
SG_NAME=finbert-sg
CLUSTER=finbert-cluster
TASK_FAMILY=finbert-api
SERVICE=finbert-api-service
LOG_GROUP=/ecs/finbert-api
EXECUTION_ROLE=ecsTaskExecutionRole

echo "Account: ${AWS_ACCOUNT_ID}  Region: ${AWS_REGION}"

# ---------------------------------------------------------------------------
# 1. ECR repository
# ---------------------------------------------------------------------------
if aws ecr describe-repositories --repository-names "$ECR_REPO" >/dev/null 2>&1; then
  echo "ECR repository $ECR_REPO already exists"
else
  aws ecr create-repository --repository-name "$ECR_REPO" \
    --image-scanning-configuration scanOnPush=true >/dev/null
  echo "Created ECR repository $ECR_REPO"
fi

# ---------------------------------------------------------------------------
# 2. Security group: inbound HTTP (port 80) from anywhere, in the default VPC
# ---------------------------------------------------------------------------
VPC_ID=$(aws ec2 describe-vpcs --filters "Name=isDefault,Values=true" \
  --query "Vpcs[0].VpcId" --output text)

# All default subnets of the VPC (one per availability zone), comma-separated
SUBNET_IDS=$(aws ec2 describe-subnets \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=default-for-az,Values=true" \
  --query "Subnets[].SubnetId" --output text | tr '\t' ',')

SG_ID=$(aws ec2 describe-security-groups \
  --filters "Name=group-name,Values=$SG_NAME" "Name=vpc-id,Values=$VPC_ID" \
  --query "SecurityGroups[0].GroupId" --output text)

if [ "$SG_ID" = "None" ]; then
  SG_ID=$(aws ec2 create-security-group \
    --group-name "$SG_NAME" \
    --description "FinBERT API ECS service - inbound HTTP" \
    --vpc-id "$VPC_ID" \
    --query GroupId --output text)
  echo "Created security group $SG_NAME ($SG_ID)"
else
  echo "Security group $SG_NAME already exists ($SG_ID)"
fi

# Add the port 80 rule (ignored if it is already there)
aws ec2 authorize-security-group-ingress \
  --group-id "$SG_ID" --protocol tcp --port 80 --cidr 0.0.0.0/0 >/dev/null 2>&1 \
  && echo "Opened port 80 on $SG_NAME" \
  || echo "Port 80 rule already present on $SG_NAME"

echo "VPC: $VPC_ID  Subnets: $SUBNET_IDS"

# ---------------------------------------------------------------------------
# 3. ECS cluster
# ---------------------------------------------------------------------------
CLUSTER_STATUS=$(aws ecs describe-clusters --clusters "$CLUSTER" \
  --query "clusters[0].status" --output text)
if [ "$CLUSTER_STATUS" = "ACTIVE" ]; then
  echo "ECS cluster $CLUSTER already exists"
else
  aws ecs create-cluster --cluster-name "$CLUSTER" >/dev/null
  echo "Created ECS cluster $CLUSTER"
fi

# ---------------------------------------------------------------------------
# 4. Task definition (plus the role and log group it needs)
# ---------------------------------------------------------------------------
# Execution role: lets ECS pull the image from ECR and write logs to CloudWatch
if aws iam get-role --role-name "$EXECUTION_ROLE" >/dev/null 2>&1; then
  echo "IAM role $EXECUTION_ROLE already exists"
else
  aws iam create-role \
    --role-name "$EXECUTION_ROLE" \
    --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ecs-tasks.amazonaws.com"},"Action":"sts:AssumeRole"}]}' \
    >/dev/null
  echo "Created IAM role $EXECUTION_ROLE"
fi
aws iam attach-role-policy \
  --role-name "$EXECUTION_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy

# CloudWatch log group for the container logs
if aws logs describe-log-groups --log-group-name-prefix "$LOG_GROUP" \
     --query "logGroups[?logGroupName=='$LOG_GROUP'] | length(@)" --output text | grep -q '^1$'; then
  echo "Log group $LOG_GROUP already exists"
else
  aws logs create-log-group --log-group-name "$LOG_GROUP"
  echo "Created log group $LOG_GROUP"
fi

# Fill in the account ID and region, then register a new revision
TASK_DEF_FILE=$(mktemp)
trap 'rm -f "$TASK_DEF_FILE"' EXIT
sed -e "s/<YOUR_ACCOUNT_ID>/${AWS_ACCOUNT_ID}/g" -e "s/<YOUR_REGION>/${AWS_REGION}/g" \
  task-definition.example.json > "$TASK_DEF_FILE"
aws ecs register-task-definition --cli-input-json "file://${TASK_DEF_FILE}" >/dev/null
echo "Registered task definition $TASK_FAMILY"

# ---------------------------------------------------------------------------
# 5. ECS service
# ---------------------------------------------------------------------------
# Until the pipeline has pushed an image, there's nothing to run: start the
# service with 0 tasks. The pipeline's deploy job then scales it to 1.
if aws ecr describe-images --repository-name "$ECR_REPO" --image-ids imageTag=latest >/dev/null 2>&1; then
  DESIRED_COUNT=1
else
  DESIRED_COUNT=0
  echo "No :latest image in ECR yet: creating the service with 0 tasks"
fi

SERVICE_STATUS=$(aws ecs describe-services --cluster "$CLUSTER" --services "$SERVICE" \
  --query "services[0].status" --output text)

if [ "$SERVICE_STATUS" = "ACTIVE" ]; then
  aws ecs update-service \
    --cluster "$CLUSTER" \
    --service "$SERVICE" \
    --task-definition "$TASK_FAMILY" >/dev/null
  echo "Updated ECS service $SERVICE to the latest task definition"
else
  aws ecs create-service \
    --cluster "$CLUSTER" \
    --service-name "$SERVICE" \
    --task-definition "$TASK_FAMILY" \
    --desired-count "$DESIRED_COUNT" \
    --launch-type FARGATE \
    --network-configuration "awsvpcConfiguration={subnets=[$SUBNET_IDS],securityGroups=[$SG_ID],assignPublicIp=ENABLED}" \
    >/dev/null
  echo "Created ECS service $SERVICE (desired count $DESIRED_COUNT)"
fi

echo
echo "Done. Add these GitHub repository secrets for the CI/CD pipeline:"
echo "  AWS_REGION     = ${AWS_REGION}"
echo "  ECR_REGISTRY   = ${ECR_REGISTRY}"
echo "  plus AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
echo "After the pipeline has deployed, run: bash test.sh"
