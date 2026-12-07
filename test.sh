#!/bin/bash
# Verify the deployed FinBERT API.
# Finds the public IP of the running ECS task and sends test requests to it.
#
# Run from the project folder:  bash test.sh

set -euo pipefail

# AWS credentials (from the Codespaces secrets)
unset AWS_PROFILE    # the profile in the secret isn't in ~/.aws/config; use the key variables below
export AWS_PAGER=""  # print output directly instead of pausing in a pager
export AWS_ACCESS_KEY_ID="${AWS_ACCESS_KEY}"
export AWS_SECRET_ACCESS_KEY="${AWS_SECRET_ACCESS_KEY}"
export AWS_DEFAULT_REGION="${AWS_REGION}"

CLUSTER=finbert-cluster
SERVICE=finbert-api-service

# Fargate gives each task its own network interface (ENI), and the public IP
# lives on that ENI, so we go: task -> ENI -> public IP.

# 1. Find the ARN (unique ID) of the first task running in the service
TASK_ARN=$(aws ecs list-tasks --cluster "$CLUSTER" --service-name "$SERVICE" \
  --query "taskArns[0]" --output text)
if [ "$TASK_ARN" = "None" ]; then
  echo "No running task in $SERVICE yet. Has the pipeline deployed an image?"
  exit 1
fi

# 2. Look up the ID of the network interface attached to that task
ENI_ID=$(aws ecs describe-tasks --cluster "$CLUSTER" --tasks "$TASK_ARN" \
  --query 'tasks[0].attachments[0].details[?name==`networkInterfaceId`].value' \
  --output text)

# 3. Read the public IP assigned to that network interface
PUBLIC_IP=$(aws ec2 describe-network-interfaces --network-interface-ids "$ENI_ID" \
  --query 'NetworkInterfaces[0].Association.PublicIp' --output text)

echo "Service running at: http://$PUBLIC_IP"

# Health check: confirms the container is up and the model is loaded
echo "--- GET /health"
curl -sS "http://$PUBLIC_IP/health"
echo

# Single prediction: should return a negative sentiment
echo "--- POST /predict"
curl -sS -X POST "http://$PUBLIC_IP/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "Shares plunged after the company cut its profit forecast"}'
echo

# Batch prediction: one result per headline
echo "--- POST /predict/batch"
curl -sS -X POST "http://$PUBLIC_IP/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Stocks rally on strong earnings", "The firm filed for bankruptcy"]}'
echo
