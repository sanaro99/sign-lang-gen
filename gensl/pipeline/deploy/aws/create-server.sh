#!/usr/bin/env bash
# Creates the GenSL server once. Run it in AWS CloudShell (the >_ icon in the AWS console, top bar), which is
# already signed in to your account:
#
#   curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/create-server.sh
#   bash create-server.sh
#
# It asks you to paste your Bedrock API key (stored encrypted in SSM Parameter Store, never printed) and
# makes: an S3 bucket for Bruce's motion library, a role that lets the server read that bucket and the two
# secrets, a firewall that opens only HTTPS (80/443), a fixed public address, and the server itself.
# Upload motion-library.zip to the bucket BEFORE the server's first start finishes (it waits up to 30 min).
#
#   GENSL_REGION (us-west-2)  GENSL_TYPE (c7g.xlarge: 4 Arm cores, 8 GB)  GENSL_BRANCH (main)
#   GENSL_MODEL (Bedrock model id; default qwen.qwen3-235b-a22b-2507, backup deepseek.v3.2; see README)
set -euo pipefail
REGION="${GENSL_REGION:-us-west-2}"; TYPE="${GENSL_TYPE:-c7g.xlarge}"; BRANCH="${GENSL_BRANCH:-main}"; NAME=gensl-server
export AWS_DEFAULT_REGION="$REGION"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET="gensl-assets-$ACCOUNT-$REGION"
if aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
     --query 'Reservations[].Instances[].InstanceId' --output text | grep -q .; then
  echo "A $NAME already exists. Use server.sh to start or stop it."; exit 1
fi

echo "== secrets"
if ! aws ssm get-parameter --name /gensl/bedrock-api-key >/dev/null 2>&1; then
  read -rsp "Paste your Bedrock API key (input hidden), then Enter: " KEY; echo
  aws ssm put-parameter --name /gensl/bedrock-api-key --type SecureString --value "$KEY" >/dev/null; unset KEY
fi
if ! aws ssm get-parameter --name /gensl/access-token >/dev/null 2>&1; then
  aws ssm put-parameter --name /gensl/access-token --type SecureString --value "$(openssl rand -hex 24)" >/dev/null
fi
[ -n "${GENSL_MODEL:-}" ] && aws ssm put-parameter --overwrite --name /gensl/model --type String --value "$GENSL_MODEL" >/dev/null

echo "== bucket $BUCKET (private)"
aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null || {
  aws s3api create-bucket --bucket "$BUCKET" --create-bucket-configuration LocationConstraint="$REGION" >/dev/null
  aws s3api put-public-access-block --bucket "$BUCKET" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true; }

echo "== role"
if ! aws iam get-role --role-name "$NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$NAME" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name "$NAME" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
  aws iam put-role-policy --role-name "$NAME" --policy-name gensl-read --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[
    {\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\"],\"Resource\":\"arn:aws:s3:::$BUCKET/*\"},
    {\"Effect\":\"Allow\",\"Action\":[\"ssm:GetParameter\"],\"Resource\":\"arn:aws:ssm:$REGION:$ACCOUNT:parameter/gensl/*\"}]}"
  aws iam create-instance-profile --instance-profile-name "$NAME" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$NAME" --role-name "$NAME"
  sleep 15   # a new role takes a moment before EC2 accepts it
fi

echo "== firewall (HTTPS only; connect for maintenance with Session Manager, no SSH port)"
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$NAME" "Name=vpc-id,Values=$VPC" --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = None ]; then
  SG=$(aws ec2 create-security-group --group-name "$NAME" --description "GenSL HTTPS" --vpc-id "$VPC" --query GroupId --output text)
  for p in 80 443; do aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port $p --cidr 0.0.0.0/0 >/dev/null; done
fi

echo "== fixed address"
ALLOC=$(aws ec2 allocate-address --domain vpc --tag-specifications "ResourceType=elastic-ip,Tags=[{Key=Name,Value=$NAME}]" --query AllocationId --output text)
IP=$(aws ec2 describe-addresses --allocation-ids "$ALLOC" --query 'Addresses[0].PublicIp' --output text)
HOST="${IP//./-}.sslip.io"

echo "== server ($TYPE, Ubuntu 24.04)"
ARCH=arm64; case "$TYPE" in c7i*|c6i*|m7i*|t3*|c5*|m5*) ARCH=amd64;; esac
AMI=$(aws ssm get-parameter --name "/aws/service/canonical/ubuntu/server/24.04/stable/current/$ARCH/hvm/ebs-gp3/ami-id" --query Parameter.Value --output text)
cat > /tmp/gensl-user-data.sh <<UD
#!/bin/bash
# Runs at the first start only. Waits for the motion library, then installs (log: /var/log/gensl-setup.log).
exec >>/var/log/gensl-setup.log 2>&1
snap install aws-cli --classic
for i in \$(seq 1 60); do /snap/bin/aws s3api head-object --region $REGION --bucket $BUCKET --key motion-library.zip >/dev/null 2>&1 && break; sleep 30; done
curl -fsSL https://raw.githubusercontent.com/sanaro99/sign-lang-gen/$BRANCH/gensl/pipeline/deploy/aws/setup-server.sh -o /root/setup-server.sh
GENSL_BUCKET=$BUCKET GENSL_HOST=$HOST GENSL_BRANCH=$BRANCH GENSL_REGION=$REGION bash /root/setup-server.sh
UD
ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --security-group-ids "$SG" \
  --iam-instance-profile Name="$NAME" --instance-initiated-shutdown-behavior stop \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":30,"VolumeType":"gp3"}}]' \
  --metadata-options HttpTokens=required --user-data file:///tmp/gensl-user-data.sh \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" --query 'Instances[0].InstanceId' --output text)
aws ec2 wait instance-running --instance-ids "$ID"
aws ec2 associate-address --instance-id "$ID" --allocation-id "$ALLOC" >/dev/null
# Not secret; read by the GitHub build (setup-github.sh) so the address and bucket live in one place.
aws ssm put-parameter --overwrite --name /gensl/public-url --type String --value "https://$HOST" >/dev/null
aws ssm put-parameter --overwrite --name /gensl/bucket --type String --value "$BUCKET" >/dev/null

cat <<MSG

Done. Server $ID is starting at https://$HOST
Next:
 1. Upload Bruce's motion library as motion-library.zip to s3://$BUCKET (S3 console, Upload).
    Optional: synonyms.json next to it.
 2. In about 20 minutes, open https://$HOST/health ; it should say "ok".
 3. Optional, recommended: bash setup-github.sh  (GitHub then builds the extension and updates the server for you)
 4. Or build the extension for this server by hand (README, "Extension for the hosted server"):
      service URL  https://$HOST
      token        aws ssm get-parameter --name /gensl/access-token --with-decryption --query Parameter.Value --output text
The server switches itself off after 30 minutes with nobody watching. Start it with: bash server.sh start
MSG
