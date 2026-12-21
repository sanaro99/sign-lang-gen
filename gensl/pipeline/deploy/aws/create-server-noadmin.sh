#!/usr/bin/env bash
# Creates the GenSL server for an AWS account that has no IAM rights (for example a UW CloudBank role with
# PowerUserAccess only). It needs EC2 rights and nothing else: no roles, no SSM secrets, no S3, no Bedrock.
# The translation model (Gemma, through Ollama) runs on the server itself. Run it in AWS CloudShell:
#
#   curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/create-server-noadmin.sh
#   bash create-server-noadmin.sh <your computer's public IP>
#
# It makes: an SSH key (download gensl-server.pem from CloudShell afterwards), a firewall that opens HTTPS to
# everyone and SSH to your IP only, a fixed public address, and the server. The server then waits for
# motion-library.zip to be copied to it over SSH (README, "No-admin version") and installs itself.
#
#   GENSL_REGION (us-west-2)  GENSL_TYPE (c7g.2xlarge: 8 Arm cores, 16 GB)  GENSL_BRANCH (main)
#   GENSL_OLLAMA_MODEL (gemma4:e4b)
set -euo pipefail
export MSYS_NO_PATHCONV=1   # Git Bash on Windows: keep /aws/... parameter names as they are
MYIP="${1:-}"; [[ "$MYIP" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Use: bash create-server-noadmin.sh <your public IP, e.g. 203.0.113.7>"; exit 2; }
REGION="${GENSL_REGION:-us-west-2}"; TYPE="${GENSL_TYPE:-c7g.2xlarge}"; BRANCH="${GENSL_BRANCH:-main}"; NAME=gensl-server
MODEL="${GENSL_OLLAMA_MODEL:-gemma4:e4b}"
export AWS_DEFAULT_REGION="$REGION"
if aws ec2 describe-instances --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
     --query 'Reservations[].Instances[].InstanceId' --output text | grep -q .; then
  echo "A $NAME already exists. Use server.sh to start or stop it."; exit 1
fi

echo "== SSH key"
if ! aws ec2 describe-key-pairs --key-names "$NAME" >/dev/null 2>&1; then
  umask 077
  aws ec2 create-key-pair --key-name "$NAME" --key-type ed25519 --query KeyMaterial --output text | tr -d '\r' > "$HOME/$NAME.pem"   # aws on Windows writes CRLF, which ssh refuses
  umask 022
fi

echo "== firewall (HTTPS for everyone, SSH for $MYIP only)"
VPC=$(aws ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId' --output text)
SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$NAME" "Name=vpc-id,Values=$VPC" --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = None ]; then
  SG=$(aws ec2 create-security-group --group-name "$NAME" --description "GenSL HTTPS + SSH from owner" --vpc-id "$VPC" --query GroupId --output text)
  for p in 80 443; do aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port $p --cidr 0.0.0.0/0 >/dev/null; done
fi
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$MYIP/32" >/dev/null 2>&1 || true

echo "== fixed address"
ALLOC=$(aws ec2 allocate-address --domain vpc --tag-specifications "ResourceType=elastic-ip,Tags=[{Key=Name,Value=$NAME}]" --query AllocationId --output text)
IP=$(aws ec2 describe-addresses --allocation-ids "$ALLOC" --query 'Addresses[0].PublicIp' --output text)
HOST="${IP//./-}.sslip.io"
# If the server is not created below, give the address back (an unused address is still billed).
trap '[ -z "${ID:-}" ] && { echo "Releasing $IP"; aws ec2 release-address --allocation-id "$ALLOC" || true; }' EXIT

echo "== server ($TYPE, Ubuntu 24.04)"
ARCH=arm64; case "$TYPE" in c7i*|c6i*|m7i*|t3*|c5*|m5*) ARCH=amd64;; esac
AMI=$(aws ssm get-parameter --name "/aws/service/canonical/ubuntu/server/24.04/stable/current/$ARCH/hvm/ebs-gp3/ami-id" --query Parameter.Value --output text)
# A temporary file that aws can read on Linux and in Git Bash on Windows (where /tmp is not C:/tmp).
UD_FILE=$(mktemp); UD_URI="file://$(cygpath -m "$UD_FILE" 2>/dev/null || echo "$UD_FILE")"
cat > "$UD_FILE" <<UD
#!/bin/bash
# Runs at the first start only. Waits up to 2 hours for the motion library, then installs (log: /var/log/gensl-setup.log).
exec >>/var/log/gensl-setup.log 2>&1
for i in \$(seq 1 240); do [ -f /home/ubuntu/motion-library.zip ] && break; sleep 30; done
mkdir -p /opt/gensl && mv /home/ubuntu/motion-library.zip /opt/gensl/
[ -f /home/ubuntu/synonyms.json ] && mv /home/ubuntu/synonyms.json /opt/gensl/
curl -fsSL https://raw.githubusercontent.com/sanaro99/sign-lang-gen/$BRANCH/gensl/pipeline/deploy/aws/setup-server.sh -o /root/setup-server.sh
GENSL_MODE=local GENSL_OLLAMA_MODEL=$MODEL GENSL_HOST=$HOST GENSL_BRANCH=$BRANCH GENSL_REGION=$REGION bash /root/setup-server.sh
UD
ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --security-group-ids "$SG" --key-name "$NAME" \
  --instance-initiated-shutdown-behavior stop \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":40,"VolumeType":"gp3"}}]' \
  --metadata-options HttpTokens=required --user-data "$UD_URI" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" --query 'Instances[0].InstanceId' --output text)
rm -f "$UD_FILE"
aws ec2 wait instance-running --instance-ids "$ID"
aws ec2 associate-address --instance-id "$ID" --allocation-id "$ALLOC" >/dev/null

cat <<MSG

Done. Server $ID is starting at https://$HOST
Next:
 1. Download the SSH key: CloudShell "Actions" > "Download file" > $HOME/$NAME.pem
    Keep it private (it opens the server). Then delete the CloudShell copy: rm ~/$NAME.pem
 2. Copy Bruce's motion library to the server within 2 hours, from your computer:
      scp -i $NAME.pem motion-library.zip ubuntu@$IP:
 3. About 20 minutes later https://$HOST/health should say "ok".
 4. The extension's access token is on the server:  ssh -i $NAME.pem ubuntu@$IP sudo cat /etc/gensl/secrets.env
The server switches itself off after 30 minutes with nobody watching. Start it with: bash server.sh start
If your computer's IP changes: bash server.sh allow-ssh <new IP>
MSG
