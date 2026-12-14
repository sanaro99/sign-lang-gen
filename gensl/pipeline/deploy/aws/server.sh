#!/usr/bin/env bash
# Start, stop or check the GenSL server. Run in AWS CloudShell:  bash server.sh start|stop|status
# No-admin version only: bash server.sh allow-ssh <IP>  lets a new computer IP reach the server over SSH.
# While stopped you pay only for its disk and fixed address (about $6 a month together), not its processor.
set -euo pipefail
export AWS_DEFAULT_REGION="${GENSL_REGION:-us-west-2}"
ID=$(aws ec2 describe-instances --filters Name=tag:Name,Values=gensl-server \
  "Name=instance-state-name,Values=pending,running,stopping,stopped" --query 'Reservations[0].Instances[0].InstanceId' --output text)
[ "$ID" = None ] && { echo "No gensl-server found. Create it with create-server.sh."; exit 1; }
IP=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
case "${1:-status}" in
  start)  aws ec2 start-instances --instance-ids "$ID" >/dev/null; aws ec2 wait instance-running --instance-ids "$ID"
          IP=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
          echo "Started. Ready in about a minute at https://${IP//./-}.sslip.io/health" ;;
  stop)   aws ec2 stop-instances --instance-ids "$ID" >/dev/null; echo "Stopping $ID." ;;
  status) aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].State.Name' --output text
          [ "$IP" != None ] && echo "https://${IP//./-}.sslip.io/health" ;;
  allow-ssh)
          [[ "${2:-}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Use: bash server.sh allow-ssh <IP>"; exit 2; }
          SG=$(aws ec2 describe-instances --instance-ids "$ID" --query 'Reservations[0].Instances[0].SecurityGroups[0].GroupId' --output text)
          aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 22 --cidr "$2/32" >/dev/null && echo "SSH allowed from $2" ;;
  *) echo "Use: bash server.sh start|stop|status|allow-ssh <IP>"; exit 2 ;;
esac
