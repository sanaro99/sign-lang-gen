#!/usr/bin/env bash
# Lets GitHub Actions (only this repository's main branch) build the hosted extension and update the server,
# with no stored AWS password: GitHub proves who it is to AWS for each run (OpenID Connect). Run once in
# AWS CloudShell after create-server.sh:   bash setup-github.sh
#
# What the GitHub role can do, and nothing else: read the /gensl/* settings (including the extension token),
# put files under extension/ in the GenSL bucket, see whether gensl-server is running, and send it the
# update command. It cannot start, stop or create servers, so CI can never add server hours.
set -euo pipefail
REGION="${GENSL_REGION:-us-west-2}"; REPO="${GENSL_REPO:-sanaro99/sign-lang-gen}"; NAME=gensl-github
export AWS_DEFAULT_REGION="$REGION"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
BUCKET=$(aws ssm get-parameter --name /gensl/bucket --query Parameter.Value --output text)
PROVIDER="arn:aws:iam::$ACCOUNT:oidc-provider/token.actions.githubusercontent.com"

aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$PROVIDER" >/dev/null 2>&1 || \
  aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
    --client-id-list sts.amazonaws.com --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 >/dev/null

TRUST=$(cat <<JSON
{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Federated":"$PROVIDER"},
 "Action":"sts:AssumeRoleWithWebIdentity","Condition":{
  "StringEquals":{"token.actions.githubusercontent.com:aud":"sts.amazonaws.com",
                  "token.actions.githubusercontent.com:sub":"repo:$REPO:ref:refs/heads/main"}}}]}
JSON
)
if aws iam get-role --role-name "$NAME" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$NAME" --policy-document "$TRUST"
else
  aws iam create-role --role-name "$NAME" --assume-role-policy-document "$TRUST" --max-session-duration 3600 >/dev/null
fi
aws iam put-role-policy --role-name "$NAME" --policy-name gensl-ci --policy-document "$(cat <<JSON
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":"ssm:GetParameter","Resource":"arn:aws:ssm:$REGION:$ACCOUNT:parameter/gensl/*"},
 {"Effect":"Allow","Action":"s3:PutObject","Resource":"arn:aws:s3:::$BUCKET/extension/*"},
 {"Effect":"Allow","Action":"ec2:DescribeInstances","Resource":"*"},
 {"Effect":"Allow","Action":"ssm:SendCommand","Resource":"arn:aws:ssm:$REGION::document/AWS-RunShellScript"},
 {"Effect":"Allow","Action":"ssm:SendCommand","Resource":"arn:aws:ec2:$REGION:$ACCOUNT:instance/*",
  "Condition":{"StringEquals":{"ssm:resourceTag/Name":"gensl-server"}}},
 {"Effect":"Allow","Action":"ssm:GetCommandInvocation","Resource":"*"}]}
JSON
)"
cat <<MSG

Done. Last step, on GitHub: $REPO, Settings, Secrets and variables, Actions, Variables tab, New repository variable
  Name:  GENSL_AWS_ROLE_ARN
  Value: arn:aws:iam::$ACCOUNT:role/$NAME
(Optional: GENSL_AWS_REGION if not us-west-2.) The next push to main that touches gensl/ builds the hosted
extension into s3://$BUCKET/extension/ and, if the server is on, updates it.
MSG
