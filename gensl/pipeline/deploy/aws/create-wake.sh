#!/usr/bin/env bash
# Creates (or updates) the function that switches the GenSL server on when a viewer opens the extension:
# an AWS Lambda "gensl-wake" with its own web address. It needs an IAM role "gensl-wake-lambda" that Lambda may
# use and that may only start the server; an account administrator makes it once (README, "Switching on by itself").
#
#   curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/create-wake.sh
#   bash create-wake.sh            # asks for the extension's access token (hidden), or set GENSL_TOKEN
#
# Only a SHA-256 hash of the token is stored in the function. Run it again after changing the token or the code.
#   GENSL_REGION (us-west-2)  GENSL_BRANCH (main; only used when wake/index.py is not next to this script)
set -euo pipefail
export AWS_DEFAULT_REGION="${GENSL_REGION:-us-west-2}" AWS_PAGER="" MSYS_NO_PATHCONV=1
NAME=gensl-wake; ROLE=gensl-wake-lambda; HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
PY=$(command -v python3 || command -v python); "$PY" -c "" 2>/dev/null || PY=python   # Windows has a python3 stub

TOKEN="${GENSL_TOKEN:-}"
[ -n "$TOKEN" ] || { read -rsp "Paste the extension's access token (input hidden), then Enter: " TOKEN; echo; }
[ -n "$TOKEN" ] || { echo "No token given."; exit 2; }
HASH=$(printf %s "$TOKEN" | sha256sum | cut -d' ' -f1); unset TOKEN

echo "== code"
WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
if [ -f "$HERE/wake/index.py" ]; then cp "$HERE/wake/index.py" "$WORK/"
else curl -fsSL "https://raw.githubusercontent.com/sanaro99/sign-lang-gen/${GENSL_BRANCH:-main}/gensl/pipeline/deploy/aws/wake/index.py" -o "$WORK/index.py"; fi
cd "$WORK" && "$PY" -m zipfile -c wake.zip index.py

echo "== function $NAME"
if aws lambda get-function --function-name "$NAME" >/dev/null 2>&1; then
  aws lambda update-function-code --function-name "$NAME" --zip-file fileb://wake.zip >/dev/null
  aws lambda wait function-updated-v2 --function-name "$NAME"
  aws lambda update-function-configuration --function-name "$NAME" --environment "Variables={TOKEN_SHA256=$HASH}" >/dev/null
  aws lambda wait function-updated-v2 --function-name "$NAME"
else
  aws logs create-log-group --log-group-name "/aws/lambda/$NAME" 2>/dev/null || true
  aws logs put-retention-policy --log-group-name "/aws/lambda/$NAME" --retention-in-days 14
  aws lambda create-function --function-name "$NAME" --description "Starts the stopped GenSL server when a viewer opens the extension" \
    --runtime python3.13 --architectures arm64 --handler index.handler --role "arn:aws:iam::$ACCOUNT:role/$ROLE" \
    --timeout 15 --memory-size 256 --environment "Variables={TOKEN_SHA256=$HASH}" --tags Name="$NAME" --zip-file fileb://wake.zip >/dev/null
  aws lambda wait function-active-v2 --function-name "$NAME"
fi

echo "== web address"
aws lambda get-function-url-config --function-name "$NAME" >/dev/null 2>&1 || \
  aws lambda create-function-url-config --function-name "$NAME" --auth-type NONE >/dev/null
# Both permissions are needed for a public address. The function itself refuses callers without the token.
POLICY=$(aws lambda get-policy --function-name "$NAME" --query Policy --output text 2>/dev/null || true)
[[ "$POLICY" == *UrlPolicyInvokeURL* ]] || aws lambda add-permission --function-name "$NAME" --statement-id UrlPolicyInvokeURL \
  --action lambda:InvokeFunctionUrl --principal '*' --function-url-auth-type NONE >/dev/null
[[ "$POLICY" == *UrlPolicyInvokeFunction* ]] || aws lambda add-permission --function-name "$NAME" --statement-id UrlPolicyInvokeFunction \
  --action lambda:InvokeFunction --principal '*' --invoked-via-function-url >/dev/null
URL=$(aws lambda get-function-url-config --function-name "$NAME" --query FunctionUrl --output text)
echo "Done. Build the extension with:  --wake-url ${URL%/}"
