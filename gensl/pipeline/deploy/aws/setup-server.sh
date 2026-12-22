#!/usr/bin/env bash
# Installs and starts the GenSL service on a fresh Ubuntu 24.04 (arm64 or x86) AWS server. Run as root.
# create-server.sh passes this to the server as start-up script; running it again updates the code and restarts.
#
#   GENSL_MODE     "bedrock" (default): model on Amazon Bedrock, secrets in SSM, signs from S3 (needs the IAM
#                  role from create-server.sh). "local": no AWS permissions needed. The model runs on this server
#                  with Ollama, the access token is kept in /etc/gensl/secrets.env, and the signs come from
#                  /opt/gensl/motion-library.zip copied here over SSH (create-server-noadmin.sh, README).
#   GENSL_BUCKET   S3 bucket holding motion-library.zip (and optionally synonyms.json)   required for bedrock
#   GENSL_HOST     public host name for HTTPS, e.g. 1-2-3-4.sslip.io                    required
#   GENSL_OLLAMA_MODEL  model for "local" (default gemma4:e4b, the model measured on the laptop)
#   GENSL_BRANCH   sign-lang-gen branch to run (default main)
#   GENSL_REGION   AWS region of the Bedrock endpoint and the secrets (default us-west-2)
#   GENSL_MODEL    Bedrock model id (default qwen.qwen3-235b-a22b-2507; the /gensl/model parameter wins)
#   GENSL_IDLE_MIN minutes with no viewers before the server switches itself off (default 30; 0 = never)
#   GENSL_EXTENSION_IDS  extension IDs allowed to call the server, separated by commas (default: the unpacked build's
#                  ID). Add the Chrome Web Store listing's ID here once it has one: the store assigns its own.
#   GENSL_DAILY_CALLS    most model calls a day before translation pauses until midnight UTC (default 10000 for
#                  bedrock, about $3 a day at most with Qwen3; 0 for local, which costs nothing per call)
#
# Secrets never pass through this script's arguments. bedrock: the service reads the Bedrock API key and the
# extension's access token from SSM Parameter Store (/gensl/bedrock-api-key, /gensl/access-token) at start.
# local: the token is made here once, readable only by root and the service.
# Every start of the server checks for new code on the branch and re-runs this script if there is any.
set -euo pipefail
# A later run (GitHub deploy, or by hand) reuses the first run's settings.
[ -f /etc/gensl/setup.env ] && . /etc/gensl/setup.env
: "${GENSL_HOST:?set GENSL_HOST}"
MODE="${GENSL_MODE:-bedrock}"; OLLAMA_MODEL="${GENSL_OLLAMA_MODEL:-gemma4:e4b}"
case "$MODE" in bedrock) : "${GENSL_BUCKET:?set GENSL_BUCKET}";; local) GENSL_BUCKET="";; *) echo "GENSL_MODE must be bedrock or local"; exit 2;; esac
BRANCH="${GENSL_BRANCH:-main}"; REGION="${GENSL_REGION:-us-west-2}"; IDLE_MIN="${GENSL_IDLE_MIN:-30}"
EXT_IDS="${GENSL_EXTENSION_IDS:-cpcohlbhfkfccielappglkngmmlojjnh}"
[[ "$EXT_IDS" =~ ^[a-p]{32}(,[a-p]{32})*$ ]] || { echo "GENSL_EXTENSION_IDS: 32-letter extension IDs (a-p), separated by commas"; exit 2; }
EXT_ORIGINS=$(echo "$EXT_IDS" | sed 's#\([a-p]\{32\}\)#chrome-extension://\1#g')
if [ "$MODE" = bedrock ]; then DAILY_CALLS="${GENSL_DAILY_CALLS:-10000}"; else DAILY_CALLS="${GENSL_DAILY_CALLS:-0}"; fi
[[ "$DAILY_CALLS" =~ ^[0-9]+$ ]] || { echo "GENSL_DAILY_CALLS must be a whole number"; exit 2; }
ROOT=/opt/gensl; SLG="$ROOT/sign-lang-gen"; PIPE="$SLG/gensl/pipeline"
export DEBIAN_FRONTEND=noninteractive
# The first-boot script and systemd units run without HOME, and the ollama CLI panics without it.
export HOME="${HOME:-/root}"

echo "== packages"
apt-get update -q
apt-get install -y -q python3-venv python3-dev build-essential git unzip curl jq debian-keyring debian-archive-keyring apt-transport-https
if ! command -v caddy >/dev/null; then
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
  curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
  apt-get update -q && apt-get install -y -q caddy
fi
if [ "$MODE" = bedrock ]; then command -v aws >/dev/null || snap install aws-cli --classic; fi
AWS="$(command -v aws || echo /snap/bin/aws)"

if [ "$MODE" = local ]; then
  echo "== model on this server (Ollama, $OLLAMA_MODEL)"
  command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
  # Keep the model loaded between sentences, and listen on this machine only.
  mkdir -p /etc/systemd/system/ollama.service.d
  printf '[Service]\nEnvironment=OLLAMA_KEEP_ALIVE=-1\nEnvironment=OLLAMA_HOST=127.0.0.1:11434\n' > /etc/systemd/system/ollama.service.d/gensl.conf
  systemctl daemon-reload && systemctl enable -q ollama && systemctl restart ollama
  for i in $(seq 1 30); do curl -s -m 2 http://127.0.0.1:11434/api/version >/dev/null && break; sleep 2; done
  ollama pull "$OLLAMA_MODEL"
fi

echo "== code"
mkdir -p "$ROOT"
id gensl >/dev/null 2>&1 || useradd --system --home "$ROOT" --shell /usr/sbin/nologin gensl
# The code belongs to the gensl user; root still has to fetch it on later runs.
for d in "$SLG" "$ROOT/signir"; do git config --system --get-all safe.directory 2>/dev/null | grep -qxF "$d" || git config --system --add safe.directory "$d"; done
for repo in sign-lang-gen signir; do
  if [ -d "$ROOT/$repo/.git" ]; then git -C "$ROOT/$repo" fetch -q origin; else git clone -q "https://github.com/sanaro99/$repo.git" "$ROOT/$repo"; fi
done
git -C "$SLG" checkout -q "origin/$BRANCH" && git -C "$ROOT/signir" checkout -q origin/main

echo "== python (service)"
[ -x "$ROOT/venv/bin/python" ] || python3 -m venv "$ROOT/venv"
"$ROOT/venv/bin/pip" install -q --upgrade pip
"$ROOT/venv/bin/pip" install -q -r "$PIPE/service/requirements.txt"
echo "== python (SignIR, in its own environment as the service expects)"
[ -x "$ROOT/signir/.venv/bin/python" ] || python3 -m venv "$ROOT/signir/.venv"
"$ROOT/signir/.venv/bin/pip" install -q --upgrade pip
"$ROOT/signir/.venv/bin/pip" install -q -e "$ROOT/signir[natural,events]"
"$ROOT/signir/.venv/bin/python" -c "import en_core_web_sm" 2>/dev/null || \
  "$ROOT/signir/.venv/bin/pip" install -q "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

echo "== speech and speaker models"
mkdir -p "$ROOT/models"
SLG_MODELS_DIR="$ROOT/models" "$ROOT/venv/bin/python" "$PIPE/service/tools/fetch_models.py" parakeet wespeaker

echo "== Bruce's motion library (not in git: from S3, or copied here as $ROOT/motion-library.zip)"
if [ ! -f "$ROOT/motion-assets/library/index.json" ] || [ "${GENSL_REFRESH_LIBRARY:-0}" = 1 ] || [ -f "$ROOT/motion-library.zip" ]; then
  if [ -f "$ROOT/motion-library.zip" ]; then mv "$ROOT/motion-library.zip" /tmp/motion-library.zip
  elif [ "$MODE" = bedrock ]; then "$AWS" s3 cp --only-show-errors --region "$REGION" "s3://$GENSL_BUCKET/motion-library.zip" /tmp/motion-library.zip
  else echo "Copy motion-library.zip to $ROOT/ first (README)."; exit 1; fi
  rm -rf "$ROOT/motion-assets/library" && mkdir -p "$ROOT/motion-assets"
  unzip -q /tmp/motion-library.zip -d "$ROOT/motion-assets/library" && rm /tmp/motion-library.zip
  # A zip of the folder itself has one extra level: library/library/index.json.
  if [ ! -f "$ROOT/motion-assets/library/index.json" ] && [ -f "$ROOT/motion-assets/library/library/index.json" ]; then
    mv "$ROOT/motion-assets/library/library" "$ROOT/motion-assets/lib.tmp" && rm -rf "$ROOT/motion-assets/library" && mv "$ROOT/motion-assets/lib.tmp" "$ROOT/motion-assets/library"
  fi
fi
# Signs corrected in words live in the repository, so they are rebuilt on every install.
"$ROOT/venv/bin/python" "$PIPE/service/tools/build_sign_library.py" --only described --out "$ROOT/motion-assets/library" \
  || echo "WARNING: signs from written descriptions were not built; the recorded versions play instead"
mkdir -p "$SLG/data/sign_library"
if [ -f "$ROOT/synonyms.json" ]; then cp "$ROOT/synonyms.json" "$SLG/data/sign_library/synonyms.json"
elif [ "$MODE" = bedrock ]; then "$AWS" s3 cp --only-show-errors --region "$REGION" "s3://$GENSL_BUCKET/synonyms.json" "$SLG/data/sign_library/synonyms.json" 2>/dev/null || true; fi

echo "== settings"
if [ "$MODE" = local ]; then
  LLM='{"baseUrl": "http://127.0.0.1:11434/v1", "model": "'"$OLLAMA_MODEL"'", "reasoningEffort": "none", "timeoutS": 115, "dailyCalls": '"$DAILY_CALLS"'}'
else
  LLM='{"baseUrl": "https://bedrock-mantle.'"$REGION"'.api.aws/v1", "model": "'"${GENSL_MODEL:-qwen.qwen3-235b-a22b-2507}"'", "reasoningEffort": "none", "timeoutS": 60, "dailyCalls": '"$DAILY_CALLS"'}'
fi
cat > "$PIPE/config.json" <<JSON
{
  "llm": $LLM,
  "glossRepo": "$SLG",
  "signirRepo": "$ROOT/signir",
  "motionLibrary": "$ROOT/motion-assets/library",
  "modelsDir": "$ROOT/models",
  "extensionOrigin": "$EXT_ORIGINS",
  "publicUrl": "https://$GENSL_HOST",
  "prepare": false,
  "gloss": {"signLibrary": true, "snapToLibrary": true, "discourseMemory": true, "retrieval": {"k": 0}}
}
JSON
mkdir -p /etc/gensl
cat > /etc/gensl/setup.env <<ENV
GENSL_BUCKET=$GENSL_BUCKET
GENSL_HOST=$GENSL_HOST
GENSL_BRANCH=$BRANCH
GENSL_REGION=$REGION
GENSL_IDLE_MIN=$IDLE_MIN
GENSL_EXTENSION_IDS=$EXT_IDS
GENSL_DAILY_CALLS=$DAILY_CALLS
GENSL_MODE=$MODE
GENSL_OLLAMA_MODEL=$OLLAMA_MODEL
ENV
if [ "$MODE" = local ]; then
  if [ ! -s /etc/gensl/secrets.env ]; then
    umask 077; echo "SLG_ACCESS_TOKEN=$(openssl rand -hex 24)" > /etc/gensl/secrets.env; umask 022
  fi
  cat > /etc/gensl/start.sh <<SH
#!/usr/bin/env bash
# Reads the access token (made once by setup-server.sh), then runs the service on 127.0.0.1:8788.
set -euo pipefail
set -a; . /etc/gensl/secrets.env; set +a
cd "$PIPE/service" && exec "$ROOT/venv/bin/python" app.py
SH
else
cat > /etc/gensl/start.sh <<SH
#!/usr/bin/env bash
# Reads the secrets from SSM Parameter Store into this process only, then runs the service on 127.0.0.1:8788.
set -euo pipefail
get() { $AWS ssm get-parameter --region "$REGION" --with-decryption --name "\$1" --query Parameter.Value --output text; }
export SLG_LLM_API_KEY="\$(get /gensl/bedrock-api-key)"
export SLG_ACCESS_TOKEN="\$(get /gensl/access-token)"
model="\$(get /gensl/model 2>/dev/null || true)"; [ -n "\$model" ] && [ "\$model" != None ] && export SLG_MODEL="\$model"
cd "$PIPE/service" && exec "$ROOT/venv/bin/python" app.py
SH
fi
chmod 750 /etc/gensl/start.sh
chown -R gensl:gensl "$ROOT"

cat > /etc/systemd/system/gensl.service <<UNIT
[Unit]
Description=GenSL service
After=network-online.target
Wants=network-online.target
[Service]
User=gensl
ExecStart=/etc/gensl/start.sh
Restart=on-failure
RestartSec=5
[Install]
WantedBy=multi-user.target
UNIT
chgrp gensl /etc/gensl/start.sh
[ -f /etc/gensl/secrets.env ] && chgrp gensl /etc/gensl/secrets.env && chmod 640 /etc/gensl/secrets.env

echo "== new code at every start"
cat > /etc/gensl/update.sh <<SH
#!/usr/bin/env bash
# Runs before the service at each boot: if the branch has new commits, re-run the (new) setup script.
set -u
git -C "$SLG" fetch -q origin "$BRANCH" || exit 0
[ "\$(git -C "$SLG" rev-parse HEAD)" = "\$(git -C "$SLG" rev-parse "origin/$BRANCH")" ] && exit 0
logger "gensl: new code on $BRANCH, updating"
bash <(git -C "$SLG" show "origin/$BRANCH:gensl/pipeline/deploy/aws/setup-server.sh")
SH
chmod 750 /etc/gensl/update.sh
cat > /etc/systemd/system/gensl-update.service <<UNIT
[Unit]
Description=Update GenSL code before it starts
After=network-online.target
Wants=network-online.target
Before=gensl.service
[Service]
Type=oneshot
ExecStart=/etc/gensl/update.sh
TimeoutStartSec=1800
[Install]
WantedBy=multi-user.target
UNIT

echo "== HTTPS ($GENSL_HOST)"
cat > /etc/caddy/Caddyfile <<CADDY
$GENSL_HOST {
  reverse_proxy 127.0.0.1:8788
}
CADDY

echo "== switch off when nobody is watching"
cat > /etc/gensl/idle-check.sh <<'SH'
#!/usr/bin/env bash
# Every 5 minutes: if nothing was listened to or prepared for IDLE_MIN minutes, power off (the server is created
# with "stop on shutdown", so AWS stops billing for its processor; the disk and address stay). A paused video in a
# forgotten tab does not count as watching: /health's "work" only goes up while audio or captions are worked on.
set -u
IDLE_MIN="${1:-30}"; STATE=/var/lib/gensl-idle; LAST=/var/lib/gensl-idle-work; [ "$IDLE_MIN" = 0 ] && exit 0
up_min=$(( $(cut -d. -f1 /proc/uptime) / 60 ))
work=$(curl -s -m 5 http://127.0.0.1:8788/health | jq -r '.work // 0' 2>/dev/null); work="${work:-0}"
last=$(cat "$LAST" 2>/dev/null || echo 0); echo "$work" > "$LAST"
if [ "$work" != 0 ] && [ "$work" != "$last" ]; then echo 0 > "$STATE"; exit 0; fi
idle=$(( $(cat "$STATE" 2>/dev/null || echo 0) + 5 )); echo "$idle" > "$STATE"
if [ "$idle" -ge "$IDLE_MIN" ] && [ "$up_min" -ge "$IDLE_MIN" ]; then echo 0 > "$STATE"; logger "gensl: idle ${idle} min, powering off"; /sbin/shutdown -h now; fi
SH
chmod 755 /etc/gensl/idle-check.sh
cat > /etc/systemd/system/gensl-idle.service <<UNIT
[Unit]
Description=Power off GenSL server when idle
[Service]
Type=oneshot
ExecStart=/etc/gensl/idle-check.sh $IDLE_MIN
UNIT
cat > /etc/systemd/system/gensl-idle.timer <<UNIT
[Unit]
Description=Check every 5 minutes whether the GenSL server is idle
[Timer]
OnBootSec=5min
OnUnitActiveSec=5min
[Install]
WantedBy=timers.target
UNIT
echo 0 > /var/lib/gensl-idle

systemctl daemon-reload
systemctl enable -q gensl-update.service gensl.service gensl-idle.timer
# --no-block: this script can itself run inside gensl-update, which gensl.service waits for.
systemctl start --no-block gensl-idle.timer
systemctl restart --no-block gensl.service caddy
echo "== done: https://$GENSL_HOST/health"
