# Running GenSL on AWS (Bedrock + one small server)

This runs the GenSL service on a small AWS server so viewers need nothing installed except the extension.
The English-to-gloss model is Amazon Bedrock (pay per use). Speech-to-text (Parakeet), the SignIR check
and Bruce's motion library run on the server, the same as on your computer.

**Status: written but not yet run end to end.** Treat the first run as a test.

## What it costs (December 2026 prices, us-west-2)

| Part | Price | When you pay |
|---|---|---|
| Server, `c7g.xlarge` (4 Arm cores, 8 GB) | about $0.15 an hour | only while it is switched on |
| Disk (30 GB) + fixed address | about $6 a month together | all the time, even when switched off |
| Bedrock gloss model (e.g. Gemma 4 26B) | about $0.15 per hour of video | per use |
| Motion library in S3 (~0.5 GB) | a few cents a month | all the time |

The server **switches itself off after 30 minutes with nobody watching**, so a forgotten server costs little.
Start it again before a test session (below). To remove everything, see "Removing it".

## Before you start

1. **Bedrock API key.** AWS console, Amazon Bedrock, API keys, create one. Prefer a long-term key with an
   expiry date that covers the test. You paste it once into `create-server.sh`; it is stored encrypted in
   SSM Parameter Store and never written to disk or git.
2. **Model id.** In AWS CloudShell, list what your key can use:
   `curl -s https://bedrock-mantle.us-west-2.api.aws/v1/models -H "Authorization: Bearer $KEY" | jq -r '.data[].id'`
   and pick the Gemma 4 26B id (or another model; it is only a setting).
3. **Motion library.** On your computer, zip the *contents* of `pipeline/motion-assets/library`
   (index.json at the top) as `motion-library.zip`. Optional: `gloss-tools/synonyms.json`.

## Create the server (once)

Open **CloudShell** (the `>_` icon in the AWS console's top bar) in **US West (Oregon)** and run:

```bash
curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/create-server.sh
curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/server.sh
GENSL_MODEL=<model id> bash create-server.sh
```

It prints the server's address (`https://<ip-with-dashes>.sslip.io`) and the bucket name. Then upload
`motion-library.zip` (and `synonyms.json`) to that bucket in the S3 console. The server waits for the zip,
installs everything (about 15-20 minutes) and starts. Check `https://<address>/health`.

The address uses sslip.io, a free service that turns an IP address into a name so the server can get an HTTPS
certificate. A domain of your own can replace it later (edit `/etc/caddy/Caddyfile` and `publicUrl`).

## Extension for the hosted server

Build the extension pointed at the server, with the shared token:

```bash
cd gensl/pipeline/extension
TOKEN=$(aws ssm get-parameter --name /gensl/access-token --with-decryption --query Parameter.Value --output text)  # in CloudShell
node scripts/build.mjs --flavor demo --service-url https://<address> --access-token <TOKEN>
```

Give testers the `dist/demo` folder (zip). The token is inside the extension, so it only keeps strangers
from using your Bedrock credits; it is not a password. To shut someone out, change `/gensl/access-token`,
restart the server, and rebuild the extension.

Because audio now leaves the viewer's computer, the extension's consent screen says so: the service declares
itself as "GenSL hosted service, off this device" (`publicUrl` in the settings).

## Every test session

```bash
bash server.sh start    # about a minute until /health answers
bash server.sh status
bash server.sh stop     # or just leave it: it switches off after 30 idle minutes
```

## Changing settings later

- Model: `aws ssm put-parameter --overwrite --name /gensl/model --type String --value <id>`, then restart
  (`bash server.sh stop`, `start`).
- Code update or new motion library: connect with **Session Manager** (EC2 console, the server, Connect) and
  run `sudo GENSL_BUCKET=<bucket> GENSL_HOST=<address> GENSL_REFRESH_LIBRARY=1 bash /root/setup-server.sh`.
- Logs: `journalctl -u gensl -f` (service), `/var/log/gensl-setup.log` (install).

## Turned off on the server, on purpose

- **Whole-video preparation** (`prepare: false`): it downloads YouTube audio, which YouTube often blocks from
  cloud servers. The live path (the extension sends the tab's audio) is unaffected.
- **Retrieved ASLLRP examples** (`retrieval.k: 0`): the ASLLRP licence does not allow copying its text to a
  hosted server. A self-written example pool can replace it later.

## Removing it

EC2 console: terminate `gensl-server` and release its Elastic IP. S3: empty and delete the bucket.
IAM: delete role and instance profile `gensl-server`. Systems Manager: delete the `/gensl/*` parameters.
