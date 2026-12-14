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
| Bedrock gloss model (Qwen3 235B) | about $0.25 per hour of video | per use |
| Motion library in S3 (~0.5 GB) | a few cents a month | all the time |

The server **switches itself off after 30 minutes with nobody watching**, so a forgotten server costs little.
Start it again before a test session (below). To remove everything, see "Removing it".

## Before you start

1. **Bedrock API key.** AWS console, Amazon Bedrock, API keys, create one. Prefer a long-term key with an
   expiry date that covers the test. You paste it once into `create-server.sh`; it is stored encrypted in
   SSM Parameter Store and never written to disk or git.
2. **Model.** The default is Qwen3 235B (`qwen.qwen3-235b-a22b-2507`); the backup is DeepSeek V3.2
   (`deepseek.v3.2`). Both run on the OpenAI-style endpoint with thinking off (`reasoning_effort` "none").
   Picked on 2026-12-14 from a test on 48 caption and 84 ASLLRP development sentences: Qwen3 was the fastest
   (under 1 s a sentence) with the best chrF; DeepSeek matched its quality at about twice the time. Gemma 4 is
   listed but not served on that endpoint, Kimi K3.1 wrote its reasoning into the gloss, and Claude models need
   Anthropic's use-case form first. The model is only a setting: list ids with
   `curl -s https://bedrock-mantle.us-west-2.api.aws/v1/models -H "Authorization: Bearer $KEY" | jq -r '.data[].id'`.
3. **Motion library.** On your computer, zip the *contents* of `pipeline/motion-assets/library`
   (index.json at the top) as `motion-library.zip`. Optional: `gloss-tools/synonyms.json`.

## Create the server (once)

Open **CloudShell** (the `>_` icon in the AWS console's top bar) in **US West (Oregon)** and run:

```bash
curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/create-server.sh
curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/server.sh
bash create-server.sh            # GENSL_MODEL=deepseek.v3.2 for the backup
```

It prints the server's address (`https://<ip-with-dashes>.sslip.io`) and the bucket name. Then upload
`motion-library.zip` (and `synonyms.json`) to that bucket in the S3 console. The server waits for the zip,
installs everything (about 15-20 minutes) and starts. Check `https://<address>/health`.

The address uses sslip.io, a free service that turns an IP address into a name so the server can get an HTTPS
certificate. A domain of your own can replace it later (edit `/etc/caddy/Caddyfile` and `publicUrl`).

## Automatic builds and updates (GitHub Actions, free)

Run once in CloudShell, after `create-server.sh`:

```bash
curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/setup-github.sh
bash setup-github.sh
```

Then add the repository variable it prints (`GENSL_AWS_ROLE_ARN`) on GitHub. From then on, every push to `main`
that touches `gensl/` runs the usual tests and then:

1. builds the extension for the server, with the token read from AWS at build time;
2. uploads it to **your private bucket** as `extension/gensl-hosted-latest.zip` (plus one copy per version);
3. updates the server's code **only if the server is already switched on**. CI never starts it.

**Why the bucket and not GitHub:** this repository is public, so anything GitHub keeps from a run (downloads,
releases, logs) can be seen by anyone. The hosted extension contains the access token, so it never goes there;
the token is hidden in the logs too. Share the zip from the S3 console (select it, Object actions, "Share with
a presigned URL": a link that expires, at most 12 hours from the console).

**Cost:** GitHub Actions is free for public repositories. GitHub gets no AWS password: AWS checks for each run
that the request really comes from this repository's `main` branch, and the access it gets is limited to
reading the settings, writing to `extension/` in the bucket and sending the update command.

## Extension for the hosted server (by hand)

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
- Code update: automatic on push when the server is on (above). By hand, or for a new motion library: connect
  with **Session Manager** (EC2 console, the server, Connect) and run
  `sudo GENSL_REFRESH_LIBRARY=1 bash /root/setup-server.sh` (it remembers the bucket and address).
- Logs: `journalctl -u gensl -f` (service), `/var/log/gensl-setup.log` (install).

## Turned off on the server, on purpose

- **Whole-video preparation** (`prepare: false`): it downloads YouTube audio, which YouTube often blocks from
  cloud servers. The live path (the extension sends the tab's audio) is unaffected.
- **Retrieved ASLLRP examples** (`retrieval.k: 0`): the ASLLRP licence does not allow copying its text to a
  hosted server. A self-written example pool can replace it later.

## Removing it

EC2 console: terminate `gensl-server` and release its Elastic IP. S3: empty and delete the bucket.
IAM: delete role and instance profile `gensl-server`, role `gensl-github` and the GitHub identity provider. Systems Manager: delete the `/gensl/*` parameters.
