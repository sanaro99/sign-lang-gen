# Running GenSL on AWS (Bedrock + one small server)

This runs the GenSL service on a small AWS server so viewers need nothing installed except the extension.
The English-to-gloss model is Amazon Bedrock (pay per use). Speech-to-text (Parakeet), the SignIR check
and Bruce's motion library run on the server, the same as on your computer.

**Status:** the no-admin version below ran end to end on 2026-12-21 (Oregon, c7g.2xlarge, Gemma 4 E4B): about
1.4 seconds to translate a sentence, and each sentence ready about 2.5 seconds after the speaker finished it.
The Bedrock version is still untested.

## What it costs (December 2026 prices, us-west-2)

| Part | Price | When you pay |
|---|---|---|
| Server, `c7g.xlarge` (4 Arm cores, 8 GB) | about $0.15 an hour | only while it is switched on |
| Disk (30 GB) + fixed address | about $6 a month together | all the time, even when switched off |
| Bedrock gloss model (Qwen3 235B) | about $0.25 per hour of video | per use |
| Motion library in S3 (~0.5 GB) | a few cents a month | all the time |

The server **switches itself off after 30 minutes with nobody watching** (a paused video in a forgotten tab does not
count), so a forgotten server costs little. Start it again before a test session (below), or let the extension do it
("Switching on by itself"). To remove everything, see "Removing it".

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

## Opening it to the public

A public extension carries its access token, so anyone who unpacks it can read the token. The token then only
keeps out casual callers, and these limits protect the credits:

- **Spending.** Watch it in the AWS Billing console, or in the CloudBank portal for a CloudBank account (CloudBank
  blocks AWS Budgets alerts in its accounts).
- **Daily model limit.** On Bedrock the server stops translating after 10,000 model calls in a day (about $3 at
  most with Qwen3) and starts again at midnight UTC. Change it with `GENSL_DAILY_CALLS` (`0` = no limit); the
  current count is in `/v1/info` under `translation.dailyCalls`. The Gemma version has no limit, since it costs
  nothing per call.
- **Viewers at once.** At most 4 videos are signed at the same time, and their sentences take turns on one
  translator, so a busy server is slower for everyone.

**Chrome Web Store.** Build the store package with `--store` (for example
`node scripts/build.mjs --flavor demo --service-url https://<address> --access-token <TOKEN> --store`). It leaves
out the manifest's pinned `key`, which the store refuses on a new listing, so the listing gets its own ID. Add
that ID to the server: `GENSL_EXTENSION_IDS=cpcohlbhfkfccielappglkngmmlojjnh,<store ID>` in
`/etc/gensl/setup.env`, then `sudo bash /root/setup-server.sh`. Before listing, check the licences: Bruce is a
MetaHuman (Epic's MetaHuman licence) and about 145 signs come from WLASL videos (research and non-commercial
only). The store also asks for a privacy policy, since video audio leaves the viewer's computer.

## Switching on by itself

With this, nobody starts the server by hand: when a viewer turns ASL on and the server is off, the extension asks a
small AWS Lambda function, `gensl-wake`, to start it, and shows "Starting the signing server" until it answers.
Measured on 2026-12-21: 18 to 37 seconds from off to answering. The first start after new code reached `main` takes
longer, because the server installs it first. Only a tab somebody is looking at starts the server.

1. **One role, made once by an account administrator** (CloudBank support did this on request): `gensl-wake-lambda`,
   trusted by `lambda.amazonaws.com`, with `ec2:StartInstances` limited to instances tagged `Name=gensl-server`,
   `ec2:DescribeInstances`, and the AWS policy `AWSLambdaBasicExecutionRole`; plus `iam:PassRole` on that role for
   your own role.
2. Run `bash create-wake.sh` (CloudShell, or Git Bash with a signed-in AWS CLI). It asks for the extension's access
   token, stores only its SHA-256 hash, and prints the function's address.
3. Build the extension with that address as well: `--wake-url https://<id>.lambda-url.us-west-2.on.aws`.

The function refuses callers without the token, receives nothing about the viewer or the video, and can only start
that one server. Like the token itself, the address is inside the extension, so somebody who unpacks it could start
the server; it then runs for 30 idle minutes (about 15 cents). At this use Lambda stays within its free allowance.
Its log is in CloudWatch, `/aws/lambda/gensl-wake` (kept 14 days). After changing the access token, run
`create-wake.sh` again.

## Every test session

With "Switching on by itself" set up, there is nothing to do. By hand:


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

## No-admin version (no IAM rights, model on the server)

For accounts that cannot create IAM users, roles or GitHub sign-in (for example a UW CloudBank role with
only PowerUserAccess). Nothing here needs IAM, SSM secrets, S3 or Bedrock: the server runs Gemma
(`gemma4:e4b`, the model tested on the laptop) with Ollama, so translations are as good as on the laptop
and about as slow (several seconds a sentence), not like Qwen3 on Bedrock.

| Part | Price | When you pay |
|---|---|---|
| Server, `c7g.2xlarge` (8 Arm cores, 16 GB, room for Gemma) | about $0.29 an hour | only while it is switched on |
| Disk (40 GB) + fixed address | about $7 a month together | all the time |
| Model | nothing extra | |

These steps also work from Git Bash on Windows with a signed-in AWS CLI (`aws login --profile <name>`, then
`AWS_PROFILE=<name> bash create-server-noadmin.sh <IP>`): the key is then saved in your home folder, so skip
step 3 and move it to `~/.ssh`.

1. Find your computer's public IP (search "what is my ip", or `curl https://checkip.amazonaws.com`).
2. CloudShell:
   ```bash
   curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/create-server-noadmin.sh
   curl -fsSLO https://raw.githubusercontent.com/sanaro99/sign-lang-gen/main/gensl/pipeline/deploy/aws/server.sh
   bash create-server-noadmin.sh <your IP>
   ```
3. CloudShell, Actions, Download file: `/home/cloudshell-user/gensl-server.pem`. Keep it private, then
   `rm ~/gensl-server.pem` in CloudShell.
4. From your computer, within 2 hours: zip the *contents* of `motion-assets/library` (so `index.json` is at the
   top of the zip) as `motion-library.zip` and run `scp -i gensl-server.pem motion-library.zip ubuntu@<IP>:`.
   The server then installs itself (about 20 minutes; log `/var/log/gensl-setup.log`).
5. Build the extension for it ("Extension for the hosted server" below) with the token from
   `ssh -i gensl-server.pem ubuntu@<IP> sudo cat /etc/gensl/secrets.env`.

Updates: there is no GitHub deploy. Each time the server starts it checks the branch for new code and
re-installs if there is any, so `bash server.sh stop` then `start` picks up the latest `main`. A new motion
library: copy it as above to `/home/ubuntu/`, then `ssh ... "sudo mv motion-library.zip /opt/gensl/ && sudo bash /root/setup-server.sh"`.
If your IP changes: `bash server.sh allow-ssh <new IP>` in CloudShell.

## Turned off on the server, on purpose

- **Whole-video preparation** (`prepare: false`): it downloads YouTube audio, which YouTube often blocks from
  cloud servers. The live path (the extension sends the tab's audio) is unaffected.
- **Retrieved ASLLRP examples** (`retrieval.k: 0`): the ASLLRP licence does not allow copying its text to a
  hosted server. A self-written example pool can replace it later.

## Removing it

EC2 console: terminate `gensl-server` and release its Elastic IP. S3: empty and delete the bucket.
IAM: delete role and instance profile `gensl-server`, role `gensl-github` and the GitHub identity provider. Systems Manager: delete the `/gensl/*` parameters.
Switching on by itself: Lambda, delete the function `gensl-wake`; CloudWatch, delete the log group `/aws/lambda/gensl-wake`.
No-admin version: terminate the server, release its Elastic IP, delete key pair and security group `gensl-server`.
