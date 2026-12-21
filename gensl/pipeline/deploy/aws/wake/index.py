"""AWS Lambda "gensl-wake": switches the GenSL server on when a viewer opens the extension and it is off.

POST with the extension's shared token in X-SLG-Token. Answers {"state": ...}: the server's EC2 state after the
call ("pending" once it has been started, "running", or "stopping": ask again, it can only start once stopped).
It gets no audio, text or video, and it can do nothing but start the one instance tagged Name=gensl-server.
Only a hash of the token is stored here (TOKEN_SHA256), never the token. Created by create-wake.sh.
"""
import hashlib
import hmac
import json
import os

NAME = "gensl-server"
_ec2 = None


def ec2():
    global _ec2
    if _ec2 is None:
        import boto3          # part of the Lambda runtime; not needed by the tests
        _ec2 = boto3.client("ec2")
    return _ec2


def reply(status, **body):
    return {"statusCode": status, "headers": {"Content-Type": "application/json", "Cache-Control": "no-store"},
            "body": json.dumps(body)}


def allowed(event):
    want = os.environ.get("TOKEN_SHA256", "")
    got = (event.get("headers") or {}).get("x-slg-token", "")      # function URLs send header names in lower case
    return bool(want) and hmac.compare_digest(hashlib.sha256(got.encode()).hexdigest(), want)


def find(client):
    r = client.describe_instances(Filters=[
        {"Name": "tag:Name", "Values": [NAME]},
        {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "stopped"]}])
    found = [i for group in r["Reservations"] for i in group["Instances"]]
    return found[0] if len(found) == 1 else None      # never guess between two


def handler(event, _context=None):
    if ((event.get("requestContext") or {}).get("http") or {}).get("method") != "POST":
        return reply(405, error="method_not_allowed")
    if not allowed(event):
        return reply(401, error="unauthorized")
    try:
        server = find(ec2())
        if server is None:
            return reply(404, error="no_server")
        state = server["State"]["Name"]
        if state == "stopped":
            started = ec2().start_instances(InstanceIds=[server["InstanceId"]])
            state = started["StartingInstances"][0]["CurrentState"]["Name"]
            print(f"started {server['InstanceId']}")
        return reply(200, state=state)
    except Exception as e:      # the reason goes to the function's log, not to the caller
        print(f"wake failed: {type(e).__name__}: {e}")
        return reply(502, error="wake_failed")
