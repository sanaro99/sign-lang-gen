"""The Lambda function that switches the hosted server on (deploy/aws/wake/index.py)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "deploy" / "aws" / "wake" / "index.py"


class Ec2:
    def __init__(self, *states, error=None):
        self.states, self.error, self.started = states, error, []

    def describe_instances(self, Filters):
        assert {"Name": "tag:Name", "Values": ["gensl-server"]} in Filters
        return {"Reservations": [{"Instances": [{"InstanceId": f"i-{n}", "State": {"Name": s}}]} for n, s in enumerate(self.states)]}

    def start_instances(self, InstanceIds):
        if self.error:
            raise self.error
        self.started += InstanceIds
        return {"StartingInstances": [{"CurrentState": {"Name": "pending"}}]}


@pytest.fixture
def wake(monkeypatch):
    spec = importlib.util.spec_from_file_location("gensl_wake", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("TOKEN_SHA256", hashlib.sha256(b"secret").hexdigest())

    def call(client, token="secret", method="POST"):
        module._ec2 = client
        r = module.handler({"headers": {"x-slg-token": token} if token else {}, "requestContext": {"http": {"method": method}}})
        return r["statusCode"], json.loads(r["body"])
    return call


def test_starts_a_stopped_server(wake):
    ec2 = Ec2("stopped")
    assert wake(ec2) == (200, {"state": "pending"}) and ec2.started == ["i-0"]


@pytest.mark.parametrize("state", ["running", "pending", "stopping"])
def test_leaves_a_server_alone_that_cannot_or_need_not_start(wake, state):
    ec2 = Ec2(state)
    assert wake(ec2) == (200, {"state": state}) and ec2.started == []


def test_refuses_callers_without_the_token(wake, monkeypatch):
    ec2 = Ec2("stopped")
    assert wake(ec2, token="wrong")[0] == 401 and wake(ec2, token=None)[0] == 401
    assert wake(ec2, method="GET")[0] == 405
    monkeypatch.delenv("TOKEN_SHA256")
    assert wake(ec2, token=None)[0] == 401      # a function without a hash lets nobody in
    assert ec2.started == []


def test_never_guesses_and_never_leaks_the_reason(wake):
    assert wake(Ec2())[0] == 404 and wake(Ec2("stopped", "stopped"))[0] == 404
    assert wake(Ec2("stopped", error=RuntimeError("arn:aws:secret-detail"))) == (502, {"error": "wake_failed"})
