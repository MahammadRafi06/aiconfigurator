import importlib.util
from pathlib import Path

import yaml


def _load_tool_module():
    repo_root = Path(__file__).resolve().parents[2]
    tool_path = repo_root / "tools" / "generate_k8s_deploy_from_config.py"
    spec = importlib.util.spec_from_file_location("generate_k8s_deploy_from_config", tool_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_config_args_overwrite_generated_args():
    mod = _load_tool_module()

    merged = mod._merge_cli_args(
        ["--foo", "old", "--max-gpu-budget", "-1", "--foo", "older"],
        ["--foo", "new"],
    )

    assert merged == ["--max-gpu-budget", "-1", "--foo", "new"]


def test_frontend_args_add_default_command_and_overwrite_existing_args():
    mod = _load_tool_module()
    manifest = """
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test
spec:
  services:
    Frontend:
      componentType: frontend
      extraPodSpec:
        mainContainer:
          image: test-image
          args:
            - --router-mode
            - round-robin
            - --http-port
            - "8000"
"""

    patched = mod._apply_frontend_config(
        manifest,
        "sglang",
        {"frontend": {"args": ["--router-mode", "kv"]}},
    )
    container = yaml.safe_load(patched)["spec"]["services"]["Frontend"]["extraPodSpec"]["mainContainer"]

    assert container["command"] == ["python3", "-m", "dynamo.frontend"]
    assert container["args"] == ["--http-port", "8000", "--router-mode", "kv"]


def test_sglang_shell_args_are_rebuilt_without_duplicates():
    mod = _load_tool_module()
    manifest = """
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: test
spec:
  services:
    SGLangPrefillWorker:
      componentType: worker
      subComponentType: prefill
      extraPodSpec:
        mainContainer:
          image: test-image
          command: ["/bin/bash", "-c"]
          args:
            - |
              set -euo pipefail
              args=(
                --model-path old-model
                --host old-host
              )
              args+=(--disaggregation-mode old-mode)
              exec python3 -m dynamo.sglang "${args[@]}"
"""

    patched = mod._apply_extra_engine_args(
        manifest,
        "sglang",
        {
            "sglang": {
                "prefill": [
                    "--model-path",
                    "new-model",
                    "--host",
                    "0.0.0.0",
                    "--disaggregation-mode",
                    "prefill",
                ]
            }
        },
    )
    script = yaml.safe_load(patched)["spec"]["services"]["SGLangPrefillWorker"]["extraPodSpec"]["mainContainer"][
        "args"
    ][0]

    assert script.count("--model-path") == 1
    assert script.count("--host") == 1
    assert script.count("--disaggregation-mode") == 1
    assert "new-model" in script
    assert "0.0.0.0" in script
    assert "prefill" in script
    assert "old-model" not in script
    assert "old-host" not in script
    assert "old-mode" not in script
