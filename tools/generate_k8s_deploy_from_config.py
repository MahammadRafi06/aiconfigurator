#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate k8s_deploy.yaml from a saved generator_config.yaml."""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if REPO_SRC.exists():
    sys.path.insert(0, str(REPO_SRC))

from aiconfigurator.generator.api import generate_backend_artifacts
from aiconfigurator.generator.utils import resolve_backend_version_for_dynamo

BACKENDS = {"trtllm", "vllm", "sglang"}
ROLES = {"prefill", "decode", "agg"}
SECTION_KEYS = BACKENDS | ROLES | {"all", "default", "engines", "frontend", "components"}
FRONTEND_CONFIG_KEYS = {"command", "args", "extra_args", "append_args"}
DEFAULT_FRONTEND_COMMAND = ["python3", "-m", "dynamo.frontend"]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return payload


def _infer_backend(config: dict[str, Any], config_path: Path) -> str | None:
    image = str((config.get("K8sConfig") or {}).get("k8s_image") or "").lower()
    if "vllm" in image:
        return "vllm"
    if "sglang" in image:
        return "sglang"
    if "trtllm" in image or "tensorrtllm" in image:
        return "trtllm"

    for part in reversed(config_path.parts):
        if part.lower() in BACKENDS:
            return part.lower()
    return None


def _infer_dynamo_version(config: dict[str, Any]) -> str | None:
    image = str((config.get("K8sConfig") or {}).get("k8s_image") or "")
    match = re.search(r":([^/:@]+)(?:@.*)?$", image)
    return match.group(1) if match else None


def _resolve_backend_version(
    *,
    backend: str,
    backend_version: str | None,
    dynamo_version: str | None,
) -> str | None:
    if backend_version:
        return backend_version
    if not dynamo_version:
        return None
    try:
        return resolve_backend_version_for_dynamo(dynamo_version, backend)
    except Exception as exc:
        print(
            f"Warning: could not resolve backend version for Dynamo {dynamo_version}: {exc}",
            file=sys.stderr,
        )
        return None


def _as_cli_args(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return shlex.split(value)
    if isinstance(value, (int, float, bool)):
        return [str(value).lower() if isinstance(value, bool) else str(value)]
    if isinstance(value, list):
        args: list[str] = []
        for item in value:
            args.extend(_as_cli_args(item))
        return args
    if isinstance(value, dict):
        args = []
        for key, val in value.items():
            flag = str(key)
            args.append(flag)
            if val is None or val is True:
                continue
            if isinstance(val, list):
                args.extend(_as_cli_args(val))
            elif isinstance(val, bool):
                args.append(str(val).lower())
            else:
                args.append(str(val))
        return args
    raise TypeError(f"Unsupported extra arg value: {value!r}")


def _section_args(section: Any, role: str) -> list[str]:
    if section is None:
        return []
    if isinstance(section, dict) and any(key in section for key in ("all", "default", *ROLES)):
        args = []
        args.extend(_as_cli_args(section.get("all")))
        args.extend(_as_cli_args(section.get("default")))
        args.extend(_as_cli_args(section.get(role)))
        return args
    return _as_cli_args(section)


def _extra_args_for_role(extra_config: dict[str, Any] | None, backend: str, role: str) -> list[str]:
    if not extra_config:
        return []
    root = extra_config.get("engines", extra_config)
    if not isinstance(root, dict):
        return _as_cli_args(root)
    if not any(key in SECTION_KEYS for key in root):
        return _as_cli_args(root)

    args = []
    args.extend(_as_cli_args(root.get("all")))
    args.extend(_as_cli_args(root.get("default")))
    args.extend(_as_cli_args(root.get(role)))
    args.extend(_section_args(root.get(backend), role))
    return args


def _infer_role(service_name: str, service: dict[str, Any]) -> str:
    role = str(service.get("subComponentType") or "").strip().lower()
    if role in ROLES:
        return role
    lowered = service_name.lower()
    if "prefill" in lowered:
        return "prefill"
    if "decode" in lowered:
        return "decode"
    return "agg"


def _worker_targets(k8s_deploy: str) -> list[tuple[str, str]]:
    targets: list[tuple[str, str]] = []
    for doc in yaml.safe_load_all(k8s_deploy):
        if not isinstance(doc, dict) or doc.get("kind") != "DynamoGraphDeployment":
            continue
        services = ((doc.get("spec") or {}).get("services") or {})
        if not isinstance(services, dict):
            continue
        for service_name, service in services.items():
            if not isinstance(service, dict):
                continue
            is_worker = service.get("componentType") == "worker" or "worker" in str(service_name).lower()
            if is_worker:
                targets.append((str(service_name), _infer_role(str(service_name), service)))
    return targets


def _find_service_section(lines: list[str], service_name: str) -> tuple[int, int] | None:
    service_re = re.compile(rf"^    {re.escape(service_name)}:\s*$")
    next_service_re = re.compile(r"^    \S.*:\s*$")
    start = None
    for idx, line in enumerate(lines):
        if service_re.match(line):
            start = idx
            break
    if start is None:
        return None
    end = len(lines)
    for idx in range(start + 1, len(lines)):
        if next_service_re.match(lines[idx]) or lines[idx].startswith("---"):
            end = idx
            break
    return start, end


def _leading_spaces(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _is_number_token(token: str) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _is_flag(token: str) -> bool:
    return token.startswith("-") and not _is_number_token(token)


def _flag_key(token: str) -> str:
    return token.split("=", 1)[0]


def _arg_groups(args: list[str]) -> list[tuple[str | None, list[str]]]:
    groups: list[tuple[str | None, list[str]]] = []

    idx = 0
    while idx < len(args):
        token = str(args[idx])
        if _is_flag(token):
            flag = _flag_key(token)
            group = [token]
            idx += 1
            while idx < len(args) and not _is_flag(str(args[idx])):
                group.append(str(args[idx]))
                idx += 1
            groups.append((flag, group))
            continue

        groups.append((None, [token]))
        idx += 1

    return groups


def _merge_cli_args(existing_args: list[str], extra_args: list[str]) -> list[str]:
    """Merge CLI tokens so config-provided flags overwrite generated flags."""
    existing_groups = _arg_groups([str(arg) for arg in existing_args])
    extra_groups = _arg_groups([str(arg) for arg in extra_args])
    extra_flags = {key for key, _group in extra_groups if key is not None}

    last_existing_flag_idx = {
        key: idx for idx, (key, _group) in enumerate(existing_groups) if key is not None and key not in extra_flags
    }
    seen_positionals: set[str] = set()
    merged_groups: list[tuple[str | None, list[str]]] = []

    for idx, (key, group) in enumerate(existing_groups):
        if key is not None:
            if key in extra_flags or last_existing_flag_idx.get(key) != idx:
                continue
            merged_groups.append((key, group))
            seen_positionals.update(group)
            continue

        token = group[0]
        if token not in seen_positionals:
            merged_groups.append((key, group))
            seen_positionals.add(token)

    for key, group in extra_groups:
        if key is not None:
            merged_groups = [(existing_key, existing_group) for existing_key, existing_group in merged_groups if existing_key != key]
            merged_groups.append((key, group))
            seen_positionals.update(group)
            continue

        token = group[0]
        if token not in seen_positionals:
            merged_groups.append((key, group))
            seen_positionals.add(token)

    return [token for _key, group in merged_groups for token in group]


def _parse_yaml_list_scalar(line: str) -> str | None:
    stripped = line.strip()
    if not stripped.startswith("- "):
        return None
    try:
        value = yaml.safe_load(stripped[2:])
    except Exception:
        value = stripped[2:].strip()
    return str(value)


def _extract_yaml_args(lines: list[str], start: int, end: int) -> list[str]:
    existing = _field_range(lines, start, end, "args")
    if existing is None:
        return []

    args_idx, args_end = existing
    args_indent = _leading_spaces(lines[args_idx])
    tokens: list[str] = []
    for idx in range(args_idx + 1, args_end):
        line = lines[idx]
        if not line.strip() or _leading_spaces(line) <= args_indent:
            continue
        if line.strip() == "- |":
            return tokens
        value = _parse_yaml_list_scalar(line)
        if value is not None:
            tokens.append(value)
    return tokens


def _extract_shell_args(lines: list[str], start: int, end: int) -> list[str]:
    tokens: list[str] = []
    in_array = False
    for idx in range(start, end):
        stripped = lines[idx].strip()
        if stripped == "args=(":
            in_array = True
            continue
        if in_array:
            if stripped == ")":
                in_array = False
                continue
            try:
                tokens.extend(shlex.split(stripped))
            except ValueError:
                continue
            continue

        match = re.search(r"args\+=\((.*)\)", stripped)
        if match:
            try:
                tokens.extend(shlex.split(match.group(1)))
            except ValueError:
                continue
    return tokens


def _extract_existing_args(lines: list[str], start: int, end: int) -> list[str]:
    return _extract_yaml_args(lines, start, end) + _extract_shell_args(lines, start, end)


def _shell_arg_array_lines(args: list[str], indent: str) -> list[str]:
    rendered = [f"{indent}args=(\n"]
    rendered.extend(f"{indent}  {shlex.quote(str(arg))}\n" for arg in args)
    rendered.append(f"{indent})\n")
    return rendered


def _replace_shell_args(lines: list[str], start: int, end: int, merged_args: list[str]) -> bool:
    array_start = None
    for idx in range(start, end):
        if lines[idx].strip() == "args=(":
            array_start = idx
            break
    if array_start is None:
        return False

    exec_idx = None
    for idx in range(array_start + 1, end):
        stripped = lines[idx].strip()
        if stripped.startswith("exec ") and '"${args[@]}"' in stripped:
            exec_idx = idx
            break
    if exec_idx is None:
        return False

    indent = lines[array_start][: _leading_spaces(lines[array_start])]
    lines[array_start:exec_idx] = _shell_arg_array_lines(merged_args, indent)
    return True


def _inject_args_into_service(lines: list[str], start: int, end: int, args: list[str]) -> bool:
    if not args:
        return True

    merged_args = _merge_cli_args(_extract_existing_args(lines, start, end), args)

    # Shell-based templates use a bash array. Rebuild the array so overwritten
    # flags are removed instead of relying on duplicate CLI behavior.
    if _replace_shell_args(lines, start, end, merged_args):
        return True

    # vLLM-style templates expose container args as a normal YAML list.
    for idx in range(start, end):
        if lines[idx].strip() != "args:":
            continue
        args_indent = _leading_spaces(lines[idx])
        next_idx = idx + 1
        while next_idx < end and not lines[next_idx].strip():
            next_idx += 1
        if next_idx < end and lines[next_idx].strip() == "- |":
            return False

        insert_idx = idx + 1
        while insert_idx < end:
            line = lines[insert_idx]
            if line.strip() and _leading_spaces(line) <= args_indent:
                break
            insert_idx += 1
        indent = " " * args_indent
        lines[idx:insert_idx] = _yaml_list_field("args", merged_args, indent)
        return True

    container = _find_main_container_section(lines, start, end)
    if container is None:
        return False
    _set_container_list_field(lines, container[0], container[1], "args", merged_args)
    return True


def _apply_extra_engine_args(k8s_deploy: str, backend: str, extra_config: dict[str, Any] | None) -> str:
    if not extra_config:
        return k8s_deploy

    lines = k8s_deploy.splitlines(keepends=True)
    for service_name, role in reversed(_worker_targets(k8s_deploy)):
        args = _extra_args_for_role(extra_config, backend, role)
        if not args:
            continue
        section = _find_service_section(lines, service_name)
        if section is None:
            print(f"Warning: could not find service {service_name} to add extra args.", file=sys.stderr)
            continue
        if not _inject_args_into_service(lines, section[0], section[1], args):
            print(f"Warning: could not add extra args to service {service_name}.", file=sys.stderr)

    return "".join(lines)


def _normalize_frontend_config(section: Any) -> dict[str, Any]:
    if section is None:
        return {}
    if isinstance(section, dict):
        if any(key in FRONTEND_CONFIG_KEYS for key in section):
            return {key: val for key, val in section.items() if key in FRONTEND_CONFIG_KEYS}
        if "image" in section or "command" in section:
            return {}
    return {"extra_args": section}


def _merge_frontend_config(*sections: Any) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for section in sections:
        cfg = _normalize_frontend_config(section)
        for key, value in cfg.items():
            if value is not None:
                merged[key] = value
    return merged


def _frontend_config(extra_config: dict[str, Any] | None, backend: str) -> dict[str, Any]:
    if not extra_config:
        return {}

    common_frontend = extra_config.get("frontend")
    backend_frontend = None
    if isinstance(common_frontend, dict):
        backend_frontend = common_frontend.get(backend)
        common_frontend = {key: val for key, val in common_frontend.items() if key in FRONTEND_CONFIG_KEYS}

    backend_section = extra_config.get(backend)
    if isinstance(backend_section, dict) and backend_section.get("frontend") is not None:
        backend_frontend = backend_section.get("frontend")

    components = extra_config.get("components")
    component_frontend = components.get("frontend") if isinstance(components, dict) else None

    return _merge_frontend_config(common_frontend, component_frontend, backend_frontend)


def _find_main_container_section(lines: list[str], start: int, end: int) -> tuple[int, int] | None:
    for idx in range(start, end):
        if lines[idx].strip() != "mainContainer:":
            continue
        container_indent = _leading_spaces(lines[idx])
        container_end = end
        for next_idx in range(idx + 1, end):
            if lines[next_idx].strip() and _leading_spaces(lines[next_idx]) <= container_indent:
                container_end = next_idx
                break
        return idx, container_end
    return None


def _field_range(lines: list[str], start: int, end: int, field: str) -> tuple[int, int] | None:
    pattern = re.compile(rf"^\s*{re.escape(field)}:\s*")
    for idx in range(start, end):
        if not pattern.match(lines[idx]):
            continue
        field_indent = _leading_spaces(lines[idx])
        field_end = idx + 1
        while field_end < end:
            line = lines[field_end]
            if line.strip() and _leading_spaces(line) <= field_indent:
                break
            field_end += 1
        return idx, field_end
    return None


def _yaml_list_field(field: str, values: list[str], indent: str) -> list[str]:
    lines = [f"{indent}{field}:\n"]
    lines.extend(f"{indent}  - {json.dumps(str(value))}\n" for value in values)
    return lines


def _insert_after_fields(lines: list[str], start: int, end: int, fields: tuple[str, ...]) -> int:
    insert_idx = start + 1
    for field in fields:
        field_match = _field_range(lines, start, end, field)
        if field_match is not None:
            insert_idx = max(insert_idx, field_match[1])
    return insert_idx


def _set_container_image(lines: list[str], start: int, end: int, image: str) -> None:
    field = _field_range(lines, start, end, "image")
    image_line = f"          image: {image}\n"
    if field is not None:
        lines[field[0] : field[1]] = [image_line]
        return
    lines.insert(start + 1, image_line)


def _set_container_list_field(lines: list[str], start: int, end: int, field: str, values: list[str]) -> None:
    rendered = _yaml_list_field(field, values, "          ")
    existing = _field_range(lines, start, end, field)
    if existing is not None:
        lines[existing[0] : existing[1]] = rendered
        return
    if field == "command":
        insert_idx = _insert_after_fields(lines, start, end, ("image", "workingDir", "imagePullPolicy"))
    elif field == "args":
        insert_idx = _insert_after_fields(lines, start, end, ("image", "workingDir", "imagePullPolicy", "command"))
    else:
        insert_idx = start + 1
    lines[insert_idx:insert_idx] = rendered


def _add_container_list_field_if_missing(lines: list[str], start: int, end: int, field: str, values: list[str]) -> bool:
    if not values or _field_range(lines, start, end, field) is not None:
        return False
    _set_container_list_field(lines, start, end, field, values)
    return True


def _append_container_args(lines: list[str], start: int, end: int, args: list[str]) -> bool:
    if not args:
        return True
    merged_args = _merge_cli_args(_extract_existing_args(lines, start, end), args)
    existing = _field_range(lines, start, end, "args")
    if existing is None:
        _set_container_list_field(lines, start, end, "args", merged_args)
        return True

    args_idx = existing[0]
    args_indent = _leading_spaces(lines[args_idx])
    next_idx = args_idx + 1
    while next_idx < existing[1] and not lines[next_idx].strip():
        next_idx += 1
    if next_idx < existing[1] and lines[next_idx].strip() == "- |":
        return False

    indent = " " * args_indent
    lines[existing[0] : existing[1]] = _yaml_list_field("args", merged_args, indent)
    return True


def _apply_frontend_config(k8s_deploy: str, backend: str, extra_config: dict[str, Any] | None) -> str:
    cfg = _frontend_config(extra_config, backend)
    if not cfg:
        return k8s_deploy

    lines = k8s_deploy.splitlines(keepends=True)
    section = _find_service_section(lines, "Frontend")
    if section is None:
        print("Warning: could not find Frontend service to patch.", file=sys.stderr)
        return k8s_deploy
    container = _find_main_container_section(lines, section[0], section[1])
    if container is None:
        print("Warning: could not find Frontend mainContainer to patch.", file=sys.stderr)
        return k8s_deploy

    extra_args = _as_cli_args(cfg.get("args"))
    extra_args.extend(_as_cli_args(cfg.get("extra_args")))
    extra_args.extend(_as_cli_args(cfg.get("append_args")))

    start, end = container
    command = _as_cli_args(cfg.get("command")) if cfg.get("command") is not None else []
    if not command and extra_args:
        command = DEFAULT_FRONTEND_COMMAND
    if command:
        _add_container_list_field_if_missing(lines, start, end, "command", command)

    section = _find_service_section(lines, "Frontend")
    container = _find_main_container_section(lines, section[0], section[1]) if section else None
    if container is None:
        return "".join(lines)
    start, end = container

    if not _append_container_args(lines, start, end, extra_args):
        print("Warning: could not merge extra args into Frontend literal args block.", file=sys.stderr)

    return "".join(lines)


def _write_k8s_yaml(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = content.splitlines(keepends=True)
    cleaned = [line for line in lines if line not in {"\n", "\r\n"}]
    path.write_text("".join(cleaned), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render k8s_deploy.yaml from a saved aiconfigurator generator_config.yaml.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Extra config example:
  frontend:
    command:
      - python3
      - -m
      - dynamo.frontend
    args:
      - --http-port
      - 8000
    extra_args:
      --router-mode: kv

  vllm:
    all:
      - --trust-remote-code
    prefill:
      --gpu-memory-utilization: 0.91
    decode:
      - --max-model-len
      - 8192

  sglang:
    decode:
      - --log-requests
""",
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to generator_config.yaml.",
    )
    parser.add_argument(
        "--backend",
        choices=sorted(BACKENDS),
        help="Backend to render. If omitted, inferred from K8sConfig.k8s_image or the path.",
    )
    parser.add_argument(
        "--backend-version",
        help="Backend template version, e.g. 0.19.0 for vLLM. Overrides --dynamo-version inference.",
    )
    parser.add_argument(
        "--dynamo-version",
        help="Dynamo image/generator version used to look up backend template version.",
    )
    parser.add_argument(
        "--deployment-target",
        choices=["dynamo-j2", "dynamo-python"],
        default="dynamo-j2",
        help="Generation path. Use dynamo-j2 for local Jinja templates, dynamo-python for Dynamo config modifiers.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        help="Destination file. Defaults to k8s_deploy.yaml next to the input config.",
    )
    parser.add_argument(
        "--extra-engine-args-config",
        "--extra-config",
        dest="extra_engine_args_config",
        type=Path,
        help=(
            "Optional YAML file with extra frontend and worker engine args. "
            "Config-provided flags overwrite generated flags. "
            "Worker args support all/default/prefill/decode/agg sections."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    config = _load_yaml(config_path)

    backend = args.backend or _infer_backend(config, config_path)
    if backend is None:
        print(
            "Could not infer backend. Pass --backend vllm, --backend sglang, or --backend trtllm.",
            file=sys.stderr,
        )
        return 2

    dynamo_version = args.dynamo_version or _infer_dynamo_version(config)
    backend_version = _resolve_backend_version(
        backend=backend,
        backend_version=args.backend_version,
        dynamo_version=dynamo_version,
    )

    artifacts = generate_backend_artifacts(
        params=config,
        backend=backend,
        backend_version=backend_version,
        deployment_target=args.deployment_target,
    )

    k8s_deploy = artifacts.get("k8s_deploy.yaml")
    if not k8s_deploy:
        print("Generator did not return k8s_deploy.yaml.", file=sys.stderr)
        return 1

    extra_args_config = _load_yaml(args.extra_engine_args_config) if args.extra_engine_args_config else None
    k8s_deploy = _apply_extra_engine_args(k8s_deploy, backend, extra_args_config)
    k8s_deploy = _apply_frontend_config(k8s_deploy, backend, extra_args_config)

    output_file = (args.output_file or config_path.with_name("k8s_deploy.yaml")).resolve()
    _write_k8s_yaml(output_file, k8s_deploy)

    print(f"Wrote {output_file}")
    print(f"backend={backend}")
    if backend_version:
        print(f"backend_version={backend_version}")
    if dynamo_version:
        print(f"dynamo_version={dynamo_version}")
    print(f"deployment_target={args.deployment_target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
