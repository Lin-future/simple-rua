"""Concurrent SGLang weight hot-sync client + TITO proxy policy-version bump.

Usage: ``python -m simple_rua.rl.rollout.sglang_sync --backends ... --model-path ... --weight-version ...``

The SGLang admin key is read from ``--admin-api-key`` / the ``admin_api_key`` argument, else from the
environment variable ``SIMPLE_RUA_SGLANG_ADMIN_KEY`` (no built-in default; the servers must be started
with the same ``--admin-api-key``).

Zero-drain retract hot-sync:
  - In `retract` mode (default), for each backend concurrently:
      1. POST <backend>/pause_generation {"mode": "retract"}
      2. Optional (--fp8-weight-update-session): POST <backend>/begin_weight_update {"selector": "all"}
      3. POST <backend>/update_weights_from_disk
           Header: Authorization: Bearer <admin_api_key>
           Body:   {"model_path": ..., "flush_cache": true, "weight_version": ...}
      4. Optional (--fp8-weight-update-session): POST <backend>/end_weight_update {} (in try..finally)
      5. POST <backend>/continue_generation {"torch_empty_cache": true} (ALWAYS in try..finally!)
  - In `drain` mode: skips pause/continue and calls update_weights_from_disk directly (with optional FP8 session).
  - Verifies EVERY backend returns HTTP 200 and JSON {"success": true}.
  - Updates proxy policy version via POST <proxy_url>/_tito/set_policy_version
      Body:   {"policy_version": <int>}
  - Returns structured timing and per-backend status dict.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Sequence

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore

ADMIN_KEY_ENV = "SIMPLE_RUA_SGLANG_ADMIN_KEY"
DEFAULT_PROXY_URL = "http://127.0.0.1:18970"


def resolve_admin_api_key(admin_api_key: str | None = None) -> str:
    """Return ``admin_api_key`` if given, else ``$SIMPLE_RUA_SGLANG_ADMIN_KEY``; raise if both are empty."""
    import os

    key = str(admin_api_key or "").strip() or str(os.environ.get(ADMIN_KEY_ENV, "") or "").strip()
    if not key:
        raise ValueError(
            f"No SGLang admin API key: pass admin_api_key / --admin-api-key or set ${ADMIN_KEY_ENV} "
            "(the same key the SGLang servers were started with)"
        )
    return key


def _parse_policy_version(weight_version: str | int, policy_version: int | None = None) -> tuple[str, int]:
    """Normalize (weight_version_str, policy_version_int)."""
    if isinstance(weight_version, int) and not isinstance(weight_version, bool):
        w_str = f"step_{weight_version}"
        p_ver = int(weight_version) if policy_version is None else int(policy_version)
        return w_str, p_ver
    w_str = str(weight_version).strip()
    if policy_version is not None:
        return w_str, int(policy_version)
    m = re.search(r"(\d+)\s*$", w_str)
    if not m:
        raise ValueError(
            f"Cannot infer integer policy_version from weight_version={weight_version!r}; pass policy_version explicitly"
        )
    return w_str, int(m.group(1))


def _post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
) -> tuple[int, dict[str, Any] | None, str]:
    """POST JSON bypassing environment proxies (trust_env=False)."""
    if httpx is not None:
        with httpx.Client(trust_env=False, timeout=timeout_s) as client:
            resp = client.post(url, json=payload, headers=headers)
            text = resp.text
            parsed: dict[str, Any] | None = None
            try:
                obj = resp.json()
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                parsed = None
            return int(resp.status_code), parsed, text

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            status = int(resp.status)
            text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        text = exc.read().decode("utf-8", errors="replace")
    parsed = None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            parsed = obj
    except Exception:
        parsed = None
    return status, parsed, text


def _get_json(
    url: str,
    timeout_s: float,
) -> tuple[int, dict[str, Any] | None, str]:
    """GET JSON bypassing environment proxies (trust_env=False)."""
    if httpx is not None:
        with httpx.Client(trust_env=False, timeout=timeout_s) as client:
            resp = client.get(url)
            text = resp.text
            parsed: dict[str, Any] | None = None
            try:
                obj = resp.json()
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                parsed = None
            return int(resp.status_code), parsed, text

    req = urllib.request.Request(url, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout_s) as resp:
            status = int(resp.status)
            text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        text = exc.read().decode("utf-8", errors="replace")
    parsed = None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            parsed = obj
    except Exception:
        parsed = None
    return status, parsed, text


def verify_backend_weight_version(
    backend_url: str,
    expected_weight_version: str,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Check /get_model_info `weight_version` (NOT served_model_name, which SGLang overwrites with model_path)."""
    url = f"{backend_url.rstrip('/')}/get_model_info"
    try:
        status, parsed, text = _get_json(url, timeout_s=timeout_s)
        actual = parsed.get("weight_version") if isinstance(parsed, dict) else None
        ok = status == 200 and str(actual) == str(expected_weight_version)
        return {"ok": ok, "status_code": status, "weight_version": actual, "expected": str(expected_weight_version)}
    except Exception as exc:
        return {"ok": False, "status_code": 0, "weight_version": None, "error": f"{type(exc).__name__}: {exc}"}


def _sync_one_backend_once(
    backend_url: str,
    *,
    model_path: str,
    weight_version: str,
    admin_api_key: str,
    flush_cache: bool,
    timeout_s: float,
    verify_version: bool = False,
    sync_mode: str = "retract",
    fp8_weight_update_session: bool = False,
) -> dict[str, Any]:
    base_url = backend_url.rstrip("/")
    headers = {
        "Authorization": f"Bearer {admin_api_key}",
        "Content-Type": "application/json",
    }
    update_payload = {
        "model_path": str(model_path),
        "flush_cache": bool(flush_cache),
        "weight_version": str(weight_version),
    }

    t0 = time.monotonic()
    phase_timings: dict[str, float] = {}
    errors: list[str] = []
    paused = False
    pause_ambiguous = False
    session_opened = False
    continued = False
    update_status = 0
    update_success = False
    update_message = ""
    num_paused_requests = None
    ver_info = None

    try:
        # 1. Retract mode: pause generation with mode="retract" (evicts running batch back to waiting queue)
        if sync_mode == "retract":
            t_p0 = time.monotonic()
            try:
                p_status, p_parsed, p_text = _post_json(
                    f"{base_url}/pause_generation",
                    {"mode": "retract"},
                    headers,
                    timeout_s=min(30.0, timeout_s),
                )
            except Exception as exc:
                phase_timings["pause_s"] = round(time.monotonic() - t_p0, 4)
                pause_ambiguous = True
                errors.append(f"pause_generation error: {type(exc).__name__}: {exc}")
                raise
            phase_timings["pause_s"] = round(time.monotonic() - t_p0, 4)
            p_ok = bool(
                p_status == 200
                and (
                    p_parsed is None
                    or (p_parsed.get("success", True) is not False and p_parsed.get("status", "ok") != "error")
                )
            )
            if not p_ok:
                update_status = p_status
                err_msg = (p_parsed.get("message") if isinstance(p_parsed, dict) else None) or p_text[:300]
                errors.append(f"pause_generation failed (HTTP {p_status}): {err_msg}")
                return {
                    "backend": base_url,
                    "ok": False,
                    "sync_mode": sync_mode,
                    "fp8_weight_update_session": bool(fp8_weight_update_session),
                    "status_code": p_status,
                    "success": False,
                    "message": "; ".join(errors),
                    "num_paused_requests": None,
                    "paused": False,
                    "continued": False,
                    "phase_timings": phase_timings,
                    "weight_version_check": None,
                    "latency_s": round(time.monotonic() - t0, 4),
                }
            paused = True

        # 2. Optional FP8 weight-update session + update_weights_from_disk
        try:
            if fp8_weight_update_session:
                t_b0 = time.monotonic()
                b_status, b_parsed, b_text = _post_json(
                    f"{base_url}/begin_weight_update",
                    {"selector": "all"},
                    headers,
                    timeout_s=min(60.0, timeout_s),
                )
                phase_timings["begin_session_s"] = round(time.monotonic() - t_b0, 4)
                b_ok = bool(b_status == 200 and isinstance(b_parsed, dict) and b_parsed.get("success") is True)
                if not b_ok:
                    update_status = b_status
                    err_msg = (b_parsed.get("message") if isinstance(b_parsed, dict) else None) or b_text[:300]
                    errors.append(f"begin_weight_update failed (HTTP {b_status}): {err_msg}")
                    raise RuntimeError(errors[-1])
                session_opened = True

            t_u0 = time.monotonic()
            u_status, u_parsed, u_text = _post_json(
                f"{base_url}/update_weights_from_disk",
                update_payload,
                headers,
                timeout_s=timeout_s,
            )
            phase_timings["update_s"] = round(time.monotonic() - t_u0, 4)
            update_status = u_status
            update_success = bool(u_status == 200 and isinstance(u_parsed, dict) and u_parsed.get("success") is True)
            update_message = (u_parsed.get("message") if isinstance(u_parsed, dict) else None) or (
                "" if update_success else u_text[:400]
            )
            num_paused_requests = u_parsed.get("num_paused_requests") if isinstance(u_parsed, dict) else None
            if not update_success:
                errors.append(f"update_weights_from_disk failed (HTTP {u_status}): {update_message}")
        finally:
            if session_opened:
                t_e0 = time.monotonic()
                try:
                    e_status, e_parsed, e_text = _post_json(
                        f"{base_url}/end_weight_update",
                        {},
                        headers,
                        timeout_s=min(60.0, timeout_s),
                    )
                    phase_timings["end_session_s"] = round(time.monotonic() - t_e0, 4)
                    e_ok = bool(e_status == 200 and isinstance(e_parsed, dict) and e_parsed.get("success") is True)
                    if not e_ok:
                        err_msg = (e_parsed.get("message") if isinstance(e_parsed, dict) else None) or e_text[:300]
                        errors.append(f"end_weight_update failed (HTTP {e_status}): {err_msg}")
                except Exception as exc:
                    phase_timings["end_session_s"] = round(time.monotonic() - t_e0, 4)
                    errors.append(f"end_weight_update error: {type(exc).__name__}: {exc}")
    except Exception as exc:
        if not errors:
            errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        # 3. Retract mode: ALWAYS continue generation so a backend is NEVER left paused!
        if sync_mode == "retract" and (paused or pause_ambiguous):
            t_c0 = time.monotonic()
            try:
                c_status, c_parsed, c_text = _post_json(
                    f"{base_url}/continue_generation",
                    {"torch_empty_cache": True},
                    headers,
                    timeout_s=min(30.0, timeout_s),
                )
                phase_timings["continue_s"] = round(time.monotonic() - t_c0, 4)
                c_ok = bool(
                    c_status == 200
                    and (
                        c_parsed is None
                        or (c_parsed.get("success", True) is not False and c_parsed.get("status", "ok") != "error")
                    )
                )
                continued = c_ok
                if not c_ok and paused:
                    err_msg = (c_parsed.get("message") if isinstance(c_parsed, dict) else None) or c_text[:300]
                    errors.append(f"continue_generation failed (HTTP {c_status}): {err_msg}")
            except Exception as exc:
                phase_timings["continue_s"] = round(time.monotonic() - t_c0, 4)
                if paused:
                    errors.append(f"continue_generation error: {type(exc).__name__}: {exc}")

    overall_ok = bool(update_success and len(errors) == 0 and (sync_mode != "retract" or continued))
    if overall_ok and verify_version:
        ver_info = verify_backend_weight_version(base_url, weight_version, timeout_s=min(15.0, timeout_s))
        overall_ok = overall_ok and bool(ver_info.get("ok"))
        if not ver_info.get("ok"):
            errors.append(f"weight_version_check failed: {ver_info}")

    dt = time.monotonic() - t0
    final_msg = update_message if overall_ok else ("; ".join(errors) if errors else update_message)
    return {
        "backend": base_url,
        "ok": overall_ok,
        "sync_mode": sync_mode,
        "fp8_weight_update_session": bool(fp8_weight_update_session),
        "status_code": update_status,
        "success": update_success,
        "message": final_msg,
        "num_paused_requests": num_paused_requests,
        "paused": paused,
        "continued": continued,
        "phase_timings": phase_timings,
        "weight_version_check": ver_info,
        "latency_s": round(dt, 4),
    }


def _sync_one_backend(
    backend_url: str,
    *,
    model_path: str,
    weight_version: str,
    admin_api_key: str,
    flush_cache: bool,
    timeout_s: float,
    verify_version: bool = False,
    sync_mode: str = "retract",
    fp8_weight_update_session: bool = False,
    max_retries: int = 3,
    retry_backoff_s: float = 0.5,
) -> dict[str, Any]:
    """Run per-backend hot-sync with bounded exponential-backoff retry (default 3 attempts)."""
    attempts_limit = max(1, int(max_retries))
    backoff_base = max(0.0, float(retry_backoff_s))
    t_all0 = time.monotonic()
    last_res: dict[str, Any] = {}
    attempt_errors: list[str] = []

    for attempt in range(1, attempts_limit + 1):
        res = _sync_one_backend_once(
            backend_url,
            model_path=model_path,
            weight_version=weight_version,
            admin_api_key=admin_api_key,
            flush_cache=flush_cache,
            timeout_s=timeout_s,
            verify_version=verify_version,
            sync_mode=sync_mode,
            fp8_weight_update_session=fp8_weight_update_session,
        )
        res["attempts"] = attempt
        if res.get("ok"):
            res["latency_s"] = round(time.monotonic() - t_all0, 4)
            if attempt_errors:
                res["prior_attempt_errors"] = attempt_errors
            return res
        err_detail = res.get("message") or ("HTTP " + str(res.get("status_code")))
        attempt_errors.append(f"attempt_{attempt}: {err_detail}")
        last_res = res
        if attempt < attempts_limit and backoff_base > 0.0:
            time.sleep(backoff_base * (2 ** (attempt - 1)))

    last_res["attempts"] = attempts_limit
    last_res["latency_s"] = round(time.monotonic() - t_all0, 4)
    last_res["attempt_errors"] = attempt_errors
    return last_res


def sync_weights_to_sglang(
    backends: Sequence[str],
    model_path: str,
    weight_version: str | int,
    *,
    admin_api_key: str | None = None,
    proxy_url: str | None = DEFAULT_PROXY_URL,
    policy_version: int | None = None,
    flush_cache: bool = True,
    verify_version: bool = False,
    sync_mode: str = "retract",
    fp8_weight_update_session: bool = False,
    timeout_s: float = 120.0,
    max_retries: int = 3,
    retry_backoff_s: float = 0.5,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Concurrently hot-sync weights from disk into all SGLang backends, then bump TITO proxy version."""
    clean_backends = [b.strip().rstrip("/") for b in backends if b and b.strip()]
    if not clean_backends:
        raise ValueError("backends must be a non-empty list of SGLang backend URLs")
    if not model_path or not str(model_path).strip():
        raise ValueError("model_path must be non-empty")
    mode = str(sync_mode).strip().lower()
    if mode not in ("retract", "drain"):
        raise ValueError(f"Unsupported sync_mode={sync_mode!r}; expected 'retract' or 'drain'")
    admin_api_key = resolve_admin_api_key(admin_api_key)

    w_ver_str, p_ver_int = _parse_policy_version(weight_version, policy_version=policy_version)
    t_total0 = time.monotonic()

    results_by_url: dict[str, dict[str, Any]] = {}
    t_sync0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(clean_backends)) as pool:
        fut_map = {
            pool.submit(
                _sync_one_backend,
                url,
                model_path=str(model_path),
                weight_version=w_ver_str,
                admin_api_key=admin_api_key,
                flush_cache=flush_cache,
                timeout_s=timeout_s,
                verify_version=verify_version,
                sync_mode=mode,
                fp8_weight_update_session=bool(fp8_weight_update_session),
                max_retries=max_retries,
                retry_backoff_s=retry_backoff_s,
            ): url
            for url in clean_backends
        }
        for fut in concurrent.futures.as_completed(fut_map):
            url = fut_map[fut]
            results_by_url[url] = fut.result()
    backends_wall_s = time.monotonic() - t_sync0

    ordered_backends = {url: results_by_url[url] for url in clean_backends}
    failed_backends = [url for url, r in ordered_backends.items() if not r["ok"]]
    all_backends_ok = len(failed_backends) == 0

    proxy_urls = [u.strip().rstrip("/") for u in str(proxy_url or "").split(",") if u.strip()]
    proxy_res: dict[str, Any] = {
        "url": ",".join(proxy_urls) if proxy_urls else None,
        "skipped": True,
        "ok": True,
        "status_code": None,
        "latency_s": 0.0,
        "response": None,
        "error": None,
    }
    if proxy_urls:
        if all_backends_ok:
            t_p0 = time.monotonic()
            # When caller explicitly passed multiple shard URLs, pass no_fanout=1 so each shard updates once.
            qs = "?no_fanout=1" if len(proxy_urls) > 1 else ""
            per_proxy: dict[str, Any] = {}
            all_p_ok = True
            last_status = 200
            last_resp: Any = None
            errs: list[str] = []
            for pu in proxy_urls:
                p_url = f"{pu}/_tito/set_policy_version{qs}"
                try:
                    status, parsed, text = _post_json(
                        p_url,
                        {"policy_version": p_ver_int},
                        {"Content-Type": "application/json"},
                        timeout_s=min(30.0, timeout_s),
                    )
                    last_status = status
                    last_resp = parsed if parsed is not None else text[:300]
                    p_ok = status == 200 and (parsed is None or parsed.get("ok", True) is not False)
                    per_proxy[pu] = {"ok": p_ok, "status_code": status, "response": last_resp}
                    if not p_ok:
                        all_p_ok = False
                        errs.append(f"{pu}: HTTP {status}: {text[:200]}")
                except Exception as exc:
                    all_p_ok = False
                    last_status = 0
                    per_proxy[pu] = {"ok": False, "status_code": 0, "error": f"{type(exc).__name__}: {exc}"}
                    errs.append(f"{pu}: {type(exc).__name__}: {exc}")
            p_dt = time.monotonic() - t_p0
            proxy_res = {
                "url": ",".join(proxy_urls),
                "skipped": False,
                "ok": all_p_ok,
                "status_code": last_status,
                "latency_s": round(p_dt, 4),
                "response": last_resp if len(proxy_urls) == 1 else per_proxy,
                "error": None if all_p_ok else "; ".join(errs),
            }
        else:
            proxy_res = {
                "url": ",".join(proxy_urls),
                "skipped": True,
                "ok": False,
                "status_code": None,
                "latency_s": 0.0,
                "response": None,
                "error": f"skipped because backends failed: {failed_backends}",
            }

    total_wall_s = time.monotonic() - t_total0
    overall_ok = bool(all_backends_ok and proxy_res["ok"])
    summary = {
        "ok": overall_ok,
        "sync_mode": mode,
        "fp8_weight_update_session": bool(fp8_weight_update_session),
        "model_path": str(model_path),
        "weight_version": w_ver_str,
        "policy_version": p_ver_int,
        "flush_cache": bool(flush_cache),
        "n_backends": len(clean_backends),
        "n_backends_ok": len(clean_backends) - len(failed_backends),
        "failed_backends": failed_backends,
        "backends_wall_s": round(backends_wall_s, 4),
        "backend_max_latency_s": round(max(r["latency_s"] for r in ordered_backends.values()), 4),
        "proxy_wall_s": proxy_res["latency_s"],
        "total_wall_s": round(total_wall_s, 4),
        "backends": ordered_backends,
        "proxy": proxy_res,
    }
    if raise_on_error and not overall_ok:
        raise RuntimeError(f"SGLang weight hot-sync failed: {json.dumps(summary)}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Hot-sync merged weights from disk to SGLang backends + TITO proxy")
    ap.add_argument(
        "--backends",
        required=True,
        help="Comma-separated SGLang backend URLs, e.g. http://127.0.0.1:18904,http://127.0.0.1:18905",
    )
    ap.add_argument("--model-path", required=True, help="Exported weight directory, e.g. <sync_dir>/step_000001")
    ap.add_argument("--weight-version", required=True, help="Weight version tag, e.g. step_1 or 1")
    ap.add_argument("--policy-version", type=int, default=None, help="Integer policy version for TITO proxy (default inferred)")
    ap.add_argument("--admin-api-key", default=None, help=f"default: ${ADMIN_KEY_ENV}")
    ap.add_argument("--proxy-url", default=DEFAULT_PROXY_URL, help="TITO proxy URL (empty string disables proxy update)")
    ap.add_argument("--no-flush-cache", action="store_true")
    ap.add_argument("--sync-mode", choices=["retract", "drain"], default="retract")
    ap.add_argument(
        "--fp8-weight-update-session",
        action="store_true",
        help="Wrap /update_weights_from_disk with /begin_weight_update and /end_weight_update",
    )
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--retry-backoff-s", type=float, default=0.5)
    args = ap.parse_args(argv)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    proxy_url = args.proxy_url.strip() or None
    res = sync_weights_to_sglang(
        backends=backends,
        model_path=args.model_path,
        weight_version=args.weight_version,
        admin_api_key=args.admin_api_key,
        proxy_url=proxy_url,
        policy_version=args.policy_version,
        flush_cache=not args.no_flush_cache,
        sync_mode=args.sync_mode,
        fp8_weight_update_session=bool(args.fp8_weight_update_session),
        timeout_s=args.timeout_s,
        max_retries=args.max_retries,
        retry_backoff_s=args.retry_backoff_s,
    )
    print(json.dumps(res, indent=2), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
