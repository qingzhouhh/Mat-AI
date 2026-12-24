"""Read-only Materials Project REST v2 client and domain operations.

# ##20261218 qing.zhou [PROJECT-ONLY] [API-INTEGRATION]
# Official MatCurvs does not ship a general Materials Project query layer.
# This module keeps network access isolated from the Agent and MCP transport:
# callers receive normalized summaries and explicit provenance, while the API
# key is read only from the environment and is never echoed in errors or logs.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse


SUMMARY_URL = "https://api.materialsproject.org/materials/summary/"
SUMMARY_FIELDS = (
    "material_id",
    "formula_pretty",
    "chemsys",
    "elements",
    "nelements",
    "nsites",
    "volume",
    "density",
    "density_atomic",
    "symmetry",
    "band_gap",
    "energy_above_hull",
    "formation_energy_per_atom",
    "is_stable",
    "is_metal",
    "total_magnetization",
    "ordering",
    "bulk_modulus",
    "shear_modulus",
    "deprecated",
    "theoretical",
)
STRUCTURE_FIELD = "structure"

ALLOWED_SORT_FIELDS = {
    "energy_above_hull",
    "band_gap",
    "formation_energy_per_atom",
    "density",
    "volume",
    "nsites",
    "nelements",
    "formula_pretty",
}
ALLOWED_CRYSTAL_SYSTEMS = {
    "triclinic",
    "monoclinic",
    "orthorhombic",
    "tetragonal",
    "trigonal",
    "hexagonal",
    "cubic",
}
ALLOWED_COMPARE_PROPERTIES = (
    "formula",
    "band_gap_eV",
    "energy_above_hull_eV_per_atom",
    "formation_energy_per_atom_eV",
    "is_stable",
    "is_metal",
    "density_g_cm3",
    "volume_A3",
    "crystal_system",
    "space_group_symbol",
    "space_group_number",
    "ordering",
    "total_magnetization_muB",
    "bulk_modulus_gpa",
    "shear_modulus_gpa",
)

# ##20261222 qing.zhou [PROJECT-ONLY] [CONTRACT-COMPAT]
# Tool Lab、外部脚本和 Materials Project 原始字段常沿用未带单位的字段名；
# 对比接口对外输出统一使用带单位字段，入口处集中做一次无损别名映射，避免
# 同一能力在页面样例与执行层出现两套互相冲突的字段契约。
COMPARE_PROPERTY_ALIASES = {
    "formula_pretty": "formula",
    "band_gap": "band_gap_eV",
    "energy_above_hull": "energy_above_hull_eV_per_atom",
    "formation_energy_per_atom": "formation_energy_per_atom_eV",
    "density": "density_g_cm3",
    "volume": "volume_A3",
    "total_magnetization": "total_magnetization_muB",
    "bulk_modulus": "bulk_modulus_gpa",
    "shear_modulus": "shear_modulus_gpa",
}

COMPARE_PROPERTY_GROUPS = {
    "symmetry": (
        "crystal_system",
        "space_group_symbol",
        "space_group_number",
    ),
    "space_group": (
        "space_group_symbol",
        "space_group_number",
    ),
}

_CACHE_TTL_SECONDS = 600.0
_CACHE_MAX_ENTRIES = 128
_CACHE: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
_CACHE_LOCK = threading.Lock()


class MaterialsProjectError(RuntimeError):
    """Stable, secret-free error for Materials Project operations."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        upstream_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.upstream_status = upstream_status

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": "error",
            "result": {
                "error": self.code,
                "detail": self.message,
                "retryable": self.retryable,
                "upstream_status": self.upstream_status,
            },
            "source": "materials_project_rest_v2",
            "error": {
                "code": self.code,
                "detail": self.message,
                "retryable": self.retryable,
                "error_class": "timeout"
                if self.code == "materials_project_timeout"
                else "internal",
            },
        }


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(maximum, value))


def _api_key() -> str:
    key = os.environ.get("MATERIALS_PROJECT_API_KEY", "").strip()
    if not key:
        raise MaterialsProjectError(
            "materials_project_not_configured",
            "未配置 MATERIALS_PROJECT_API_KEY，本次没有发起网络请求",
        )
    return key


def _summary_url() -> str:
    override = os.environ.get("MATERIALS_PROJECT_API_URL", "").strip()
    url = override or SUMMARY_URL
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise MaterialsProjectError(
            "materials_project_invalid_endpoint",
            "MATERIALS_PROJECT_API_URL 必须是有效的 http/https URL",
        )
    return url


def materials_project_status() -> dict[str, Any]:
    """Report configuration and client readiness without making a request."""
    configured = bool(os.environ.get("MATERIALS_PROJECT_API_KEY", "").strip())
    rest_available = importlib.util.find_spec("requests") is not None
    mp_api_installed = importlib.util.find_spec("mp_api") is not None
    return {
        "configured": configured,
        "client_installed": mp_api_installed,
        "rest_client_available": rest_available,
        "available": configured and rest_available,
        "transport": "rest_v2",
        "api_base_url": _summary_url().rstrip("/"),
        "default_source": False,
        "network_used_by_default": False,
        "optional": True,
        "api_key_required": True,
        "free_default": False,
        "cache_ttl_seconds": _env_float(
            "MATERIALS_PROJECT_CACHE_TTL_SECONDS",
            _CACHE_TTL_SECONDS,
            0.0,
            86400.0,
        ),
    }


def _cache_key(url: str, params: dict[str, Any]) -> str:
    safe_params = {
        str(key): value for key, value in params.items()
        if value is not None
    }
    return json.dumps(
        {"url": url, "params": safe_params},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _cache_get(key: str) -> dict[str, Any] | None:
    ttl = _env_float(
        "MATERIALS_PROJECT_CACHE_TTL_SECONDS",
        _CACHE_TTL_SECONDS,
        0.0,
        86400.0,
    )
    if ttl <= 0:
        return None
    now = time.monotonic()
    with _CACHE_LOCK:
        item = _CACHE.get(key)
        if item is None:
            return None
        stored_at, payload = item
        if now - stored_at > ttl:
            _CACHE.pop(key, None)
            return None
        _CACHE.move_to_end(key)
        return copy.deepcopy(payload)


def _cache_set(key: str, payload: dict[str, Any]) -> None:
    ttl = _env_float(
        "MATERIALS_PROJECT_CACHE_TTL_SECONDS",
        _CACHE_TTL_SECONDS,
        0.0,
        86400.0,
    )
    if ttl <= 0:
        return
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic(), copy.deepcopy(payload))
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX_ENTRIES:
            _CACHE.popitem(last=False)


def clear_materials_project_cache() -> None:
    """Clear the in-memory response cache (useful for diagnostics/tests)."""
    with _CACHE_LOCK:
        _CACHE.clear()


def _detail_from_response(response: Any) -> str:
    try:
        payload = response.json()
    except Exception:
        return ""
    if isinstance(payload, dict):
        detail = payload.get("detail") or payload.get("message") or ""
        if isinstance(detail, list):
            detail = json.dumps(detail, ensure_ascii=False)
        return str(detail)[:500]
    return str(payload)[:500]


def _request_summary(params: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Call the summary endpoint with bounded retries and a secret-free cache."""
    import requests

    api_key = _api_key()
    url = _summary_url()
    clean_params = {
        str(key): value for key, value in params.items()
        if value is not None
    }
    key = _cache_key(url, clean_params)
    cached = _cache_get(key)
    if cached is not None:
        return cached, True

    timeout_seconds = _env_float(
        "MATERIALS_PROJECT_TIMEOUT_SECONDS",
        20.0,
        2.0,
        120.0,
    )
    retries = int(_env_float(
        "MATERIALS_PROJECT_MAX_RETRIES",
        1.0,
        0.0,
        3.0,
    ))
    backoff = _env_float(
        "MATERIALS_PROJECT_RETRY_BACKOFF_SECONDS",
        0.5,
        0.0,
        5.0,
    )
    last_error: MaterialsProjectError | None = None
    for attempt in range(retries + 1):
        try:
            response = requests.get(
                url,
                headers={"X-API-KEY": api_key},
                params=clean_params,
                timeout=timeout_seconds,
            )
        except requests.Timeout as exc:
            last_error = MaterialsProjectError(
                "materials_project_timeout",
                "Materials Project 请求超时",
                retryable=True,
            )
            if attempt < retries:
                time.sleep(backoff * (attempt + 1))
                continue
            raise last_error from exc
        except requests.RequestException as exc:
            last_error = MaterialsProjectError(
                "materials_project_network_error",
                f"Materials Project 网络请求失败：{type(exc).__name__}",
                retryable=True,
            )
            if attempt < retries:
                time.sleep(backoff * (attempt + 1))
                continue
            raise last_error from exc

        status = int(response.status_code)
        if status == 200:
            try:
                payload = response.json()
            except ValueError as exc:
                raise MaterialsProjectError(
                    "materials_project_invalid_response",
                    "Materials Project 返回了无法解析的 JSON",
                    upstream_status=status,
                ) from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise MaterialsProjectError(
                    "materials_project_invalid_response",
                    "Materials Project 响应缺少 data 列表",
                    upstream_status=status,
                )
            _cache_set(key, payload)
            return copy.deepcopy(payload), False

        detail = _detail_from_response(response)
        if status in {401, 403}:
            raise MaterialsProjectError(
                "materials_project_unauthorized",
                "Materials Project 拒绝了 API Key，请检查或轮换密钥",
                upstream_status=status,
            )
        if status in {400, 404, 422}:
            raise MaterialsProjectError(
                "materials_project_invalid_query",
                "Materials Project 查询参数无效"
                + (f"：{detail}" if detail else ""),
                upstream_status=status,
            )
        if status == 429 or status >= 500:
            last_error = MaterialsProjectError(
                "materials_project_temporarily_unavailable",
                f"Materials Project 暂时不可用（HTTP {status}）",
                retryable=True,
                upstream_status=status,
            )
            if attempt < retries:
                time.sleep(backoff * (attempt + 1))
                continue
            raise last_error
        raise MaterialsProjectError(
            "materials_project_request_failed",
            f"Materials Project 返回 HTTP {status}",
            upstream_status=status,
        )
    raise last_error or MaterialsProjectError(
        "materials_project_request_failed",
        "Materials Project 请求失败",
    )


def _round(value: Any, digits: int = 8) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return round(numeric, digits)


def _modulus(value: Any) -> dict[str, float | None] | None:
    if not isinstance(value, dict) or not value:
        return None
    return {
        str(key): _round(item, 6)
        for key, item in value.items()
        if key in {"voigt", "reuss", "vrh"}
    }


def _normalize_summary(
    row: dict[str, Any],
    *,
    include_structure: bool = False,
) -> dict[str, Any]:
    symmetry = row.get("symmetry") if isinstance(row.get("symmetry"), dict) else {}
    normalized: dict[str, Any] = {
        "material_id": str(row.get("material_id") or "") or None,
        "formula": row.get("formula_pretty"),
        "chemsys": row.get("chemsys"),
        "elements": row.get("elements"),
        "nelements": row.get("nelements"),
        "nsites": row.get("nsites"),
        "crystal_system": symmetry.get("crystal_system"),
        "space_group_symbol": symmetry.get("symbol"),
        "space_group_number": symmetry.get("number"),
        "band_gap_eV": _round(row.get("band_gap")),
        "energy_above_hull_eV_per_atom": _round(row.get("energy_above_hull")),
        "formation_energy_per_atom_eV": _round(
            row.get("formation_energy_per_atom")
        ),
        "is_stable": row.get("is_stable"),
        "is_metal": row.get("is_metal"),
        "density_g_cm3": _round(row.get("density")),
        "volume_A3": _round(row.get("volume")),
        "total_magnetization_muB": _round(row.get("total_magnetization")),
        "ordering": row.get("ordering"),
        "bulk_modulus_gpa": _modulus(row.get("bulk_modulus")),
        "shear_modulus_gpa": _modulus(row.get("shear_modulus")),
        "deprecated": row.get("deprecated"),
        "theoretical": row.get("theoretical"),
    }
    if include_structure and isinstance(row.get("structure"), dict):
        normalized["structure"] = row["structure"]
    return normalized


def _canonical_formula(value: str) -> str:
    from pymatgen.core import Composition

    from mcp_servers.structure import normalize_formula

    normalized = normalize_formula(str(value or "").strip())
    if normalized is None:
        raise MaterialsProjectError(
            "materials_project_invalid_formula",
            "无法规范化化学式",
        )
    try:
        return Composition(normalized).formula
    except Exception as exc:
        raise MaterialsProjectError(
            "materials_project_invalid_formula",
            "无法解析化学式",
        ) from exc


def _same_formula(left: str | None, right: str) -> bool:
    if not left:
        return False
    try:
        from pymatgen.core import Composition

        return Composition(left).formula == Composition(right).formula
    except Exception:
        return str(left).replace(" ", "") == str(right).replace(" ", "")


def _base_result(
    *,
    meta: dict[str, Any],
    cache_hit: bool,
    query: dict[str, Any],
) -> dict[str, Any]:
    return {
        "source": "materials_project_rest_v2",
        "api_version": meta.get("api_version"),
        "retrieved_at": meta.get("time_stamp")
        or datetime.now(timezone.utc).isoformat(),
        "cache_hit": cache_hit,
        "query": query,
        "units": {
            "band_gap_eV": "eV",
            "energy_above_hull_eV_per_atom": "eV/atom",
            "formation_energy_per_atom_eV": "eV/atom",
            "density_g_cm3": "g/cm^3",
            "volume_A3": "A^3",
            "total_magnetization_muB": "mu_B",
            "bulk_modulus_gpa": "GPa",
            "shear_modulus_gpa": "GPa",
        },
    }


def _lookup_material_id(
    identifier: str,
    *,
    include_structure: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    value = str(identifier or "").strip()
    if not re.fullmatch(r"mp-[A-Za-z0-9]+", value, flags=re.IGNORECASE):
        raise MaterialsProjectError(
            "materials_project_invalid_material_id",
            "Materials Project ID 应为 mp-1020122 或 mp-aaacgbbm 形式",
        )
    value = "mp-" + value[3:]
    fields = list(SUMMARY_FIELDS)
    if include_structure:
        fields.append(STRUCTURE_FIELD)
    params = {
        "material_ids": value,
        "id_format": "legacy",
        "_limit": 5,
        "_fields": ",".join(fields),
    }
    payload, cache_hit = _request_summary(params)
    rows = payload.get("data") or []
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    # New opaque IDs may still be accepted directly; retry without id_format if
    # an alpha-style identifier returned no rows.
    if not rows and not value[3:].isdigit():
        params.pop("id_format", None)
        payload, cache_hit = _request_summary(params)
        rows = payload.get("data") or []
        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    normalized = [
        _normalize_summary(row, include_structure=include_structure)
        for row in rows
        if isinstance(row, dict)
    ]
    return normalized, meta, cache_hit


def _lookup_formula(
    formula: str,
    *,
    max_matches: int = 5,
    include_structure: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool, str]:
    canonical = _canonical_formula(formula)
    fields = list(SUMMARY_FIELDS)
    if include_structure:
        fields.append(STRUCTURE_FIELD)
    limit = max(1, min(50, int(max_matches or 5)))
    params = {
        "formula": canonical,
        "id_format": "legacy",
        "_limit": limit,
        "_sort_fields": "energy_above_hull",
        "_fields": ",".join(fields),
    }
    payload, cache_hit = _request_summary(params)
    rows = payload.get("data") or []
    meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
    normalized = [
        _normalize_summary(row, include_structure=include_structure)
        for row in rows
        if isinstance(row, dict)
        and _same_formula(row.get("formula_pretty"), canonical)
    ]
    normalized.sort(key=_hull_sort_key)
    return normalized, meta, cache_hit, canonical


def _hull_sort_key(item: dict[str, Any]) -> tuple[float, str]:
    hull = item.get("energy_above_hull_eV_per_atom")
    return (
        float(hull) if isinstance(hull, (int, float)) else math.inf,
        str(item.get("material_id") or ""),
    )


def query_materials_project(
    material_id: str | None = None,
    formula: str | None = None,
    max_matches: int = 5,
    include_structure: bool = False,
) -> dict[str, Any]:
    """Query Materials Project summaries by mp-id or exact chemical formula."""
    try:
        if material_id and formula:
            raise MaterialsProjectError(
                "materials_project_ambiguous_query",
                "material_id 与 formula 只能提供一个",
            )
        if not material_id and not formula:
            raise MaterialsProjectError(
                "materials_project_query_required",
                "必须提供 material_id 或 formula",
            )
        if material_id:
            matches, meta, cache_hit = _lookup_material_id(
                str(material_id),
                include_structure=bool(include_structure),
            )
            query = {
                "material_id": str(material_id).strip(),
                "include_structure": bool(include_structure),
            }
            resolution = "ok" if matches else "no_match"
        else:
            limit = max(1, min(50, int(max_matches or 5)))
            matches, meta, cache_hit, canonical = _lookup_formula(
                str(formula),
                max_matches=limit,
                include_structure=bool(include_structure),
            )
            query = {
                "formula": canonical,
                "max_matches": limit,
                "include_structure": bool(include_structure),
            }
            resolution = "ok" if matches else "no_match"
        result = _base_result(meta=meta, cache_hit=cache_hit, query=query)
        result.update({
            "resolution": resolution,
            "count": len(matches),
            "total_doc": int(meta.get("total_doc") or len(matches)),
            "matches": matches,
            "sort": "energy_above_hull ascending",
        })
        return {
            "status": "ok" if matches else "needs_review",
            "result": result,
            "source": "materials_project_rest_v2",
            "caveat": (
                "Materials Project 是 DFT 计算汇总数据库，数据不代表实验测量、"
                "相纯度或实际可合成性；带隙和稳定性应结合计算设置复核。"
            ),
        }
    except MaterialsProjectError as exc:
        return exc.to_payload()


def _normalize_elements(elements: list[str] | None, label: str) -> list[str]:
    from pymatgen.core import Element

    output: list[str] = []
    for raw in elements or []:
        token = re.sub(r"[^A-Za-z]", "", str(raw or "")).strip()
        if not token:
            continue
        try:
            symbol = Element(token.capitalize()).symbol
        except ValueError as exc:
            raise MaterialsProjectError(
                "materials_project_invalid_element",
                f"{label} 包含非法元素：{raw}",
            ) from exc
        if symbol not in output:
            output.append(symbol)
    return output


def _validate_range(
    minimum: float | None,
    maximum: float | None,
    label: str,
) -> tuple[float | None, float | None]:
    low = None if minimum is None else float(minimum)
    high = None if maximum is None else float(maximum)
    if low is not None and not math.isfinite(low):
        raise MaterialsProjectError(
            "materials_project_invalid_range", f"{label} 下限不是有限数值"
        )
    if high is not None and not math.isfinite(high):
        raise MaterialsProjectError(
            "materials_project_invalid_range", f"{label} 上限不是有限数值"
        )
    if low is not None and high is not None and low > high:
        raise MaterialsProjectError(
            "materials_project_invalid_range", f"{label} 下限不能大于上限"
        )
    return low, high


def _sort_value(item: dict[str, Any], field: str) -> Any:
    mapping = {
        "energy_above_hull": "energy_above_hull_eV_per_atom",
        "band_gap": "band_gap_eV",
        "formation_energy_per_atom": "formation_energy_per_atom_eV",
        "density": "density_g_cm3",
        "volume": "volume_A3",
        "nsites": "nsites",
        "nelements": "nelements",
        "formula_pretty": "formula",
    }
    return item.get(mapping.get(field, field))


def screen_materials_project(
    elements: list[str] | None = None,
    exclude_elements: list[str] | None = None,
    chemsys: str | None = None,
    band_gap_min: float | None = None,
    band_gap_max: float | None = None,
    energy_above_hull_min: float | None = None,
    energy_above_hull_max: float | None = None,
    formation_energy_per_atom_min: float | None = None,
    formation_energy_per_atom_max: float | None = None,
    is_stable: bool | None = None,
    is_metal: bool | None = None,
    crystal_system: str | None = None,
    nelements_min: int | None = None,
    nelements_max: int | None = None,
    sort_by: str = "energy_above_hull",
    descending: bool = False,
    limit: int = 10,
    offset: int = 0,
) -> dict[str, Any]:
    """Screen Materials Project summaries with explicit property constraints."""
    try:
        include_elements = _normalize_elements(elements, "elements")
        excluded_elements = _normalize_elements(exclude_elements, "exclude_elements")
        if chemsys:
            chemsys = "-".join(
                _normalize_elements(re.split(r"[-,\s]+", str(chemsys)), "chemsys")
            )
        crystal = str(crystal_system or "").strip().lower() or None
        if crystal and crystal not in ALLOWED_CRYSTAL_SYSTEMS:
            raise MaterialsProjectError(
                "materials_project_invalid_query",
                "crystal_system 必须是 triclinic/monoclinic/orthorhombic/"
                "tetragonal/trigonal/hexagonal/cubic",
            )
        sort_field = str(sort_by or "energy_above_hull").strip()
        if sort_field not in ALLOWED_SORT_FIELDS:
            raise MaterialsProjectError(
                "materials_project_invalid_query",
                "不支持的 sort_by 字段：" + sort_field,
            )
        band_low, band_high = _validate_range(
            band_gap_min, band_gap_max, "band_gap"
        )
        hull_low, hull_high = _validate_range(
            energy_above_hull_min,
            energy_above_hull_max,
            "energy_above_hull",
        )
        form_low, form_high = _validate_range(
            formation_energy_per_atom_min,
            formation_energy_per_atom_max,
            "formation_energy_per_atom",
        )
        page_limit = max(1, min(50, int(limit or 10)))
        page_offset = max(0, int(offset or 0))
        n_low = None if nelements_min is None else max(1, min(20, int(nelements_min)))
        n_high = None if nelements_max is None else max(1, min(20, int(nelements_max)))
        if n_low is not None and n_high is not None and n_low > n_high:
            raise MaterialsProjectError(
                "materials_project_invalid_range",
                "nelements 下限不能大于上限",
            )

        params: dict[str, Any] = {
            "_limit": page_limit,
            "_skip": page_offset,
            "_sort_fields": ("-" if descending else "") + sort_field,
            "_fields": ",".join(SUMMARY_FIELDS),
            "id_format": "legacy",
        }
        if include_elements:
            params["elements"] = ",".join(include_elements)
        if excluded_elements:
            params["exclude_elements"] = ",".join(excluded_elements)
        if chemsys:
            params["chemsys"] = chemsys
        if band_low is not None:
            params["band_gap_min"] = band_low
        if band_high is not None:
            params["band_gap_max"] = band_high
        if hull_low is not None:
            params["energy_above_hull_min"] = hull_low
        if hull_high is not None:
            params["energy_above_hull_max"] = hull_high
        if form_low is not None:
            params["formation_energy_per_atom_min"] = form_low
        if form_high is not None:
            params["formation_energy_per_atom_max"] = form_high
        if is_stable is not None:
            params["is_stable"] = bool(is_stable)
        if is_metal is not None:
            params["is_metal"] = bool(is_metal)
        if crystal:
            params["crystal_system"] = crystal.title()
        if n_low is not None:
            params["nelements_min"] = n_low
        if n_high is not None:
            params["nelements_max"] = n_high

        payload, cache_hit = _request_summary(params)
        rows = [
            _normalize_summary(row)
            for row in (payload.get("data") or [])
            if isinstance(row, dict)
        ]
        # Re-sort the returned page locally so missing/None values follow one
        # deterministic order even if upstream changes tie-breaking.
        reverse = bool(descending)
        if sort_field == "formula_pretty":
            rows.sort(
                key=lambda item: str(_sort_value(item, sort_field) or ""),
                reverse=reverse,
            )
        elif reverse:
            rows.sort(
                key=lambda item: (
                    _sort_value(item, sort_field) is None,
                    -float(_sort_value(item, sort_field))
                    if isinstance(_sort_value(item, sort_field), (int, float))
                    else math.inf,
                    str(item.get("material_id") or ""),
                )
            )
        else:
            rows.sort(
                key=lambda item: (
                    _sort_value(item, sort_field) is None,
                    float(_sort_value(item, sort_field))
                    if isinstance(_sort_value(item, sort_field), (int, float))
                    else math.inf,
                    str(item.get("material_id") or ""),
                ),
            )

        meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
        total = int(meta.get("total_doc") or len(rows))
        criteria = {
            "elements": include_elements,
            "exclude_elements": excluded_elements,
            "chemsys": chemsys,
            "band_gap_min_eV": band_low,
            "band_gap_max_eV": band_high,
            "energy_above_hull_min_eV_per_atom": hull_low,
            "energy_above_hull_max_eV_per_atom": hull_high,
            "formation_energy_per_atom_min_eV": form_low,
            "formation_energy_per_atom_max_eV": form_high,
            "is_stable": is_stable,
            "is_metal": is_metal,
            "crystal_system": crystal.title() if crystal else None,
            "nelements_min": n_low,
            "nelements_max": n_high,
        }
        result = _base_result(
            meta=meta,
            cache_hit=cache_hit,
            query={"criteria": criteria, "limit": page_limit, "offset": page_offset},
        )
        result.update({
            "total_doc": total,
            "returned": len(rows),
            "truncated": page_offset + len(rows) < total,
            "sort_by": sort_field,
            "descending": reverse,
            "matches": rows,
        })
        return {
            "status": "ok" if rows else "needs_review",
            "result": result,
            "source": "materials_project_rest_v2",
            "caveat": (
                "筛选结果只反映 Materials Project 的 DFT 汇总字段；"
                "稳定性阈值、带隙和形成能均受计算泛函与数据库版本影响。"
            ),
        }
    except MaterialsProjectError as exc:
        return exc.to_payload()


def _resolve_compare_entry(identifier: str) -> dict[str, Any]:
    value = str(identifier or "").strip()
    if value.lower().startswith("mp-"):
        matches, meta, cache_hit = _lookup_material_id(value)
        match = matches[0] if matches else None
        return {
            "identifier": value,
            "lookup": "material_id",
            "found": match is not None,
            "candidate_count": len(matches),
            "match": match,
            "cache_hit": cache_hit,
            "api_version": meta.get("api_version"),
            "retrieved_at": meta.get("time_stamp"),
        }
    matches, meta, cache_hit, canonical = _lookup_formula(value, max_matches=10)
    match = matches[0] if matches else None
    return {
        "identifier": value,
        "lookup": "formula",
        "canonical_formula_query": canonical,
        "found": match is not None,
        "candidate_count": len(matches),
        "selection_rule": "lowest energy_above_hull among exact formula matches",
        "match": match,
        "candidate_ids": [
            item.get("material_id") for item in matches[:5]
        ],
        "cache_hit": cache_hit,
        "api_version": meta.get("api_version"),
        "retrieved_at": meta.get("time_stamp"),
    }


def compare_materials_project(
    identifiers: list[str] | None = None,
    properties: list[str] | None = None,
) -> dict[str, Any]:
    """Compare several Materials Project entries on explicit summary fields."""
    try:
        raw_identifiers = [str(item).strip() for item in (identifiers or []) if str(item).strip()]
        unique: list[str] = []
        for item in raw_identifiers:
            if item not in unique:
                unique.append(item)
        if len(unique) < 2 or len(unique) > 10:
            raise MaterialsProjectError(
                "materials_project_compare_count",
                "共同对比需要 2 到 10 个 mp-id 或化学式",
            )
        raw_properties = (
            [properties]
            if isinstance(properties, str)
            else list(properties or [])
        )
        requested_properties = [
            str(item).strip() for item in raw_properties if str(item).strip()
        ]
        selected_requested: list[str] = []
        aliases_applied: dict[str, list[str]] = {}
        invalid: list[str] = []
        for requested in requested_properties:
            if requested in ALLOWED_COMPARE_PROPERTIES:
                normalized = [requested]
            elif requested in COMPARE_PROPERTY_ALIASES:
                normalized = [COMPARE_PROPERTY_ALIASES[requested]]
            elif requested in COMPARE_PROPERTY_GROUPS:
                normalized = list(COMPARE_PROPERTY_GROUPS[requested])
            else:
                invalid.append(requested)
                continue
            if normalized != [requested]:
                aliases_applied[requested] = normalized
            for item in normalized:
                if item not in selected_requested:
                    selected_requested.append(item)
        if invalid:
            raise MaterialsProjectError(
                "materials_project_invalid_query",
                "不支持的对比字段：" + "、".join(invalid)
                + "。支持：" + "、".join(ALLOWED_COMPARE_PROPERTIES),
            )
        selected_properties = selected_requested or [
            "formula",
            "band_gap_eV",
            "energy_above_hull_eV_per_atom",
            "formation_energy_per_atom_eV",
            "is_stable",
            "is_metal",
            "density_g_cm3",
            "volume_A3",
            "crystal_system",
            "space_group_symbol",
        ]
        entries = [_resolve_compare_entry(item) for item in unique]
        rows = []
        for entry in entries:
            match = entry.get("match") or {}
            rows.append({
                "identifier": entry["identifier"],
                "found": entry["found"],
                "material_id": match.get("material_id"),
                "formula": match.get("formula"),
                "candidate_count": entry.get("candidate_count", 0),
                "selection_rule": entry.get("selection_rule"),
                "values": {
                    prop: match.get(prop) for prop in selected_properties
                } if match else {},
            })
        found_count = sum(1 for row in rows if row["found"])
        first = entries[0]
        result = {
            "source": "materials_project_rest_v2",
            "api_version": first.get("api_version"),
            "retrieved_at": first.get("retrieved_at")
            or datetime.now(timezone.utc).isoformat(),
            "cache_hit": all(bool(entry.get("cache_hit")) for entry in entries),
            "properties": selected_properties,
            "requested_properties": requested_properties,
            "property_aliases": aliases_applied,
            "rows": rows,
            "found_count": found_count,
            "requested_count": len(rows),
            "units": {
                "band_gap_eV": "eV",
                "energy_above_hull_eV_per_atom": "eV/atom",
                "formation_energy_per_atom_eV": "eV/atom",
                "density_g_cm3": "g/cm^3",
                "volume_A3": "A^3",
                "total_magnetization_muB": "mu_B",
                "bulk_modulus_gpa": "GPa",
                "shear_modulus_gpa": "GPa",
            },
        }
        if found_count == 0:
            status = "needs_review"
        elif found_count < len(rows):
            status = "partial"
        else:
            status = "ok"
        return {
            "status": status,
            "result": result,
            "source": "materials_project_rest_v2",
            "caveat": (
                "按化学式对比时默认选择精确匹配中 energy_above_hull 最低的条目；"
                "若存在多种晶型，请改用明确 mp-id 分别对比。"
            ),
        }
    except MaterialsProjectError as exc:
        return exc.to_payload()



__all__ = [
    "ALLOWED_COMPARE_PROPERTIES",
    "MaterialsProjectError",
    "clear_materials_project_cache",
    "compare_materials_project",
    "materials_project_status",
    "query_materials_project",
    "screen_materials_project",
]
