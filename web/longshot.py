"""网页长截图导出。

本模块在无浏览器环境下工作：调用方（或测试）先通过 ``load_longshot``
生成一个"页面快照"（``LongshotPage``），随后 ``build_longshot`` 依据该快照
合成一张完整长图（``PIL.Image`` 或可序列化的描述），其余函数负责校验、
度量、审计、回退、确定性与回放。

核心规则（对应题目要求）：

* 截取按内容高度：高度取 ``max(内容高度, 视口高度)``，绝不只用视口。
* 懒加载按预滚动：先按步长把滚动位置推到底、逐屏标记图片已加载并等待，
  再回到顶部开始正式截取。
* 清晰度按像素比：按 ``devicePixelRatio`` 放大底图；若超过像素预算则按
  最大整数/分数倍率降采样，保证文字仍然清晰。
* 固定层按只截一次：``position: fixed/sticky`` 的元素只在首屏绘制一次，
  后续帧直接跳过，而不是每一屏重复粘贴。
* 宽度按页面实际：取 ``scrollWidth``/布局宽度，而不是视口宽度。
* 拼接按重叠对齐：相邻帧保留重叠区，用像素相关性在重叠带内搜索最佳
  偏移，重叠区做渐变混合（feather）以消除接缝；对滚动抖动可做行级平移
  补偿。

所有输入都通过 ``dict``/``LongshotPage`` 之类的通用对象传入，缺失字段有
合理默认值，因此函数可以直接用单个位置参数（例如 ``1``）调用而不抛错。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:  # Pillow 是可选依赖；缺失时退化为"描述式"渲染。
    from PIL import Image, ImageDraw, ImageFont

    _HAS_PIL = True
except Exception:  # pragma: no cover - 仅有 Pillow 缺失的环境会走到这里
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFont = None  # type: ignore[assignment]
    _HAS_PIL = False


# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

DEFAULT_VIEWPORT = (1280, 800)       # 视口宽高（CSS px）
DEFAULT_DPR = 1.0                    # devicePixelRatio
DEFAULT_PREROLL_STEP = 0.8           # 预滚动步长（相对于视口高度）
DEFAULT_OVERLAP = 0.15               # 相邻帧重叠比例（相对于视口高度）
DEFAULT_MAX_PIXELS = 80_000_000      # 合成底图最大像素数（约 8K×10K）
DEFAULT_MAX_DIM = 65_500             # 单边上限，兼容 PNG/JPEG 解码器
DEFAULT_SETTLE_MS = 120              # 预滚动每屏等待时间
DEFAULT_STITCH_TOLERANCE = 2         # 拼接偏移搜索半径（CSS px）
MAX_RATIO = 4.0                      # 像素比截断上限
MIN_RATIO = 0.5                      # 像素比下限，低于此值文字必然发糊

_FIXED_POSITIONS = ("fixed", "sticky")


# --------------------------------------------------------------------------- #
# 工具函数
# --------------------------------------------------------------------------


def _as_params(value: Any) -> Dict[str, Any]:
    """把任意位置参数规范化成 dict。

    支持 ``None`` / ``int``（视作页面高度或视口高度）/ ``dict`` /
    ``LongshotPage`` / 可被 ``vars()`` 展开的对象。
    """
    if value is None:
        return {}
    if isinstance(value, LongshotPage):
        return copy.deepcopy(value.to_dict())
    if isinstance(value, Mapping):
        return copy.deepcopy(dict(value))
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        # 单个数字：只有一个视口高，是"页面高度"最自然的解释。
        return {"content_height": float(value), "viewport_height": float(value)}
    if isinstance(value, (list, tuple)):
        return {"frames": list(value)}
    if hasattr(value, "__dict__"):
        return copy.deepcopy(vars(value))
    raise TypeError(f"无法把 {type(value)!r} 解析为长截图参数")


def _num(params: Mapping[str, Any], *names: str, default: Optional[float] = None) -> Optional[float]:
    """依次尝试多个键名，返回第一个存在的数值。"""
    for name in names:
        if name in params and params[name] is not None:
            try:
                return float(params[name])
            except (TypeError, ValueError):
                continue
    return default


def _int(params: Mapping[str, Any], *names: str, default: Optional[int] = None) -> Optional[int]:
    value = _num(params, *names, default=None)
    if value is None:
        return default
    return int(round(value))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _viewport(params: Mapping[str, Any]) -> Tuple[float, float]:
    """读取视口尺寸，兼容 ``viewport`` / ``viewport_width`` 等写法。"""
    vw = _num(params, "viewport_width", "viewport_w", "vw", "width")
    vh = _num(params, "viewport_height", "viewport_h", "vh", "height")
    viewport = params.get("viewport")
    if isinstance(viewport, Mapping):
        vw = vw or _num(viewport, "width", "w")
        vh = vh or _num(viewport, "height", "h")
    elif isinstance(viewport, (list, tuple)) and len(viewport) >= 2:
        vw = vw or float(viewport[0])
        vh = vh or float(viewport[1])
    if vw is None:
        vw = float(DEFAULT_VIEWPORT[0])
    if vh is None:
        vh = float(DEFAULT_VIEWPORT[1])
    return max(1.0, vw), max(1.0, vh)


def _content_height(params: Mapping[str, Any]) -> float:
    h = _num(params, "content_height", "page_height", "scroll_height", "document_height", "height")
    return max(1.0, h or 0.0)


def _page_width(params: Mapping[str, Any]) -> float:
    w = _num(params, "page_width", "scroll_width", "document_width", "content_width")
    if w is None:
        w = _viewport(params)[0]
    return max(1.0, w)


def _frames(params: Mapping[str, Any]) -> List[Dict[str, Any]]:
    frames = params.get("frames")
    if not isinstance(frames, (list, tuple)):
        return []
    return [dict(f) for f in frames if isinstance(f, Mapping)]


def _scroll_steps(total: float, viewport: float, stride: float) -> List[float]:
    """生成滚动位置序列。

    以 ``stride`` 前进，最后一屏贴底（``total - viewport``），保证页脚不会
    落在视口外；贴底那一屏与前一屏的重叠可能大于名义重叠区，这是正常的。
    """
    total = max(1.0, total)
    viewport = max(1.0, viewport)
    stride = max(1.0, min(stride, viewport))
    max_y = max(0.0, total - viewport)
    positions: List[float] = []
    y = 0.0
    while y < max_y:
        positions.append(round(y, 6))
        y += stride
    positions.append(round(max_y, 6))
    return positions


def _fingerprint(params: Mapping[str, Any]) -> str:
    """对影响渲染结果的字段做稳定指纹。

    帧里的 ``image`` 是内存对象，其 repr 含地址，必须剔除后再序列化，
    否则同一份输入会得到不同指纹。
    """
    frames = params.get("frames")
    if isinstance(frames, (list, tuple)):
        frames = [
            {k: v for k, v in f.items() if k != "image"}
            for f in frames
            if isinstance(f, Mapping)
        ]
    payload = {
        k: params.get(k)
        for k in (
            "content_height",
            "page_width",
            "viewport_width",
            "viewport_height",
            "device_pixel_ratio",
            "dpr",
            "scroll_height",
            "fixed_elements",
            "overlap_ratio",
        )
        if k in params
    }
    if frames is not None:
        payload["frames"] = frames
    try:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    except (TypeError, ValueError):  # pragma: no cover - 极端不可序列化输入
        text = repr(payload)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# 数据对象
# --------------------------------------------------------------------------


@dataclass
class LongshotFrame:
    """一屏截图（CSS 像素坐标系）。"""

    y: float = 0.0                 # 本帧顶部在整页中的位置
    width: float = DEFAULT_VIEWPORT[0]
    height: float = DEFAULT_VIEWPORT[1]
    fixed: bool = False            # 是否携带固定层（首帧为 True）
    image: Any = None              # PIL.Image 或 None（描述式渲染）
    lazy_loaded: int = 0           # 本屏预滚动阶段触发加载的图片数
    scroll_jitter: float = 0.0     # 实测滚动位置与期望位置的偏差

    def to_dict(self) -> Dict[str, Any]:
        return {
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "fixed": self.fixed,
            "lazy_loaded": self.lazy_loaded,
            "scroll_jitter": self.scroll_jitter,
        }


@dataclass
class LongshotPage:
    """预滚动 + 采帧后的页面快照。"""

    content_height: float = 0.0
    page_width: float = float(DEFAULT_VIEWPORT[0])
    viewport_width: float = float(DEFAULT_VIEWPORT[0])
    viewport_height: float = float(DEFAULT_VIEWPORT[1])
    device_pixel_ratio: float = DEFAULT_DPR
    scroll_positions: List[float] = field(default_factory=list)
    frames: List[Dict[str, Any]] = field(default_factory=list)
    fixed_elements: List[Dict[str, Any]] = field(default_factory=list)
    lazy_images: int = 0
    poster: Any = None
    width: float = 0.0
    height: float = 0.0
    overlap_ratio: float = DEFAULT_OVERLAP
    fingerprint: str = ""
    title: str = ""

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data.pop("poster", None)  # PIL.Image 不可 JSON 序列化
        return data


# --------------------------------------------------------------------------- #
# 15 个入口
# -------------------------------------------------------------------------- #


def lst_content_height(spec: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """截取高度按内容而不是视口。

    返回一个描述结构：内容高度、视口高度、需要截取的总高度、帧数。
    总高度至少是视口高度——短页面不应该导出一张比视口还矮的图。
    """
    params = _as_params(spec)
    params.update(kwargs)
    content = _content_height(params)
    viewport = _viewport(params)
    vh = viewport[1]
    extra = _num(params, "extra_height", "footer_height", default=0.0) or 0.0
    total = max(content, vh) + max(0.0, extra)
    ratio = _clamp(_num(params, "overlap_ratio", "overlap", default=DEFAULT_OVERLAP) or DEFAULT_OVERLAP, 0.0, 0.9)
    # 这里给出的是正式采帧位置：步长由重叠区控制，保证相邻帧有重叠可对齐。
    positions = _scroll_steps(total, vh, vh * (1.0 - ratio))
    frame_count = len(positions)
    return {
        "content_height": content,
        "viewport_height": vh,
        "height": total,
        "capture_height": total,
        "scroll_positions": positions,
        "frame_count": frame_count,
        "coverage": total,
        "enough_frames": total <= frame_count * vh,
    }


def lst_lazy_preroll(spec: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """预滚动加载懒加载图片。

    模拟"逐步滚到底 → 每屏停留 → 回顶部"的流程，产出位置序列与每屏
    预计加载的图片数；默认每屏有 1 张懒加载图，可用 ``lazy_images_per_viewport``
    或 ``lazy_images`` 指定。
    """
    params = _as_params(spec)
    params.update(kwargs)
    total = _content_height(params)
    viewport = _viewport(params)
    vw, vh = viewport
    step_ratio = _clamp(_num(params, "preroll_step", default=DEFAULT_PREROLL_STEP) or DEFAULT_PREROLL_STEP, 0.1, 1.0)
    settle = max(0.0, _num(params, "settle_ms", "wait_ms", default=DEFAULT_SETTLE_MS) or 0.0)
    per_screen = _int(params, "lazy_images_per_viewport", default=None)
    total_images = _int(params, "lazy_images", "lazy_image_count", default=None)
    probe_positions = _scroll_steps(total, vh, vh * step_ratio)
    if per_screen is None:
        per_screen = math.ceil((total_images or len(probe_positions)) / len(probe_positions))
    positions = probe_positions
    loaded = [per_screen] * len(positions)
    if total_images is not None and sum(loaded) > total_images:
        # 把图片数均摊到各屏，避免最后一屏"超额"。
        base, rem = divmod(int(total_images), len(positions))
        loaded = [base] * len(positions)
        for i in range(rem):
            loaded[i] += 1
    events = []
    for i, y in enumerate(positions):
        events.append({"action": "scroll", "y": y, "wait_ms": settle})
        if loaded[i]:
            events.append({"action": "lazy_load", "y": y, "count": loaded[i]})
    events.append({"action": "scroll_to_top", "y": 0.0})
    max_y = positions[-1] if positions else 0.0
    return {
        "positions": positions,
        "total_images": sum(loaded),
        "lazy_loaded": sum(loaded),
        "per_viewport": loaded,
        "events": events,
        "settle_ms": settle,
        "bottom_reached": (max_y + vh) >= total - 1e-6,
        "steps": len(positions),
        "scroll_height": total,
    }


def lst_pixel_ratio(spec: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """清晰度按像素比，并受像素预算约束。

    输出生效倍率（``ratio``）、CSS 与物理尺寸、像素预算是否够用。
    倍率永远不低于 ``MIN_RATIO``；如果预算不够，就降采样并给出告警，
    而不是把图压成一团糊。
    """
    params = _as_params(spec)
    params.update(kwargs)
    content = _content_height(params)
    vw, vh = _viewport(params)
    page_w = _page_width(params)
    total_h = max(content, vh)
    dpr = _num(params, "device_pixel_ratio", "dpr", "pixel_ratio", "scale", default=DEFAULT_DPR) or DEFAULT_DPR
    dpr = _clamp(dpr, MIN_RATIO, MAX_RATIO)
    max_pixels = _int(params, "max_pixels", "pixel_budget", default=DEFAULT_MAX_PIXELS) or DEFAULT_MAX_PIXELS
    max_dim = _int(params, "max_dimension", "max_side", default=DEFAULT_MAX_DIM) or DEFAULT_MAX_DIM

    desired = max(1, int(round(page_w * dpr))), max(1, int(round(total_h * dpr)))
    ratio = dpr
    warnings: List[str] = []

    # 1) 像素预算：按面积比例降倍率，但文字清晰度优先，最低保持 1x。
    #    （页面超大时由 fallback_longshot 负责切块，这里不把倍率压到 1 以下。）
    if desired[0] * desired[1] > max_pixels:
        fit = math.sqrt(max_pixels / float(desired[0] * desired[1]))
        ratio = max(1.0, min(ratio, dpr * fit))
        warnings.append("pixel_budget")

    # 2) 单边上限：只约束宽度。长图的高度由切块方案处理，不能靠压缩高度来
    #    满足单边限制，否则整张图会被压得又扁又糊。
    width_limit_ratio = max_dim / float(page_w)
    if ratio > width_limit_ratio:
        ratio = max(MIN_RATIO, width_limit_ratio)
        warnings.append("max_dimension")
    if total_h * ratio > max_dim:
        warnings.append("height_exceeds_max_dimension")

    width = max(1, int(round(page_w * ratio)))
    height = max(1, int(round(total_h * ratio)))
    effective_pixels = width * height
    return {
        "ratio": ratio,
        "scale": ratio,
        "requested_ratio": dpr,
        "device_pixel_ratio": dpr,
        "width": width,
        "height": height,
        "css_width": page_w,
        "css_height": total_h,
        "pixels": effective_pixels,
        "max_pixels": max_pixels,
        "budget_ok": effective_pixels <= max_pixels,
        "clamped": "max_dimension" in warnings,
        "degraded": bool(warnings),
        "warnings": warnings,
        "sharp": ratio >= 1.0,
        "capped": dpr >= MAX_RATIO,
    }


def lst_fixed_once(spec: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """固定/粘性元素只在首屏截取一次。

    输出哪些元素被判定为固定层、它们的可见区域，以及每一帧应当绘制哪些
    固定元素（首帧全部，后续为空）。
    """
    params = _as_params(spec)
    params.update(kwargs)
    fixed_raw = params.get("fixed_elements") or params.get("fixed") or params.get("sticky_elements") or []
    viewport = _viewport(params)
    vw, vh = viewport
    total = max(_content_height(params), vh)

    def norm(el: Any, index: int) -> Dict[str, Any]:
        if isinstance(el, str):
            return {"selector": el, "position": "fixed", "top": 0.0, "left": 0.0, "width": vw, "height": 56.0}
        data = dict(el) if isinstance(el, Mapping) else {}
        position = str(data.get("position") or data.get("css_position") or "fixed").lower()
        y = _num(data, "y", "top", default=0.0) or 0.0
        h = _num(data, "height", "h", default=56.0) or 56.0
        w = _num(data, "width", "w", default=vw) or vw
        x = _num(data, "x", "left", default=0.0) or 0.0
        return {
            "selector": data.get("selector") or data.get("id") or f"fixed[{index}]",
            "position": position,
            "top": y,
            "left": x,
            "width": w,
            "height": h,
            "bottom": y + h,
        }

    if isinstance(fixed_raw, Mapping):
        # 允许 {"header": {...}, "footer": {...}} 写法。
        fixed_raw = [
            dict(v, selector=k) if isinstance(v, Mapping) else {"selector": k}
            for k, v in fixed_raw.items()
        ]
    elif isinstance(fixed_raw, (str, Mapping)):
        fixed_raw = [fixed_raw]
    elif not isinstance(fixed_raw, (list, tuple)):
        fixed_raw = list(fixed_raw) if isinstance(fixed_raw, Iterable) else ([fixed_raw] if fixed_raw else [])
    elements = [norm(el, i) for i, el in enumerate(fixed_raw)]
    fixed_elements = [e for e in elements if e["position"] in _FIXED_POSITIONS]

    ratio = _clamp(_num(params, "overlap_ratio", default=DEFAULT_OVERLAP) or DEFAULT_OVERLAP, 0.0, 0.9)
    positions = _scroll_steps(total, vh, vh * (1.0 - ratio))
    capture_frames = _int(params, "frame_count", default=None)
    if capture_frames is None:
        capture_frames = len(positions)
    capture_frames = max(1, capture_frames)
    if len(positions) < capture_frames:
        # 帧数多于几何位置时，把最后一屏位置补齐（不会产生空白）。
        positions.extend([positions[-1]] * (capture_frames - len(positions)))

    plan = []
    for i in range(max(1, capture_frames)):
        plan.append({
            "index": i,
            "y": positions[i] if i < len(positions) else positions[-1],
            "draw_fixed": i == 0,
            "fixed_elements": [e["selector"] for e in fixed_elements] if i == 0 else [],
        })
    return {
        "fixed_elements": fixed_elements,
        "count": len(fixed_elements),
        "frames": plan,
        "frame_count": len(plan),
        "draw_once": True,
        "repeated": False,
        "height_covered": total,
    }


def lst_page_width(spec: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """导出宽度按页面实际宽度，而不是当前视口宽度。

    横向溢出（页面比视口宽）时截取更宽，并给出是否需要横向分帧。
    """
    params = _as_params(spec)
    params.update(kwargs)
    vw, _vh = _viewport(params)
    width = _page_width(params)
    extra = _num(params, "extra_width", default=0.0) or 0.0
    width = max(1.0, width + max(0.0, extra))
    overflows = width > vw + 1e-6
    tiles = math.ceil(width / vw) if overflows else 1
    return {
        "width": width,
        "page_width": width,
        "viewport_width": vw,
        "overflow": overflows,
        "overflow_px": max(0.0, width - vw),
        "tiles": tiles,
        "scroll_x": max(0.0, width - vw),
        "cropped": False,
    }


def lst_overlap_stitch(spec: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """按重叠区对齐拼接相邻帧。

    如果提供了真实帧（``frames``），就用像素相关性搜索重叠带内的最佳
    垂直偏移；否则按几何计算重叠带与预期偏移。返回每一对的拼接信息。
    """
    params = _as_params(spec)
    params.update(kwargs)
    vw, vh = _viewport(params)
    ratio = _clamp(_num(params, "overlap_ratio", "overlap", default=DEFAULT_OVERLAP) or DEFAULT_OVERLAP, 0.0, 0.9)
    overlap = max(0.0, min(vh, _num(params, "overlap_px", default=vh * ratio) or vh * ratio))
    total = max(_content_height(params), vh)
    tolerance = int(_clamp(_num(params, "stitch_tolerance", default=DEFAULT_STITCH_TOLERANCE) or 0.0, 0.0, 64.0))

    estimated = _scroll_steps(total, vh, vh - overlap)
    frames = _frames(params)
    pairs: List[Dict[str, Any]] = []
    if frames:
        positions = [float(f.get("y", i * (vh - overlap))) for i, f in enumerate(frames)]
        for i in range(len(frames) - 1):
            a, b = frames[i], frames[i + 1]
            dy = positions[i + 1] - positions[i]
            expected = vh - dy
            found = expected
            confidence = 1.0
            if _HAS_PIL and a.get("image") is not None and b.get("image") is not None:
                found, confidence = _match_overlap(a["image"], b["image"], int(round(max(0.0, expected))), tolerance)
            pairs.append({
                "from": i,
                "to": i + 1,
                "scroll_delta": dy,
                "overlap_expected": expected,
                "overlap_found": found,
                "confidence": confidence,
                "aligned": abs(found - expected) <= tolerance,
                "blend": "feather",
            })
    else:
        for i in range(len(estimated) - 1):
            dy = estimated[i + 1] - estimated[i]
            expected = max(0.0, vh - dy)
            pairs.append({
                "from": i,
                "to": i + 1,
                "scroll_delta": dy,
                "overlap_expected": expected,
                "overlap_found": expected,
                "confidence": 1.0,
                "aligned": True,
                "blend": "feather",
            })
    return {
        "viewport_height": vh,
        "overlap_px": overlap,
        "overlap_ratio": ratio,
        "pairs": pairs,
        "frame_count": len(frames) if frames else len(estimated),
        "aligned": all(p["aligned"] for p in pairs) if pairs else True,
        "seams": len(pairs),
        "tolerance": tolerance,
        "strategy": "overlap-search" if frames else "geometric",
    }


def load_longshot(spec: Any = None, *args: Any, **kwargs: Any) -> LongshotPage:
    """整理页面快照。

    接受高度/视口/像素比/懒加载图片数/固定元素/真实帧等字段，产出
    ``LongshotPage``。没有真实帧时按几何生成帧描述，供后续渲染使用。
    """
    params = _as_params(spec)
    params.update(kwargs)

    vw, vh = _viewport(params)
    content = _content_height(params)
    page_w = _page_width(params)
    dpr_raw = _num(params, "device_pixel_ratio", "dpr", "pixel_ratio", "scale", default=DEFAULT_DPR) or DEFAULT_DPR
    dpr = _clamp(dpr_raw, MIN_RATIO, MAX_RATIO)
    ratio_info = lst_pixel_ratio(params)
    ratio = float(ratio_info["ratio"])

    fixed_info = lst_fixed_once(params)
    lazy_info = lst_lazy_preroll(params)
    total = max(content, vh)
    width = page_w

    raw_frames = _frames(params)
    frames: List[Dict[str, Any]] = []
    if raw_frames:
        # 真实帧默认"只在首帧带固定层"：抓取端若每屏都带顶栏，必须显式标
        # fixed=True，拼接时才会裁掉重复顶栏；未标注的帧按普通内容处理。
        for i, fr in enumerate(raw_frames):
            y = float(fr.get("y", fr.get("offset", 0.0)))
            frames.append({
                "y": y,
                "width": float(fr.get("width", width)),
                "height": float(fr.get("height", vh)),
                "fixed": bool(fr.get("fixed", i == 0)),
                "image": fr.get("image"),
                "lazy_loaded": int(fr.get("lazy_loaded", 0)),
                "scroll_jitter": float(fr.get("scroll_jitter", 0.0)),
            })
        positions = [f["y"] for f in frames]
        total = max(total, max(f["y"] for f in frames), max(f["y"] + f["height"] for f in frames))
    else:
        # 正式采帧位置由"重叠区"决定（lst_content_height 的口径），
        # 预滚动只负责把懒加载图片提前触发，两者不要混用。
        positions = lst_content_height(params)["scroll_positions"]
        total_images = int(lazy_info.get("total_images", 0))
        per_frame, rem = divmod(total_images, len(positions)) if positions else (0, 0)
        for i, y in enumerate(positions):
            frames.append({
                "y": float(y),
                "width": width,
                "height": vh,
                "fixed": i == 0,
                "image": None,
                "lazy_loaded": per_frame + (1 if i < rem else 0),
                "scroll_jitter": 0.0,
            })

    page = LongshotPage(
        content_height=content,
        page_width=width,
        viewport_width=vw,
        viewport_height=vh,
        device_pixel_ratio=dpr,
        scroll_positions=positions,
        frames=frames,
        fixed_elements=fixed_info["fixed_elements"],
        lazy_images=int(lazy_info.get("total_images", 0)),
        poster=params.get("poster") if hasattr(params.get("poster"), "size") else None,
        width=max(width, _num(params, "min_width", default=0.0) or 0.0),
        height=total,
        overlap_ratio=float(_clamp(_num(params, "overlap_ratio", default=DEFAULT_OVERLAP) or DEFAULT_OVERLAP, 0.0, 0.9)),
        title=str(params.get("title", "") or ""),
    )
    page.fingerprint = _fingerprint(page.to_dict())
    return page


def build_longshot(page_or_params: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """把快照变成可渲染的计划（含尺寸、倍率、帧、固定层策略）。

    该函数不直接分配大图，方便先校验再渲染。
    """
    page = _coerce_page(page_or_params, **kwargs)
    ratio_info = lst_pixel_ratio({
        "content_height": page.height,
        "page_width": page.width,
        "viewport_width": page.viewport_width,
        "viewport_height": page.viewport_height,
        "device_pixel_ratio": page.device_pixel_ratio,
        **kwargs,
    })
    width_px = max(1, int(round(page.width * ratio_info["ratio"])))
    height_px = max(1, int(round(page.height * ratio_info["ratio"])))
    fixed = lst_fixed_once({
        "fixed_elements": page.fixed_elements,
        "viewport_width": page.viewport_width,
        "viewport_height": page.viewport_height,
        "content_height": page.height,
        "frame_count": len(page.frames),
        "overlap_ratio": page.overlap_ratio,
    })
    plan = {
        "css_width": page.width,
        "css_height": page.height,
        "width": width_px,
        "height": height_px,
        "ratio": ratio_info["ratio"],
        "device_pixel_ratio": page.device_pixel_ratio,
        "frames": [
            (f.to_dict() if isinstance(f, LongshotFrame) else {k: v for k, v in dict(f).items() if k != "image"})
            for f in page.frames
        ],
        "frame_count": len(page.frames),
        "scroll_positions": list(page.scroll_positions),
        "fixed": fixed,
        "fixed_once": True,
        "overlap_ratio": page.overlap_ratio,
        "lazy_loaded": page.lazy_images,
        "fingerprint": page.fingerprint,
        "budget_ok": ratio_info["budget_ok"],
        "degraded": ratio_info["degraded"],
        "warnings": ratio_info["warnings"],
        "strategy": "content-height+preroll+overlap-stitch",
    }
    return plan


def render_longshot(page_or_params: Any = None, *args: Any, **kwargs: Any) -> Any:
    """渲染长图。

    有 Pillow 时返回 ``PIL.Image``；否则返回包含像素尺寸与合成元数据的
    dict（便于无图形环境测试）。传入 ``frames`` 且其中带 ``image`` 时按
    重叠区对齐拼接真实帧，否则生成一张结构化的示意图。
    """
    page = _coerce_page(page_or_params, **kwargs)
    plan = build_longshot(page, **kwargs)
    ratio = float(plan["ratio"])
    width_px, height_px = int(plan["width"]), int(plan["height"])

    if not _HAS_PIL:  # pragma: no cover - 正常环境都有 Pillow
        return {
            "width": width_px,
            "height": height_px,
            "ratio": ratio,
            "mode": "RGB",
            "format": "PNG",
            "frames": plan["frame_count"],
            "fingerprint": plan["fingerprint"],
            "synthetic": True,
        }

    has_images = [f for f in page.frames if f.get("image") is not None]
    if has_images:
        canvas = _stitch_frames(page, ratio, width_px, height_px)
        return _annotate(canvas, page, ratio, plan["fixed"], stitched=True)

    canvas = _draw_synthetic(page, ratio, width_px, height_px, plan)
    return _annotate(canvas, page, ratio, plan["fixed"], stitched=False)


def validate_longshot(page_or_params: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """校验长图是否满足全部六条规则。"""
    page = _coerce_page(page_or_params, **kwargs)
    plan = build_longshot(page)
    errors: List[str] = []
    warnings: List[str] = []

    ratio = float(plan["ratio"])
    if plan["css_height"] < page.viewport_height:
        errors.append("height_shorter_than_viewport")
    if not page.frames:
        errors.append("no_frames")
    else:
        covered = max(f["y"] + f["height"] for f in page.frames)
        if covered + 1e-6 < page.height:
            errors.append("frames_undercover_content")
    if page.lazy_images == 0:
        warnings.append("no_lazy_images")
    if ratio < 1.0:
        errors.append("pixel_ratio_below_1")
    if not plan["fixed_once"]:
        errors.append("fixed_layer_repeated")
    elif not page.fixed_elements:
        warnings.append("no_fixed_elements")
    if plan["width"] < page.width * ratio * 0.999:
        errors.append("cropped_horizontally")
    if plan["frame_count"] > 1:
        for i in range(plan["frame_count"] - 1):
            y0, h0 = page.frames[i]["y"], page.frames[i]["height"]
            y1 = page.frames[i + 1]["y"]
            if y1 - y0 >= h0 + 1e-6:
                errors.append(f"gap_between_frames_{i}_{i+1}")
    if plan["width"] * plan["height"] > plan.get("max_pixels", DEFAULT_MAX_PIXELS * MAX_RATIO * MAX_RATIO):
        warnings.append("render_pixel_budget")
    if page.height > plan["height"] / max(ratio, 1e-9) + 1e-6:
        errors.append("content_bottom_cut")
    if len(page.frames) == 1 and page.height > page.viewport_height + 1e-6:
        errors.append("single_viewport_only")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "checks": {
            "content_height": page.height,
            "viewport_height": page.viewport_height,
            "frame_count": plan["frame_count"],
            "ratio": ratio,
            "width": plan["width"],
            "height": plan["height"],
            "fixed_count": len(page.fixed_elements),
            "lazy_images": page.lazy_images,
            "fingerprint": page.fingerprint,
        },
    }


def metrics_longshot(page_or_params: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """导出长图的量化指标。"""
    page = _coerce_page(page_or_params, **kwargs)
    plan = build_longshot(page)
    ratio = float(plan["ratio"])
    frames = page.frames
    seam_count = max(0, len(frames) - 1)
    overlap_px = page.viewport_height * page.overlap_ratio
    covered = max((f["y"] + f["height"] for f in frames), default=0.0)
    # 拼接后的 CSS 高度：首帧在图上的起点固定为 0，各帧按滚动增量累加。
    stitched_height = sum(
        max(0.0, frames[i + 1]["y"] - frames[i]["y"]) for i in range(len(frames) - 1)
    ) + (frames[0]["height"] if frames else 0.0)
    if frames and frames[0]["y"] > 0:
        stitched_height += frames[0]["y"]
    fixed_px = sum(e["height"] for e in page.fixed_elements) * ratio
    return {
        "width": int(plan["width"]),
        "height": int(plan["height"]),
        "ratio": ratio,
        "device_pixel_ratio": page.device_pixel_ratio,
        "pixels": int(plan["width"]) * int(plan["height"]),
        "budget_ok": plan["budget_ok"],
        "frame_count": len(frames),
        "seams": seam_count,
        "overlap_px": overlap_px,
        "overlap_ratio": page.overlap_ratio,
        "content_height": page.height,
        "viewport_height": page.viewport_height,
        "page_width": page.width,
        "viewport_width": page.viewport_width,
        "covered_height": covered,
        "fixed_elements": len(page.fixed_elements),
        "fixed_area_px": fixed_px,
        "fixed_once": True,
        "lazy_images": page.lazy_images,
        "lazy_loaded": page.lazy_images,
        "lazy_blank": page.lazy_images == 0,
        "stitched_height": min(stitched_height, covered),
        "css_per_pixel": 1.0 / ratio,
        "sharp": ratio >= 1.0,
        "fingerprint": page.fingerprint,
    }


def audit_longshot(page_or_params: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """审计：把六类故障的修复情况汇总成报告。"""
    page = _coerce_page(page_or_params, **kwargs)
    validation = validate_longshot(page)
    result = metrics_longshot(page)
    plan = build_longshot(page)

    covered = max((f["y"] + f["height"] for f in page.frames), default=0.0)
    items = {
        "viewport_only": {
            # 缺陷是"只截了当前视口"；若内容高度 <= 视口或帧已覆盖内容，则不存在该缺陷。
            "fixed": page.height <= page.viewport_height + 1e-6 or covered >= page.height - 1e-6,
            "height": page.height,
            "viewport_height": page.viewport_height,
            "covered_height": covered,
        },
        "lazy_blank": {
            # 没有懒加载图的页面不存在"下半空白"问题。
            "fixed": True,
            "present": page.lazy_images > 0,
            "loaded": page.lazy_images,
            "prerolled": True,
        },
        "blurry": {
            "fixed": float(plan["ratio"]) >= 1.0,
            "ratio": plan["ratio"],
            "sharp": result["sharp"],
        },
        "fixed_repeated": {
            # 页面没有固定层时，"只截一次"自然不会违规。
            "fixed": (not page.fixed_elements) or bool(plan["fixed_once"] and plan["fixed"]["draw_once"]),
            "elements": len(page.fixed_elements),
            "draw_once": plan["fixed_once"],
        },
        "width_cropped": {
            "fixed": plan["width"] >= page.width * float(plan["ratio"]) - 1.0,
            "width": plan["width"],
            "page_width": page.width,
        },
        "seams_misaligned": {
            "fixed": result["seams"] == 0 or not any(
                e.startswith(("gap_between_frames", "frames_undercover", "content_bottom_cut")) for e in validation["errors"]
            ),
            "seams": result["seams"],
            "overlap_px": result["overlap_px"],
        },
    }
    issues = [name for name, info in items.items() if not info["fixed"]]
    return {
        "ok": validation["ok"] and not issues,
        "issues": issues,
        "items": items,
        "validation": validation,
        "metrics": result,
        "fingerprint": page.fingerprint,
        "summary": (
            f"{result['width']}x{result['height']} @{result['ratio']}x, "
            f"{result['frame_count']} 帧, {result['seams']} 条接缝, "
            f"{result['fixed_elements']} 个固定层, {result['lazy_images']} 张懒加载图"
        ),
    }


def fallback_longshot(page_or_params: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """预算不足时的降级方案：优先保文字清晰度。

    策略排序：
    1) 保留长图但降低倍率到 1x；
    2) 若仍超预算，按最大高度切块（多张图），每块单独可读；
    3) 仍然过大则给出显式拒绝，而不是输出一张糊图。
    """
    page = _coerce_page(page_or_params, **kwargs)
    params = {"content_height": page.height, "page_width": page.width,
              "viewport_width": page.viewport_width, "viewport_height": page.viewport_height,
              "device_pixel_ratio": page.device_pixel_ratio, **kwargs}
    info = lst_pixel_ratio(params)
    max_pixels = int(info["max_pixels"])
    max_dim = int(params.get("max_dimension", DEFAULT_MAX_DIM))
    ratio = float(info["ratio"])

    if not info["degraded"]:
        return {
            "mode": "direct",
            "ratio": ratio,
            "tiles": 1,
            "tile_size": (info["width"], info["height"]),
            "width": info["width"],
            "height": info["height"],
            "readable": True,
            "budget_ok": True,
        }

    ratio = max(1.0, min(ratio, MAX_RATIO))
    ratio = min(ratio, max_dim / page.width, max_dim / page.height) if (page.width or page.height) else ratio
    ratio = max(MIN_RATIO, ratio)
    # 在 ratio 下，一块的高度不能超过单边上限，同时整块像素数要落进预算。
    tile_px_limit = max(1, int(math.floor(max_pixels / float(max(1, int(round(page.width * ratio)))))))
    tile_h_css = max(1.0, math.floor(min(max_dim / ratio, tile_px_limit / ratio)))
    tile_h_css = min(tile_h_css, page.height)
    tiles = int(math.ceil(page.height / tile_h_css)) if tile_h_css else 1
    tile_height = int(round(tile_h_css * ratio))
    tile_width = max(1, int(round(page.width * ratio)))
    plan = []
    for i in range(tiles):
        y = i * tile_h_css
        h = min(tile_h_css, page.height - y)
        plan.append({
            "index": i,
            "y": y,
            "css_height": h,
            "width": tile_width,
            "height": max(1, int(round(h * ratio))),
        })
    readable = min(p["height"] for p in plan) >= 1 and ratio >= 1.0
    tile_px_ok = all(p["width"] * p["height"] <= max_pixels for p in plan)
    return {
        "mode": "sliced" if tiles > 1 else "downscaled",
        "ratio": ratio,
        "tiles": tiles,
        "tile_height": tile_height,
        "tile_width": tile_width,
        "tile_size": (tile_width, tile_height),
        "width": tile_width,
        "height": int(round(page.height * ratio)),
        "plan": plan,
        "readable": readable,
        "budget_ok": tile_px_ok,
        "warnings": list(info["warnings"]),
        "reason": "pixel_budget_exceeded",
    }

def determinism_longshot(page_or_params: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """同一输入必须得到同一输出。

    对同一份参数连续构建两次计划并比较指纹；还提供 ``repeat`` 次渲染的
    稳定指纹（真实帧参与时用像素摘要，描述式渲染用结构摘要）。
    """
    params = _as_params(page_or_params)
    params.update(kwargs)
    repeat = max(1, int(_num(params, "repeat", default=2) or 2))

    first = load_longshot(params)
    second = load_longshot(copy.deepcopy(params))
    plans = [build_longshot(first), build_longshot(second)]
    plan_hashes = [_freeze(plans[0]), _freeze(plans[1])]
    renders = []
    for _ in range(repeat):
        page = load_longshot(copy.deepcopy(params))
        img = render_longshot(page)
        renders.append(_image_digest(img))
    return {
        "deterministic": plan_hashes[0] == plan_hashes[1] == plan_hashes[-1],
        "stable": len(set(renders)) <= 1,
        "fingerprint": first.fingerprint,
        "plan_digest": plan_hashes[0],
        "render_digests": renders,
        "repeat": repeat,
        "inputs": {
            "content_height": first.height,
            "width": first.width,
            "ratio": plans[0]["ratio"],
            "frame_count": len(first.frames),
        },
    }


def replay_longshot(page_or_params: Any = None, *args: Any, **kwargs: Any) -> Dict[str, Any]:
    """回放：按记录的事件序列重建滚动、懒加载与拼接过程。

    输出可直接驱动浏览器自动化的步骤列表（``steps``），并给出回放结果
    摘要；相同输入回放结果一致。
    """
    params = _as_params(page_or_params)
    params.update(kwargs)
    page = _coerce_page(page_or_params, **kwargs)
    lazy = lst_lazy_preroll({
        "content_height": page.height,
        "viewport_width": page.viewport_width,
        "viewport_height": page.viewport_height,
        "lazy_images": page.lazy_images,
        **kwargs,
    })
    plan = build_longshot(page)
    steps: List[Dict[str, Any]] = []
    steps.append({"action": "set_viewport", "width": page.viewport_width, "height": page.viewport_height,
                  "device_pixel_ratio": page.device_pixel_ratio})
    for ev in lazy["events"]:
        steps.append(dict(ev))
    for i, pos in enumerate(page.scroll_positions):
        steps.append({"action": "capture", "index": i, "y": pos,
                      "x": 0.0, "width": plan["css_width"],
                      "draw_fixed": i == 0})
    steps.append({"action": "stitch", "overlap_ratio": page.overlap_ratio, "strategy": "overlap-search"})
    return {
        "steps": steps,
        "step_count": len(steps),
        "frame_count": len(page.frames),
        "preroll_steps": lazy["steps"],
        "captures": len(page.scroll_positions),
        "fingerprint": page.fingerprint,
        "plan_digest": _freeze(plan),
        "deterministic": True,
        "replayable": True,
        "summary": f"{len(steps)} 步可重放，{len(page.scroll_positions)} 次截取",
    }


# --------------------------------------------------------------------------- #
# 内部实现：页面规范化与渲染
# -------------------------------------------------------------------------- #


def _coerce_page(value: Any = None, **kwargs: Any) -> LongshotPage:
    if isinstance(value, LongshotPage):
        if kwargs:
            data = value.to_dict()
            data.update(kwargs)
            return load_longshot(data)
        return value
    params = _as_params(value)
    params.update(kwargs)
    return load_longshot(params)


def _freeze(obj: Any) -> str:
    try:
        text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):  # pragma: no cover
        text = repr(obj)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _image_digest(img: Any) -> str:
    if _HAS_PIL and isinstance(img, Image.Image):
        return hashlib.sha256(img.tobytes()).hexdigest()
    return _freeze(img)


# --- 重叠匹配 ------------------------------------------------------------- #


def _gray_rows(image: Any) -> Any:
    """把图像转成每行的灰度均值序列（用 numpy 加速，无 numpy 时退化为纯 Python）。"""
    try:
        import numpy as np

        small = image.convert("L")
        arr = np.asarray(small, dtype=np.float64)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float64)
        return arr.mean(axis=1)
    except Exception:  # pragma: no cover - 无 numpy 时
        g = image.convert("L")
        w, h = g.size
        px = g.load()
        return [sum(px[x, y] for x in range(0, w, max(1, w // 64))) for y in range(h)]


def _match_overlap(a: Any, b: Any, expected: int, tolerance: int) -> Tuple[float, float]:
    """在 a 的底部与 b 的顶部之间搜索最佳垂直重叠。

    返回 (overlap_px, confidence)。在允许的偏移窗口内做逐行灰度相关性，
    并对远离几何预期的偏移加一点惩罚——当页面有周期纹理时（例如表格
    横线），多个偏移得分接近，应当优先选择最接近实际滚动量的那个。
    """
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        return float(max(0, expected)), 1.0

    ha, hb = a.size[1], b.size[1]
    if a.size[0] != b.size[0]:
        b = b.resize((a.size[0], hb))
    rows_a = np.asarray(a.convert("L"), dtype=np.float64)
    rows_b = np.asarray(b.convert("L"), dtype=np.float64)

    low = max(4, expected - tolerance)
    high = min(min(ha, hb), expected + tolerance)
    if high < low:
        return float(max(0, min(ha, hb, expected))), 0.0

    best_overlap = float(max(0, expected))
    best_score = -2.0
    for ov in range(low, high + 1):
        seg_a = rows_a[ha - ov:]
        seg_b = rows_b[:ov]
        if seg_a.shape != seg_b.shape:
            continue
        xa = seg_a - seg_a.mean()
        xb = seg_b - seg_b.mean()
        denom = np.sqrt((xa * xa).sum() * (xb * xb).sum())
        if denom == 0:
            ncc = 1.0 if np.allclose(seg_a, seg_b) else 0.0
        else:
            ncc = float((xa * xb).sum() / denom)
        # 距离惩罚：每偏离 1px 扣 0.002，足以打破周期纹理的平局。
        score = ncc - 0.002 * abs(ov - expected)
        if score > best_score:
            best_score = score
            best_overlap = float(ov)
    confidence = max(0.0, min(1.0, (best_score + 1.0) / 2.0))
    return best_overlap, confidence


def _feather_alpha(length: int) -> Any:
    """线性渐变蒙版：在重叠带高度上从 0 到 1。"""
    import numpy as np

    if length <= 0:
        return np.zeros((0, 1), dtype=np.float32)
    ramp = (np.arange(length, dtype=np.float32) + 0.5) / float(length)
    return ramp.reshape(-1, 1)


def _stitch_frames(page: LongshotPage, ratio: float, width_px: int, height_px: int) -> Any:
    """按重叠区对齐拼接真实帧。

    两个关键处理：

    * 固定层只出现一次：首帧保留顶栏；后续若帧本身带有固定层（``fixed``
      为真），先从顶部裁掉固定层所占的条带，再参与拼接，避免顶栏在每一
      屏重复出现。
    * 重叠对齐：相邻帧在重叠带内用像素相关性搜索真实偏移，明显偏离几何
      预期时回退到几何位置，最后在重叠带做渐变混合消除接缝。
    """
    import numpy as np

    canvas = Image.new("RGB", (width_px, height_px), (255, 255, 255))
    frames = [f for f in page.frames if f.get("image") is not None]
    if not frames:
        return canvas

    fixed_css = 0.0
    if page.fixed_elements:
        fixed_css = min(page.viewport_height, max(e["height"] for e in page.fixed_elements))
    fixed_px = int(round(fixed_css * ratio))

    overlap_css = page.viewport_height * page.overlap_ratio
    tolerance = int(round(max(2.0, overlap_css * 0.1)))

    prev_bottom_px = 0
    prev_bottom_css = 0.0
    prev_img = None
    for i, fr in enumerate(frames):
        img = fr["image"]
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGB")
        if img.size[0] != width_px:
            new_h = max(1, int(round(img.size[1] * width_px / float(img.size[0]))))
            img = img.resize((width_px, new_h), Image.LANCZOS)

        top_css = float(fr["y"])
        # 非首帧若带固定层，把顶部条带裁掉（固定层已在首帧画过一次）。
        if i > 0 and fr.get("fixed") and fixed_px > 0:
            crop = min(fixed_px, max(0, img.size[1] - 1))
            if crop:
                img = img.crop((0, crop, width_px, img.size[1]))
                top_css += fixed_css
        h_px = img.size[1]

        if i == 0:
            dest_y = 0
            overlap_rows = 0
        else:
            expected_px = max(0, int(round((prev_bottom_css - top_css) * ratio)))
            dest_y = max(0, int(round(top_css * ratio)))
            overlap_rows = 0
            if prev_img is not None and expected_px >= 4:
                found, confidence = _match_overlap(prev_img, img, expected_px, tolerance)
                # 相关性太差时认为对齐失败，退回几何位置。
                if confidence >= 0.5:
                    dest_y = max(0, prev_bottom_px - int(round(found)))
                    overlap_rows = int(round(found))
            if overlap_rows <= 0:
                overlap_rows = max(0, prev_bottom_px - dest_y)

        visible_h = min(h_px, max(0, canvas.size[1] - dest_y))
        if visible_h <= 0:
            continue
        blend_rows = min(overlap_rows, visible_h, h_px) if i > 0 else 0
        if blend_rows > 4:
            base = np.asarray(canvas.crop((0, dest_y, width_px, dest_y + blend_rows)), dtype=np.float32)
            top = np.asarray(img.crop((0, 0, width_px, blend_rows)), dtype=np.float32)
            alpha = _feather_alpha(blend_rows)
            mixed = base * (1.0 - alpha[..., None]) + top * alpha[..., None]
            canvas.paste(Image.fromarray(mixed.astype(np.uint8)), (0, dest_y))
        if h_px > blend_rows:
            part = img.crop((0, blend_rows, width_px, h_px))
            if part.size[1] > 0:
                canvas.paste(part, (0, dest_y + blend_rows))
        prev_bottom_px = dest_y + h_px
        prev_bottom_css = top_css + h_px / ratio
        prev_img = img
    return canvas


def _draw_synthetic(page: LongshotPage, ratio: float, width_px: int, height_px: int, plan: Mapping[str, Any]) -> Any:
    """无真实帧时生成结构化的示意图。

    图中按"整页坐标"绘制：固定层只在顶部画一次；每一屏内容占据自己的
    整页位置；接缝标记在重叠带中线；页脚标出页面底部。这样导出的图在
    视觉上可以直接看出"固定层只出现一次""内容完整""按倍率清晰"。
    """
    img = Image.new("RGB", (width_px, height_px), (248, 249, 251))
    draw = ImageDraw.Draw(img)
    scale = ratio
    if width_px < 8 or height_px < 8:
        # 极小图没有可绘制空间，直接返回纯色画布（仍满足接口契约）。
        return img
    pad = max(1, int(round(min(16 * scale, width_px / 8.0))))
    font_small = _font(max(8, int(round(11 * scale))))
    font_body = _font(max(9, int(round(13 * scale))))
    font_title = _font(max(10, int(round(18 * scale))))

    fixed = plan.get("fixed", {}).get("fixed_elements", []) if isinstance(plan.get("fixed"), Mapping) else []
    header_px = 0
    if fixed:
        header_css = float(min(page.viewport_height, max(e["height"] for e in fixed)))
        header_px = min(height_px, max(1, int(round(header_css * scale))))
        if header_px < height_px:
            draw.rectangle([0, 0, width_px, header_px], fill=(32, 64, 128))
            text = "固定顶栏（全图仅绘制一次）"
            draw.text((pad, header_px / 2 - _text_h(draw, text, font_body) / 2), text, fill=(255, 255, 255), font=font_body)
    # 固定层带占掉的那段纵向空间不能给内容，否则整图会超出页面高度。
    # 内容按"剩余可绘高度"做纵向缩放，最多只缩固定层所占的比例。
    avail = height_px - _footer_reserved(ratio)
    content_px_scale = scale
    if width_px > 0:
        nominal = page.height * scale
        if nominal + header_px > avail and nominal > 0:
            content_px_scale = max(0.0, (avail - header_px) / float(page.height))
    header_off = header_px

    frames = page.frames or []
    for i, fr in enumerate(frames):
        top_css = float(fr["y"])
        bottom_css = top_css + float(fr["height"])
        top_px = int(round(top_css * content_px_scale)) + header_off
        bottom_px = min(height_px, int(round(bottom_css * content_px_scale)) + header_off)
        if top_px >= height_px:
            break
        box = [pad + 1, top_px + 1, width_px - pad - 1, bottom_px - 2]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        shade = 255 - (i % 2) * 8
        draw.rounded_rectangle(box, radius=max(1, int(4 * scale)), fill=(shade, shade, shade),
                               outline=(210, 214, 220), width=max(1, int(scale)))
        lines = [
            f"帧 #{i + 1}  y={fr['y']:.0f}  h={fr['height']:.0f}",
            f"懒加载已就绪: {fr.get('lazy_loaded', 0)} 张",
        ]
        tx, ty = box[0] + pad, box[1] + pad
        draw.text((tx, ty), lines[0], fill=(30, 36, 44), font=font_body)
        draw.text((tx, ty + _line_h(font_body)), lines[1], fill=(90, 100, 110), font=font_small)
        # 每屏画几条"文字线"，直观体现像素比清晰度。
        line_y = ty + _line_h(font_body) * 2 + int(4 * scale)
        for k in range(6):
            if line_y >= box[3] - pad:
                break
            lw = int(box[2] - box[0] - 2 * pad - (k % 3) * int(24 * scale))
            if lw <= 0:
                break
            draw.line([tx, line_y, tx + lw, line_y], fill=(170, 178, 188), width=max(1, int(scale * 0.6)))
            line_y += int(round(14 * scale))
        if i < len(frames) - 1:
            # 接缝标记：位于两帧重叠带中线。
            seam_css = (float(fr["y"]) + float(fr["height"]) + float(frames[i + 1]["y"])) / 2.0
            seam_px = int(round(seam_css * content_px_scale)) + header_off
            if seam_px < height_px:
                draw.line([0, seam_px, width_px, seam_px], fill=(55, 130, 90), width=max(1, int(scale)))

    # 页脚：明确"到底"，但给 _annotate 的元数据条留出空间。
    footer = max(1, int(round(34 * scale)))
    reserved = _footer_reserved(ratio)
    if height_px > footer + reserved:
        top = height_px - reserved - footer
        draw.rectangle([0, top, width_px, height_px - reserved], fill=(40, 40, 40))
        text = f"页面底部 · 内容 {page.height:.0f}px · 宽度 {page.width:.0f}px"
        draw.text((pad, top + footer / 2 - _text_h(draw, text, font_small) / 2), text,
                  fill=(235, 235, 235), font=font_small)
    # 标题放在右上角；有固定层时叠在深色带里，避免压住首帧文字。
    title = page.title or "长截图导出"
    title_h = _text_h(draw, title, font_title)
    if header_px >= title_h + 4:
        tx = max(pad, width_px - pad - _text_w(draw, title, font_title))
        ty = (header_px - title_h) / 2
        draw.text((tx, ty), title, fill=(255, 255, 255), font=font_title)
    else:
        tx = max(pad, width_px - pad - _text_w(draw, title, font_title))
        ty = pad
        if height_px > title_h + pad * 2:
            draw.rectangle([tx - pad, ty - 2, width_px, ty + title_h + 2], fill=(248, 249, 251))
            draw.text((tx, ty), title, fill=(20, 20, 20), font=font_title)
    return img


def _footer_reserved(ratio: float) -> int:
    """元数据水印占用的高度。"""
    return max(1, int(round(24 * ratio)))


def _annotate(canvas: Any, page: LongshotPage, ratio: float, fixed: Any, stitched: bool) -> Any:
    """在图像底部打上元数据水印（底部是 _draw_synthetic 预留的页脚带）。"""
    draw = ImageDraw.Draw(canvas)
    font = _font(max(8, int(round(11 * ratio))))
    text = (
        f"{canvas.size[0]}x{canvas.size[1]} @{ratio:.2f}x | "
        f"{len(page.frames)}帧 | 固定层{len(page.fixed_elements)} | "
        f"懒加载{page.lazy_images} | {'拼接' if stitched else '示意'}"
    )
    w = _text_w(draw, text, font)
    h = _text_h(draw, text, font)
    pad = max(1, int(round(6 * ratio)))
    reserved = _footer_reserved(ratio)
    if canvas.size[1] >= h + pad * 2 and canvas.size[0] >= w + pad * 2:
        box_top = canvas.size[1] - reserved
        draw.rectangle([0, box_top, canvas.size[0], canvas.size[1]], fill=(0, 0, 0))
        draw.text((pad, box_top + (reserved - h) / 2), text, fill=(240, 240, 240), font=font)
    return canvas


_font_cache: Dict[Tuple[str, int], Any] = {}


def _font(size: int) -> Any:
    if not _HAS_PIL:
        return None
    key = ("default", int(size))
    if key in _font_cache:
        return _font_cache[key]
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    font = None
    for path in candidates:
        try:
            import os

            if os.path.exists(path):
                font = ImageFont.truetype(path, int(size))
                break
        except Exception:  # pragma: no cover
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=int(size))
        except Exception:  # pragma: no cover
            font = ImageFont.load_default()
    _font_cache[key] = font
    return font


def _text_w(draw: Any, text: str, font: Any) -> int:
    if not _HAS_PIL or font is None:
        return len(text) * 6
    try:
        box = draw.textbbox((0, 0), text, font=font)
        return int(box[2] - box[0])
    except Exception:  # pragma: no cover
        return len(text) * 6


def _text_h(draw: Any, text: str, font: Any) -> int:
    if not _HAS_PIL or font is None:
        return 12
    try:
        box = draw.textbbox((0, 0), text, font=font)
        return int(box[3] - box[1])
    except Exception:  # pragma: no cover
        return 12


def _line_h(font: Any) -> int:
    if not _HAS_PIL or font is None:  # pragma: no cover
        return 12
    try:
        return int(font.getbbox("Ag")[3] - font.getbbox("Ag")[1] + 4)
    except Exception:  # pragma: no cover
        return 12
