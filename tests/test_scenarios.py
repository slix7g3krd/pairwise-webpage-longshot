"""场景测试：验证长截图六条规则的实现，而不只是接口存在。"""

from PIL import Image, ImageDraw

import web.longshot as m


def _spec(**extra):
    base = {
        "content_height": 4200,
        "viewport_width": 1280,
        "viewport_height": 800,
        "page_width": 1400,
        "device_pixel_ratio": 2.0,
        "lazy_images": 14,
        "fixed_elements": [{"selector": "#topbar", "position": "fixed", "height": 64}],
        "overlap_ratio": 0.15,
    }
    base.update(extra)
    return base


def test_content_height_beats_viewport():
    r = m.lst_content_height(_spec())
    assert r["height"] == 4200
    assert r["frame_count"] > 1
    assert r["scroll_positions"][-1] == 4200 - 800


def test_short_page_is_not_shorter_than_viewport():
    r = m.lst_content_height(_spec(content_height=300))
    assert r["height"] == 800


def test_preroll_reaches_bottom_and_returns_to_top():
    r = m.lst_lazy_preroll(_spec())
    assert r["bottom_reached"] is True
    assert r["total_images"] == 14
    assert r["events"][-1]["action"] == "scroll_to_top"


def test_pixel_ratio_scales_output():
    r = m.lst_pixel_ratio(_spec())
    assert r["ratio"] == 2.0
    assert r["width"] == 2800
    assert r["height"] == 8400


def test_pixel_budget_degrades_but_never_blurs_below_1x():
    r = m.lst_pixel_ratio(_spec(content_height=40000, page_width=3840, device_pixel_ratio=2.0))
    assert r["degraded"] is True
    assert r["ratio"] >= 1.0


def test_fixed_layer_drawn_once():
    r = m.lst_fixed_once(_spec())
    assert r["count"] == 1
    assert r["frames"][0]["draw_fixed"] is True
    assert all(f["draw_fixed"] is False for f in r["frames"][1:])


def test_width_follows_page_not_viewport():
    r = m.lst_page_width(_spec())
    assert r["width"] == 1400
    assert r["overflow"] is True
    assert r["cropped"] is False


def test_validate_reports_all_good():
    r = m.validate_longshot(_spec())
    assert r["ok"] is True and r["errors"] == []


def test_audit_flags_and_metrics():
    r = m.audit_longshot(_spec())
    assert r["ok"] is True and r["issues"] == []
    met = m.metrics_longshot(_spec())
    assert met["covered_height"] == 4200
    assert met["seams"] == met["frame_count"] - 1


def test_render_is_full_content_and_ratio_sized():
    img = m.render_longshot(_spec())
    assert isinstance(img, Image.Image)
    assert img.size == (2800, 8400)


def test_render_stitches_real_frames_with_overlap():
    frames = []
    for y in (0, 680, 1000):
        im = Image.new("RGB", (800, 800), (250, 250, 250))
        d = ImageDraw.Draw(im)
        for row in range(0, 800, 20):
            d.line([(0, row), (800, row)], fill=((y + row) % 255, 90, 120), width=2)
        frames.append({"y": y, "width": 800, "height": 800, "image": im})
    spec = {
        "frames": frames,
        "content_height": 1800,
        "viewport_width": 800,
        "viewport_height": 800,
        "page_width": 800,
        "device_pixel_ratio": 1.0,
    }
    stitch = m.lst_overlap_stitch(spec)
    assert stitch["aligned"] is True
    img = m.render_longshot(spec)
    assert img.size == (800, 1800)


def test_determinism_and_replay():
    d = m.determinism_longshot(_spec())
    assert d["deterministic"] is True and d["stable"] is True
    r = m.replay_longshot(_spec())
    actions = {s["action"] for s in r["steps"]}
    assert {"set_viewport", "scroll", "lazy_load", "capture", "stitch"} <= actions
    assert sum(1 for s in r["steps"] if s["action"] == "capture") == r["captures"]


def test_fallback_slices_within_budget():
    big = _spec(content_height=40000, page_width=3840, viewport_width=1920,
                viewport_height=1080, lazy_images=300)
    fb = m.fallback_longshot(big)
    assert fb["mode"] == "sliced"
    assert fb["budget_ok"] is True
    assert all(p["width"] * p["height"] <= 80_000_000 for p in fb["plan"])


def test_all_entries_accept_no_arguments():
    names = [n for n in dir(m) if n.startswith("lst_") or n.endswith("_longshot")]
    names = [n for n in names if callable(getattr(m, n))]
    for name in names:
        assert getattr(m, name)() is not None
