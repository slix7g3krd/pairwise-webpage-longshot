import pytest
import web.longshot as mod

CASES = [
    ("lst_content_height", (1,)),
    ("lst_lazy_preroll", (1,)),
    ("lst_pixel_ratio", (1,)),
    ("lst_fixed_once", (1,)),
    ("lst_page_width", (1,)),
    ("lst_overlap_stitch", (1,)),
    ("load_longshot", (1,)),
    ("build_longshot", (1,)),
    ("render_longshot", (1,)),
    ("validate_longshot", (1,)),
    ("metrics_longshot", (1,)),
    ("audit_longshot", (1,)),
    ("fallback_longshot", (1,)),
    ("determinism_longshot", (1,)),
    ("replay_longshot", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
