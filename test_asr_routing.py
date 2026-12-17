"""Offline checks for model=auto routing decisions (no models, no server).

    python test_asr_routing.py
"""
from asr_service import decide_language


def check(name, windows, language, english_only, mixed):
    d = decide_language(windows, english_min_prob=0.85)
    got = (d["language"], d["english_only"], d["mixed_with_english"])
    assert got == (language, english_only, mixed), f"{name}: got {got}, scores {d['scores']}"
    print(f"ok  {name}: {got}")


check("clean English", [[("en", 0.97), ("hi", 0.02)]], "en", True, False)
check("clean Telugu", [[("te", 0.95), ("kn", 0.03)]], "te", False, False)
# English on top but not confident: possibly code-mixed, keep it on the Indic model as Telugu.
check("English-heavy mix", [[("en", 0.62), ("te", 0.33), ("kn", 0.03)]], "te", False, True)
check("Telugu-heavy mix", [[("te", 0.70), ("en", 0.25)]], "te", False, True)
# Long recording: English start, Telugu later -> not English-only.
check("switches partway", [[("en", 0.96)], [("en", 0.93)], [("te", 0.88), ("en", 0.10)]], "te", False, True)
# Unsure but no Indic language really present: decode as English on the Indic model.
check("noisy English", [[("en", 0.70), ("de", 0.01)]], "en", False, False)
print("all routing checks passed")
