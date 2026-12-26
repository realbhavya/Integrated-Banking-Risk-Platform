import pandas as pd
import pytest
import requests

from brisk import insights, narrate
from brisk.glossary import GLOSSARY, tip

LABELS = {"credit": "Credit", "liquidity": "Liquidity"}


def _bank(**kw):
    b = {"composite_score": 40.0, "peer_group": "g", "pd_4q": 0.001, "anomaly_pctile": 10.0, "anomaly_drivers": "",
         "credit_score": 30.0, "liquidity_score": 20.0}
    return pd.Series({**b, **kw})


def _call(b, hist=None, cps=None, fc=None, peers=None, details=None):
    hist = hist if hist is not None else pd.DataFrame({"REPDTE": pd.date_range("2025-03-31", periods=5, freq="QE"),
                                                       "composite_score": [40.0] * 5})
    cps = cps if cps is not None else pd.DataFrame(columns=["series", "REPDTE", "risky"])
    fc = fc if fc is not None else pd.DataFrame(columns=["target", "current", "forecast"])
    peers = peers if peers is not None else pd.DataFrame({"pd_4q": [0.001, 0.001, 0.001]})
    return insights.bank_insights(b, hist, cps, fc, peers, details or {}, LABELS)


def test_benign_bank_has_no_high_signal():
    assert {i["severity"] for i in _call(_bank())} == {"Info"}


def test_elevated_domain_and_pd_fire():
    out = _call(_bank(composite_score=80.0, credit_score=90.0, pd_4q=0.05), details={"credit": pd.Series({"npl_ratio": 0.04})})
    text = " ".join(i["headline"] + i["evidence"] for i in out)
    assert out[0]["severity"] == "High" and "Credit" in text and "4.00%" in text and "50.0x" in text


def test_every_glossary_entry_is_complete():
    assert all(len(v) == 4 and all(v) for v in GLOSSARY.values()) and tip("cet1")


INS = [{"severity": "High", "headline": "Capital scores 76", "evidence": "Riskier than 76% of peers.", "action": ""}]


def test_narrate_without_key_falls_back_and_says_so():
    text, src, note = narrate.narrate(INS, "defs", "OpenAI", "", "")
    assert src == "rules" and "no API key" in note and "Capital scores 76" in text


def test_narrate_rejects_invented_numbers(monkeypatch):
    monkeypatch.setattr(narrate, "_call", lambda *a: "Capital is weak at 76 and failure risk is 12%.")
    _, src, note = narrate.narrate(INS, "defs", "OpenAI", "m", "k")
    assert src == "rules" and "not in the data" in note


def test_narrate_accepts_grounded_reply_and_survives_http_error(monkeypatch):
    monkeypatch.setattr(narrate, "_call", lambda *a: "Capital scores 76, riskier than 76% of peers.")
    assert narrate.narrate(INS, "defs", "OpenAI", "m1", "k")[1] == "llm"

    def boom(*a):
        r = requests.Response()
        r.status_code = 401
        raise requests.HTTPError(response=r)
    monkeypatch.setattr(narrate, "_call", boom)
    _, src, note = narrate.narrate(INS, "defs", "OpenAI", "m2", "bad")
    assert src == "rules" and "rejected" in note


def test_model_insights_flags_drift():
    psi = pd.DataFrame({"feature": ["a", "b"], "psi": [0.9, 0.01], "reference": ["<= 2025", "<= 2025"]})
    sens = pd.DataFrame({"param": ["base", "x", "x"], "setting": ["base", "low", "high"], "system_multiplier": [1.0, 0.9, 1.3]})
    out = insights.model_insights(psi, sens, pd.DataFrame(columns=["pd_pctile"]))
    assert "1 model inputs have drifted" in out[0]["headline"] or "1 model inputs" in " ".join(i["headline"] for i in out)


def test_llm_reply_with_unsupported_causal_claim_is_rejected(monkeypatch):
    monkeypatch.setattr(narrate, "_call", lambda *a, **k: "Risk is 40 because management is weak.")
    ins = [{"severity": "Info", "headline": "Score 40", "evidence": "Peer median is 50.", "action": ""}]
    text, src, note = narrate.narrate(ins, "", "Anthropic", "m", "k")
    assert src == "rules" and "because" in note


def test_anomaly_insight_says_rank_by_construction():
    out = _call(_bank(anomaly_pctile=97.0, anomaly_drivers="npl_ratio"))
    assert any("by construction" in i["evidence"] for i in out)
