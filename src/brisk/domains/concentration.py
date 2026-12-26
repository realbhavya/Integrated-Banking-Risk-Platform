"""Concentration risk: CRE and construction exposure vs the 2006 interagency CRE guidance
(CRE > 300% or CLD > 100% of Tier 1 + ALLL) and loan-book HHI across 8 categories."""
import pandas as pd

from .. import lake
from ..config import CLD_GUIDANCE, CRE_GUIDANCE
from . import score

SPEC = {"cre_to_cap": True, "cld_to_cap": True, "loan_hhi": True}


def run() -> pd.DataFrame:
    g = lake.read("gold", "features")
    out = g[["CERT", "REPDTE", "peer_group", "cre_to_cap", "cld_to_cap", "loan_hhi",
             "mix_res", "mix_cld", "mix_multi", "mix_nonres", "mix_farm", "mix_ci", "mix_cons", "mix_other"]].copy()
    out["cre_flag"] = out["cre_to_cap"] > CRE_GUIDANCE
    out["cld_flag"] = out["cld_to_cap"] > CLD_GUIDANCE
    out["score"] = score(out, SPEC)
    lake.write(out.drop(columns="peer_group"), "gold", "risk_concentration")
    return out
