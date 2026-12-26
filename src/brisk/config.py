"""Central configuration: paths, source URLs, field lists."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("BRISK_ROOT", Path(__file__).resolve().parents[2]))
DATA = Path(os.environ.get("BRISK_DATA", ROOT / "data"))
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")

FDIC_API = "https://api.fdic.gov/banks"
FED_FILES = "https://www.federalreserve.gov/supervisionreg/files"
FED_SCENARIO_YEAR = int(os.environ.get("BRISK_SCENARIO_YEAR", 2026))
OCC_EA_CSV = "https://apps.occ.gov/EASearch/Search/ExportToCsv"
NRI_COUNTIES = ("https://services.arcgis.com/XG15cJAlne2vxtgt/arcgis/rest/services/"
                "National_Risk_Index_Counties/FeatureServer/0/query")
FEMA_DECLARATIONS = "https://www.fema.gov/api/open/v2/DisasterDeclarationsSummaries"
CA_AG_BREACHES = "https://oag.ca.gov/privacy/databreach/list-export"
SEC_FTS = "https://efts.sec.gov/LATEST/search-index"
SEC_UA = {"User-Agent": os.environ.get("BRISK_SEC_UA", "brisk-risk-platform research-client")}  # SEC asks for a declared agent; no personal data

# Call-report fields pulled per bank-quarter. Dollar amounts are in $ thousands.
# YTD income items have a quarterly twin ending in Q.
FDIC_FIELDS = """
CERT REPDTE ASSET LIAB DEP DEPDOM DEPUNINS BRO COREDEP VOLIAB EQ INTAN
CHBAL CHBALI FREPO SC SCAF SCHA SCAA SCHF SCPLEDGE TRADE ERNAST
LNLSGR LNLSNET LNLSRES ORE OTHBFHLB OTHBRF FFPUR NTRTIME
LNRE LNRERES LNRECONS LNREMULT LNRENRES LNRENROT LNREAG LNCI LNCON LNCRCD LNAG
NCLNLS NALNLS P3ASSET P9ASSET NTLNLSQ NTREQ
NETINC NETINCQ NIMQ INTINC EINTEXP INTINQ EINTXQ NONII NONIIQ NONIX NONIXQ ELNATQ
ISERCHG IFIDUC IGLTRAD IGLSCA IOTNII EOTHNINT ESAL
RBCT1J RBCT1C RWAJT IDT1CER RBC1AAJ RBC1RWAJ RBCRWAJ
LNRS3LES LNRS3T12 LNRS1T3 LNRS3T5 LNRS5T15 LNRSOV15
LNOT3LES LNOT3T12 LNOT1T3 LNOT3T5 LNOT5T15 LNOTOV15
SCNM3LES SCNM3T12 SCNM1T3 SCNM3T5 SCNM5T15 SCNMOV15
SCPT3LES SCPT3T12 SCPT1T3 SCPT3T5 SCPT5T15 SCPTOV15 SCO3YLES SCOOV3Y
CD3LESS CD3T12S CD1T3S CDOV3S CD3LES CD3T12 CD1T3 CDOV3
OTBFH1L OTBFH1T3 OTBFH3T5 OTBFHOV5
""".split()

INSTITUTION_FIELDS = (
    "CERT NAME CITY STALP CHARTER CHRTAGNT FED_RSSD RSSDHCR NAMEHCR "
    "SPECGRP BKCLASS ACTIVE ASSET ESTYMD ENDEFYMD"
).split()

FAILURE_FIELDS = "CERT NAME FAILDATE COST QBFASSET RESTYPE".split()

# Listed bank holding companies -> substring of FDIC NAMEHCR or bank NAME (upper case, FDIC spelling).
# Acquired banks (CMA, SNV, DFS, CADE) and unmatched WBS are left out.
# shortcut: name matching; replace with an RSSD crosswalk if a ticker mis-maps.
TICKERS = {
    "JPM": "JPMORGAN CHASE", "BAC": "BANK OF AMERICA CORP", "WFC": "WELLS FARGO&COMPANY",
    "C": "CITIGROUP", "USB": "U S BCORP", "PNC": "PNC FINL SERVICES", "TFC": "TRUIST",
    "COF": "CAPITAL ONE FINANCIAL", "GS": "GOLDMAN SACHS GROUP", "MS": "MORGAN STANLEY",
    "SCHW": "CHARLES SCHWAB", "BNY": "BANK OF NY MELLON", "STT": "STATE STREET CORP",
    "FITB": "FIFTH THIRD BCORP", "MTB": "M&T BANK CORP", "HBAN": "HUNTINGTON BANCSHARES",
    "RF": "REGIONS FINANCIAL", "KEY": "KEYCORP", "CFG": "CITIZENS FINANCIAL GROUP",
    "ALLY": "ALLY FINANCIAL", "NTRS": "NORTHERN TRUST CORP", "FCNCA": "FIRST CITIZENS BANCSHARES",
    "ZION": "ZIONS BANCORPORATION, N.A.", "WAL": "WESTERN ALLIANCE",
    "EWBC": "EAST WEST BCORP", "CFR": "CULLEN FROST",
    "PNFP": "PINNACLE FINL PARTNERS", "BOKF": "BOK FINANCIAL",
    "FHN": "FIRST HORIZON", "VLY": "VALLEY NATIONAL BCORP", "FLG": "FLAGSTAR BANK, NATIONAL ASSOCIATION",
    "AXP": "AMERICAN EXPRESS CO", "SYF": "SYNCHRONY FINANCIAL",
    "CBSH": "COMMERCE BANCSHARES", "ONB": "OLD NATIONAL BCORP", "UMBF": "UMB FINANCIAL",
    "WTFC": "WINTRUST FINANCIAL", "COLB": "COLUMBIA BANKING", "BPOP": "POPULAR INC",
    "FNB": "F N B CORP", "ASB": "ASSOCIATED BANC-CORP", "HWC": "HANCOCK WHITNEY",
    "PB": "PROSPERITY BANCSHARES", "SSB": "SOUTHSTATE",
}

# Regulatory constants
CET1_MIN = 0.045          # Basel III minimum
CET1_BUFFER = 0.025       # capital conservation buffer
LEVERAGE_WELL = 0.05      # PCA well-capitalised leverage
CRE_GUIDANCE = 3.0        # CRE / (Tier 1 + ALLL) supervisory threshold (2006 guidance)
CLD_GUIDANCE = 1.0
TAX_RATE = 0.21
