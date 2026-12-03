"""Table 3: parameters, BIS acceptable limits, ideal values, unit weights and plausibility ranges."""
import pandas as pd
from _common import save
from src.paper.forecasting.parameter_forecaster import PARAMETER_STANDARDS, WEIGHTS
from src.paper.preprocessing.audit import PARAM_LIMITS

rows = [{"Parameter": p.replace("_mean", ""), "BIS acceptable limit (Sn)": s["Sn"], "Ideal value": s["Videal"],
         "Unit weight (Wn)": WEIGHTS[p], "Plausibility range": f"{lo}-{hi}"}
        for (p, s), (lo, hi) in zip(PARAMETER_STANDARDS.items(), PARAM_LIMITS.values())]
save(pd.DataFrame(rows), "table_03_parameters")
