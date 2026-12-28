"""Geographic concepts with outside definitions, used only for scoring. Training never sees them.

Climate concepts come from the Koeppen-Geiger map (Kottek et al. 2006, 0.5 degree grid), the rest from country lists.
"""

import numpy as np
import pandas as pd

CLIMATES = {
    "desert": ["BWh", "BWk"], "hot desert": ["BWh"], "cold desert": ["BWk"], "steppe": ["BSh", "BSk"],
    "rainforest": ["Af", "Am"], "savanna": ["Aw", "As"], "mediterranean": ["Csa", "Csb"],
    "oceanic": ["Cfb", "Cfc"], "humid subtropical": ["Cfa", "Cwa"], "subtropical highland": ["Cwb", "Cwc"],
    "humid continental": ["Dfa", "Dfb", "Dwa", "Dwb"], "subarctic": ["Dfc", "Dfd", "Dwc", "Dwd", "Dsc"], "tundra": ["ET"],
}
COUNTRIES = {
    "drives on left": "GB IE MT CY AU NZ JP IN PK BD LK NP BT TH MY SG ID BN TL PG FJ ZA NA BW ZW ZM MW MZ TZ KE UG LS SZ MU SC "
                      "JM BB TT GY SR BS HK MO IM JE GG WS TO SB KI AG DM GD KN LC VC BM KY VG VI TC AI MS FK MV",
    "cyrillic script": "RU UA BY BG RS MK KZ KG TJ MN ME BA",
    "arabic script": "MA DZ TN LY EG SD MR SA YE OM AE QA BH KW IQ SY JO LB PS IR AF PK EH",
    "spanish speaking": "ES MX GT HN SV NI CR PA CO VE EC PE BO CL AR UY PY CU DO PR GQ",
    "portuguese speaking": "PT BR AO MZ GW CV ST TL",
    "nordic": "SE NO FI DK IS FO AX SJ",
    "sub-saharan africa": "SN GM GN GW SL LR CI ML BF GH TG BJ NE NG CM TD CF GA CG CD AO UG KE TZ RW BI ET ER DJ SO SS MZ MW ZM ZW BW NA ZA LS SZ MG RE MU",
}


def climate_classes(latitude, longitude, table_path):
    """Koeppen-Geiger class at each point. Cells over water take the nearest land cell."""
    from scipy.spatial import cKDTree

    table = pd.read_csv(table_path, sep=r"\s+")
    def unit(lat, lon):
        lat, lon = np.radians(lat), np.radians(lon)
        return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    tree = cKDTree(unit(table["Lat"].to_numpy(), table["Lon"].to_numpy()))
    return table["Cls"].to_numpy()[tree.query(unit(latitude, longitude))[1]]


def make_labels(metadata, table_path):
    """DataFrame of bool columns, one per concept, one row per image."""
    climate = climate_classes(metadata["latitude"].to_numpy(), metadata["longitude"].to_numpy(), table_path)
    labels = {name: np.isin(climate, classes) for name, classes in CLIMATES.items()}
    labels |= {name: metadata["unique_country"].isin(codes.split()).to_numpy() for name, codes in COUNTRIES.items()}
    return pd.DataFrame(labels)
