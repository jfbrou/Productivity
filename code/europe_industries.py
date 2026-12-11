"""Broad market industries available in the EU KLEMS growth accounts and OECD IOTs."""

import numpy as np

from bilateral_industries import CROSSWALK, aggregate_network
from industry_accounts import network_weights

# Retain the original 35 North American groups, combining activities before solving.
# K+L absorbs the pooled North American FIRE group. J+M keeps computer programming
# together despite its classification in information (NACE) or professional services (NAICS).
EU_GROUPS = {
    'A': '111-112 113-115', 'B': '211 212 213',
    'C': '311-312 313-314 315-316 321 322 323 324 325 326 327 331 332 333 334 335 336 337 339',
    'D-E': '221', 'F': '23', 'G': '41 44-45', 'H': '48-49', 'I': '72',
    'J+M': '51 54', 'K+L': '52-53', 'N': '56', 'R-S': '71 81',
}
NORTH_TO_EU = {code: group for group, members in EU_GROUPS.items() for code in members.split()}
assert set(NORTH_TO_EU) == {row[0] for row in CROSSWALK}

OECD_SECTIONS = {section: group for group, sections in {
    'A': 'A', 'B': 'B', 'C': 'C', 'D-E': 'DE', 'F': 'F', 'G': 'G', 'H': 'H',
    'I': 'I', 'J+M': 'JM', 'K+L': 'KL', 'N': 'N', 'R-S': 'RS',
}.items() for section in sections}


def national_weight_pair(year, flows, output, costs):
    selected = sorted(NORTH_TO_EU)
    fine = network_weights(flows, output, costs, selected)
    grouped, gross, factors = aggregate_network(flows, output, costs, NORTH_TO_EU)
    np.testing.assert_allclose(grouped.sum().sum(), flows.loc[selected, selected].sum().sum())
    np.testing.assert_allclose(gross.sum(), output.loc[selected].sum())
    np.testing.assert_allclose(factors.sum(), costs.loc[selected].sum())
    coarse = network_weights(grouped, gross, factors, sorted(EU_GROUPS))
    return {'year': year, 'national_35': fine.capital, 'national_europe': coarse.capital}
