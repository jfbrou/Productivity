"""Concordance for the 35 industry groups common to the Canadian and U.S. panels."""

# Group, Statistics Canada published industry codes, Elbadri–Vizcaino 44-industry
# IDs, and BEA summary industry codes (including historical and modern variants).
CROSSWALK = [
    ('111-112', '111-112', '1', '111CA'),
    ('113-115', '113 114 115', '2', '113FF'),
    ('211', '211', '3', '211'),
    ('212', '212', '4', '212'),
    ('213', '213', '5', '213'),
    ('221', '221', '6', '22'),
    ('23', '23', '7', '23'),
    ('321', '321', '8', '321'),
    ('327', '327', '9', '327'),
    ('331', '331', '10', '331'),
    ('332', '332', '11', '332'),
    ('333', '333', '12', '333'),
    ('334', '334', '13', '334'),
    ('335', '335', '14', '335'),
    ('336', '336', '15 16', '3361MV 3364OT'),
    ('337', '337', '17', '337'),
    ('339', '339', '18', '339'),
    ('311-312', '311 312', '19', '311FT'),
    ('313-314', '313-314', '20', '313TT'),
    ('315-316', '315-316', '21', '315AL'),
    ('322', '322', '22', '322'),
    ('323', '323', '23', '323'),
    ('324', '324', '24', '324'),
    ('325', '325', '25', '325'),
    ('326', '326', '26', '326'),
    ('41', '41', '27', '42'),
    ('44-45', '44-45', '28', '44RT 441 445 452 4A0'),
    ('48-49', '48-49', '2936', '481 482 483 484 485 486 487OS 493'),
    ('51', '51', '3740', '511 512 513 514'),
    ('52-53', '52-53', '4144 45 46', '521CI 523 524 525 531 HS ORE 532RL'),
    ('54', '54', '4749', '5411 5415 5412OP'),
    ('56', '56', '5152', '561 562'),
    ('71', '71', '5758', '711AS 713'),
    ('72', '72', '59 60', '721 722'),
    ('81', '81', '61', '81'),
]


def concordance(column):
    pairs = [(source, row[0]) for row in CROSSWALK for source in row[column].split()]
    if len(dict(pairs)) != len(pairs):
        raise ValueError('Duplicate industry in crosswalk')
    return dict(pairs)


CANADA_GROUPS = concordance(1)
US_GROUPS = concordance(2)
BEA_GROUPS = concordance(3)


def aggregate_network(flows, output, factors, groups):
    """Sum domestic flows, gross output and factor costs over a common boundary."""
    transactions = flows.groupby(groups).sum().T.groupby(groups).sum().T
    gross = output.groupby(groups).sum()
    costs = factors.groupby(groups).sum()
    expected = {row[0] for row in CROSSWALK}
    if any(set(axis) != expected for axis in (transactions.index, transactions.columns, gross.index, costs.index)):
        raise ValueError('Incomplete common industry coverage in network')
    return transactions, gross, costs
