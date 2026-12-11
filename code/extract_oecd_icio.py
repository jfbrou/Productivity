"""Extract the domestic industry blocks of the 2025 OECD ICIO tables."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

YEARS = range(1995, 2020)
COUNTRIES = ('CAN', 'USA')
SOURCE = 'https://www.tradeconomics.com/icio/data/tivan/'
LABELS = 'https://webfs-sti.oecd.org/files/STI-PIE/ICIO/2025/ReadMe_ICIO_extended.xlsx'
OUTPUTS = ('https://sdmx.oecd.org/sti-public/rest/data/OECD.STI.PIE,DSD_TIVA_MAINLV@DF_MAINLV,1.1/'
           'PROD.CAN+USA....A?startPeriod=1995&endPeriod=2019&format=csvfile')
FX = ('https://api.worldbank.org/v2/country/CAN/indicator/PA.NUS.FCRF'
      '?date=1995:2019&format=json&per_page=100')


def read_matrix(archive, year):
    """Read the single real, row-major Mata matrix in the icio distribution."""
    name = f'icio_2025_tiva{year % 100:02}.mmat'
    with ZipFile(archive) as source:
        raw = source.read(name)
    if not (raw.startswith(b'MOTOP\x00\x01\x02OBJ') and raw[26:32] == b'MAT\x00\x01R'
            and raw.endswith(b'TAM\x00JBO\x00POTOM\x00')):
        raise ValueError(f'Unrecognized Mata matrix in {name}')
    rows, columns = struct.unpack_from('<QQ', raw, 32)
    if (rows, columns) != (4250, 4760) or len(raw) != 62 + 8 * rows * columns:
        raise ValueError(f'Unexpected 2025 extended ICIO dimensions in {name}')
    return np.frombuffer(raw, dtype='<f8', offset=48, count=rows * columns).reshape(rows, columns)


def extract(archives, labels, outputs, exchange, destination, *, peers=False, hashes=None, countries=None):
    # The official OECD workbook gives the complete ordered 85-by-50 industry axis.
    axes = [pd.read_excel(labels, sheet_name=sheet, header=2, nrows=4250)['Sector code']
            for sheet in ('RowItems', 'ColItems')]
    pd.testing.assert_series_equal(*axes)
    axis = axes[0].str.split('_', n=1, expand=True)
    if axes[0].duplicated().any() or not axis.groupby(0).size().eq(50).all():
        raise ValueError('Invalid ICIO labels')
    published = pd.read_csv(outputs)
    if not (published.UNIT_MULT.eq(6) & published.UNIT_MEASURE.eq('USD')
            & published.MEASURE.eq('PROD') & published.COUNTERPART_AREA.eq('W')).all():
        raise ValueError('Unexpected OECD output series')
    published = published.set_index(['REF_AREA', 'TIME_PERIOD', 'ACTIVITY']).OBS_VALUE.sort_index()
    with open(exchange) as stream:
        _, observations = json.load(stream)
    fx = {int(r['date']): r['value'] for r in observations
          if r['countryiso3code'] == 'CAN' and r['indicator']['id'] == 'PA.NUS.FCRF'}
    if set(fx) != set(YEARS) or not all(np.isfinite(v) and v > 0 for v in fx.values()):
        raise ValueError('Incomplete annual CAD/USD series')
    if countries is not None:
        countries = tuple(countries)
        peers = True
    elif peers:
        from international_industries import ISO
        countries = sorted(ISO.values())
    else:
        countries = COUNTRIES
    expected_hashes = {}
    if hashes:
        with ZipFile(hashes) as reference:
            for line in reference.read('source_sha256.txt').decode().splitlines():
                digest, name = line.split()
                expected_hashes[name] = digest
    manifest, validation = [], []
    with TemporaryDirectory(dir=destination.parent) as tmp:
        archive_out = Path(tmp) / 'blocks.zip'
        with ZipFile(archive_out, 'w', compression=ZIP_DEFLATED) as result:
            for year in YEARS:
                name = f'icio_2025_tiva{year % 100:02}.mmat.zip'
                if archives:
                    path = archives / name
                else:
                    path = Path(tmp) / name
                    urlretrieve(SOURCE + name, path)
                with path.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                if hashes and digest != expected_hashes[name]:
                    raise ValueError(f'Input vintage differs from the bilateral benchmark: {name}')
                manifest.append(f'{digest}  {name}')
                matrix = read_matrix(path, year)
                for country in countries:
                    parts = {'MEX': ('MX1', 'MX2'), 'CHN': ('CN1', 'CN2')}.get(country, (country,))
                    blocks = [np.flatnonzero(axis[0].eq(part)) for part in parts]
                    codes = axis.loc[blocks[0], 1].to_list()
                    if len(codes) != 50 or any(axis.loc[block, 1].to_list() != codes for block in blocks):
                        raise ValueError(f'Incomplete OECD industry axis for {country}')
                    # Combine all supplier-by-buyer pairs, including cross-type domestic sales.
                    sales = pd.DataFrame(sum(matrix[np.ix_(i, j)] for i in blocks for j in blocks),
                                         index=codes, columns=codes)
                    # All intermediate and final sales, including exports and inventory changes.
                    sales['output'] = sum(matrix[i].sum(axis=1) for i in blocks)
                    sdmx_codes = [{'C24A': 'C241_2431', 'C24B': 'C242_2432'}.get(i, i) for i in codes]
                    official = published.loc[country, year].loc[sdmx_codes]
                    if (not np.isfinite(official).all() or not np.isfinite(sales).all().all()
                            or sales.output.sum() <= 0 or official.sum() <= 0):
                        raise ValueError(f'Missing OECD observations for {country}, {year}')
                    if peers:
                        # icio archives predate OECD's January 2026 TiVA revision. Preserve each
                        # internally consistent network and record revisions against published output.
                        revision = np.abs(sales.output.to_numpy() - official.to_numpy())
                        validation.append((country, year, 100 * revision.sum() / official.sum(),
                                           100 * (sales.output.sum() / official.sum() - 1)))
                    else:
                        np.testing.assert_allclose(sales.output, official, rtol=0.0002, atol=0.1,
                                                   err_msg=f'{country} {year}: gross output in USD millions')
                    if (sales.drop(columns='output') < 0).any().any():
                        raise ValueError(f'Negative domestic intermediate flow for {country} {year}')
                    result.writestr(f'{country}{year}.csv', sales.to_csv(index_label='supplier'))
                if not archives:
                    path.unlink()
            if peers:
                revision = pd.DataFrame(validation, columns=['country', 'year', 'abs_revision_pct_output',
                                                             'net_revision_pct_output'])
                result.writestr('tiva_crosscheck.csv', revision.to_csv(index=False))
            result.writestr('cad_per_usd.csv', pd.Series(fx, name='cad_per_usd').sort_index()
                            .to_csv(index_label='year'))
            result.writestr('source_sha256.txt', '\n'.join(manifest) + '\n')
        archive_out.replace(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Destination for the extracted blocks and exchange rates')
    parser.add_argument('--archives', type=Path, help='Directory containing the 25 original icio ZIP files')
    parser.add_argument('--labels', type=Path, help='OECD extended ICIO 2025 ReadMe')
    parser.add_argument('--outputs', type=Path, help='TiVA 2025 PROD data for Canada and the U.S.')
    parser.add_argument('--exchange', type=Path, help='WDI annual Canadian exchange-rate JSON')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--euklems', action='store_true', help='Extract the 30 EU KLEMS economies')
    selection.add_argument('--countries', nargs='+', help='Extract specific OECD country codes')
    parser.add_argument('--reference', type=Path, help='Verify source ZIP hashes against the bilateral extract')
    args = parser.parse_args()
    outputs_url = OUTPUTS
    if args.euklems:
        from international_industries import ISO
        outputs_url = OUTPUTS.replace('CAN+USA', '+'.join(sorted(ISO.values())))
    elif args.countries:
        outputs_url = OUTPUTS.replace('CAN+USA', '+'.join(args.countries))
    with TemporaryDirectory() as work:
        inputs = []
        for path, url, name in [(args.labels, LABELS, 'ReadMe.xlsx'),
                                (args.outputs, outputs_url, 'gross.csv'), (args.exchange, FX, 'exchange.json')]:
            if path is None:
                path = Path(work) / name
                urlretrieve(url, path)
            inputs.append(path)
        extract(args.archives, *inputs, args.output, peers=args.euklems, hashes=args.reference,
                countries=args.countries)
