"""Recover Howard's physical-well trajectories and dated pulse schedules from the archive."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook


STUDY = '10.1371/journal.pcbi.1009104'
COMMIT = 'd854c6524c0a65d705924bc2f9ff69e1c3fee1b8'
# First drug-on is transcribed from the instrument notes, including corrections.
PLATES = {
    'GH1910': ('MCF7', 'Inter-Treatment_Interval_pt1', '2019-04-09 12:30'),
    'GH1911': ('MCF7', 'Inter-Treatment_Interval_pt2', '2019-04-09 12:40'),
    'GH1919': ('BT474', 'Inter-Treatment_Interval_pt1', '2019-07-03 13:00'),
    'GH1920': ('BT474', 'Inter-Treatment_Interval_pt2', '2019-07-03 13:10'),
    'GH1907': ('MDA-MB-231', 'Inter-Treatment_Interval_pt1', '2019-03-31 17:00'),
    'GH1908': ('MDA-MB-231', 'Inter-Treatment_Interval_pt2', '2019-04-07 13:00'),
    'GH1915': ('MCF7', 'Serial_Treatment', '2019-05-22 13:10'),
    'GH2003': ('MDA-MB-231', 'Serial_Treatment', '2020-01-28 13:45'),
}
DOSE_NM = {'MCF7': 75, 'BT474': 35, 'MDA-MB-231': 200}
# GH1920's 18-day clock is recorded in the dated instrument note, outside this table.
INTERVAL_SHEETS = {
    'GH1910': (0, 12, 14, 16), 'GH1911': (2, 4, 6, 8, 10),
    'GH1919': (0, 2, 4, 6, 8), 'GH1920': (10, 12, 14, 16),
    'GH1907': (0, 2), 'GH1908': (4, 6, 8, 10),
}


def hours(later, earlier):
    return (later - earlier).total_seconds() / 3600


def prepare(source, out, clock_source=None, list_missing=False):
    tree = json.loads((source.parent / 'howard-tree.json').read_text(encoding='utf8'))
    assert tree['sha'] == COMMIT
    version = {item['path']: item for item in tree['tree'] if item['type'] == 'blob'}
    receipts = {}

    def location(relative):
        archived = source / relative
        if clock_source and not archived.is_file() and relative.endswith('_conditions.xlsx'):
            return clock_source / relative
        return archived

    if list_missing:
        missing = []
        for plate, (line, protocol, _) in PLATES.items():
            suffixes = ([f'{n}Int' for n in INTERVAL_SHEETS[plate]] if plate in INTERVAL_SHEETS
                        else [f'{n}treat' for n in range(1, 6)])
            for suffix in suffixes:
                relative = f'{line}-Conditions-Data/{plate}_{suffix}_conditions.xlsx'
                if not location(relative).is_file():
                    missing.append({k: version[relative][k] for k in ('path', 'sha', 'size')})
        print(json.dumps({'commit': COMMIT, 'files': missing}, indent=2))
        return

    def book(relative):
        path = location(relative)
        data = path.read_bytes()
        blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
        assert blob == version[relative]['sha'], relative
        receipts[relative] = {'git_blob': blob, 'sha256': hashlib.sha256(data).hexdigest()}
        return load_workbook(path, read_only=True, data_only=True)

    fields = {key: [] for key in ('study', 'line', 'plate', 'well', 'group', 'split',
                                  'dose_nm', 'n_pulses', 'on_h', 'off_h')}
    times, counts, offsets = [], [], [0]
    manifest = {'study': STUDY, 'commit': COMMIT, 'plates': {}, 'menus': []}
    for plate, (line, protocol, initial) in PLATES.items():
        origin = datetime.fromisoformat(initial)
        external = protocol == 'Serial_Treatment'
        rel = f'Raw Data/{line}_{protocol}.xlsx'
        raw = book(rel)
        rows = iter(raw.active.values)
        notes = []
        for row in rows:
            if str(row[1]).lower() == 'elapsed':
                header = row
                break
            if row[0] is not None:
                notes.append(str(row[0]))
        assert plate in notes[0] and any('Green Object Count' in n for n in notes)
        timed = [r for r in rows if isinstance(r[0], datetime)]
        raw.close()
        first_image = timed[0][0]
        time = np.array([hours(r[0], origin) for r in timed])
        assert np.all(np.diff(time) > 0)
        elapsed = np.array([float(r[1]) for r in timed])
        assert np.max(np.abs((time - time[0]) - elapsed)) < .03, rel
        groups = {}
        for column, label in enumerate(header[2:], 2):
            if label is None:
                continue
            match = re.fullmatch(r'(.+?)\s*\(([A-H]\d+)\)', str(label))
            assert match, (rel, label)
            group, well = match.groups()
            groups.setdefault(group, []).append((column, well))
        assert all(len(v) == 12 for v in groups.values())

        def condition_start(which):
            path = f'{line}-Conditions-Data/{plate}_{which}_conditions.xlsx'
            wb = book(path)
            ws = wb.active
            dates = [ws[f'B{i}'].value for i in (3, 6, 9, 12)]
            wb.close()
            n, final_dose, initial_image, elapsed_h = dates
            assert n == 12 and initial_image == first_image, (path, dates, first_image)
            assert abs(hours(final_dose, first_image) - elapsed_h) < 1e-5, path
            return hours(final_dose, origin)

        if external:
            serial_on = [condition_start(f'{i}treat') for i in range(1, 6)]
            assert serial_on[0] == 0 and np.all(np.diff(serial_on) > 48)
        group_manifest = {}
        excluded = {}
        per_group = {}
        for group, columns in groups.items():
            if group == 'STC':
                # The GH1908 plate note calls this an untreated control; the label is ambiguous.
                excluded[group] = 'Ambiguous first exposure in the instrument annotation.'
                continue
            ordinal = int(re.match(r'\d+', group)[0])
            if external:
                if ordinal < 3:
                    excluded[group] = 'Previously tested shallow serial arm.'
                    continue
                assert group == f'{ordinal} Treat'
                on = serial_on[:ordinal]
            elif group == '1 Treat':
                on = [0.0]
            else:
                assert 'Int' in group
                if (plate, ordinal) == ('GH1920', 18):
                    note = next(i for i, s in enumerate(notes) if 'Dosing will start at 1:30 PM' in s)
                    assert '7/22/2019' in notes[note - 1] and '18 day interval group' in notes[note]
                    second = hours(datetime(2019, 7, 22, 13, 30), origin)
                else:
                    second = condition_start(f'{ordinal}Int')
                assert abs(second - 24 * (ordinal + 1)) <= 3, (plate, group, second)
                on = [0.0, second]
            off = np.array(on) + 24.0
            duration_source = ['published 24 h pulse timing'] * len(on)
            if plate == 'GH2003':
                # All five removals are timestamped in this plate's instrument log.
                removal_dates = ['2020-01-29 13:55', '2020-02-01 12:00', '2020-02-04 13:20',
                                 '2020-02-07 13:30', '2020-02-10 20:40'][:len(on)]
                off = np.array([hours(datetime.fromisoformat(t), origin) for t in removal_dates])
                duration_source = ['dated instrument removal'] * len(on)
            if plate == 'GH1919' and ordinal == 2:
                off[1] = hours(datetime(2019, 7, 7, 13, 30), origin)
                duration_source[1] = 'dated instrument removal'
            assert np.all(off > on) and np.all(np.array(on[1:]) >= off[:-1] - 1e-7)
            group_manifest[group] = {'n': len(columns), 'on_h': on, 'off_h': off.tolist(),
                                     'off_source': duration_source}
            per_group[len(on)] = [] if external else None
            for column, well in columns:
                values = np.array([r[column] for r in timed], dtype=float)
                seen = np.isfinite(values)
                assert seen.any() and np.all(values[seen] >= 0), (plate, well)
                observed_time = time[seen]
                trajectory = (STUDY, line, plate, well, group, 'test' if external else 'train',
                              DOSE_NM[line], len(on), [*on, *([np.nan] * (5 - len(on)))],
                              [*off, *([np.nan] * (5 - len(off)))])
                for name, v in zip(fields, trajectory):
                    fields[name].append(v)
                offsets.append(offsets[-1] + len(observed_time))
                times.append(observed_time)
                counts.append(values[seen])
                if external:
                    assert observed_time[0] < -24 and np.any((observed_time < 0) & (observed_time >= -6))
                    per_group[len(on)].append(observed_time)

        manifest['plates'][plate] = {'line': line, 'raw': rel, 'initial_dose': initial,
                                     'first_image': first_image.isoformat(), 'groups': group_manifest,
                                     'excluded': excluded}
        if external:
            for k in (3, 4):
                cut = serial_on[k]
                target = cut + 48.0
                query = per_group[k] + per_group[k + 1]
                pairs = {(t[t < cut][-1], t[np.argmin(abs(t - target))]) for t in query}
                assert len(query) == 24 and len(pairs) == 1, (plate, k, pairs)
                before, after = pairs.pop()
                assert cut - 6 <= before < cut and abs(after - target) <= 3, (plate, k)
                if k + 1 < len(serial_on):
                    assert after < serial_on[k + 1]
                manifest['menus'].append({'plate': plate, 'line': line, 'history_pulses': k,
                    'cut_h': cut, 'horizon_h': 48.0, 'stop_pulses': k, 'redose_pulses': k + 1,
                    'cut_image_h': float(before), 'end_image_h': float(after), 'n_each_arm': 12})

    assert len(set(zip(fields['plate'], fields['well']))) == len(fields['well'])
    assert Counter(fields['split']) == {'train': 312, 'test': 72}
    assert len(manifest['menus']) == 4
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out / 'howard_trajectories.npz', **fields, offset=np.array(offsets),
                        time_h=np.concatenate(times), count=np.concatenate(counts))
    manifest['n_wells'] = dict(Counter(fields['split']))
    manifest['source_files'] = receipts
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                       encoding='utf8')
    print(json.dumps({'n_wells': manifest['n_wells'], 'menus': manifest['menus']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Archived howard directory adjacent to howard-tree.json')
    parser.add_argument('--out', type=Path, default=Path('.'))
    parser.add_argument('--clock-source', type=Path, help='Read-only overlay for missing author condition tables')
    parser.add_argument('--missing-clocks', action='store_true', help='List missing clock workbooks and pinned Git blobs')
    args = parser.parse_args()
    prepare(args.source, args.out, args.clock_source, args.missing_clocks)
