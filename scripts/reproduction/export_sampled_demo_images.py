"""Export the eight uniformly sampled demo frames for Table 1 test tasks.

Uses the sampling expression extracted from CustomLeRobotDataset's source.
Exports original dataset pixels before model resizing and vision encoding.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from export_expert_demos import decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('/root/ContextFlow/datasets/physical-intelligence/libero'))
    parser.add_argument('--output', type=Path, default=Path('/root/ContextFlow/artifacts/demo_image_samples'))
    parser.add_argument('--tasks', type=int, nargs='+', default=[35, 36, 25, 28])
    parser.add_argument('--episodes-per-task', type=int, default=1, help='Number of episodes per task; 0 exports all remaining episodes.')
    parser.add_argument('--skip-first', action='store_true', help='Exclude the first episode used by the current test policy.')
    args = parser.parse_args()
    if args.episodes_per_task < 0:
        parser.error('--episodes-per-task must be nonnegative')
    args.output.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[2] / 'src/openpi/training/custom_dataset.py'
    tree = ast.parse(source.read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'load_incontext_demonstration')
    assignment = next(n for n in ast.walk(method) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'frame_positions' for t in n.targets))
    expression = ast.unparse(assignment.value)
    code = compile(ast.Expression(assignment.value), str(source), 'eval')
    info = json.loads((args.dataset / 'meta/info.json').read_text())
    tasks = {r['task_index']: r['task'] for r in map(json.loads, (args.dataset / 'meta/tasks.jsonl').read_text().splitlines())}
    episodes = list(map(json.loads, (args.dataset / 'meta/episodes.jsonl').read_text().splitlines()))
    records = []
    available = {t: sorted(r['episode_index'] for r in episodes if tasks[t] in r['tasks']) for t in args.tasks}
    selected = {}
    for t, ids in available.items():
        candidates = ids[1:] if args.skip_first else ids
        selected[t] = candidates[:args.episodes_per_task] if args.episodes_per_task else candidates
    for task_index, episode in ((t, e) for t, ids in selected.items() for e in ids):
        task = tasks[task_index]
        path = args.dataset / info['data_path'].format(episode_chunk=episode // info['chunks_size'], episode_index=episode)
        table = pq.read_table(path, columns=['image', 'wrist_image', 'timestamp', 'frame_index', 'episode_index', 'task_index'])
        n = len(table)
        positions = eval(code, {'np': np, 'num_frames': n, 'self': SimpleNamespace(num_sample_frames=8)})
        rows = table.take(positions).to_pylist()
        assert [r['frame_index'] for r in rows] == positions.tolist()
        assert all(r['episode_index'] == episode and r['task_index'] == task_index for r in rows)
        folder = args.output / f'task_{task_index:02d}_episode_{episode:06d}'
        folder.mkdir()
        sheet = Image.new('RGB', (8 * 256, 2 * 290 + 42), '#181818')
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 5), task, fill='white')
        draw.text((8, 21), f'Episode {episode} | {n} frames | 8 samples x 2 views | frame indices are zero-based', fill='white')
        samples = []
        for i, row in enumerate(rows):
            timestamp = float(np.asarray(row['timestamp']).reshape(-1)[0])
            files = {}
            for view_i, (key, label) in enumerate([('image', 'External'), ('wrist_image', 'Wrist')]):
                im = decode(row[key])
                assert im.size == (256, 256)
                name = f'{i+1:02d}_frame_{int(positions[i]):04d}_{key}.png'
                im.save(folder / name)
                with Image.open(folder / name) as saved:
                    assert np.array_equal(np.asarray(saved), np.asarray(im))
                files[key] = str((folder / name).relative_to(args.output))
                x, y = i * 256, 42 + view_i * 290
                draw.text((x + 5, y + 4), f'{label} | frame {positions[i]} | {timestamp:.2f}s', fill='white')
                sheet.paste(im, (x, y + 28))
            samples.append({'frame_index': int(positions[i]), 'timestamp_seconds': timestamp, 'files': files})
        sheet_path = folder / 'contact_sheet.png'
        sheet.save(sheet_path)
        records.append({'task_index': task_index, 'task': task, 'episode_index': episode,
                        'total_frames': n, 'fps': info['fps'], 'source': str(path.resolve()),
                        'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'contact_sheet': str(sheet_path.relative_to(args.output)), 'samples': samples})
        print(json.dumps({'task': task_index, 'episode': episode, 'frames': n, 'indices': positions.tolist(), 'sheet': str(sheet_path)}), flush=True)
    manifest = {'sampling_expression': expression, 'sampling_source': str(source), 'sampling_source_line': assignment.lineno,
                'episode_selection': {'order': 'ascending episode index', 'skip_first': args.skip_first, 'episodes_per_task': args.episodes_per_task, 'available_episodes_by_task': available, 'selected_episodes_by_task': selected},
                'pixel_stage': 'Original stored RGB pixels before model resize/vision encoder; no rotation, mirroring or labels on individual PNGs.',
                'views': {'image': 'external camera / base_0_rgb', 'wrist_image': 'wrist camera / left_wrist_0_rgb'},
                'masked_placeholder': 'right_wrist_0_rgb is zero-filled, not a third real camera.', 'demonstrations': records}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.output / 'README.md').write_text('# Sampled demonstration images\n\nEight time indices per episode, two synchronized views per index (16 PNGs).\n\nSampling: `' + expression + '`. Indices are zero-based, endpoints included.\n\nOriginal dataset pixels before model resizing and encoding. Contact sheets have external camera above wrist camera. Individual PNGs have no annotations. See manifest.json for source hashes, frame indices and timestamps.\n')
    with (args.output / 'README.md').open('a') as readme:
        readme.write('\n## Demonstrations\n\n| Task | Episode | Sampled frame indices (zero-based) | Preview |\n| --- | --- | --- | --- |\n')
        for r in records:
            indices = ', '.join(str(s['frame_index']) for s in r['samples'])
            readme.write(f"| {r['task_index']} | {r['episode_index']} | {indices} | [Two views]({r['contact_sheet']}) |\n")



if __name__ == '__main__':
    main()
