"""Export the four Table 1 expert demonstrations, preserving stored frame orientation."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

DEMOS = [
    (1278, 'bowl_on_cookie_box', 'Bowl on cookie box -> plate'),
    (1280, 'bowl_next_to_plate', 'Bowl next to plate -> plate'),
    (814, 'milk', 'Milk -> basket'),
    (821, 'tomato_sauce', 'Tomato sauce -> basket'),
]


def decode(value):
    if isinstance(value, dict):
        if value.get('bytes') is not None:
            return Image.open(io.BytesIO(value['bytes'])).convert('RGB')
        raise ValueError('Expected embedded image bytes; refusing an external image path')
    return Image.fromarray(np.asarray(value, dtype=np.uint8)).convert('RGB')


def annotated(images, title, frame, total, timestamp, labels):
    width = sum(im.width for im in images)
    height = max(im.height for im in images)
    canvas = Image.new('RGB', (width, height + 48), '#181818')
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 2), title, fill='white')
    draw.text((6, 15), f'Frame {frame + 1}/{total} | t={timestamp:.2f}s', fill='white')
    x = 0
    for im, label in zip(images, labels):
        draw.text((x + 6, 30), label, fill='#9cddff')
        canvas.paste(im, (x, 48))
        x += im.width
    return np.asarray(canvas)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('/root/ContextFlow/datasets/physical-intelligence/libero'))
    parser.add_argument('--output', type=Path, default=Path('/root/ContextFlow/output/expert_demonstrations/table1'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    info = json.loads((args.dataset / 'meta/info.json').read_text())
    fps = info['fps']
    records = []
    for episode, slug, title in DEMOS:
        source = args.dataset / info['data_path'].format(episode_chunk=episode // info['chunks_size'], episode_index=episode)
        rows = pq.read_table(source, columns=['image', 'wrist_image', 'timestamp', 'frame_index', 'episode_index']).to_pylist()
        assert rows and all(int(r['episode_index']) == episode for r in rows)
        assert [int(r['frame_index']) for r in rows] == list(range(len(rows)))
        paths = {view: args.output / f'episode_{episode:06d}_{slug}_{view}.mp4'
                 for view in ['side_by_side', 'external', 'wrist']}
        if any(p.exists() for p in paths.values()):
            raise FileExistsError(f'Output already exists for episode {episode}; choose a new output directory')
        writers = {view: imageio.get_writer(str(path), fps=fps, codec='libx264', quality=9,
                                           macro_block_size=1, pixelformat='yuv420p')
                   for view, path in paths.items()}
        try:
            for i, row in enumerate(rows):
                external, wrist = decode(row['image']), decode(row['wrist_image'])
                timestamp = float(np.asarray(row['timestamp']).reshape(-1)[0])
                writers['side_by_side'].append_data(annotated([external, wrist], title, i, len(rows), timestamp, ['External camera', 'Wrist camera']))
                for view, im in [('external', external), ('wrist', wrist)]:
                    writers[view].append_data(annotated([im], title, i, len(rows), timestamp, [view.title() + ' camera']))
        finally:
            for writer in writers.values():
                writer.close()
        verified = {}
        for view, path in paths.items():
            reader = imageio.get_reader(str(path))
            metadata = reader.get_meta_data()
            decoded_count = sum(1 for _ in reader)
            reader.close()
            assert decoded_count == len(rows), (path, decoded_count, len(rows))
            assert abs(metadata['fps'] - fps) < 0.001
            verified[view] = {'file': path.name, 'decoded_frames': decoded_count, 'bytes': path.stat().st_size}
        record = {'episode_index': episode, 'task': title, 'source': str(source.resolve()),
                  'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                  'frames': len(rows), 'fps': fps, 'duration_seconds': len(rows) / fps,
                  'orientation': 'as stored, no rotation or mirroring', 'videos': verified}
        records.append(record)
        print(json.dumps(record), flush=True)
    (args.output / 'manifest.json').write_text(json.dumps(records, indent=2) + '\n')
    (args.output / 'README.md').write_text(
        '# Table 1 expert demonstrations\n\n'
        'These are dataset expert demonstrations used as context in the formal evaluation, not model rollouts.\n\n'
        'Each episode has side_by_side (external left, wrist right), external, and wrist MP4 files. '
        'All stored frames are preserved in sequence at the dataset rate of 10 FPS, '
        'without rotation, mirroring, interpolation, or trimming. A label band is added above the original images. '
        'H.264 encoding is lossy; consult the Parquet source for original pixels. '
        'Frame numbers displayed are one-based. manifest.json records source hashes and decoded output frame counts.\n'
    )


if __name__ == '__main__':
    main()
