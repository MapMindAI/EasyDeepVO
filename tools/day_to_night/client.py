"""Transform one image or a directory, retaining PNG provenance and JSON sidecars."""

import argparse
import io
import json
import sys
from pathlib import Path

import httpx
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.logging_utils import configure_logging, get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--url', required=True, help='Server address, e.g. http://JETSON_HOST:8000')
    parser.add_argument('--prompt', help='Use /v1/edit instead of the day-to-night preset')
    parser.add_argument('--prompt-is-caption', action='store_true', help='Skip expansion of an already expanded prompt')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--maximum-edge', type=int, choices=range(512, 769), default=768, metavar='512..768')
    arguments = parser.parse_args()
    if arguments.prompt_is_caption and not arguments.prompt:
        parser.error('--prompt-is-caption requires --prompt')
    if not arguments.input.exists():
        parser.error('--input does not exist')
    images = (
        [arguments.input]
        if arguments.input.is_file()
        else sorted(
            path
            for path in arguments.input.iterdir()
            if path.is_file() and path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}
        )
    )
    if not images:
        parser.error('No JPEG, PNG or WebP images found')
    arguments.output.mkdir(parents=True, exist_ok=True)
    route = '/v1/edit' if arguments.prompt else '/v1/day-to-night'
    destinations = [arguments.output / f'{path.name}.night.png' for path in images]
    for destination in destinations:
        if destination.exists() or destination.with_suffix('.json').exists():
            raise FileExistsError(f'Refusing to overwrite {destination} or its JSON sidecar')
    with httpx.Client(timeout=3600) as client:
        for path, destination in zip(images, destinations):
            data = {'seed': arguments.seed, 'maximum_edge': arguments.maximum_edge}
            if arguments.prompt:
                data.update(prompt=arguments.prompt, prompt_is_caption=str(arguments.prompt_is_caption).lower())
            with path.open('rb') as source:
                response = client.post(arguments.url.rstrip('/') + route, data=data, files={'image': source})
            response.raise_for_status()
            with Image.open(io.BytesIO(response.content)) as image:
                metadata = json.loads(image.info['day_to_night'])
            metadata['source'] = str(path.resolve())
            destination.write_bytes(response.content)
            destination.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
            logger.info('%s -> %s (%.1f s)', path, destination, metadata['elapsed_seconds'])


if __name__ == '__main__':
    configure_logging()
    main()
