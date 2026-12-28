"""Download only the BF16 Diffusers checkpoint and the separate prompt upsampler."""

import argparse
import fnmatch
import logging
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.logging_utils import configure_logging, get_logger

MODEL_ID = 'black-forest-labs/flux-3-image-klein'
MODEL_REVISION = '3b767ff9b5261d71645e2ec49d87d298d955238d'
UPSAMPLER_ID = 'black-forest-labs/flux-3-image-klein-pup'
UPSAMPLER_REVISION = 'a57899549f8f6f64c6c4d88db30827d496ff76d0'
logger = get_logger(__name__)


def download_checkpoint(model_id, revision, destination, patterns):
    from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_download, hf_hub_url

    (destination / '.verified_revision').unlink(missing_ok=True)
    logger.info('Downloading %s at %s into %s', model_id, revision, destination)
    information = HfApi().model_info(model_id, revision=revision, files_metadata=True)
    for entry in information.siblings:
        if not any(fnmatch.fnmatch(entry.rfilename, pattern) for pattern in patterns):
            continue
        if entry.size < 100 * 1024 * 1024:
            hf_hub_download(model_id, entry.rfilename, revision=revision, local_dir=destination)
            continue
        output = destination / entry.rfilename
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = get_hf_file_metadata(hf_hub_url(model_id, entry.rfilename, revision=revision), token=True)
        logger.info('Downloading and checking %s (%.2f GB)', entry.rfilename, entry.size / 1e9)
        transfer = (
            f'{metadata.location}\n'
            f' dir={output.parent.resolve()}\n'
            f' out={output.name}\n'
            f' checksum=sha-256={entry.lfs.sha256}\n'
        )
        result = subprocess.run(
            [
                'aria2c',
                '--input-file=-',
                '--split=16',
                '--max-connection-per-server=16',
                '--min-split-size=32M',
                '--continue=true',
                '--allow-overwrite=true',
                '--auto-file-renaming=false',
                '--check-integrity=true',
                '--file-allocation=none',
                '--summary-interval=0',
                '--download-result=hide',
                '--quiet=true',
            ],
            input=transfer,
            text=True,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(f'Weight download/checksum failed for {entry.rfilename}: aria2 exit {result.returncode}')
    for partial in (destination / '.cache/huggingface/download').rglob('*.incomplete'):
        partial.unlink()
    (destination / '.verified_revision').write_text(revision + '\n')
    logger.info('Verified %s at %s', model_id, revision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-directory', type=Path, required=True)
    parser.add_argument('--upsampler-directory', type=Path, required=True)
    arguments = parser.parse_args()
    with ThreadPoolExecutor(max_workers=2) as downloads:
        futures = [
            downloads.submit(
                download_checkpoint,
                MODEL_ID,
                MODEL_REVISION,
                arguments.model_directory,
                ['modular_model_index.json', 'transformer/*', 'vae/*', 'text_encoder/*', '*.md'],
            ),
            downloads.submit(
                download_checkpoint, UPSAMPLER_ID, UPSAMPLER_REVISION, arguments.upsampler_directory, ['*']
            ),
        ]
        for future in futures:
            future.result()


if __name__ == '__main__':
    configure_logging()
    logging.getLogger('httpx').setLevel(logging.WARNING)
    main()
