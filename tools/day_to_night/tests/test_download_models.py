import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.day_to_night import download_models


@pytest.fixture
def hub(monkeypatch):
    entries = [
        SimpleNamespace(rfilename='transformer/config.json', size=100),
        SimpleNamespace(
            rfilename='transformer/model.safetensors', size=200 * 1024**2, lfs=SimpleNamespace(sha256='a' * 64)
        ),
        SimpleNamespace(rfilename='variants/fp8r/model.safetensors', size=1000),
        SimpleNamespace(rfilename='model.safetensors', size=1000),
    ]
    small_downloads = []
    module = SimpleNamespace(
        HfApi=lambda: SimpleNamespace(model_info=lambda *arguments, **keywords: SimpleNamespace(siblings=entries)),
        hf_hub_url=lambda *arguments, **keywords: 'https://huggingface.co/example/weights',
        get_hf_file_metadata=lambda *arguments, **keywords: SimpleNamespace(
            location='https://cdn.example.invalid/weights?signature=private'
        ),
        hf_hub_download=lambda *arguments, **keywords: small_downloads.append((arguments, keywords)),
    )
    monkeypatch.setitem(sys.modules, 'huggingface_hub', module)
    return small_downloads


def test_bf16_selection_checksum_and_private_transfer_input(hub, monkeypatch, tmp_path):
    transfers = []

    def transfer(command, **keywords):
        transfers.append((command, keywords))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(download_models.subprocess, 'run', transfer)
    download_models.download_checkpoint('example/model', 'revision', tmp_path, ['transformer/*'])
    assert hub[0][0] == ('example/model', 'transformer/config.json')
    assert len(hub) == 1
    assert len(transfers) == 1
    command, keywords = transfers[0]
    assert '--check-integrity=true' in command
    assert all('signature' not in argument for argument in command)
    assert 'signature=private' in keywords['input']
    assert f'checksum=sha-256={"a" * 64}' in keywords['input']
    assert 'out=model.safetensors' in keywords['input']
    assert (tmp_path / '.verified_revision').read_text() == 'revision\n'


def test_failed_transfer_does_not_mark_verified(hub, monkeypatch, tmp_path):
    (tmp_path / '.verified_revision').write_text('revision\n')
    monkeypatch.setattr(
        download_models.subprocess, 'run', lambda *arguments, **keywords: SimpleNamespace(returncode=32)
    )
    with pytest.raises(RuntimeError, match='aria2 exit 32') as error:
        download_models.download_checkpoint('example/model', 'revision', tmp_path, ['transformer/*'])
    assert 'signature' not in str(error.value)
    assert not (tmp_path / '.verified_revision').exists()
