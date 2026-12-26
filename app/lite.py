"""Private inference subset of the installed FunASR 1.4.29 package, with no global import hooks."""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import re
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

# The upstream __init__ imports every model recursively. Only materialize the
# dependencies of these two inference models, retaining their original sources
# and licences. Missing dependencies or incompatible versions use AutoModel.
_MODULES = """
register utils.amp utils.datadir_writer utils.fbank utils.load_utils utils.postprocess_utils
utils.vad_utils download.file metrics.common metrics.compute_acc losses.label_smoothing_loss
train_utils.device_funcs models.ctc.ctc models.paraformer.search
models.transformer.utils.nets_utils models.transformer.scorers.scorer_interface
models.sense_voice.model models.sense_voice.utils.ctc_alignment
models.fsmn_vad_streaming.encoder models.fsmn_vad_streaming.model
frontends.eend_ola_feature frontends.wav_frontend tokenizer.abs_tokenizer tokenizer.sentencepiece_tokenizer
""".split()
_IMPORT = re.compile(r"^(\s*(?:from|import) +)funasr(?=\.)", re.MULTILINE)
_LOCK = threading.Lock()
_components = None


def components():
    global _components
    with _LOCK:
        if _components is None:
            _components = _load_components()
        return _components


def _load_components():
    dist = importlib.metadata.distribution('funasr')
    if dist.version != '1.4.29':
        raise RuntimeError('Unsupported FunASR version: ' + dist.version)
    original = Path(dist.locate_file('funasr'))
    temp = tempfile.TemporaryDirectory(prefix='asr-lite-')
    root = Path(temp.name)
    name = '_asr_lite_' + root.name.split('-')[-1]
    try:
        for module in _MODULES:
            path = Path(*module.split('.')).with_suffix('.py')
            source = (original / path).read_text(encoding='utf-8')
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(_IMPORT.sub(r'\1' + name, source), encoding='utf-8')
        # No sys.path changes and no replacement of sys.modules['funasr'].
        spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(root)]
        sys.modules[name] = importlib.util.module_from_spec(spec)

        def load(key):
            return importlib.import_module(f'{name}.{key}')

        load('models.fsmn_vad_streaming.encoder')
        return SimpleNamespace(
            temp=temp,
            speech=load('models.sense_voice.model').SenseVoiceSmall,
            vad=load('models.fsmn_vad_streaming.model').FsmnVADStreaming,
            frontend=load('frontends.wav_frontend'),
            tokenizer=load('tokenizer.sentencepiece_tokenizer').SentencepiecesTokenizer,
            postprocess=load('utils.postprocess_utils').rich_transcription_postprocess,
            merge=load('utils.vad_utils').merge_vad,
        )
    except Exception:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + '.'):
                sys.modules.pop(key, None)
        temp.cleanup()
        raise


def _checkpoint(factory, path, device, **options):
    import torch
    weights = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    with torch.device('meta'):
        model = factory(**options)
    model.load_state_dict(weights, strict=True, assign=True)
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError(f'Incomplete checkpoint: {path.name}')
    return model.to(device).eval()


def _settings(root, model, encoder, frontend):
    import yaml
    cfg = yaml.safe_load((root / 'config.yaml').read_text(encoding='utf-8'))
    if (cfg['model'], cfg['encoder'], cfg['frontend']) != (model, encoder, frontend):
        raise ValueError(f'Unsupported model config: {root}')
    if cfg['frontend_conf']['fs'] != 16000:
        raise ValueError('Expected a 16 kHz frontend')
    return cfg


class LocalModel:
    """The subset of AutoModel used by ASREngine and its device mover."""
    def __init__(self, modules, model_dir, vad_dir, device):
        import torch
        root = Path(model_dir)
        cfg = _settings(root, 'SenseVoiceSmall', 'SenseVoiceEncoderSmall', 'WavFrontend')
        if cfg['tokenizer'] != 'SentencepiecesTokenizer':
            raise ValueError('Unsupported tokenizer')
        torch.set_num_threads(4)
        tokens = modules.tokenizer(bpemodel=root / 'chn_jpn_yue_eng_ko_spectok.bpe.model')
        frontend = modules.frontend.WavFrontend(**{**cfg['frontend_conf'], 'cmvn_file': str(root / 'am.mvn')})
        self.kwargs = dict(device=device, frontend=frontend, tokenizer=tokens)
        self.model = _checkpoint(modules.speech, root / 'model.pt', device,
                                 encoder=cfg['encoder'], encoder_conf=cfg['encoder_conf'],
                                 input_size=frontend.output_size(), vocab_size=tokens.get_vocab_size(),
                                 **cfg['model_conf'])
        self.vad_model = self.vad_kwargs = None
        if vad_dir:
            root = Path(vad_dir)
            cfg = _settings(root, 'FsmnVADStreaming', 'FSMN', 'WavFrontendOnline')
            vad_frontend = modules.frontend.WavFrontendOnline(**{**cfg['frontend_conf'], 'cmvn_file': str(root / 'am.mvn')})
            self.vad_kwargs = dict(device=device, frontend=vad_frontend, max_single_segment_time=30000)
            self.vad_model = _checkpoint(modules.vad, root / 'model.pt', device,
                                         encoder=cfg['encoder'], encoder_conf=cfg['encoder_conf'],
                                         **{**cfg['model_conf'], 'max_single_segment_time': 30000})
        self.postprocess = modules.postprocess
        self.merge = modules.merge

    def inference(self, input, model=None, kwargs=None, **params):
        import torch
        options = {**(self.kwargs if kwargs is None else kwargs), **params}
        target = self.model if model is None else model
        with torch.no_grad():
            result, _ = target.inference(data_in=[input], key=['speech'], **options)
        return result
