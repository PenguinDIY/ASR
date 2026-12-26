import io
import unittest
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app import engine, server


def wav():
    buffer = io.BytesIO()
    sf.write(buffer, np.ones(32000, dtype='float32') * .1, 16000, format='WAV', subtype='PCM_16')
    return buffer.getvalue()


class MemoryPathTest(unittest.TestCase):
    def test_single_vad_and_no_subprocess_or_chunk_files(self):
        model = engine.ASREngine(device='cpu', backend='funasr', vad_dir='.')
        model._target = 'cpu'
        model._model = Mock()
        model._vad_kwargs = {}
        model._model.inference.side_effect = [
            [{'value': [[0, 400], [600, 1600]]}], [{'text': 'one'}], [{'text': 'two'}], [{'value': []}]]
        audio = wav()
        with patch.object(engine, '_engine', model), patch.object(engine, 'rich_text', side_effect=lambda x: x), \
                patch.object(engine.subprocess, 'run', side_effect=AssertionError('unexpected ffmpeg')), \
                patch.object(sf, 'write', side_effect=AssertionError('chunk file')), TestClient(server.app) as client:
            response = client.post('/v1/audio/transcriptions', files={'file': ('input.wav', audio)},
                                   data={'response_format': 'verbose_json'})
            self.assertEqual(response.status_code, 200, response.text)
            result = response.json()
            self.assertEqual(result['text'], 'one two')
            self.assertEqual(result['duration'], 2.0)
            self.assertEqual(result['segments'][1]['start'], .6)
            self.assertEqual(set(result['timing_ms']), {'decode', 'vad', 'inference', 'postprocess', 'total'})
            vad, first, second = model._model.inference.call_args_list
            self.assertIs(vad.kwargs['model'], model._model.vad_model)
            for call, frames in [(first, 6400), (second, 16000)]:
                self.assertNotIn('model', call.kwargs)
                samples = call.kwargs['input']
                self.assertEqual(samples.shape, (frames,))
                self.assertTrue(np.shares_memory(samples, vad.kwargs['input']))
            self.assertEqual(model.transcribe(io.BytesIO(audio))['text'], '')
            model._model.generate.assert_not_called()
            self.assertEqual(model._model.inference.call_count, 4)

    def test_decode_browser_fallback(self):
        data = np.ones(1600, dtype='<f4')
        with patch.object(engine.subprocess, 'run', return_value=Mock(stdout=data.tobytes())) as run:
            self.assertTrue(np.array_equal(engine.decode_audio(io.BytesIO(b'webm')), data))
            run.assert_called_once()
            self.assertEqual(run.call_args.kwargs['input'], b'webm')
