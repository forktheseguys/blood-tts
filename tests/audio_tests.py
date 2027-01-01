# SPDX-License-Identifier: Apache-2.0
import hashlib
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

import audio


class Audio(unittest.TestCase):
    def test_scoring(self):
        self.assertEqual(audio.words('We need 24 chairs!'), ['we', 'need', 'twenty', 'four', 'chairs'])
        self.assertEqual(audio.edits('We need 24 chairs.', 'WE need twenty-four chairs!'), 0)
        self.assertEqual(audio.edits('a b c d', 'a x b y d'), 2)
        self.assertEqual(audio.edits('a b c', ''), 3)

    def test_audio_regression(self):
        saved = dict(seconds=1, rms=0.1, clipped=0, sha256='a'*64, transcript='past the gate')
        case = dict(text='Passed the gate.', expected=saved)
        for change, fault in [({'transcript': 'passed gate'}, 'word'),
                              ({'rms': .05}, 'level'), ({'seconds': .5}, 'duration'),
                              ({'clipped': .01}, 'clip')]:
            with self.subTest(fault=fault):
                now = dict(saved, sha256='b'*64, **change)
                self.assertIn(fault, audio.problems(case, now))
        now = dict(saved, sha256='b'*64, transcript='passed the gate')
        self.assertFalse(audio.problems(case, now))

    def test_incomplete_corpus(self):
        rows = audio.fixtures()
        with self.assertRaises(ValueError):
            audio.validate(rows[:-1])
        with self.assertRaises(ValueError):
            audio.judge(rows, [r['expected'] for r in rows[:-1]])

    def test_pcm_metrics_and_cache(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / 'test.wav'
            with wave.open(str(path), 'wb') as f:
                f.setparams((1, 2, 24000, 0, 'NONE', ''))
                f.writeframes(struct.pack('<4h', -32768, 0, 0, 32767))
            record = audio.measure(path, None, lambda wav: 'spoken words')
            self.assertEqual(record['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(record['seconds'], 4 / 24000)
            self.assertAlmostEqual(record['rms'], 0.707096, places=5)
            self.assertEqual(record['clipped'], 0.5)
            self.assertEqual(audio.measure(path, record, self.fail), record)
            stale = dict(record, sha256='0' * 64)
            self.assertEqual(audio.measure(path, stale, lambda wav: 'new')['transcript'], 'new')


def sound(model):
    root = audio.LAB / 'work/audio'
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        path = Path(work) / 'speech.wav'
        audio.check(path, model)
        rows = audio.fixtures()
        # Automatic phrasing must not displace the original long reading.
        long = max(rows, key=lambda row: len(row['text']))
        audio.speak(path, long['voice'], long['text'], model, '--clauses', '1')
        whole = audio.measure(path)
        assert whole['sha256'] != long['expected']['sha256']
        assert not audio.edits(long['text'], whole['transcript']), whole
        print('Unsplit long sentence: exact words from a fresh transcription')
        case = rows[1]
        wrong = 'Please put the bowl by the window.'
        audio.speak(path, case['voice'], wrong, model)
        current = [r['expected'] for r in rows]
        current[1] = audio.measure(path, case['expected'])
        if audio.words(current[1]['transcript']) != audio.words(wrong):
            raise AssertionError(f'Expected the missing word to be audible in ASR: {current[1]}')
        print('Negative control: omit “blue” in case 2')
        with unittest.TestCase().assertRaisesRegex(ValueError, 'word regression: Please put the blue bowl'):
            audio.judge(rows, current)
        print('Missing word rejected: blue')


if __name__ == '__main__':
    if len(sys.argv) == 2:
        sound(sys.argv[1])
    else:
        unittest.main(verbosity=2)
