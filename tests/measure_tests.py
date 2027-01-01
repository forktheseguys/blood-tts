# SPDX-License-Identifier: Apache-2.0
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path('tools').resolve()))
import calibrate
import measure


def fake(mode):
    return [sys.executable, 'tests/fake_program.py', mode]


class Measurement(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / 'result.json'

    def test_time_and_producer_ignore_parent_decimal_locale(self):
        marker = self.out.with_suffix('.locale')
        with patch.dict(os.environ, LC_ALL='de_DE.UTF-8', MARKER=str(marker)):
            row = measure.capture(fake('locale'), 'text', None)
            self.assertEqual(os.environ['LC_ALL'], 'de_DE.UTF-8')
        self.assertNotIn('error', row)
        self.assertEqual(marker.read_text().strip(), 'C')
        self.assertGreaterEqual(row['cpu_ms'], 0)
        self.assertGreater(row['rss_bytes'], 0)

    def test_interrupt_stops_the_whole_measured_group(self):
        cmd = shlex.join(fake('block'))
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            with self.subTest(signal=sig):
                marker = self.out.with_suffix(f'.{sig}')
                with subprocess.Popen([sys.executable, 'tools/measure.py', '-o', self.out, cmd, cmd],
                                      env=dict(os.environ, MARKER=str(marker))) as runner:
                    try:
                        # Send the signal only to the runner, once the producer is waiting.
                        deadline = time.monotonic() + 60
                        while time.monotonic() < deadline:
                            if marker.exists() and marker.stat().st_size:
                                break
                            self.assertIsNone(runner.poll())
                            time.sleep(.02)
                        group = int(marker.read_text())
                        runner.send_signal(sig)
                        self.assertNotEqual(runner.wait(timeout=60), 0)
                        deadline = time.monotonic() + 60
                        while time.monotonic() < deadline:
                            try:
                                os.killpg(group, 0)
                            except (ProcessLookupError, PermissionError):
                                # macOS can return EPERM while reaping the ended group.
                                break
                            time.sleep(.02)
                        else:
                            self.fail(f'measured group survived {sig.name}')
                    finally:
                        marker.unlink(missing_ok=True)  # releases the fake even on failure
                        if runner.poll() is None:
                            runner.kill()

    def test_split_output_and_wav_header_are_timed_separately(self):
        for mode in ('raw', 'wav'):
            with self.subTest(mode=mode):
                row = measure.capture(fake(mode), 'text', None)
                self.assertNotIn('error', row)
                self.assertGreaterEqual(row['first_pcm_ms'], 29)
                # The OS may deliver multiple writes together if we're descheduled.
                self.assertGreaterEqual(row['whole_ms'], 69)
                self.assertLessEqual(row['first_byte_ms'], row['first_pcm_ms'])
                if mode == 'raw':
                    self.assertEqual(row['first_pcm_ms'], row['first_byte_ms'])
                self.assertEqual(row['samples'], 242)
                self.assertEqual(row['onset'], 240)
                self.assertAlmostEqual(row['audible_ms'] - row['first_pcm_ms'], 10)
                self.assertGreater(row['rss_bytes'], 0)
                self.assertGreaterEqual(row['cpu_ms'], 0)

    def test_time_units_and_exit_after_final_output(self):
        # One write, then EOF, then exit. Use distinct clock ticks instead of
        # an upper bound on the time a busy Mac takes to schedule a producer.
        popen = subprocess.Popen

        def producer(argv, **kwargs):
            self.assertEqual(argv, ['/usr/bin/time', '-l', 'program', 'text'])
            return popen([sys.executable, '-c',
                          'import os; os.write(1, b"ab"); os.write(2, b"0.12 user 0.03 sys\\n123456 maximum resident set size")'],
                         **kwargs)

        ticks = [1_000_000_000, 1_030_000_000, 1_040_000_000, 1_090_000_000]
        with patch.object(subprocess, 'Popen', producer), patch.object(time, 'perf_counter_ns', side_effect=ticks):
            row = measure.capture(['program'], 'text', None)
        self.assertEqual(row['first_byte_ms'], 30)
        self.assertEqual(row['whole_ms'], 90)
        self.assertEqual(row['rss_bytes'], 123456)
        self.assertEqual(row['cpu_ms'], 150)

    def test_header_delivery_does_not_count_as_the_first_pcm_chunk(self):
        data = struct.pack('<4sI8sIHHIIHH4sIhh', b'RIFF', 40, b'WAVEfmt ', 16,
                           1, 1, 24000, 48000, 2, 16, b'data', 4, 0, -32768)
        result = measure.sound_metrics({}, data, [(44, 2), (46, 31), (48, 71)])
        self.assertEqual(result['first_pcm_ms'], 31)
        self.assertAlmostEqual(result['audible_ms'], 31 + 1/24)

    def test_no_sound_or_crash_fails_and_is_saved(self):
        for mode, reason in [('crash', '17'), ('empty', 'empty'), ('silent', 'silent')]:
            with self.subTest(mode=mode):
                data = measure.collect([fake(mode), fake('raw')], self.out, lambda: 10)
                row, = data['samples']
                self.assertEqual(row['status'], 'failed')
                self.assertIn(reason, row['error'])
                self.assertEqual(json.loads(self.out.read_text()), data)

    def test_output_rejected_before_launch(self):
        marker = self.out.with_suffix('.marker')
        cmd = shlex.join(fake('raw'))
        for invalid in [self.out.parent, self.out / 'nonexistent' / 'file']:
            p = subprocess.run([sys.executable, 'tools/measure.py', '-o', invalid, '--budget', '1', cmd, cmd],
                               capture_output=True, text=True, env=dict(os.environ, MARKER=str(marker)))
            self.assertNotEqual(p.returncode, 0)
            self.assertIn(str(invalid), p.stderr)
            self.assertNotIn('Traceback', p.stderr)
            self.assertFalse(marker.exists())

    def test_minimum_runs(self):
        cmd = shlex.join(fake('raw'))
        p = subprocess.run([sys.executable, 'tools/measure.py', '-o', self.out, '--budget', '0',
                            '--runs', '29', cmd, cmd], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn('at least 30 runs', p.stderr)

    def test_budget_cutoff_is_not_a_valid_sample(self):
        with patch.object(measure, 'capture', return_value={'incomplete': 'budget'}):
            recorded = measure.collect([['a'], ['b']], self.out, lambda: 10)
        self.assertEqual(recorded['summary']['A/short']['incomplete'], 1)
        self.assertFalse(recorded['complete'])
        self.assertNotIn('whole_ms', recorded['summary']['A/short'])

    def test_budget_reports_partial_counts(self):
        cmd = shlex.join(fake('raw'))
        p = subprocess.run([sys.executable, 'tools/measure.py', '-o', self.out, '--budget', '0', cmd, cmd],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn('0 valid', p.stdout)
        self.assertIn('budget', p.stdout)
        recorded = json.loads(self.out.read_text())
        self.assertFalse(recorded['complete'])
        reference = json.loads(measure.KERNELS.read_text())
        expected = reference['best_ns'] if reference['calibration'] == recorded['calibration'] else None
        self.assertEqual(recorded['known_best_ns'], expected)

    def test_parallel_calibration_not_a_single_core_surrogate(self):
        # Single-core time may be unchanged while total capacity collapses.
        # A barrier ensures several independent workers must actually run.
        n = min(4, os.cpu_count())
        first = threading.Barrier(n, timeout=30)
        threads = set()
        original = calibrate.work

        def work(index):
            name = threading.get_ident()
            if name not in threads:
                threads.add(name)
                if len(threads) <= n:
                    first.wait()
            return original(index)

        with patch.object(calibrate, 'work', work):
            with calibrate.probe() as sample:
                self.assertGreater(sample(), 0)
        self.assertGreaterEqual(len(threads), n)

    def test_earlier_samples_survive_interruption(self):
        calls = iter([100, 100, 100])
        with self.assertRaises(StopIteration):
            measure.collect([fake('raw'), fake('wav')], self.out, lambda: next(calls))
        record = json.loads(self.out.read_text())
        self.assertEqual(record['samples'][0]['onset'], 240)
        self.assertFalse(record['complete'])

    def test_balanced_pairs_reclassify_both_brackets_and_exclude_slow_crash(self):
        trace = []
        # Six warmups, then: retrospectively too slow, at the exact limit,
        # slow only before, slow crash only after; then all unobstructed.
        readings = iter([110] * 12 + [110, 116, 115, 115, 240, 100, 100, 240])

        def clock():
            trace.append('probe')
            return next(readings, 100)

        def run(cmd, text, deadline):
            trace.append(cmd[0])
            index = len(trace) // 3
            if index == 9:
                return {'error': 'crash'}
            frames = {'short': 2, 'medium': 6, 'long': 15}[key[text]] * 24000
            return dict(samples=frames, first_byte_ms=1000 if index < 7 or index == 8 else 5,
                        first_pcm_ms=5, audible_ms=7, whole_ms=20 + frames / 2400,
                        cpu_ms=10, rss_bytes=100)

        key = {v: k for k, v in measure.TEXTS.items()}
        with patch.object(measure, 'capture', run):
            result = measure.collect([['a'], ['b']], self.out, clock)
        rows = result['samples']
        self.assertEqual(trace, ['probe', 'a', 'probe', 'probe', 'b', 'probe'] * (len(rows)//2))
        self.assertEqual([r['status'] for r in rows[:10]], ['warm-up'] * 6 +
                         ['not judged', 'valid', 'not judged', 'not judged'])
        self.assertTrue(result['complete'])
        self.assertEqual(len(result['summary']), 6)
        for group in result['summary'].values():
            self.assertGreaterEqual(group['valid'], 30)
            self.assertEqual(group['failed'], 0)
            self.assertEqual(group['first_byte_ms'], [5, 5])
        self.assertEqual(result['start_ms'], {'A': 20, 'B': 20})
        self.assertEqual(json.loads(self.out.read_text()), result)
        # One slow A/short and one valid: even a single leaked observation
        # changes both statistics here, unlike one outlier among thirty.
        partial = dict(result, samples=rows[:14])
        measure.summarize(partial)
        self.assertEqual(partial['summary']['A/short']['first_byte_ms'], [5, 5])

    def test_loaded_from_the_start_uses_known_parallel_baseline(self):
        # Even a whole session at constant 2.4x load must not reset its baseline.
        readings = iter([240] * 40 + [100, 100])
        with patch.object(measure, 'capture', side_effect=lambda *args: {'error': 'crash'}):
            data = measure.collect([['a'], ['b']], self.out, lambda: next(readings), known=100)
        self.assertEqual([r['status'] for r in data['samples']], ['not judged'] * 20 + ['failed'])
        for g in data['summary'].values():
            self.assertEqual(g['valid'], 0)
            self.assertNotIn('whole_ms', g)

    def test_statistics(self):
        self.assertEqual(measure.stats(list(range(20, 0, -1))), [10.5, 19])

    def test_missing_lab_dependency_names_file(self):
        real = Path(os.environ['BLOOD_TTS_LAB'])
        root = self.out.parent
        for stage in ['lint', 'tests', 'check']:
            self.missing(root, stage, 'py/venv/bin/python')
        (root / 'py').symlink_to(real / 'py')
        # Mirror only the model and KittenML files, omitting a dependency at a time.
        for part in ('model/kitten', 'sources/KittenTTS/kittenml'):
            for path in (real / part).rglob('*'):
                if path.is_file() and '__pycache__' not in path.parts:
                    link = root / path.relative_to(real)
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(path)
        for rel in ['model/kitten/vocab.json', 'model/kitten/g2p/g2p_bart_en_us/model.safetensors',
                    'sources/KittenTTS/kittenml/kittentts2_tiny/networks/istftnet_mini_2.py',
                    'sources/KittenTTS/kittenml/kittentts2_tiny/frontend/english.py']:
            (root / rel).unlink()
            self.missing(root, 'check', rel)
            (root / rel).symlink_to(real / rel)

    def test_missing_spacy_model_files(self):
        # The top-level Python package can be intact while its pipeline is not.
        # Mirror the venv with links so each omission affects only this test.
        real = Path(os.environ['BLOOD_TTS_LAB'])
        root = self.out.parent
        site = Path(f'py/venv/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages')
        package = site / 'en_core_web_sm'
        for rel in ('model/kitten', 'sources/KittenTTS', 'py/venv/pyvenv.cfg', 'py/venv/bin/python'):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).symlink_to(real / rel)
        shutil.copytree(real / package, root / package, copy_function=os.symlink,
                        ignore=shutil.ignore_patterns('__pycache__'))
        for path in (real / site).iterdir():
            if path.name != package.name:
                (root / site / path.name).symlink_to(path)
        model, = (root / package).glob('en_core_web_sm-*')
        for name in ('tagger/cfg', 'parser/cfg', 'ner/cfg', 'vocab/strings.json',
                     'lemmatizer/lookups/lookups.bin', 'attribute_ruler/patterns',
                     'tok2vec/cfg', 'senter/cfg', 'meta.json', 'vocab/key2row',
                     'vocab/vectors', 'vocab/vectors.cfg', 'vocab/lookups.bin'):
            with self.subTest(missing=name):
                link = model / name
                rel = link.relative_to(root)
                link.unlink()
                try:
                    self.missing(root, 'check', str(rel))
                finally:
                    link.symlink_to(real / rel)

    def missing(self, root, stage, rel):
        p = subprocess.run(['sh', 'checks/baseline.sh', stage], env=dict(os.environ, BLOOD_TTS_LAB=str(root)),
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn(rel, p.stderr)
        self.assertNotIn('Traceback', p.stderr)


class Study(unittest.TestCase):
    def test_windows_span_remainder_without_changing_prefix(self):
        import early_sound
        indices = early_sound.windows(128, 32, 3)
        self.assertEqual(indices, list(range(32)) + list(range(32, 48)) +
                         list(range(72, 88)) + list(range(112, 128)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
