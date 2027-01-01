# SPDX-License-Identifier: Apache-2.0
"""One little timed 24 kHz mono stream, or a broken producer."""
import os
import struct
import sys
import time

mode, text = sys.argv[1:]
if mode == 'block':
    marker = os.environ['MARKER']
    with open(marker, 'w') as f:
        print(os.getpgrp(), file=f)
    while os.path.exists(marker):
        time.sleep(.05)
    sys.exit(0)
if mode == 'locale':
    with open(os.environ['MARKER'], 'w') as f:
        print(os.environ.get('LC_ALL'), file=f)
elif 'MARKER' in os.environ:
    with open(os.environ['MARKER'], 'a') as f:
        print(mode, text, file=f)
if mode == 'crash':
    sys.exit(17)
if mode == 'empty':
    sys.exit(0)
if mode == 'silent':
    os.write(1, bytes(480))
    sys.exit(0)
if mode == 'wav':
    os.write(1, struct.pack('<4sI8sIHHIIHH4sI', b'RIFF', 0xffffffff, b'WAVEfmt ', 16,
                            1, 1, 24000, 48000, 2, 16, b'data', 0xffffffff))
time.sleep(0.03)
# Exactly 1% of the later peak is NOT audible. The next sample is.
os.write(1, struct.pack('<240h', *([100] * 240)) + struct.pack('<h', -101))
time.sleep(0.04)
os.write(1, struct.pack('<h', -10000))
