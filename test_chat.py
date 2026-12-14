# SPDX-License-Identifier: MIT
"""End-to-end QEMU test using the real model and deterministic synthetic camera."""
import os
import re
import select
import subprocess
import sys
import time

p = subprocess.Popen(sys.argv[1:], stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def turn(line=None):
    if line is not None:
        p.stdin.write(line.encode() + b"\r\n")
        p.stdin.flush()
    data = bytearray()
    deadline = time.monotonic() + 1200
    while b"You> " not in data:
        if time.monotonic() > deadline or not select.select([p.stdout], [], [], 600)[0]:
            raise TimeoutError(data)
        part = os.read(p.stdout.fileno(), 4096)
        if not part:
            raise RuntimeError(data)
        data.extend(part)
        sys.stdout.buffer.write(part)
        sys.stdout.buffer.flush()
    return data.decode()


def memory_mb(reply):
    stats = re.search(r"\(p \d+\.\d{2}t/s, d \d+\.\d{2}t/s t \d+\.\d{2}t/s mem (\d+)MB\)\s+You> $", reply)
    assert stats, reply
    return int(stats.group(1))


try:
    assert "4 cores online" in turn()
    assert "Pending photos: 1" in turn("/capture")
    assert "Pending photos: 2" in turn("/capture")
    assert "cleared" in turn("/imagereset")
    reply = turn("2+2=? Reply with only the number.")
    assert "Encoding" not in reply and "4" in reply.split("LFM> ")[1].split(" (p ")[0]
    text_mb = memory_mb(reply)
    assert 1253 < text_mb < 1400
    reply = turn("Add 3 to your previous answer. Reply with only the number.")
    assert reply.split("LFM> ")[1].split(" (p ")[0].strip() == "7", reply
    assert memory_mb(reply) > text_mb
    assert "History and pending photos cleared." in turn("/reset")
    assert "Pending photos: 1" in turn("/capture")
    assert "Pending photos: 2" in turn("/capture")
    reply = turn("What colors are the first and second images? Only name the two colors in order.")
    assert reply.count("Encoding photo") == 2
    photo_mb = memory_mb(reply)
    assert photo_mb > text_mb
    answer = reply.split("LFM> ")[1].lower()
    assert 0 <= answer.find("red") < answer.find("blue"), answer
    assert "cleared" in turn("/imagereset")
    reply = turn("What color was the second image? One word only.")
    assert "Encoding photo" not in reply and "blue" in reply.split("LFM> ")[1].lower(), reply
    assert memory_mb(reply) > photo_mb
    assert "Pending photos: 1" in turn("/capture")
    assert "History and pending photos cleared." in turn("/reset")
    reply = turn("2+2=? Reply with only the number.")
    assert "Encoding" not in reply and "4" in reply.split("LFM> ")[1].split(" (p ")[0]
    assert memory_mb(reply) == text_mb
    for i in range(1, 9):
        assert f"Pending photos: {i}" in turn("/capture")
    assert "queue full" in turn("/capture")
    assert "cleared" in turn("/imagereset")
    print("PASS")
finally:
    p.terminate()
    p.wait(timeout=10)
