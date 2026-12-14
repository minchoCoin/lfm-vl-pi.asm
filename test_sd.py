# SPDX-License-Identifier: MIT
"""Test the real SDHCI and FAT32 reader on a private sparse QEMU SD card."""
import os
from pathlib import Path
import select
import shutil
import struct
import subprocess
import sys
import tempfile
import time

MODEL = Path("build/vlm.bin")
SIZE = MODEL.stat().st_size
BOOT = 2048
START = BOOT + (512 << 11)  # Leave 512 MiB for bootfs.
DISK = 4 << 30


def prepare(path):
    with path.open("xb") as f:
        f.truncate(START*512)
        f.seek(446)
        f.write(struct.pack("<B3sB3sII", 128, b"", 12, b"", BOOT, START-BOOT))
        f.write(struct.pack("<B3sB3sII", 0, b"", 12, b"", START, DISK//512-START))
        f.seek(510)
        f.write(b"\x55\xaa")
    mkfs = shutil.which("mkfs.fat") or "/sbin/mkfs.fat"
    subprocess.run([mkfs, "-n", "BOOTFS", "-F", "32", "-s", "8", f"--offset={BOOT}", path], check=True)
    with path.open("r+b") as f:
        f.truncate(DISK)
    subprocess.run([mkfs, "-n", "MODEL", "-F", "32", "-s", "16", f"--offset={START}", path], check=True)
    with path.open("r+b") as f:
        f.seek(BOOT*512)
        bpb = f.read(512)
        boot_root = (BOOT + struct.unpack_from("<H", bpb, 14)[0]
                     + 2*struct.unpack_from("<I", bpb, 36)[0])*512
        f.seek(START*512)
        boot = f.read(512)
        reserved, = struct.unpack_from("<H", boot, 14)
        length, = struct.unpack_from("<I", boot, 36)
        assert boot[13] == 16 and boot[16] == 2
        data = (START + reserved + 2*length)*512
        # Deliberately split the file across two non-adjacent extents.
        cluster = 16*512
        count = (SIZE+cluster-1)//cluster
        chain = [3, 4, 5] + list(range(22, 22+count-3))
        entries = bytearray((chain[-1]-2)*4)
        for current, following in zip(chain, chain[1:]+[0x0fffffff]):
            struct.pack_into("<I", entries, 4*(current-3), following)
        for i in range(2):
            f.seek((START+reserved+i*length)*512+12)
            f.write(entries)
        with MODEL.open("rb") as src:
            f.seek(data+cluster)
            f.write(src.read(3*cluster))
            f.seek(data+20*cluster)
            shutil.copyfileobj(src, f, 1024*1024)
    return boot_root, data


def boot(path, marker, question=False):
    qemu = sys.argv[1:] + ["-drive", f"file={path},if=none,format=raw,id=card",
                           "-device", "sd-card,drive=card"]
    proc = subprocess.Popen(qemu, stdout=subprocess.PIPE, stdin=subprocess.PIPE)
    try:
        data = bytearray()
        deadline = time.monotonic()+900
        while marker not in data:
            if time.monotonic() > deadline or not select.select([proc.stdout], [], [], 120)[0]:
                raise TimeoutError(data)
            chunk = os.read(proc.stdout.fileno(), 4096)
            if not chunk:
                raise RuntimeError(data)
            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()
            data.extend(chunk)
            if b"Inference stopped" in data and marker not in data:
                raise RuntimeError(data)
        if question:
            assert b"SD: MBR partition 2" in data
            proc.stdin.write(b"2+2=? Reply with only the number.\r")
            proc.stdin.flush()
            answer = bytearray()
            while b"You> " not in answer:
                if not select.select([proc.stdout], [], [], 90)[0]:
                    raise TimeoutError(answer)
                chunk = os.read(proc.stdout.fileno(), 4096)
                assert chunk
                answer.extend(chunk)
            sys.stdout.buffer.write(answer)
            assert b"LFM> 4" in answer
    finally:
        proc.terminate()
        proc.wait(timeout=10)


with tempfile.TemporaryDirectory(dir="build") as tmp:
    card = Path(tmp)/"sd.raw"
    boot_root, root = prepare(card)
    boot(card, b"vlm.bin missing")
    # A failed copy on bootfs should not hide a good copy on partition 2.
    with card.open("r+b") as f:
        f.seek(boot_root+32)
        f.write(struct.pack("<11sB14xHI", b"VLM     BIN", 32, 0, 0))
    boot(card, f"expected bytes={SIZE}".encode())
    with card.open("r+b") as f:
        f.seek(root+32)
        # A valid size with a missing first cluster must stop before CRC.
        f.write(struct.pack("<11sB14xHI", b"VLM     BIN", 32, 0, SIZE))
    boot(card, b"incomplete read or invalid FAT chain")
    with card.open("r+b") as f:
        f.seek(root+32)
        f.write(struct.pack("<11sB14xHI", b"VLM     BIN", 32, 3, SIZE))
    boot(card, b"You> ", True)
    print("SD test passed")
