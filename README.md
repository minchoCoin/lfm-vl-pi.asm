# LFM3-VL on bare-metal Raspberry Pi 5

[MIT components and GPL-2.0-only camera driver](#licensing)

LFM3-VL-2B and raspberry pi 5 reimplementation of [llm.asm](https://github.com/alesha-pro/llm.asm): Ask a question over UART0, with or without photos from a Raspberry Pi Camera Module 3 on **CAM/DISP 0**. The AArch64 kernel runs Liquid AI's LFM3-VL-2B on all four Cortex-A76 cores. After provisioning the microSD card, the Pi needs no operating system, network connection or external inference service.

**Hardware status** — The target is a Raspberry Pi 5 with 4 GB RAM. QEMU has run the actual language and vision weights with synthetic camera input. The BCM2712 microSD interface, RP1 DMA and IMX708 capture still need testing on a physical board.

## Console

| Input followed by Enter | Result |
| --- | --- |
| `/capture` | Autofocus, take one photo and append it to the pending queue. |
| `/imagereset` | Discard only the photos waiting for the next question. Keep the conversation. |
| `/reset` | Clear the conversation and all pending photos. |
| A question | Continue the conversation, attaching any pending photos in capture order. |

```text
You> /capture
Captured. Pending photos: 1

You> /capture
Captured. Pending photos: 2

You> What changed between these photos?
Encoding photo 1/2
Encoding photo 2/2
LFM> ...

You> What colour was the object in the second photo?
LFM> ...
```

The model keeps prior questions, answers and image context in RAM. You can ask about an earlier photo without taking it again. Each new photo is encoded once, and the original pixels are cleared from the queue after encoding. Sending text never triggers the shutter. Up to eight photos can wait in RAM. A failed capture, full queue, invalid input or blank line preserves the pending photos. Powering off ends the session. The program does not write pictures or chat history to storage.

The conversation shares a 4,096-token context. Each photo uses 68 positions including its two boundary tokens. Before processing a question, the kernel checks that the existing history, new prompt, up to 256 reply tokens and two closing tokens will fit. If space runs out, it prints `Context full. History cleared. Starting with this question.` and starts a new conversation with **the current question and its pending photos**. To start over manually, enter `/reset` before taking new photos.

### Single-shot autofocus

With the standard Camera Module 3, centre the subject and hold the camera still until `Captured.` appears. Each `/capture` starts a new focus search. The driver reads the IMX708 phase and confidence grid first. Two consecutive reliable measurements near zero phase produce `AF PDAF lens=...`. The number is a lens actuator code.

If phase data is missing, unreliable or fails to converge, `AF CDAF scanning.` appears. The driver compares image contrast at coarse lens positions, then refines the best position. This takes longer. Both methods use the central half of the image along each axis. Only the final frame enters the queue. The search frames are discarded.

If the scene has too little contrast, the driver uses the nominal one-metre position. If the lens controller cannot be initialized, the driver reports `AF skipped` and attempts a photo at the current lens position. An error moving the lens during a search aborts that capture.

### Reply statistics

Wait for `You>` before sending the next line. Use up to 1,024 UTF-8 bytes per question. The kernel uses greedy decoding and an empty thinking block.

Each reply ends with throughput and estimated memory use. This example comes from a four-core QEMU run.

```text

You> hello
LFM> Hi there! What can I help you with today? (p 18.64t/s, d 6.45t/s t 9.79t/s mem 1309MB)

You> /capture
CAM0: IMX708 detected on I2C6. PDAF low confidence. AF CDAF scanning. CDAF lens=821. Captured. Pending photos: 1

You> can you see the photos?
Encoding photo 1/1
LFM> Yes, I can see the photo you shared. It shows a small succulent plant with pale green, plump leaves in a clear glass container, set against a dark background with some cables visible. (p 19.19t/s, d 6.39t/s t 11.66t/s mem 1315MB)

You> How often should I water this plant?
LFM> Succulents like this typically need water only when the soil is completely dry, usually about every 2–4 weeks depending on light and temperature. In the photo, the soil doesn't look dry, so it's probably not time to water yet. (p 18.70t/s, d 6.34t/s t 7.67t/s mem 1318MB)

```

The prompt (`p`), decoding (`d`) and combined (`t`) rates measure new tokens per second. They exclude camera capture, vision encoding and the two closing tokens. `mem` includes both GGUF files, the kernel, stacks, static buffers and all active KV cache entries since the last reset, including closing tokens. It excludes firmware allocations and unused KV capacity. Each cached token adds 44 KiB. The total is rounded to the nearest MB (1,000,000 bytes).

The 4,096-token Pi build reserves about 1,492 MB (1.39 GiB) for the application and model. The following figures use decimal MB and may vary slightly with the toolchain.

| Component | RAM |
| --- | ---: |
| Language model and vision projector | 1,252.65 MB |
| Kernel, stacks and other buffers, including the photo queue | 55.25 MB |
| Full KV cache (176 MiB) | 184.55 MB |
| **Total** | **1,492.45 MB** |

Resetting the conversation makes cache slots reusable. It does not change the reserved size. The fixed model load address still requires the Pi 5 with at least 4 GB of RAM.

## Build

Run the following from the checkout root on Ubuntu 24.04. Allow about 4 GiB of free disk space for the originals, generated bundle and staged files. Use GNU Make 4.3 or newer.

```sh
sudo apt install make gcc-aarch64-linux-gnu binutils-aarch64-linux-gnu python3 curl
make fetch
make stage
```

Review the [LFM Open License](licenses/LFM-1.0.txt) before using the model.
`make fetch` downloads these files from the [official GGUF repository](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/tree/1add221a5ea6c047fcf1eaaf2d247939d7cf8849) into `models/`. For an offline build, put the same two files there and skip `make fetch`.

- `LFM3-VL-2B-QAD-Q4_0.gguf` contains the language model and tokenizer.
- `mmproj-LFM3-VL-2B-Q8_0.gguf` contains the vision encoder and projector.

[prepare.py](prepare.py) accepts the pinned pair, indexes the tensors and packs both GGUF files byte-for-byte into `vlm.bin`. There is no calibration or requantization. The generated kernel contains the matching tokenizer, tensor offsets and rotary tables.

## Prepare the Pi

1. Use a Pi 5 bootable microSD card with an MBR partition table and a FAT32 boot partition. Back up the card before changing partitions or replacing files. Keep the Pi 5 firmware files, `bcm2712-rpi-5-b.dtb` and `overlays/`.
2. Copy `config.txt` and `kernel_2712.img` from `build/boot/` to the **root of the boot partition**. Copy `build/boot/vlm.bin` (1,252,647,520 bytes) to the root of a FAT32 partition on **the same card**. Allow at least 1.3 GiB free for the model.

   | Card layout | Boot partition | Separate model partition |
   | --- | --- | --- |
   | Large FAT32 boot partition | All three files | None needed |
   | 512 MiB FAT32 boot partition | `config.txt`, `kernel_2712.img` | `vlm.bin` on another primary FAT32 partition |

   The reader searches primary MBR partitions in order, using 512-byte sectors. It skips incomplete copies with the wrong size. Keep only one complete copy. An existing Linux ext4 root partition, exFAT, NTFS and GPT are unsupported. If the card lacks space, a spare card with a larger FAT32 boot partition is the simplest option.

   For example, on Linux set `model` to the mount point of the separate FAT32 partition when using the second layout.

   ```sh
   boot="/media/$USER/bootfs"
   model="$boot"
   test -f "$boot/bcm2712-rpi-5-b.dtb" &&
     cp build/boot/config.txt build/boot/kernel_2712.img "$boot/" &&
     cp build/boot/vlm.bin "$model/" &&
     sync
   ```

   **Upgrading from the initramfs build** — Replace both boot files. Remove any old `initramfs vlm.bin 0x40000000` line if merging configurations. You can reuse the previous `vlm.bin` if it is the complete bundle from the same GGUF pair.

3. Eject the card. With power disconnected, connect the standard Camera Module 3 to **CAM/DISP 0** using the appropriate 22-to-15-pin Pi 5 camera cable. Seat both ends fully and close the latches. Insert the card.
4. Connect a 3.3 V USB-to-TTL adapter to the 40-pin header. Leave the adapter's power pin disconnected and power the Pi separately.

| Pi physical pin | Signal | Adapter |
| --- | --- | --- |
| 6 | GND | GND |
| 8 | GPIO14, UART0 TX | RX |
| 10 | GPIO15, UART0 RX | TX |

Set PuTTY or another UTF-8 terminal to **115200 baud, 8N1**, local echo off, flow control off. On Linux, substitute your adapter path below.

```sh
sudo apt install picocom
picocom -b 115200 --flow n /dev/ttyUSB0
```

Power on and look for `Console: UART0` and `4 cores online.` The kernel then reads the model directly from microSD, reporting progress every 64 MiB. A typical boot on a single partition shows the following lines.

```text
SD: opening /vlm.bin
SD: MBR partition 1
SD: vlm.bin bytes=1252647520
64 MiB
...
Checking vlm.bin CRC...
Ready. /capture adds one photo. /imagereset clears pending photos.
/reset clears history and pending photos.

You>
```

Start with a text question, then try `/capture` and ask about a well-lit object around one metre away.

## Hardware notes

- [sd.c](sd.c) reads SDHC and SDXC cards through BCM2712 SDIO1. [fat.c](fat.c) follows FAT32 cluster chains, including fragmented files. Both are read-only. The kernel loads the bundle into RAM starting at `0x40000000`. The end address is `0x8aa9e260` exclusive. The Pi MMU maps the first 3 GiB of RAM. The kernel, stacks, cache, camera buffer and activations fit in the first 256 MiB. The layout requires the 4 GB model or larger.
- [uart.c](uart.c) uses the firmware-initialized RP1 PCIe link, with `enable_rp1_uart=1` and `pciex4_reset=0`. [camera.c](drivers/camera/camera.c) powers CAM0 through RP1 GPIO34, programs the sensor over I2C6 on GPIO38/39 and receives RAW10 on CSI-2 channel 0 and embedded data on channel 1. It stops the sensor and powers the module down after each capture.
- [focus.c](drivers/camera/focus.c) uses the standard module's nominal 0–12 dioptre range. Its phase thresholds, timing and contrast search still need validation on a physical camera.
- [pixels.c](pixels.c) converts packed 2304×1296 RGGB RAW10 to 352×192 RGB, correcting the standard module's mounting rotation. Exposure, analogue gain and white balance are fixed. Low light and direct sunlight can reduce quality.
- [inference.c](inference.c) uses NEON dot products for Q4_0 and Q8_0 projections and Q6_K for the tied vocabulary matrix. Each image yields 66 projected embeddings. The text decoder combines gated short convolutions with full and sliding-window grouped-query attention.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| `Failed to load 'vlm.bin' - initramfs disabled` | An older configuration still asks the firmware to load the model. Replace both `config.txt` and `kernel_2712.img` from the new build on the active boot partition. |
| No UART0 prompt | Check TX/RX direction, common ground and flow control. If the RP1 window cannot be found, the kernel prints a diagnostic on UART10, the dedicated debug connector. |
| `SD: CMD...` followed by a stop | Record the command number and status. Check the card is in the Pi's built-in microSD slot. |
| `no FAT32 volume` or `vlm.bin missing` | Check the partition layout and the file name. Enable file extensions on Windows to rule out `vlm.bin.bin`. Place the file at the volume root. |
| `expected bytes` or `incomplete read` | Check free space, copy the full bundle again and safely eject the card. |
| `Model CRC mismatch` after `Checking vlm.bin CRC...` | Check that the copied file matches the local bundle byte for byte and that the kernel came from the same build. |
| `RP1 PCIe DMA window unavailable` | The driver could not set up a path from RP1 to the frame buffer in RAM. This can happen with a connected sensor. Keep the full `CAM0:` line, including the PCIe error and sensor result. Update the kernel if the line has no details. |
| `IMX708 detected on I2C6` | The sensor answered with its expected ID. The control connection works. A frame still requires working CSI data lanes and DMA. |
| `PDAF metadata missing` or `PDAF low confidence` | The camera switches to contrast autofocus. Try a stationary, well-lit subject with distinct edges in the centre. If the metadata is always missing, record the complete capture log. |
| `CDAF inconclusive` | The scan found no clear contrast peak. The driver uses the default lens position for this photo. |
| `IMX708 ID read failed` or `unexpected sensor ID` | Power off before checking cable orientation, both latches, CAM/DISP 0 and the camera model. Check sensor power and I2C6 setup if the problem persists. |
| `CSI status=` | Record the status, PHY stop state and firmware version. Text-only questions can still run. |

## Tests

```sh
sudo apt install qemu-system-arm qemu-user dosfstools
make test-uart test-camera
make test-sd
make test
make run
```

The register tests use AArch64 user mode and memory-backed registers. They check UART routing, camera pin setup, D-PHY programming, PCIe address translation, both DMA channels and I2C probing after a DMA failure. `make test-camera` also supplies synthetic IMX708 metadata and RAW10 targets to the autofocus code. It checks near and far focusing, low confidence, conflicting or missing data, failure to converge, contrast refinement and capture failure. These tests need no model.

`make test-sd` creates a temporary 4 GiB sparse card image under `build/`. It uses QEMU's PCI SDHCI controller to test missing and truncated files, then loads a fragmented bundle from a second FAT32 partition, checks its CRC and asks the model a text question. This exercises the SD command and FAT32 code. Pi-specific pin setup and firmware handoff require a real board.

`make test` checks Pi kernel relocation and runs `make test-context`, which uses a simulated decoder to test the exact context limit and automatic reset with a pending photo. It then starts a four-core QEMU machine with the actual weights preloaded in RAM. It checks follow-up questions about text and images, manual resets, memory reporting and queue capacity. Allow several minutes. `make run` starts an interactive QEMU session. Press Ctrl+C to exit. Only QEMU links [virtual_camera.c](virtual_camera.c), which alternates synthetic red and blue RAW10 frames through the same pixel conversion used on the Pi.

## Licensing

This repository uses separate licenses for individual components. **The combined Raspberry Pi application is distributed under [GPL-2.0-only](drivers/camera/COPYING)** because the Pi build links the Linux-derived camera driver into the same program as the inference engine.

| Scope | License |
| --- | --- |
| Project-authored code outside `drivers/camera/`, including inference, UART, pixel conversion, the simulated camera, build tools and documentation | [MIT](LICENSE) |
| [Camera driver, IMX708 register tables and driver test](drivers/camera/) | [GPL-2.0-only](drivers/camera/COPYING) |
| Separately downloaded Liquid AI model and vision projector | [LFM Open License v1.0](licenses/LFM-1.0.txt) |

You can reuse the MIT components separately under their MIT terms. The root MIT license does not cover the camera driver or grant an MIT option for the combined Pi application. Keep the applicable copyright and license notices when redistributing files. See [THIRD_PARTY.md](THIRD_PARTY.md) for upstream attributions.

Source releases exclude `models/` and `build/`, including weights, generated tokenizer data and boot images.
