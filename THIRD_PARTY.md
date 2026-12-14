# Third-party notices

The [root MIT license](LICENSE) applies to project-authored material outside
`drivers/camera/`. The [camera subtree](drivers/camera/) and the combined
Raspberry Pi application use [GPL-2.0-only](drivers/camera/COPYING). See the
[licensing overview](README.md#licensing) for the scope of each license.

## llm.asm and llm-pi.asm

The UART, startup, SMP, GGUF reader, Unicode classification and portions of the byte BPE and Q6_K code were adapted from the existing llm-pi.asm project in this workspace. The standalone tree has no dependency on that checkout.

Parts of `gguf_reader.py` and the character ranges in `unicode.h` are adapted
from [llm.asm](https://github.com/alesha-pro/llm.asm), specifically
`scripts/export_gguf_qwen3.py`, `scripts/export_weights.py` and
`shared/unicode.inc`.

```text
MIT License

Copyright (c) 2026 Alexey Fateev (alesha-pro)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Raspberry Pi Linux

The [camera driver](drivers/camera/camera.c) and [sensor tables](drivers/camera/imx708.h)
adapt register programming sequences and data from
[raspberrypi/linux at 02212865](https://github.com/raspberrypi/linux/tree/02212865b4a1d97d139e83643b9c740ff1784458).
The camera changes replace Linux device management, queues and interrupts
with direct MMIO, bounded polling and separate image and metadata DMA buffers. The
[register test](drivers/camera/test_camera.c) includes the driver directly.

| File in `drivers/camera/` | Upstream material | Notice |
| --- | --- | --- |
| `imx708.h`, `camera.c` | [IMX708](https://github.com/raspberrypi/linux/blob/02212865b4a1d97d139e83643b9c740ff1784458/drivers/media/i2c/imx708.c) common settings, binned mode, link frequency and PDAF compensation | Copyright (C) 2020, 2022 Raspberry Pi Ltd, GPL-2.0 |
| `camera.c` | [RP1 CFE](https://github.com/raspberrypi/linux/tree/02212865b4a1d97d139e83643b9c740ff1784458/drivers/media/platform/raspberrypi/rp1_cfe) CSI-2 channel and D-PHY sequencing | Copyright (C) 2021–2022 Raspberry Pi Ltd, GPL-2.0-only |
| `camera.c` | BCM2712 and RP1 device trees, IMX708 overlay, `pinctrl-rp1.c`, `clk-rp1.c`, `pcie-brcmstb.c`, `dw9807-vcm.c` register references | Raspberry Pi Ltd 2023, Broadcom 2009–2019 and Intel Corporation 2018. See the individual SPDX headers in the linked kernel tree. |

The [libcamera IMX708 tuning data](https://github.com/raspberrypi/libcamera/blob/main/src/ipa/rpi/pisp/data/imx708.json)
provided reference values for black level, the standard lens calibration,
phase gain and confidence thresholds. The camera driver uses the IMX708
metadata format documented by the [libcamera sensor helper](https://github.com/raspberrypi/libcamera/blob/main/src/ipa/rpi/cam_helper/cam_helper_imx708.cpp)
(Copyright 2022 Raspberry Pi Ltd). The [Raspberry Pi autofocus controller](https://github.com/raspberrypi/libcamera/blob/main/src/ipa/rpi/controller/rpi/af.cpp)
(Copyright 2022–2023 Raspberry Pi Ltd) was consulted for phase feedback.
The bare-metal implementation has its own confidence checks, lens control
and RAW10 contrast search. No libcamera library is linked.

[Circle](https://github.com/rsta2/circle/tree/20bc3101116de089a9a6deb6d5d909725cbf26be)
by R. Stange was consulted for PCIe, GPIO and SD host register layout. No Circle
source is bundled or linked.

## microSD storage

The project implements its own read-only SDHCI and FAT32 readers. Hardware
references include the [SD Association simplified specifications](https://www.sdcard.org/downloads/pls/),
the [BCM2712 device tree](https://github.com/raspberrypi/linux/blob/02212865b4a1d97d139e83643b9c740ff1784458/arch/arm64/boot/dts/broadcom/bcm2712.dtsi)
and the [Broadcom SDHCI driver](https://github.com/raspberrypi/linux/blob/02212865b4a1d97d139e83643b9c740ff1784458/drivers/mmc/host/sdhci-brcmstb.c).
The storage test invokes the host's QEMU and `mkfs.fat` from dosfstools.
Neither tool is packaged with the source.

## Liquid AI and GGUF

The build fetches two files from
[LiquidAI/LFM3-VL-2B-GGUF](https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/tree/1add221a5ea6c047fcf1eaaf2d247939d7cf8849).
They are governed by the [LFM Open License v1.0](licenses/LFM-1.0.txt).
Review its terms, including the commercial use and redistribution sections.
The repository excludes the weights and generated assets. The local build
concatenates the unmodified GGUF files into `vlm.bin` and extracts tensor offsets
and tokenizer data for the kernel. Keep model-derived artifacts out of source releases.

[LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B/tree/2c4698d322e04fd09df81e41d9a21dbe88b438ea)
provided the architecture, processor configuration and prompt format.
Its Transformers modeling files credit the HuggingFace Team, 2026, Apache-2.0.
The build neither imports nor executes model repository Python.

[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0c3b2052564943d0020427d7b6b8f18bde41d1e4)
served as a reference for GGML quantization layouts, LFM3 layer shapes,
tokenization, the temporal patchifier and 2×2 visual projection.
See the [MIT notice](licenses/llama.cpp-MIT.txt). The kernel has no llama.cpp runtime dependency.
