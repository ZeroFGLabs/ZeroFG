# ZeroFG

> Frame generation for mobile GPUs, built on Vulkan. **Version 1.4.**
> **On Android and iOS.**

ZeroFG multiplies a game's frame rate by the factor you choose (x2, x3 or x4)
by creating synthetic frames between the real ones. A game at 30 fps can show
60, 90 or 120.

This repository has:

- **the engine** (`include/`, `src/`, `shaders/`): records the GPU work for a
  generated frame into a command buffer you give it, so it fits any Vulkan host;
- **the presenter** (`host/presenter/`): captures the game's frames, paces the
  generated ones and presents them without slowing the game;
- **the integration notes** ([INTEGRATION.md](INTEGRATION.md)): how to bring
  ZeroFG into your own host.

## What's new in 1.4

1.4 is a better picture for less work. All of it is the engine now: there is
nothing to turn on.

### Motion M.E.D.I.C.

*Motion Exchange for Disoccluded and Incomplete Content.* A moving arm used to
lose pieces, and a thin thing could break against a fast background. What hides
or appears between two frames is in only one of them, so the search finds no
match for it and takes the motion of whatever is near. 1.4 goes back over those
places, once per pair:

- **Both directions check each other.** Where only one frame's motion holds,
  the other takes it from there; where neither does, the trusted motions
  around compete for the place.
- **Fine L.E.N.S.** (*Local Evaluation at Narrower Scale*). Where the search's
  patch is larger than the thing it follows, a patch a quarter of its area
  tries again.
- **Edge S.E.A.M.** (*Selects Either Adjacent Motion*). Beside the border of
  two motions, each pixel is tried with the slowest and the fastest one around
  it, and not with their mean, which nothing there has.

### HUD S.H.I.E.L.D. 2.0

*Static HUD Identified Even at Letter Detail.* Every spot looks for the
interface itself, at the size of a letter and not of a cell. Letters over a
moving world went from 25.7 to 30.8 dB against the real frames (LSFG 4: 30.1).
It is decided once per pair, for all its pictures.

### Scene C.U.T.

*Contours Under Test.* What goes on from one frame to the next keeps its edges,
whatever the light does. 1.3 compared the two pictures whole, so a flash could
pass for a cut and a cutscene's black bars could hide one. On our bench of 296
cuts and 1,352 pairs without one, the new rule misses 15 and calls 1 that is
not there; the old one, already amended, missed 79 and called 5.

On Qualcomm's own driver, 1.1 to 1.3 added up the cut's numbers wrong and let
cuts through. daniel-h-0 found the same fault and fixed it in the 1.3 line.

### Engine D.I.E.T.

*Dispatches, Instructions & Energy Trimmed.* 1.4 draws a better picture and
costs less than 1.3, most of all where it counts: on a phone with an older GPU,
and at x4. GPU time for all the pictures of a pair on an Adreno 650 (Galaxy
S20 FE, a Snapdragon 865 of 2020, Turnip, at its full clock):

| Game size | ZeroFG 1.3 | ZeroFG 1.4 | |
| --- | --- | --- | --- |
| 640 x 480, x2 | 4.70 ms | **3.55 ms** | -24 % |
| 640 x 480, x4 | 7.95 ms | **4.76 ms** | -40 % |
| 1280 x 640, x2 | 5.74 ms | **4.75 ms** | -17 % |
| 1280 x 640, x4 | 12.81 ms | **7.31 ms** | -43 % |

The battery sees it too. From 30 to 120 frames a second on that phone, unplugged,
the whole device draws 1.37 W instead of 1.65 at 640 x 480, and 1.62 W instead of
2.10 at 1280 x 640.

On an Adreno 840 (Snapdragon 8 Elite Gen 5, at its full clock), with Turnip and
with Qualcomm's own driver:

| Clip | Turnip: 1.3 | 1.4 | | Qualcomm: 1.3 | 1.4 | |
| --- | --- | --- | --- | --- | --- | --- |
| Spider-Man 2, 720p, x2 | 1.75 ms | **1.08 ms** | -38 % | 2.05 ms | **1.05 ms** | -49 % |
| Spider-Man 2, 720p, x4 | 4.13 ms | **1.90 ms** | -54 % | 4.95 ms | **1.87 ms** | -62 % |
| Arkham Knight, 1080p, x2 | 1.71 ms | **0.90 ms** | -48 % | 1.78 ms | **0.89 ms** | -50 % |
| Arkham Knight, 1080p, x4 | 4.13 ms | **1.56 ms** | -62 % | 4.31 ms | **1.63 ms** | -62 % |

The two clips are different games with different motion: compare 1.3 with 1.4,
not one clip with the other.

The passes were written again for fewer reads and fewer instructions, and three
ideas do the rest:

- **Multi C.O.M.B.O.** (*Compute Once, Make Batched Outputs*). `Interpolate`
  takes all the pictures of a pair at once and makes them in the same
  dispatches: the motion is read once, and each picture after the first costs
  less. On the Adreno 840 it takes 9 to 19 % off a pair at x4.
- **Still C.H.I.L.L.** (*Cheap Handling In Low-motion Locations*). Where nothing
  moves, a shorter road gives the same picture: on the Adreno 840, 16 % less GPU
  time for a still scene at x4, 5 % at x2.
- **Clean S.C.O.U.T. 2.0.** The list of blocks for the cleanup says which of them
  have a doubt, and the rest of each block is left alone.

### Motion R.A.N.G.E. 2.0

The search's patches grow and turn with the flow around them, so a camera that
turns or comes closer is followed better.

### Pacer S.N.A.P.

*Stall? Normal Again, Promptly.* After a pause or a long stall the presenter is
back on its rhythm in a quarter of a second, and it gives back a delay that used
to stay after the display changed its refresh.

## How 1.4 compares

The same pairs and the same ruler as the earlier releases: we give the
generators every other frame and score them against the real one they skipped.
PSNR in dB, pooled over the pairs, higher is better, best of each row in bold.
LSFG runs its own shaders from the user's Lossless.dll in the same harness;
LSFG 4 is the best of its three settings (automatic, 100 % flow and
performance) on each clip.

### 30 -> 60, the real case

A 30 fps game shown at 60, from 60 fps gameplay videos.

| Clip (30 -> 60) | ZeroFG 1.4 | ZeroFG 1.3 | LSFG 3.1 | LSFG 4 |
| --- | --- | --- | --- | --- |
| Spider-Man 2 (web 4K60, 720p) | **22.43** | 21.30 | 20.97 | 21.98 |
| Uncharted 4 (web 4K60, 720p) | **21.67** | 20.87 | 20.39 | 21.15 |
| Forza Horizon 5 (web 4K60, 720p) | **22.04** | 22.03 | 21.65 | 21.88 |
| Arkham Knight (web 4K60, 1080p) | **28.32** | 28.30 | 27.94 | 28.16 |
| Arkham Knight (web 4K60, 720p) | **28.84** | 28.83 | 28.49 | 28.71 |
| Arkham Knight, One Man Army (web 1080p60, 720p) | **32.62** | 32.05 | 31.61 | 32.00 |

### 15 -> 30, the stress test

The same on 30 fps sources: twice the motion.

| Clip (15 -> 30) | ZeroFG 1.4 | ZeroFG 1.3 | LSFG 3.1 | LSFG 4 |
| --- | --- | --- | --- | --- |
| Arkham City, fast pan | **27.10** | 25.66 | 24.69 | 26.23 |
| Arkham City | **26.40** | 24.96 | 24.87 | 26.06 |
| God of War II | **25.16** | 25.07 | 24.98 | 25.11 |
| Katamari Damacy 1 | **28.26** | 27.55 | 27.17 | 27.25 |
| Katamari Damacy 2 | **28.50** | 27.83 | 27.55 | 27.58 |
| Rayman (a wipe transition) | **20.44** | 19.83 | 19.36 | 19.75 |
| A reel of scene cuts | **24.12** | 22.54 | 22.12 | 23.43 |

ZeroFG 1.4 is ahead on all thirteen clips. Pair by pair, over the 2,061 of
them, 1.3 falls more than 0.5 dB behind 1.4 on 974 and 1.4 behind 1.3 on 10.
Against LSFG 4 at 100 % flow it is 1,087 to 28.

PSNR is not the whole picture. On 8 of the 13 clips 1.4's hardest tenth of the
pairs is ahead of everyone's, and on 11 its structure (SSIM) is; on
Forza, Arkham Knight, God of War II and the slower Arkham City clip, LSFG
leaves fewer stray pixels.

### Drawn scenes, with the exact middle

Fifteen scenes from our raycaster, 16 pairs each, where the true middle frame
is rendered and not guessed. Each isolates one difficulty.

| Scene | ZeroFG 1.4 | ZeroFG 1.3 | LSFG 3.1 | LSFG 4 |
| --- | --- | --- | --- | --- |
| ground | **46.08** | 45.38 | 39.89 | 42.66 |
| thin wires | **31.50** | 29.98 | 28.82 | 28.94 |
| occluders | 25.87 | 26.12 | **27.71** | 27.18 |
| silhouette | **35.13** | 32.95 | 32.06 | 32.31 |
| HUD | **29.19** | 26.74 | 26.15 | 27.65 |
| translucent HUD | 17.96 | 11.77 | 10.09 | **18.84** |
| photo | **35.66** | 34.78 | 33.02 | 32.22 |
| repeated pattern | **34.08** | 31.33 | 18.19 | 28.46 |
| dirt | **25.02** | 23.68 | 24.40 | 23.38 |
| canonical | **19.64** | 19.45 | 18.86 | 19.36 |
| canonical, extreme | **23.67** | 22.12 | 21.26 | 22.95 |
| rotor | 24.24 | 23.74 | 22.20 | **24.33** |
| blink | **28.39** | 22.55 | 22.94 | 26.52 |
| rolling ball | **37.54** | 34.85 | 33.08 | 32.62 |
| sparks | **34.61** | 32.71 | 31.53 | 30.57 |

1.4 is first on twelve. It is behind where many things pass in front of each
other (`occluders`), under a translucent HUD and, by 0.09 dB, on a spinning
rotor.

## ZeroFG on iOS 🍎

Courtesy of **[J1coding](https://github.com/J1coding)**, ZeroFG runs on the
iPhone, in ARMSX3's iOS port
([ARMSX2/ARMSX3#383](https://github.com/ARMSX2/ARMSX3/pull/383)). He ported our
presenter whole to MoltenVK: frames cross as Metal textures, every wait is a
Metal shared event, and he found and fixed two undocumented ways Core Animation
freezes the screen. On an iPhone 17 Pro Max at 120 Hz, Demon's Souls runs at 30
real frames plus 26 to 30 generated ones per second. The Apple path lives here,
credited to him: see [`host/portable`](host/portable/README.md#apple-ios).

## How it works

ZeroFG finds how every pixel moved between two real frames, then draws the
frames in between along that motion.

1. **Pyramid.** Both frames are reduced to a stack of smaller versions.
2. **Camera.** On the smallest level, every shift of the whole picture is tried;
   the best is the first guess, so a fast pan does not outrun the search.
3. **Motion, coarse to fine, with R.A.N.G.E.** Each level refines the guess of
   the level above, also trying "standing still", the previous frame's answer
   and the motions of the neighbourhood.
4. **M.E.D.I.C. and S.H.I.E.L.D.** Where the two directions disagree, the motion
   is solved again, and the still interface is found and held. Once per pair.
5. **Scene C.U.T.** A cut keeps almost none of the edges the motion carries over:
   then the later frame is shown whole. Decided once per pair.
6. **Picture and cleanup.** Both frames are blended along the motion, weighted
   by the phase and by how well the two agree; only the blocks left in doubt go
   to the cleanup.

## Earlier releases

- **1.3** (2026-12): three mechanisms. **HUD S.H.I.E.L.D.** holds the interface
  by a fixed rule distilled from **BacterIA**, a micro-CNN of 6,901 parameters
  that runs in no game (see [Open research](#open-research-under-mit)).
  **Motion R.A.N.G.E.** tries the motions around a region as starts for it and
  cuts the halo that followed a character. **Clean S.C.O.U.T.** sends only the
  blocks that can change to the cleanup. And the blend follows the phase.
- **1.2.2** (2026-11): less latency from the presenter alone: a game at half
  the refresh no longer stays one vsync late (a game locked at 30 fps: 91 ->
  78.5 ms), a game near the refresh stops dropping real frames (74 -> 57 ms),
  an erratic game's delay is capped, and one log line every 5 s says where the
  latency comes from.
- **1.2.1**: the Advanced VTF Filter (Vector Trail Fill) for the halo around a
  moving character; retired in 1.3 by Motion R.A.N.G.E.
- **1.2**: one engine, On or Off, where the old Zero's best ideas (the camera,
  the HUD, the wipe) live in the dense flow; x3 and x4 capped by the refresh;
  no latency wells (Gears of War 3 at x4: 74.7 ms). **1.2g** adds the HUD
  layer for hosts that see how the game draws its HUD.
- **1.1**: two engines, the layered Zero (RC7) and the dense-flow ReallyZero;
  any picture size; scene cuts; the `HudPlanes` path. The layered Zero was up
  to 213 dispatches per frame, three to five times ReallyZero's cost, and a
  work of art. It left the library after 1.3 and is kept in the tags up to
  `v1.3.0`.
- **1.0 to 1.0.4**: the first engine measured against ground truth, and the
  presenter: its own repository folder and a portable host kit, phase
  recovery for games on their own clock, pacing switches for hosts, lower
  latency below 30 fps, and a build guard.
- **V1** (August 2026): block motion, a confidence value and a blend; kept in
  the history.

Each release's full notes are in its
[GitHub release](https://github.com/ZeroFGLabs/ZeroFG/releases).

## Open research, under MIT

Two pieces of ZeroFG's research are released on their own under the **MIT
license**, free for any project, open or closed, with the ZeroFG name optional:

- **RC4** ([`legacy/rc4`](legacy/rc4/)): the block-search engine that came
  before the dense flow, as a standalone Vulkan library with readable GLSL
  shaders, usable whole or piece by piece. In its last lab round, at 1280 x 720
  on the Adreno 840, it took 2.02 ms per generated frame, 1.42 ms in its Eco
  profile.
- **BacterIA** ([`legacy/bacteria`](legacy/bacteria/)): the HUD micro-CNN that
  taught S.H.I.E.L.D. The PyTorch and ONNX models, the raw FP32 and FP16
  weights with their layout, a reference runner and conformance vectors, for
  anyone who wants to run it, port it or train past it.

The rest of ZeroFG keeps its dual Apache-2.0 / GPL-2.0-or-later license.

## The presenter

The ZeroFG Independent Presenter generates x2, x3 or x4
(`zerofg_multiplier`), capped by what the display refresh holds, and drains
the latency wells of one output per refresh (`zerofg_mfg_tick_retire`, on). It
carries the scene-cut mark (`content_break`) with the frame and generates
nothing across it. Measured in play on the Adreno 840:

| Measurement | Before | After |
| --- | --- | --- |
| Xendroid+, Gears of War 3 at x4: from the game's frame to the screen | wells of 120-200 ms | 74.7 ms average, no wells, the display at 120, 90 and 60 Hz (1.2) |
| PPSSPP, Naruto at 30 -> 60: refreshes per frame | uneven 1-3 | an even 2 · 2 (1.0.4) |
| XenDroid, Arkham City under a 30 fps cap: intervals at two refreshes | 38 % | 79-89 % (1.0.4) |
| XenDroid, Arkham City with the GPU 95-99 % busy: the frame copy | 40-170 ms | 1.3 ms, ZeroFG's device at high priority (1.0) |
| XenDroid, Modern Warfare 3 capped at 40: lag, ~80 fps on screen | 70 ms | 55 ms (1.0.2) |

The [presenter's README](host/presenter/README.md) has the details, and how to
tune it for a new host.

For hosts that generate inside the game's present, LSFG-style, and cannot run
the presenter, there is a smaller option: the
[inline pacer kit](host/inline/README.md). It is smooth, but it is the lesser
option: more latency than the presenter (~64 against 55-60 ms on the Adreno
840), and it falls back to the real frames when the GPU is the limit.

## Requirements

- A Vulkan 1.3 device with `synchronization2` and
  `shaderStorageImageExtendedFormats` enabled.
- `A2B10G10R10_UNORM_PACK32` storage images that can be blitted from, and an
  input format that can be sampled with linear filtering (`R8_UNORM` storage
  images too for the HUD path).
- Frame generation accepts 64–16,384 pixels per axis, subject to the
  [device limits](INTEGRATION.md#3-size-it) checked by `Resize`.

Subgroup operations in compute (shuffle, vote and ballot), where the device
has them, make it faster. Every backend draws the same picture.

## Building the engine

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

This builds the static library `zerofg` (alias `zerofg::zerofg`). The shaders
ship compiled (`shaders/prebuilt`), so a host needs no shader tools. With
Python 3, `glslangValidator` and `spirv-opt` from the Vulkan SDK (set
`VULKAN_SDK`, or put both on `PATH`) they are compiled from `shaders/`
instead. `-DZEROFG_PREBUILT_SHADERS=ON|OFF` forces one or the other.

For byte-for-byte checks use glslang 16.7.0 and SPIRV-Tools v2026.5
(Vulkan SDK packages 1.4.370.0). Other versions can assign different SPIR-V
IDs. Set `ZEROFG_GLSLANG_VALIDATOR` and `ZEROFG_SPIRV_OPT` as CMake file paths
to select specific binaries. In a fresh build with default shader options,
use `cmake --build build --target zerofg_check_prebuilt_shaders`. After changing
a shader, build `zerofg_update_prebuilt_shaders` and commit the changed
headers. Both targets cover the default and optional RGBA8 formats, even
when the library itself is built without direct RGBA8 output.

The Vulkan headers come from
`find_package(Vulkan)`, or from `-DZEROFG_VULKAN_HEADERS_DIR=<dir>`; with the
Android NDK toolchain, the NDK's own headers are used. The library never links
a Vulkan loader: every entry point comes from the `vkGetInstanceProcAddr` you
pass in.

```cmake
add_subdirectory(third_party/ZeroFG)
target_link_libraries(my_host PRIVATE zerofg::zerofg)
```

Or let CMake fetch it:

```cmake
include(FetchContent)
FetchContent_Declare(zerofg
  GIT_REPOSITORY https://github.com/ZeroFGLabs/ZeroFG.git
  GIT_TAG v1.4.0)
FetchContent_MakeAvailable(zerofg)
target_link_libraries(my_host PRIVATE zerofg::zerofg)
```

Built and checked on Windows (clang, llvm-mingw) and Android (NDK r29,
arm64-v8a). The presenter builds in any Android host through
[`host/portable`](host/portable/), whose README lists what a host has to do.

ZeroFG 1.2 to 1.4 have been runtime-validated in games on the Adreno 840
(Xendroid+, x2 to x4). The engine is also timed on the Adreno 650 and checked
against ground truth on a Radeon Vega in the laboratory.

## Support ZeroFG

If you enjoy ZeroFG and would like to support its continued open-source
development and testing, [buy us a coffee](https://buymeacoffee.com/Hy300leosquizz).
Every contribution is genuinely appreciated!

## Contact

Questions, integration help and collaboration: **fgzerofg@gmail.com**.

## Development and credits

ZeroFG is developed through human–AI collaboration.

- **hy300leosquizz** ([`hy300leosquizz-ctrl`](https://github.com/hy300leosquizz-ctrl)) — creator and maintainer. Lawyer by trade, Formula 1 podcast presenter by passion, and software architect by sheer determination and curiosity, developing latent talents after asking himself whether he could modify a few features in emulators and falling down the rabbit hole for months: he drew the architecture, set the direction, had an instinct trust rate of 98%, became an expert in Vulkan and in frame generation features and capabilities, made every final call, and ran every test on his own phones, usually a hot one.
- **Zeromeia** — the project name for an AI development collaborator powered by ChatGPT by OpenAI: architecture, runtime and log analysis, experiment design, code review, documentation and release preparation.
- **Zé Raio** — the project name for an AI development collaborator powered by Claude by Anthropic: implementation, the measurement laboratory, log analysis, documentation and release preparation.

### Members of ZeroFGLabs

Two people who took ZeroFG as their own, and keep making it faster, lighter and
sturdier:

- **daniel-h-0** ([`daniel-h-0`](https://github.com/daniel-h-0)) — engine and shaders.
- **Enzo** ([`EnzoDLofi`](https://github.com/EnzoDLofi)) — engine and presenter.

### Contributors

- **J1coding** ([`J1coding`](https://github.com/J1coding)) — the iOS adaptation. He brought ZeroFG to the iPhone in ARMSX3's iOS port ([ARMSX2/ARMSX3#383](https://github.com/ARMSX2/ARMSX3/pull/383)) and wrote the host kit's Apple path (MoltenVK): frames handed over as Metal textures, timelines on Metal shared events in place of sync files, device B on a queue family of its own, present targets on Core Animation's clock and capped under its hidden ~35 ms lead limit, and the presenter holding its work while the app is in the background. See [`host/portable`](host/portable/README.md#apple-ios).

AI-generated analysis, designs, code and documentation are engineering inputs. Final decisions, device testing, validation and publication stay with the human maintainer. The names Zeromeia and Zé Raio describe the project's use of ChatGPT and Claude and do not imply sponsorship or endorsement by OpenAI or Anthropic.

## License

Dual-licensed: you may use ZeroFG under the **Apache License, Version 2.0**
([`LICENSE`](LICENSE)) or under the **GNU General Public License, version 2 or
(at your option) any later version** ([`LICENSE-GPL-2.0`](LICENSE-GPL-2.0)), at
your option (`SPDX-License-Identifier: Apache-2.0 OR GPL-2.0-or-later`).

The GPL option lets ZeroFG go into hosts that are GPL-2.0-only, such as RPCS3
and its ports, which cannot take Apache-2.0 code. Every other host can keep
using it under Apache-2.0 exactly as before.

Unless you state otherwise, a contribution you submit for inclusion in ZeroFG
is dual-licensed the same way, with no additional terms or conditions.

Bringing ZeroFG into your project? [`ATTRIBUTION.md`](ATTRIBUTION.md) has a
ready-to-paste notice and says what each license asks of you.

The standalone packages in [`legacy/rc4`](legacy/rc4/) and
[`legacy/bacteria`](legacy/bacteria/) are under the MIT license instead, each
with its own `LICENSE` and `THIRD_PARTY_NOTICES.md`.

Three files keep Xenia's BSD 3-Clause license, which goes with either option
([`LICENSE-Xenia`](host/xendroid/LICENSE-Xenia)): in `host/xendroid/`,
`vulkan_presenter_zerofg_device_context.inc` (adapted from Xenia's presenter)
and `xendroid_glue/vulkan_presenter_zerofg_glue.cc` (an excerpt of it); and
`host/portable/include/xenia/base/frame_stats.h`, from XenDroid's Xenia source
tree. A provenance check found no code shared with Xenia or XenDroid in any
other file.
