<a name="snapref-moss"></a>
<p align="center">
  <img src="assets/moss-v4/hero.png" width="100%" alt="SnapRef Moss v4 Stable · Penumbra">
</p>

# SnapRef Moss v4 Stable

**Two portraits, one crew.** On the boat below, one woman takes the tiller and the other pulls the line. Drop both portraits into a single **SnapRef Moss** node in ComfyUI. Use the prompt to direct the action, frame the shot and set the light.

<p align="center">
  <a href="https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/resolve/main/snapref_moss_v4.safetensors?download=true"><img src="https://img.shields.io/badge/FP32-2.91_GB-89d8b4?style=flat-square&amp;labelColor=213a32" height="24" alt="Download FP32 · 2.91 GB"></a>
  <a href="https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/resolve/main/snapref_moss_v4_fp8.safetensors?download=true"><img src="https://img.shields.io/badge/FP8-740_MB-89d8b4?style=flat-square&amp;labelColor=213a32" height="24" alt="Download FP8 · 740 MB"></a>
  <a href="comfyui_nodes/snapref_moss"><img src="https://img.shields.io/badge/ComfyUI_Node-314b52?style=flat-square" height="24" alt="ComfyUI node and installation guide"></a>
  <a href="https://raw.githubusercontent.com/ArcAnima/SnapRef/main/comfyui_nodes/snapref_moss/workflows/snapref_moss_v4.json"><img src="https://img.shields.io/badge/Workflow-314b52?style=flat-square" height="24" alt="Download workflow"></a>
  <a href="https://ko-fi.com/luis3207"><img src="https://img.shields.io/badge/Support-FF5E5B?style=flat-square&amp;logo=kofi&amp;logoColor=white" height="24" alt="Support SnapRef on Ko-fi"></a>
  <a href="https://discord.gg/9JfBRpAmPZ"><img src="https://img.shields.io/badge/Discord-5865F2?style=flat-square&amp;logo=discord&amp;logoColor=white" height="24" alt="SnapRef announcements on Discord"></a>
</p>

<p align="center">
  <a href="https://ko-fi.com/luis3207"><picture>
    <source media="(max-width: 560px)" srcset="assets/moss-v4/support-compact.svg">
    <img src="assets/moss-v4/support.svg" width="100%" alt="Please support SnapRef! So far, I’ve covered 99.9% of SnapRef’s development costs out of pocket. Your support helps pay for GPU time for the next training run. Support SnapRef on Ko-fi">
  </picture></a>
</p>

[Try the demo](https://huggingface.co/spaces/0ppxnhximxr/snapref-moss-v4) · [Model card](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4) · [Civitai](https://civitai.com/models/3028191/snapref?modelVersionId=3528526) · [Moss quick start](#quick-start-for-snapref-moss) · [Reference modes](#reference-modes) · [Examples](#everyday-scenes) · [SnapRef for Anima](#snapref-for-anima)

<img src="assets/moss-v4/00_gallery.jpg" width="100%" alt="Eight scenes made with SnapRef Moss v4, from a yacht in motion to a night ferry">

**Choose your base first.** This release pairs with [MOSS-Image Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base). If you use Anima, jump to [SnapRef v3](#snapref-for-anima). Each family has its own weights and ComfyUI node.

## Quick start for SnapRef Moss

1. Use a ComfyUI build with native MOSS-Image support. We tested the workflow on ComfyUI 0.49.0 with an H100.
2. Copy [`comfyui_nodes/snapref_moss`](comfyui_nodes/snapref_moss) into `ComfyUI/custom_nodes/` or extract the [v4 node ZIP](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/resolve/main/ComfyUI-SnapRef-Moss.zip?download=true) there. Keep only one Moss installation. Cloning the whole repository into `custom_nodes` installs the Anima node. Both nodes can coexist.
3. Choose **one** v4 adapter and use the paths below. Keep the three base files if you already have them.
4. Restart ComfyUI, refresh the browser and drag the [starter workflow](https://raw.githubusercontent.com/ArcAnima/SnapRef/main/comfyui_nodes/snapref_moss/workflows/snapref_moss_v4.json) onto the canvas. Select your file in **SnapRef Moss**. The workflow defaults to FP32.
5. Drop one portrait onto the first card and queue **Winter citrus**. Leave the seed at `471011` and swap the portrait to try the comparison in Figure 02.

| File | Folder inside `ComfyUI/models/` |
|---|---|
| [FP32 · 2.91 GB](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/resolve/main/snapref_moss_v4.safetensors?download=true) or [FP8 · 740 MB](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/resolve/main/snapref_moss_v4_fp8.safetensors?download=true) | `snapref_moss/` |
| [moss_image_base_bf16.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_base_bf16.safetensors) | `diffusion_models/` |
| [qwen3.5_9b_bf16.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/text_encoders/qwen3.5_9b_bf16.safetensors) | `text_encoders/` |
| [flux2-vae_small.safetensors](https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/vae/flux2-vae_small.safetensors) | `vae/` |

[Node guide](comfyui_nodes/snapref_moss/README.md) · [한국어 안내](comfyui_nodes/snapref_moss/README.ko.md) · [Workflow source](comfyui_nodes/snapref_moss/workflows/snapref_moss_v4.json)

**FP8** saves about 75% of the download. The [bundled node 4.1.0](comfyui_nodes/snapref_moss) restores the matrices to BF16 when it loads them. Small details can change at the same seed.

## Reference modes

| Mode | Give the node | Put in the prompt |
|---|---|---|
| **Character** | One portrait or several views | The scene, action and any details you want to preserve |
| **Character & Style** | Pictures that guide both identity and rendering | A new scene for that character |
| **Style** | Artwork with the linework, lighting or palette you want | The subject, clothing, pose and setting |
| **Mix** | A role for each card, **Char**, **Style** or **C&S** | A scene that brings those inputs together |

**Same character** combines views of a single subject. Switch to **Separate characters** and give each person one picture for a group of two, three or four. In Mix, **Char** and **C&S** contribute people. A **Style** card only guides the rendering. Eight available card slots include the style inputs.

**Node 4.1.0** adds independent **Character strength** and **Style strength** controls in Character & Style and Mix. Start both at `1.0`. Try Style at `0.6` for a lighter touch while keeping Character fixed. Set either to `0` to turn off that role. The panel converts older Style share settings on load. Keep your v4 weights.

Lower Fidelity a little if the reference outfit keeps returning. For connected image and mask inputs, use [SnapRef Moss (Advanced)](comfyui_nodes/snapref_moss) with `style_share` at `-1` for independent controls.

## Everyday scenes

### One card per person

Write the head count first. Give each person a place, an action and one distinctive feature. The four-person prompt describes a woman holding a lantern at the upper left, a blonde reaching for a key below her, a redhead at the lower right and a woman in a cap turning the wheel above her.

<img src="assets/moss-v4/04_ensemble.jpg" width="100%" alt="Three printmakers lift a sheet of paper. Four explorers stand on blue steps around a lock.">

Reference order does not lock anyone to a position. Clothing and accessories can move between people, especially in crowded frames. The examples use appearance cues in the prompt as well as pictures.

<details>
<summary><strong>Two people, four actions</strong> · boat, tram, airport and rehearsal</summary>

<img src="assets/moss-v4/03_duo.jpg" width="100%" alt="Four two-person scenes and the two portraits used in each">

</details>

### Three cards for one person

Turn off **Separate characters**. Each column uses three views of a single outfit. The seed and prompt stay fixed within a row. Compare the sleeve by the train window, then the collar in the aquarium light.

<img src="assets/moss-v4/05_wardrobe.jpg" width="100%" alt="The same person in casual clothes and a uniform, using three references per outfit">

<details>
<summary><strong>One portrait, different scenes</strong> · workshop, orchard, ferry and roller rink</summary>

<img src="assets/moss-v4/01_character.jpg" width="100%" alt="A ceramic artist and a porcelain swallow over three scenes">

<img src="assets/moss-v4/02_cast.jpg" width="100%" alt="Two portraits take turns in a snowy orchard and on a night ferry. Within each row only the portrait changes.">

<img src="assets/moss-v4/08_rink.jpg" width="100%" alt="A skater opening a roller rink and taking the first lap">

</details>

### One character, a second picture for style

Choose **Mix**. Set the portrait to **Char** and the artwork to **Style**. To reproduce these panels, set Character strength to `0.40` and Style strength to `0.60`. Look closely at the face outline, the edges of the hair and the light on the cheeks.

<img src="assets/moss-v4/07_mix.jpg" width="100%" alt="The same conductor in Character mode and two Mix runs with different style references">

<details>
<summary><strong>Style alone</strong> · one potter, two treatments</summary>

The prompt describes the potter and the porcelain hare. Only the Style input changes.

<img src="assets/moss-v4/06_style.jpg" width="100%" alt="Two ways of rendering the same potter, with enlarged details of the glasses and hair">

</details>

[All 21 prompt pairs and settings](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/blob/main/EXAMPLES.md) · [Results without reference thumbnails](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/resolve/main/Everyday-results-only.zip?download=true) · [Checksums](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/resolve/main/SHA256SUMS)

**Generation settings** · MOSS-Image Base BF16 · 28 steps · Euler · simple · CFG 4 · denoise 1 · skip-layer guidance on single block 22, start 0, end 1.

The gallery contains selected FP32 renders. We also ran ten configurations with each of the two files on an H100, including a group of four and a two-person Mix. Each configuration used one seed. Both files completed all ten runs.

**If the reference seems to have no effect**, check the chosen adapter, active cards and their strength. An empty node passes the base model through. Transparent PNGs can define the foreground. For opaque pictures, automatic background removal uses optional `onnxruntime` and [isnetis.onnx](https://huggingface.co/skytnt/anime-seg/resolve/main/isnetis.onnx). Place the segmentation file in `models/snapref_moss/` for offline use.

[Earlier Moss PRE1 release](#snapref-moss-pre1) · [License](#license)

---

## SnapRef for Anima

<p align="center">
  <img src="assets/v3/hero.jpg" width="100%" alt="SnapRef v3 stable, reference adapter for Anima: two characters in one picture">
</p>

> [!NOTE]
> **SnapRef v3 puts two characters in one picture.** Give [Anima](https://huggingface.co/circlestone-labs/Anima)
> one picture of each character, tick **Two characters** and write only the scene: no masks, no regions, no training
> per character. It is a new adapter trained from scratch: one file holds every mode (Character & Style,
> Character, Style and Mix), with better one-character and Style results than v2. This is the stable release of v3.
> For MOSS-Image, see [SnapRef Moss v4 Stable](#snapref-moss).

> [!IMPORTANT]
> **Like SnapRef?** A ⭐ on [GitHub](https://github.com/ArcAnima/SnapRef) or a coffee on
> [Ko-fi](https://ko-fi.com/luis3207) keeps the GPUs running.

<p align="center">
  <a href="https://huggingface.co/0ppxnhximxr/snapref-v3"><img src="https://img.shields.io/badge/🤗%20weights-snapref--v3%20stable-e9c046" alt="weights v3 stable"></a>
  <a href="https://huggingface.co/spaces/0ppxnhximxr/snapref-v3"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Try%20SnapRef%20v3-ffcc4d" alt="Try SnapRef v3 on Hugging Face Spaces"></a>
  <a href="https://huggingface.co/0ppxnhximxr/snapref-v2s"><img src="https://img.shields.io/badge/🤗%20weights-snapref--v2s%20PRE1-ff5a1f" alt="weights v2s PRE1"></a>
  <a href="https://civitai.com/models/3028191/snapref?modelVersionId=3513887"><img src="https://img.shields.io/badge/Civitai-SnapRef-1769ff" alt="Civitai SnapRef"></a>
  <a href="https://ko-fi.com/luis3207"><img src="https://img.shields.io/badge/Ko--fi-Support_SnapRef-ff5e5b?logo=kofi&amp;logoColor=white" alt="Support SnapRef on Ko-fi"></a>
  <a href="https://discord.gg/9JfBRpAmPZ"><img src="https://img.shields.io/badge/Discord-Join_SnapRef-5865F2?logo=discord&amp;logoColor=white" alt="Join the SnapRef Discord"></a>
  <a href="https://huggingface.co/circlestone-labs/Anima"><img src="https://img.shields.io/badge/base-Anima%20v1.0-4b5bd6" alt="base model"></a>
  <a href="comfyui_nodes/snapref"><img src="https://img.shields.io/badge/ComfyUI-custom%20node-1b1b1f" alt="ComfyUI"></a>
  <a href="https://github.com/ArcAnima/SnapRef/blob/main/LICENSE"><img src="https://img.shields.io/badge/code-Apache--2.0-2ea44f" alt="code license"></a>
</p>

<p align="center">
  <b>Two pictures in. Two characters out.</b><br>
  One picture per character, and each keeps its own hair, face and outfit.<br>
  One picture still gives the character, or only the art style, in any pose and scene, and does it better than v2.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#install-update-or-remove-with-an-ai-agent">Install with an agent</a> ·
  <a href="#v3-two-characters">Two characters</a> ·
  <a href="#mix-a-character-picture-and-a-style-picture">Mix</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#changelog">Changelog</a> ·
  <a href="https://huggingface.co/0ppxnhximxr/snapref-v3">Model card</a> ·
  <a href="https://huggingface.co/spaces/0ppxnhximxr/snapref-v3">Try the demo</a> ·
  <a href="#snapref-moss">SnapRef Moss</a>
</p>

<img src="assets/v3/gallery_wall.jpg" width="100%" alt="A wall of nineteen SnapRef v3 outputs in different places and lights, nine of them with two characters, and a strip with the twenty reference pictures they started from">

<sub>Nineteen outputs from twenty reference pictures. Nine of them hold two characters, each from its own picture.
Every picture was made from one reference picture per character and a prompt for the scene. The strip at the bottom
shows the pictures that went in.</sub>

---

This repository contains the ComfyUI nodes and the training, data generation and evaluation code for **SnapRef**,
a reference adapter for [Anima](https://huggingface.co/circlestone-labs/Anima) base v1.0.
**[v3](https://huggingface.co/0ppxnhximxr/snapref-v3)** is the current Anima release, trained from
scratch on about 700,000 generated pictures, with a **Two characters** check, every mode in one file and better
one-character and Style results than v2. It is the stable release.
**[v2s PRE1](https://huggingface.co/0ppxnhximxr/snapref-v2s)** (v2a stable plus Style mode) and
**[v2a stable](https://civitai.com/models/3028191/snapref?modelVersionId=3457619)** remain available;
[v1a](https://huggingface.co/0ppxnhximxr/snapref-v1a),
[v1b](https://huggingface.co/0ppxnhximxr/snapref-v1b) and the earlier
[pre1](https://huggingface.co/0ppxnhximxr/snapref-v2a-pre1) /
[pre2](https://huggingface.co/0ppxnhximxr/snapref-v2a-pre2) builds remain available for comparison.
The node in `comfyui_nodes/snapref/` supports all of these adapter versions.

Download v3 from [Hugging Face](https://huggingface.co/0ppxnhximxr/snapref-v3). SnapRef is also on
[Civitai](https://civitai.com/models/3028191/snapref?modelVersionId=3513887), together with the node and workflows ZIP. Try it in the
[demo Space](https://huggingface.co/spaces/0ppxnhximxr/snapref-v3).

## Highlights

|  |  |
|---|---|
| 👥 **Two characters** <sup>new in v3</sup> | One picture per character and one check. Each character keeps its own hair, face and outfit: no masks, no regions, no training per character. |
| 🧑‍🎨 **Two characters and a style picture** <sup>new in v3</sup> | In Mix, two pictures give the characters and a third gives the art style. |
| 📦 **One file, every mode** <sup>new in v3</sup> | Character & Style, Character, Style, Mix and Two characters in `snapref_v3.safetensors`. |
| 📈 **Better with one character and in Style** <sup>new in v3</sup> | Trained again from scratch on about 700,000 pictures: improved over v2 in Character & Style, Character and Style. |
| 🖌️ **Style mode** | Any character, written in the prompt, in the art style of a picture. The picture's character stays out. |
| 🖼️ **Several style pictures** | Several pictures by the same artist, each with its own Strength, for a steadier style. |
| 🧪 **Mix** <sup>experimental</sup> | A character picture and a style picture in one generation: every picture has its own mode. |
| ⚡ **Fast** | The reference is encoded once and its keys/values are cached. Generation is about 15 % slower than plain Anima, and faster than the other Anima reference adapters. |
| 🎯 **Scene-only prompts** | No character name, appearance or artist tags. The reference carries them. |
| 🔌 **Drop-in node** | One ComfyUI node patches the model. Works with the bf16 and the FP8 Anima base. |
| 🎨 **Character reference** | `mode char` takes the character and leaves the reference's art style behind (much stronger in v2a). |
| 🧩 **Several references, one character** | `image_2`, `image_3`: e.g. an upper-body shot for the face and a full-body shot for the outfit. |
| ⚖️ **Reference weights** | `weight_1` … `weight_3`: how much each reference counts, without slowing generation down. |

## Install, update or remove with an AI agent

An AI coding agent that can reach the computer your ComfyUI is on can do the setup for you. Copy this into it:

```text
Set up SnapRef in my ComfyUI. Download https://raw.githubusercontent.com/ArcAnima/SnapRef/main/AGENT_SETUP.md,
read the whole file, and follow it exactly: ask me each of its questions and wait for my answer before every step.
```

The agent asks you three short questions, one at a time: what to do (install or update, or remove), which node
(**SnapRef for Anima**, **SnapRef Moss** or both), and which ComfyUI. It changes nothing before the third answer.
For Moss v4, use the [v4 package](#quick-start-for-snapref-moss) above. The agent setup guide for Anima and Moss PRE1 is in [`AGENT_SETUP.md`](AGENT_SETUP.md).

## Quick start

Or [let an AI agent do steps 2 and 3](#install-update-or-remove-with-an-ai-agent).

1. Install Anima base v1.0 with its text encoder and VAE in ComfyUI.
2. Copy [`comfyui_nodes/snapref/`](comfyui_nodes/snapref) from this repository to `ComfyUI/custom_nodes/snapref/`
   and restart ComfyUI. It supports all SnapRef versions for Anima, and **Two characters, Mix and Style mode need it**.
   If SnapRef is already installed, update that copy in place (replace its files, or `git pull` if you cloned this
   repository into `custom_nodes`) and **keep only one SnapRef in `custom_nodes`**: when two copies are installed,
   the one that loads second is skipped, so an older copy can hide the Two characters check or Style mode.
3. Put the weights in `ComfyUI/models/loras/`:

   | weights | |
   |---|---|
   | [`snapref_v3.safetensors`](https://huggingface.co/0ppxnhximxr/snapref-v3/resolve/main/snapref_v3.safetensors?download=true) | newest, stable: Two characters, Character & Style, Character, Style and Mix in one file, 764 MB |
   | [`snapref_v3_fp8.safetensors`](https://huggingface.co/0ppxnhximxr/snapref-v3/resolve/main/snapref_v3_fp8.safetensors?download=true) | optional FP8 storage variant of v3, about 392 MB (about 49% smaller); the node restores it to BF16 for inference. Results can differ slightly from the BF16 file |
   | [`snapref_v2s_pre1.safetensors`](https://huggingface.co/0ppxnhximxr/snapref-v2s/resolve/main/snapref_v2s_pre1.safetensors?download=true) | v2a stable + Style mode (preview), 543 MB |
   | [`snapref_v2s_pre1_fp8.safetensors`](https://huggingface.co/0ppxnhximxr/snapref-v2s/resolve/main/snapref_v2s_pre1_fp8.safetensors?download=true) | optional FP8 storage variant of v2s PRE1, about 278 MB (about 49% smaller); the node restores it to BF16 for inference. Character & Style and Character results are identical to the v2a FP8 file; Style results can differ slightly from the BF16 file |
   | [`snapref_v2a.safetensors`](https://civitai.com/models/3028191/snapref?modelVersionId=3457619) | stable; public download on Civitai |
   | [`snapref_v1a.safetensors`](https://huggingface.co/0ppxnhximxr/snapref-v1a) | previous stable release; public download |
   | [`snapref_v2a_pre2.safetensors`](https://huggingface.co/0ppxnhximxr/snapref-v2a-pre2) | earlier preview |
   | [`snapref_v2a_pre1.safetensors`](https://huggingface.co/0ppxnhximxr/snapref-v2a-pre1) | earlier preview |
   | [`snapref_v1b.safetensors`](https://huggingface.co/0ppxnhximxr/snapref-v1b) | twice the LoRA rank of v1a |

   v1a, v1b, v2a stable ([on Hugging Face](https://huggingface.co/0ppxnhximxr/snapref-v2a)) and the preview builds
   also have FP8 variants; the v2a file linked above is bf16. FP8 files store the LoRA matrices as E4M3FN with
   per-row scales; results can differ slightly from the bf16 file.
4. Open one of the [eleven v3 workflows](https://huggingface.co/0ppxnhximxr/snapref-v3/tree/main/workflows):
   `snapref_v3_two_characters.json` for two characters, `snapref_v3_simple.json` for one character,
   `snapref_v3_style.json` for Style mode, `snapref_v3_mix.json` for [Mix](#mix-a-character-picture-and-a-style-picture).
   Choose your pictures in the **SnapRef** node and queue. The
   [ten v2s workflows](https://huggingface.co/0ppxnhximxr/snapref-v2s/tree/main/workflows) and the
   [v2a node and workflows ZIP](https://civitai.com/api/download/models/3457619?type=Archive&format=Other) are
   configured for the older files; for Two characters, Mix and Style mode, use the node from this repository.

In Character & Style and Character, write only the scene:

```text
masterpiece, best quality, score_7, safe, 1girl, solo, full body, sitting, crossed legs, bench, street, night
```

With **Two characters** on, write the scene and keep the people tag. With only one picture, add the other
character's tags after the people tag:

```text
masterpiece, best quality, score_7, safe, 2girls, cowboy shot, walking, side-by-side, looking at another, smile,
snowing, winter, street, lamppost, evening, twilight, warm lighting, depth of field
```

In Style mode, write the character and the scene, as you would without a reference:

```text
masterpiece, best quality, score_7, safe, 1girl, solo, short silver hair, blue eyes, maid, apron,
holding tray, cafe interior, smile, cowboy shot
```

> [!NOTE]
> SnapRef is not a regular LoRA. Load it with a SnapRef node, not with LoraLoader.

**Three nodes.**

| node | for | inputs |
|---|---|---|
| **SnapRef** | everyone | up to eight pictures picked inside the node (click or drop), Mode (*Character & Style* / *Character* / *Style* / *Mix*), the **Two characters** check, Strength per picture, Fidelity |
| **SnapRef (Advanced)** | full control | every setting (below and in the [v1a model card](https://huggingface.co/0ppxnhximxr/snapref-v1a#settings)); saved workflows open on it unchanged |
| **SnapRef (Mix)** | Mix with pictures from other nodes | `character` and `style` image sockets, a Strength for each side, Fidelity, `two_characters`; see [Mix](#mix-a-character-picture-and-a-style-picture) |

**Four modes and one check.**

| SnapRef | SnapRef (Advanced) | from the pictures | in the prompt |
|---|---|---|---|
| Character & Style | `cs` | the character and its art style | only the scene |
| Character | `char` | only the character | the scene; add artist or style tags for the style |
| **Style** <sup>v2s, v3</sup> | `style` | only the art style; the character stays out | the character and the scene |
| **Mix** <sup>v2s, v3</sup> | use SnapRef (Mix) | each picture has its own role: C&S, Char or Style | the scene; the character too, when no picture gives one |
| **+ Two characters** <sup>v3</sup> | `two_characters` | every character picture is a different character, two at most | the scene with a people tag such as `2girls` |

Style needs an adapter with a style branch: `snapref_v3.safetensors` or `snapref_v2s_pre1.safetensors`. With
v2a or older files the Style button is dimmed; a workflow saved in Style mode keeps that setting and shows a warning
until you select such a file. **Two characters** needs an adapter with a two-character branch,
`snapref_v3.safetensors`; with other files, and in Style mode, the check is dimmed.
Character & Style, Character and Style use one mode for every picture in the node. To use a character picture and
a style picture in the same generation, choose [**Mix**](#mix-a-character-picture-and-a-style-picture).

After filling two pictures, click the square **+** button to the right of **Character** to add another
reference slot (up to eight pictures of the same character, or in Style mode by the same artist). Each picture
has its own Strength; Fidelity applies to all references. Existing one- and two-picture workflows remain compatible.
With **Two characters** on, the pictures are different characters and the node reads two of them at most.

On the simple node, **Strength** is how much a picture counts (1 = as trained, 0 = off, 2 = twice) and
**Fidelity** trades detail for prompt freedom (1 = every detail of the picture; lower also lets the negative
prompt branch read the picture, so the prompt is followed more freely, about 12 % slower). In Style mode,
Strength above `1.0` starts to bring in the pictures' character.

**Fidelity** is also available on the advanced node (0–1, default 1). It is ignored when
`ref_in_uncond` or `ref_guidance_on` is on. It is appended after the existing inputs to preserve saved workflows.

Inputs of SnapRef (Advanced) added for v2a:

| new node input | default | |
|---|---|---|
| `image_2`, `image_3` | | more references of the **same** character (e.g. full body when `image` is an upper-body shot) |
| `use_batch` | off | use every image of an IMAGE batch as a reference |
| `multi_layout` | `separate` | `separate`: each reference on its own. `stitch`: side by side in one reference (same speed as one image) |
| `weight_1` … `weight_3` | 1.0 | how much each reference counts (0–2, 0 = skipped); separate layout only |

The new inputs sit at the end of the node, so saved v1 workflows open unchanged.

For v2s, `mode` gains `style`. In `style`, keep `strength` at `0.0` and `ref_caption` empty; `image_2` and
`image_3` can be more pictures by the same artist.

For v3, `two_characters` (off by default) is the last input. On, `image` and `image_2` are two different
characters: keep `multi_layout` at `separate` and `ref_caption` empty; a third picture is an error.

## Anima-2.9B and Anima-3.8B block routing

All SnapRef nodes automatically recognize a 28-block adapter on Anima-2.9B's 40-block depth
expansion and Anima-3.8B's 52-block depth expansion (as well as a 40-block adapter on 52-block
Anima-3.8B). Adapter hooks follow the original layers at
`0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 20, 22, 23, 25, 26, 28, 29, 31, 32, 34, 35, 37, 38, 39`
on 2.9B and
`0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 26, 29, 30, 33, 34, 37, 38, 41, 42, 45, 46, 49, 50, 51`
on 3.8B.
The inserted layers keep their own weights, and reference K/V caches retain all 40 or 52
actual layer positions. Native layouts keep their original routing. Other block-count
mismatches raise an error before generation rather than silently using the wrong layers.
No extra node or setting is needed.

This corrects weight routing; it does not establish reference quality on 2.9B/3.8B or their
finetunes, since the adapters were trained on Anima base v1.0. CPU hook, reference-cache,
and model-reload regressions can be run with `python -m unittest discover -s tests -v`
(PyTorch and safetensors required, no ComfyUI or checkpoints).

## v3: Two characters

Put one picture of each character into the **SnapRef** node and tick **Two characters**. The prompt names only the
scene: no hair, eye or outfit tags, no masks and no regions. The figures use
**CFG 4.5 · Euler / simple · 28 steps · Strength 1.0 · Fidelity 1.0** on Anima base v1.0.

<img src="assets/v3/two_characters.jpg" width="100%" alt="Two reference pictures, a girl in a grey hoodie and a girl in an orange hoodie, and the output: both walking down a snowy street at dusk. Below, three other pairs in other scenes with their reference pictures in the corner">

<sub>Character & Style with Two characters on. The large picture is shown at 100 % and cut at the bottom; the full
prompt is printed under it. The three pictures below use other pairs with the same settings.</sub>

> [!TIP]
> **Two characters in three steps.** Put a picture of each character in the first two slots, tick
> **Two characters**, and write the scene with a people tag (`2girls`, `2boys`, `1girl, 1boy`).
> With only one picture, add the other character's tags after the people tag, then the scene.

The check works in **Character & Style**, which is what it was trained in, and in **Character** and **Mix**.
In **Style** it is dimmed, because Style takes no character from the pictures. It reads two characters at most, and
which of the two stands on the left is not something the node can set. It needs an adapter with a two-character
branch: `snapref_v3.safetensors`.

### v2 and v3 on the same inputs

The same two pictures, the same prompt and seeds 1 to 12, with nothing left out. v2 was never trained on two
characters and reads two pictures as two views of one character, so it blends them.

<img src="assets/v3/v2_vs_v3.jpg" width="100%" alt="Twelve seeds of the same sunflower-field prompt with the same two reference pictures: the v2 rows mostly show two red-haired girls who both have rabbit ears, the v3 rows show the red-haired character and the white-haired rabbit-eared character">

<sub>Top: v2 (the v2s PRE1 file); in most cells both figures have the red hair of one picture and the rabbit ears
of the other. Bottom: v3 with Two characters on. Every cell is the same-size cut around the two people. On 200 test pairs, v2 drew both characters with the right heads in 51 and v3 in 184
(see <a href="#evaluation">Evaluation</a>). The count is about heads: in 8 of the 12 v3 cells the white-haired
character's outfit is partly or wholly wrong.</sub>

### Two characters and an art style

[**Mix**](#mix-a-character-picture-and-a-style-picture) gives every picture its own role, so two pictures can give
the characters and a third the art style. Set the two character pictures to **Char**, the third to **Style**, and
tick **Two characters**.

<img src="assets/v3/mix_two_characters.jpg" width="100%" alt="Two character pictures and three style pictures. Top row: the two characters in a sunflower field with no style picture and with each of the three style pictures. Bottom row: the same with the box unticked, where the two figures blend into one character">

<sub>Same prompt and seed in every cell. Top row: no style picture, then three different style pictures.
Bottom row: the same pictures with the box unticked, shown as they came. The two numbers were measured with one
style picture and an earlier checkpoint of the two-character branch (10,000 steps; the released file has 15,000).
This combination was never trained.</sub>

### One file, four modes

One scene and one seed, used six ways. Picture A shows a character; picture B is a picture in another art style.

<img src="assets/v3/mode_map.jpg" width="100%" alt="A two by three table of one cherry-blossom canal scene: prompt only, Style with picture A, Style with picture B, Character with picture A, Character and Style with picture A, and Mix with A as the character and B as the style">

<sub>Top row: the character is written in the prompt (no SnapRef, Style with A, Style with B). Bottom row: the
character comes from picture A (Character, Character & Style, Mix with B as the style picture). All six cells show
the same cut of the picture.</sub>

### More v3 figures

<details>
<summary><strong>Style mode with five style pictures, one picture in nine scenes</strong></summary>

<img src="assets/v3/style_looks.jpg" width="100%" alt="Two prompted scenes, a girl in a library and a girl in a yellow raincoat among hydrangeas, each drawn without SnapRef and with five different style pictures; a row of face crops at 100 percent under the first scene">

<sub>Style mode. One style picture per column; the left column is Anima without SnapRef. Same prompt and seed in
each row. Some pictures change the palette and the lighting more than the way the face is drawn, and a strong color
in a style picture can carry over (the red light of S4).</sub>

<img src="assets/v3/one_picture_many_worlds.jpg" width="100%" alt="One reference picture of a blonde fox-eared character in a dark coat and nine outputs in different places; below, three pairs of 100 percent crops comparing ears and face, collar and tassels, and an orb with rings in the reference and in a result">

<sub>Character & Style, one reference picture, nine prompts that name only the scene. The bottom row sets a 100 %
crop of the reference next to the same detail in a result. Very small parts are simplified (the gold clasp next to
the orb).</sub>

</details>

The [model card](https://huggingface.co/0ppxnhximxr/snapref-v3) has two more figures (twenty reference pictures in
twenty scenes; several pictures of one character with a Strength for each), the settings and the full evaluation.

## Mix: a character picture and a style picture

> [!NOTE]
> **Mix is experimental.** The adapter was trained with one mode at a time. Reading a character picture and a style
> picture in the same generation was never trained and is not part of the [evaluation](#evaluation). It works
> because only the reference side knows about modes: every picture is encoded in its own mode, and the model reads
> all of them the same way.

**Mix** gives every picture its own mode, so the character can come from one picture and the art style from
another. It needs an adapter with a style branch, such as `snapref_v3.safetensors` or
`snapref_v2s_pre1.safetensors`.

**In the SnapRef node,** choose **Mix**. Every card gets a small switch:

| switch | what the picture gives |
|---|---|
| **C&S** | the character, with the picture's own look |
| **Char** | only the character |
| **Style** | only the art style; the picture's character stays out |

The first picture starts as **Char** and the others as **Style**. Each card shows its role (CHARACTER or STYLE) in
the color of that mode, and the Prompt line under Fidelity says what to write for the pictures you put in.

**With pictures from other nodes,** use **SnapRef (Mix)** and connect `character` and `style`:

| SnapRef (Mix) input | default | |
|---|---|---|
| `character`, `character_2` | | pictures of the **same** character; with `two_characters` on, one picture of each of two characters |
| `style`, `style_2` | | pictures in the art style you want |
| `character_mode` | Character | *Character*: only the character. *Character & Style*: the character with its picture's own look |
| `character_strength`, `style_strength` | 1.0 | how much each side counts, linear (1 = as trained, 0 = left out) |
| `fidelity` | 1.0 | as on SnapRef: lower follows the prompt more freely |
| `two_characters` | off | v3: `character` and `character_2` are two different characters |

Either side can be left unconnected. An IMAGE batch counts every picture in it; a node reads eight pictures at most.
The character sockets and the style sockets carry the colors of the two modes, and a line under the inputs shows
what is connected and what to write in the prompt.

Write only the scene in the prompt, as in Character & Style:

```text
masterpiece, best quality, score_7, safe, 1girl, solo, sitting at a cafe table, holding a cup, smile, window, daylight
```

With style pictures alone, write the character as well, as in Style mode.

> [!TIP]
> **Which mode for the character picture?** **Char** takes the most from the style pictures. **C&S** also brings
> the character picture's own look, so the character stays closer to its picture and takes less from the style
> pictures. Start with Char and switch to C&S when the character drifts.

**Two characters in Mix** <sup>v3</sup>. Tick **Two characters** and give two character pictures next to the
style pictures: one picture per character, both with the **Char** role. See
[Two characters and an art style](#two-characters-and-an-art-style). Without the check, character pictures in Mix are
views of one character.

How Mix reads the pictures: a style picture is read from 10/28 of the model's depth on. In a small test (three
character and style pairs, two scenes, one seed) its style arrived through those blocks, and reading it in the earlier
blocks as well added almost nothing. The whole CFG batch runs in one model forward. Character & Style, Character
and Style are computed exactly as before.

## Earlier releases

Figures made with the older adapters. Their files remain available and keep working in the current node.

<details>
<summary><strong>v2s PRE1: Style mode (one prompt with different style pictures, the character stays out, several style pictures)</strong></summary>

**Style** takes only the art style of the pictures: line weight, color palette, lighting and shading. The character
comes from your prompt. The figures use **CFG 4.5 · Euler / simple · 28 steps · Fidelity 1.0** on Anima base v1.0.

<img src="assets/v2s-pre1/banner.jpg" width="100%" alt="Five Style-mode outputs, each with the style picture it was given underneath">

<sub>Each output is a different character written in the prompt (a maid, a boy with glasses, a reader in the park)
drawn in the art style of the picture under it. The last one uses five pictures by the same artist.</sub>

**One prompt, different style pictures**

Keep the prompt and the seed, change only the style picture.

<img src="assets/v2s-pre1/style_gallery.jpg" width="100%" alt="The same maid and the same boy drawn without a style picture and with four different style pictures, same seed in each row">

<sub>Same prompt and seed in every column of a row. The left column uses no style picture. Some pictures change
the palette and lighting more than the construction of the face; see <a href="#known-limitations">Known limitations</a>.</sub>

**The character stays out**

The same picture behaves differently in the two modes. **Character & Style** draws the character in the picture.
**Style** draws the character in your prompt, in the picture's style; the fox ears, the hat and the outfits of the
pictures do not carry over.

<img src="assets/v2s-pre1/style_vs_character.jpg" width="100%" alt="One picture used in Character & Style mode (the pictured character in a cafe) and in Style mode (a different prompted character in the same style)">

<sub>Same picture, same scene and same seed in each row. The Character & Style prompt describes only the scene;
the Style prompt adds the character (a silver-haired maid, a boy with glasses).</sub>

**Several style pictures**

Give several pictures by the same artist. What the pictures share is the art style, so several of them can
reinforce it. Below, five pictures of **two different characters** by one artist, each with its own Strength.

<img src="assets/v2s-pre1/multi_style.jpg" width="100%" alt="Five style pictures at the top; three scenes drawn with no style picture, one style picture and all five">

<sub>Same prompt and seed in each row. One picture already changes the rendering; five pictures can make it steadier
and closer to the set, more visibly in some scenes (bottom row) than in others. Several style pictures were not
part of training and are not in the evaluation below.</sub>

> [!TIP]
> **Style mode in three steps.** Choose **Style**, put one or more pictures in the art style you want into the
> picture slots, and write the character and the scene in the prompt. Keep Strength at `1.0` to start; lower a
> picture's Strength (for example `0.35`) when it pulls too much of its own look into the result.

</details>

<details>
<summary><strong>v2a stable (character scenes, character styles, multi-reference, reference weights)</strong></summary>

Character, style and multi-reference examples generated with the stable adapter on Anima base v1.0.
Character & Style and Character in v2s PRE1 are bit-identical to v2a stable, so these examples are also what
v2s draws in those modes.

<img src="assets/v2a-stable/banner.jpg" width="100%" alt="Four reference characters shown in a sunlit museum, a rainy station and a garden">

<sub>Four references, three scene prompts. Orange outlines mark the inputs. The prompts describe the scene,
pose and lighting without character names or appearance tags.</sub>

**Character styles**

Keep the reference, change the style prompt. These examples use `char` mode with watercolor, 1990s anime
and flat-color treatments; the scene and seed stay the same within each row.

<img src="assets/v2a-stable/character_styles.jpg" width="100%" alt="Two reference characters rendered in watercolor, 1990s anime and flat-color styles with matched seeds">

<sub>The reference supplies the character, while the style prompt changes the rendering. Fine details
such as eyewear and collars can still vary.</sub>

**Multi-reference**

Use **two pictures of the same character**: one with a clear face and another showing the full outfit.
In `separate` layout, the references are encoded individually and used together during generation.

<img src="assets/v2a-stable/multi_reference.jpg" width="100%" alt="Persica and Mia: two input views followed by matched-prompt, matched-seed results with one reference and two references">

<sub>One reference versus two, with the same prompt and seed in each row. The second-reference weight is
**1.0 for Persica** and **0.4 for Mia**. These are selected examples, not an aggregate improvement score.</sub>

**The same pair, another scene**

The same two pictures can guide a walking pose outdoors or a seated portrait in a study.
Keep `solo` in the prompt when you want one character.

<img src="assets/v2a-stable/multi_reference_scenes.jpg" width="100%" alt="Persica and Mia reference pairs used for an autumn walk and a quiet study scene">

<sub>Both references contribute to every output. These scenes use independently selected seeds;
the controlled one-versus-two comparison is the figure above.</sub>

**Reference weights**

Start with both weights at `1.0`. If a second picture changes the look too much, try lowering its weight.
`0.4` gives it a smaller contribution; `0` skips it. Per-reference weights apply in `separate` layout.

<img src="assets/v2a-stable/reference_weights.jpg" width="100%" alt="Persica at two fixed seeds: one reference, second-reference weight 0.4 and second-reference weight 1.0">

<sub>Each row keeps the prompt and seed fixed. The first-reference weight remains 1.0.
Higher weight is not a guarantee of a better result.</sub>

**More scenes**

**Persica, from a single reference**

A museum atrium, a railway platform and a garden bench: different framing and lighting from one input.

<img src="assets/v2a-stable/persica_scenes.jpg" width="100%" alt="Persica reference and selected museum, railway-platform and garden outputs">

**After the rain**

Three independent characters under the same scene prompt. Cool platform lighting and warm reflections
give the reference designs a different atmosphere.

<img src="assets/v2a-stable/rainy_platform.jpg" width="100%" alt="Three selected rainy-platform portraits with their individual reference thumbnails">

<sub>Selected examples generated with SnapRef v2a.
The examples are curated separately from the fixed evaluation.</sub>

</details>

## Evaluation

These are our own automatic checks on fixed sets, not benchmarks, and nothing here was measured against other tools.

### Two characters (v3)

200 test pairs whose two-character pictures were kept out of training; one picture per character, a scene prompt
without appearance tags, one seed. v2 is the v2a / v2s Character & Style reading of the same two pictures.
"Held-out pictures" are the generated two-character pictures of those pairs, scored the same way, to show what the
check gives on pictures that are known to hold both characters.

| | v2 | Held-out pictures | **v3** |
|---|---:|---:|---:|
| Two people drawn | 0.83 | 0.97 | **0.96** |
| Each head matches its own picture, of those (CCIP) ↑ | 0.30 [0.24, 0.37] | 0.88 [0.83, 0.92] | **0.94** [0.90, 0.97] |
| Both of the above, pairs of 200 | 51 | | **184** |
| Own head attributes kept ↑ | 0.56 | 0.70 | **0.78** |
| The other character's head attributes ↓ | 0.40 | 0.14 | **0.08** |
| Own outfit kept ↑ | 0.42 | 0.54 | **0.64** |
| The other character's outfit ↓ | 0.39 | 0.27 | **0.23** |

Heads separate much more reliably than outfits: about a quarter of the other character's outfit tags still show up.

The same check through the ComfyUI node, with an earlier checkpoint of the branch (10,000 steps; the released file
has 15,000):

| Node setting, Two characters on | Pairs with both heads right |
|---|---:|
| Character & Style | 185 of 200 |
| Character | 187 of 200 |
| Mix, two character pictures and one style picture | 93 of 100 |
| The same Mix with the box unticked | 30 of 100 |
| One picture, the other character described in the prompt | 90 of 100 |

### Style mode (v2s PRE1)

<img src="assets/v2s-pre1/overview.jpg" width="100%" alt="Overview figure: (a) the frozen v2a reader and drawer with a style-only branch that is on only in Style mode; (b) results from one style picture, four style pictures with one prompt, and five style pictures; (c) same-artist, different-character training pairs; (d) the swap test across 24 held-out artists">

<sub>**a** The two readings of one picture: the reader and drawer are the frozen v2a parts, and only Style mode adds
the branch. **b** What Style mode keeps and leaves out; the numbers are the held-out evaluation below. **c** Why the
branch drops the character. **d** Swap test; each gray line is one held-out artist.</sub>

24 held-out artists that were never used in training, one style picture each.

| Metric | No reference | v2a Character & Style | **v2s Style** |
|---|---:|---:|---:|
| Distance to the picture's character (CCIP) ↑, higher = less copied | 0.418 | 0.178 | **0.398** |
| Distance to the prompted character (CCIP) ↓ | 0.0535 | 0.220 | **0.0545** |

| Swap test (same prompt and seed, the style picture replaced by another artist's) | Result |
|---|---|
| Closer to the right artist's style with the right picture (CSD) | **+0.063** [0.046, 0.081], 92% of cases |
| With another artist's picture, the output moves toward that artist (CSD) | **+0.045** [0.023, 0.067], 83% of cases |

Style mode copies the picture's character about as little as using no reference at all, keeps the prompted
character as well as no reference does, and follows **that** artist's style: swapping the picture moves the output
toward the new artist. Brackets are 95% bootstrap intervals. The metrics are sensitive to framing, pose and
lighting; the figures above are selected examples.

### Character modes (v1a and v2a)

Character & Style and Character in v2s PRE1 are bit-identical to v2a on our fixed parity set and on the v2a
release workflows; the v2a weights inside the v2s file are byte-identical. The v2a numbers below apply unchanged.

The fixed evaluation contains **64 cases × 2 seeds**, separate from the curated figures above.

| Metric | v1a | **v2a** |
|---|---:|---:|
| Appearance tag recall ↑ | 0.8722 | **0.8727** |
| Extra appearance tags ↓ | 0.1341 | **0.1401** |
| Head SigLIP similarity ↑ | 0.8989 | **0.8903** |
| Head DINO similarity ↑ | 0.7431 | **0.7407** |
| Head CCIP distance ↓ | 0.0684 | **0.0715** |
| Full-image CCIP distance ↓ | 0.0725 | **0.0757** |

Appearance-tag recall improves slightly, while our qualitative assessment shows substantially better
reference following than v1a. A remaining issue is that the model can struggle to reproduce facial
details when the face in the reference image is very bright.

## How it works

```mermaid
flowchart LR
    R[reference image] -->|VAE, σ = 0| RB["reference branch<br/>(ref LoRA; + style branch in Style mode)"]
    RB -->|"K/V of every layer<br/>computed once"| C[(K/V cache)]
    N[noisy latent + scene prompt] --> TB["target branch<br/>(tgt LoRA)"]
    C -.->|"read at every step"| TB
    TB --> O[image]
```

- **Asymmetric attention.** The target tokens attend to themselves and to the cached reference. The reference
  never attends to the target, so it can be computed once, before sampling starts.
- **Two LoRAs.** The reference branch and the target branch each have their own LoRA (v1a: rank 128 and 64).
- **Separate position.** The reference sits at its own place in the model's RoPE coordinates, so it is read for
  appearance and not copied as a layout.
- **Several references.** Each reference is encoded on its own and the cached K/V of all of them are
  concatenated; a reference weight adds `log(w)` to that reference's keys.
- **Style branch (v2s).** v2s keeps the v2a weights frozen and adds a small style-only branch to the reference
  branch, active only in Style mode, so the reference is summarized as "how it is drawn" rather than "who it is".
  The target branch is unchanged. In Character & Style and Character the branch is off and the computation is v2a's.
- **v3.** A new main adapter of the same shape (reference LoRA rank 128, target LoRA rank 64), trained from
  scratch for 100,000 steps on one-character pairs and then frozen. Its style branch follows the v2s design
  (25,000 steps). Both improve on v2.
- **Two-character branch (v3).** A second branch, on the reference side and on the target side's attention, that
  runs only with Two characters on (15,000 steps, main adapter frozen). The two pictures are still encoded one at a
  time and their K/V concatenated; the branch was trained on scenes with two characters, with a solo picture of each
  as the references in random order. Nothing else separates the two: no regions, no masks. In a third of the pairs
  only one picture was given and the prompt described the other character. A branch that is off takes no part
  in the computation.
- **Training data.** v1a: 58,300 images generated with Anima itself (`scenes3x4`): 2,367 characters, each drawn in
  several scenes and poses in one artist style. The training prompt leaves out what the reference supplies.
  The earlier v2a-pre1 / pre2 run continued from v1a with 231,724 Danbooru illustrations as 80 % of the pairs.
  v2a stable uses a fresh adapter trained on the expanded synthetic corpus. The v2s style branch was trained on
  pairs drawn from about 150,000 generated pictures by 3,674 artists: a picture by one artist as the reference and
  another picture by the same artist, of a **different character**, as the target, with that character written in
  the prompt and no artist tag. Copying the reference's character makes such a pair harder to match, while its
  line work and coloring help, so the branch learned to keep the style and leave the character out.
  v3: a pool of about 700,000 pictures generated with Anima (434,281 new ones and the 274,094 of the v2a and
  v2s sets, without the groups held out for evaluation). Its style branch used same-artist, different-character
  pairs from 552,704 pictures by 9,287 artists. Its two-character branch used 46,255 two-character pictures: the
  ones, out of 86,828 generated, in which an automatic check found both characters drawn as themselves.

## Training it yourself

```bash
# 1. data: scenes x poses per character, rendered with ComfyUI (one worker per GPU)
PROJECT_ROOT=$PWD bash deploy/run_scenes3x4.sh production
# 2. text contexts + latents -> safetensors, then train, preview and compare every checkpoint
GPUS=0,1 FIRST=v1a bash deploy/train_pipeline.sh   # configs/train_asym_<name>.json
# 3. score a comparison run
python train/score_panels.py RUN_A RUN_B --label a b --out scores.json
# Historical v2a-pre1 / pre2 mixed-data training example (configs/train_v2a.json)
python train/train_asym.py --prep v2_mix_prep --config configs/train_v2a.json --init snapref_v1a.safetensors --out runs/v2a
```

| path | |
|---|---|
| `train/asym.py` | asymmetric attention, reference K/V cache, the two LoRAs |
| `train/prepare_asym.py`, `train/train_asym.py` | tensor preparation and training |
| `train/eval_asym.py`, `train/compare_refs.py`, `train/score_panels.py` | held-out loss gaps, side-by-side runs against other adapters, embedding scores |
| `train/anima_env.py`, `train/sample.py`, `train/preview.py`, `train/prepare*.py` | model plumbing on top of ComfyUI, sampling, in-training previews, shared data helpers |
| `comfyui_nodes/snapref/` | the ComfyUI nodes: SnapRef (simple, `simple.py` + `web/snapref.js`) and SnapRef (Advanced); `adapter_info.py` tells the simple node which adapters have Style mode |
| `train/detail_eval/` | detail evaluation: frozen set, renders, tag / head-crop features, paired CIs, watcher |
| `train/multiref_test.py`, `train/ccip_eval.py` | multi-reference test, CCIP identity scores |
| `datagen/select_v2_images.py`, `datagen/build_pairs_v2.py`, `train/D_build_v2_prep.py`, `train/D_merge_preps.py` | v2a-pre1 / pre2 data: Danbooru selection (tags only), training pairs, prep, merge with the generated prep |
| `datagen/clean_tags_v2.py`, `configs/datagen_scenes_v2.json` | the scenes_v2 synthetic data run (v2a-syn) |
| `train/style_research/`, `train/style_*.py` | the v2 style-transfer experiments (did not beat the baseline) |
| `datagen/` | tag catalogs, scene manifests, pose extension, ComfyUI batch workflow and GPU worker |
| `configs/` | the configs of the released runs: `datagen_scenes.json`, `train_asym.json` (v1a), `train_asym_v1b.json`, `train_v2a.json` (v2a-pre1 / pre2), `datagen_scenes_v2.json` |
| `comfyui_nodes/anima_ref_datagen_nodes/` | batched generation nodes used to render the training data |
| `deploy/` | GPU box setup, data generation launcher, training pipeline, FP8 conversion |

Data generation and training of v1a alone took about 120 H100 GPU-hours. Training v3 (main adapter and
both branches) took about 50 hours on four RTX PRO 6000 GPUs; its training and data code is not in this
repository yet.

## Roadmap

- [x] **v1a**: asymmetric attention + K/V cache, 58k generated images. Released.
- [x] **v1b**: twice the LoRA rank. Keeps the character as well as v1a and follows the prompt slightly more closely.
  Released as [snapref-v1b](https://huggingface.co/0ppxnhximxr/snapref-v1b).
- [x] **v2a-pre1 / pre2**: continued from v1a with 80 % real Danbooru illustrations. Much stronger `mode char`;
  multi-reference and reference weights in the node. Earlier preview builds on Hugging Face.
- [x] **v2a stable**: fresh adapter on expanded synthetic data; stable weights selected and figures evaluated.
  The character-mode evaluation above compares v1a and v2a.
- [x] **v2s PRE1**: Style mode (preview) on top of v2a stable, with several style pictures and a Strength for each.
  Released as [snapref-v2s](https://huggingface.co/0ppxnhximxr/snapref-v2s).
- [x] **v3**: a new adapter trained from scratch on about 700,000 generated pictures, with a two-character
  branch and a style branch in one file. Stable release: [snapref-v3](https://huggingface.co/0ppxnhximxr/snapref-v3).
- [ ] Multi-reference training (2–3 references → another pose).

## Compatibility and troubleshooting

- **Forge Neo:** the [SnapRef Forge Neo extension](https://github.com/ArcAnima/SnapRef-Forge-Neo) supports SnapRef v3 and SnapRef Moss PRE1. The Moss v4 instructions above cover ComfyUI.
- **Two characters check dimmed or missing.** Dimmed: the selected adapter has no two-character branch (v2s and
  older files), or the mode is Style; select `snapref_v3.safetensors`. Missing: an older SnapRef node is
  loaded; update it as in the next point.
- **Style or Mix button dimmed or missing.** Dimmed: the selected adapter has no Style mode (v2a and older files),
  which Style and Mix need; select `snapref_v3.safetensors` or a v2s PRE1 file. Missing: an older SnapRef node is loaded. Update it in place and keep only
  one SnapRef in `custom_nodes`; the copy that loads second is skipped with a warning in the ComfyUI log.
- **Black image with an fp16 model or `--fast`.** Fixed in the node update of 2026-10-31. Anima overflows in
  fp16. ComfyUI runs the model in fp16 when the checkpoint is stored in fp16 (many merges), with `--fp16-unet`,
  or with `--fast` / `--fast fp16_accumulation`. The old node encoded the reference in fp16 there and produced NaN.
  The new node keeps that part in fp32, as ComfyUI itself does. bf16 output is unchanged (same bits). With the
  old node, add `--bf16-unet` to the ComfyUI launch arguments, or drop `fp16_accumulation` from `--fast`.
- **Anzhc Mod Guidance:** works in either node order with the updated node. Before, applying Mod Guidance first
  dropped the reference.
- **Spectrum:** works with `ref_guidance_on` off. With it on, Spectrum-type step forecasting breaks; the node now
  logs a warning.
- **sorryhyun Spectrum/Mod Guidance:** the default positive-only reference setting works with the updated node.
  Reference encoding excludes target modulation, and Mod Guidance's full CFG batch is kept intact while only
  positive rows read the reference. This fixes the reported 4-vs-2 error without enabling `ref_in_uncond` or
  `ref_guidance_on`. Actual image batches larger than one also need Spectrum's own projection-row expansion fix
  (tested against 2.13.4); SnapRef alone cannot repair Spectrum's cached-forward batch handling.
- **SageAttention:** with `strength` or reference weights ≠ 1, the reference part uses PyTorch's fused attention,
  so a GPU where Sage is much faster can be slightly slower there.
- **Reference cache:** the reference is encoded once and kept between runs while the picture and settings stay the
  same (about 0.9 GB of VRAM for a 1 MP picture); "Free model and node cache" in ComfyUI releases it.

## Known limitations

Two characters (v3):

- **Outfits can move between the two characters.** A jacket, a skirt or a color of one character can show up on
  the other, or the two can swap outfits. Hair, faces and ears are far more stable. Draw a few seeds and pick.
- Two characters at most, one picture each. With the check on, several pictures of one character were never
  trained, and a third character picture is an error. A single picture that already shows both characters was not
  trained either.
- The order of the pictures does not decide who stands on the left.
- Two pictures in very different art styles were not part of training: every training pair came from one artist.
- Character and Mix with Two characters on were never trained. They are open because they passed the check in the
  [evaluation](#evaluation), which used one style picture.
- The one-character modes of v3 were trained again, so the same seed gives a different picture than v2a or
  v2s. Use the v2s file only when you need to reproduce an older picture exactly.
- A white border can appear with a short prompt and a reference on a white background. A longer scene description
  avoided it in our runs.
- Style: some pictures change the palette and lighting more than the drawing of the face, and a picture's coloring
  can carry over.

Style mode (v2s PRE1):

- **Style is a preview.** Some pictures change the palette, lighting and line quality more than the way faces are drawn.
- A little of a picture's coloring can carry over, such as a dark outfit or a skin tone. Name colors in the prompt
  when they matter.
- Strength above `1.0` (or Advanced `strength` above `0`) brings in more of the pictures' character and follows the
  prompt less.
- Character & Style, Character and Style use one mode for every picture. A character picture and a style picture
  together need Mix (below).
- Use pictures you have the right to use, and respect the artists whose work you reference. Artwork text or
  signature-like marks can be copied from a reference; inspect outputs before sharing them.

Mix (experimental):

- The combination of a character picture and a style picture was never trained and is not in the evaluation.
- Parts of a style picture's character (an accessory, a piece of clothing) can show up on your character, more so
  when the character picture is read weakly (low Strength or Fidelity).
- Without the Two characters check (v3), character pictures in Mix are views of one character.

Character modes (v2a, unchanged in v2s):

- Very small details (earrings, fine patterns, scars) can be simplified.
- A dark-skinned reference can come out with lighter skin.
- A scene can override the reference outfit (*beach* → swimsuit). Raise `strength` or name the outfit.
- v2a does not improve every identity metric over v1a; see the fixed evaluation above.
- v2a `mode char`: a few outfit details of the reference can change (a patterned item drawn plain, a hat left out).

## Changelog

### v3

- **Two characters.** A new check on SnapRef, and a `two_characters` input at the end of SnapRef (Advanced) and
  SnapRef (Mix): every character picture is a different character, two at most. It works in Character & Style,
  Character and Mix. Saved workflows open as before.
- **One file for every mode.** Character & Style, Character, Style, Mix and the two-character branch are in
  `snapref_v3.safetensors`.
- **Trained from scratch** on about 700,000 generated pictures, with better one-character and Style results than
  v2. They are no longer bit-identical to v2a.
- **ComfyUI node:** the check with its card labels and prompt hint in the picture panel, and a fix for adapters
  with a target-side branch in Mix. v2s, v2a and older adapter files keep working.
- **Eleven workflows** on the [model card](https://huggingface.co/0ppxnhximxr/snapref-v3/tree/main/workflows): two
  new ones for two characters, and the stitched two-characters workflow is gone.
- **Weight file:** `snapref_v3.safetensors`, 763,737,160 bytes (about 764 MB, about 220 MB more than v2s for
  the two-character branch), SHA-256 `bb386052eb97e8339c26711c05d297fbd5e7e555dedf29ab2f01542b62bbc655`.
  Optional FP8 file: `snapref_v3_fp8.safetensors`, 391,988,064 bytes (about 392 MB),
  SHA-256 `453284ed07ca4ffc3e7f51ab1f141d8f08c8cd5e4341fdc74f65a292c209bec8`.

### Node update, 2026-12-02: Mix

- **Mix in SnapRef.** A fourth mode in which every picture has its own mode (C&S / Char / Style), so a character
  picture and a style picture work in one generation. Experimental: this combination was never trained.
- **New node SnapRef (Mix).** The same with image sockets (`character`, `style`) instead of the picture panel.
- Mix reads a style picture from 10/28 of the model's depth on and runs the whole CFG batch in one model forward.
- **Character & Style, Character and Style are unchanged** on SnapRef and SnapRef (Advanced). Saved workflows open
  as before; the new `mix_roles` input sits at the end of the node. No new weights: Mix uses `snapref_v2s_pre1.safetensors`.
- **Two new workflows:** Mix and Mix (sockets), among the
  [ten v2s workflows](https://huggingface.co/0ppxnhximxr/snapref-v2s/tree/main/workflows).

### v2s PRE1

- **New Style mode.** Takes only the art style of the pictures; the character comes from the prompt. Several
  style pictures can be combined, each with its own Strength.
- **Character & Style and Character are unchanged:** bit-identical to v2a stable. The v2a weights are inside the
  file byte for byte, and the Style parts switch on only in Style mode.
- **ComfyUI node:** Style in SnapRef and SnapRef (Advanced). The picture panel shows each mode in its own color
  with matching card labels and a one-line prompt hint, and dims the Style button for adapters without Style mode.
  v2a and older adapter files keep working.
- **Two new workflows:** Style and Style (Advanced), among the
  [eight v2s workflows](https://huggingface.co/0ppxnhximxr/snapref-v2s/tree/main/workflows).
- **Weight file:** `snapref_v2s_pre1.safetensors`, 543,395,968 bytes (about 543 MB, about 162 MB more than v2a for
  the Style branch), SHA-256 `95f91797827cbf5efd86e29fac5b2646df1505d46acb20f913877b3c9a429609`.
  Optional FP8 file: `snapref_v2s_pre1_fp8.safetensors`, 278,127,904 bytes (about 278 MB),
  SHA-256 `55a429f078d74f3e144a89d14aaaaedbd9f51c2ac598728f8f0135a6e67a1600`.
- **FP8 converter:** `deploy/quantize_adapter_fp8.py` also converts the Style branch, so v2s files can be stored as FP8.

### v2a stable

Character reference, several views of one character and per-reference weights. See the
[v2a model card](https://huggingface.co/0ppxnhximxr/snapref-v2a).

---

## SnapRef Moss PRE1

<p align="center">
  <img src="assets/moss-pre1/hero.jpg" width="100%" alt="SnapRef Moss PRE1, reference adapter for MOSS-Image">
</p>

> [!NOTE]
> **SnapRef Moss PRE1 is the first SnapRef for [MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base).**
> Give it one to four pictures of a character and write only the scene: no LoRA training, no caption for the picture.
> It is a preview with a single mode: the character comes together with the look of its picture.
> SnapRef Moss is a separate adapter with its own node in [`comfyui_nodes/snapref_moss/`](comfyui_nodes/snapref_moss)
> and Apache-2.0 weights. For the stable MOSS-Image release, see [SnapRef Moss v4](#snapref-moss).

<p align="center">
  <a href="https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1"><img src="https://img.shields.io/badge/🤗%20weights-SnapRef%20Moss%20PRE1-9db84a" alt="weights SnapRef Moss PRE1"></a>
  <a href="https://huggingface.co/spaces/0ppxnhximxr/snapref-moss"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-Try%20SnapRef%20Moss-ffcc4d" alt="Try SnapRef Moss on Hugging Face Spaces"></a>
  <a href="https://civitai.com/models/3028191/snapref?modelVersionId=3497592"><img src="https://img.shields.io/badge/Civitai-SnapRef%20Moss-1769ff" alt="Civitai SnapRef Moss"></a>
  <a href="https://ko-fi.com/luis3207"><img src="https://img.shields.io/badge/Ko--fi-Support_SnapRef-ff5e5b?logo=kofi&amp;logoColor=white" alt="Support SnapRef on Ko-fi"></a>
  <a href="https://discord.gg/9JfBRpAmPZ"><img src="https://img.shields.io/badge/Discord-Join_SnapRef-5865F2?logo=discord&amp;logoColor=white" alt="Join the SnapRef Discord"></a>
  <a href="https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base"><img src="https://img.shields.io/badge/base-MOSS--Image%20Base-4b5bd6" alt="base model"></a>
  <a href="comfyui_nodes/snapref_moss"><img src="https://img.shields.io/badge/ComfyUI-custom%20node-1b1b1f" alt="ComfyUI"></a>
  <a href="https://github.com/ArcAnima/SnapRef/blob/main/LICENSE"><img src="https://img.shields.io/badge/code-Apache--2.0-2ea44f" alt="code license"></a>
</p>

<p align="center">
  <b>One reference image. Any pose, any scene.</b><br>
  Drop a picture of your character on the node and write the scene.<br>
  Add more pictures of the same character when one view does not show enough.
</p>

<p align="center">
  <a href="#quick-start-for-moss-pre1">Quick start</a> ·
  <a href="#install-update-or-remove-with-an-ai-agent">Install with an agent</a> ·
  <a href="comfyui_nodes/snapref_moss/README.md">Node guide</a> ·
  <a href="https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1">Model card</a> ·
  <a href="https://huggingface.co/spaces/0ppxnhximxr/snapref-moss">Try the demo</a> ·
  <a href="#more-snapref-moss-figures">More figures</a>
</p>

<img src="assets/moss-pre1/gallery_wall.jpg" width="100%" alt="A gallery of seventeen SnapRef Moss outputs, each made from reference pictures of its character and a scene prompt">

<sub>Each picture was made from reference pictures of its character and a prompt that names only the scene.
The girl in the hat appears nine times, always from the same single reference picture.</sub>

## Quick start for Moss PRE1

Or [let an AI agent do steps 2 and 3](#install-update-or-remove-with-an-ai-agent).

1. Install MOSS-Image in ComfyUI. From [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image):
   `moss_image_base_bf16.safetensors` into `models/diffusion_models/`, `qwen3.5_9b_bf16.safetensors` into
   `models/text_encoders/`, `flux2-vae_small.safetensors` into `models/vae/`. Tested with ComfyUI 0.43.0.
2. Copy [`comfyui_nodes/snapref_moss/`](comfyui_nodes/snapref_moss) from this repository into
   `ComfyUI/custom_nodes/` and restart ComfyUI. The folder itself is the node, under any name.
3. Download [`snapref_moss_v1_pre1.safetensors`](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1/resolve/main/snapref_moss_v1_pre1.safetensors?download=true)
   (363 MB, or the 188 MB FP8 file) to `ComfyUI/models/snapref_moss/`.
4. Open [`workflows/snapref_moss.json`](comfyui_nodes/snapref_moss/workflows/snapref_moss.json), drop a picture of
   your character on the **SnapRef Moss** node, write the scene and queue.

The node guide is in [`comfyui_nodes/snapref_moss/README.md`](comfyui_nodes/snapref_moss/README.md)
([한국어](comfyui_nodes/snapref_moss/README.ko.md)). The
[model card](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1) has all figures, the settings and the checks.

## More SnapRef Moss figures

<img src="assets/moss-pre1/same_cafe.jpg" width="100%" alt="Two cafe scenes drawn six times with the same prompt and seed: without a reference, with four single reference pictures, and with three pictures of one character">

<sub>Same prompt and seed in every column of a row; only the reference changes. The left column is MOSS-Image alone.
With a reference, the character arrives together with the way its picture is drawn.</sub>

<details>
<summary><strong>One picture in many scenes, several pictures of one character, reference weights</strong></summary>

<img src="assets/moss-pre1/one_picture_scenes.jpg" width="100%" alt="One reference picture and eight outputs in different scenes">

<img src="assets/moss-pre1/multi_reference.jpg" width="100%" alt="A close-up and a full-body picture of one character, used alone and together; two more characters with three pictures each">

<img src="assets/moss-pre1/reference_weights.jpg" width="100%" alt="Two pictures of one character in different outfits; the weights move the result from one outfit to the other">

</details>

---

## License

- **Code:** Apache-2.0 ([LICENSE](LICENSE)).
- **SnapRef Moss weights** use Apache-2.0. See the [v4 license](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-v4/blob/main/LICENSE) and the [PRE1 license](https://huggingface.co/0ppxnhximxr/SnapRef-Moss-PRE1/blob/main/LICENSE).
- **SnapRef for Anima weights** are a derivative of the CircleStone Model, under the CircleStone Labs Non-Commercial License v1.2
  (see the model cards, e.g. [v1a](https://huggingface.co/0ppxnhximxr/snapref-v1a)). Images generated with Anima are
  subject to that license as well. Not affiliated with or endorsed by CircleStone Labs.
