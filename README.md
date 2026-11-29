# CORE

One process on your PC that hosts several local services (Core Home Engine; the Python package is `chs_server`). Each service can be switched on and off while it runs. They cover decisions with a local model, lights, a content store, point tracking, image generation, 3D meshes, rigging and character animation, all behind one console and one API.

## Quick install (Windows)

1. Install the basics, then open a **new** terminal: the NVIDIA driver, and
   ```bat
   winget install -e --id Git.Git
   winget install -e --id OpenJS.NodeJS.LTS
   winget install -e --id Python.Python.3.12
   ```
2. Get the code:
   ```bat
   git clone https://github.com/j3ffgray/Core-Home-Engine C:\CORE
   cd C:\CORE
   ```
3. Run the guided setup:
   ```bat
   npm run setup
   ```

`npm run setup` does three things in order:

1. **Installs CORE**: `scripts\setup.ps1` makes `.venv`, installs CUDA PyTorch and CORE, and creates `.env`. A PC that is already installed skips this step.
2. **Opens a short walkthrough in your browser** (a page on `127.0.0.1`, served by the setup script): check this PC, set the port, keys and Home Assistant, choose services, install the add-ons you want, and try a test start.
3. **Opens the desktop app** when you press **Open CORE**. The app starts the server itself and shows the console.

Add flags after `--`: `npm run setup -- --mock` installs without the GPU packages (try the console with fake models), `--cuda cu126` picks another PyTorch build, `--reinstall` runs the installer again, `--skip-install` goes straight to the walkthrough, `--port 8100` moves the walkthrough page. `npm run setup:preview` runs the walkthrough as a dry run that installs nothing and writes only to `data\onboard\dry-run\`. `npm test` runs the walkthrough's own tests.

The walkthrough only changes the settings it shows (port, keys, which services start, Home Assistant, the Hugging Face token). Secrets you type go into `.env` and are never sent back to the page. Prefer a terminal? The same steps are available by hand:

| Task | Command |
|---|---|
| Install | `setup.cmd` (add `-MockOnly` for no GPU) |
| Run | `start.cmd`, then open http://localhost:8080 |
| Desktop app | `desktop.cmd` (or `npm run desktop`) |
| 3D meshes | `setup-mesh.cmd`, plus a Hugging Face token in `.env` |
| Rigging | `setup-rig.cmd` (installs Puppeteer into WSL2) |
| Motion | `setup-kimodo.cmd`, `setup-motionbricks.cmd` |
| Update | `update.cmd -Pull` |
| Clean up | `clean.cmd` lists, `clean.cmd --apply` deletes: see [Cleaning up](#cleaning-up) |


| Service | What it does | Console tab | API |
|---|---|---|---|
| **Clef decisions** | Cloudflare's [Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) decision model (9.4B, Qwen3.5-based): send a context and typed questions, get a probability for every allowed answer in one forward pass, with dynamic GPU batching | `/#clef` | `/v1/decide`, `/v1/ws`, `/v1/systemone` |
| **Amaran lights** | Aputure amaran lights through the Amaran Desktop app: power, intensity, CCT, HSI, RGB, effects, scenes, quickshots | `/#lights` | `/v1/lights` |
| **Home Assistant** | Lights and switches from a Home Assistant instance: on/off, toggle, brightness and fades, and a per-device choice of what experiments may see or control | `/#ha` | `/v1/ha` |
| **Content store** | Takes text, images, audio and video over WebSocket or REST, keeps them as versioned artifacts in SQLite, and embeds every piece locally with [EmbeddingGemma 2](https://ai.google.dev/gemma/docs/embeddinggemma) for search | `/#store` | `/v1/store`, `/v1/store/ws` |
| **Point tracking** | Google DeepMind's [TAPNext++](https://arxiv.org/abs/2604.10582): open a session with points, stream video frames, and get every point's position and visibility back for each frame. Points can be added mid-stream; live sessions are batched on the GPU | `/#track` | `/v1/track/ws` |
| **Image generation** | Black Forest Labs' [FLUX.2 \[klein\] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), tuned for fast 512×512 frames: text-to-image and editing with reference images, re-rendered live over WebSocket as the prompt, seed or reference changes | `/#image` | `/v1/image/ws`, `/v1/image/generate` |
| **3D meshes** | Microsoft's [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (4B): send an image, a prompt, or both, and get a textured GLB with PBR materials. A prompt is drawn into a picture by Image generation first. Runs in its own worker process and environment (`setup-mesh.cmd`) | `/#mesh` | `/v1/mesh/jobs`, `/v1/mesh/generate` |
| **Rigging** | Seed3D's [Puppeteer](https://github.com/Seed3D/Puppeteer): send a GLB and get the same GLB back with a skeleton and skin weights. Its materials and textures are untouched. Comes with a `rig.json` of limb labels and IK chains. Uses Puppeteer's recommended setup, inside WSL2 (`setup-rig.cmd`) | `/#rig` | `/v1/rig/jobs`, `/v1/rig/generate` |
| **Bone labeling** | Maps a rigged humanoid GLB onto SOMA's 30 joints (`bonemap.json`) | `/#bonemap` | `/v1/bonemap/jobs` |
| **Retarget** | Puts SOMA motion onto your rigged character as an animated GLB, or live over a socket | `/#retarget` | `/v1/retarget/jobs`, `/v1/retarget/ws` |
| **Kimodo** | Text to SOMA motion and key poses (NVIDIA). Runs in its own environment (`setup-kimodo.cmd`) | `/#kimodo` | `/v1/kimodo/jobs` |
| **MotionBricks** | Key poses or a locomotion timeline to smooth SOMA motion, with live steering (NVIDIA). Own environment (`setup-motionbricks.cmd`) | `/#motionbricks` | `/v1/motionbricks/jobs` |

**Flows** chain these services into one run, for example *Animate character*: see [Motion pipeline and Flows](#motion-pipeline-and-flows).

The **console** at `http://<server>:8080/` lists the services with an on/off switch each. Every service has a tab with a **Test** page (the tool for trying it out), **Diagnostics**, its own **Logs**, and its **API** endpoints. Switches are remembered across restarts. The whole thing can be installed as a **Windows service** that starts with the PC, or run as a **desktop app** (Windows and macOS) that opens the console in its own window: see [Desktop app](#desktop-app).

`CHS_MOCK=true` swaps in a fake model and a fake embedder, so the UI, the APIs and the tests all run without a GPU.

## Install on a Windows PC

The [Quick install](#quick-install-windows) above is the short path. The details: you need an NVIDIA driver, [Git](https://git-scm.com/download/win), [Node.js](https://nodejs.org) 20 or newer (for `npm run setup` and the desktop app) and Python 3.10–3.14 (3.12 is preferred). The repository is at `https://github.com/j3ffgray/Core-Home-Engine`; clone it into any folder (`C:\CORE` here). If it's private, Git asks you to sign in to GitHub in a browser window the first time. Model weights aren't in the repository: they download on first use, into `models\`.

What a new PC needs, and which part of CORE needs it:

| | Everything | 3D meshes (optional, `setup-mesh.cmd`) |
|---|---|---|
| NVIDIA driver, Git, Node.js 20+ | ✓ | ✓ |
| Python | 3.12 (3.10–3.14) | **also** 3.10: `winget install -e --id Python.Python.3.10` |
| CUDA toolkit | – | **12.8**, from [NVIDIA's archive](https://developer.nvidia.com/cuda-toolkit-archive) (Custom install: untick the driver) |
| Visual Studio 2022 Build Tools, "Desktop development with C++" | – | ✓ (`setup-mesh.cmd` prints the winget command) |
| Hugging Face token with access to DINOv3 and RMBG-2.0 | – | ✓, in `.env` as `CHS_MESH_HF_TOKEN` |
| Disk | ~25 GB (Clef + embedder) | +~20 GB |

Rigging needs WSL2 (its installer sets it up), Kimodo needs nothing beyond the NVIDIA driver, and MotionBricks needs Git LFS and `uv` (`winget install -e --id GitHub.GitLFS`, `winget install -e --id astral-sh.uv`).

Settings live in `.env`, which is never in the repository: `setup.cmd` makes it from `.env.example` on each PC, and you fill in that PC's keys and addresses. To move your settings, copy `.env` across by hand (it holds secrets, so not through GitHub).

### Pinned versions

`setup.cmd` and `setup-mesh.cmd` install the exact package versions listed in `scripts\constraints-core.txt` and `scripts\constraints-mesh.txt`, the set known to work together, so a new PC doesn't pick up a newer release that breaks something (transformers 5 already did once). `update.cmd` keeps to them too. To try the newest versions instead, pass `-Latest` (`setup.cmd -Latest`). After a deliberate upgrade that works, regenerate a list from that environment and commit it:

```bat
.venv\Scripts\python -m pip freeze --exclude-editable > scripts\constraints-core.txt
.venv-mesh\Scripts\python -m pip freeze --exclude cumesh --exclude flex_gemm --exclude nvdiffrast --exclude o_voxel > scripts\constraints-mesh.txt
```

Then delete the `+cu128` from the `torch` and `torchvision` lines, so the lists also fit a PC set up with another `-Cuda`.

## Quick start (Windows, native Python)

You need an NVIDIA driver and Python 3.10–3.14 (3.12 is preferred). If you don't have Python yet, run `winget install -e --id Python.Python.3.12`, then open a new terminal.

Use the `.cmd` launchers in the project folder. They bypass PowerShell's "running scripts is disabled" policy for that one run only, so you don't need to change any system settings. You can double-click them or run them from any terminal:

```bat
cd C:\CORE            &:: wherever you cloned it
setup.cmd              &:: .venv + CUDA torch + deps + .env  (auto-picks your Python)
download.cmd           &:: optional: fetch ~19 GB now
start.cmd              &:: console at http://localhost:8080/
```

To try the server with no GPU or download, run `setup.cmd -MockOnly`, then `start.cmd -Mock`. Any flag from the `.ps1` scripts works with the `.cmd` launchers, for example `setup.cmd -Python 3.11` or `start.cmd -Port 9000`.

On startup the server logs its LAN URLs. Other machines can reach it once you run `powershell -ExecutionPolicy Bypass -File scripts\open-firewall.ps1` from an elevated terminal. If the network isn't trusted, set `CHS_API_KEY`, and set `CHS_ADMIN_KEY` so that only you can change services and device exposure from other machines (see [API keys](#api-keys)).

### GPU memory (24 GB cards)

| `CHS_CLEF_QUANTIZATION` | Weights | Notes |
|---|---|---|
| `8bit` (default) | ~10 GB | Safe on 24 GB with full 16k contexts and batching |
| `4bit` | ~6 GB | Least VRAM; NF4 is often *faster* than 8-bit. Worth benchmarking. |
| `none` (BF16) | ~18.8 GB | Matches the reference numerics; only short contexts and small batches fit on 24 GB |

The vision tower and `lm_head` are never quantized. If you run out of memory, lower `CHS_CLEF_MAX_BATCH_TOKENS` (for example to 8192) or `CHS_CLEF_MAX_LENGTH`. If a batch hits CUDA OOM, the engine retries each request on its own automatically.

Everything shares one GPU. Rough figures for a 24 GB card (the **Diagnostics** tab of each service shows the real numbers, and `selftest.cmd` measures them):

| Service | GPU memory | Notes |
|---|---|---|
| Clef decisions, `8bit` | ~12 GB loaded, plus batching headroom | `4bit` ~8 GB |
| Content store embedder | ~1–2 GB | only while the store is on |
| Point tracking, 256px | ~1 GB weights + **~100 MB per open session** | the recurrent state lives on the GPU; the 512px model needs ~4× the state |
| Image generation, defaults | ~7.8 GB transformer + ~2.6 GB text encoder (nf4) + ~1–2 GB working memory | `CHS_IMAGE_WEIGHTS=fp8` saves ~3.9 GB; `CHS_IMAGE_TEXT_ENCODER=offload` saves ~2.6 GB |
| 3D meshes (TRELLIS.2), low-VRAM | almost nothing between jobs; one stage's model plus its working memory during a job (not measured yet: the Diagnostics tab shows the peak) | a separate process; `CHS_MESH_LOW_VRAM=false` keeps all ~16 GB on the GPU |
| Rigging (Puppeteer) | nothing between jobs; one step's model plus its working memory while it runs (not measured yet) | each step is its own process in WSL, so its memory is gone when the step ends. `CHS_RIG_MIN_FREE_GB` (4 GB to start with) holds a step back when the card is fuller than that |

Clef in 8-bit, tracking and image generation together don't fit on 24 GB: with all three loaded, 23.5 GB is allocated before a single image is drawn. When image generation is on, switch Clef to `4bit` or off, or use `fp8` image weights. Each service runs on its own CUDA stream, so they interleave instead of queueing behind one another.

Two guards keep an over-full card from failing silently. On Windows, the NVIDIA driver can spill GPU memory into system RAM when the card is full, and then everything slows to a crawl without an error.

- **`CHS_GPU_MEMORY_FRACTION=0.95`** caps PyTorch below the card's size, so running out raises a clear out-of-memory error instead.
- **`CHS_GPU_MEMORY_CHECK=true`** makes each model check that it fits next to what's already loaded before it loads. If it doesn't fit, the service reports how much it needs, how much is free, and what to switch off.

### Model storage and updates

The model lives as plain files in `models\clef-flash` (set `CHS_CLEF_MODEL_DIR` to move it, for example to another drive). Every startup loads it from there without contacting Hugging Face. The server only downloads when that folder is empty or incomplete.

```bat
download.cmd           &:: download once if missing; otherwise nothing
download.cmd -Check    &:: compare your copy with the latest published version
download.cmd -Update   &:: fetch the latest version (your current copy stays in place until it finishes)
```

An update downloads into `models\clef-flash.download` and swaps in only after every file is present. An interrupted update just resumes next time, and your working copy is never touched. Restart the server afterwards to load the new version. `/health` and the playground's Server panel show which version is loaded (`model_revision`).

### Optional fast kernels

Qwen3.5's linear-attention layers run faster with `flash-linear-attention`, which needs Triton. On Windows that means `triton-windows`. `setup.cmd -Kernels` tries to install both. The server runs fine without them, on a slower torch path. `/health` → `kernels` shows what was found.

## Where files go, and cleaning up

Everything the setup scripts and the server download or build lands **inside the project folder**, so putting CORE on a big drive keeps the system drive free:

| What | Where |
|---|---|
| Python environments | `.venv`, `.venv-mesh`, `.venv-kimodo`, `.venv-motionbricks` |
| pip, uv, npm and Electron downloads, PyTorch/Triton/CUDA kernel caches, temp files during installs | `.cache\` (`pip`, `uv`, `npm`, `torch`, `triton`, `tmp`, ...) |
| Model weights, Hugging Face cache | `models\` |
| Cloned code and builds (TRELLIS.2, Kimodo, MotionBricks) | `extern\` |
| WinSW service wrapper | `tools\` |
| Content store, jobs, settings, logs | `data\`, `logs\` |

The installers load `scripts\local-env.ps1`, which points `PIP_CACHE_DIR`, `UV_CACHE_DIR`, `NPM_CONFIG_CACHE`, `TEMP` and the rest at `.cache` for that run only (nothing is written to the registry or your user profile). The server does the same for the PyTorch, Triton and CUDA caches when it starts, and its workers inherit them. The list is in `scripts\localenv.json`. To turn the whole thing off, set `CHS_PROJECT_LOCAL=false` in `.env` or the environment. A variable you set yourself, such as `TORCH_HOME`, is replaced while it is on.

**What still lives outside the folder.** The programs you install first: Python, Git, Node.js, the NVIDIA driver, and for 3D meshes the CUDA toolkit and Visual Studio Build Tools. Each Python environment links to the Python that made it, so keep that install. Rigging runs in WSL2, whose Ubuntu keeps its disk image (`ext4.vhdx`) on `C:` by default. Put it elsewhere with `setup-rig.cmd -WslLocation D:\WSL\Ubuntu` for a new Ubuntu, or `wsl --manage Ubuntu --move D:\WSL\Ubuntu` for one you already have. To use another drive for CORE, clone it there; environments can't be moved after they're made. `CHS_DATA_DIR`, `CHS_CLEF_MODEL_DIR` and the other `*_DIR` settings can still point at a different drive on purpose.

### Cleaning up

```bat
clean.cmd                      &:: list what CORE put on disk and how big it is (changes nothing)
clean.cmd --apply              &:: delete the environments, .cache, tools, extern, logs and leftover temp files
clean.cmd --drive C:           &:: only what is on drive C:  (add --apply to delete)
clean.cmd --models --data      &:: also the model weights and your data (asks you to type DELETE)
clean.cmd --shared-caches      &:: also the per-user pip, uv, npm, torch, Triton and Hugging Face caches
clean.cmd --wsl --apply        &:: also Puppeteer and its conda env inside WSL (the Ubuntu distro stays)
clean.cmd --all --apply        &:: everything above
```

`npm run clean` is the same tool. It is a dry run until you add `--apply`. It never touches `.env`, the source or `.git`, and it refuses to delete anything outside the project folder, apart from a fixed list of known cache folders and CORE's own temp files. Per-user caches (`%LOCALAPPDATA%\pip`, `%LOCALAPPDATA%\uv`, `%USERPROFILE%\.cache\huggingface`, ...) are shared with your other projects, so they are only listed or deleted with `--shared-caches`. Anything from an install made before this change (when pip and PyTorch used the user profile) is found by `--shared-caches`. If CORE runs as a service, or the desktop app is open, stop it first (`service.cmd -Stop`) or add `--stop`; if the service is installed, run `service.cmd -Uninstall` before removing `tools\`. The guided setup's "installed" marks (`data\onboard\*.ok`) are removed with the environments, so the walkthrough offers those installs again. Reinstall afterwards with `npm run setup`.

## Desktop app

`desktop.cmd` (or `npm run desktop`) opens CORE in its own window instead of a browser tab; `npm run setup` ends by opening it. It needs [Node.js](https://nodejs.org) 20 or newer; the first run installs the app's packages into `desktop\node_modules`.

- If CORE is already running (`start.cmd`, the Windows service), the window attaches to it and leaves it running when you close the app.
- Otherwise the app starts the server from `.venv` itself, with no console window, and shuts it down gracefully when you close the app (or closes itself after you press **Shut Down**). The server's output goes to `logs\CORE.desktop.log`.
- It can also connect to CORE on another computer (**File → Change Server…**), which is how a Mac uses the GPU PC.

To build an installer: `cd desktop`, `npm install`, then `npm run dist:win` on Windows (`desktop\dist\CORE-Setup-<version>.exe`) or `npm run dist:mac` on a Mac (`.dmg`). An installed app asks for the CORE folder or a server address the first time. Details are in [desktop/README.md](desktop/README.md).

## The console and services

Open `http://localhost:8080/`. The left column lists the services: a dot for their health (green ok, amber busy or degraded, red error, hollow off) and a switch. Flip a switch and the service starts or stops inside the running server, with no restart. Stopping **Clef decisions** unloads the model and frees its GPU memory. Stopping a service makes its API answer `503 service_stopped` (the Clef endpoints keep their old `503 model_not_ready`).

The **GPU** card at the top of the Overview shows how the card's memory is shared. Each service's models are colored by service. Working memory, PyTorch's cache, other programs and free memory follow in grey, and a line marks the limit CORE stops at. Next to each service is what it's doing right now, such as "28 frames/s · 3.4 ms each". The same bar, in small, sits under Overview in the sidebar.

Switches are saved to `data\services.json`. Until you've flipped one, its default comes from `CHS_CLEF_ENABLED`, `CHS_AMARAN_ENABLED`, `CHS_HA_ENABLED` or `CHS_STORE_ENABLED`.

The same controls over HTTP:

| | |
|---|---|
| `GET /v1/services` | Every service: `state` (stopped/starting/running/stopping/error), `health` (ok/busy/warn/error/off), a one-line `summary`, `details` for diagnostics, plus server info |
| `POST /v1/services/{id}/start` · `/stop` · `/restart` | `?wait=true` returns only once it has finished. **Admin** |
| `GET /v1/services/{id}/logs?after=&level=` | Recent log lines from one service (the console's Logs tab). **Admin** |
| `GET /v1/system/logs` | Recent log lines from the whole server. **Admin** |
| `POST /v1/system/shutdown` | Stop every service and end the server (the console's **Shut Down** button). Returns `202` at once; `/health` → `shutdown` shows progress until the server stops answering. **Admin** |
| `GET /v1/system/gpu` | GPU memory split by service (models, sessions), working memory, PyTorch's cache, what other programs use and what's free, plus each GPU service's current rate (requests, frames, images or embeddings per second) and typical time per item. The console's Overview shows it as the **GPU** card |
| `GET /health` | Unauthenticated status for monitoring. `status` still describes the model; `services` summarises all of them |

**Shut Down** (top right of the console) stops the server gracefully. It stops every service, last one first: the store closes its database, Home Assistant and Amaran disconnect, and the model is unloaded from the GPU. Then the server ends. The switches are left as they are, so the next start brings back the same services. From `start.cmd`, the window returns to its prompt; run `start.cmd` to start again. As a Windows service, the server asks Windows to stop the service rather than just exiting (which would look like a crash and restart it). It stays stopped until `service.cmd -Start` or the next reboot.

The older pages still work on their own: `/ui/clef` (playground), `/ui/lights`, `/ui/ha`, `/ui/store`. `/lights` now redirects to the console's lights tab.

### API keys

There are two optional keys:

- **`CHS_API_KEY`** guards the ordinary APIs that clients and experiments use.
- **`CHS_ADMIN_KEY`** guards administration: the service switches, logs, `POST /v1/lights/command`, and everything about Home Assistant exposure. The admin key also works anywhere the ordinary key does.

If `CHS_ADMIN_KEY` is empty, admin requests are accepted **only from the server PC itself** (a loopback address such as `http://localhost:8080`). The console works there with no setup, and machines on the LAN can't switch services off or expose devices. Opening the console on the server PC through its LAN address counts as coming from the LAN.

Give experiments the ordinary key and keep the admin key for yourself. In the console, enter it under **Settings → API keys** (top right). Over HTTP, send it as `X-Admin-Key: …`, or as `?admin_key=…` for clients that can't set headers.

## Content store

### Data model

- An **artifact** is one upload: everything that arrived together (a note and three photos, a video, ...). It is the stable id that its records hang off.
- A **record** is one piece of an artifact, with a `kind`: `text`, `image`, `audio`, `video`, `video_frame`, or `file` (PDFs and anything else are stored now and can get embedded later). Text up to `CHS_STORE_INLINE_MAX_BYTES` (64 KB) is kept in the row. Everything else is written to `data\store\blobs\` under its SHA-256, so identical files are stored once. Each record has a `path` (the file on this PC) and a `url` (`/v1/store/records/{id}/content`) that any device on the LAN can fetch.
- Every record gets its own **embedding** (768 floats, or 512/256/128 with `CHS_STORE_EMBED_DIM`). Embedding runs in the background, so `embed_status` goes `pending` → `done` (or `skipped`/`error`).
- **Videos** are also split up: a still every `CHS_STORE_FRAME_INTERVAL_S` seconds becomes a `video_frame` record, and the soundtrack becomes an `audio` record (16 kHz WAV). Both have `derived_from` pointing at the video, and each is embedded on its own. The whole video is embedded as well. The ffmpeg that does this comes with the `imageio-ffmpeg` package.
- **Committed artifacts never change.** To change one, upload a **revision**: a new artifact whose `parent_id` is the old one (`parent_id` is empty for a fresh upload) and whose `version` is one higher. The new artifact starts with all of the parent's records. New records are added. A record sent with `replaces: <old record id>` is a *modified* record: it is a new row, and the old one drops out of the new version. Records listed in `remove` drop out too, and so does anything derived from them, such as a video's frames. Unchanged records are **shared** with the parent through the `artifact_records` table rather than copied, so every version stays complete and `GET /v1/store/artifacts/{id}/diff` can list what was added, modified, removed and left unchanged.

SQLite tables: `artifacts` (id, parent_id, root_id, version, status, title, source, meta, timestamps, manifest hash), `records` (id, artifact_id that introduced it, kind, mime, name, content or blob path, size, sha256, derived_from, replaces, meta, embedding and its status), and `artifact_records` (which records make up each version). Ids are UUIDv7, so they sort by time.

### WebSocket upload protocol: `/v1/store/ws`

JSON messages with a `type` and an optional `id`, which is echoed back. File bytes travel in binary frames (or base64 in JSON, for clients that can't send binary).

```text
→ artifact.begin   {title?, source?, meta?, parent_id?, remove?: [record_id]}
← artifact.opened  {artifact_id, version, parent_id, inherited: [record_id]}
→ record.add       {ref: "note", text: "rewired the key light"}                ← record.stored {ref, record}
→ record.add       {ref: "pic", name: "a.jpg", data: "<base64>"}               ← record.stored
→ record.begin     {ref: "clip", name: "b.mp4", size: 81234567, sha256: "…"}   ← record.ready
→ <binary frames…>
→ record.end       {}                                                          ← record.stored
                                                       later: ← record.derived {record_id, derived: [frames, soundtrack]}
                                                              ← record.embedded {record_id, status}
→ artifact.commit  {count: 3, records: [{ref: "note", sha256, size}, …]}
← artifact.complete {artifact}   or   ← artifact.incomplete {problems: {missing, mismatched, unexpected, count}, received}
```

`artifact.commit` is the check that everything arrived. The server compares the manifest (any of `count`, `ref`, `sha256`, `size`) with what it received. If anything is off, it seals nothing and lists the problems, so the client can resend the missing pieces and commit again. `record.end` also checks `size` and `sha256` when `record.begin` gave them. Other messages: `record.remove {record_ids}`, `artifact.abort`, `artifact.get`, `artifact.resume {artifact_id}` (pick up an upload whose connection dropped; it is marked `abandoned` until then), `subscribe` (receive every store event, which the store page uses for live updates), and `ping`.

### REST

| | |
|---|---|
| `POST /v1/store/artifacts` | One-shot multipart upload: any number of `files` and `text` fields, plus `title`, `source`, `meta` (JSON), and for a revision `parent_id` and `remove` (comma list) |
| `GET /v1/store/artifacts?latest_only=&status=&root_id=` | List artifacts, newest first |
| `GET /v1/store/artifacts/{id}` | Records, `lineage` (this version back to the first) and `children` (its revisions) |
| `GET /v1/store/artifacts/{id}/diff?against=` | added / modified (old → new) / removed / unchanged, compared with the parent by default |
| `GET /v1/store/records/{id}` · `/content` | Metadata (`?embedding=true` adds the vector) · the content itself |
| `POST /v1/store/search` | `{text, k, kinds?, latest_only?}` → records ranked by cosine similarity |
| `POST /v1/store/search/file` | Same, with an image, audio or video as the query (multipart `file`) |
| `GET /v1/store/stats` · `POST /v1/store/embeddings/retry` | Counts and embedder state · requeue failed embeddings |

```bash
curl -F "title=bench photos" -F "text=new gel on the key light" -F "files=@a.jpg" -F "files=@b.mp4" http://server:8080/v1/store/artifacts
curl -X POST http://server:8080/v1/store/search -H "Content-Type: application/json" -d '{"text":"blue gel","k":5}'
```

### Embeddings

`setup.cmd` installs the embedder: sentence-transformers 6.1 or later, which loads `google/embeddinggemma-2`, about 1.5 GB. It downloads into `models\hf` the first time the store starts, then sits next to Clef on the GPU in bfloat16. Text is embedded with the model's `Document` prompt and search queries with `SearchQuery`. CORE decodes audio and samples video frames with ffmpeg itself, so any format works. Leave modalities out of `CHS_STORE_EMBED_MODALITIES` to skip loading their encoders. Search compares every stored vector in memory, which takes milliseconds at shop scale. Scores are comparable within one kind but not across kinds (the model card says so), so filter by `kinds` when that matters.

If the embedder can't load (for example, the package is missing), uploads still work. The records wait as `pending`, the store's Diagnostics tab shows why, and they're embedded once it loads.

## Point tracking

[TAPNext++](https://arxiv.org/abs/2604.10582) (CVPR 2026 Findings) tracks any point you choose through a video, one frame at a time. It is recurrent: each session keeps a fixed-size state on the GPU and never looks at future frames, so it suits live video. The checkpoint (Apache 2.0) is downloaded once into `models\tapnext`. The model code is vendored from [google-deepmind/tapnet](https://github.com/google-deepmind/tapnet) in `chs_server/vendor/tapnext` (unchanged apart from imports), so the full tapnet package and JAX aren't needed. The released PyTorch code uses standard PyTorch attention, so it runs on consumer GPUs and Windows; FlashAttention 3 isn't required.

- **Models**: `CHS_TRACK_MODEL=tapnextpp` (256×256 input, the fastest) or `tapnextpp_512` (the 512×512 fine-tune). Either way, frames are resized to a square on the server, so send them at roughly that size to save bandwidth and decode time.
- **Points live in slots**: a session gets 16, 64, 256 or 1024, the smallest that fits `max_points`. A point added mid-stream fills a free slot and is tracked from the next frame. That's how TAPNext handles points that start on a later frame: empty slots are "not queried yet". Removing a point doesn't free its slot.
- **Batching**: sessions with the same slot count are stepped together in one forward pass, up to `CHS_TRACK_MAX_BATCH`.
- **Policies**: `latest` (the default) keeps only the newest unprocessed frame, for the lowest latency on live video. Skipped frames are counted in each result's `dropped`. `all` queues every frame, for recorded video.

### WebSocket protocol: `/v1/track/ws`

One session per connection. Text messages are JSON with a `type`, plus an optional `id` that is echoed back. Frames go in binary messages.

| Client → server | |
|---|---|
| `start {max_points?, points?: [{id?, x, y}], normalized?, policy?: "latest"\|"all", threshold?}` | open a session (closes any open one). Points are in pixels of the frames you send, or 0..1 with `normalized` |
| *binary message* | one frame: JPEG, PNG or WebP. Frames are numbered `seq` 0, 1, 2… in arrival order |
| `frame {data: base64, id?}` | the same, for clients that can't send binary |
| `points.add {points, normalized?}` · `points.remove {ids}` | change points mid-stream |
| `stop` · `stats` · `ping` | |

| Server → client | |
|---|---|
| `ready` | model, input size, slot buckets, limits |
| `started {session_id, capacity, policy, points}` | point ids, assigned `p1`, `p2`… when you don't give them |
| `tracks {seq, id?, step, width, height, points: [{id, x, y, visible, score}], timing, batch, dropped}` | one per processed frame, in order. `timing` has `decode_ms`, `queue_ms`, `gpu_ms` and `total_ms` (server side) |
| `points.added` · `points.removed` · `dropped` · `stopped` · `stats` · `error` | |

```python
import asyncio, json, cv2, websockets

async def track(path):
    async with websockets.connect("ws://core-pc:8080/v1/track/ws") as ws:
        print(json.loads(await ws.recv()))                       # ready
        await ws.send(json.dumps({"type": "start", "policy": "all",
                                  "points": [{"x": 320, "y": 240}, {"x": 100, "y": 80}]}))
        print(json.loads(await ws.recv()))                       # started
        video = cv2.VideoCapture(path)
        while (ok := video.read())[0]:
            await ws.send(cv2.imencode(".jpg", cv2.resize(ok[1], (512, 384)))[1].tobytes())
            print(json.loads(await ws.recv())["points"])         # positions in that 512x384 frame

asyncio.run(track("clip.mp4"))
```

`GET /v1/track/status` reports the model, open sessions, forward-pass timings and GPU memory: weights, total session state, and free memory on the card.

## Image generation

[FLUX.2 \[klein\] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (Apache 2.0) is a step-distilled model: 4 steps, no classifier-free guidance, text-to-image and editing with up to 4 reference images in one model. It runs through diffusers' `Flux2KleinPipeline`. The first start downloads ~16 GB into the Hugging Face cache (`models\hf`). What's tuned for speed:

- **Prompts are encoded once.** The Qwen3 4B text encoder loads in 4-bit (`CHS_IMAGE_TEXT_ENCODER`), and encoded prompts stay in a small GPU cache, so a new seed, a new reference frame or a prompt you've used before costs no encoding.
- **512×512 by default**: 1024 image tokens per step. Reference images are scaled to about the output's pixel count, so a reference never costs more than the image being drawn.
- **Latest wins**: a session never queues stale work. Changes made during a render are merged, and only the newest set of parameters is drawn next. Each session has at most two finished frames waiting to be sent.
- Optional: `CHS_IMAGE_WEIGHTS=fp8` halves the transformer's memory, and `CHS_IMAGE_COMPILE=true` uses `torch.compile` (needs Triton). `CHS_IMAGE_MAX_TEXT_TOKENS=256` shortens the padded prompt, which is faster but may change results.

### WebSocket protocol: `/v1/image/ws`

One session per connection, opened on connect.

| Client → server | |
|---|---|
| `set {prompt?, seed?, steps?, width?, height?, images?: [base64], mode?, variation?, randomize?, max_fps?, format?, quality?, render?}` | merge into the session's parameters. A change that affects the picture queues a frame. `images` replaces the references (`[]` clears them) |
| *binary message* | a new reference image #1 (e.g. a camera frame). Queues a frame |
| `render` · `pause` · `resume` · `stats` · `ping` | |

| Server → client | |
|---|---|
| `ready {session_id, params, limits}` · `params {params, version}` | |
| `image {seq, version, seed, phase, width, height, steps, format, mime, bytes, timing, fps}` | **followed by one binary message with the encoded image**. `timing` has `prompt_ms`, `denoise_ms`, `decode_ms`, `encode_ms`, `render_ms` and `queue_ms` |

- **Modes**: `on_change` (the default) draws once per change. `continuous` keeps drawing as fast as the GPU allows, or at `max_fps`. With `variation` > 0 it also drifts through noise space between consecutive seeds, so the stream morphs instead of repeating. `randomize` uses a new seed for every frame.
- **REST**: `POST /v1/image/generate` with `{"prompt": "...", "seed": 1, "width": 512, "height": 512, "images": [...]}` returns the image itself, with its timings in `X-Image-*-Ms` headers.

## 3D meshes

[TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (MIT; Microsoft calls it a research project) turns one picture into a textured mesh: a sparse voxel structure, then shape, then PBR materials (base colour, metallic, roughness, alpha), baked into a GLB. It only takes images, so text goes through [Image generation](#image-generation) first:

| You send | What happens |
|---|---|
| an image | straight to TRELLIS.2. A PNG with transparency skips its background removal |
| a prompt | FLUX.2 klein draws it first, wrapped in `CHS_MESH_TEXT_PROMPT` (one whole object, centred, plain background). Needs Image generation switched on |
| both | klein edits your image with the prompt ("the same chair, in brass"), then TRELLIS.2 |

Every job keeps the picture TRELLIS.2 was given (`input.png`) and what it looked like after background removal (`prepared.png`), next to `model.glb`, in `data\mesh\<job id>\`. When a mesh comes out wrong, the picture is usually why: look at those first. Jobs survive restarts; past `CHS_MESH_KEEP_JOBS` the oldest are deleted.

### Setup

TRELLIS.2 needs PyTorch 2.7 and four compiled CUDA extensions (o-voxel, FlexGEMM, CuMesh, nvdiffrast). They can't share CORE's environment, so TRELLIS.2 gets its own, `.venv-mesh`, and CORE runs it as a **worker process** (`chs_server\mesh\worker.py`) that it talks to over HTTP on 127.0.0.1. Switching the service off ends that process, which gives back all of its GPU and system memory.

```bat
setup-mesh.cmd                 &:: .venv-mesh (Python 3.10) + torch 2.7 + xformers + TRELLIS.2 + its extensions
setup-mesh.cmd -Download       &:: also fetch the weights now (~16 GB into models\hf)
setup-mesh.cmd -WheelDir D:\w  &:: use prebuilt extension wheels from a folder instead of compiling
```

Compiling the extensions needs Visual Studio's C++ build tools and the CUDA toolkit **matching the worker's PyTorch: 12.8** for the default `-Cuda cu128`. PyTorch refuses to build extensions with a different major version, so a CUDA 13 install alone won't do; install 12.8 next to it (toolkits sit side by side) and the script picks it. It checks all of this first and says what's missing. Everything it prints, compiler errors included, is also saved to `logs\setup-mesh.log`. Microsoft only tests TRELLIS.2 on Linux, so on Windows a build can fail on a compiler difference; the script then says which extension failed. [Issue #4](https://github.com/microsoft/TRELLIS.2/issues/4) collects the patches and prebuilt wheels other people use; put wheels you trust in a folder and pass `-WheelDir`.

TRELLIS.2 also downloads two **gated** models: DINOv3 (`facebook/dinov3-vitl16-pretrain-lvd1689m`) and RMBG-2.0 (`briaai/RMBG-2.0`, licensed for non-commercial use). Open each page on huggingface.co while logged in, accept the terms, create a read token, and put it in `.env` as `CHS_MESH_HF_TOKEN`. Then switch on **3D meshes** in the console. The first start downloads ~16 GB; the tab says "loading TRELLIS.2…" until it's ready.

`CHS_MESH_MOCK=true` runs a stand-in worker that makes a small sample mesh, so you can try the page and the API before (or without) any of that.

### GPU memory

By default the worker uses TRELLIS.2's own low-VRAM mode: the models wait in system RAM, and each stage's model moves to the GPU only while it runs. Between jobs the worker holds almost nothing on the GPU, so it can stay on next to the other services. During a job it needs room for one stage plus its working memory. `CHS_MESH_MIN_FREE_GB` (10 GB to start with) refuses a job when less than that is free, instead of letting Windows spill into system RAM and slow it to a crawl. After your first real job, the Diagnostics tab shows the worker's peak (`worker_peak_gb`); set the threshold from that.

A text job draws with klein first, so klein and TRELLIS.2 both need room. With Clef in 8-bit on as well (~12 GB), that won't fit on 24 GB: switch Clef off or to `4bit`, or use `CHS_IMAGE_WEIGHTS=fp8`. Detail matters most: `512` is quick, `1024` (the default) is the usual choice, and `1536` is slow and the heaviest.

### REST

```bash
# an image (a form upload is easiest from curl)
curl -F image=@chair.jpg -F resolution=1024 http://server:8080/v1/mesh/jobs/form
# a prompt, as JSON
curl -H "Content-Type: application/json" -d '{"prompt": "a weathered bronze lion statue", "seed": 7}' http://server:8080/v1/mesh/jobs
# then poll until status is done, and download
curl http://server:8080/v1/mesh/jobs/<id>
curl -o lion.glb http://server:8080/v1/mesh/jobs/<id>/model.glb
# or all in one: waits, then answers with the GLB itself
curl -H "Content-Type: application/json" -d '{"image": "data:image/png;base64,..."}' -o out.glb http://server:8080/v1/mesh/generate
```

| Field | |
|---|---|
| `prompt`, `image` | at least one. `image` is base64 or a `data:` URL |
| `resolution` | `512` · `1024` (default) · `1536`: TRELLIS.2's `512`, `1024_cascade` and `1536_cascade` pipelines |
| `seed`, `image_seed` | the mesh's seed (random if left out) and klein's seed for a prompt (default: the same) |
| `steps` | sampler steps for every stage (default: the model's own) |
| `texture_size`, `decimation_target`, `remesh` | GLB export: texture size (512–4096, default 2048), polygon target (default 500k), remesh before baking (default on) |
| `raw_prompt` | `true` sends the prompt to klein as typed, without the object template |

A job's `status` goes `queued` → `running` → `done` (or `failed` / `cancelled`), with `stage` (`image`, `prepare`, `structure`, `shape`, `texture`, `decode`, `export`) and `progress` from 0 to 1. One job runs at a time; `queue_position` says where a waiting job is. `POST /v1/mesh/jobs/{id}/cancel` stops a job at the next sampler step, and `DELETE /v1/mesh/jobs/{id}` removes a finished one with its files. The GLB's textures are WebP (`EXT_texture_webp`; set `CHS_MESH_WEBP_TEXTURES=false` for PNG). TRELLIS.2 writes the material as opaque even though the alpha is in the texture; switch the material to blended in your 3D tool if you need the transparency.

## Rigging

[Puppeteer](https://github.com/Seed3D/Puppeteer) (Seed3D, NeurIPS 2025, Apache 2.0) predicts a skeleton for a mesh, then skin weights for it. The service takes a **GLB** and gives back **the same GLB, rigged**: the skeleton as joint nodes, one skin, and `JOINTS_0` / `WEIGHTS_0` on every mesh. Every material, texture, image and UV set is left exactly as it was, so a TRELLIS.2 mesh keeps its WebP PBR textures. Next to it:

- **`rig.json`**: the joint tree keyed to the GLB's bone names, a limb label for every joint (leg / arm / head / tail / spine, side L/R/C), and **IK chains**: one per leg, arm, head and tail, plus a spine from the root up to the head. Each chain lists its bones, the end effector, how many bones the solver should rotate, the effector's rest position as a target, and for arms and legs a pole target taken from the rest-pose bend. The same document is inside the GLB, as the `Rig` node's extras (in three.js: `scene.getObjectByName("Rig").userData.core_rig`).
- **`rig.txt`**: Puppeteer's own text format (`joints`, `root`, `hier`, `skin`).

It runs only Puppeteer's recommended setup: joint tokens with the diverse-pose checkpoint (`puppeteer_skeleton_w_diverse_pose.pth`), the first of Rig Studio's four cards. It copes with characters that aren't in a T-pose. Labels and IK chains assume **+Y up, +Z forward** (the glTF convention). A model facing another way still rigs, but its left/right and limb labels may be off.

How a job runs: **prepare** (the GLB is read and welded into one geometry-only mesh for Puppeteer, `mesh\model.obj`), **skeleton**, **skinning**, **export** (the skin is written into the uploaded file). If Puppeteer's skin weights can't be lined up with the mesh, or the skinning step fails, the job still finishes with geometric weights (inverse distance to the nearest bones) and says so in `stats.skin_note`. Every job keeps its files, Puppeteer's logs included, in `data\rig\<job id>\`. A failed step leaves its script (`skeleton.sh`, `skinning.sh`) there too, which you can re-run by hand from a WSL shell in that folder.

### Setup

Puppeteer pins PyTorch 2.1.1 / CUDA 11.8 and needs flash-attn and pytorch3d, which don't install on native Windows, so it runs inside **WSL2 (Ubuntu)**. CORE starts each step with `wsl.exe`, as its own process that exits when it's done. Nothing is loaded between jobs and there's no worker to keep alive.

```bat
setup-rig.cmd                     &:: WSL + Ubuntu if needed, Miniconda, the "puppeteer" env, Puppeteer, checkpoints
setup-rig.cmd -Distro Ubuntu-22.04
setup-rig.cmd -WslLocation D:\\WSL\\Ubuntu   &:: a new Ubuntu keeps its disk image on another drive
```

The first run takes 15–40 minutes and downloads a few GB. It installs into the same place as Rig Studio's `rigstudio setup` (`~/Puppeteer`, conda env `puppeteer`), so if you've run that, this takes a minute. Then switch on **Rigging** in the console. When it starts, it checks WSL, the conda env, Puppeteer, both checkpoints and that PyTorch there can see the GPU. If anything's missing it says what (the tab shows "checking Puppeteer in WSL…" for a few seconds first). After fixing it, press **Check again** on the tab or call `POST /v1/rig/check`. Its output is in `logs\setup-rig.log`. The GPU is shared between Windows and WSL; only the normal NVIDIA Windows driver is needed.

`CHS_RIG_MOCK=true` uses a stand-in skeleton and geometric weights (no WSL or GPU), so you can try the page and the API first.

### REST

```bash
# the GLB as the body (options in the query string)
curl --data-binary @robot.glb -H "Content-Type: model/gltf-binary" "http://server:8080/v1/rig/jobs?name=robot.glb"
# or a form upload, or JSON with base64, or rig a 3D-mesh job's model.glb directly
curl -F file=@robot.glb http://server:8080/v1/rig/jobs
curl -H "Content-Type: application/json" -d '{"mesh_job": "565141f60a1b"}' http://server:8080/v1/rig/jobs
# then poll until status is done, and download
curl http://server:8080/v1/rig/jobs/<id>
curl -o robot_rigged.glb http://server:8080/v1/rig/jobs/<id>/rigged.glb
curl -o robot_rig.zip http://server:8080/v1/rig/jobs/<id>/bundle.zip      # rigged.glb + rig.json + rig.txt
# or all in one: waits, then answers with the rigged GLB (or ?format=zip for the bundle)
curl --data-binary @robot.glb -o robot_rigged.glb http://server:8080/v1/rig/generate
```

| Field | |
|---|---|
| the GLB | the body, a form field `file`, or JSON `glb` (base64 or a `data:` URL). One file (`.glb`); Draco / meshopt compression and outside `.bin` files aren't supported |
| `mesh_job` | instead of a GLB: rig that 3D-mesh job's `model.glb` (works with the mesh service off) |
| `seed` | Puppeteer's sampling seed (default `CHS_RIG_SEED`, 0) |
| `skinning` | `false` skips Puppeteer's skinning and uses geometric weights: faster, rougher |
| `name` | a file name for the job (shown in the console, used for the files in `bundle.zip`) |

A job's `status` goes `queued` → `running` → `done` (or `failed` / `cancelled`), with `stage` (`prepare`, `skeleton`, `skinning`, `export`) and `progress` from 0 to 1. Puppeteer doesn't report its own progress, so within a step the bar follows how long that step usually takes. A failed job's `error` has the step's `stage` and the last lines of its `log`. `stats` has `joints`, `skin_weights` (`puppeteer` or `geometric`), `skin_note`, `ik_chains` and what was kept of the look. One job runs at a time. `POST /v1/rig/jobs/{id}/cancel` stops the running Puppeteer process, and `DELETE /v1/rig/jobs/{id}` removes a finished job with its files. `/v1/rig/generate` answers with headers `X-Rig-Job`, `X-Rig-Joints`, `X-Rig-Skin-Weights` and `X-Rig-Json`.

What changes in the file besides the skin: skinned meshes move under the `Rig` node with an identity transform, and their old world transform is baked into the vertices, because glTF ignores a skinned mesh node's own transform (and three.js doesn't). A mesh used by two nodes becomes two meshes, since their weights differ. Earlier skins and animations are dropped (`stats.changes` says so). Quantized positions become plain floats.

## Motion pipeline and Flows

Four services turn a rigged character into an animated one. Each is a package under `chs_server/` that CORE picks up on its own, with its own settings (`CHS_<SERVICE>_*`, see `.env.example`), a console tab, and the same API shape: `GET /v1/<id>/schema`, `POST /v1/<id>/jobs` (JSON) or `/jobs/form` (uploads), `GET /v1/<id>/jobs/{id}` and its files, `/generate` (wait and return the main file), and `WS /v1/<id>/ws` to submit and watch jobs. Files pass between services as `core://<service>/jobs/<id>/<file>` links.

| Service | In → out | Runs |
|---|---|---|
| **Bone labeling** (`bonemap`) | rigged GLB → `bonemap.json` mapping SOMA's 30 joints to its bones; refuses non-humanoids | in CORE, CPU |
| **Retarget** (`retarget`) | GLB + bone map + SOMA motion → `animated.glb`; live socket turns streamed poses into bone rotations | in CORE, CPU |
| **Kimodo** (`kimodo`) | text → SOMA motion + key poses (`keys.json`) | worker in `.venv-kimodo` (`setup-kimodo.cmd`) |
| **MotionBricks** (`motionbricks`) | key poses / locomotion timeline → smooth SOMA motion; live steering socket | worker in `.venv-motionbricks` (`setup-motionbricks.cmd`) |

Kimodo and MotionBricks have mock workers (`CHS_KIMODO_MOCK` / `CHS_MOTIONBRICKS_MOCK`, or `CHS_MOCK`), so the whole chain runs without a GPU. Their real adapters follow NVIDIA's documentation but haven't been run yet; the lines most likely to need adjusting are marked `# VERIFY`. MotionBricks' bundled sample clips are evaluation-only, so its pose library starts with a few built-in poses.

**Flows** are mini-apps that chain services through those same public APIs, listed in the console under the services. The first, **Animate character** (`/v1/flows/animate-character/...`, app at `/flows/animate-character/app`), takes a prompt, image or GLB plus motion text or key poses and runs mesh → rig → bone labeling and Kimodo → MotionBricks side by side, meeting at Retarget. A run can be resumed from a failed step. A flow whose services are off says which ones; `auto_start` switches them on for admin callers or when `CHS_FLOWS_AUTO_START=true`.

## GPU self-test

`selftest.cmd` (or `.venv\Scripts\python -m chs_server.selftest track|image|all`) runs the real models outside the server. Stop CORE first, or switch the services off, so the numbers aren't shared with live traffic.

- **track**: tracks points on a synthetic video whose motion is known exactly, so a wrong coordinate convention shows up as an error. It checks that sessions stepped together give the same answer as sessions stepped alone, and that a point added on a later frame is tracked from there. Then it measures frames per second at batch 1, 4 and 8, and the GPU memory for the weights and for each session's state.
- **image**: draws 512×512 frames, with and without a reference image, and reports the time for prompt encoding, denoising, VAE decoding and the whole image, plus the GPU memory. It saves an example to `data\selftest_image.jpg`.

## Running as a Windows service

```bat
service.cmd -Install      &:: asks for admin, downloads WinSW into tools\winsw, registers and starts "CoreHomeServer"
service.cmd -Status       &:: service state + what /health says
service.cmd -Logs         &:: tail of logs\CoreHomeServer.err.log (the server log)
service.cmd -Logs -Follow &:: ...and keep printing new lines live until Ctrl+C
service.cmd -Restart | -Stop | -Start
service.cmd -Uninstall
```

The service starts automatically (delayed start, so the desktop and Amaran Desktop come up first) and restarts itself 10 s, 30 s and then 2 min after a crash. It runs `.venv\Scripts\python.exe -m chs_server` in this folder, with the same `.env`. Its logs roll over at 10 MB, keeping 8 files, in `logs\`. It runs as LocalSystem, which can use the GPU and reach Amaran Desktop on 127.0.0.1. To run it under your own account instead, use `service.cmd -Install -Account` (WinSW asks for the password). It also shows in `services.msc` as **CoreHomeServer** (installs from before the rename were called **ClefServer**; `service.cmd -Install` replaces that one), and the console's footer says whether it's running as a service. Run `scripts\open-firewall.ps1` once for LAN access.

### Deploying updates

```bat
update.cmd            &:: stop service → pip install → run tests → start service → wait for /health
update.cmd -Pull      &:: git pull --ff-only first (once this folder is a git checkout)
```

`update.cmd` exits non-zero when anything fails, so a scheduled task or a self-hosted CI runner can call it. `ci\github-actions-tests.yml` is a ready GitHub Actions workflow that runs the test suite on Windows for every push. Move it to `.github\workflows\` once the project is on GitHub. The tests use the mock model and need no GPU.

## Configuration

All settings live in `.env` (see `.env.example`) or as `CHS_*` environment variables (CHS = Core Home Server). Settings that only configure the Clef decision service are `CHS_CLEF_*`. `start.cmd -Port 9000 -Quantization 4bit -Mock` overrides them for one run.

**Renamed settings.** CORE began as a single Clef server, so settings used to be called `CLEF_*` (and the package `clef_server`). The old names still work: at startup CORE copies each `CLEF_*` value to its new name when the new one isn't set, and logs a warning listing them. `update.cmd` and `setup.cmd` rename them in `.env` for you; to do it by hand run `.venv\Scripts\python -m chs_server.migrate_env` (it keeps the original as `.env.clef-backup`; `--check` only lists). Most names just swap the prefix (`CLEF_PORT` → `CHS_PORT`); the Clef model's own settings gain `CLEF_` after it (`CLEF_QUANTIZATION` → `CHS_CLEF_QUANTIZATION`, `CLEF_MODEL_ENABLED` → `CHS_CLEF_ENABLED`). The full list is in `chs_server/envnames.py`.

| Variable | Default | |
|---|---|---|
| `CHS_PORT` / `CHS_HOST` | `8080` / `0.0.0.0` | |
| `CHS_API_KEY` | empty (off) | Accepted as an `X-API-Key` header, `Authorization: Bearer`, or `?api_key=` (WebSocket) |
| `CHS_ADMIN_KEY` | empty (this PC only) | Service switches, logs, raw commands, HA exposure. `X-Admin-Key` header or `?admin_key=` |
| `CHS_CLEF_MODEL_DIR` | `.\models\clef-flash` | Local model copy; downloaded only if missing |
| `CHS_CLEF_MODEL_PATH` | empty | Use some other existing model folder as-is (never downloaded) |
| `CHS_CLEF_QUANTIZATION` | `8bit` | `none` / `8bit` / `4bit` |
| `CHS_CLEF_MAX_LENGTH` | `16384` | Token cap per request |
| `CHS_CLEF_MAX_BATCH_SIZE` / `CHS_CLEF_MAX_BATCH_TOKENS` | `16` / `16384` | Per forward pass (padded tokens) |
| `CHS_CLEF_BATCH_WINDOW_MS` | `0` | Wait this long to collect a bigger batch. `0` runs whatever is already queued. |
| `CHS_ALLOW_IMAGE_URLS` | `true` | Lets the server fetch `http(s)` image URLs |
| `CHS_AMARAN_ENABLED` | `true` | Connect to Amaran Desktop and serve `/v1/lights` |
| `CHS_AMARAN_API_KEY` | empty | Your amaran OpenAPI key from tools.sidus.link |
| `CHS_AMARAN_URL` | `ws://127.0.0.1:33782/ws,ws://127.0.0.1:12345` | Amaran Desktop's WebSocket; a comma list is tried in order |
| `CHS_AMARAN_PROTOCOL` | `auto` | `auto`, `2`, `1` or `0` |
| `CHS_HA_ENABLED` | `true` | Default on/off for the Home Assistant service |
| `CHS_HA_URL` / `CHS_HA_TOKEN` | empty | e.g. `http://homeassistant.local:8123`, and a long-lived access token |
| `CHS_HA_VERIFY_SSL` | `true` | `false` for an `https://` instance with a self-signed certificate |
| `CHS_HA_CONFIRM_S` | `1.5` | How long a command waits for HA to report the new state |
| `CHS_HA_TIMEOUT_S` / `CHS_HA_RECONNECT_S` | `10` / `5` | |
| `CHS_DATA_DIR` | `.\data` | Service switches (`services.json`) and, by default, the content store |
| `CHS_CLEF_ENABLED` / `CHS_STORE_ENABLED` | `true` | Default on/off for the Clef and store services (the console's switches win once used) |
| `CHS_STORE_DIR` | `<data>\store` | Store database (`store.db`) and files (`blobs\`) |
| `CHS_STORE_EMBEDDER` | `auto` | `gemma`, `mock`, `none`; `auto` = `mock` when `CHS_MOCK=true`, else `gemma` |
| `CHS_STORE_EMBED_MODEL` / `_DEVICE` / `_DIM` | `google/embeddinggemma-2` / `cuda:0` / `768` | Model id or local folder; GPU; 768, 512, 256 or 128 |
| `CHS_STORE_EMBED_MODALITIES` | `text,image,audio,video` | Which encoders to load |
| `CHS_STORE_FRAME_INTERVAL_S` / `CHS_STORE_MAX_FRAMES` | `5` / `120` | Video stills extracted as `video_frame` records |

## API

Interactive docs are at `/docs`. All endpoints except `/health` and the pages require the API key when one is set. Pages that load media, such as store previews, pass it as `?api_key=`.

### Questions

```json
{
  "topic":   {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "Invoices", "technical": "Bugs"}},
  "outage":  {"type": "noul",   "instructions": "Is a service down?", "criteria": {"true": "optional", "false": "optional"}},
  "urgency": {"type": "score",  "criteria": ["Can wait", "This week", "Today"]}
}
```

| Type | Criteria | Answer |
|---|---|---|
| `noul` | optional `true`/`false` descriptions | `noul` = P(true); `decision` if a `threshold` is set |
| `choice` | 2–255 options, `{id: description}` | `choice`, `confidence`, `probabilities` |
| `score` | 2–10 ordered levels | `score` (expected level), `confidence`, `legend`, `probabilities` |

### `POST /v1/decide`

```json
{
  "id": "optional-correlation-id",
  "context": "any string or JSON value",
  "questions": { "...": "..." },
  "images": ["data:image/png;base64,...", "https://..."],
  "settings": {"threshold": 0.5, "top_k": 3, "include_logits": false, "include_probabilities": true,
               "precision": 4, "max_state_tokens": 4000, "max_length": 8192}
}
```

The response is `{model, answers, usage: {input_tokens}, timing: {encode_ms, queue_ms, gpu_ms, total_ms, batch_size}}`.

### Other REST endpoints

- `POST /v1/decide/batch`: `{items: [<decide request>...], settings}`, with up to 256 items. A failing item returns `{error}` in its slot without failing the rest.
- `POST /v1/systemone`: `{model, state, questions, images?, videos?}`. It returns exactly what Cloudflare's hosted API returns, so existing Jev/SystemOne clients can point here.
- `POST /v1/count_tokens`: `{context}` → `{tokens}`.
- `GET /v1/models` and `GET /health`. Health reports the model state, GPU memory, latency p50/p95, average batch size and queue depth.

Errors look like `{"error": {"code", "message"}}`. The codes are `invalid_request` (400), `request_too_large` (413), `queue_full` (429) and `model_not_ready` (503, returned while the model loads). Schema problems return FastAPI's usual 422.

### WebSocket `/v1/ws`

Each message is a JSON object with a `type` and an optional `id`, which is echoed back. Each connection holds its own session.

| Client → server | |
|---|---|
| `context.set {context}` / `context.append {context, separator?}` / `context.clear` | Replies `ack` with `context_tokens` |
| `questions.set {questions}` / `questions.add {questions}` / `questions.remove {ids}` | Replies `ack` with `question_ids` |
| `session.configure {settings}` | Sets the default settings for this session |
| `decide {context?, questions?, images?, settings?}` | Replies `decision`. Anything omitted comes from the session. |
| `session.get`, `ping {ts?}` | Reply `session` / `pong` |

The server sends `ready` on connect. If the model is still loading, it sends `status` once it's ready (or failed). Multiple `decide` events can run at once, up to `CHS_CLEF_WS_MAX_INFLIGHT`.

See `examples/client.py` for REST, batch and WebSocket usage.

## Amaran lights

CORE can drive Aputure amaran lights through the **Amaran Desktop** app, which owns the Bluetooth link to the lights and exposes a WebSocket on the same PC. CORE keeps one connection open (reconnecting on its own if the app restarts), tracks every light's state, and serves it to the LAN.

1. Install and open Amaran Desktop, and pair your lights in it.
2. Put your OpenAPI key in `.env` as `CHS_AMARAN_API_KEY=...`.
3. Start CORE and open `http://<server>:8080/lights`.

`/health` → `amaran` and `GET /v1/lights/status` show the connection, the protocol version it negotiated, and the last error. Set `CHS_LOG_LEVEL=debug` to log every message to and from the app.

### Targets

Every per-light route takes a **target**: a light's id (`key-light`, from its name), its name (`Key Light`), its raw `node_id`, a scene, `all`, or a comma list (`key-light,fill-light`).

### Endpoints

| | |
|---|---|
| `GET /v1/lights` | Lights and scenes with their last known state, plus connection status |
| `GET /v1/lights/{target}?refresh=true` | One or more lights; `refresh` asks the lights instead of using the cache |
| `POST /v1/lights/{target}` | Set state (below) |
| `POST /v1/lights/{target}/on`, `/off`, `/toggle` | Power |
| `POST /v1/lights/{target}/adjust` | `{"intensity": -10, "cct": 200}` nudges by percentage points / Kelvin |
| `GET /v1/lights/effects`, `/presets`, `/quickshots` | What you can apply |
| `POST /v1/lights/quickshots/{id}` | Apply a quickshot |
| `POST /v1/lights/refresh` | Re-read lights, scenes, presets and state (after pairing a new light) |
| `GET /v1/lights/events` | Server-sent events: `snapshot`, `light` (one light changed), `status`, `discovered` |
| `POST /v1/lights/command` | Raw escape hatch: `{"action", "target" or "node_id", "args"}` sent to the app as-is |

The body of `POST /v1/lights/{target}` holds only the fields to change. Intensity is a percentage. Use at most one colour mode per request:

```json
{"power": true, "intensity": 40, "cct": 5600}
{"hue": 210, "saturation": 80, "intensity": 25}
{"color": "#FF5500"}
{"effect": "candle", "intensity": 30}
{"preset": 7}
{"power": false}
```

Power-on is sent before the other changes and power-off after them. A CCT outside the light's range returns 400. The response lists the affected lights with their new state. A multi-target request that fails for some lights returns the rest with an `errors` list.

```bash
curl -X POST http://server:8080/v1/lights/key-light -H "X-API-Key: $KEY" -H "Content-Type: application/json" -d '{"intensity":40,"cct":5600}'
curl -X POST http://server:8080/v1/lights/all/off -H "X-API-Key: $KEY"
```

Errors use the usual shape. The codes are `amaran_unavailable` (503, app not running or not reachable), `amaran_timeout` (504), `amaran_error` (502, the app rejected the command; `amaran_code` holds its code) and `light_not_found` (404).

### Protocol notes

Amaran Desktop has two wire formats, and CORE speaks both. Current builds use **v2** on `ws://127.0.0.1:33782/ws` (request/response/event messages with an AES-GCM `token`). Older builds use **v1** on `ws://127.0.0.1:12345`, with the OpenAPI key as `client_id`. With `CHS_AMARAN_PROTOCOL=auto`, CORE asks the app which versions it supports and falls back to v1 if it gets no answer. The v2 token is encrypted with your API key when the key is base64 of 32 bytes, as tools.sidus.link issues them.

### Testing without the app

`tests/fake_amaran.py` imitates Amaran Desktop:

```bat
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest -q                     &:: end-to-end tests
.venv\Scripts\python -m tests.fake_amaran              &:: fake app on :33782 for UI work (--legacy for v1)
```

## Home Assistant

CORE can act as a bridge between a Home Assistant instance and your experiments. It keeps one connection open to HA's WebSocket API, reconnecting on its own when HA restarts. It loads every `light.*` and `switch.*` entity and follows HA's state changes, so it also sees changes made from wall switches or the HA app. Experiments only reach the entities you expose.

1. In Home Assistant, open your profile → **Security** → **Long-lived access tokens** and create a token.
2. In `.env`, set `CHS_HA_URL=http://homeassistant.local:8123` (use your instance's address) and `CHS_HA_TOKEN=<token>`.
3. Restart CORE, or restart the Home Assistant service from the console, then open the console's **Home Assistant** tab.
4. Choose an exposure for each light or switch: **Hidden**, **Read** or **Control**. You can also give it an alias such as `desk`.

Everything starts out **hidden**, including entities added to HA later. Exposure and aliases are saved in `data\homeassistant.json`. The tab is an admin page: it shows and controls every entity whatever its exposure, so from another machine it needs the admin key.

If HA rejects the token, CORE stops trying so that HA doesn't ban the server's address after repeated failed logins. Fix the token and restart the service. For an `https://` instance with a self-signed certificate, set `CHS_HA_VERIFY_SSL=false`.

### Exposure

| Exposure | Experiments can… |
|---|---|
| `hidden` | nothing. The entity answers `404 entity_not_found`, exactly like one that doesn't exist |
| `read` | list it, read its state and get its events. Commands answer `403 entity_read_only` |
| `control` | also turn it on/off, toggle it and set its brightness |

### Targets

A **target** is an `entity_id` (`light.desk_lamp`), its alias (`desk`), or a comma list (`desk,switch.fan_plug`). There is deliberately no `all`. A command to a list is checked as a whole before anything is sent: if any target is read-only, nothing changes.

### Endpoints

| | |
|---|---|
| `GET /v1/ha/entities` | Exposed entities with their state, plus connection status |
| `GET /v1/ha/entities/{target}` | One or more entities |
| `POST /v1/ha/entities/{target}` | `{"power", "brightness", "transition"}` (below) |
| `POST /v1/ha/entities/{target}/on`, `/off`, `/toggle` | Optional body `{"transition": 2}` |
| `POST /v1/ha/entities/{target}/adjust` | `{"brightness": -10}` nudges by percentage points |
| `GET /v1/ha/events` | Server-sent events: `snapshot`, `entity` (one changed), `removed` (gone, or hidden again), `status` |
| `GET /v1/ha/status` | Connection, HA version, counts |
| `GET /v1/ha/admin/entities` | **Admin.** Every light and switch with its exposure, including saved ones HA no longer reports |
| `PUT /v1/ha/admin/entities/{entity_id}` | **Admin.** `{"exposure": "hidden" \| "read" \| "control", "alias": "desk"}`. Send either field; `"alias": null` clears it |
| `POST /v1/ha/admin/refresh` | **Admin.** Re-read everything from HA |

```json
{"power": true}
{"brightness": 40}
{"brightness": 75, "transition": 2}
{"brightness": 0}
{"power": false, "transition": 5}
```

`brightness` is a percentage, and setting it turns the light on. `0` means off. `transition` is a fade in seconds. A light that can't fade ignores it and the result lists it under `ignored`. Sending `brightness` to a switch or an on/off-only light returns 400.

The response lists the targets in `entities` with their state, and a `results` entry per target with the HA service called and `confirmed`. `confirmed` is true once HA reports the new state, which CORE waits up to `CHS_HA_CONFIRM_S` for. A command to a list that fails for some targets returns the rest along with an `errors` list.

Each entity looks like this:

```json
{"id": "desk", "entity_id": "light.desk_lamp", "alias": "desk", "domain": "light", "exposure": "control",
 "name": "Desk Lamp", "available": true, "area": "Office",
 "state": {"power": true, "brightness": 80.0, "raw": "on"},
 "capabilities": {"brightness": true, "transition": true}}
```

```bash
curl -X POST http://server:8080/v1/ha/entities/desk -H "X-API-Key: $KEY" -H "Content-Type: application/json" -d '{"brightness":40,"transition":2}'
curl -X POST http://server:8080/v1/ha/entities/switch.fan_plug/toggle -H "X-API-Key: $KEY"
curl -X PUT http://localhost:8080/v1/ha/admin/entities/light.desk_lamp -H "Content-Type: application/json" -d '{"exposure":"control","alias":"desk"}'
```

Admin mode: add `?admin=true`, or send an `X-Admin-Key` header, to any `/v1/ha/entities…` route to see and control every entity regardless of exposure. This is what the console tab does. Only admin callers get it. Without it, exposure applies to everyone, including programs running on the server PC.

Errors use the usual shape. The codes are:

- `ha_unavailable` (503): HA is not connected or the service is off.
- `ha_timeout` (504).
- `ha_error` (502): HA refused the call. `ha_code` holds HA's reason.
- `entity_not_found` (404).
- `entity_read_only` (403).
- `entity_unavailable` (503): the device is offline in HA.

### Testing without Home Assistant

```bat
.venv\Scripts\python -m tests.fake_ha     &:: fake HA on :8123, token "test-token" (a desk lamp, a porch light, a fan plug, ...)
```

Then set `CHS_HA_URL=http://127.0.0.1:8123` and `CHS_HA_TOKEN=test-token`.

## Layout

```
package.json         npm run setup / setup:mock / setup:preview / desktop / clean / test
scripts/onboard/     the guided setup: index.js (installs, serves the walkthrough, opens the desktop app),
                     envfile.js (edits .env in place), public/index.html (the walkthrough page)
scripts/             PowerShell installers and tools: setup, setup-mesh, setup-rig (+ -wsl.sh), setup-kimodo,
                     setup-motionbricks, start, download, service, update, open-firewall, constraints-*.txt;
                     local-env.ps1 + localenv.json (keep downloads in .cache), clean.js (the cleanup tool)
*.cmd                double-click launchers for the scripts above (setup, start, download, service, update,
                     selftest, desktop, clean, setup-mesh, setup-rig, setup-kimodo, setup-motionbricks)
desktop/             the Electron desktop app (see desktop/README.md)
chs_server/          the Python package (python -m chs_server; one worker, so one model copy)
  main.py            FastAPI app: builds the service manager, mounts every router, loads extension packages and flows
  services.py        Service base class + ServiceManager (switches, persistence, health)
  services_builtin.py  Clef, Amaran lights and Home Assistant wrapped as services
  jobs.py            the shared job API (REST + WebSocket, core:// inputs) used by the job-based services
  workerkit.py, workerproc.py   helpers for services that run a worker in their own environment
  engine.py, api_rest.py, api_ws.py, service.py   Clef decisions
  amaran.py, api_lights.py      Amaran Desktop client + /v1/lights
  homeassistant.py, api_ha.py   Home Assistant client + exposure list + /v1/ha
  api_services.py, logbuffer.py, lifecycle.py   /v1/services, logs, graceful shutdown
  config.py, envnames.py, migrate_env.py   settings, and the CLEF_* to CHS_* renames
  localenv.py        points PyTorch/Triton/CUDA caches at .cache before anything loads
  auth.py, errors.py, schemas.py, answers.py, media.py, gpu.py, model_store.py, download.py, selftest.py
  store/             content store (SQLite, EmbeddingGemma 2 embeddings)
  track/             point tracking (TAPNext++; model code in vendor/tapnext)
  imagegen/          image generation (FLUX.2 klein)
  mesh/              3D meshes (TRELLIS.2 worker in .venv-mesh)
  rig/               rigging (Puppeteer in WSL2)
  bonemap/, retarget/, motion/   bone labeling, retargeting, shared motion formats
  kimodo/, motionbricks/   text-to-motion and key-pose motion workers (.venv-kimodo, .venv-motionbricks)
  flows/             Flows: services chained through their public APIs (animate-character)
  static/            the console (index.html) and one page per service; vendor/three/ is three.js, served locally
tests/               fakes (Amaran Desktop, Home Assistant, Puppeteer, Kimodo, workers) and the test suite (mock mode, no GPU)
ci/                  GitHub Actions workflow for the tests
examples/            client.py
extern/, models/, data/, logs/, tools/, .cache/, .venv*/   made on each PC (setup scripts, downloads, runtime data); not in git
```

## Troubleshooting

- **A build fails with a path-too-long error, or something still writes to `C:`**: downloads and temp files are under `.cache\` in the project folder, so a deep project path adds to every build path. Clone to a short path such as `D:\CORE` and enable [long paths](https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation). `clean.cmd --drive C:` lists what CORE has left on `C:`. To turn project-local caches off, set `CHS_PROJECT_LOCAL=false`.
- **`npm run setup` says "forbidden" in the browser, or the page is blank**: open the exact link the terminal prints; it contains a one-time token. If port 8099 is taken, add `-- --port 8100`.
- **`npm run setup` stops during the install**: the message above the stop names the cause (usually a missing Python, or no network). Fix it and run `npm run setup` again; finished steps are skipped. `npm run setup -- --reinstall` forces the installer.
- **An add-on install in the walkthrough fails or sits waiting**: it runs without a console, so it can't ask questions (`setup-rig.cmd` may ask for a Linux username). Run the same `.cmd` in a terminal instead.
- **The desktop app doesn't open after "Open CORE"**: run `desktop.cmd` from the CORE folder to see its messages. The first launch installs the app's packages and needs Node.js 20+.
- **Home Assistant tab says "token rejected"**: the token is wrong or was revoked. Create a new long-lived access token in HA, put it in `CHS_HA_TOKEN`, and restart the service. CORE doesn't retry a rejected token, because HA bans addresses after repeated failed logins.
- **A device is missing from the Home Assistant tab**: only `light.*` and `switch.*` entities are loaded. If you added the device to HA after CORE connected, it should appear on its own; otherwise press **Refresh**.
- **Console says a switch or log needs admin rights**: you're on another machine. Enter `CHS_ADMIN_KEY` in the console's **Admin key** box, or use the console on the server PC itself.

- **Lights page says "Can't reach Amaran Desktop"**: the app isn't running, or it listens somewhere else. Check its port and set `CHS_AMARAN_URL`.
- **Connected, but "refused the device list"**: the app rejected the request. Check `CHS_AMARAN_API_KEY`. Try `CHS_AMARAN_PROTOCOL=1` or `2` to pin a protocol version.

- **`CUDA is not available`**: torch was installed without CUDA. Delete `.venv` and rerun `setup.cmd`, or try `setup.cmd -Cuda cu126` / `-Cuda cu130` to match your driver.
- **The model stays in `loading` for a long time**: only the very first start downloads (~19 GB, into `models\clef-flash`). After that, startup loads from disk with no network check.
- **`state: error` in `/health`**: the `error` field holds the exception, and the console has the full traceback.
- **`... requires the Torchvision library`**: run `.venv\Scripts\python.exe -m pip install "torchvision==0.26.*" --index-url https://download.pytorch.org/whl/cu128`. Use the same `cu1xx` you set up with; torchvision 0.26 pairs with torch 2.11.
- **bitsandbytes errors**: use `CHS_CLEF_QUANTIZATION=none` to rule it out (with short contexts), or upgrade with `pip install -U bitsandbytes`.
- **Store tab says "embedder failed: sentence-transformers is not installed"**: run `.venv\Scripts\python -m pip install -e ".[store]"`, then restart the store service from the console.
- **Store embedder can't download `google/embeddinggemma-2`**: if Hugging Face asks you to accept the model's terms, accept them on the model page, run `.venv\Scripts\huggingface-cli login`, and restart the store. Or point `CHS_STORE_EMBED_MODEL` at a local copy of the model.
- **Point tracking or image generation says `No module named 'einops'` / `diffusers ... is missing`**: run `setup.cmd` again (it keeps your `.venv` and adds the new packages), then switch the service off and on.
- **The image page stays empty, or each image takes seconds instead of a fraction of one**: the GPU is full and Windows is spilling into system RAM. The log warns "rendering is slow", and the page says so after 6 s. Free memory as described in the next item.
- **A service says "needs about N GB of GPU memory, but only M GB … is free"**: the memory check stopped it from loading next to the other GPU services. Switch one of them off, or shrink one (`CHS_CLEF_QUANTIZATION=4bit`, `CHS_IMAGE_WEIGHTS=fp8`), then switch this one on again.
- **Image generation fails with CUDA out of memory**: the GPU is shared. Set `CHS_CLEF_QUANTIZATION=4bit` for Clef or switch it off, set `CHS_IMAGE_WEIGHTS=fp8`, or set `CHS_IMAGE_TEXT_ENCODER=offload`.
- **3D meshes says "No TRELLIS.2 environment at …\.venv-mesh"**: run `setup-mesh.cmd`, or point `CHS_MESH_PYTHON` at a Python that has TRELLIS.2 installed.
- **3D meshes says "TRELLIS.2 isn't fully installed in .venv-mesh: missing cumesh, …"**: those extensions didn't build. Run `setup-mesh.cmd` again; the compiler errors are at the end of `logs\setup-mesh.log`. Or install prebuilt wheels with `-WheelDir`.
- **3D meshes stays on "loading TRELLIS.2: …" for a long time**: the summary names the step it's on, and the worker logs a line every 30 s while it loads (including how much of the first ~16 GB download is on disk). It gives up after `CHS_MESH_LOAD_TIMEOUT_S` (an hour) and says which step it was stuck on.
- **3D meshes says "Hugging Face refused a download"**: accept the terms on the DINOv3 and RMBG-2.0 model pages while logged in, and put a token in `CHS_MESH_HF_TOKEN`. Then restart CORE (it reads `.env` only when it starts).
- **A mesh job fails with "wants about N GB of free GPU memory"**: another service holds the GPU. Switch Clef off or to `4bit`, or lower `CHS_MESH_MIN_FREE_GB` if you've seen the job fit. The worker's own log lines are in the 3D meshes **Logs** tab.
- **A mesh has holes, spikes or a missing side**: look at the job's `prepared.png`. A cluttered background, a cropped object or a top-down view gives TRELLIS.2 little to work with. Try a plain background, the whole object in frame, a three-quarter view, or another seed.
- **The camera doesn't work in the tracking or image page from another PC**: browsers only allow the camera on `https://` or `localhost`. Use the console on the server PC (or the desktop app), or use a video file.
- **The service installed but the console doesn't load**: run `service.cmd -Logs`. The most common causes are the port already being in use by a `start.cmd` window, or a broken `.env` value.
