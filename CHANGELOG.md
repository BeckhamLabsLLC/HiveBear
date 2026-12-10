# Changelog

All notable changes to HiveBear are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.14] - 2026-12-10

Joining the mesh now works, and is one click away.

### Added
- Desktop: "Join the mesh when I finish" on the welcome screen (off by
  default), and "Join the hive" after your first chat joins in one click.
- Desktop: the Dashboard shows how many peers are online across the
  network, even before you join.
- Desktop: when the mesh is offline, the Mesh page says why.

### Fixed
- `hivebear contribute` dropped off the network after five minutes while
  still showing "Contributing (active)". It now stays registered and shows
  its real status.
- Contributors could never join a swarm: matchmaking was always refused.
- Desktop: the Settings mesh switch didn't start or stop anything. It now
  joins or leaves immediately.
- Chat prompts for Llama 3 models started with two BOS tokens, which hurt
  replies.
- `contribute --model` showed the wrong model's name and size.

### Changed
- llama.cpp bindings updated to llama-cpp-2 0.1.159 (thanks @cyrill62),
  which supports newer CUDA drivers.
- No relay server is configured by default; the old default never existed.

### Security
- Updated rusqlite (bundled SQLite 3.54), serde_json, url, cookie,
  quinn-udp and others for new RustSec advisories.

## [0.1.13] - 2026-11-03

Long prompts no longer crash the local server, and desktop settings stick.

### Fixed
- `hivebear serve` (and the desktop app) crashed on any prompt longer than
  512 tokens, which is most requests from coding assistants such as Cursor or
  Continue. Long prompts now work.
- The context length you load a model with is now used when generating; it
  was ignored. Prompts too long for the context window get a clear error.
- Emoji and other characters split across tokens no longer disappear from
  replies.
- Models that this version can't load now say which architecture they use
  (for example `gemma4`) instead of "null result from llama cpp".
- Desktop: mesh settings and cloud API keys are saved. They looked saved but
  were lost on restart.
- Desktop: error messages are readable instead of raw JSON.
- Desktop: the crash-reporting notice no longer reappears at every launch.
- Android: no more update-check errors (the desktop updater doesn't apply).
- `hivebear update` no longer panics.

### Security
- Updated rustls-webpki, webpki-roots, tokio and zstd for new RustSec
  advisories; the self-updater moves to self_update 1.3.

## [0.1.12] - 2026-10-16

Settings save on Android again, and joining the hive works there.

### Fixed
- The Android app could not save settings: every change was lost, and the app
  came back on defaults at each launch. It now keeps its settings in its own
  app data folder, alongside the model list and chat history.
- On Android, Join on the hive page failed before the node started, so the
  app never found any peers. Same cause as above.
- Crash reporting on Android now respects a saved opt-out from the first
  moment of startup.

## [0.1.11] - 2026-10-15

The Linux AppImage opens again, and loading a second model works.

### Fixed
- The Linux AppImage crashed before showing a window on newer distributions
  (seen on Fedora 44): "Could not create default EGL display:
  EGL_BAD_PARAMETER". The AppImage no longer bundles its own copy of
  libwayland, which conflicted with the system's graphics drivers.
- A graphics-driver problem while detecting GPUs can no longer stop the desktop
  app from starting; it now starts without GPU information instead.
- Loading a model after another had already been loaded failed with "Failed to
  init llama backend: BackendAlreadyInitialized".
- Links in Settings → About did nothing in the Android app, and the Account
  page's Upgrade button could not open checkout.

### Security
- Updated quinn-proto, fixing ways a remote mesh peer could crash the QUIC
  transport or grow its memory without bound (RUSTSEC-2026-0338, -0339,
  -0340).
- Updated rustls (RUSTSEC-2026-0346 to -0349).

## [0.1.10] - 2026-10-09

Installing a model works again.

### Fixed
- Every model install and search failed with "HuggingFace API error: error
  decoding response body", in both the desktop app and the CLI. HuggingFace
  now sends a model's id under two names and HiveBear rejected the response.
- `hivebear install`, `search` and `benchmark` exit with status 1 when they
  fail instead of 0.
- Anonymous usage counts (if enabled) are no longer lost when the first send
  fails or times out; they are retried the next time instead.

## [0.1.9] - 2026-10-08

Getting from the website to a first answer, and sharing a benchmark, now
actually works.

### Added
- Real benchmarks in the desktop app on an installed model, with a "Share to
  leaderboard" button. Results are anonymous by default and show up on
  https://hivebear.com/benchmarks.
- `hivebear benchmark --model <id>` asks whether to share anonymously and says
  what happened; `--no-share` skips the question.
- First-run install: the welcome screen recommends a model that fits, shows its
  download size, and installs it with a progress bar.
- Opt-in anonymous usage counts (first launch, first chat, benchmark shared),
  toggle in Settings. No prompts, no content, no IP.
- Intel Mac desktop build, ad-hoc signed macOS apps, `install.sh --desktop`,
  and a Windows PowerShell installer (`irm https://hivebear.com/install.ps1 | iex`).
- The in-browser engine streams tokens and runs with WASM SIMD.

### Fixed
- In-app updates: the updater permissions were missing, so no install could
  update itself. **Upgrading from 0.1.8 or earlier needs one manual reinstall.**
- Linux builds target glibc 2.35 (Ubuntu 22.04, Debian 12) and no longer need
  libgomp.
- The in-browser engine crashed on its first token.
- CPU usage in benchmark results showed 100x too high.
- The account token is only ever sent over HTTPS (or to localhost).

### Changed
- The mesh is off until you join it, so first launch no longer triggers a
  firewall prompt. Existing configs keep their setting.

## [0.1.8] - 2026-09-21

A node can now register with the coordinator. None ever could before, so the
mesh had no members at all — the peer count has been zero since March. Android
also runs models on the device instead of only through a remote peer.

### Fixed — the mesh

- **No client could register.** `node_id` was serialized with
  `serialize_bytes`, and JSON has no byte type, so it went out as an array of
  32 numbers while the coordinator declares `node_id` as a string and
  validates it with `hex::decode`. Every `/register` and `/heartbeat` came
  back `422 Unprocessable Entity`. It now encodes as hex for human-readable
  formats and keeps the compact byte form for bincode, which is what the mesh
  wire protocol uses.
- **Registration carried no proof of key.** `/register` requires a `signature`
  over `register:{node_id}:{timestamp}` and rejects anything without one, but
  the discovery client held no signing key, so it could not have produced one
  even with the encoding right. It now signs with the node identity.
- **Registered nodes still saw an empty mesh.** `GET /peers` authenticates the
  caller, and peer discovery was the one request that did not send the
  registration token. The `401` was folded into an empty result, so a broken
  mesh was indistinguishable from an idle one.

### Added

- **On-device inference on Android.** llama.cpp now compiles into the APK for
  arm64 and x86_64, so a phone runs models locally rather than only relaying
  to a peer. Candle stays out on Android — its ARM FP16 build issues are
  unchanged — so it is excluded by target rather than by feature.
- **Crash reporting**, off unless you turn it on, for the CLI, the desktop app,
  its webview, and Android. The DSN is compiled in only for official release
  builds, so anything built from source cannot report regardless of config.
  See `docs/telemetry.md` for exactly what is sent.

### Fixed — Android

- **The app died moments after launch.** Mesh auto-start called `tokio::spawn`
  from a thread with no runtime entered — desktop happens to have one there,
  Android does not — and the panic unwound across the FFI boundary into
  `SIGABRT`. The guard around it tested for `Err`, which a panic never
  produces. It now spawns through Tauri's runtime, and the mesh returns an
  error instead of panicking, so a library can no longer abort its host.
- **The APK was never installable.** The release build had no signing config,
  so it came out unsigned and Android refused it. Release builds are signed
  when a keystore is configured, and fall back to the debug key otherwise
  rather than producing something unusable.
- **The Android build had never once succeeded.** The SDK setup asked for the
  obsolete `tools` package, and the Rust targets were added to the wrong
  toolchain, so it failed before reaching a build.

### Fixed — build and packaging

- **The Docker images build.** With libclang added, the build reached the
  runtime stage and failed there instead: `chown: cannot access '/data'`.
  `VOLUME /data` does not create the directory, and anything written to a
  volume path after `VOLUME` is declared is discarded, so the image had never
  got this far to show it. The user and data directory are now created before
  the volume is declared. Verified locally: the image runs as the non-root
  `hivebear` user with `/data` owned by it and writable. A package pushed to
  ghcr for the first time is private, so it must be made public before
  `docker pull` works for anyone.
- Docker images are built on every change to `main` now, not only when a
  release is tagged. Both faults above had accumulated behind that blind spot.
- `cargo install tauri-cli` uses `--force`. The cargo cache restores
  `~/.cargo/bin`, so every run after a successful one failed with "binary
  `cargo-tauri` already exists in destination" — including the release job.
- The Homebrew formula carries real checksums instead of placeholders, and a
  version check fails the build when the four files that declare the version
  disagree. The formula had been stuck at 0.1.3 while everything else moved.
- All 11 npm advisories in the desktop app are cleared, including a
  react-router RCE.

## [0.1.7] - 2026-09-20

The mesh did not work before this release. Several independent defects each
prevented it on their own; they are all fixed, and there are tests covering
the specific failures.

### Fixed — the mesh

- **`hivebear contribute` failed on every machine.** It asked for model ids
  with a quantisation suffix (`phi-3-mini-3.8b-q4_k_m`), and three that are
  not in the catalogue at all. Model resolution is exact, so every tier
  failed, nobody could become a peer, and the coordinator reported zero
  peers. This was the root cause of "the mesh is empty".
- **A node could hold exactly one peer connection.** Every TLS connection
  used the same server name, and certificate pinning keys on that name, so
  the second distinct peer was rejected as a possible MITM.
- **`hivebear mesh run` never reached the mesh.** It dialled a transport that
  had never called `listen()`, so it failed every time and silently fell back
  to local inference.
- **Port 7878 was bound twice.** The background node grabbed it before
  `mesh start` and `contribute` tried to, so both failed with "address
  already in use" against a node the same process had just started.
- **Registration reported success when the coordinator was unreachable**, so
  the CLI and desktop both said "Connected to Hive" while connected to
  nothing. Registration state is now tracked separately and retried.
- **Pipeline-parallel inference could not complete.** Workers sent their
  output back to the sender instead of forwarding it, and never emitted
  logits, so the initiator waited forever. Embedding and sampling were also
  smuggled through the wrong method using out-of-band type tags, so neither
  actually happened.
- **Concurrent tasks stole each other's messages** from one shared queue, and
  discarded what they took. Inbound messages are now routed per session.
- **NAT discovery measured the wrong socket**, advertising a port nothing was
  listening on, and hole punching never told the other side to dial.

### Added

- **Layer splitting.** A model too large for one machine now runs across
  peers, with the initiator serving the first stage. Layer counts come from
  the model file instead of a hardcoded guess.
- **TURN relay support** for peers behind symmetric NATs, which hole punching
  cannot reach. Requires a relay to be deployed; see `deploy/turn`.
- **Verification that means something.** Workers now recompute a challenged
  input and report the hash of what they produced. Previously a challenge
  carried only a hash of the input — unanswerable — so the responder simply
  asserted it had passed, and peer reputation never moved.

### Fixed — desktop and install

- The **auto-updater never worked**: the app was not built with updater
  artifacts, so the update manifest was empty and every install was frozen at
  the version it shipped with. If you are on 0.1.5, this is the last update
  you will need to install by hand.
- The app could **die during startup with no window and no error**. A corrupt
  model registry or chat database now repairs itself instead.
- `uninstall.sh` **left everything behind on macOS** — it looked in Linux
  locations, so config and the whole model cache survived.
- `install.sh` could **reject a valid download** through an over-broad
  checksum match.
- **The Docker build gets further, but still does not publish an image.** The
  first cause is fixed: `llama-cpp-sys-2` generates its bindings with bindgen,
  which needs libclang, and the slim Rust and CUDA base images do not ship it
  (the GitHub runners do, which is why ordinary CI stayed green). The Rust
  version was bumped three times chasing this and never touched the cause.
  A second fault was hiding behind it and is fixed for the next release.
- **`cargo install` did not compile.** It ignores `Cargo.lock`, so it picked
  up llama-cpp-2 0.1.156, which added a parameter to `LlamaSampler::penalties`
  in a patch release. Both llama-cpp crates are now pinned, and the README's
  install command passes `--locked`.

## [0.1.5] - 2026-03-30

### Added
- Android/mobile support via Tauri
- Community benchmark sharing and hardware-matched model recommendations
- Ollama-compatible `serve` mode with overflow-to-mesh
- Universal AI backend for IDE extensions (OpenAI-compatible API server)
- Comprehensive security hardening across all crates

### Fixed
- Tauri bundle artifact paths (workspace root, not src-tauri)
- macOS minimum system version set to 10.15
- `MACOSX_DEPLOYMENT_TARGET=10.15` for llama.cpp `std::filesystem` compatibility
- Corrected default URLs from hivebear.dev to hivebear.com
- Clippy `single_match` lint and `cargo fmt` diffs

## [0.1.2] - 2026-03-30

### Fixed
- Release workflow tolerates matrix failures
- Docker Rust updated from 1.83 to 1.88 (time-0.3.47 compatibility)
- OpenSSL added for cross-compile builds
- Release pipeline reliability improvements
- Added `update` and `uninstall` CLI commands

### Changed
- cargo-deny v2 configuration updated (removed deprecated keys)
- License allowlist expanded: MPL-2.0, Apache-2.0 WITH LLVM-exception, CDLA-Permissive-2.0
- Relaxed npm audit to critical-level only

## [0.1.0] - 2026-03-29

### Added
- Initial open-source release
- Hardware profiling and smart model recommendations
- Multi-engine inference orchestration (llama.cpp, Candle)
- P2P mesh distributed inference via QUIC transport
- OpenAI-compatible API server
- Model registry with HuggingFace integration
- SQLite conversation persistence
- Tauri desktop application (Linux, macOS, Windows)
- WASM bridge for browser-based inference
- CLI with quickstart, profile, recommend, search, install, run, mesh commands
- Docker images (CPU and CUDA variants)
- Cross-platform install script with SHA256 verification
- Homebrew tap and Scoop bucket

[0.1.5]: https://github.com/BeckhamLabsLLC/HiveBear/releases/tag/v0.1.5
[0.1.2]: https://github.com/BeckhamLabsLLC/HiveBear/releases/tag/v0.1.2
[0.1.0]: https://github.com/BeckhamLabsLLC/HiveBear/releases/tag/v0.1.0
