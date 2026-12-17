# Agent instructions

## Project goal

Build a foreground iOS app that runs local text and image inference and exposes it to a PC through an authenticated OpenAI-compatible HTTP API. Local-first privacy is required.

## Architecture rules

- Route HTTP input through the OpenAI adapter into `InferenceRequest`, then through the `InferenceBackend` protocol.
- Do not reference LiteRT-LM from HTTP handlers, views, or model registry code.
- Keep model files outside the app bundle. Import them into Application Support and record a SHA-256 digest.
- Play tab records (screens, actions, rewards) and trained networks stay in Application Support/Play on the phone; training runs on the phone. Inference and training never use the PC.
- Camera, photo library and microphone are used only as inputs of the on-device chat (Chat tab), at the user's request; their data stays in memory and goes only to the local model. Keep TTS, ROS, and cloud inference out of scope.
- Keep prompt text and image contents out of logs and metrics. The Output tab may show them on screen, from memory only.
- Do not add telemetry, analytics, advertising, or remote crash reporting. The only outbound connections are to `huggingface.co`, to search and download models when the user asks for it, and to the web pages the user opens in the Play tab's browser.
- Keep LAN exposure opt-in; do not silently expose the API to the local network.
- Do not commit secrets, provisioning profiles, signing certificates, or model files.
- Keep the API and errors documented when their behavior changes.
- The app's user-visible text (labels, explanations, and error messages shown on screen) is Japanese. API error types, log event names, and identifiers stay English.

## Build and verification

- Open `iPhoneLocalAI.xcodeproj` with Xcode 26 or later for builds intended for App Store Connect upload.
- Build: `xcodebuild -project iPhoneLocalAI.xcodeproj -scheme iPhoneLocalAI -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO build`
- Test: `xcodebuild -project iPhoneLocalAI.xcodeproj -scheme iPhoneLocalAI -destination 'platform=iOS Simulator,name=iPhone 17,OS=26.5' test`
- Lint: `swiftlint lint --quiet`
- Linux development cannot run Xcode or validate iOS frameworks; rely on the macOS GitHub Actions workflow until a Mac runner is available.
- Run lint, build, and tests before committing when macOS CI is available. Do not mark them as passing unless the command or GitHub Actions run completed successfully.
- The repository is public, so workflow logs and artifacts are visible to anyone: keep device UDIDs, signing material, and keys in secrets, and keep the development IPA encrypted. macOS runs are slow; avoid needless pushes of app sources (each triggers a dev build), batch related changes into one push, and start `pull-request.yml` or `testflight.yml` manually only when needed.
- Do not claim device, USB, LiteRT, or TestFlight verification until it has actually run.

## Physical iPhone verification (USB)

Use these helpers for device checks from Ubuntu:

- Connection check: `bash scripts/iphone/check.sh`
- Screenshot: `bash scripts/iphone/screenshot.sh` (latest image: `artifacts/iphone/latest.png`)
- iPhone logs: `bash scripts/iphone/syslog.sh`
- HTTP API: run `bash scripts/iphone/proxy.sh` in a separate terminal (`127.0.0.1:8080 -> iPhone:8080`)
- Screens: the app accepts launch arguments so a screen can be opened and checked with a screenshot without touching the phone, for example `APP_ARGS="-initialTab models -modelBrowserQuery gemma" bash scripts/iphone/launch.sh` (tabs: `server`, `chat`, `models`, `settings`, `diagnostics`; `-chatPane api` shows the requests from the PC in the Chat tab; the logs open from the Diagnostics tab; `-modelBrowserRepository owner/name` opens a repository's file list).
- Screen contents: `pymobiledevice3 developer accessibility list-items` prints the labels of the elements on screen, which is quicker to check than a screenshot. A black screenshot with a working API means the app was relaunched the wrong way (see "Restarting the app").
- Models on the phone: `GET /models` lists installed models and downloads; `POST /models/downloads` makes the phone download a file from Hugging Face.
- Restarting the app: use the helper scripts. `pymobiledevice3 developer dvt launch` on its own kills the running instance and starts a new one at once, which leaves the new instance with a black screen although it keeps serving the API; the scripts stop the app, wait, then launch with `--no-kill-existing`.
- App stdout/stderr: `bash scripts/iphone/launch.sh [MODEL_ID]` relaunches the app and streams its output. llama.cpp and LiteRT-LM report load errors only there. With `MODEL_ID` the app loads that model at launch, without the API key or a tap on the phone.
- API key: `source scripts/iphone/get_api_key.sh` (reads the key copied in the app into `API_KEY`; never print it)
- Temperature and conversation length: `bash scripts/iphone/temperature.sh [SECONDS]` prints the battery temperature in degrees (iOS gives apps only four heat levels; the battery number is a weak proxy). `python3 scripts/iphone/measure_turns.py MODEL_ID [--image FILE] [--cooldown MIN] [--save FILE]` measures turns until the context is full, per-turn time, heat and recall. Never use `pkill -f` from a tool call: it also matches the calling shell.
- Hugging Face models: `bash scripts/iphone/hf_model.sh REPO` lists the model files of a repository; with file names it downloads them to `~/models/` and pushes them to the phone. `bash scripts/iphone/try_model.sh MODEL_ID ["PROMPT"] [IMAGE]` sends a test request and prints the reply and speed.
- Model transfer: `bash scripts/iphone/push_model.sh PATH/TO/model.litertlm` (or `model.gguf mmproj.gguf`) uploads into the app's Documents folder; the app moves it into Application Support on launch. Keep model files outside the repository.
- Install app changes: push to `iphone`, then `bash scripts/iphone/install_dev_build.sh --wait` installs the development-signed IPA from the `iOS dev build` workflow over USB. Use the manual TestFlight workflow only for distribution builds.
- `DEV_IPA_PASSWORD` only encrypts the IPA artifact; it has nothing to do with code signing. GitHub secrets cannot be read back, so every development PC keeps the same value in `~/.config/iphone-local-ai/dev-ipa-password`. It was rotated on 2026-09-30; README.md explains how to rotate it again. Never commit or print the value.
- The helpers need only `pymobiledevice3` (user-level pip install); `iproxy`, `idevice_id`, and `idevicesyslog` are used when installed. `install_dev_build.sh` also needs an authenticated `gh` and the `DEV_IPA_PASSWORD` value.

## Dependency policy

Prefer Apple frameworks and Google's official LiteRT-LM distribution. Before adding a dependency, verify its license, source availability, maintenance status, and security impact from primary sources. Do not add model binaries to Git or the app target.
