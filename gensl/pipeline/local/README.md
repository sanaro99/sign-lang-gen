# Run GenSL fully on one Windows PC (no paid service)

This is the setup the team uses on a laptop with no separate graphics card (tested on an Intel Core Ultra 9 with
Intel Arc 140T graphics and 32 GB RAM, December 2026). Unsloth Studio serves a small Gemma 4 model on the built-in
GPU, the GenSL service turns speech into signing, and the Chrome extension shows Bruce on YouTube.

## One-time setup

1. **Install Unsloth Studio** (https://unsloth.ai). The script expects `unsloth.exe` at
   `%USERPROFILE%\.unsloth\studio\bin\unsloth.exe`; pass `-Unsloth <path>` if yours is elsewhere.
2. **Service.** Follow steps 1 to 3 of `../README.md` ("Set up"): copy `config.example.json` to `config.json`,
   make a Python virtual environment in `service\.venv` and install `requirements.txt`, fetch the speech models,
   and get a motion library. The motion library and speech models are not in git; ask the project lead for a copy,
   or build the library from the sources listed in `../README.md`.
3. **Point the service at Unsloth.** In `config.json` set:
   ```json
   "llm": {"baseUrl": "http://127.0.0.1:8889/v1", "model": "unsloth/gemma-4-E4B-it-GGUF", ...}
   ```
   Leave `apiKey` empty. The script passes Unsloth's key to the service as an environment variable.
4. **Extension.** In `..\extension` run `npm ci` and `npm run build`. In Chrome open `chrome://extensions`, turn on
   Developer mode, choose **Load unpacked** and pick `..\extension\dist\demo`. Turn off the kirosign extension if
   you have it (both put an overlay on YouTube). After pulling new code, rebuild and press the reload arrow on the
   extension's card.

## Every time

```
powershell -ExecutionPolicy Bypass -File gensl\pipeline\local\start-local.ps1
```

It starts Unsloth Studio with `unsloth/gemma-4-E4B-it-GGUF:UD-Q4_K_XL` on port 8889 (unless it already answers),
then opens a window titled "GenSL service" running the service on http://127.0.0.1:8788. Check
http://127.0.0.1:8788/health says `"status":"ok"`. The first start downloads about 5 GB; later starts take about
15 seconds.

Then open a YouTube video, click **ASL** in the player bar (next to CC), allow audio and play. A blue line under
the ASL button shows how much of the video is prepared. Bruce signs every sentence that is ready; pause for a
while to let it get ahead. Playback is never blocked.

To stop: close the "GenSL service" window, then run the same command with `-Stop`.

## Notes

- **Keep the key private.** Unsloth prints an API key when it starts. The script saves it to
  `%LOCALAPPDATA%\gensl-local\unsloth-key.txt` (outside the repository) and never shows it. Unsloth's log in the
  same folder also contains it. Never commit that folder or paste the key anywhere.
- **Port 8889**, because Unsloth Studio's own app uses 8888.
- **`--disable-tools` matters.** Without it Unsloth adds about 1,700 tokens of tool instructions to every request.
- **`HF_HUB_OFFLINE=1`** is set for the service because some networks block huggingface.co; the embedding model
  must already be cached if you turn retrieval on.
- **Speed measured on that laptop (2026-12-14):** about 1 second per sentence once warm, about 13 seconds for the
  first one after a start. With Ollama on the CPU it was about 6 seconds per sentence.
- Paths can all be changed with parameters (`-Python`, `-Service`, `-Local`, `-Model`, `-Port`); see the top of
  `start-local.ps1`.
- Not yet tried end to end on real YouTube in Chrome with this exact setup.
