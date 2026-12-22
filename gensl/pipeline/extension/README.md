# GenSL extension for YouTube

Adds ASL signing by Bruce to YouTube videos. Bruce signs what is said in the video, using the GenSL service
running on this computer (`../README.md` has the setup). Experimental machine signing, pending Deaf ASL review.

## Using it

- **Turn it on** with the **ASL** button in YouTube's player bar, right next to **CC**. A red line under it
  means it is on, like captions. A small dot on it shows what is happening: green while listening or signing,
  blue and blinking while a sentence is being translated, amber when something needs attention.
- **While the video plays you see only Bruce.** Everything around him is see-through, and clicks there go to
  the video as usual. His body fades out at the bottom edge instead of ending in a hard line.
- **Move him** by dragging him anywhere on his body. Dropped near an edge of the video, he snaps to it.
- **Click him** to open the window: a panel behind him with a wide bar on top to drag, **Settings**,
  **Hide**, **Off**, the status, "Why this signing?" and a resize handle on every corner. In the open window,
  **dragging on him turns the 3D view** and the scroll wheel zooms (Alt + arrows and Alt + plus or minus from
  the keyboard); the bar on top still moves the window. Your view is remembered; Settings has
  **Reset the 3D view**. Click him again,
  press **Hide** or Escape, or click elsewhere to go back to only Bruce. While the video plays the window
  also closes by itself 4 seconds after the pointer leaves it.
- **The whole video is prepared ahead of time.** When you turn signing on, the local service downloads the
  video's audio and translates it in the background, even while the video is paused. A blue line under the
  ASL button and a note under Bruce show how far it has got. Playback is never blocked: play whenever you
  like, and Bruce signs every part that is ready. Pause for a while to let it get ahead. This download is a
  demo-only approach (see the pipeline README). If it fails, the note under Bruce says why and signing
  follows the audio live instead.
- **Signing keeps step with the video.** Signing a sentence usually takes longer than saying it, so Bruce
  finishes each sentence and the next one starts after it, up to 1.2 times faster when the next sentence is
  close. A sentence that would start more than 3 seconds late cuts the one before it short, and one whose speech
  ended more than 4 seconds ago is left out. (Before, every new sentence cut the one being signed short. Replayed
  on the first minute of a NASA video: 10 of 21 sentences signed to the end instead of 4, 68 of 97 signs shown
  instead of 53.) Nothing is signed during an advertisement.
- **While a sentence is being translated** (live listening only) (about 6 seconds a sentence on a laptop) a small note with three
  dots appears under him, so it is clear that signing is on its way. When signing runs behind, the status
  says how many seconds behind the speaker it is.
- **His spot is remembered relative to the video**, so he stays in the same corner, at the same share of the
  video, in theater mode, full screen or a smaller window.
- **Settings**: size (S, M, L), what is behind him (None, a soft Shade, or a solid Panel for busy videos),
  the gloss under him as he signs, keep rehearsal results, put the window back in the corner, review or
  withdraw audio consent.
- **Keyboard**: Tab to Bruce, Enter opens the window, Shift + arrows move him, Shift + Ctrl + arrows resize.

## The avatar is shared, not copied

The build bundles `gensl/avatar.html` (the same player the demo pages use) into the extension, so the extension
always has the latest signing motion. `npm run check` fails if the bundled player lacks the natural-motion
code or the two embed features the extension uses (`?bg=none` for the see-through background, and the
`gensl.bounds` message that says where Bruce is, so only he is clickable).

## Checks

- `npm run check`: types, unit and property tests, both builds, package checks.
- `npm run e2e`: loads the built extension into Chromium on a stand-in YouTube page with a stand-in service,
  and checks the button, consent, see-through window, drag, click to open, and placement. A last run (`--steady`)
  checks that signing goes on through full screen, scrolling, and a new video opened while paused. `--shots <folder>`
  saves screenshots. Set `SLG_CHROMIUM` to use a Chromium other than Playwright's own.
- GitHub runs both, plus the service tests, and packages the zip (`.github/workflows/gensl.yml`).

## Ideas not built yet

- A toolbar popup that says whether the service is running, with a one-click way to start it.
- A keyboard shortcut to turn signing on and off.
- "Wait for signing": slow the video a little, or pause at the end of a sentence, when Bruce falls far behind.
- Bruce in YouTube's own Settings menu and in the miniplayer.
- Live captions and Bruce together: show the English sentence next to the gloss for learners.
- A first-run tour (three short tips: the ASL button, drag him, click him).
- Publish to the Chrome Web Store from CI once the service can be installed with one click.
