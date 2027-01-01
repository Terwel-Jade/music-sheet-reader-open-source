# Music Sheet Reader: open-source parts

The open-source parts of Music Sheet Reader, an Android app that reads sheet music and plays it. The rest of the app is
not open source. homr's license allows this, see [LICENSE_EXCEPTION.md](LICENSE_EXCEPTION.md). The files match version
0.15.0 of the app and have the same paths as in its project.

Uses homr (https://github.com/liebharc/homr), licensed under AGPL-3.0.

## What is here

- `homr/`: homr 1.0.0 as published on [PyPI](https://pypi.org/project/homr/1.0.0/), unchanged.
- `app/src/main/python/`: the code that runs homr inside the app. `faster.py` replaces some of homr's functions when the
  app starts. The other files call homr or stand in for packages that have no Android version.
- `app/src/main/java/app/musicsheet/reader/HomrDecoder.kt`: homr's loop that writes the notes, written again in Kotlin.
- `docs/models.md` and `tools/make_models.py`: how the app's changed versions of two homr models are made.
- `docs/fluidsynth.md` and `lgpl-sources/`: how the FluidSynth library in the app is built, and its sources.
- `PRIVACY.md`: the privacy policy of the app.

## Licenses

- `homr/`, `app/src/main/python/`, `HomrDecoder.kt` and `tools/make_models.py`: AGPL-3.0, see [LICENSE](LICENSE), with
  homr's additional permission.
- homr model weights by the homr contributors, https://github.com/liebharc/homr, licensed under
  [CC BY-SA 4.0](app/src/main/assets/licenses/cc-by-sa-4.0.txt). The app contains a smaller version of the staff finder
  and the changes that turn the decoder into two parts. Both are licensed under CC BY-SA 4.0 too.
- FluidSynth and libsndfile: [LGPL-2.1](app/src/main/assets/licenses/lgpl-2.1.txt).
