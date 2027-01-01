# FluidSynth in the app

`libfluidsynth.so` is a separate shared library in the app. It is built from unchanged sources with Android NDK r28c for
`arm64-v8a`, `android-29`, with `-Dosal=cpp11` and all audio drivers off. These libraries are linked into it:

| Library | Version | License | Source |
| --- | --- | --- | --- |
| FluidSynth | 2.6.4 | LGPL-2.1 | https://github.com/FluidSynth/fluidsynth |
| libsndfile | 1.2.2 | LGPL-2.1 | https://github.com/libsndfile/libsndfile |
| libogg | 1.3.6 | BSD | https://github.com/xiph/ogg |
| libvorbis | 1.3.7 | BSD | https://github.com/xiph/vorbis |
| FLAC | 1.5.0 | BSD | https://github.com/xiph/flac |
| Opus | 1.6.1 | BSD | https://github.com/xiph/opus |

The unchanged sources of FluidSynth and libsndfile are also in `lgpl-sources/`. The library is a file of its own in the APK
(`lib/arm64-v8a/libfluidsynth.so`), so a changed version can take its place. The APK then has to be signed again.
