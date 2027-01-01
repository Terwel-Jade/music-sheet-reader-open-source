# homr's models in this app

The app downloads homr's models from [its releases](https://github.com/liebharc/homr/releases/tag/onnx_checkpoints) and
changes two of them so that reading is faster. `tools/make_models.py` makes the changed files in `app/src/main/assets`.
homr's models are licensed under CC BY-SA 4.0, and so are the changed ones.

## Staff finder

`staff_finder_int8.onnx` is homr's `segnet_308`, stored with 8 bits per value instead of 32. It is a quarter of the size
and ships with the app, so the original is not downloaded. The range of values was measured on pages with music in the
public domain.

## Decoder

homr's decoder writes the notes of a staff symbol by symbol. At each step it copies what it knows about the image,
about 42 MB, and adds a repeated entry to it. The app splits the decoder in two:

- `decoder_start` prepares the image once for a staff.
- `decoder_step` writes one symbol and uses the prepared image as it is.

The first symbol is exactly the same as with homr. Later ones can differ slightly, because the repeated entries are gone.
Both parts consist almost completely of homr's own numbers, so the app ships only the differences
(`decoder_start.patch` and `decoder_step.patch`) and `Patch.kt` puts the parts together after the download.
