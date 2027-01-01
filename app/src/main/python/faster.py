# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under AGPL-3.0 with the additional permission of homr (https://github.com/liebharc/homr), see agpl-3.0.txt and
# homr-exception.md in src/main/assets/licenses.
# This file contains changed parts of homr 1.0.0, made in 2026.

"""Makes homr faster on a phone without changing what it reads. Call install() once, before homr runs.

homr is used as it is published, so this replaces some of its functions when the app starts:
- the staffs are read at the same time instead of one after another,
- the loop that writes one symbol after another runs in Kotlin (HomrDecoder.decode), without going through Python,
- the search for the triangle around a point looks at all triangles at once,
- what surrounds the sheet on a photo is removed without looking at the colors of the sheet itself.
"""

import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from homr import autocrop, main, staff_dewarping, staff_parsing, staff_parsing_tromr
from homr.transformer import decoder_inference, encoder_inference
from homr.transformer.staff2score import Staff2Score
from homr.transformer.vocabulary import EncodedSymbol

# The fast cores of current phones.
READERS = 4

_parse_staffs = staff_parsing.parse_staffs
_parse_staff_image = staff_parsing.parse_staff_image
_lock = threading.Lock()


def install():
    main.parse_staffs = _parse_staffs_together
    encoder_inference.Encoder.generate = _encode
    decoder_inference.ScoreDecoder.generate = _decode
    staff_dewarping.DelaunayTriangulation.find_simplex = _find_simplex
    autocrop._remove_surroundings = _remove_surroundings


def _parse_staffs_together(debug, staffs, image, config, **options):
    if staff_parsing_tromr.inference is None:
        staff_parsing_tromr.inference = Staff2Score(config)

    # A first pass only collects what there is to read, and a last one puts the results in place.
    jobs = []

    def collect(*job):
        jobs.append(job)
        return []

    with _lock:
        try:
            staff_parsing.parse_staff_image = collect
            try:
                _parse_staffs(debug, staffs, image, config, **options)
            except Exception:  # homr does not expect a page where every staff is empty
                pass
            with ThreadPoolExecutor(READERS) as pool:
                results = deque(pool.map(lambda job: _parse_staff_image(*job), jobs))
            staff_parsing.parse_staff_image = lambda *job: results.popleft()
            return _parse_staffs(debug, staffs, image, config, **options)
        finally:
            staff_parsing.parse_staff_image = _parse_staff_image


def _encode(self, x):
    return self.encoder.run(["output"], {"input": x.astype(np.float32)})[0]


def _decode(self, start_tokens, nonote_tokens, context, **options):
    steps, attention = self.net.decode(context, self.max_seq_len, self.eos_token)
    vocabularies = (
        self.inv_rhythm_vocab,
        self.inv_pitch_vocab,
        self.inv_lift_vocab,
        self.inv_position_vocab,
        self.inv_articulation_vocab,
        self.inv_slur_vocab,
    )
    symbols = []
    for tokens, coordinates in zip(steps, attention, strict=True):
        rhythm, pitch, lift, position, articulation, slur = (
            decoder_inference.detokenize([token], vocabulary)[0]
            for token, vocabulary in zip(tokens, vocabularies, strict=True)
        )
        symbols.append(
            EncodedSymbol(
                rhythm=rhythm,
                pitch=pitch,
                lift=lift,
                articulation=articulation,
                slur=slur,
                position=position,
                coordinates=coordinates,
            )
        )
    return symbols


def _find_simplex(self, points):
    points = np.atleast_2d(points)
    result = np.full(len(points), -1, dtype=np.int32)
    if self.simplices is None or len(self.simplices) == 0:
        return result
    corners = self.points[self.simplices]
    x0, y0, x1, y1, x2, y2 = (corners[:, i, j] for i in range(3) for j in range(2))
    denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    usable = np.abs(denominator) >= 1e-10
    denominator = np.where(usable, denominator, 1)
    for i, (x, y) in enumerate(points):
        a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / denominator
        b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / denominator
        c = 1 - a - b
        inside = usable & (a >= -1e-10) & (b >= -1e-10) & (c >= -1e-10)
        first = int(inside.argmax())
        if inside[first]:
            result[i] = first
    return result


def _remove_surroundings(crop, sheet, paper):
    """The same steps as in homr, for the pixels beside the sheet only."""
    beside_sheet = np.ones(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(beside_sheet, [cv2.convexHull(sheet)], 0)
    beside = beside_sheet > 0
    paper_color = np.median(paper, axis=0)
    paper_chromaticity = np.median(autocrop._chromaticity(paper), axis=0)
    smooth = cv2.blur(crop, (7, 7))[beside]
    difference = np.abs(autocrop._chromaticity(smooth) - paper_chromaticity).sum(axis=-1)
    bright = smooth.mean(axis=-1) > 0.25 * paper_color.mean()
    background = np.zeros_like(beside_sheet)
    background[beside] = bright & (difference > autocrop.max_chromaticity_difference)
    background = cv2.dilate(background, np.ones((5, 5), np.uint8))
    result = crop.copy()
    result[(background & beside_sheet) > 0] = paper_color.astype(np.uint8)
    return result
