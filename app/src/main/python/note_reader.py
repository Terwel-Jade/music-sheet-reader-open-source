# SPDX-License-Identifier: AGPL-3.0-only
# Licensed under AGPL-3.0 with the additional permission of homr (https://github.com/liebharc/homr), see agpl-3.0.txt and
# homr-exception.md in src/main/assets/licenses.

"""Runs homr on one page image. Called from NoteReader.kt."""

import os
import sys
import types
import typing

import cv2
import numpy as np
import onnxruntime

# Type names that homr's annotations use. The desktop package has them, our build of OpenCV does not.
cv2.typing = types.SimpleNamespace(MatLike=typing.Any, Rect=typing.Any, RotatedRect=typing.Any)
sys.modules["cv2.typing"] = cv2.typing

import faster
import homr.main
from homr import number_recognition
from homr.main import NoStaffDetectedError, ProcessingConfig, process_image
from homr.music_xml_generator import XmlGeneratorArguments
from homr.segmentation import inference_segnet

faster.install()

# A smaller version of homr's model that comes with the app, see docs/models.md.
inference_segnet.segnet_path_onnx = "staff_finder_int8.onnx"


def _corners(system, to_input_image):
    """The outline of a system: the left end (x, top, bottom), then the right end."""
    first, last = system.staffs[0], system.staffs[-1]
    values = []
    for end in (0, -1):
        x, top = to_input_image((first.grid[end].x, min(first.grid[end].y)))
        _, bottom = to_input_image((last.grid[end].x, max(last.grid[end].y)))
        values += [x, top, bottom]
    return values


def _even_light(image):
    """Makes the paper white and the ink black everywhere, also where the page is in a shadow."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Without the ink, only the light on the paper is left.
    light = cv2.dilate(gray, np.ones((15, 15), np.uint8))
    light = cv2.GaussianBlur(light, (0, 0), max(gray.shape) / 80)
    paper = gray.astype(np.float32) / np.maximum(light, 1) * 255
    return np.clip((paper - 60) / (235 - 60) * 255, 0, 255).astype(np.uint8)


def _sharpen(image):
    return cv2.addWeighted(image, 1.8, cv2.GaussianBlur(image, (0, 0), 2), -0.8, 0)


# homr reads the same image the same way each time, so every new reading of a page prepares it differently.
_PREPARATIONS = (None, _even_light, _sharpen)


def read_page(image_path, model_dir, layout_path, reading):
    """Writes the MusicXML next to the image and the outlines of the systems to layout_path.

    A page without music gets an empty layout and no MusicXML. reading counts how often the page was read before.
    """
    prepare = _PREPARATIONS[reading % len(_PREPARATIONS)]
    if prepare:
        cv2.imwrite(image_path, prepare(cv2.imread(image_path)))

    onnxruntime.set_model_dir(model_dir)
    # homr skips reading numbers when this file is missing.
    number_recognition.model_path = os.path.join(model_dir, os.path.basename(number_recognition.model_path))

    config = ProcessingConfig(
        enable_debug=False,
        enable_cache=False,
        write_staff_positions=False,
        read_staff_positions=False,
        selected_staff=-1,
        transformer_use_gpu=False,
        segnet_use_gpu=False,
        coreml_encoder=False,
        title_detection=False,
    )
    systems = []

    # homr knows where the systems are but does not write it down, so look at what it passes on.
    def parse_and_remember(debug, staffs, image, **options):
        systems.extend(_corners(staff, options["page_to_input_image"]) for staff in staffs)
        return parse_staffs(debug, staffs, image, **options)

    parse_staffs = homr.main.parse_staffs
    homr.main.parse_staffs = parse_and_remember
    try:
        process_image(image_path, config, XmlGeneratorArguments(False, None, None))
    except NoStaffDetectedError:
        systems.clear()
    finally:
        homr.main.parse_staffs = parse_staffs

    with open(layout_path, "w") as file:
        for system in systems:
            print(*(round(value, 1) for value in system), file=file)
