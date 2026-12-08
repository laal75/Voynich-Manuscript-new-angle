"""Trace grayscale glyph samples with the system Potrace library."""

import ctypes as C
from ctypes.util import find_library

from PIL import Image
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen


TRACE_SCALE = 4


# Public structs from https://potrace.sourceforge.net/potracelib.pdf.
class _Parameters(C.Structure):
    # Prefix of the library-owned parameter struct. The progress callback stays at its default.
    _fields_ = [("turdsize", C.c_int), ("turnpolicy", C.c_int),
                ("alphamax", C.c_double), ("opticurve", C.c_int),
                ("opttolerance", C.c_double)]


class _Bitmap(C.Structure):
    _fields_ = [("width", C.c_int), ("height", C.c_int), ("stride", C.c_int),
                ("words", C.POINTER(C.c_ulong))]


class _Point(C.Structure):
    _fields_ = [("x", C.c_double), ("y", C.c_double)]


class _Curve(C.Structure):
    _fields_ = [("count", C.c_int), ("tags", C.POINTER(C.c_int)),
                ("points", C.POINTER(_Point * 3))]


class _Path(C.Structure):
    pass


_Path._fields_ = [("area", C.c_int), ("sign", C.c_int), ("curve", _Curve),
                  ("next", C.POINTER(_Path))]


class _State(C.Structure):
    _fields_ = [("status", C.c_int), ("paths", C.POINTER(_Path))]


def load_potrace():
    library = find_library("potrace")
    if not library:
        raise RuntimeError("The smooth build requires the Potrace shared library (libpotrace0 on Debian/Ubuntu).")
    lib = C.CDLL(library)
    lib.potrace_param_default.restype = C.POINTER(_Parameters)
    lib.potrace_param_free.argtypes = [C.POINTER(_Parameters)]
    lib.potrace_param_free.restype = None
    lib.potrace_trace.argtypes = [C.POINTER(_Parameters), C.POINTER(_Bitmap)]
    lib.potrace_trace.restype = C.POINTER(_State)
    lib.potrace_state_free.argtypes = [C.POINTER(_State)]
    lib.potrace_state_free.restype = None
    return lib


def trace_image(lib, source, threshold):
    gray = source.convert("L")
    # Upsample grayscale before thresholding so the antialiased edge can guide the trace.
    gray = gray.resize((gray.width * TRACE_SCALE, gray.height * TRACE_SCALE), Image.Resampling.BICUBIC)
    width, height = gray.size
    bits = C.sizeof(C.c_ulong) * 8
    stride = (width + bits - 1) // bits
    words = (C.c_ulong * (stride * height))()
    for i, value in enumerate(gray.tobytes()):
        if value < threshold:
            y, x = divmod(i, width)
            words[y * stride + x // bits] |= 1 << (bits - 1 - x % bits)
    bitmap = _Bitmap(width, height, stride, words)

    params = lib.potrace_param_default()
    if not params:
        raise MemoryError("Could not allocate Potrace parameters")
    try:
        params.contents.turdsize = 6
        params.contents.opttolerance = 0.6
        state = lib.potrace_trace(params, C.byref(bitmap))
    finally:
        lib.potrace_param_free(params)

    if not state:
        raise MemoryError("Could not allocate Potrace state")
    pen = RecordingPen()
    try:
        if state.contents.status or not state.contents.paths:
            raise ValueError("Could not trace glyph outlines in image")
        current = state.contents.paths
        while current:
            curve = current.contents.curve
            endpoint = curve.points[curve.count - 1][2]
            pen.moveTo((endpoint.x, endpoint.y))
            for i in range(curve.count):
                points = [(point.x, point.y) for point in curve.points[i]]
                if curve.tags[i] == 1:  # POTRACE_CURVETO
                    pen.curveTo(*points)
                else:
                    pen.lineTo(points[1])
                    pen.lineTo(points[2])
            pen.closePath()
            current = current.contents.next
    finally:
        lib.potrace_state_free(state)
    return pen


def smooth_glyph(potrace, path, threshold, height, width, bearing, mirror=False):
    with Image.open(path) as source:
        outline = trace_image(potrace, source, threshold)
    bounds = BoundsPen(None)
    outline.replay(bounds)
    x_min, y_min, x_max, y_max = bounds.bounds
    scale_y = height / (y_max - y_min)
    scale_x = width / (x_max - x_min) if width else scale_y
    if mirror:
        transform = (-scale_x, 0, 0, -scale_y, bearing + scale_x * x_max, scale_y * y_max)
    else:
        transform = (scale_x, 0, 0, -scale_y, bearing - scale_x * x_min, scale_y * y_max)
    advance = round((x_max - x_min) * scale_x) + 2 * bearing
    return glyph_from_outline(outline, transform, advance, reverse_direction=mirror)


def glyph_from_outline(outline, transform, advance, reverse_direction=False):
    pen = TTGlyphPen(None)
    quadratic = Cu2QuPen(pen, max_err=1, reverse_direction=reverse_direction)
    outline.replay(TransformPen(quadratic, transform))
    glyph = pen.glyph()
    glyph.recalcBounds(None)
    return glyph, (advance, glyph.xMin)
