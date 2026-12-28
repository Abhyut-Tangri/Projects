"""Parse AI4Mars unmerged-label filenames.

Train:  NLB_449613294EDR_F0300938NCAM00354M1_12925_T0_SOL587_<labeler>.png
Test:   NLA_409036068EDR_F0051606NCAM00348M1_15041_T0_<labeler>.png   (test batch ids vary: 15040-15042)

`key` identifies the image (everything before the `_<batch>_T0` suffix).
`sequence_id` is the `F<site/drive><NCAM|CCAM|AUT_><seq>` segment: frames from the same
imaging sequence share it, which is what the split must keep together.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_PAT = re.compile(
    r"^(?P<key>(?P<cam>N[LR][AB])_(?P<sclk>\d+)EDR_(?P<seq>F\d+(?:NCAM|CCAM|AUT_)\d+)M\d)"
    r"_(?P<batch>\d+)_T0_(?:SOL(?P<sol>\d+)_)?(?P<labeler>[^/]+?)\.png$"
)
_IMG_PAT = re.compile(r"^(?P<key>(?P<cam>N[LR][AB])_(?P<sclk>\d+)EDR_(?P<seq>F\d+(?:NCAM|CCAM|AUT_)\d+)M\d)(?:\.\w+)?$")


@dataclass(frozen=True)
class ImageName:
    key: str
    sequence_id: str
    sclk: int
    sol: int | None = None
    labeler: str | None = None


def parse_mask_name(filename: str) -> ImageName:
    """Parse a per-labeler mask filename. Raises ValueError if it does not match."""
    base = filename.rsplit("/", 1)[-1]
    m = _PAT.match(base)
    if not m:
        raise ValueError(f"unparseable mask filename: {filename!r}")
    sol = m.group("sol")
    return ImageName(m.group("key"), m.group("seq"), int(m.group("sclk")),
                     int(sol) if sol else None, m.group("labeler"))


def parse_image_name(filename: str) -> ImageName:
    """Parse an image filename such as NLB_..._M1.JPG. Raises ValueError otherwise."""
    base = filename.rsplit("/", 1)[-1]
    m = _IMG_PAT.match(base)
    if not m:
        raise ValueError(f"unparseable image filename: {filename!r}")
    return ImageName(m.group("key"), m.group("seq"), int(m.group("sclk")))
