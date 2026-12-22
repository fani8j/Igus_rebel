"""Shelf eligibility of a carton (pure python, no dependencies).

The shelf levels of the medicine cabinet have clear heights of 230-310 mm, so a carton stands on a shelf only
when its spine length (box frame X = height) fits.  Long catheter cartons (850-1050 mm) cannot.
`shelf_eligible` / `shelf_exclude_reason` are written into catalog_boxes.yaml by build_catalog.py /
catalog_extra.py from this one rule; build_usd.py (--scene-grid scene), build_shelf.py, verify_shelf.py and
make_viewer.py read the field (and fall back to this rule when it is absent, e.g. boxes.yaml).
"""

SHELF_MAX_HEIGHT_MM = 310.0       # largest shelf clear height in the cabinet; anything taller is "not for shelf"


def shelf_rule(height_mm, max_mm=SHELF_MAX_HEIGHT_MM):
    """(eligible, reason) from the carton height (spine length, mm)."""
    h = float(height_mm)
    if h > max_mm:
        return False, "height %g mm > %g mm: taller than any shelf level (clear heights 230-310 mm)" % (h, max_mm)
    return True, ""


def shelf_eligible(spec):
    """Eligibility of a box spec (catalog_boxes.yaml / boxes.yaml entry): the stored field wins, else the rule."""
    if "shelf_eligible" in spec:
        return bool(spec["shelf_eligible"])
    return shelf_rule(spec["dims_mm"]["height"])[0]
