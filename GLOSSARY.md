# ftw-cli

The library-first geospatial field-boundary toolkit: imagery selection, model inference, and polygonization, used from the `ftw` CLI or imported into any Python project (the v2 inference API is one such importer).

## Language

**Scene**:
A single satellite capture of an area at one point in time, contributing four RGBN bands.
_Avoid_: window (when meaning one capture), image

**Window**:
One of the two time slots in a PRUE input stack — season start (early) and season end (late) — each filled by one scene. PRUE requires two windows (8 bands); window order is interchangeable.
_Avoid_: scene (when meaning the time slot)

**Roster**:
The set of models the library hosts: PRUE b3/b5/b7 only. FTW v2 is excluded for license reasons.
_Avoid_: registry (when meaning the hosted set; the registry is the code that lists it)

**Stack**:
The combined imagery product for an area: one set of RGBN bands per window. PRUE's stack holds two windows, 8 bands.
_Avoid_: image (when meaning the combined product), scene (a stack holds one scene per window)
