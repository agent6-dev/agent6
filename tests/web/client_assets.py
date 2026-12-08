# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Eric Lesiuta
"""Select the delivered client subjects a DOM fixture exercises."""

from __future__ import annotations

from agent6.ui.web import page


def script(*subjects: str) -> str:
    """Return the named subjects and the copy helpers, in the page's inline script order."""
    names = {"client_icons.js", "client_copy.js", *(f"client_{subject}.js" for subject in subjects)}
    assert names.issubset(page._CLIENT_FILES), names.difference(page._CLIENT_FILES)
    return "".join(page.client_script(name) for name in page._CLIENT_FILES if name in names)
