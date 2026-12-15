"""Enter bounds into the GUI's bounds table from ``AppTest`` tests.

The GUI takes its bounds from a table editor only. These helpers replace the
table's rows through the editor's edit state, as typing or pasting rows in
the browser does, so tests can write continuous bounds compactly as text:
one dimension per line, ``lower, upper`` or ``name, lower, upper``.
"""

from typing import Any

from streamlit.testing.v1 import AppTest

from optiseed import api
from optiseed.gui import state

SPACE_PREFIX = "space"


def table_key(app: AppTest) -> str:
    """Return the session-state key of the visible bounds table editor."""
    return f"{SPACE_PREFIX}:table:{app.session_state[f'{SPACE_PREFIX}:version']}"


def bounds_rows(text: str) -> list[dict[str, Any]]:
    """Return the table rows of continuous bounds written as text.

    Lines with two values have no name. Values are kept as floats, also when
    they make an invalid space, so tests can enter invalid bounds.
    """
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        name = parts[0] if len(parts) == 3 else None
        lower, upper = (float(part) for part in parts[-2:])
        rows.append(
            {"name": name, "kind": "continuous", "lower": lower, "upper": upper}
        )
    return rows


def set_bounds(app: AppTest, text: str) -> None:
    """Replace every row of the bounds table with the bounds of ``text``.

    The edit applies on the next ``app.run()``.
    """
    n_rows = len(app.session_state[f"{SPACE_PREFIX}:rows"]["name"])
    app.session_state[table_key(app)] = {
        "edited_rows": {},
        "added_rows": bounds_rows(text),
        "deleted_rows": list(range(n_rows)),
    }


def table_space(app: AppTest) -> api.Space:
    """Return the space that the bounds table shows, with its pending edits."""
    rows = state.fold_table_edits(
        app.session_state[f"{SPACE_PREFIX}:rows"],
        app.session_state[table_key(app)]
        if table_key(app) in app.session_state
        else None,
    )
    return state.parse_bounds_rows(rows)


def text_space(text: str) -> api.Space:
    """Return the space of continuous bounds written as for :func:`set_bounds`."""
    rows = bounds_rows(text)
    return state.parse_bounds_rows(
        {
            column: [row.get(column) for row in rows]
            for column in ("name", "kind", "lower", "upper")
        }
    )


def space_section(app: AppTest) -> Any:
    """Return the collapsible search-space section above the tabs.

    It holds the bounds table, its messages and the fill, load and save
    expander; it is the first expander of the main area.
    """
    section = app.main.expander[0]
    assert section.label.startswith(("Search space", "探索空間"))
    return section


def tab_downloads(app: AppTest) -> list[Any]:
    """Return the download buttons of the main area other than the space's."""
    return [
        button
        for button in app.main.get("download_button")
        if button.key != f"{SPACE_PREFIX}:download"
    ]
