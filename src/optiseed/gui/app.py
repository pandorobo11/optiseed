"""Streamlit page of the optiseed GUI (run by ``optiseed-gui``).

This module only places widgets and displays results; widget values are
converted and validated by :mod:`optiseed.gui.state`, and all library work
goes through :mod:`optiseed.api`. It is excluded from coverage measurement and
exercised by ``streamlit.testing.v1.AppTest`` in the test suite.

Importing the module only defines :func:`render`; Streamlit runs the page as
``__main__``, which calls it. Streamlit is imported inside the functions, so
importing this module works without the ``gui`` extra.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from optiseed import api
from optiseed.gui import augmentation, charts, comparison, documentation, state

# Session-state key of the most recently generated design. (A bare string
# below an assignment would be rendered by Streamlit's "magic" commands.)
DESIGN_KEY = "design"

# Session-state key of the design and quality report shown by the Generate
# tab, so the report is not recomputed on every rerun.
DESIGN_REPORT_KEY = "design_report"

# Session-state keys of the last comparison, of the request it was computed
# from, and of the comparison cache.
COMPARISON_KEY = "comparison"
COMPARISON_REQUEST_KEY = "comparison_request"
COMPARISON_CACHE_KEY = "comparison_cache"

# Session-state keys of the last augmentation result and of the request it
# was computed from.
AUGMENT_RESULT_KEY = "augment_result"
AUGMENT_REQUEST_KEY = "augment_request"

# Session-state keys of the existing-points input of the Augment tab: the base
# rows of the points table and its version (a new version discards the
# editor's edits), the column labels the editor was last rendered with, an
# upload waiting to be read with the current space, an uploaded design whose
# space differs from the sidebar space, and the messages to show next.
POINTS_ROWS_KEY = "augment:rows"
POINTS_VERSION_KEY = "augment:version"
POINTS_LABELS_KEY = "augment:labels"
POINTS_UPLOAD_KEY = "augment:upload"
POINTS_PENDING_KEY = "augment:pending"
POINTS_MISMATCH_KEY = "augment:mismatch"
POINTS_MESSAGE_KEY = "augment:message"

# Key prefix of the sidebar space input.
SPACE_PREFIX = "space"

# Key prefixes of the config widgets of each tab.
GENERATE_CONFIG_PREFIX = "config"
COMPARE_CONFIG_PREFIX = "compare:config"
AUGMENT_CONFIG_PREFIX = "augment:config"

# Key prefix of the result charts of the Augment tab.
AUGMENT_PLOT_PREFIX = "augment:"

# Input widgets of the tabs: their values are kept while the manual replaces
# the tabs. Buttons, downloads, file uploaders and table editors must not use
# these keys (Streamlit does not allow setting their values).
TAB_INPUT_KEYS = (
    "method",
    "plot_coordinates",
    "plot_dimensions",
    "augment:method",
    "augment:n_new",
    f"{AUGMENT_PLOT_PREFIX}plot_coordinates",
    f"{AUGMENT_PLOT_PREFIX}plot_dimensions",
)
TAB_INPUT_PREFIXES = (
    f"{GENERATE_CONFIG_PREFIX}:",
    "compare:",
    f"{AUGMENT_CONFIG_PREFIX}:",
)


@dataclass(frozen=True)
class SharedInputs:
    """Sidebar inputs shared by every tab."""

    n_samples: int
    bounds: state.BoundsInput
    seed_text: str


def render() -> None:
    """Render the page: shared inputs in the sidebar and one tab per workflow.

    With **Show documentation** on, the manual is shown instead of the tabs.
    """
    import streamlit as st

    st.set_page_config(page_title="optiseed", layout="wide")
    st.title("optiseed")
    st.caption("Space-filling initial designs for optimization algorithms.")

    with st.sidebar:
        show_documentation = st.toggle("Show documentation", key="show_docs")
        documentation.render_home_link()
        st.header("Design space")
        n_samples = st.number_input(
            "Number of points",
            min_value=1,
            value=state.DEFAULT_N_SAMPLES,
            step=1,
            key="n_samples",
        )
        bounds = space_input(SPACE_PREFIX)
        seed_text = st.text_input(
            "Seed",
            value="",
            help="Decimal integer 0 <= seed < 2**63. Leave blank for a fresh seed.",
            key="seed",
        )
    inputs = SharedInputs(int(n_samples), bounds, seed_text)

    if show_documentation:
        _keep_tab_inputs()
        _fold_point_edits()
        documentation.render_documentation()
        return

    tabs = st.tabs([label for label, _ in TABS])
    for tab, (_, render_tab) in zip(tabs, TABS, strict=True):
        with tab:
            render_tab(inputs)


def _keep_tab_inputs() -> None:
    """Keep the values of the tab inputs while the tabs are not rendered.

    Streamlit drops the state of widgets that are not rendered; re-assigning
    a value stores it as ordinary session state, which the widget picks up
    when it is rendered again.
    """
    import streamlit as st

    for key in list(st.session_state.keys()):
        if isinstance(key, str) and (
            key in TAB_INPUT_KEYS or key.startswith(TAB_INPUT_PREFIXES)
        ):
            st.session_state[key] = st.session_state[key]


def _generate_tab(inputs: SharedInputs) -> None:
    import streamlit as st

    method = st.selectbox("Method", api.list_methods(), key="method")
    documentation.render_method_link(method)
    with st.expander("Config", expanded=True):
        config_values = _config_widgets(method, GENERATE_CONFIG_PREFIX)
    generate = st.button("Generate", type="primary", key="generate")

    if generate:
        try:
            request = state.build_request(
                n_samples=inputs.n_samples,
                space=inputs.bounds.to_space(),
                method=method,
                config_values=config_values,
                seed_text=inputs.seed_text,
            )
            with st.spinner("Generating..."):
                st.session_state[DESIGN_KEY] = request.run()
        except ValueError as error:
            # Do not leave the previous design (and its downloads) next to
            # the error, as if it belonged to the inputs that failed.
            st.session_state.pop(DESIGN_KEY, None)
            st.error(str(error))

    design = st.session_state.get(DESIGN_KEY)
    if isinstance(design, api.Design):
        _show_design(design)
    else:
        st.info("Set the inputs and press Generate.")


def _compare_tab(inputs: SharedInputs) -> None:
    import streamlit as st

    st.caption(
        "Sample every selected method with the number of points, space and "
        "seed of the sidebar, and compare their quality metrics."
    )
    methods = st.multiselect(
        "Methods",
        api.list_methods(),
        default=api.list_methods(),
        key="compare:methods",
    )
    config_values: dict[str, dict[str, object]] = {}
    for method in methods:
        with st.expander(f"Config: {method}"):
            config_values[method] = _config_widgets(method, COMPARE_CONFIG_PREFIX)
    compare = st.button("Compare", type="primary", key="compare_run")

    current: comparison.ComparisonRequest | None = None
    input_error = ""
    try:
        current = comparison.build_comparison(
            n_samples=inputs.n_samples,
            space=inputs.bounds.to_space(),
            methods=methods,
            config_values=config_values,
            seed_text=inputs.seed_text,
        )
    except ValueError as error:
        input_error = str(error)

    if compare:
        # A failed Compare must not leave the previous results on show.
        st.session_state.pop(COMPARISON_KEY, None)
        st.session_state.pop(COMPARISON_REQUEST_KEY, None)
        progress = None
        try:
            if current is None:
                raise ValueError(input_error)
            request = current
            cache = st.session_state.setdefault(COMPARISON_CACHE_KEY, {})
            progress = st.progress(0.0)
            count = len(request.configs)

            def on_method(position: int, method: api.Method) -> None:
                progress.progress(
                    position / count,
                    text=f"Sampling with {method} ({position + 1} of {count})...",
                )

            with st.spinner("Comparing methods..."):
                computed = comparison.run_comparison(
                    request, cache, on_method=on_method
                )
            st.session_state[COMPARISON_KEY] = computed
            st.session_state[COMPARISON_REQUEST_KEY] = request
        except ValueError as error:
            st.error(str(error))
        finally:
            if progress is not None:
                progress.empty()

    result = st.session_state.get(COMPARISON_KEY)
    stored = st.session_state.get(COMPARISON_REQUEST_KEY)
    if not isinstance(result, comparison.Comparison):
        st.caption("Choose the methods and press Compare.")
    elif isinstance(stored, comparison.ComparisonRequest) and comparison.is_current(
        stored, current
    ):
        _show_comparison(result)
    else:
        st.info(
            "Inputs changed — press Compare to compare the methods with the "
            "current inputs."
        )


def _augment_tab(inputs: SharedInputs) -> None:
    import streamlit as st

    st.caption(
        "Add space-filling points to points you already have, in the space "
        "and with the seed of the sidebar (its number of points is not used "
        "here). The existing points are kept unchanged."
    )
    space: api.Space | None = None
    try:
        space = inputs.bounds.to_space()
    except ValueError:
        # The sidebar shows the bounds error.
        pass

    st.markdown("**Existing points**")
    existing, points_error = _existing_points_input(space)
    n_new = st.number_input(
        "Number of new points",
        min_value=1,
        value=state.DEFAULT_N_SAMPLES,
        step=1,
        key="augment:n_new",
    )
    method = st.selectbox(
        "Method",
        api.list_augment_methods(),
        key="augment:method",
        help=(
            "Sobol' and Latin hypercube designs keep their structure only as a "
            "whole, so they cannot be augmented around arbitrary points."
        ),
    )
    documentation.render_method_link(method, key="docs:augment:method")
    with st.expander("Config", expanded=True):
        config_values = _config_widgets(method, AUGMENT_CONFIG_PREFIX)
    run = st.button("Augment", type="primary", key="augment_run")

    current: augmentation.AugmentRequest | None = None
    input_error = points_error
    # With valid bounds, the points input has already shown its error.
    shown_error = points_error if space is not None else ""
    if space is None:
        input_error = "expected valid bounds in the sidebar; fix the bounds first"
    elif existing is not None:
        try:
            current = augmentation.build_augment_request(
                existing=existing,
                n_new=int(n_new),
                space=space,
                method=method,
                config_values=config_values,
                seed_text=inputs.seed_text,
            )
        except ValueError as error:
            input_error = str(error)

    if run:
        # A failed Augment must not leave the previous result on show.
        st.session_state.pop(AUGMENT_RESULT_KEY, None)
        st.session_state.pop(AUGMENT_REQUEST_KEY, None)
        try:
            if current is None:
                raise ValueError(input_error)
            with st.spinner("Adding points..."):
                st.session_state[AUGMENT_RESULT_KEY] = augmentation.run_augment(current)
            st.session_state[AUGMENT_REQUEST_KEY] = current
        except ValueError as error:
            if str(error) != shown_error:
                st.error(str(error))

    result = st.session_state.get(AUGMENT_RESULT_KEY)
    stored = st.session_state.get(AUGMENT_REQUEST_KEY)
    if not isinstance(result, augmentation.AugmentResult):
        st.caption("Enter the existing points and press Augment.")
    elif isinstance(stored, augmentation.AugmentRequest) and augmentation.is_current(
        stored, current
    ):
        _show_augmented(result)
    else:
        st.info("Inputs changed — press Augment to add points with the current inputs.")


# Tabs of the main area: label and render function, in display order.
TABS: tuple[tuple[str, Callable[[SharedInputs], None]], ...] = (
    ("Generate", _generate_tab),
    ("Compare methods", _compare_tab),
    ("Augment", _augment_tab),
)


def _existing_points_input(
    space: api.Space | None,
) -> tuple[npt.NDArray[np.float64] | None, str]:
    """Render the existing-points input and return the points or an error.

    Returns the parsed points (an array, possibly without rows) and an empty
    string, or ``None`` and the error that prevents reading them.
    """
    import streamlit as st

    uploaded = st.file_uploader(
        "Load points CSV or design JSON",
        type=["csv", "json"],
        help=(
            "A points CSV whose header row equals the dimension names of the "
            "sidebar space (as written by optiseed), or a design JSON saved by "
            "optiseed with the same space as the sidebar. Loading replaces the "
            "table below."
        ),
        key=POINTS_UPLOAD_KEY,
        on_change=_on_points_upload,
    )
    if uploaded is None:
        # The uploader comes back empty after it was not rendered (for
        # example while the manual is shown); a file it no longer shows must
        # not be loaded later.
        _drop_unseen_upload()
    if space is None:
        _fold_point_edits()
        _show_points_message()
        pending = st.session_state.get(POINTS_PENDING_KEY)
        if isinstance(pending, tuple):
            # The upload is read with the space once the bounds are valid.
            st.info(
                f"Fix the bounds in the sidebar to read {pending[0]} and enter "
                "existing points."
            )
        else:
            st.info("Fix the bounds in the sidebar to enter existing points.")
        return None, "expected valid bounds in the sidebar; fix the bounds first"

    _read_pending_upload(space)
    _resolve_space_mismatch(space)

    rows = st.session_state.get(POINTS_ROWS_KEY)
    if not isinstance(rows, dict):
        rows = augmentation.point_rows([], space.n_dim)
        st.session_state[POINTS_ROWS_KEY] = rows
    st.session_state.setdefault(POINTS_VERSION_KEY, 0)
    labels = tuple(space.names)
    if len(rows) != space.n_dim or st.session_state.get(POINTS_LABELS_KEY) != labels:
        # Streamlit resets a table editor whose column labels change, so its
        # edits are folded into the base rows first.
        _fold_point_edits(labels)
        rows = st.session_state[POINTS_ROWS_KEY]
        if augmentation.rows_are_empty(rows):
            # Nothing entered yet: follow the new number of dimensions.
            rows = augmentation.point_rows([], space.n_dim)
            _store_points(rows)
    # After folding, so that problems found while folding show at once.
    _show_points_message()
    if len(rows) != space.n_dim:
        message = (
            f"The existing points have {len(rows)} column(s), but the space in the "
            f"sidebar has {space.n_dim} dimension(s). Restore the space, or clear "
            "the points."
        )
        st.warning(message)
        st.button(
            "Clear existing points",
            on_click=_clear_points,
            args=(space.n_dim,),
            key="augment:clear",
        )
        return None, message

    columns = augmentation.point_columns(space.n_dim)
    st.session_state[POINTS_LABELS_KEY] = labels
    value = st.data_editor(
        rows,
        key=_points_table_key(st.session_state[POINTS_VERSION_KEY]),
        num_rows="dynamic",
        hide_index=True,
        column_order=columns,
        column_config={
            column: st.column_config.NumberColumn(name, format="%g")
            for column, name in zip(columns, space.names, strict=True)
        },
    )
    controls = st.columns([3, 1])
    controls[1].button(
        "Clear",
        on_click=_clear_points,
        args=(space.n_dim,),
        key="augment:clear",
    )
    try:
        points = augmentation.parse_point_rows(state.table_rows(value), space.names)
    except ValueError as error:
        st.error(str(error))
        return None, str(error)
    controls[0].caption(f"{points.shape[0]} existing point(s).")
    return points, ""


def _points_table_key(version: int) -> str:
    # A new key discards the editor's edits, so the new base rows show.
    return f"augment:table:{version}"


def _store_points(rows: dict[str, list[object]]) -> None:
    import streamlit as st

    st.session_state[POINTS_ROWS_KEY] = rows
    st.session_state[POINTS_VERSION_KEY] = (
        st.session_state.get(POINTS_VERSION_KEY, 0) + 1
    )


def _fold_point_edits(labels: tuple[str, ...] | None = None) -> None:
    """Keep the edits of the points table while its editor is not rendered.

    Streamlit drops the editor's state, which holds its edits relative to its
    base rows, once the editor is not rendered; the edits are folded into new
    base rows instead. Problems are reported with ``labels`` as the column
    names, by default the labels the editor was last rendered with.
    """
    import streamlit as st

    rows = st.session_state.get(POINTS_ROWS_KEY)
    version = st.session_state.get(POINTS_VERSION_KEY, 0)
    edits = st.session_state.get(_points_table_key(version))
    if not isinstance(rows, dict) or not edits:
        return
    try:
        folded = state.apply_column_edits(rows, edits, list(rows))
    except ValueError as error:
        _add_points_message("error", str(error))
        return
    # The editor's columns stay numeric and fractional (see editor_cells).
    if labels is None:
        labels = st.session_state.get(POINTS_LABELS_KEY)
    names = labels if isinstance(labels, tuple) and len(labels) == len(rows) else ()
    cells, problems = augmentation.editor_cells(folded, names)
    for problem in problems:
        _add_points_message("error", problem)
    _store_points(cells)


def _clear_points(n_dim: int) -> None:
    # A design still selected in the uploader keeps waiting for its space.
    _store_points(augmentation.point_rows([], n_dim))


def _on_points_upload() -> None:
    """Keep a new upload until the page has read the current space.

    Removing the upload drops it, and the design waiting for a matching
    space, but keeps the points already in the table.
    """
    import streamlit as st

    uploaded = st.session_state.get(POINTS_UPLOAD_KEY)
    if uploaded is None:
        st.session_state.pop(POINTS_PENDING_KEY, None)
        st.session_state.pop(POINTS_MISMATCH_KEY, None)
        return
    st.session_state[POINTS_PENDING_KEY] = (uploaded.name, uploaded.getvalue())
    st.session_state.pop(POINTS_MISMATCH_KEY, None)


def _drop_unseen_upload() -> None:
    """Drop an upload that the (empty) uploader no longer shows."""
    import streamlit as st

    pending = st.session_state.pop(POINTS_PENDING_KEY, None)
    mismatch = st.session_state.pop(POINTS_MISMATCH_KEY, None)
    for dropped in (pending, mismatch):
        if isinstance(dropped, tuple):
            _add_points_message(
                "info",
                f"{dropped[0]} was not loaded and is no longer selected; upload "
                "it again to load its points.",
            )


def _read_pending_upload(space: api.Space) -> None:
    import streamlit as st

    pending = st.session_state.pop(POINTS_PENDING_KEY, None)
    if not isinstance(pending, tuple):
        return
    name, data = pending
    try:
        points = augmentation.read_points_file(name, data, space)
    except augmentation.SpaceMismatchError:
        st.session_state[POINTS_MISMATCH_KEY] = (name, data)
        return
    except ValueError as error:
        _add_points_message("error", str(error))
        return
    _load_points(name, points, space.n_dim)


def _load_points(name: str, points: npt.NDArray[np.float64], n_dim: int) -> None:
    _store_points(augmentation.point_rows(points, n_dim))
    _add_points_message("success", f"Loaded {points.shape[0]} point(s) from {name}.")


def _resolve_space_mismatch(space: api.Space) -> None:
    """Show an uploaded design whose space differs from the sidebar space.

    Once the sidebar space equals the design's space (by the button below or
    by editing the bounds), the design's points are loaded.
    """
    import streamlit as st

    mismatch = st.session_state.get(POINTS_MISMATCH_KEY)
    if not isinstance(mismatch, tuple):
        return
    name, data = mismatch
    try:
        points = augmentation.read_points_file(name, data, space)
    except augmentation.SpaceMismatchError as error:
        st.error(str(error))
        st.button(
            f"Load the space of {name} into the sidebar",
            on_click=_load_design_space,
            args=(name, data),
            key="augment:load_space",
        )
        return
    except ValueError as error:
        st.session_state.pop(POINTS_MISMATCH_KEY, None)
        _add_points_message("error", str(error))
        return
    st.session_state.pop(POINTS_MISMATCH_KEY, None)
    _load_points(name, points, space.n_dim)


def _load_design_space(name: str, data: bytes) -> None:
    import streamlit as st

    keys = _SpaceKeys(SPACE_PREFIX)
    try:
        space = state.space_from_file(name, data)
    except ValueError as error:
        _add_points_message("error", str(error))
        st.session_state.pop(POINTS_MISMATCH_KEY, None)
        return
    _set_table(keys, state.space_rows(space))
    st.session_state[keys.message] = (
        "success",
        f"Loaded {space.n_dim} dimension(s) from {name}.",
    )


def _add_points_message(kind: str, text: str) -> None:
    """Queue a message (``"error"``, ``"info"`` or ``"success"``) for the input."""
    import streamlit as st

    messages = st.session_state.get(POINTS_MESSAGE_KEY)
    if not isinstance(messages, list):
        messages = []
    st.session_state[POINTS_MESSAGE_KEY] = [*messages, (kind, text)]


def _show_points_message() -> None:
    import streamlit as st

    messages = st.session_state.pop(POINTS_MESSAGE_KEY, None)
    for kind, text in messages if isinstance(messages, list) else []:
        if kind == "error":
            st.error(text)
        elif kind == "info":
            st.info(text)
        else:
            st.success(text)


def space_input(prefix: str) -> state.BoundsInput:
    """Render the bounds input and return its value in the selected mode.

    The table editor is the default; the text area accepts the format of
    :func:`optiseed.gui.state.parse_space`. Below them, a quick fill resets
    the table to equal bounds, and a file uploader loads the space of a space
    or design JSON file into the table. All session-state keys start with
    ``prefix``, so several pages can share or separate their spaces.

    Parameters
    ----------
    prefix : str
        Session-state key prefix of the widgets.

    Returns
    -------
    optiseed.gui.state.BoundsInput
        The entered bounds; parse them with ``to_space()``.
    """
    import streamlit as st

    keys = _SpaceKeys(prefix)
    st.session_state.setdefault(
        keys.rows,
        state.editor_rows(
            state.space_rows(state.parse_space(state.DEFAULT_BOUNDS_TEXT))
        ),
    )
    st.session_state.setdefault(keys.version, 0)
    st.session_state.setdefault(keys.mode, state.BOUNDS_MODES[0])
    # Re-assigning keeps a widget value in session state while the widget is
    # hidden (Streamlit drops the state of widgets that are not rendered).
    st.session_state[keys.text] = st.session_state.get(
        keys.text, state.DEFAULT_BOUNDS_TEXT
    )

    mode = st.segmented_control(
        "Bounds",
        state.BOUNDS_MODES,
        required=True,
        key=keys.mode,
        on_change=_on_mode_change,
        args=(keys,),
        help="Edit the bounds as a table, or as text to paste many dimensions.",
    )
    if mode == "Text":
        text = st.text_area(
            "Bounds text",
            help=(
                "One dimension per line: 'lower, upper' or 'name, lower, upper'. "
                "Give a name on every line or on none."
            ),
            key=keys.text,
            label_visibility="collapsed",
        )
        bounds = state.BoundsInput("Text", text=text)
    else:
        value = st.data_editor(
            st.session_state[keys.rows],
            key=keys.table(st.session_state[keys.version]),
            num_rows="dynamic",
            hide_index=True,
            column_order=state.BOUNDS_COLUMNS,
            column_config={
                "name": st.column_config.TextColumn(
                    "name", help="Optional; give a name on every row or on none."
                ),
                "lower": st.column_config.NumberColumn("lower", format="%g"),
                "upper": st.column_config.NumberColumn("upper", format="%g"),
            },
        )
        try:
            rows = state.table_rows(value)
        except ValueError as error:
            st.error(str(error))
            rows = {}
        bounds = state.BoundsInput("Table", rows=rows)

    with st.expander("Fill or load the table"):
        st.number_input("Dimensions", min_value=1, value=2, step=1, key=keys.fill_n_dim)
        columns = st.columns(2)
        columns[0].number_input("Lower", value=0.0, format="%g", key=keys.fill_lower)
        columns[1].number_input("Upper", value=1.0, format="%g", key=keys.fill_upper)
        st.button("Fill table", on_click=_fill_table, args=(keys,), key=keys.fill)
        st.file_uploader(
            "Load space or design JSON",
            type=["json"],
            help=(
                'A space file such as {"bounds": [[0, 1], [-5, 5]], '
                '"names": ["a", "b"]} (as for the command line\'s --space), '
                "or a design JSON saved by optiseed."
            ),
            key=keys.upload,
            on_change=_load_table,
            args=(keys,),
        )
    message = st.session_state.pop(keys.message, None)
    if isinstance(message, tuple):
        kind, text = message
        if kind == "error":
            st.error(text)
        else:
            st.success(text)
    return bounds


class _SpaceKeys:
    """Session-state keys of one :func:`space_input`."""

    def __init__(self, prefix: str) -> None:
        self.mode = f"{prefix}:mode"
        self.text = f"{prefix}:text"
        self.rows = f"{prefix}:rows"
        self.version = f"{prefix}:version"
        self.fill_n_dim = f"{prefix}:fill_n_dim"
        self.fill_lower = f"{prefix}:fill_lower"
        self.fill_upper = f"{prefix}:fill_upper"
        self.fill = f"{prefix}:fill"
        self.upload = f"{prefix}:upload"
        self.message = f"{prefix}:message"
        self._prefix = prefix

    def table(self, version: int) -> str:
        # A new key discards the editor's edits, so the new base rows show.
        return f"{self._prefix}:table:{version}"


def _set_table(keys: _SpaceKeys, rows: state.BoundsRows) -> None:
    import streamlit as st

    _store_rows(keys, rows)
    st.session_state[keys.mode] = "Table"


def _store_rows(keys: _SpaceKeys, rows: state.BoundsRows) -> None:
    """Make ``rows`` the base rows of a fresh table editor."""
    import streamlit as st

    st.session_state[keys.rows] = state.editor_rows(rows)
    st.session_state[keys.version] = st.session_state.get(keys.version, 0) + 1


def _on_mode_change(keys: _SpaceKeys) -> None:
    """Keep the table edits while the table editor is hidden.

    The editor's state holds its edits relative to its base rows, and
    Streamlit drops it once the editor is not rendered. Leaving the table,
    the edits (including any sent together with the mode change) are folded
    into new base rows.
    """
    import streamlit as st

    if st.session_state.get(keys.mode) == "Table":
        return
    version = st.session_state.get(keys.version, 0)
    try:
        rows = state.apply_table_edits(
            st.session_state[keys.rows],
            st.session_state.get(keys.table(version)),
        )
    except ValueError as error:
        st.session_state[keys.message] = ("error", str(error))
        return
    _store_rows(keys, rows)


def _fill_table(keys: _SpaceKeys) -> None:
    import streamlit as st

    try:
        rows = state.uniform_rows(
            int(st.session_state[keys.fill_n_dim]),
            float(st.session_state[keys.fill_lower]),
            float(st.session_state[keys.fill_upper]),
        )
    except ValueError as error:
        st.session_state[keys.message] = ("error", str(error))
        return
    _set_table(keys, rows)


def _load_table(keys: _SpaceKeys) -> None:
    import streamlit as st

    uploaded = st.session_state.get(keys.upload)
    if uploaded is None:
        return
    try:
        space = state.space_from_file(uploaded.name, uploaded.getvalue())
    except ValueError as error:
        st.session_state[keys.message] = ("error", str(error))
        return
    _set_table(keys, state.space_rows(space))
    st.session_state[keys.message] = (
        "success",
        f"Loaded {space.n_dim} dimension(s) from {uploaded.name}.",
    )


def _config_widgets(method: str, prefix: str) -> dict[str, object]:
    import streamlit as st

    values: dict[str, object] = {}
    for field in state.config_fields(method):
        key = f"{prefix}:{method}:{field.name}"
        if field.kind == "bool":
            values[field.name] = st.checkbox(
                field.name, value=bool(field.default), key=key
            )
        elif field.kind == "int":
            values[field.name] = st.number_input(
                field.name,
                min_value=1,
                value=int(field.default or 1),
                step=1,
                key=key,
            )
        else:
            labels = list(field.labels)
            label = st.selectbox(
                field.name,
                labels,
                index=labels.index(field.default_label),
                key=key,
            )
            values[field.name] = field.choice_from_label(label)
    return values


def _show_design(design: api.Design) -> None:
    import streamlit as st

    st.subheader(f"{design.n_samples} points ({design.method})")
    st.markdown(f"Effective seed: `{design.seed}`")
    st.caption(f"Config: `{design.config!r}`")
    st.dataframe(state.points_table(design), key="points")

    _show_charts(design, prefix="")

    st.subheader("Quality")
    st.dataframe(state.report_table(_design_report(design)), key="report")

    columns = st.columns(2)
    columns[0].download_button(
        "Download design (JSON)",
        state.design_json(design),
        file_name="design.json",
        mime="application/json",
        key="download_json",
    )
    columns[1].download_button(
        "Download points (CSV)",
        state.points_csv(design),
        file_name="points.csv",
        mime="text/csv",
        key="download_csv",
    )


def _design_report(design: api.Design) -> api.QualityReport:
    """Return the quality report of the shown design, computed once."""
    import streamlit as st

    stored = st.session_state.get(DESIGN_REPORT_KEY)
    if isinstance(stored, tuple) and len(stored) == 2 and stored[0] is design:
        report = stored[1]
        if isinstance(report, api.QualityReport):
            return report
    report = api.evaluate(design)
    st.session_state[DESIGN_REPORT_KEY] = (design, report)
    return report


def _show_augmented(result: augmentation.AugmentResult) -> None:
    import streamlit as st

    design = result.design
    n_new = design.n_samples - design.n_existing
    st.subheader(
        f"{design.n_samples} points: {design.n_existing} existing + {n_new} new "
        f"({design.method})"
    )
    st.markdown(f"Effective seed: `{design.seed}`")
    st.caption(f"Config: `{design.config!r}`")
    st.dataframe(
        augmentation.role_points_table(design),
        hide_index=True,
        key=f"{AUGMENT_PLOT_PREFIX}points",
    )

    _show_charts(design, prefix=AUGMENT_PLOT_PREFIX, roles=charts.design_roles(design))

    st.subheader("Quality")
    st.caption("Quality of the combined design (existing and new points).")
    st.dataframe(state.report_table(result.report), key=f"{AUGMENT_PLOT_PREFIX}report")

    columns = st.columns(3)
    columns[0].download_button(
        "Download design (JSON)",
        state.design_json(design),
        file_name="augmented-design.json",
        mime="application/json",
        key="augment_download_json",
    )
    columns[1].download_button(
        "Download all points (CSV)",
        state.points_csv(design),
        file_name="points.csv",
        mime="text/csv",
        key="augment_download_csv",
    )
    columns[2].download_button(
        "Download new points (CSV)",
        state.points_csv(design, start=design.n_existing),
        file_name="new-points.csv",
        mime="text/csv",
        key="augment_download_new_csv",
    )


def _show_charts(
    design: api.Design, *, prefix: str, roles: list[str] | None = None
) -> None:
    """Show the charts of a design; widget keys start with ``prefix``."""
    import streamlit as st

    st.subheader("Distribution")
    names = design.space.names
    all_dimensions = list(range(design.space.n_dim))
    controls = st.columns(2)
    coordinates = controls[0].radio(
        "Coordinates",
        ["Real", "Unit cube"],
        horizontal=True,
        key=f"{prefix}plot_coordinates",
    )
    if len(all_dimensions) > charts.MAX_DIMENSIONS:
        selected = controls[1].multiselect(
            "Dimensions",
            all_dimensions,
            default=list(charts.default_dimensions(len(all_dimensions))),
            format_func=lambda index: names[index],
            max_selections=charts.MAX_DIMENSIONS,
            key=f"{prefix}plot_dimensions",
        )
        dimensions = tuple(sorted(selected))
    else:
        dimensions = tuple(all_dimensions)

    if dimensions:
        options = charts.MatrixOptions(
            dimensions=dimensions, unit_cube=coordinates == "Unit cube"
        )
        summary = charts.matrix_summary(design, options, roles=roles)
        if summary.one_bin_per_point:
            bins = (
                f"{summary.histogram_bins} equal-width bins over the bounds, one "
                "per point (a Latin hypercube has one point per bin)"
            )
        else:
            bins = (
                f"{summary.histogram_bins} equal-width bins over the bounds; the "
                f"table below counts the {design.n_samples} equal strata exactly"
            )
        st.caption(
            "Lower triangle: scatter plots of each pair of dimensions. "
            f"Diagonal: histograms with {bins}."
        )
        if len(options.dimensions) >= 2 and summary.shown_points < summary.n_points:
            st.caption(
                f"Scatter plots: showing {summary.shown_points} of "
                f"{summary.n_points} points (fixed pseudorandom subset). Histograms "
                "and statistics use all points."
            )
        if roles is not None and len(set(roles)) > 1:
            st.caption(
                "Colours: existing points grey, new points red; histogram bars "
                "are stacked by role."
            )
        st.vega_lite_chart(
            charts.scatter_matrix_spec(design, options, roles=roles),
            width="content",
            key=f"{prefix}plot_matrix",
        )
        if not summary.one_bin_per_point:
            st.markdown(f"**Occupancy of the {design.n_samples} strata**")
            st.dataframe(
                charts.strata_table(design, dimensions, roles=roles),
                hide_index=True,
                key=f"{prefix}plot_strata",
            )
    else:
        st.info("Choose at least one dimension to plot.")

    spec = charts.nearest_neighbor_spec(design, roles=roles)
    if spec is not None:
        st.markdown("**Nearest-neighbour distances**")
        st.caption(
            "Distance in the unit cube from each point to its nearest other "
            "point. A narrow distribution means similar local spacing, not full "
            "coverage: evenly spaced clusters can leave large holes, which "
            "`covering_radius` in the quality report measures. A tail towards "
            "zero shows clustered points."
        )
        st.vega_lite_chart(spec, width="content", key=f"{prefix}plot_nn")


def _show_comparison(result: comparison.Comparison) -> None:
    import streamlit as st

    designs = [method_result.design for method_result in result.results]
    first = designs[0]
    st.subheader(f"{first.n_samples} points, {len(designs)} method(s)")
    drawn = " (drawn and shared by every method)" if result.seed_drawn else ""
    st.markdown(f"Effective seed: `{result.seed}`{drawn}")
    st.dataframe(
        comparison.metrics_table(result), hide_index=True, key="compare_metrics"
    )
    st.caption(
        "↓ lower is better, ↑ higher is better. "
        f"{comparison.BEST_MARK} marks the best value of each metric among the "
        "methods; None means the metric is undefined for the design. Time is "
        "the wall-clock sampling time (for display only; a cached result keeps "
        "its first time)."
    )

    st.subheader("Distribution")
    space = first.space
    names = space.names
    controls = st.columns(3)
    coordinates = controls[0].radio(
        "Coordinates",
        ["Real", "Unit cube"],
        horizontal=True,
        key="compare:coordinates",
    )
    if space.n_dim == 1:
        dimensions: tuple[int, ...] = (0,)
    else:
        indices = list(range(space.n_dim))
        x_dim = controls[1].selectbox(
            "x", indices, index=0, format_func=lambda i: names[i], key="compare:x"
        )
        y_dim = controls[2].selectbox(
            "y", indices, index=1, format_func=lambda i: names[i], key="compare:y"
        )
        dimensions = (x_dim,) if x_dim == y_dim else (x_dim, y_dim)
    if len(dimensions) == 1:
        st.caption(
            f"Histograms of {names[dimensions[0]]} over its bounds, one per method."
        )
    else:
        shown = charts.comparison_shown_points(first.n_samples, len(designs))
        if shown < first.n_samples:
            st.caption(
                f"Scatter plots: showing {shown} of {first.n_samples} points of "
                "each design (fixed pseudorandom subset). Metrics use all points."
            )
    st.vega_lite_chart(
        charts.comparison_spec(
            designs, dimensions, unit_cube=coordinates == "Unit cube"
        ),
        width="content",
        key="compare_plot",
    )

    st.subheader("Downloads")
    columns = st.columns(min(len(designs), charts.COMPARISON_COLUMNS))
    for position, design in enumerate(designs):
        columns[position % len(columns)].download_button(
            f"{design.method} design (JSON)",
            state.design_json(design),
            file_name=f"design-{design.method}.json",
            mime="application/json",
            key=f"compare_download:{design.method}",
        )


if __name__ == "__main__":
    render()
