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

import copy
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from optiseed import api
from optiseed.gui import (
    augmentation,
    candidates,
    charts,
    comparison,
    documentation,
    i18n,
    runtime,
    selection,
    state,
)

# Session-state key of the most recently generated design. (A bare string
# below an assignment would be rendered by Streamlit's "magic" commands.)
DESIGN_KEY = "design"

# Session-state key of the design and quality report shown by the Generate
# tab, so the report is not recomputed on every rerun.
DESIGN_REPORT_KEY = "design_report"

# Session-state keys of the last comparison, of the request it was computed
# from, of the comparison cache, and of the last comparison's download files.
COMPARISON_KEY = "comparison"
COMPARISON_REQUEST_KEY = "comparison_request"
COMPARISON_CACHE_KEY = "comparison_cache"
COMPARE_FILES_KEY = "comparison_files"

# Widget key of the Focus selection of the Compare methods tab, and the
# session-state key that keeps its value while the results (and so the widget)
# are hidden.
COMPARE_FOCUS_WIDGET = "compare:focus"
COMPARE_FOCUS_KEY = "comparison_focus"

# Session-state keys of the last augmentation result and of the request it
# was computed from.
AUGMENT_RESULT_KEY = "augment_result"
AUGMENT_REQUEST_KEY = "augment_request"

# Key prefixes of the existing-points inputs of the Augment and Select tabs
# (see _PointsKeys).
AUGMENT_POINTS_PREFIX = "augment"
SELECT_POINTS_PREFIX = "select:existing"

# Session-state keys of the last selection and of the request it was computed
# from, of the candidates uploader, of the uploaded candidates (file name and
# content) and of the candidates read from them with a space.
SELECT_RESULT_KEY = "select_result"
SELECT_REQUEST_KEY = "select_request"
CANDIDATES_UPLOAD_KEY = "select:candidates:upload"
CANDIDATES_FILE_KEY = "select:candidates:file"
CANDIDATES_READ_KEY = "select:candidates:read"

# Session-state key of the last generated candidate pool and the request it
# was generated from (see candidates.reuse_pool).
SELECT_POOL_KEY = "select:pool"

# Widget key of the sidebar language selector. Its value (an i18n.Language)
# is the page's language; see _resolve_language.
LANGUAGE_KEY = "language"

# Session-state keys of the language the page was last shown in and of the
# last value of the ?lang= query parameter that the page saw or wrote (None
# when absent); see _resolve_language.
SHOWN_LANGUAGE_KEY = "i18n:shown_language"
QUERY_LANGUAGE_KEY = "i18n:query_language"

# Session-state key of the widgets whose options are shown in the page's
# language by a format_func (see _labels): widget key -> option id -> message
# key. The browser keeps (and sends back) the label it shows, which can be the
# label of another language for a while after a language change; see
# _sync_option_values.
FORMATTED_WIDGETS_KEY = "i18n:formatted_widgets"

# Session-state key of the last valid option id of each such widget.
OPTION_VALUES_KEY = "i18n:option_values"

# Message keys of the caption of the Generate and Augment tabs pointing to the
# Select tab for constrained regions, of the error of Select without
# candidates (not shown until Select is pressed), and of the error when a tab
# requires valid bounds.
CONSTRAINED_HINT = "common.constrained_hint"
NO_CANDIDATES = "common.no_candidates"
INVALID_BOUNDS = "common.invalid_bounds"

# Option ids of the plot coordinates and their message keys.
REAL_COORDINATES = "real"
UNIT_CUBE_COORDINATES = "unit-cube"
COORDINATE_LABELS: Mapping[str, str] = {
    REAL_COORDINATES: "plot.coordinates.real",
    UNIT_CUBE_COORDINATES: "plot.coordinates.unit_cube",
}

# Message keys of the candidate sources (candidates.SOURCES) and of the
# comparison focuses (comparison.FOCUS_METRICS); the option values themselves
# are ids.
SOURCE_LABELS: Mapping[str, str] = {
    candidates.GENERATE: "select.source.generate",
    candidates.UPLOAD: "select.source.upload",
}
FOCUS_LABELS: Mapping[str, str] = {
    "All metrics": "compare.focus.all",
    "Coverage": "compare.focus.coverage",
    "Projection": "compare.focus.projection",
    "Uniformity": "compare.focus.uniformity",
}

# Every option label mapping above, by the widget it labels; each widget with
# translated option labels shows its options through one of them.
OPTION_LABELS: Mapping[str, Mapping[str, str]] = {
    "plot coordinates": COORDINATE_LABELS,
    "candidate source": SOURCE_LABELS,
    "comparison focus": FOCUS_LABELS,
}

# Message keys of the legend and tooltip labels of the point roles.
ROLE_LABELS: Mapping[str, str] = {
    charts.DESIGN_ROLE: "chart.role.design",
    charts.EXISTING_ROLE: "chart.role.existing",
    charts.NEW_ROLE: "chart.role.new",
    charts.SELECTED_ROLE: "chart.role.selected",
    charts.CANDIDATE_ROLE: "chart.role.candidate",
}

# Message keys of the help of each selection criterion
# (selection.CRITERION_HELP has the English text).
CRITERION_HELP_KEYS: Mapping[str, str] = {
    "maximin": "select.criterion.maximin",
    "maxpro": "select.criterion.maxpro",
}

# Message keys of the display column headers of the result tables; other
# columns (dimension and metric names) are shown as they are.
REPORT_COLUMNS: Mapping[str, str] = {"metric": "table.metric", "value": "table.value"}
METRICS_COLUMNS: Mapping[str, str] = {
    "method": "table.method",
    comparison.MEAN_RANK_COLUMN: "table.mean_rank",
    comparison.PARETO_COLUMN: "table.pareto",
    comparison.TIME_COLUMN: "table.time",
}
STRATA_COLUMNS: Mapping[str, str] = {
    "dimension": "table.dimension",
    "strata": "table.strata",
    "one point": "table.one_point",
    "empty": "table.empty",
    "several points": "table.several_points",
}

# Key prefix of the space input, and the file name of its download.
SPACE_PREFIX = "space"
SPACE_FILE_NAME = "space.json"
# Number of dimension names shown in the label of the space section, and the
# characters escaped in them so that Markdown shows them as they are.
SECTION_NAMES = 6
MARKDOWN_SPECIAL = frozenset("\\`*_[]()<>#~$|:")

# Key prefixes of the config widgets of each tab.
GENERATE_CONFIG_PREFIX = "config"
COMPARE_CONFIG_PREFIX = "compare:config"
AUGMENT_CONFIG_PREFIX = "augment:config"

# Key prefixes of the result charts of the Augment and Select tabs.
AUGMENT_PLOT_PREFIX = "augment:"
SELECT_PLOT_PREFIX = "select:"

# Message key of the sentence appended to the color caption when scatter
# plots are drawn.
SCATTER_SHAPES_CAPTION = "common.scatter_shapes"


@dataclass(frozen=True)
class SharedInputs:
    """Inputs shared by every tab, entered in the search-space section."""

    n_samples: int
    bounds: state.BoundsInput
    seed_text: str


def render() -> None:
    """Render the page: shared inputs, then one tab per workflow.

    The number of points, the seed and the search space are in one
    collapsible section of the main area, above the tabs, where the bounds
    table shows all its columns. The sidebar holds the language selector and
    the link to the manual.

    The page is shown in the language chosen by :func:`_resolve_language`;
    the sidebar's language selector switches it without changing any other
    input. The sidebar links the manual, which opens in a new browser tab, or
    says how to build it when no rendered manual is served.
    """
    import streamlit as st

    _resolve_language()
    st.set_page_config(page_title="optiseed", layout="wide")
    st.title("optiseed")
    st.caption(t("page.caption"))

    # The sidebar holds only the page's own settings; it starts expanded
    # (Streamlit's "auto" on a wide screen), so the language selector is seen
    # without opening it.
    with st.sidebar:
        st.radio(
            t("language.label"),
            i18n.LANGUAGES,
            format_func=lambda language: i18n.LANGUAGE_NAMES[language],
            horizontal=True,
            key=LANGUAGE_KEY,
            on_change=_on_language_change,
        )
        documentation.render_home_link(_language())
    # Every shared input sits in one section of the main area, above the tabs
    # that all use it, where the bounds table has room for all its columns.
    inputs = space_input(SPACE_PREFIX)

    # The tabs do not track their state: a tracked tab change would rerun
    # the script and so stop a computation in progress (Streamlit stops the
    # running script for every rerun), discarding its result. The browser
    # therefore shows the first tab after a language change renames them.
    tabs = st.tabs([t(label) for label, _ in TABS])
    for tab, (_, render_tab) in zip(tabs, TABS, strict=True):
        with tab:
            render_tab(inputs)


def _browser_locale() -> str | None:
    """Return the browser's locale (``st.context.locale``), if known."""
    import streamlit as st

    locale = getattr(st.context, "locale", None)
    return locale if isinstance(locale, str) else None


def _resolve_language() -> i18n.Language:
    """Decide the page's language and store it as the selector's value.

    The selector's own value wins; before it has one (on the first run of a
    session), the ``?lang=`` query parameter, ``OPTISEED_GUI_LANGUAGE`` (set
    by ``optiseed-gui --lang``) and the browser locale are tried in that
    order, and invalid values are ignored (see
    :func:`optiseed.gui.i18n.resolve_language`). A query parameter that
    differs from the one the page last saw or wrote was changed outside the
    page, by the browser's Back or Forward buttons, and chooses the language
    again as on a first run, so the URL and the page agree.

    When the language differs from the one the page was last shown in, the
    inputs are carried over (see :func:`_carry_inputs_over`); otherwise the
    option values sent back by the browser are checked (see
    :func:`_sync_option_values`). Both happen before any widget is created.
    """
    import streamlit as st

    query = st.query_params.get(i18n.LANGUAGE_QUERY_PARAMETER)
    selected = st.session_state.get(LANGUAGE_KEY)
    if (
        QUERY_LANGUAGE_KEY in st.session_state
        and st.session_state[QUERY_LANGUAGE_KEY] != query
    ):
        selected = None
    st.session_state[QUERY_LANGUAGE_KEY] = query
    language = i18n.resolve_language(
        selected=selected,
        query=query,
        environment=os.environ.get(i18n.LANGUAGE_ENV),
        locale=_browser_locale(),
    )
    # Set before the selector is created, so it shows this language.
    st.session_state[LANGUAGE_KEY] = language
    shown = st.session_state.get(SHOWN_LANGUAGE_KEY)
    st.session_state[SHOWN_LANGUAGE_KEY] = language
    if shown is not None and shown != language:
        _carry_inputs_over()
    else:
        _sync_option_values()
    return language


def _on_language_change() -> None:
    """Make the ``?lang=`` query parameter follow the selector.

    A reload of the page, or a shared link, then keeps the language. The
    inputs are carried over by :func:`_resolve_language`.
    """
    import streamlit as st

    language = _language()
    st.query_params[i18n.LANGUAGE_QUERY_PARAMETER] = language
    st.session_state[QUERY_LANGUAGE_KEY] = language


def _carry_inputs_over() -> None:
    """Carry the inputs over to a new language.

    The values of the widgets with translated option labels are sent to the
    browser again, as it would otherwise keep showing, and send back, the
    label of the old language. The bounds table editor is recreated with its
    translated help, so its pending edits are folded into its base rows.
    """
    _sync_option_values(resend=True)
    _fold_table_edits(_SpaceKeys(SPACE_PREFIX))


def _sync_option_values(*, resend: bool = False) -> None:
    """Keep the option id of each widget with translated option labels.

    The browser sends back the label it shows. Until it has shown a language
    change, which a quick second change or another input can overtake, that
    is the label of another language, which Streamlit would replace with the
    widget's default. A label of either language is mapped back to its
    option id, and any other value is replaced with the widget's last valid
    option id, so a stale label never changes an input. With ``resend``,
    every value is sent to the browser again.
    """
    import streamlit as st

    widgets = st.session_state.get(FORMATTED_WIDGETS_KEY)
    if not isinstance(widgets, dict):
        return
    values = st.session_state.setdefault(OPTION_VALUES_KEY, {})
    for key in sorted(widgets):
        if key not in st.session_state:
            continue
        value = st.session_state[key]
        option = option_id(value, widgets[key])
        if option is None:
            option = values.get(key)
            if option is None:
                continue
        values[key] = option
        if resend or option != value:
            st.session_state[key] = option


def option_id(value: object, labels: Mapping[str, str]) -> str | None:
    """Return the option id that ``value`` stands for, or None.

    Parameters
    ----------
    value : object
        A widget value: an option id or an option label of any language.
    labels : Mapping[str, str]
        Message key of the label of each option id.

    Returns
    -------
    str or None
        The option id, or None if ``value`` is neither an id nor a label.

    Examples
    --------
    >>> option_id("Unit cube", COORDINATE_LABELS)
    'unit-cube'
    >>> option_id("実座標", COORDINATE_LABELS)
    'real'
    >>> print(option_id("Imaginary", COORDINATE_LABELS))
    None
    """
    if not isinstance(value, str):
        return None
    if value in labels:
        return value
    for language in i18n.LANGUAGES:
        for option, key in labels.items():
            if i18n.translate(language, key) == value:
                return option
    return None


def _language() -> i18n.Language:
    """Return the page's language, as stored by :func:`_resolve_language`."""
    import streamlit as st

    return i18n.resolve_language(selected=st.session_state.get(LANGUAGE_KEY))


def t(key: str, **values: object) -> str:
    """Return the message ``key`` in the page's language.

    Raises
    ------
    KeyError
        If the catalog has no ``key`` (a programming error).
    """
    return i18n.translate(_language(), key, **values)


def _labels(keys: Mapping[str, str], widget: str) -> Callable[[str], str]:
    """Return a widget ``format_func`` showing option ids in the page's language.

    ``keys`` maps each option id to its message key, and ``widget`` is the
    widget's key, whose value :func:`_sync_option_values` keeps. The
    language is fixed when the function is made, so that formatting an option
    later (outside the script run, as Streamlit's test harness does) gives the
    same label.
    """
    import streamlit as st

    formatted = st.session_state.get(FORMATTED_WIDGETS_KEY)
    if not isinstance(formatted, dict):
        formatted = {}
        st.session_state[FORMATTED_WIDGETS_KEY] = formatted
    formatted[widget] = keys
    language = _language()

    def label(option: str) -> str:
        return i18n.translate(language, keys[option])

    return label


def _show_error(message: str) -> None:
    """Show an error message, such as a library ``ValueError`` (in English)."""
    import streamlit as st

    st.error(t("common.error", message=message))


def _with_hint(message: str, key: str) -> str:
    """Return a library error ``message`` followed by the GUI guidance ``key``.

    The library message stays in English; the guidance, which says how to
    resolve the error in the page, is in the page's language.
    """
    return f"{message} {t(key)}"


def _chart_text() -> charts.ChartText:
    """Return the chart titles and role labels in the page's language."""
    return charts.ChartText(
        count=t("chart.count"),
        points=t("chart.points"),
        start=t("chart.from"),
        end=t("chart.to"),
        role=t("chart.role"),
        nearest_neighbor=t("chart.nearest_neighbor"),
        nearest_neighbor_mixed=t("chart.nearest_neighbor.mixed"),
        roles={role: t(key) for role, key in ROLE_LABELS.items()},
    )


def _table(table: Mapping[str, Any], columns: Mapping[str, str]) -> dict[str, Any]:
    """Return a result table with its column headers in the page's language.

    ``columns`` maps column names to message keys; other columns keep their
    names (see :func:`optiseed.gui.state.rename_columns`).
    """
    return state.rename_columns(
        table, {column: t(key) for column, key in columns.items()}
    )


def _generate_tab(inputs: SharedInputs) -> None:
    import streamlit as st

    st.caption(t(CONSTRAINED_HINT))
    method = st.selectbox(t("common.method"), api.list_methods(), key="method")
    documentation.render_method_link(method, _language())
    with st.expander(t("common.config"), expanded=True):
        config_values = _config_widgets(method, GENERATE_CONFIG_PREFIX)
    if method == "maxpro":
        _maxpro_runtime_warning(inputs.n_samples, inputs.bounds, config_values)
    generate = st.button(t("generate.button"), type="primary", key="generate")

    failed = False
    if generate:
        try:
            request = state.build_request(
                n_samples=inputs.n_samples,
                space=inputs.bounds.to_space(),
                method=method,
                config_values=config_values,
                seed_text=inputs.seed_text,
            )
            with st.spinner(t("generate.spinner")):
                st.session_state[DESIGN_KEY] = request.run()
        except ValueError as error:
            # Do not leave the previous design (and its downloads) next to
            # the error, as if it belonged to the inputs that failed.
            st.session_state.pop(DESIGN_KEY, None)
            _show_error(str(error))
            failed = True

    design = st.session_state.get(DESIGN_KEY)
    space = _current_space(inputs)
    if isinstance(design, api.Design) and state.is_design_current(
        design, space, mixed_input=inputs.bounds.declares_mixed()
    ):
        _show_design(design)
    elif space is None:
        # Only the bounds matter until they are fixed; a failed Generate has
        # already said what is wrong with them.
        if not failed:
            st.info(t(INVALID_BOUNDS))
    elif not isinstance(design, api.Design):
        st.info(t("generate.empty"))
    else:
        st.info(t("generate.stale"))


def _current_space(inputs: SharedInputs) -> api.Space | None:
    """Return the search space inputs, or ``None`` if they are invalid."""
    try:
        return inputs.bounds.to_space()
    except ValueError:
        # The space section shows the bounds error.
        return None


def _compare_tab(inputs: SharedInputs) -> None:
    import streamlit as st

    st.caption(t("compare.caption"))
    methods = st.multiselect(
        t("compare.methods"),
        api.list_methods(),
        default=api.list_methods(),
        key="compare:methods",
    )
    config_values: dict[str, dict[str, object]] = {}
    for method in methods:
        with st.expander(t("compare.config", method=method)):
            config_values[method] = _config_widgets(method, COMPARE_CONFIG_PREFIX)
    repeats = st.number_input(
        t("compare.repeats"),
        min_value=1,
        max_value=comparison.MAX_REPEATS,
        value=1,
        step=1,
        help=t("compare.repeats.help"),
        key="compare:repeats",
    )
    if "maxpro" in config_values:
        _maxpro_runtime_warning(
            inputs.n_samples,
            inputs.bounds,
            config_values["maxpro"],
            repeats=int(repeats),
        )
    compare = st.button(t("compare.button"), type="primary", key="compare_run")

    current: comparison.ComparisonRequest | None = None
    input_error = ""
    try:
        current = comparison.build_comparison(
            n_samples=inputs.n_samples,
            space=inputs.bounds.to_space(),
            methods=methods,
            config_values=config_values,
            seed_text=inputs.seed_text,
            repeats=int(repeats),
        )
    except ValueError as error:
        input_error = str(error)

    if compare:
        # A failed Compare must not leave the previous results (or their
        # download files) on show or in memory.
        st.session_state.pop(COMPARISON_KEY, None)
        st.session_state.pop(COMPARISON_REQUEST_KEY, None)
        st.session_state.pop(COMPARE_FILES_KEY, None)
        progress = None
        try:
            if current is None:
                raise ValueError(input_error)
            request = current
            cache = st.session_state.setdefault(COMPARISON_CACHE_KEY, {})
            progress = st.progress(0.0)
            n_methods = len(request.configs)
            count = n_methods * request.repeats

            def on_method(step: int, method: api.Method) -> None:
                repeat = (
                    t(
                        "compare.progress.repeat",
                        repeat=step // n_methods + 1,
                        repeats=request.repeats,
                    )
                    if request.repeats > 1
                    else ""
                )
                progress.progress(
                    step / count,
                    text=t(
                        "compare.progress",
                        method=method,
                        step=step + 1,
                        count=count,
                        repeat=repeat,
                    ),
                )

            with st.spinner(t("compare.spinner")):
                computed = comparison.run_comparison(
                    request, cache, on_method=on_method
                )
            st.session_state[COMPARISON_KEY] = computed
            st.session_state[COMPARISON_REQUEST_KEY] = request
        except ValueError as error:
            _show_error(str(error))
        finally:
            if progress is not None:
                progress.empty()

    result = st.session_state.get(COMPARISON_KEY)
    stored = st.session_state.get(COMPARISON_REQUEST_KEY)
    if not isinstance(result, comparison.Comparison):
        st.caption(t("compare.empty"))
    elif isinstance(stored, comparison.ComparisonRequest) and comparison.is_current(
        stored, current
    ):
        _show_comparison(result)
    else:
        st.info(t("compare.stale"))


def _augment_tab(inputs: SharedInputs) -> None:
    import streamlit as st

    st.caption(t("augment.caption"))
    st.caption(t(CONSTRAINED_HINT))
    space: api.Space | None = None
    try:
        space = inputs.bounds.to_space()
    except ValueError:
        # The space section shows the bounds error.
        pass

    st.markdown(t("augment.existing"))
    existing, points_error = _existing_points_input(
        _PointsKeys(AUGMENT_POINTS_PREFIX), space
    )
    n_new = st.number_input(
        t("augment.n_new"),
        min_value=1,
        value=state.DEFAULT_N_SAMPLES,
        step=1,
        key="augment:n_new",
    )
    method = st.selectbox(
        t("common.method"),
        api.list_augment_methods(),
        key="augment:method",
        help=t("augment.method.help"),
    )
    documentation.render_method_link(method, _language(), key="docs:augment:method")
    with st.expander(t("common.config"), expanded=True):
        config_values = _config_widgets(method, AUGMENT_CONFIG_PREFIX)
    if method == "maxpro" and space is not None:
        _maxpro_runtime_warning(
            int(n_new),
            inputs.bounds,
            config_values,
            n_existing=0 if existing is None else len(existing),
        )
    run = st.button(t("augment.button"), type="primary", key="augment_run")

    current: augmentation.AugmentRequest | None = None
    input_error = points_error
    # With valid bounds, the points input has already shown its error.
    shown_error = points_error if space is not None else ""
    if space is None:
        input_error = t(INVALID_BOUNDS)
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
            with st.spinner(t("augment.spinner")):
                st.session_state[AUGMENT_RESULT_KEY] = augmentation.run_augment(current)
            st.session_state[AUGMENT_REQUEST_KEY] = current
        except ValueError as error:
            if str(error) != shown_error:
                _show_error(str(error))

    result = st.session_state.get(AUGMENT_RESULT_KEY)
    stored = st.session_state.get(AUGMENT_REQUEST_KEY)
    if not isinstance(result, augmentation.AugmentResult):
        st.caption(t("augment.empty"))
    elif isinstance(stored, augmentation.AugmentRequest) and augmentation.is_current(
        stored, current
    ):
        _show_augmented(result)
    else:
        st.info(t("augment.stale"))


def _select_tab(inputs: SharedInputs) -> None:
    import streamlit as st

    st.caption(t("select.caption"))
    documentation.render_topic_link(
        t("select.docs"), "select.html", _language(), key="docs:select"
    )
    space: api.Space | None = None
    try:
        space = inputs.bounds.to_space()
    except ValueError:
        # The space section shows the bounds error.
        pass

    source = st.radio(
        t("select.source"),
        candidates.SOURCES,
        format_func=_labels(SOURCE_LABELS, "select:source"),
        horizontal=True,
        key="select:source",
        help=t("select.source.help"),
    )
    generate = source == candidates.GENERATE
    constraint_text, constraint, constraint_error = _constraint_input(space)
    uploaded: npt.NDArray[np.float64] | None = None
    candidates_error = ""
    if generate:
        # The hidden uploader loses its file; drop the kept copy too, so that
        # an empty uploader never selects from an earlier file.
        _clear_candidates()
    else:
        uploaded, candidates_error = _candidates_input(space)
    st.markdown(t("select.existing"))
    st.caption(t("select.existing.caption"))
    existing, points_error = _existing_points_input(
        _PointsKeys(SELECT_POINTS_PREFIX), space
    )
    n_select = st.number_input(
        t("select.n"),
        min_value=1,
        value=state.DEFAULT_N_SAMPLES,
        step=1,
        key="select:n",
    )
    ratio = candidates.DEFAULT_CANDIDATE_RATIO
    max_candidates = candidates.DEFAULT_MAX_CANDIDATES
    if generate:
        ratio = int(
            st.number_input(
                t("select.ratio"),
                min_value=1,
                value=candidates.DEFAULT_CANDIDATE_RATIO,
                step=1,
                key="select:ratio",
                help=t("select.ratio.help"),
            )
        )
        st.caption(t("select.pool", n=ratio * int(n_select)))
        with st.expander(t("select.budget")):
            max_candidates = int(
                st.number_input(
                    t("select.max_candidates"),
                    min_value=1,
                    max_value=candidates.MAX_MAX_CANDIDATES,
                    value=candidates.DEFAULT_MAX_CANDIDATES,
                    step=1,
                    key="select:max_candidates",
                    help=t("select.max_candidates.help"),
                )
            )
    criterion = st.selectbox(
        t("select.criterion"),
        selection.CRITERIA,
        key="select:criterion",
        help="  \n".join(
            f"**{name}**: {t(CRITERION_HELP_KEYS[name])}" for name in selection.CRITERIA
        ),
    )
    st.caption(t(CRITERION_HELP_KEYS[str(criterion)]))

    current: selection.SelectRequest | None = None
    input_error = constraint_error or candidates_error or points_error
    # With valid bounds, the inputs have already shown their errors.
    shown_errors = (
        {constraint_error, candidates_error, points_error} - {"", t(NO_CANDIDATES)}
        if space is not None
        else set()
    )
    if space is None:
        input_error = t(INVALID_BOUNDS)
    elif not input_error and existing is not None:
        try:
            pool = (
                candidates.build_pool_request(
                    space=space,
                    constraint_text=constraint_text,
                    n_select=int(n_select),
                    ratio=ratio,
                    seed_text=inputs.seed_text,
                    max_candidates=max_candidates,
                )
                if generate
                else None
            )
            current = selection.build_select_request(
                candidates=uploaded,
                n_samples=int(n_select),
                space=space,
                criterion=str(criterion),
                existing=existing,
                pool=pool,
                constraint=None if generate else constraint,
                constraint_text=constraint_text,
            )
        except ValueError as error:
            input_error = str(error)
    if current is not None and current.filtered is not None:
        st.caption(
            t(
                "select.filtered",
                n_feasible=current.filtered.points.shape[0],
                n_uploaded=current.filtered.n_uploaded,
            )
        )
    run = st.button(
        t("select.button"),
        type="primary",
        key="select_run",
        disabled=bool(constraint_error),
    )

    if run:
        # A failed Select must not leave the previous result on show.
        st.session_state.pop(SELECT_RESULT_KEY, None)
        st.session_state.pop(SELECT_REQUEST_KEY, None)
        try:
            if current is None:
                raise ValueError(input_error)
            with st.spinner(
                t("select.spinner.generate" if generate else "select.spinner.upload")
            ):
                result = selection.run_select(
                    current, cached_pool=st.session_state.get(SELECT_POOL_KEY)
                )
            if current.pool is not None and result.pool is not None:
                st.session_state[SELECT_POOL_KEY] = (current.pool, result.pool)
            st.session_state[SELECT_RESULT_KEY] = result
            st.session_state[SELECT_REQUEST_KEY] = current
        except ValueError as error:
            if str(error) not in shown_errors:
                _show_error(str(error))

    stored_result = st.session_state.get(SELECT_RESULT_KEY)
    stored = st.session_state.get(SELECT_REQUEST_KEY)
    if not isinstance(stored_result, selection.SelectResult):
        st.caption(t("select.empty.generate" if generate else "select.empty.upload"))
    elif isinstance(stored, selection.SelectRequest) and selection.is_current(
        stored, current
    ):
        _show_selection(stored_result)
    else:
        st.info(t("select.stale"))


def _constraint_input(
    space: api.Space | None,
) -> tuple[str, api.ConstraintExpression | None, str]:
    """Render the constraints text area and return the parsed constraint.

    Returns the text as entered, the constraint (``None`` for none) and the
    parse error, which is shown under the text area.
    """
    import streamlit as st

    text = st.text_area(
        t("select.constraints"),
        key="select:constraints",
        placeholder=(
            candidates.constraint_placeholder(
                space, comment=t("select.constraints.placeholder")
            )
            if space is not None
            else ""
        ),
        help=t("select.constraints.help"),
        height=100,
    )
    st.caption(t("select.constraints.caption"))
    documentation.render_topic_link(
        t("select.constraints.docs"),
        "constraints.html",
        _language(),
        key="docs:select:constraints",
    )
    text = str(text or "")
    if space is None:
        return text, None, ""
    try:
        return text, candidates.parse_constraint(text, space), ""
    except ValueError as error:
        _show_error(str(error))
        return text, None, str(error)


# Tabs of the main area: label message key and render function, in display
# order.
TABS: tuple[tuple[str, Callable[[SharedInputs], None]], ...] = (
    ("tab.generate", _generate_tab),
    ("tab.compare", _compare_tab),
    ("tab.augment", _augment_tab),
    ("tab.select", _select_tab),
)


def _candidates_input(
    space: api.Space | None,
) -> tuple[npt.NDArray[np.float64] | None, str]:
    """Render the candidates uploader and return the candidates or an error.

    The uploaded file is kept (name and content) and read with the current
    search space on every run, so a changed space is checked at once.
    Removing it from the uploader drops it.
    """
    import streamlit as st

    st.file_uploader(
        t("select.candidates.upload"),
        type=["csv", "json"],
        help=t("select.candidates.upload.help"),
        key=CANDIDATES_UPLOAD_KEY,
        on_change=_on_candidates_upload,
    )
    stored = st.session_state.get(CANDIDATES_FILE_KEY)
    if not isinstance(stored, tuple):
        return None, t(NO_CANDIDATES)
    name, data = stored
    if space is None:
        st.info(t("select.candidates.fix_bounds", name=name))
        return None, t(INVALID_BOUNDS)
    candidates, error, space_mismatch = _read_candidates(name, data, space)
    if candidates is None:
        if space_mismatch:
            error = _with_hint(error, "select.candidates.mismatch.hint")
        _show_error(error)
        if space_mismatch:
            st.button(
                t("common.load_space", name=name),
                on_click=_load_design_space,
                args=(name, data, None),
                key="select:candidates:load_space",
            )
        return None, error
    st.caption(t("select.candidates.count", n=candidates.shape[0], name=name))
    return candidates, ""


def _read_candidates(
    name: str, data: bytes, space: api.Space
) -> tuple[npt.NDArray[np.float64] | None, str, bool]:
    """Read uploaded candidates with a space, reusing the last outcome.

    Returns the read-only candidates, or ``None``, the error message and
    whether the error is a space mismatch. A failure is reused too, so that a
    large invalid file is not parsed again on every rerun. The cache holds
    one entry (the file, the space and the outcome) and only the message of
    a failure: an exception's traceback and context would keep the frames
    and the parsed rows of the failed read alive.
    """
    import streamlit as st

    cached = st.session_state.get(CANDIDATES_READ_KEY)
    if (
        # A session can hold an entry of another shape after a code reload.
        isinstance(cached, tuple)
        and len(cached) == 4
        and isinstance(cached[3], tuple)
        and len(cached[3]) == 3
        and cached[0] == name
        and cached[1] is data
        and cached[2] == space
    ):
        outcome: tuple[npt.NDArray[np.float64] | None, str, bool] = cached[3]
        return outcome
    # Dropped before reading, so that it is not kept alive alongside the
    # new entry.
    st.session_state.pop(CANDIDATES_READ_KEY, None)
    del cached
    try:
        candidates = augmentation.read_points_file(name, data, space)
    except ValueError as error:
        outcome = (None, str(error), isinstance(error, augmentation.SpaceMismatchError))
    else:
        candidates.setflags(write=False)
        outcome = (candidates, "", False)
    st.session_state[CANDIDATES_READ_KEY] = (name, data, space, outcome)
    return outcome


def _on_candidates_upload() -> None:
    import streamlit as st

    uploaded = st.session_state.get(CANDIDATES_UPLOAD_KEY)
    if uploaded is None:
        _clear_candidates()
        return
    st.session_state[CANDIDATES_FILE_KEY] = (uploaded.name, uploaded.getvalue())
    st.session_state.pop(CANDIDATES_READ_KEY, None)


def _clear_candidates() -> None:
    import streamlit as st

    st.session_state.pop(CANDIDATES_FILE_KEY, None)
    st.session_state.pop(CANDIDATES_READ_KEY, None)


class _PointsKeys:
    """Session-state and widget keys of one existing-points input.

    The keys hold the base rows of the points table and its version (a new
    version discards the editor's edits), the column labels the editor was
    last rendered with, the uploader, an upload waiting to be read with the
    current space, an uploaded design whose space differs from the search
    space, an upload that could not be read (while it stays selected), the
    messages to show next, and the buttons. All start with ``prefix``, so
    each tab keeps its own points.
    """

    def __init__(self, prefix: str) -> None:
        self.rows = f"{prefix}:rows"
        self.version = f"{prefix}:version"
        self.labels = f"{prefix}:labels"
        self.upload = f"{prefix}:upload"
        self.pending = f"{prefix}:pending"
        self.mismatch = f"{prefix}:mismatch"
        self.failed = f"{prefix}:failed"
        self.message = f"{prefix}:message"
        self.clear = f"{prefix}:clear"
        self.keep = f"{prefix}:keep"
        self.load_space = f"{prefix}:load_space"
        self._prefix = prefix

    def table(self, version: int) -> str:
        # A new key discards the editor's edits, so the new base rows show.
        return f"{self._prefix}:table:{version}"


def _existing_points_input(
    keys: _PointsKeys,
    space: api.Space | None,
) -> tuple[npt.NDArray[np.float64] | None, str]:
    """Render the existing-points input and return the points or an error.

    Returns the parsed points (an array, possibly without rows) and an empty
    string, or ``None`` and the error that prevents reading them. An upload
    that could not be read, or a design whose space differs from the search
    space, is such an error for as long as it stays selected in the uploader,
    so the table it was meant to replace is not used by mistake; **Keep the
    current table** dismisses it.
    """
    import streamlit as st

    st.file_uploader(
        t("points.upload"),
        type=["csv", "json"],
        help=t("points.upload.help"),
        key=keys.upload,
        on_change=_on_points_upload,
        args=(keys,),
    )
    if space is None:
        _fold_point_edits(keys)
        _show_points_message(keys)
        _show_failed_upload(keys)
        pending = st.session_state.get(keys.pending)
        if isinstance(pending, tuple):
            # The upload is read with the space once the bounds are valid.
            st.info(t("points.fix_bounds.pending", name=pending[0]))
        else:
            st.info(t("points.fix_bounds"))
        return None, t(INVALID_BOUNDS)

    _read_pending_upload(keys, space)
    mismatch = _resolve_space_mismatch(keys, space)

    rows = st.session_state.get(keys.rows)
    if not isinstance(rows, dict):
        rows = augmentation.point_rows([], space.n_dim)
        st.session_state[keys.rows] = rows
    st.session_state.setdefault(keys.version, 0)
    # The parameters, not only the names: a changed kind or level order
    # changes the editor's columns too.
    labels = space.parameters
    if len(rows) != space.n_dim or st.session_state.get(keys.labels) != labels:
        # Streamlit resets a table editor whose column labels change, so its
        # edits are folded into the base rows first.
        _fold_point_edits(keys, labels)
        rows = st.session_state[keys.rows]
        if augmentation.rows_are_empty(rows):
            # Nothing entered yet: follow the new number of dimensions.
            rows = augmentation.point_rows([], space.n_dim)
            _store_points(keys, rows)
    # After folding, so that problems found while folding show at once.
    _show_points_message(keys)
    failure = mismatch or _show_failed_upload(keys)
    if len(rows) != space.n_dim:
        message = t("points.column_mismatch", n_columns=len(rows), n_dim=space.n_dim)
        st.warning(message)
        st.button(
            t("points.clear_all"),
            on_click=_clear_points,
            args=(keys, space.n_dim),
            key=keys.clear,
        )
        return None, message

    columns = augmentation.point_columns(space.n_dim)
    st.session_state[keys.labels] = labels
    value = st.data_editor(
        rows,
        key=keys.table(st.session_state[keys.version]),
        num_rows="dynamic",
        hide_index=True,
        column_order=columns,
        column_config={
            column: _point_column(parameter)
            for column, parameter in zip(columns, space.parameters, strict=True)
        },
    )
    controls = st.columns([3, 1])
    controls[1].button(
        t("points.clear"),
        on_click=_clear_points,
        args=(keys, space.n_dim),
        key=keys.clear,
    )
    try:
        points = augmentation.parse_point_rows(
            state.table_rows(value), space.names, space=space
        )
    except ValueError as error:
        _show_error(str(error))
        return None, str(error)
    controls[0].caption(t("points.count", n=points.shape[0]))
    if failure:
        return None, failure
    return points, ""


def _point_column(parameter: state.Parameter) -> Any:
    """Return the editor column of one dimension of the points table."""
    import streamlit as st

    name = parameter.name
    if isinstance(parameter, api.Categorical):
        return st.column_config.SelectboxColumn(name, options=parameter.levels)
    if isinstance(parameter, api.Boolean):
        return st.column_config.CheckboxColumn(name)
    if isinstance(parameter, api.Integer):
        return st.column_config.NumberColumn(name, format="%d", step=1)
    return st.column_config.NumberColumn(name, format="%g")


def _store_points(keys: _PointsKeys, rows: dict[str, list[object]]) -> None:
    import streamlit as st

    st.session_state[keys.rows] = rows
    st.session_state[keys.version] = st.session_state.get(keys.version, 0) + 1


def _fold_point_edits(
    keys: _PointsKeys, labels: tuple[state.Parameter, ...] | None = None
) -> None:
    """Keep the edits of the points table while its editor is not rendered.

    Streamlit drops the editor's state, which holds its edits relative to its
    base rows, once the editor is not rendered; the edits are folded into new
    base rows instead. The cells are converted for the columns of the
    parameters ``labels``, by default the parameters the editor was last
    rendered with, and problems are reported with their names.

    The base rows are converted even without edits, so that a changed kind
    or level order (a new editor column type) applies to them. While the
    number of columns differs from ``labels``, the cells keep the types of
    the parameters the editor was last rendered with, so that typed values
    survive until the number of dimensions matches again.
    """
    import streamlit as st

    rows = st.session_state.get(keys.rows)
    version = st.session_state.get(keys.version, 0)
    edits = st.session_state.get(keys.table(version))
    if not isinstance(rows, dict):
        return
    previous = _column_parameters(st.session_state.get(keys.labels), len(rows))
    target = _column_parameters(labels, len(rows))
    folded: Mapping[str, Sequence[object]] = rows
    if _has_edits(edits):
        try:
            folded = state.apply_column_edits(rows, edits, list(rows))
        except ValueError as error:
            _add_points_message(keys, "error", str(error))
            return
    # The editor's columns keep the types of their parameters (see
    # editor_cells).
    parameters = target if target is not None else previous
    names = () if parameters is None else tuple(p.name for p in parameters)
    cells, problems = augmentation.editor_cells(folded, names, parameters=parameters)
    for problem in problems:
        _add_points_message(keys, "error", problem)
    # Types too: 1 == 1.0, but Streamlit infers an integer column from int
    # cells and would truncate the fractional levels of a new discrete kind.
    # An empty edit state is truthy but must not reset the editor.
    if (
        _has_edits(edits)
        or problems
        or _cell_types(cells) != _cell_types(rows)
        or cells != rows
    ):
        _store_points(keys, cells)


def _has_edits(edits: object) -> bool:
    """Return whether the state of a table editor holds any edit."""
    return isinstance(edits, Mapping) and any(
        edits.get(change) for change in ("edited_rows", "added_rows", "deleted_rows")
    )


def _cell_types(rows: Mapping[str, Sequence[object]]) -> dict[str, list[type]]:
    """Return the Python types of the cells of a points table."""
    return {column: [type(cell) for cell in cells] for column, cells in rows.items()}


def _column_parameters(
    labels: object, n_columns: int
) -> tuple[state.Parameter, ...] | None:
    """Return ``labels`` if they are the parameters of ``n_columns`` columns."""
    if (
        isinstance(labels, tuple)
        and len(labels) == n_columns
        and all(isinstance(p, state.Parameter) for p in labels)
    ):
        return labels
    return None


def _clear_points(keys: _PointsKeys, n_dim: int) -> None:
    # A design still selected in the uploader keeps waiting for its space.
    _store_points(keys, augmentation.point_rows([], n_dim))


def _on_points_upload(keys: _PointsKeys) -> None:
    """Keep a new upload until the page has read the current space.

    Removing the upload drops it, the design waiting for a matching space
    and the failure to read it, but keeps the points already in the table.
    """
    import streamlit as st

    uploaded = st.session_state.get(keys.upload)
    st.session_state.pop(keys.mismatch, None)
    st.session_state.pop(keys.failed, None)
    if uploaded is None:
        st.session_state.pop(keys.pending, None)
        return
    st.session_state[keys.pending] = (uploaded.name, uploaded.getvalue())


def _read_pending_upload(keys: _PointsKeys, space: api.Space) -> None:
    import streamlit as st

    pending = st.session_state.pop(keys.pending, None)
    if not isinstance(pending, tuple):
        return
    name, data = pending
    try:
        points = augmentation.read_points_file(name, data, space)
    except augmentation.SpaceMismatchError:
        st.session_state[keys.mismatch] = (name, data)
        return
    except ValueError as error:
        _fail_upload(keys, name, str(error))
        return
    _load_points(keys, name, points, space)


def _fail_upload(keys: _PointsKeys, name: str, error: str) -> None:
    """Record that the selected upload ``name`` could not be read."""
    import streamlit as st

    st.session_state[keys.failed] = (name, error)


def _show_failed_upload(keys: _PointsKeys) -> str:
    """Show the failure to read the selected upload, and return its message.

    Returns an empty string when there is none. The failure stays until the
    upload is replaced or removed, or **Keep the current table** is pressed.
    """
    import streamlit as st

    failed = st.session_state.get(keys.failed)
    if not isinstance(failed, tuple):
        return ""
    name, error = failed
    _show_error(error)
    _offer_keep_points(keys, t("points.not_loaded", name=name))
    return str(error)


def _offer_keep_points(keys: _PointsKeys, caption: str) -> None:
    """Explain why an upload is not loaded and offer to keep the table."""
    import streamlit as st

    columns = st.columns([3, 1])
    columns[0].caption(caption)
    columns[1].button(
        t("points.keep"),
        on_click=_keep_points,
        args=(keys,),
        key=keys.keep,
    )


def _keep_points(keys: _PointsKeys) -> None:
    """Dismiss the selected upload that was not loaded, keeping the table."""
    import streamlit as st

    st.session_state.pop(keys.failed, None)
    st.session_state.pop(keys.mismatch, None)


def _load_points(
    keys: _PointsKeys, name: str, points: npt.NDArray[np.float64], space: api.Space
) -> None:
    _store_points(keys, augmentation.point_rows(points, space.n_dim, space=space))
    _add_points_message(
        keys, "success", t("points.loaded", n=points.shape[0], name=name)
    )


def _resolve_space_mismatch(keys: _PointsKeys, space: api.Space) -> str:
    """Show an uploaded design whose space differs from the search space.

    Returns the mismatch error, or an empty string when there is none. Once
    the search space equals the design's space (by the button below or by
    editing the bounds), the design's points are loaded. Until then the
    error blocks the input, unless **Keep the current table** dismisses it.
    """
    import streamlit as st

    mismatch = st.session_state.get(keys.mismatch)
    if not isinstance(mismatch, tuple):
        return ""
    name, data = mismatch
    try:
        points = augmentation.read_points_file(name, data, space)
    except augmentation.SpaceMismatchError as error:
        message = _with_hint(str(error), "points.mismatch.hint")
        _show_error(message)
        st.button(
            t("common.load_space", name=name),
            on_click=_load_design_space,
            args=(name, data, keys),
            key=keys.load_space,
        )
        _offer_keep_points(keys, t("points.not_loaded.mismatch", name=name))
        return message
    except ValueError as error:
        st.session_state.pop(keys.mismatch, None)
        _fail_upload(keys, name, str(error))
        return ""
    st.session_state.pop(keys.mismatch, None)
    _load_points(keys, name, points, space)
    return ""


def _load_design_space(name: str, data: bytes, points: _PointsKeys | None) -> None:
    """Load the space of an uploaded design into the bounds table.

    An error is shown with the existing-points input of ``points`` (dropping
    its mismatched design), or with the bounds of the table when it is ``None``.
    """
    import streamlit as st

    keys = _SpaceKeys(SPACE_PREFIX)
    try:
        space = state.space_from_file(name, data)
    except ValueError as error:
        if points is None:
            st.session_state[keys.message] = ("error", str(error))
        else:
            _fail_upload(points, name, str(error))
            st.session_state.pop(points.mismatch, None)
        return
    _store_rows(keys, state.space_rows(space))
    st.session_state[keys.message] = (
        "success",
        t("sidebar.bounds.loaded", n_dim=space.n_dim, name=name),
    )


def _add_points_message(keys: _PointsKeys, kind: str, text: str) -> None:
    """Queue a message (``"error"``, ``"info"`` or ``"success"``) for the input."""
    import streamlit as st

    messages = st.session_state.get(keys.message)
    if not isinstance(messages, list):
        messages = []
    st.session_state[keys.message] = [*messages, (kind, text)]


def _show_points_message(keys: _PointsKeys) -> None:
    import streamlit as st

    messages = st.session_state.pop(keys.message, None)
    for kind, text in messages if isinstance(messages, list) else []:
        if kind == "error":
            _show_error(text)
        elif kind == "info":
            st.info(text)
        else:
            st.success(text)


def space_input(prefix: str) -> SharedInputs:
    """Render the search-space section and return the inputs it holds.

    The section starts with the number of points and the seed, side by side,
    then the bounds table. Its label sums up all three. In the table, one row
    per dimension; many dimensions are entered by pasting
    tab-separated rows into the table. A row whose name looks like a
    misaligned paste is warned about. Below the table, a quick fill resets
    it to equal bounds, a file uploader loads the space of a space or design
    JSON file into it, and a download button saves it as a space JSON file.
    The session-state keys of the table start with ``prefix``, so several
    pages can share or separate their spaces; the number of points and the
    seed keep the keys ``n_samples`` and ``seed``.

    Parameters
    ----------
    prefix : str
        Session-state key prefix of the table's widgets.

    Returns
    -------
    SharedInputs
        The number of points, the entered bounds (parse them with
        ``to_space()``) and the seed text.
    """
    import streamlit as st

    keys = _SpaceKeys(prefix)
    st.session_state.setdefault(
        keys.rows,
        state.editor_rows(state.uniform_rows(state.DEFAULT_N_DIM, 0.0, 1.0)),
    )
    st.session_state.setdefault(keys.version, 0)

    _clear_switched_cells(keys)
    label, invalid = _space_section_label(keys)
    # Open at first, so the space is seen before a tab is used. The section
    # does not track its state: a tracked one would rerun the script when
    # opened or closed, stopping a computation in progress, and would skip
    # its content (and so drop the table's edits) while closed. The browser
    # keeps it open or closed across reruns; the key keeps it the same
    # element when its label changes.
    with st.expander(
        label,
        expanded=True,
        key=keys.section,
        icon=":material/error:" if invalid else None,
    ):
        # Two of three columns: wide enough for a 19-digit seed when the
        # sidebar narrows the main area, without stretching the inputs.
        run_columns = st.columns(3)
        n_samples = run_columns[0].number_input(
            t("sidebar.n_samples"),
            min_value=1,
            value=state.DEFAULT_N_SAMPLES,
            step=1,
            key="n_samples",
        )
        seed_text = run_columns[1].text_input(
            t("sidebar.seed"),
            value="",
            help=t("sidebar.seed.help"),
            key="seed",
        )
        st.markdown(t("sidebar.bounds"), help=t("sidebar.bounds.help"))
        number_help = t("sidebar.bounds.number.help")
        value = st.data_editor(
            st.session_state[keys.rows],
            key=keys.table(st.session_state[keys.version]),
            num_rows="dynamic",
            hide_index=True,
            column_order=state.BOUNDS_COLUMNS,
            column_config={
                "name": st.column_config.TextColumn(
                    "name", help=t("sidebar.bounds.name.help"), width=130
                ),
                # The kinds are API names, the same in every language.
                "kind": st.column_config.SelectboxColumn(
                    "kind",
                    options=state.PARAMETER_KINDS,
                    default=state.PARAMETER_KINDS[0],
                    required=True,
                    help=t("sidebar.bounds.kind.help"),
                    width=105,
                ),
                "lower": st.column_config.NumberColumn(
                    "lower", format="%g", help=number_help, width=75
                ),
                "upper": st.column_config.NumberColumn(
                    "upper", format="%g", help=number_help, width=75
                ),
                # Fixed widths fit the first four columns into a narrow main
                # area; the levels hold JSON arrays, the longest cells.
                "levels": st.column_config.TextColumn(
                    "levels", help=t("sidebar.bounds.levels.help"), width="large"
                ),
            },
        )
        space: api.Space | None = None
        reason: str | None = None
        try:
            rows = state.table_rows(value)
        except ValueError as error:
            _show_error(str(error))
            rows = {}
        bounds = state.BoundsInput(rows)
        if rows:
            try:
                space = bounds.to_space()
            except ValueError as error:
                reason = str(error)
        # A container of its own keeps the expander below in place (and so open)
        # when these messages come and go.
        notes = st.container()
        misaligned = state.misaligned_rows(rows)
        if misaligned:
            # Streamlit drops pasted cells that do not fit their column, so a
            # misaligned paste is recognized by the names it leaves.
            notes.warning(
                t(
                    "sidebar.bounds.misaligned",
                    rows=", ".join(str(number) for number in misaligned),
                )
            )
        if reason is not None:
            notes.caption(t("sidebar.bounds.invalid", message=reason))

        with st.expander(t("sidebar.bounds.fill")):
            st.number_input(
                t("sidebar.bounds.fill.n_dim"),
                min_value=1,
                value=state.DEFAULT_N_DIM,
                step=1,
                key=keys.fill_n_dim,
            )
            columns = st.columns(2)
            columns[0].number_input(
                t("sidebar.bounds.fill.lower"),
                value=0.0,
                format="%g",
                key=keys.fill_lower,
            )
            columns[1].number_input(
                t("sidebar.bounds.fill.upper"),
                value=1.0,
                format="%g",
                key=keys.fill_upper,
            )
            st.button(
                t("sidebar.bounds.fill.button"),
                on_click=_fill_table,
                args=(keys,),
                key=keys.fill,
            )
            st.file_uploader(
                t("sidebar.bounds.upload"),
                type=["json"],
                help=t("sidebar.bounds.upload.help"),
                key=keys.upload,
                on_change=_load_table,
                args=(keys,),
            )
            _space_download(space, keys)
        message = st.session_state.pop(keys.message, None)
        if isinstance(message, tuple):
            kind, text = message
            if kind == "error":
                _show_error(text)
            elif kind == "info":
                st.caption(text)
            else:
                st.success(text)
    return SharedInputs(int(n_samples), bounds, seed_text)


def _space_section_label(keys: _SpaceKeys) -> tuple[str, bool]:
    """Return the label of the space section, and whether the table is invalid.

    The label is needed before the section's widgets are created, so it is
    read from their session state: the number of points, the seed, and the
    table editor's base rows with its pending edits, as the editor will show
    them. It gives the number of dimensions and their first names (unnamed
    rows are named ``x0, x1, ...``) or says that the table is not a valid
    space, then the number of points and the seed (or that a seed is drawn).
    """
    import streamlit as st

    version = st.session_state.get(keys.version, 0)
    try:
        rows = state.apply_table_edits(
            st.session_state[keys.rows], st.session_state.get(keys.table(version))
        )
        space: api.Space | None = state.BoundsInput(rows).to_space()
    except ValueError:
        space = None
    if space is None:
        summary = t("space.section.invalid")
    else:
        if space.n_dim == 1:
            dimensions = t("space.section.dimension")
        else:
            dimensions = t("space.section.dimensions", n_dim=space.n_dim)
        names = ", ".join(
            _escape_markdown(name) for name in space.names[:SECTION_NAMES]
        )
        if space.n_dim > SECTION_NAMES:
            names += ", …"
        summary = t("space.section.names", dimensions=dimensions, names=names)
    n_samples = int(st.session_state.get("n_samples", state.DEFAULT_N_SAMPLES))
    if n_samples == 1:
        points = t("space.section.point")
    else:
        points = t("space.section.points", n_samples=n_samples)
    try:
        seed = state.parse_seed(str(st.session_state.get("seed", "")))
    except ValueError:
        seed_label = t("space.section.seed.invalid")
    else:
        if seed is None:
            seed_label = t("space.section.seed.random")
        else:
            seed_label = t("space.section.seed", seed=seed)
    label = t("space.section", summary=summary, points=points, seed=seed_label)
    return label, space is None


def _escape_markdown(text: str) -> str:
    """Escape the characters that Streamlit's Markdown labels would format."""
    return "".join(f"\\{char}" if char in MARKDOWN_SPECIAL else char for char in text)


def _space_download(space: api.Space | None, keys: _SpaceKeys) -> None:
    """Offer the space of the bounds table as a space JSON file.

    The file is written by :func:`optiseed.api.save_space`, so
    :func:`optiseed.api.load_space` and the uploader above read it back.
    While the table is invalid (``space`` is ``None``), the button is
    disabled; the caption below the table says why.
    """
    import streamlit as st

    st.download_button(
        t("sidebar.bounds.download"),
        b"" if space is None else state.space_json(space),
        file_name=SPACE_FILE_NAME,
        mime="application/json",
        on_click="ignore",
        disabled=space is None,
        help=t("sidebar.bounds.download.help"),
        key=keys.download,
    )


class _SpaceKeys:
    """Session-state keys of one :func:`space_input`."""

    def __init__(self, prefix: str) -> None:
        self.rows = f"{prefix}:rows"
        self.version = f"{prefix}:version"
        self.fill_n_dim = f"{prefix}:fill_n_dim"
        self.fill_lower = f"{prefix}:fill_lower"
        self.fill_upper = f"{prefix}:fill_upper"
        self.fill = f"{prefix}:fill"
        self.upload = f"{prefix}:upload"
        self.download = f"{prefix}:download"
        self.message = f"{prefix}:message"
        self.seen = f"{prefix}:seen"
        self.section = f"{prefix}:section"
        self._prefix = prefix

    def table(self, version: int) -> str:
        # A new key discards the editor's edits, so the new base rows show.
        return f"{self._prefix}:table:{version}"


def _store_rows(keys: _SpaceKeys, rows: state.BoundsRows) -> None:
    """Make ``rows`` the base rows of a fresh table editor."""
    import streamlit as st

    st.session_state[keys.rows] = state.editor_rows(rows)
    st.session_state[keys.version] = st.session_state.get(keys.version, 0) + 1


def _fold_table_edits(keys: _SpaceKeys) -> None:
    """Make the table editor's base rows include its edits, in a fresh editor.

    An error in the edits is queued as the input's message, and the edits are
    left as they are.
    """
    import streamlit as st

    version = st.session_state.get(keys.version, 0)
    try:
        # A kind switch in the edits clears its unused values, as in a rerun.
        rows = state.fold_table_edits(
            st.session_state[keys.rows],
            st.session_state.get(keys.table(version)),
            _seen_edits(keys, version),
        )
    except ValueError as error:
        st.session_state[keys.message] = ("error", str(error))
        return
    _store_rows(keys, rows)


def _seen_edits(keys: _SpaceKeys, version: int) -> object:
    """Return the table editor's edits as the last run saw them, if any."""
    import streamlit as st

    seen = st.session_state.get(keys.seen)
    if isinstance(seen, tuple) and len(seen) == 2 and seen[0] == version:
        return seen[1]
    return None


def _clear_switched_cells(keys: _SpaceKeys) -> None:
    """Clear the values that a kind switch in the table left without use.

    Runs before the table editor is created: when an edit changed the kind
    of a row, the edits are folded into new base rows without the values
    of the columns that the new kind does not use, and a fresh editor shows
    them.
    """
    import streamlit as st

    version = st.session_state.get(keys.version, 0)
    edits = st.session_state.get(keys.table(version))
    # Only a kind changed since the last run is a switch: a value entered in
    # an unused column later is kept and reported.
    previous = _seen_edits(keys, version)
    st.session_state[keys.seen] = (version, copy.deepcopy(edits))
    try:
        rows = state.clear_switched_cells(st.session_state[keys.rows], edits, previous)
    except ValueError as error:
        st.session_state[keys.message] = ("error", str(error))
        return
    if rows is not None:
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
    _store_rows(keys, rows)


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
    _store_rows(keys, state.space_rows(space))
    st.session_state[keys.message] = (
        "success",
        t("sidebar.bounds.loaded", n_dim=space.n_dim, name=uploaded.name),
    )


def _maxpro_runtime_warning(
    n_new: int,
    bounds: state.BoundsInput,
    config_values: dict[str, object],
    *,
    n_existing: int = 0,
    repeats: int = 1,
) -> None:
    """Warn above the run button when MaxPro is estimated to be slow."""
    import streamlit as st

    try:
        n_dim = bounds.to_space().n_dim
    except ValueError:
        # The space section shows the bounds error.
        return
    estimate = runtime.maxpro_slow_estimate(
        n_new, n_dim, config_values, n_existing=n_existing, repeats=repeats
    )
    if estimate is None:
        return
    amount, unit = runtime.rounded_duration(estimate.seconds)
    duration = t("runtime.seconds" if unit == "s" else "runtime.minutes", n=amount)
    advice = t(
        "runtime.advice.continuous"
        if estimate.continuous
        else "runtime.advice.discrete"
    )
    st.warning(t("runtime.maxpro_warning", duration=duration, advice=advice))


def _config_widgets(method: str, prefix: str) -> dict[str, object]:
    import streamlit as st

    values: dict[str, object] = {}
    for field in state.config_fields(method):
        key = f"{prefix}:{method}:{field.name}"
        help_text = t(config_help_key(method, field.name))
        if field.kind == "bool":
            values[field.name] = st.checkbox(
                field.name, value=bool(field.default), help=help_text, key=key
            )
        elif field.kind in ("int", "optional_int"):
            automatic = field.kind == "optional_int" and st.checkbox(
                t("config.auto"),
                value=field.default is None,
                help=t("config.auto.help"),
                key=f"{key}:auto",
            )
            number = st.number_input(
                field.name,
                min_value=1,
                value=1000 if field.default is None else int(field.default),
                step=1,
                help=help_text,
                key=key,
                disabled=automatic,
            )
            values[field.name] = None if automatic else number
        else:
            labels = list(field.labels)
            label = st.selectbox(
                field.name,
                labels,
                index=labels.index(field.default_label),
                help=help_text,
                key=key,
            )
            values[field.name] = field.choice_from_label(label)
    return values


def config_help_key(method: str, field: str) -> str:
    """Return the message key of the help text of a method config field.

    Parameters
    ----------
    method : str
        Method name, such as ``"lhs"``.
    field : str
        Config field name, such as ``"scramble"``.

    Returns
    -------
    str
        ``"config.<method>.<field>.help"``.

    Examples
    --------
    >>> config_help_key("lhs", "scramble")
    'config.lhs.scramble.help'
    """
    return f"config.{method}.{field}.help"


def _show_design(design: api.Design) -> None:
    import streamlit as st

    st.subheader(
        t("generate.subheader", n_samples=design.n_samples, method=design.method)
    )
    st.markdown(t("common.effective_seed", seed=design.seed))
    st.caption(t("common.config_repr", config=repr(design.config)))
    st.dataframe(state.points_table(design), key="points")

    _show_charts(design, prefix="")

    st.subheader(t("common.quality"))
    _report(_design_report(design), design.space, key="report")

    columns = st.columns(2)
    columns[0].download_button(
        t("generate.download_json"),
        state.design_json(design),
        file_name="design.json",
        mime="application/json",
        key="download_json",
    )
    columns[1].download_button(
        t("generate.download_csv"),
        state.points_csv(design),
        file_name="points.csv",
        mime="text/csv",
        key="download_csv",
    )


def _report(report: api.QualityReport, space: api.Space, *, key: str) -> None:
    """Show a quality report; metrics not defined for the space say why."""
    import streamlit as st

    inapplicable = state.inapplicable_metrics(space, report.n_samples)
    st.dataframe(
        _table(
            state.report_table(
                report,
                inapplicable=inapplicable,
                not_applicable=t("metrics.not_applicable"),
            ),
            REPORT_COLUMNS,
        ),
        key=key,
    )
    _not_applicable_caption(inapplicable)


def _not_applicable_caption(inapplicable: Mapping[str, str]) -> None:
    """Explain why the metrics of a mixed space are not applicable."""
    import streamlit as st

    for reason in state.NOT_APPLICABLE_REASONS:
        metrics = [metric for metric, why in inapplicable.items() if why == reason]
        if metrics:
            st.caption(
                t(
                    f"metrics.not_applicable.{reason}",
                    metrics=", ".join(f"`{metric}`" for metric in metrics),
                )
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
        t(
            "augment.subheader",
            n_samples=design.n_samples,
            n_existing=design.n_existing,
            n_new=n_new,
            method=design.method,
        )
    )
    st.markdown(t("common.effective_seed", seed=design.seed))
    st.caption(t("common.config_repr", config=repr(design.config)))
    st.dataframe(
        augmentation.role_points_table(design),
        hide_index=True,
        key=f"{AUGMENT_PLOT_PREFIX}points",
    )

    _show_charts(
        design,
        prefix=AUGMENT_PLOT_PREFIX,
        roles=charts.design_roles(design),
        colors=t("augment.colors"),
        scatter_shapes=t(SCATTER_SHAPES_CAPTION),
    )

    st.subheader(t("common.quality"))
    st.caption(t("augment.quality"))
    _report(result.report, design.space, key=f"{AUGMENT_PLOT_PREFIX}report")

    columns = st.columns(3)
    columns[0].download_button(
        t("augment.download.json"),
        state.design_json(design),
        file_name="augmented-design.json",
        mime="application/json",
        key="augment_download_json",
    )
    columns[1].download_button(
        t("augment.download.all"),
        state.points_csv(design),
        file_name="points.csv",
        mime="text/csv",
        key="augment_download_csv",
    )
    columns[2].download_button(
        t("augment.download.new"),
        state.points_csv(design, start=design.n_existing),
        file_name="new-points.csv",
        mime="text/csv",
        key="augment_download_new_csv",
    )


def _show_selection(result: selection.SelectResult) -> None:
    import streamlit as st

    chosen = result.selection
    existing = (
        t("select.subheader.existing", n_existing=chosen.n_existing)
        if chosen.n_existing
        else ""
    )
    pool = result.pool
    if pool is not None:
        kind = t("select.subheader.generated")
    elif result.n_uploaded is not None:
        kind = t("select.subheader.filtered", n_uploaded=result.n_uploaded)
    else:
        kind = t("select.subheader.uploaded")
    st.subheader(
        t(
            "select.subheader",
            n_samples=chosen.n_samples,
            n_candidates=result.n_candidates,
            kind=kind,
            criterion=chosen.config.criterion,
            existing=existing,
        )
    )
    if pool is not None:
        if pool.constraint_text is None:
            st.caption(t("select.pool.full", n=pool.points.shape[0], seed=pool.seed))
        else:
            st.caption(
                t(
                    "select.pool.constrained",
                    n=pool.points.shape[0],
                    n_accepted=f"{pool.n_accepted:,}",
                    n_evaluated=f"{pool.n_evaluated:,}",
                    percent=f"{100 * pool.feasible_fraction:.3g}",
                    seed=pool.seed,
                )
            )
    st.caption(t("select.rows.pool" if pool is not None else "select.rows.file"))
    st.dataframe(
        selection.selected_points_table(chosen),
        hide_index=True,
        key=f"{SELECT_PLOT_PREFIX}points",
    )

    combined = result.combined
    with_existing = ".existing" if chosen.n_existing else ""
    _show_charts(
        combined,
        prefix=SELECT_PLOT_PREFIX,
        roles=combined.roles(),
        background=result.unselected,
        colors=t(f"select.colors{with_existing}"),
        background_colors=t(f"select.colors.background{with_existing}"),
        scatter_shapes=t(SCATTER_SHAPES_CAPTION) if chosen.n_existing else "",
    )

    st.subheader(t("common.quality"))
    if chosen.n_existing:
        st.caption(t("select.quality"))
    _report(result.report, chosen.space, key=f"{SELECT_PLOT_PREFIX}report")

    columns = st.columns(2 + bool(chosen.n_existing) + (pool is not None))
    columns[0].download_button(
        t("select.download.selected"),
        selection.selected_csv(chosen),
        file_name="selected.csv",
        mime="text/csv",
        key="select_download_csv",
    )
    columns[1].download_button(
        t("select.download.indices"),
        selection.indices_csv(chosen),
        file_name="indices.csv",
        mime="text/csv",
        key="select_download_indices",
    )
    if chosen.n_existing:
        columns[2].download_button(
            t("select.download.all"),
            selection.combined_csv(result),
            file_name="points.csv",
            mime="text/csv",
            key="select_download_all_csv",
        )
    if pool is not None:
        columns[-1].download_button(
            t("select.download.pool"),
            candidates.pool_csv(pool),
            file_name="candidates.csv",
            mime="text/csv",
            key="select_download_pool",
        )


def _show_charts(
    design: charts.PointSet,
    *,
    prefix: str,
    roles: list[str] | None = None,
    background: npt.NDArray[np.float64] | None = None,
    colors: str = "",
    background_colors: str = "",
    scatter_shapes: str = "",
) -> None:
    """Show the charts of a point set; widget keys start with ``prefix``.

    ``background`` points are drawn faintly in the scatter plots only.
    ``colors`` explains the colors when the charts show several roles, and
    ``background_colors`` replaces it when background points are drawn.
    ``scatter_shapes`` is appended to that caption only when scatter plots
    are drawn (at least two dimensions shown).
    """
    import streamlit as st

    st.subheader(t("plot.distribution"))
    names = design.space.names
    all_dimensions = list(range(design.space.n_dim))
    controls = st.columns(2)
    coordinates = _coordinates_radio(controls[0], f"{prefix}plot_coordinates")
    if len(all_dimensions) > charts.MAX_DIMENSIONS:
        selected = controls[1].multiselect(
            t("plot.dimensions"),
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
            dimensions=dimensions, unit_cube=coordinates == UNIT_CUBE_COORDINATES
        )
        summary = charts.matrix_summary(
            design, options, roles=roles, background=background
        )
        if summary.one_bin_per_point:
            bins = t("plot.bins.one_per_point", bins=summary.histogram_bins)
        else:
            bins = t(
                "plot.bins.strata",
                bins=summary.histogram_bins,
                n_samples=design.n_samples,
            )
        st.caption(t("plot.matrix_caption", bins=bins))
        # Strata and bins apply to numeric dimensions; categories and
        # booleans show one bar per level.
        numeric = tuple(
            d for d in dimensions if not state.is_nominal(design.space.parameters[d])
        )
        if len(numeric) < len(dimensions):
            st.caption(t("plot.levels_caption"))
        if len(options.dimensions) >= 2 and summary.shown_points < summary.n_points:
            st.caption(
                t(
                    "plot.shown_points",
                    shown=summary.shown_points,
                    total=summary.n_points,
                )
            )
        if (
            len(options.dimensions) >= 2
            and summary.shown_background < summary.n_background
        ):
            st.caption(
                t(
                    "plot.shown_background",
                    shown=summary.shown_background,
                    total=summary.n_background,
                )
            )
        shapes = f" {scatter_shapes}" if scatter_shapes and len(dimensions) > 1 else ""
        if summary.shown_background and background_colors:
            st.caption(background_colors + shapes)
        elif colors and roles is not None and len(set(roles)) > 1:
            st.caption(colors + shapes)
        st.vega_lite_chart(
            charts.scatter_matrix_spec(
                design,
                options,
                roles=roles,
                background=background,
                text=_chart_text(),
            ),
            width="content",
            key=f"{prefix}plot_matrix",
        )
        if numeric and not summary.one_bin_per_point:
            st.markdown(t("plot.strata", n_samples=design.n_samples))
            st.dataframe(
                _strata_table(design, numeric, roles, unit_cube=options.unit_cube),
                hide_index=True,
                key=f"{prefix}plot_strata",
            )
    else:
        st.info(t("plot.no_dimensions"))

    spec = charts.nearest_neighbor_spec(design, roles=roles, text=_chart_text())
    if spec is not None:
        st.markdown(t("plot.nearest_neighbor"))
        st.caption(
            t(
                "plot.nearest_neighbor.caption.mixed"
                if state.is_mixed(design.space)
                else "plot.nearest_neighbor.caption"
            )
        )
        st.vega_lite_chart(spec, width="content", key=f"{prefix}plot_nn")


def _strata_table(
    design: charts.PointSet,
    dimensions: tuple[int, ...],
    roles: list[str] | None,
    *,
    unit_cube: bool,
) -> dict[str, Any]:
    """Return the strata table with its column headers in the page's language."""
    columns = {
        **{column: t(key) for column, key in STRATA_COLUMNS.items()},
        **{
            f"with {role}": t("table.with_role", role=t(key))
            for role, key in ROLE_LABELS.items()
        },
    }
    return state.rename_columns(
        charts.strata_table(design, dimensions, roles=roles, unit_cube=unit_cube),
        columns,
    )


def _coordinates_radio(container: Any, key: str) -> str:
    """Render the coordinates choice in ``container``; return its option id."""
    coordinates = container.radio(
        t("plot.coordinates"),
        tuple(COORDINATE_LABELS),
        format_func=_labels(COORDINATE_LABELS, key),
        horizontal=True,
        key=key,
    )
    return str(coordinates)


def _show_comparison(result: comparison.Comparison) -> None:
    import streamlit as st

    designs = [method_result.design for method_result in result.results]
    first = designs[0]
    n_repeats = result.n_repeats
    repeated = (
        t("compare.subheader.repeats", n_repeats=n_repeats) if n_repeats > 1 else ""
    )
    st.subheader(
        t(
            "compare.subheader",
            n_samples=first.n_samples,
            n_methods=len(designs),
            repeats=repeated,
        )
    )
    drawn = t("compare.seed_drawn") if result.seed_drawn else ""
    st.markdown(t("common.effective_seed", seed=result.seed) + drawn)
    if n_repeats > 1:
        seeds = ", ".join(f"`{seed}`" for seed in result.seeds[1:])
        if n_repeats == 2:
            st.markdown(t("compare.repeat_seed", seeds=seeds))
        else:
            st.markdown(t("compare.repeat_seeds", n_repeats=n_repeats, seeds=seeds))
    if COMPARE_FOCUS_WIDGET not in st.session_state:
        # Streamlit forgets a widget's value while it is not shown; restore the
        # focus chosen before the results were hidden.
        saved = st.session_state.get(COMPARE_FOCUS_KEY)
        st.session_state[COMPARE_FOCUS_WIDGET] = (
            saved if saved in comparison.FOCUS_METRICS else comparison.DEFAULT_FOCUS
        )
    focus = st.selectbox(
        t("compare.focus"),
        list(comparison.FOCUS_METRICS),
        format_func=_labels(FOCUS_LABELS, COMPARE_FOCUS_WIDGET),
        help=t("compare.focus.help"),
        key=COMPARE_FOCUS_WIDGET,
    )
    st.session_state[COMPARE_FOCUS_KEY] = focus
    assessment = comparison.assess(result, focus)
    st.dataframe(
        _table(
            comparison.metrics_table(
                result, assessment, not_applicable=t("metrics.not_applicable")
            ),
            METRICS_COLUMNS,
        ),
        hide_index=True,
        key="compare_metrics",
    )
    _not_applicable_caption(comparison.inapplicable_metrics(result))
    spread = t("compare.spread", n_repeats=n_repeats) if n_repeats > 1 else ""
    st.caption(t("compare.legend", spread=spread, best=comparison.BEST_MARK))
    partial = [
        t("compare.partial.item", metric=metric, method=summary.method)
        for summary in comparison.summarize(result)
        for metric in summary.partial
    ]
    if partial:
        st.caption(t("compare.partial", items=", ".join(partial)))
    focus_metrics = ", ".join(f"`{metric}`" for metric in assessment.metrics)
    if assessment.assessed:
        assessed = t(
            "compare.assessed",
            metrics=focus_metrics,
            pareto=comparison.PARETO_MARK,
            best=comparison.BEST_MARK,
        )
    else:
        assessed = t("compare.not_assessed")
    excluded = (
        t(
            "compare.excluded",
            metrics=", ".join(f"`{metric}`" for metric in assessment.excluded),
        )
        if assessment.excluded
        else ""
    )
    st.caption(t("compare.ranking", assessed=assessed, excluded=excluded))

    st.subheader(t("plot.distribution"))
    space = first.space
    names = space.names
    controls = st.columns(3)
    coordinates = _coordinates_radio(controls[0], "compare:coordinates")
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
    if n_repeats > 1:
        st.caption(t("compare.plots_repeat", seed=result.seed))
    if len(dimensions) == 1:
        st.caption(t("compare.histograms", name=names[dimensions[0]]))
    else:
        shown = charts.comparison_shown_points(first.n_samples, len(designs))
        if shown < first.n_samples:
            st.caption(t("compare.shown_points", shown=shown, total=first.n_samples))
    st.vega_lite_chart(
        charts.comparison_spec(
            designs,
            dimensions,
            unit_cube=coordinates == UNIT_CUBE_COORDINATES,
            text=_chart_text(),
        ),
        width="content",
        key="compare_plot",
    )

    st.subheader(t("compare.downloads"))
    files = _comparison_files(result, focus)
    if n_repeats > 1:
        st.caption(t("compare.downloads.caption", seed=result.seed))
    summary = st.columns(3)
    summary[0].download_button(
        t("compare.download.metrics"),
        files["metrics.csv"],
        file_name="metrics.csv",
        mime="text/csv",
        key="compare_download_metrics",
    )
    summary[1].download_button(
        t("compare.download.summary"),
        files["summary.csv"],
        file_name="summary.csv",
        mime="text/csv",
        key="compare_download_summary",
    )
    summary[2].download_button(
        t("compare.download.zip"),
        comparison.zip_archive(files),
        file_name="comparison.zip",
        mime="application/zip",
        key="compare_download_zip",
    )
    columns = st.columns(min(len(designs), charts.COMPARISON_COLUMNS))
    for position, design in enumerate(designs):
        column = columns[position % len(columns)]
        column.download_button(
            t("compare.download.design", method=design.method),
            files[f"design-{design.method}.json"],
            file_name=f"design-{design.method}.json",
            mime="application/json",
            key=f"compare_download:{design.method}",
        )
        column.download_button(
            t("compare.download.points", method=design.method),
            files[f"points-{design.method}.csv"],
            file_name=f"points-{design.method}.csv",
            mime="text/csv",
            key=f"compare_download_csv:{design.method}",
        )


def _comparison_files(result: comparison.Comparison, focus: str) -> dict[str, bytes]:
    """Return the comparison's download files, serialized once per result.

    Reruns that only change the plot keep the same result object in the
    session, so its files are reused instead of serialized again. Changing
    the focus rebuilds only ``summary.csv`` (which records it); the metrics,
    designs and points of the same result are reused.
    """
    import streamlit as st

    cached = st.session_state.get(COMPARE_FILES_KEY)
    fixed: dict[str, bytes] | None = None
    if isinstance(cached, tuple) and len(cached) == 4 and cached[0] is result:
        if cached[2] == focus:
            files: dict[str, bytes] = cached[3]
            return files
        fixed = cached[1]
    if fixed is None:
        fixed = comparison.fixed_files(result)
    files = comparison.comparison_files(result, focus, fixed=fixed)
    st.session_state[COMPARE_FILES_KEY] = (result, fixed, focus, files)
    return files


if __name__ == "__main__":
    render()
