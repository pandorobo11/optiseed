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

from optiseed import api
from optiseed.gui import charts, state

# Session-state key of the most recently generated design. (A bare string
# below an assignment would be rendered by Streamlit's "magic" commands.)
DESIGN_KEY = "design"


def render() -> None:
    """Render the page: inputs, the generate button, and the last result."""
    import streamlit as st

    st.set_page_config(page_title="optiseed", layout="wide")
    st.title("optiseed")
    st.caption("Space-filling initial designs for optimization algorithms.")

    with st.sidebar:
        st.header("Design")
        method = st.selectbox("Method", api.list_methods(), key="method")
        n_samples = st.number_input(
            "Number of points",
            min_value=1,
            value=state.DEFAULT_N_SAMPLES,
            step=1,
            key="n_samples",
        )
        bounds_text = st.text_area(
            "Bounds",
            value=state.DEFAULT_BOUNDS_TEXT,
            help=(
                "One dimension per line: 'lower, upper' or 'name, lower, upper'. "
                "Give a name on every line or on none."
            ),
            key="bounds",
        )
        seed_text = st.text_input(
            "Seed",
            value="",
            help="Decimal integer 0 <= seed < 2**63. Leave blank for a fresh seed.",
            key="seed",
        )
        st.subheader("Config")
        config_values = _config_widgets(method)
        generate = st.button("Generate", type="primary", key="generate")

    if generate:
        try:
            request = state.build_request(
                n_samples=int(n_samples),
                bounds_text=bounds_text,
                method=method,
                config_values=config_values,
                seed_text=seed_text,
            )
            with st.spinner("Generating..."):
                st.session_state[DESIGN_KEY] = request.run()
        except ValueError as error:
            st.error(str(error))

    design = st.session_state.get(DESIGN_KEY)
    if isinstance(design, api.Design):
        _show_design(design)
    else:
        st.info("Set the inputs in the sidebar and press Generate.")


def _config_widgets(method: str) -> dict[str, object]:
    import streamlit as st

    values: dict[str, object] = {}
    for field in state.config_fields(method):
        key = f"config:{method}:{field.name}"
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

    _show_charts(design)

    st.subheader("Quality")
    st.dataframe(state.report_table(api.evaluate(design)), key="report")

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


def _show_charts(design: api.Design) -> None:
    import streamlit as st

    st.subheader("Distribution")
    names = design.space.names
    all_dimensions = list(range(design.space.n_dim))
    controls = st.columns(2)
    coordinates = controls[0].radio(
        "Coordinates",
        ["Real", "Unit cube"],
        horizontal=True,
        key="plot_coordinates",
    )
    if len(all_dimensions) > charts.MAX_DIMENSIONS:
        selected = controls[1].multiselect(
            "Dimensions",
            all_dimensions,
            default=list(charts.default_dimensions(len(all_dimensions))),
            format_func=lambda index: names[index],
            max_selections=charts.MAX_DIMENSIONS,
            key="plot_dimensions",
        )
        dimensions = tuple(sorted(selected))
    else:
        dimensions = tuple(all_dimensions)

    if dimensions:
        options = charts.MatrixOptions(
            dimensions=dimensions, unit_cube=coordinates == "Unit cube"
        )
        summary = charts.matrix_summary(design, options)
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
        if summary.shown_points < summary.n_points:
            st.caption(
                f"Scatter plots: showing {summary.shown_points} of "
                f"{summary.n_points} points (evenly spaced subset). Histograms "
                "and statistics use all points."
            )
        st.vega_lite_chart(
            charts.scatter_matrix_spec(design, options),
            width="content",
            key="plot_matrix",
        )
        if not summary.one_bin_per_point:
            st.markdown(f"**Occupancy of the {design.n_samples} strata**")
            st.dataframe(
                charts.strata_table(design, dimensions),
                hide_index=True,
                key="plot_strata",
            )
    else:
        st.info("Choose at least one dimension to plot.")

    spec = charts.nearest_neighbor_spec(design)
    if spec is not None:
        st.markdown("**Nearest-neighbour distances**")
        st.caption(
            "Distance in the unit cube from each point to its nearest other "
            "point. A narrow distribution means similar local spacing, not full "
            "coverage: evenly spaced clusters can leave large holes, which "
            "`covering_radius` in the quality report measures. A tail towards "
            "zero shows clustered points."
        )
        st.vega_lite_chart(spec, width="content", key="plot_nn")


if __name__ == "__main__":
    render()
