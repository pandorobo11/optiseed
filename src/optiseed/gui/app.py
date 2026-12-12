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
from optiseed.gui import state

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

    names = list(design.space.names)
    if len(names) >= 2:
        columns = st.columns(2)
        x = columns[0].selectbox("x axis", names, index=0, key="plot_x")
        y = columns[1].selectbox("y axis", names, index=1, key="plot_y")
        if x == y:
            st.info("Choose two different dimensions to plot.")
        else:
            table = state.points_table(design)
            # Fixed column names: Altair parses ":" and other characters in
            # field names, so dimension names are shown only as axis labels.
            st.scatter_chart(
                {"x": table[x], "y": table[y]},
                x="x",
                y="y",
                x_label=x,
                y_label=y,
            )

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


if __name__ == "__main__":
    render()
