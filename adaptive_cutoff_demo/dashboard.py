#!/usr/bin/env python3
"""
Interactive Dashboard for Adaptive Cutoff Visualization

This script creates an interactive dashboard to visualize adaptive cutoff behavior
with adjustable parameters using Plotly Dash.
"""

import os
import dash_bootstrap_components as dbc
import numpy as np
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, dcc, html
from metatomic.torch import NeighborListOptions
from .utils import (
    compute_adaptive_cutoff,
    create_atom_configuration,
    compute_atom_cutoffs_vs_position,
)


# Global configuration
GLOBAL_CUTOFF = 7.0
SPECIAL_ATOM_INDEX = -1
CENTRAL_ATOM_INDEX = 0


def make_neighbor_options(cutoff: float) -> NeighborListOptions:
    """Create host neighbor-list options for the current cutoff."""
    return NeighborListOptions(cutoff=cutoff, full_list=True, strict=True)


# Initialize Dash app
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

# For deployment
server = app.server

# App layout
app.layout = dbc.Container(
    [
        html.H1(
            "Adaptive Cutoff Visualization Dashboard", className="text-center my-4"
        ),
        # Hidden component to store the random seed
        dcc.Store(id="random-seed", data=42),
        # Cache for cutoff vs position curve data
        dcc.Store(id="cutoff-curve-cache", data=None),
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.H4("Controls", className="mb-3"),
                        html.Label("Number of Random Atoms (1-10):"),
                        dcc.Slider(
                            id="num-atoms-slider",
                            min=1,
                            max=10,
                            step=1,
                            value=5,
                            marks={i: str(i) for i in range(1, 11)},
                            tooltip={"placement": "bottom", "always_visible": True},
                            updatemode="drag",
                        ),
                        html.Br(),
                        html.Label("Special Atom Y Position (0 to 10):"),
                        dcc.Slider(
                            id="special-y-slider",
                            min=0,
                            max=10,
                            step=0.1,
                            value=2.0,
                            marks={i: str(i) for i in range(-10, 11)},
                            tooltip={"placement": "bottom", "always_visible": True},
                            updatemode="drag",
                        ),
                        html.Br(),
                        html.Label("Target Number of Neighbors:"),
                        dcc.Slider(
                            id="max-neighbors-slider",
                            min=0.5,
                            max=10,
                            step=0.5,
                            value=2.0,
                            marks={i: str(i) for i in range(0, 11, 2)},
                            tooltip={"placement": "bottom", "always_visible": True},
                            updatemode="drag",
                        ),
                        html.Br(),
                        html.Label("Smooth Cutoff Width:"),
                        dcc.Slider(
                            id="cutoff-width-slider",
                            min=0.1,
                            max=2.0,
                            step=0.1,
                            value=1.0,
                            marks={i * 0.5: str(i * 0.5) for i in range(0, 5)},
                            tooltip={"placement": "bottom", "always_visible": True},
                            updatemode="drag",
                        ),
                        html.Br(),
                        html.Label("Gaussian Weight Width (0 = adaptive):"),
                        dcc.Slider(
                            id="weight-width-slider",
                            min=0.0,
                            max=3.0,
                            step=0.1,
                            value=0.0,
                            marks={0: "auto", 1: "1", 2: "2", 3: "3"},
                            tooltip={"placement": "bottom", "always_visible": True},
                            updatemode="drag",
                        ),
                        html.Br(),
                        html.Label("Probe Cutoff Spacing:"),
                        dcc.Slider(
                            id="probe-spacing-slider",
                            min=0.01,
                            max=1.0,
                            step=0.01,
                            value=0.1,
                            marks={i * 0.2: str(i * 0.2) for i in range(0, 6)},
                            tooltip={"placement": "bottom", "always_visible": True},
                            updatemode="drag",
                        ),
                        html.Br(),
                        html.Label("Host Neighbor-List Cutoff:"),
                        dcc.Slider(
                            id="host-cutoff-slider",
                            min=1.0,
                            max=GLOBAL_CUTOFF,
                            step=0.1,
                            value=GLOBAL_CUTOFF,
                            marks={i: str(i) for i in range(1, int(GLOBAL_CUTOFF) + 1)},
                            tooltip={"placement": "bottom", "always_visible": True},
                            updatemode="drag",
                        ),
                        html.Br(),
                        dbc.Button(
                            "Regenerate Random Atoms",
                            id="regenerate-button",
                            color="primary",
                            className="w-100 mb-3",
                        ),
                        html.Div(
                            id="cutoff-info",
                            className="alert alert-info",
                            style={"margin-top": "20px"},
                        ),
                    ],
                    width=4,
                ),
                dbc.Col(
                    [
                        dcc.Graph(id="atom-visualization", style={"height": "500px"}),
                        dbc.Row(
                            [
                                dbc.Col(
                                    dcc.Graph(
                                        id="nef-plot-central",
                                        style={"height": "400px"},
                                    ),
                                    width=6,
                                ),
                                dbc.Col(
                                    dcc.Graph(
                                        id="cutoff-vs-position-central",
                                        style={"height": "400px"},
                                    ),
                                    width=6,
                                ),
                            ]
                        ),
                        dbc.Row(
                            [
                                dbc.Col(
                                    dcc.Graph(id="nef-plot", style={"height": "400px"}),
                                    width=6,
                                ),
                                dbc.Col(
                                    dcc.Graph(
                                        id="cutoff-vs-position",
                                        style={"height": "400px"},
                                    ),
                                    width=6,
                                ),
                            ]
                        ),
                    ],
                    width=8,
                ),
            ]
        ),
    ],
    fluid=True,
)


@app.callback(
    Output("random-seed", "data"),
    Input("regenerate-button", "n_clicks"),
    prevent_initial_call=True,
)
def regenerate_seed(n_clicks):
    """Generate a new random seed when button is clicked."""
    return np.random.randint(0, 100000)


@app.callback(
    Output("cutoff-curve-cache", "data"),
    [
        Input("num-atoms-slider", "value"),
        Input("max-neighbors-slider", "value"),
        Input("cutoff-width-slider", "value"),
        Input("weight-width-slider", "value"),
        Input("probe-spacing-slider", "value"),
        Input("host-cutoff-slider", "value"),
        Input("random-seed", "data"),
    ],
)
def compute_cutoff_curve(
    num_atoms,
    max_neighbors,
    cutoff_width,
    weight_width,
    probe_spacing,
    host_cutoff,
    seed,
):
    """Compute and cache the cutoff vs position curve."""
    y_positions = np.linspace(0, 10, 101)
    weight_width = None if weight_width == 0 else weight_width
    options = make_neighbor_options(host_cutoff)
    cutoffs_by_atom = compute_atom_cutoffs_vs_position(
        num_atoms,
        y_positions,
        seed,
        options,
        atom_indices=(CENTRAL_ATOM_INDEX, SPECIAL_ATOM_INDEX),
        num_neighbors_adaptive=max_neighbors,
        cutoff_width=cutoff_width,
        probe_spacing=probe_spacing,
        weight_width=weight_width,
        max_cutoff=GLOBAL_CUTOFF,
    )
    return {
        "y_positions": y_positions.tolist(),
        "cutoffs_special": cutoffs_by_atom[SPECIAL_ATOM_INDEX].tolist(),
        "cutoffs_central": cutoffs_by_atom[CENTRAL_ATOM_INDEX].tolist(),
    }


def make_nef_figure(
    probe_cutoffs,
    eff_num_neighbors,
    cutoff_weights,
    cutoff_value,
    max_neighbors,
    title,
):
    """Build the effective-num-neighbors-vs-probe-cutoff figure with overlay."""
    fig = go.Figure()

    # Cubic baseline matches the one used in get_gaussian_cutoff_weights.
    x = np.linspace(0, 1, len(probe_cutoffs))
    baseline = max_neighbors * x**3
    eff_plus_baseline = eff_num_neighbors + baseline

    fig.add_trace(
        go.Scatter(
            x=probe_cutoffs,
            y=eff_num_neighbors,
            mode="lines+markers",
            line=dict(color="rgba(0, 100, 0, 0.4)", width=2),
            marker=dict(color="darkgreen", size=8, line=dict(color="white", width=1)),
            name="Effective # Neighbors",
            yaxis="y",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=probe_cutoffs,
            y=eff_plus_baseline,
            mode="lines+markers",
            line=dict(color="rgba(200, 100, 0, 0.5)", width=2, dash="dot"),
            marker=dict(color="darkorange", size=6, line=dict(color="white", width=1)),
            name="Eff. # Neighbors + cubic baseline",
            yaxis="y",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=probe_cutoffs,
            y=cutoff_weights,
            mode="lines+markers",
            line=dict(color="rgba(200, 0, 200, 0.4)", width=2),
            marker=dict(color="purple", size=6, line=dict(color="white", width=1)),
            name="Gaussian Weights",
            yaxis="y2",
        )
    )

    fig.add_hline(
        y=max_neighbors,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Max N = {max_neighbors}",
        annotation_position="left",
        annotation=dict(xanchor="left", x=0.02, y=max_neighbors + 0.3),
    )

    fig.add_vline(
        x=cutoff_value,
        line_dash="dot",
        line_color="blue",
        annotation_text=f"Adaptive Cutoff = {cutoff_value:.2f} Å",
        annotation_position="top",
    )

    weights_max = float(max(cutoff_weights)) if len(cutoff_weights) else 1.0
    if weights_max <= 0:
        weights_max = 1.0

    fig.update_layout(
        title=title,
        xaxis_title="Probe Cutoff (Å)",
        yaxis=dict(title="Effective Number of Neighbors", side="left"),
        yaxis2=dict(
            title="Cutoff Weights",
            side="right",
            overlaying="y",
            range=[0, weights_max * 1.1],
        ),
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255, 255, 255, 0.8)",
        ),
        plot_bgcolor="rgba(240, 240, 240, 0.5)",
        height=400,
    )
    return fig


def make_cutoff_vs_y_figure(
    y_positions,
    cutoffs_vs_y,
    current_y,
    current_cutoff,
    title,
    line_color,
    marker_color,
    marker_symbol,
    marker_outline,
):
    """Build a cutoff-vs-y-position figure for one atom."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=y_positions,
            y=cutoffs_vs_y,
            mode="lines+markers",
            line=dict(color=line_color, width=2),
            marker=dict(color=marker_color, size=6, line=dict(color="white", width=1)),
            name="Cutoff vs Y Position",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[current_y],
            y=[current_cutoff],
            mode="markers",
            marker=dict(
                size=12,
                color=marker_color,
                symbol=marker_symbol,
                line=dict(color=marker_outline, width=2),
            ),
            name="Current Position",
            hovertemplate="<b>Current Position</b><br>Y: %{x:.2f} Å<br>Cutoff: %{y:.3f} Å<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Special Atom Y Position (Å)",
        yaxis_title="Adaptive Cutoff (Å)",
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="bottom",
            bgcolor="rgba(255, 255, 255, 0.8)",
        ),
        plot_bgcolor="rgba(240, 240, 240, 0.5)",
        height=400,
    )
    return fig


@app.callback(
    [
        Output("atom-visualization", "figure"),
        Output("nef-plot", "figure"),
        Output("cutoff-vs-position", "figure"),
        Output("nef-plot-central", "figure"),
        Output("cutoff-vs-position-central", "figure"),
        Output("cutoff-info", "children"),
    ],
    [
        Input("special-y-slider", "value"),
        Input("cutoff-curve-cache", "data"),
    ],
    [
        State("num-atoms-slider", "value"),
        State("max-neighbors-slider", "value"),
        State("cutoff-width-slider", "value"),
        State("weight-width-slider", "value"),
        State("probe-spacing-slider", "value"),
        State("host-cutoff-slider", "value"),
        State("random-seed", "data"),
    ],
)
def update_visualization(
    special_y,
    curve_cache,
    num_atoms,
    max_neighbors,
    cutoff_width,
    weight_width,
    probe_spacing,
    host_cutoff,
    seed,
):
    """Update the visualization based on slider values."""

    # Create atomic configuration with the current seed
    atoms = create_atom_configuration(num_atoms, special_y, seed=seed)
    positions = atoms.get_positions()
    options = make_neighbor_options(host_cutoff)
    weight_width = None if weight_width == 0 else weight_width

    # Compute adaptive cutoffs + per-probe data for the special atom.
    all_cutoffs, eff_num_neighbors, probe_cutoffs, cutoff_weights = (
        compute_adaptive_cutoff(
            atoms,
            options,
            num_neighbors_adaptive=max_neighbors,
            cutoff_width=cutoff_width,
            probe_spacing=probe_spacing,
            weight_width=weight_width,
            max_cutoff=GLOBAL_CUTOFF,
            atom_index=SPECIAL_ATOM_INDEX,
            return_all_cutoffs=True,
            return_weights=True,
        )
    )

    # Per-probe data for the central atom (cutoffs are identical across atoms).
    _, eff_num_neighbors_central, _, cutoff_weights_central = compute_adaptive_cutoff(
        atoms,
        options,
        num_neighbors_adaptive=max_neighbors,
        cutoff_width=cutoff_width,
        probe_spacing=probe_spacing,
        weight_width=weight_width,
        max_cutoff=GLOBAL_CUTOFF,
        atom_index=CENTRAL_ATOM_INDEX,
        return_all_cutoffs=True,
        return_weights=True,
    )

    cutoff_value = all_cutoffs[SPECIAL_ATOM_INDEX]
    cutoff_value_central = all_cutoffs[CENTRAL_ATOM_INDEX]

    # Create atom visualization
    fig_atoms = go.Figure()

    # Plot cutoff circles for all atoms
    theta = np.linspace(0, 2 * np.pi, 100)
    for i, (pos, cutoff) in enumerate(zip(positions, all_cutoffs)):
        circle_x = pos[0] + cutoff * np.cos(theta)
        circle_y = pos[1] + cutoff * np.sin(theta)

        # Emphasize the special atom because the curve and diagnostics track it.
        if i == len(positions) - 1:
            line_color = "rgba(255, 0, 0, 0.5)"
            line_width = 3
            trace_name = "Special Atom Cutoff"
            show_legend = True
            print("Special atom cutoff:", cutoff_value)
        elif i == 0:
            line_color = "rgba(0, 0, 255, 0.5)"
            line_width = 3
            trace_name = "Central Atom Cutoff"
            show_legend = True
            print("Central atom cutoff:", cutoff)
        else:
            line_color = "rgba(100, 100, 100, 0.2)"
            line_width = 1
            trace_name = None
            show_legend = False

        fig_atoms.add_trace(
            go.Scatter(
                x=circle_x,
                y=circle_y,
                mode="lines",
                line=dict(color=line_color, width=line_width, dash="dash"),
                name=trace_name,
                showlegend=show_legend,
                hoverinfo="skip",
            )
        )

    # Plot atoms
    # Central atom
    fig_atoms.add_trace(
        go.Scatter(
            x=[positions[0, 0]],
            y=[positions[0, 1]],
            mode="markers",
            marker=dict(
                size=20,
                color="red",
                symbol="circle",
                line=dict(color="darkred", width=2),
            ),
            name="Central Atom",
            text=["Central Atom"],
            hovertemplate="<b>%{text}</b><br>x: %{x:.2f}<br>y: %{y:.2f}<extra></extra>",
        )
    )

    # Random atoms
    if num_atoms > 1:
        fig_atoms.add_trace(
            go.Scatter(
                x=positions[1:num_atoms, 0],
                y=positions[1:num_atoms, 1],
                mode="markers",
                marker=dict(
                    size=15,
                    color="lightblue",
                    symbol="circle",
                    line=dict(color="darkblue", width=1),
                ),
                name="Random Atoms",
                text=[f"Atom {i + 1}" for i in range(num_atoms - 1)],
                hovertemplate="<b>%{text}</b><br>x: %{x:.2f}<br>y: %{y:.2f}<extra></extra>",
            )
        )

    # Special atom
    fig_atoms.add_trace(
        go.Scatter(
            x=[positions[-1, 0]],
            y=[positions[-1, 1]],
            mode="markers",
            marker=dict(
                size=18,
                color="gold",
                symbol="star",
                line=dict(color="orange", width=2),
            ),
            name="Special Atom",
            text=["Special Atom"],
            hovertemplate="<b>%{text}</b><br>x: %{x:.2f}<br>y: %{y:.2f}<extra></extra>",
        )
    )

    fig_atoms.update_layout(
        title="Atomic Configuration (Top View, z=0)",
        xaxis=dict(title="x (Å)", range=[-6, 6], scaleanchor="y", scaleratio=1),
        yaxis=dict(title="y (Å)", range=[-10, 10]),
        showlegend=True,
        legend=dict(
            x=0.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255, 255, 255, 0.8)",
        ),
        hovermode="closest",
        plot_bgcolor="rgba(240, 240, 240, 0.5)",
        height=500,
    )

    fig_nef = make_nef_figure(
        probe_cutoffs,
        eff_num_neighbors,
        cutoff_weights,
        cutoff_value,
        max_neighbors,
        title="Special Atom Effective Number of Neighbors vs Probe Cutoff",
    )

    fig_nef_central = make_nef_figure(
        probe_cutoffs,
        eff_num_neighbors_central,
        cutoff_weights_central,
        cutoff_value_central,
        max_neighbors,
        title="Central Atom Effective Number of Neighbors vs Probe Cutoff",
    )

    if curve_cache is None:
        fig_cutoff_pos = go.Figure()
        fig_cutoff_pos.update_layout(
            title="Special Atom Cutoff vs Y Position",
            xaxis_title="Special Atom Y Position (Å)",
            yaxis_title="Adaptive Cutoff (Å)",
        )
        fig_cutoff_pos_central = go.Figure()
        fig_cutoff_pos_central.update_layout(
            title="Central Atom Cutoff vs Special Atom Y Position",
            xaxis_title="Special Atom Y Position (Å)",
            yaxis_title="Adaptive Cutoff (Å)",
        )
    else:
        y_positions = np.array(curve_cache["y_positions"])
        cutoffs_vs_y = np.array(curve_cache["cutoffs_special"])
        cutoffs_vs_y_central = np.array(curve_cache["cutoffs_central"])

        fig_cutoff_pos = make_cutoff_vs_y_figure(
            y_positions,
            cutoffs_vs_y,
            current_y=special_y,
            current_cutoff=cutoff_value,
            title="Special Atom Cutoff vs Y Position",
            line_color="rgba(100, 0, 200, 0.6)",
            marker_color="gold",
            marker_symbol="star",
            marker_outline="orange",
        )

        fig_cutoff_pos_central = make_cutoff_vs_y_figure(
            y_positions,
            cutoffs_vs_y_central,
            current_y=special_y,
            current_cutoff=cutoff_value_central,
            title="Central Atom Cutoff vs Special Atom Y Position",
            line_color="rgba(0, 0, 200, 0.6)",
            marker_color="red",
            marker_symbol="circle",
            marker_outline="darkred",
        )

    # Info text
    info_text = html.Div(
        [
            html.H5("Current Configuration:", className="alert-heading"),
            html.P(
                [
                    html.Strong("Total atoms: "),
                    f"{num_atoms + 1} (1 central + {num_atoms - 1} random + 1 special)",
                    html.Br(),
                    html.Strong("Special atom position: "),
                    f"[0.0, {special_y:.1f}, 0.0]",
                    html.Br(),
                    html.Strong("Adaptive cutoff (special): "),
                    f"{cutoff_value:.3f} Å",
                    html.Br(),
                    html.Strong("Adaptive cutoff (central): "),
                    f"{cutoff_value_central:.3f} Å",
                    html.Br(),
                    html.Strong("Target neighbors: "),
                    f"{max_neighbors}",
                    html.Br(),
                    html.Strong("Host neighbor-list cutoff: "),
                    f"{host_cutoff:.1f} Å",
                ]
            ),
        ]
    )

    return (
        fig_atoms,
        fig_nef,
        fig_cutoff_pos,
        fig_nef_central,
        fig_cutoff_pos_central,
        info_text,
    )


def main():
    """Main entry point for the dashboard."""
    print("Starting Adaptive Cutoff Dashboard...")

    # Get port from environment variable (for deployment) or use default
    port = int(os.environ.get("PORT", 8050))
    host = os.environ.get("HOST", "0.0.0.0")

    print(f"Server running on: http://{host}:{port}")
    app.run(debug=False, host=host, port=port)


if __name__ == "__main__":
    main()
