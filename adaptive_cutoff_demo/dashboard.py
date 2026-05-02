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
from metatrain.pet.modules.adaptive_cutoff import get_adaptive_cutoffs
from .utils import (
    atoms_to_tensors,
    compute_adaptive_cutoff,
    create_atom_configuration,
    compute_special_atom_cutoffs_vs_position,
)


# Global configuration
GLOBAL_CUTOFF = 7.0
SPECIAL_ATOM_INDEX = -1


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
                            max=32,
                            step=1,
                            value=8,
                            marks={i: str(i) for i in range(1, 8,)}|{i: str(i) for i in range(8,32,4)},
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
                            max=16,
                            step=0.25,
                            value=2.0,
                            marks={i: str(i) for i in range(0, 16, 2)},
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
                            value=0.2,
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
    nl_cutoff = host_cutoff if host_cutoff + 1e-9 < GLOBAL_CUTOFF else None
    special_cutoffs = []
    central_cutoffs = []
    for y in y_positions:
        atoms = create_atom_configuration(num_atoms, float(y), seed=seed)
        _, centers, edge_distances, _, num_nodes = atoms_to_tensors(atoms, options)
        rbar = get_adaptive_cutoffs(
            centers,
            edge_distances,
            max_neighbors,
            num_nodes,
            max_cutoff=GLOBAL_CUTOFF,
            cutoff_width=cutoff_width,
            nl_cutoff=nl_cutoff,
        )
        #special_cutoffs.append(rbar[SPECIAL_ATOM_INDEX].item())
        central_cutoffs.append(rbar[0].item())
    cutoffs_vs_y = compute_special_atom_cutoffs_vs_position(
        num_atoms,
        y_positions,
        seed,
        options,
        special_atom_idx=0, #SPECIAL_ATOM_INDEX,
        num_neighbors_adaptive=max_neighbors,
        cutoff_width=cutoff_width,
        probe_spacing=probe_spacing,
        weight_width=weight_width,
        max_cutoff=GLOBAL_CUTOFF,
    )
    
    return {
        "y_positions": y_positions.tolist(),
        "central_cutoffs_old": cutoffs_vs_y,
        "central_cutoffs": central_cutoffs,
    }


@app.callback(
    [
        Output("atom-visualization", "figure"),
        Output("nef-plot", "figure"),
        Output("cutoff-vs-position", "figure"),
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

    # Diagnostic curves (n(r) and Gaussian weights) from the legacy grid-based
    # implementation, used for the NEF panel only.
    _, eff_num_neighbors, probe_cutoffs, cutoff_weights = compute_adaptive_cutoff(
        atoms,
        options,
        num_neighbors_adaptive=max_neighbors,
        cutoff_width=cutoff_width,
        probe_spacing=probe_spacing,
        weight_width=weight_width,
        max_cutoff=GLOBAL_CUTOFF,
        atom_index=0, #SPECIAL_ATOM_INDEX,
        return_all_cutoffs=True,
        return_weights=True,
    )

    # Actual per-atom cutoffs via bisection on n_total(r) = num_neighbors_adaptive.
    _, centers, edge_distances, _, num_nodes = atoms_to_tensors(atoms, options)
    nl_cutoff = host_cutoff if host_cutoff + 1e-9 < GLOBAL_CUTOFF else None
    all_cutoffs = (
        get_adaptive_cutoffs(
            centers,
            edge_distances,
            max_neighbors,
            num_nodes,
            max_cutoff=GLOBAL_CUTOFF,
            cutoff_width=cutoff_width,
            nl_cutoff=nl_cutoff,
        )
        .detach()
        .cpu()
        .numpy()
    )
    cutoff_value = float(all_cutoffs[0]) # SPECIAL_ATOM_INDEX])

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
            trace_name = "C Atom Cutoff"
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

    # Create effective number of neighbors plot with dual y-axis
    fig_nef = go.Figure()
    baseline = max_neighbors * (probe_cutoffs/GLOBAL_CUTOFF)**3

    # Primary y-axis: Effective number of neighbors
    fig_nef.add_trace(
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

    # Primary y-axis: Effective number of neighbors
    fig_nef.add_trace(
        go.Scatter(
            x=probe_cutoffs,
            y=eff_num_neighbors+baseline,
            line_dash="dash",
            line=dict(color="rgba(0, 100, 0, 0.4)", width=2),
            name="Effective # Neighbors + Baseline",
            yaxis="y",
        )
    )

    # Secondary y-axis: Cutoff weights
    fig_nef.add_trace(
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

    # Add horizontal line for max_neighbors
    fig_nef.add_hline(
        y=max_neighbors,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Max N = {max_neighbors}",
        annotation_position="left",
        annotation=dict(xanchor="left", x=0.02, y=max_neighbors + 0.3),
    )

    # Add vertical line for adaptive cutoff
    fig_nef.add_vline(
        x=cutoff_value,
        line_dash="dot",
        line_color="blue",
        annotation_text=f"Adaptive Cutoff = {cutoff_value:.2f} Å",
        annotation_position="top",
    )

    fig_nef.update_layout(
        title="Central Atom Effective Number of Neighbors vs Probe Cutoff",
        xaxis_title="Probe Cutoff (Å)",
        yaxis=dict(
            title="Effective Number of Neighbors",
            side="left",
        ),
        yaxis2=dict(
            title="Cutoff Weights",
            side="right",
            overlaying="y",
            range=[0, max(cutoff_weights) * 1.1],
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

    # Get cached cutoff vs position curve
    if curve_cache is None:
        # Return empty figure if cache is not ready
        fig_cutoff_pos = go.Figure()
        fig_cutoff_pos.update_layout(
            title="Special Atom Cutoff vs Y Position",
            xaxis_title="Y Position (Å)",
            yaxis_title="Adaptive Cutoff (Å)",
        )
    else:
        y_positions = np.array(curve_cache["y_positions"])
        cutoffs_vs_y = np.array(curve_cache["central_cutoffs_old"])
        central_curve = np.array(curve_cache["central_cutoffs"])

        # Create cutoff vs position plot
        fig_cutoff_pos = go.Figure()

        fig_cutoff_pos.add_trace(
            go.Scatter(
                x=y_positions,
                y=cutoffs_vs_y,
                mode="lines+markers",
                line=dict(color="rgba(100, 0, 200, 0.6)", width=2),
                marker=dict(color="purple", size=6, line=dict(color="white", width=1)),
                name="Cutoff vs Y Position (old)",
            )
        )

        fig_cutoff_pos.add_trace(
            go.Scatter(
                x=y_positions,
                y=central_curve,
                mode="lines+markers",
                line=dict(color="rgba(0, 100, 200, 0.6)", width=2),
                marker=dict(
                    color="royalblue", size=6, line=dict(color="white", width=1)
                ),
                name="Central Atom Cutoff",
            )
        )

        fig_cutoff_pos.add_trace(
            go.Scatter(
                x=[special_y],
                y=[cutoff_value],
                mode="markers",
                marker=dict(
                    size=12,
                    color="gold",
                    symbol="star",
                    line=dict(color="orange", width=2),
                ),
                name="Current Position",
                hovertemplate="<b>Current Position</b><br>Y: %{x:.2f} Å<br>Cutoff: %{y:.3f} Å<extra></extra>",
            )
        )

        fig_cutoff_pos.update_layout(
            title="Central Atom Cutoff vs Special atom Y Position",
            xaxis_title="Y Position (Å)",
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
                    html.Strong("Adaptive cutoff: "),
                    f"{cutoff_value:.3f} Å",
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

    return fig_atoms, fig_nef, fig_cutoff_pos, info_text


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
