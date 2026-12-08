"""Build the figures of the root README from local results (not in git).

Run from the repo root in the felstm environment, after the gyroid 3D workflow:
    python docs/figures/make_figures.py
Inputs: training/models/gyroid_3d/ (stress network), fe_lstm/results/gyroid_3d_tensile/ and
fe_lstm/results/specimen_with_holes_tensile/ (FE runs with the finite-difference tangent).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
NET = ROOT / "training/models/gyroid_3d/weights_scaler_3D/weights_scaler_stress"
FE = ROOT / "fe_lstm/results"
NAMES = ["Sxx", "Syy", "Szz", "Sxy", "Sxz", "Syz"]
LABELS = [r"$\sigma_{xx}$", r"$\sigma_{yy}$", r"$\sigma_{zz}$", r"$\sigma_{xy}$", r"$\sigma_{xz}$", r"$\sigma_{yz}$"]
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]


def training_figure():
    d = np.load(NET / "test_predictions.npz")
    yt, yp = d["y_true"], d["y_pred"]
    # test path with the widest stress range among those whose loading reverses
    span = (yt.max(axis=(1, 2)) - yt.min(axis=(1, 2)))
    reverses = np.array([np.any(np.diff(np.sign(np.diff(p[:, 0]))) != 0) for p in yt])
    k = int(np.argmax(np.where(reverses, span, 0)))
    hist = np.genfromtxt(NET / "history.csv", delimiter=",", names=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.4, 1]})
    ax = axes[0]
    inc = np.arange(1, yt.shape[1] + 1)
    for j in range(6):
        ax.plot(inc, yt[k, :, j], color=COLORS[j], lw=2, alpha=0.45)
        ax.plot(inc, yp[k, :, j], color=COLORS[j], lw=1.2, ls="--", label=LABELS[j])
    ax.plot([], [], color="gray", lw=2, alpha=0.45, label="micro-simulation")
    ax.plot([], [], color="gray", lw=1.2, ls="--", label="LSTM")
    ax.set(xlabel="increment", ylabel="homogenized stress [MPa]",
           title="Unseen test path (gyroid RVE, 6D strain loading)")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    ax = axes[1]
    ax.semilogy(hist["epoch"], hist["nmse"], "b--", lw=1, label="training")
    ax.semilogy(hist["epoch"], hist["val_nmse"], "r", lw=1, label="validation")
    ax.set(xlabel="epoch", ylabel="normalized MSE [%]", title="Training of the stress LSTM")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "training_stress_lstm.png", dpi=110)
    plt.close(fig)


def force_figure():
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for folder, label, style in [
        ("gyroid_3d_tensile", "gyroid RVE, networks trained in 2026", "-"),
        ("specimen_with_holes_tensile", "octet-truss RVE, thesis networks (2022)", "--"),
    ]:
        f = FE / folder / "RNN_specimen_with_holes_tensile_force_displacement.csv"
        if f.exists():
            d = np.genfromtxt(f, delimiter=",", names=True)
            ax.plot(d["ux_right"], d["reaction_fx_right"], style, lw=1.8, label=label)
    ax.set(xlabel="imposed displacement", ylabel="reaction force",
           title="FE-LSTM: tensile test on a specimen with holes")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fe_force_displacement.png", dpi=110)
    plt.close(fig)


def field_figure():
    import pyvista as pv

    pv.OFF_SCREEN = True
    f = sorted((FE / "gyroid_3d_tensile").glob("*.vtk"))[-1]
    m = pv.read(f)
    s = m.point_data["Stress"]
    vm = np.sqrt(0.5 * ((s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2)
                 + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))
    m.point_data["von Mises stress [MPa]"] = vm
    warped = m.warp_by_vector("Disp", factor=3.0)
    p = pv.Plotter(off_screen=True, window_size=(1400, 620))
    p.set_background("white")
    p.add_mesh(warped, scalars="von Mises stress [MPa]", cmap="turbo", show_edges=True,
               edge_color="#333333", line_width=0.3,
               scalar_bar_args={"vertical": False, "title_font_size": 22, "label_font_size": 18,
                                "color": "black", "position_x": 0.25, "width": 0.5})
    p.view_xy()
    p.camera.zoom(1.55)
    p.screenshot(OUT / "fe_von_mises.png")
    p.close()


if __name__ == "__main__":
    training_figure()
    force_figure()
    field_figure()
    print("figures written to", OUT)
