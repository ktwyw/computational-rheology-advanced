"""Generate the 2-panel hero animated GIF for README.md (docs/images/wake_and_hysteresis.gif).

Left panel (a):  Confined cylinder 2D streamlines & birefringent wake normal-stress field
                 tau_xx(x, y) sweeping Deborah number De from 0.08 to 0.95 (Chapter 7, Table 9.1).
Right panel (b): Real-time tracing of the FENE-LS conformational hysteresis loop during
                 uniaxial stretch (0 <= t <= 3) and relaxation (3 < t <= 6) vs. single-valued
                 FENE-P (Chapter 11).
"""

from __future__ import annotations

import sys
from pathlib import Path
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import op_computational_rheology as opcr


def main() -> None:
    opcr.set_plot_style()
    out_dir = ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_gif = out_dir / "wake_and_hysteresis.gif"

    # Precompute 2D streamlines once (kinematics) and tau_xx fields across De schedule
    n_frames = 36
    # Sweep De up from 0.08 to 0.95 (26 frames) and hold/ease near peak (10 frames)
    de_up = np.linspace(0.08, 0.95, 26)
    de_hold = np.array([0.95, 0.95, 0.95, 0.92, 0.85, 0.73, 0.58, 0.40, 0.22, 0.08])
    de_sched = np.concatenate([de_up, de_hold])

    base_flow = opcr.confined_cylinder_flow_and_birefringence_2d(
        de=0.90, beta=0.59, nx=150, ny=84
    )
    tau_frames = []
    cd_frames = []
    for de_val in de_sched:
        f2d = opcr.confined_cylinder_flow_and_birefringence_2d(
            de=float(de_val), beta=0.59, nx=150, ny=84
        )
        tau_frames.append(np.nan_to_num(f2d["tau_xx"], nan=0.0))
        cd_frames.append(float(opcr.cylinder_drag_benchmark_model(np.array([de_val]), beta=0.59)[0]))

    vmax_tau = 2.05

    # Precompute FENE-LS vs FENE-P uniaxial stretch-then-relaxation trajectory
    fp = opcr.fene_p_uniaxial_hysteresis(eps_dot=2.0, b=100.0, t_stretch=3.0, t_relax=3.0, dt=0.005)
    fls = opcr.fene_ls_uniaxial_hysteresis(eps_dot=2.0, b=100.0, t_stretch=3.0, t_relax=3.0, dt=0.005)
    idx_sw = int(fls["idx_switch"])
    n_tot = len(fls["t"]) - 1

    # Map animation frames across stretch (frames 0..17), turnaround pause (18..20), relaxation (21..35)
    t_indices = np.concatenate(
        [
            np.linspace(0, idx_sw, 18, dtype=int),
            np.full(3, idx_sw, dtype=int),
            np.linspace(idx_sw, n_tot, 15, dtype=int),
        ]
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, 4.15), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.17, top=0.88, wspace=0.37)

    # --- Static setup for Left Panel (a): Confined cylinder flow ---
    opcr.panel_label(ax1, "a", dx_pt=-22.0, dy_pt=6.0)
    opcr.style_flow_axes(ax1)
    pcm = ax1.pcolormesh(
        base_flow["X"],
        base_flow["Y"],
        tau_frames[0],
        shading="auto",
        cmap="inferno",
        vmin=0.0,
        vmax=vmax_tau,
    )
    ax1.streamplot(
        base_flow["x"],
        base_flow["y"],
        base_flow["U"],
        base_flow["V"],
        color="white",
        linewidth=0.72,
        density=0.78,
        arrowsize=0.72,
    )
    th_full = np.linspace(0.0, 2.0 * np.pi, 120)
    ax1.fill(np.cos(th_full), np.sin(th_full), color="#E6E6E6", zorder=5)
    ax1.plot(np.cos(th_full), np.sin(th_full), color=opcr.INK, lw=1.5, zorder=6)
    ax1.axhline(2.0, color=opcr.INK, lw=2.0, zorder=6)
    ax1.axhline(-2.0, color=opcr.INK, lw=2.0, zorder=6)
    ax1.set_aspect("equal")
    ax1.set_xlim(-2.1, 5.0)
    ax1.set_ylim(-2.0, 2.0)
    ax1.set_xlabel("Streamwise coordinate $x / R$ (-)")
    ax1.set_ylabel("Channel $y / R$ (-)")
    cbar = opcr.add_field_colorbar(ax1, pcm, label=r"Wake stress $\tau_{xx}$ (-)", size=0.038, pad=0.03)
    cbar.set_ticks([0.0, 0.5, 1.0, 1.5, 2.0])
    title1 = ax1.set_title(rf"Confined cylinder wake: $De = {de_sched[0]:.2f}$, $C_d = {cd_frames[0]:.1f}$")

    # --- Static setup for Right Panel (b): FENE-LS conformational hysteresis ---
    opcr.panel_label(ax2, "b", dx_pt=-22.0, dy_pt=6.0)
    ax2.plot(
        fp["tr_A"],
        fp["tau_diff"],
        "--",
        color=opcr.GREY_DARK,
        lw=1.35,
        label="FENE-P (no hysteresis)",
    )
    # Faint guide track of full FENE-LS loop
    ax2.plot(fls["tr_A"], fls["tau_diff"], "-", color=opcr.GREY_LIGHT, lw=1.0, zorder=1)
    poly_loop = Polygon(
        np.column_stack([fls["tr_A"][:2], fls["tau_diff"][:2]]),
        closed=True,
        facecolor=opcr.OKABE_ITO["orange"],
        alpha=0.0,
        lw=0,
        zorder=2,
    )
    ax2.add_patch(poly_loop)
    (line_stretch,) = ax2.plot([], [], "-", color=opcr.OKABE_ITO["red"], lw=2.2, zorder=3, label="FENE-LS stretch")
    (line_relax,) = ax2.plot([], [], "-", color=opcr.OKABE_ITO["blue"], lw=2.2, zorder=3, label="FENE-LS relaxation")
    ax2.plot(
        [fls["tr_A"][idx_sw]],
        [fls["tau_diff"][idx_sw]],
        "D",
        ms=5.2,
        mfc="white",
        mec=opcr.INK,
        mew=1.3,
        zorder=5,
    )
    (pt_fls,) = ax2.plot(
        [], [], "o", ms=6.8, mfc=opcr.OKABE_ITO["red"], mec="white", mew=1.1, zorder=6
    )
    (pt_fp,) = ax2.plot(
        [], [], "o", ms=5.4, mfc="white", mec=opcr.INK, mew=1.3, zorder=5
    )
    ax2.set_xlim(0.0, 77.0)
    ax2.set_ylim(-10.0, 315.0)
    ax2.set_xlabel(r"Mean-square stretch $\mathrm{tr}(\mathbf{A})$ (-)")
    ax2.set_ylabel(r"Extensional stress $(\tau_{xx} - \tau_{yy}) / G_0$ (-)")
    ax2.legend(loc="upper left", fontsize=7.8)
    title2 = ax2.set_title(r"FENE-LS hysteresis: stretch $t / \lambda = 0.00$")

    def update(frame_idx: int):
        de_val = de_sched[frame_idx]
        cd_val = cd_frames[frame_idx]
        pcm.set_array(tau_frames[frame_idx].ravel())
        title1.set_text(rf"Confined cylinder wake: $De = {de_val:.2f}$, $C_d = {cd_val:.1f}$")

        k = int(t_indices[frame_idx])
        t_now = float(fls["t"][k])
        if k <= idx_sw:
            line_stretch.set_data(fls["tr_A"][: k + 1], fls["tau_diff"][: k + 1])
            line_relax.set_data([], [])
            poly_loop.set_alpha(0.0)
            pt_fls.set_markerfacecolor(opcr.OKABE_ITO["red"])
            phase = "stretch" if k < idx_sw else "cessation"
        else:
            line_stretch.set_data(fls["tr_A"][: idx_sw + 1], fls["tau_diff"][: idx_sw + 1])
            line_relax.set_data(fls["tr_A"][idx_sw : k + 1], fls["tau_diff"][idx_sw : k + 1])
            pts_xy = np.column_stack([fls["tr_A"][: k + 1], fls["tau_diff"][: k + 1]])
            poly_loop.set_xy(pts_xy)
            poly_loop.set_alpha(0.16)
            pt_fls.set_markerfacecolor(opcr.OKABE_ITO["blue"])
            phase = "relaxation"

        pt_fls.set_data([fls["tr_A"][k]], [fls["tau_diff"][k]])
        pt_fp.set_data([fp["tr_A"][k]], [fp["tau_diff"][k]])
        title2.set_text(rf"FENE-LS ({phase}): $t / \lambda = {t_now:.2f}$")
        return pcm, title1, line_stretch, line_relax, poly_loop, pt_fls, pt_fp, title2

    anim = FuncAnimation(fig, update, frames=n_frames, interval=110, blit=False)
    anim.save(out_gif, writer=PillowWriter(fps=9), dpi=105)
    plt.close(fig)
    print(f"Saved {out_gif.relative_to(ROOT)} ({out_gif.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
