"""Generate the three compact Josey 2024 animated GIFs for README.md and docs/intro.md.

1. docs/images/wake_and_hysteresis.gif (Hero, Parts III-IV, Chapters 7 & 11):
   Left:  Schematic confined-cylinder streamlines & 1D-ODE wake normal-stress field
          tau_xx(x, y) sweeping Deborah number De from 0.08 to 0.95.
   Right: Real-time tracing of the exact 3D FENE Brownian-dynamics clockwise
          hysteresis loop during uniaxial stretch and relaxation vs. FENE-P.

2. docs/images/p_adaptive_sem_layer.gif (Parts II-III, Chapters 5 & 10):
   Left:  8-element p-adaptive SEM resolving a sharp De = 0.04 inflow relaxation layer.
   Right: Live elementwise true L2 error vs. enriched (p_k + 2) SUPG-EE indicator bars
          (theta_eff ~= 1.0) highlighting each marked element before p-enrichment.

3. docs/images/lbm_waters_king_waves.gif (Part IV, Chapter 12):
   Left:  Live cross-channel viscoelastic D2Q9 LBM profiles u_x(y, t) and N_1(y, t)
          surging past steady Poiseuille velocity during elastic shear-wave start-up.
   Right: Centerline velocity u_c(t) / u_{c,inf} tracing the exact Waters & King (1970)
          analytical continuum overshoot vs. an overdamped (lambda = 30) reference.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.patches import Polygon
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import computational_rheology_advanced as cra  # noqa: E402


def _capture_rgb(fig: plt.Figure) -> Image.Image:
    """Render a Matplotlib figure canvas directly to a PIL RGB image."""
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[:, :, :3].copy(), mode="RGB")


def _save_gif(
    frames: list[Image.Image],
    out_path: Path,
    *,
    frame_ms: int = 110,
    hold_ms: int = 1400,
    colors: int = 128,
) -> None:
    """Quantize RGB frames to a shared MEDIANCUT palette and save a compact looping GIF."""
    sample_idx = sorted({0, len(frames) // 3, (2 * len(frames)) // 3, len(frames) - 1})
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(sample_idx)))
    for row, idx in enumerate(sample_idx):
        strip.paste(frames[idx], (0, row * h))
    master_pal = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal_frames = [fr.quantize(palette=master_pal, dither=Image.Dither.NONE) for fr in frames]
    durations = [frame_ms] * len(pal_frames)
    durations[-1] = hold_ms
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path.relative_to(ROOT)} ({out_path.stat().st_size // 1024} KB, {len(frames)} frames)")


def _barycentric_eval(x_nodes: np.ndarray, y_nodes: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Evaluate the Lagrange polynomial interpolating (x_nodes, y_nodes) stably on x_eval."""
    n = len(x_nodes)
    w = np.ones(n, dtype=float)
    for j in range(n):
        diff = x_nodes[j] - np.delete(x_nodes, j)
        w[j] = 1.0 / np.prod(diff)
    out = np.empty_like(x_eval, dtype=float)
    for idx, xv in enumerate(x_eval):
        d = xv - x_nodes
        hit = np.where(np.abs(d) < 1e-14)[0]
        if len(hit) > 0:
            out[idx] = y_nodes[hit[0]]
        else:
            terms = w / d
            out[idx] = float(np.dot(terms, y_nodes) / np.sum(terms))
    return out


def build_wake_and_hysteresis(out_gif: Path) -> None:
    """Hero GIF (Chapters 7 & 11): cylinder wake schematic + 3D FENE BD hysteresis."""
    cra.use_style()
    de_sched = np.linspace(0.08, 0.95, 33)
    n_frames = len(de_sched)

    base_flow = cra.confined_cylinder_flow_and_birefringence_2d(
        de=0.90, beta=0.59, nx=150, ny=84
    )
    tau_frames = []
    cd_frames = []
    for de_val in de_sched:
        f2d = cra.confined_cylinder_flow_and_birefringence_2d(
            de=float(de_val), beta=0.59, nx=150, ny=84
        )
        tau_frames.append(np.nan_to_num(f2d["tau_xx"], nan=0.0))
        cd_frames.append(float(cra.cylinder_drag_rational_fit(np.array([de_val]), beta=0.59)[0]))

    fp = cra.fene_p_uniaxial_hysteresis(eps_dot=2.0, b=100.0, t_stretch=3.0, t_relax=3.0, dt=0.005)
    fbd = cra.fene_bd_uniaxial_hysteresis(
        eps_dot=2.0, b=100.0, t_stretch=3.0, t_relax=3.0, dt=0.005, n_dumbbells=4000, seed=42
    )
    idx_sw = int(fbd["idx_switch"])
    n_tot = len(fbd["t"]) - 1

    t_indices = np.concatenate(
        [
            np.linspace(0, idx_sw, 17, dtype=int),
            np.full(2, idx_sw, dtype=int),
            np.linspace(idx_sw, n_tot, n_frames - 19, dtype=int),
        ]
    )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, 4.1), dpi=100, gridspec_kw={"width_ratios": [1.22, 1.0]}, layout="none"
    )
    fig.subplots_adjust(left=0.068, right=0.98, bottom=0.155, top=0.88, wspace=0.38)

    # Left panel (a): Schematic confined cylinder + 1D wake ODE
    cra.panel_label(ax1, "a", dx_pt=-22.0, dy_pt=6.0)
    cra.style_flow_axes(ax1)
    pcm = ax1.pcolormesh(
        base_flow["X"],
        base_flow["Y"],
        tau_frames[0],
        shading="auto",
        cmap="josey2024",
        vmin=0.0,
        vmax=1.60,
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
    ax1.fill(np.cos(th_full), np.sin(th_full), color="#e6ecf0", zorder=5)
    ax1.plot(np.cos(th_full), np.sin(th_full), color=cra.INK, lw=1.5, zorder=6)
    ax1.axhline(2.0, color=cra.INK, lw=2.0, zorder=6)
    ax1.axhline(-2.0, color=cra.INK, lw=2.0, zorder=6)
    ax1.set_aspect("equal")
    ax1.set_xlim(-2.1, 5.0)
    ax1.set_ylim(-2.0, 2.0)
    ax1.set_xlabel("Streamwise coordinate $x / R$ (-)")
    ax1.set_ylabel("Channel $y / R$ (-)")
    cbar = cra.add_field_colorbar(ax1, pcm, label=r"Schematic wake $\tau_{xx}$ (-)", size=0.038, pad=0.03)
    cbar.set_ticks([0.0, 0.5, 1.0, 1.5])
    title1 = ax1.set_title("")

    # Right panel (b): Exact 3D FENE BD hysteresis vs FENE-P
    cra.panel_label(ax2, "b", dx_pt=-22.0, dy_pt=6.0)
    ax2.plot(
        fp["tr_A"],
        fp["tau_diff"],
        "--",
        color=cra.GREY_DARK,
        lw=1.45,
        label="FENE-P (pre-averaged)",
    )
    ax2.plot(fbd["tr_A"], fbd["tau_diff"], "-", color=cra.GREY_LIGHT, lw=1.0, zorder=1)
    poly_loop = Polygon(
        np.column_stack([fbd["tr_A"][:2], fbd["tau_diff"][:2]]),
        closed=True,
        facecolor=cra.COLORS["apricot"],
        alpha=0.0,
        lw=0,
        zorder=2,
    )
    ax2.add_patch(poly_loop)
    (line_stretch,) = ax2.plot([], [], "-", color=cra.COLORS["crimson"], lw=2.1, zorder=3, label="3D FENE BD stretch")
    (line_relax,) = ax2.plot([], [], "-", color=cra.COLORS["cobalt"], lw=2.1, zorder=3, label="3D FENE BD relaxation")
    ax2.plot(
        [fbd["tr_A"][idx_sw]],
        [fbd["tau_diff"][idx_sw]],
        "D",
        ms=5.2,
        mfc="white",
        mec=cra.INK,
        mew=1.3,
        zorder=5,
    )
    (pt_fbd,) = ax2.plot([], [], "o", ms=6.8, mfc=cra.COLORS["crimson"], mec="white", mew=1.1, zorder=6)
    (pt_fp,) = ax2.plot([], [], "o", ms=5.4, mfc="white", mec=cra.INK, mew=1.3, zorder=5)
    ax2.set_xlim(0.0, float(np.max(fp["tr_A"]) * 1.06))
    ax2.set_ylim(-10.0, float(max(np.max(fbd["tau_diff"]), np.max(fp["tau_diff"])) * 1.08))
    ax2.set_xlabel(r"Mean-square stretch $\mathrm{tr}(\mathbf{A})$ (-)")
    ax2.set_ylabel(r"Extensional stress $(\tau_{xx} - \tau_{yy}) / G_0$ (-)")
    ax2.legend(loc="upper left", fontsize=7.6)
    title2 = ax2.set_title("")

    frames: list[Image.Image] = []
    for frame_idx in range(n_frames):
        de_val = de_sched[frame_idx]
        cd_val = cd_frames[frame_idx]
        pcm.set_array(tau_frames[frame_idx].ravel())
        title1.set_text(rf"Wake schematic: $De = {de_val:.2f}$ (Table 9.1 fit $C_d = {cd_val:.1f}$)")

        k = int(t_indices[frame_idx])
        t_now = float(fbd["t"][k])
        if k <= idx_sw:
            line_stretch.set_data(fbd["tr_A"][: k + 1], fbd["tau_diff"][: k + 1])
            line_relax.set_data([], [])
            poly_loop.set_alpha(0.0)
            pt_fbd.set_markerfacecolor(cra.COLORS["crimson"])
            phase = "stretch" if k < idx_sw else "cessation"
        else:
            line_stretch.set_data(fbd["tr_A"][: idx_sw + 1], fbd["tau_diff"][: idx_sw + 1])
            line_relax.set_data(fbd["tr_A"][idx_sw : k + 1], fbd["tau_diff"][idx_sw : k + 1])
            pts_xy = np.column_stack([fbd["tr_A"][: k + 1], fbd["tau_diff"][: k + 1]])
            poly_loop.set_xy(pts_xy)
            poly_loop.set_alpha(0.32)
            pt_fbd.set_markerfacecolor(cra.COLORS["cobalt"])
            phase = "relaxation"

        pt_fbd.set_data([fbd["tr_A"][k]], [fbd["tau_diff"][k]])
        pt_fp.set_data([fp["tr_A"][k]], [fp["tau_diff"][k]])
        title2.set_text(rf"3D FENE BD ({phase}): $t / \lambda_H = {t_now:.2f}$")
        frames.append(_capture_rgb(fig))

    plt.close(fig)
    _save_gif(frames, out_gif, frame_ms=110, hold_ms=1400, colors=128)


def build_p_adaptive_sem_layer(out_gif: Path) -> None:
    """GIF 2 (Chapters 5 & 10): 8-element p-adaptive SEM on a sharp De = 0.04 inflow layer."""
    cra.use_style()
    de_layer = 0.04
    edges = np.linspace(0.0, 1.0, 9)
    n_elem = len(edges) - 1
    src_fn = lambda x: np.ones_like(x)
    ex_fn = lambda x: 1.0 - np.exp(-x / de_layer)

    hist = cra.p_adaptive_sem_loop(
        edges,
        de=de_layer,
        source_fn=src_fn,
        exact_fn=ex_fn,
        initial_order=1,
        n_adapt_steps=7,
        refine_fraction=0.5,
    )
    unif4 = cra.solve_multi_element_sem_stress(
        edges, [4] * n_elem, de=de_layer, source_fn=src_fn, exact_fn=ex_fn
    )
    unif4_err = float(unif4["global_true_error"])
    unif4_dofs = int(unif4["total_dof"])

    # Precompute piecewise polynomial curves and elementwise errors for each step
    step_records = []
    for rec in hist:
        orders = list(rec["poly_orders"])
        x_elems = rec["x_elements"]
        tau_elems = rec["tau_elements"]
        x_curve_parts = []
        y_curve_parts = []
        x_nodes_all = []
        y_nodes_all = []
        for k in range(n_elem):
            xk = np.asarray(x_elems[k], dtype=float)
            yk = np.asarray(tau_elems[k], dtype=float)
            x_fine_k = np.linspace(edges[k], edges[k + 1], 45)
            y_fine_k = _barycentric_eval(xk, yk, x_fine_k)
            x_curve_parts.append(x_fine_k)
            y_curve_parts.append(y_fine_k)
            x_nodes_all.append(xk)
            y_nodes_all.append(yk)
        step_records.append(
            {
                "orders": orders,
                "dofs": int(rec["total_dof"]),
                "true_glob": float(rec["global_true_error"]),
                "est_glob": float(rec["global_est_error"]),
                "theta": float(rec["effectivity_index"]),
                "elem_true": np.asarray(rec["err_true_k"], dtype=float),
                "elem_est": np.asarray(rec["eta_k"], dtype=float),
                "x_curve": np.concatenate(x_curve_parts),
                "y_curve": np.concatenate(y_curve_parts),
                "x_nodes": np.concatenate(x_nodes_all),
                "y_nodes": np.concatenate(y_nodes_all),
            }
        )

    # Identify marked elements between consecutive steps
    marked_lists: list[list[int]] = []
    for s in range(len(step_records) - 1):
        diff = [
            k for k in range(n_elem) if step_records[s + 1]["orders"][k] > step_records[s]["orders"][k]
        ]
        marked_lists.append(diff)
    marked_lists.append([])

    x_ex_fine = np.linspace(0.0, 1.0, 500)
    y_ex_fine = ex_fn(x_ex_fine)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, 4.1), dpi=100, gridspec_kw={"width_ratios": [1.14, 1.0]}, layout="none"
    )
    fig.subplots_adjust(left=0.072, right=0.98, bottom=0.155, top=0.87, wspace=0.28)

    elem_idx = np.arange(1, n_elem + 1)
    bar_w = 0.36
    frames: list[Image.Image] = []

    # Build frame schedule: for each step show (solve frame) + (marking frame before next upgrade)
    schedule: list[tuple[int, bool]] = []
    for s in range(len(step_records)):
        schedule.append((s, False))
        if s < len(step_records) - 1:
            schedule.append((s, True))

    for step_idx, show_mark in schedule:
        rec = step_records[step_idx]
        marked = marked_lists[step_idx] if show_mark else []
        orders = rec["orders"]

        # --- Left panel (a): Inflow boundary layer & element p-distribution ---
        ax1.clear()
        cra.panel_label(ax1, "a", dx_pt=-22.0, dy_pt=6.0)
        ax1.axvspan(0.0, 2.0 * de_layer, color=cra.COLORS["ice"], alpha=0.55, lw=0, label=r"Layer $2\,De = 0.08$")
        for mk in marked:
            ax1.axvspan(edges[mk], edges[mk + 1], color=cra.COLORS["peach"], alpha=0.55, lw=0)
        for edge in edges[1:-1]:
            ax1.axvline(edge, color=cra.GREY_LIGHT, ls="--", lw=0.85, zorder=1)
        ax1.plot(x_ex_fine, y_ex_fine, "-", color=cra.INK, lw=1.75, zorder=3, label=r"Exact $1 - e^{-x/De}$")
        ax1.plot(rec["x_curve"], rec["y_curve"], "-", color=cra.COLORS["crimson"], lw=1.85, zorder=4, label="Adaptive SEM")
        ax1.plot(
            rec["x_nodes"],
            rec["y_nodes"],
            "o",
            ms=3.8,
            mfc="white",
            mec=cra.COLORS["cobalt"],
            mew=1.15,
            zorder=5,
            label="GLL nodes",
        )
        for k in range(n_elem):
            xm = 0.5 * (edges[k] + edges[k + 1])
            is_hi = orders[k] > 1 or k in marked
            fc = cra.COLORS["peach"] if k in marked else ("#e8f3f8" if orders[k] > 1 else "white")
            ec = cra.COLORS["crimson"] if k in marked else (cra.COLORS["cobalt"] if orders[k] > 1 else cra.GREY_LIGHT)
            tc = cra.COLORS["crimson"] if is_hi else cra.GREY_DARK
            ax1.text(
                xm,
                0.08,
                f"$p={orders[k]}$",
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold" if is_hi else "normal",
                color=tc,
                bbox=dict(boxstyle="round,pad=0.18", facecolor=fc, edgecolor=ec, lw=0.85),
                zorder=6,
            )
        ax1.set_xlim(0.0, 1.0)
        ax1.set_ylim(-0.08, 1.18)
        ax1.set_xlabel("Streamline coordinate $x / L$ (-)")
        ax1.set_ylabel(r"Extra-stress $\tau(x) / \tau_0$ (-)")
        phase_str = "mark max error" if show_mark else f"step {step_idx}"
        ax1.set_title(rf"$p$-adaptive SEM ($De = 0.04$, {phase_str}, {rec['dofs']} DOFs)")
        ax1.legend(loc="center right", fontsize=7.3)

        # --- Right panel (b): Elementwise true vs SUPG-EE indicator bars ---
        ax2.clear()
        cra.panel_label(ax2, "b", dx_pt=-22.0, dy_pt=6.0)
        for mk in marked:
            ax2.axvspan(mk + 1 - 0.48, mk + 1 + 0.48, color=cra.COLORS["peach"], alpha=0.55, lw=0)
        ax2.bar(
            elem_idx - 0.5 * bar_w,
            np.maximum(rec["elem_true"], 1e-8),
            width=bar_w,
            color=cra.COLORS["cobalt"],
            edgecolor=cra.INK,
            linewidth=0.65,
            label=r"True $\|e_k\|_{0,K_k}$",
            zorder=3,
        )
        ax2.bar(
            elem_idx + 0.5 * bar_w,
            np.maximum(rec["elem_est"], 1e-8),
            width=bar_w,
            color=cra.COLORS["coral"],
            edgecolor=cra.INK,
            linewidth=0.65,
            label=r"SUPG-EE $\eta_k$ ($p_k+2$)",
            zorder=3,
        )
        ax2.axhline(
            unif4_err,
            color=cra.GREY_DARK,
            ls=":",
            lw=1.15,
            label=rf"Uniform $p=4$ ({unif4_dofs} DOFs)",
            zorder=4,
        )
        ax2.set_yscale("log")
        ax2.set_xlim(0.4, n_elem + 0.6)
        ax2.set_ylim(2e-8, 6e-1)
        ax2.set_xticks(elem_idx)
        ax2.set_xlabel("Spectral element index $k$ (-)")
        ax2.set_ylabel(r"Element $L_2$ stress error (-)")
        ax2.set_title(
            rf"Enriched SUPG-EE: $\|e\|_{{L_2}} = {rec['true_glob']:.2e}$ ($\theta_{{\mathrm{{eff}}}} = {rec['theta']:.3f}$)"
        )
        ax2.legend(loc="upper right", fontsize=7.1)
        gain = step_records[0]["true_glob"] / max(rec["true_glob"], 1e-16)
        ax2.text(
            0.97,
            0.55,
            f"Error drop: {gain:,.0f}x\nDOFs: {rec['dofs']} (vs. {unif4_dofs} unif.)",
            transform=ax2.transAxes,
            ha="right",
            va="top",
            fontsize=7.3,
            color=cra.INK,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=cra.GREY_LIGHT, lw=0.85, alpha=0.96),
            zorder=6,
        )
        frames.append(_capture_rgb(fig))

    plt.close(fig)
    _save_gif(frames, out_gif, frame_ms=420, hold_ms=1600, colors=128)


def build_lbm_waters_king_waves(out_gif: Path) -> None:
    """GIF 3 (Chapter 12): transient viscoelastic D2Q9 LBM shear waves vs Waters-King."""
    cra.use_style()
    ny = 21
    nu_s, nu_p, lam, body_force = 0.05, 0.15, 150.0, 1e-5
    n_max = 2600

    # Full elastic + overdamped centerline trajectories & exact Waters-King series
    full_el = cra.lbm_d2q9_viscoelastic_poiseuille(
        ny=ny, n_steps=n_max, nu_s=nu_s, nu_p=nu_p, lam=lam, body_force=body_force
    )
    full_od = cra.lbm_d2q9_viscoelastic_poiseuille(
        ny=ny, n_steps=n_max, nu_s=0.10, nu_p=0.10, lam=30.0, body_force=body_force
    )
    t_all = np.arange(1, n_max + 1, dtype=float)
    wk_exact = cra.waters_king_startup_exact(
        t_all, H=float(ny), nu_s=nu_s, nu_p=nu_p, lam=lam, body_force=body_force, n_modes=40
    )

    u_c_inf = float(wk_exact["u_steady_center"])
    y_norm = full_el["y"] / float(ny)
    u_steady_norm = full_el["u_exact"] / u_c_inf
    n1_wall = float(2.0 * lam * nu_p * (body_force * float(ny) / (2.0 * (nu_s + nu_p))) ** 2)
    n1_steady_norm = full_el["n1_exact"] / n1_wall

    uc_el_norm = full_el["u_center_hist"] / u_c_inf
    uc_od_norm = full_od["u_center_hist"] / u_c_inf
    wk_norm = wk_exact["u_ratio"]

    # Dense snapshots across the elastic shear-wave surge & overshoot, then smooth settling
    snap_steps = np.unique(
        np.concatenate(
            [
                np.array([1, 40, 80, 130, 180, 240, 300, 360, 420, 480, 540, 578, 630, 700, 780, 870, 970, 1080]),
                np.array([1200, 1350, 1520, 1720, 1950, 2220, 2500]),
            ]
        )
    )
    snaps = []
    for k in snap_steps:
        res_k = cra.lbm_d2q9_viscoelastic_poiseuille(
            ny=ny, n_steps=int(k), nu_s=nu_s, nu_p=nu_p, lam=lam, body_force=body_force
        )
        snaps.append(
            {
                "k": int(k),
                "ux_norm": res_k["ux"] / u_c_inf,
                "n1_norm": res_k["tau_xx"] / n1_wall,
            }
        )

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, 4.1), dpi=100, gridspec_kw={"width_ratios": [1.0, 1.16]}, layout="none"
    )
    fig.subplots_adjust(left=0.072, right=0.98, bottom=0.155, top=0.87, wspace=0.28)

    # --- Left panel (a): Cross-channel u_x(y, t) and N_1(y, t) ---
    cra.panel_label(ax1, "a", dx_pt=-22.0, dy_pt=6.0)
    ax1.axvline(1.0, color=cra.GREY_LIGHT, ls=":", lw=1.0, zorder=1)
    ax1.plot(u_steady_norm, y_norm, ":", color=cra.COLORS["cobalt"], lw=1.25, alpha=0.65, label=r"Steady $u_x/u_{c,\infty}$")
    ax1.plot(n1_steady_norm, y_norm, ":", color=cra.COLORS["crimson"], lw=1.25, alpha=0.65, label=r"Steady $N_1/N_{1,\mathrm{wall}}$")
    (line_ux,) = ax1.plot(
        [], [], "o-", color=cra.COLORS["cobalt"], lw=2.0, ms=4.0, mfc="white", mew=1.15, zorder=4, label=r"D2Q9 LBM $u_x(y,t)$"
    )
    (line_n1,) = ax1.plot(
        [], [], "s--", color=cra.COLORS["crimson"], lw=1.8, ms=3.8, mfc="white", mew=1.15, zorder=4, label=r"D2Q9 LBM $N_1(y,t)$"
    )
    ax1.set_xlim(-0.04, 1.68)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    ax1.set_xlabel("Normalized channel profile (-)")
    ax1.set_ylabel("Cross-channel coordinate $y / H$ (-)")
    ax1.legend(loc="center right", fontsize=7.0)
    title1 = ax1.set_title("")

    # --- Right panel (b): Centerline velocity overshoot vs exact Waters-King ---
    cra.panel_label(ax2, "b", dx_pt=-22.0, dy_pt=6.0)
    ax2.axhline(1.0, color=cra.GREY, ls=":", lw=1.0, zorder=1)
    ax2.plot(t_all, wk_norm, "-", color=cra.INK, lw=1.8, zorder=2, label=r"Exact Waters–King ($\lambda = 150$)")
    ax2.plot(t_all, uc_od_norm, "--", color=cra.COLORS["cerulean"], lw=1.45, alpha=0.85, zorder=2, label=r"Overdamped LBM ($\lambda = 30$)")
    (line_trail,) = ax2.plot([], [], "-", color=cra.COLORS["crimson"], lw=2.1, zorder=4, label="D2Q9 LBM trail")
    (pt_now,) = ax2.plot([], [], "o", ms=6.8, mfc=cra.COLORS["crimson"], mec="white", mew=1.1, zorder=6)
    vline = ax2.axvline(0.0, color=cra.GREY_LIGHT, ls="--", lw=0.9, zorder=1)
    overshoot_poly = Polygon(
        np.array([[0.0, 1.0], [1.0, 1.0]]),
        closed=True,
        facecolor=cra.COLORS["apricot"],
        alpha=0.0,
        lw=0,
        zorder=2,
    )
    ax2.add_patch(overshoot_poly)
    ax2.set_xlim(0.0, float(n_max))
    ax2.set_ylim(-0.04, 1.16)
    ax2.set_xlabel("Lattice time step $t$ (lu)")
    ax2.set_ylabel(r"Centerline velocity $u_c(t) / u_{c,\infty}$ (-)")
    ax2.legend(loc="lower right", fontsize=7.3)
    badge = ax2.text(
        0.97,
        0.34,
        "",
        transform=ax2.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color=cra.INK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=cra.GREY_LIGHT, lw=0.85, alpha=0.94),
    )
    title2 = ax2.set_title("")

    frames: list[Image.Image] = []
    for snap in snaps:
        k = snap["k"]
        line_ux.set_data(snap["ux_norm"], y_norm)
        line_n1.set_data(snap["n1_norm"], y_norm)
        title1.set_text(rf"D2Q9 LBM profiles at $t = {k}$ lu ($\beta = 0.25$)")

        t_sub = t_all[:k]
        u_sub = uc_el_norm[:k]
        line_trail.set_data(t_sub, u_sub)
        pt_now.set_data([float(k)], [float(uc_el_norm[k - 1])])
        vline.set_xdata([float(k), float(k)])

        # Highlight elastic shear-wave overshoot lobe wherever u_c(t) > 1.0
        over = u_sub > 1.0
        if np.any(over):
            t_ov = t_sub[over]
            u_ov = u_sub[over]
            pts = np.vstack(
                [
                    np.column_stack([t_ov, u_ov]),
                    np.array([[t_ov[-1], 1.0], [t_ov[0], 1.0]]),
                ]
            )
            overshoot_poly.set_xy(pts)
            overshoot_poly.set_alpha(0.45)
        else:
            overshoot_poly.set_alpha(0.0)

        uc_now = float(uc_el_norm[k - 1])
        wk_now = float(wk_norm[k - 1])
        badge.set_text(f"$u_c/u_{{c,\\infty}} = {uc_now:.3f}$\nWaters–King $= {wk_now:.3f}$")
        title2.set_text(rf"Elastic shear-wave start-up ($t / \lambda = {k / lam:.2f}$)")
        frames.append(_capture_rgb(fig))

    plt.close(fig)
    _save_gif(frames, out_gif, frame_ms=115, hold_ms=1500, colors=128)


def main() -> None:
    out_dir = ROOT / "docs" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    build_wake_and_hysteresis(out_dir / "wake_and_hysteresis.gif")
    build_p_adaptive_sem_layer(out_dir / "p_adaptive_sem_layer.gif")
    build_lbm_waters_king_waves(out_dir / "lbm_waters_king_waves.gif")


if __name__ == "__main__":
    main()
