"""
plot.py
-------
Plots joint-space trajectory data for the raw BiRRT path and the
CBS-optimised path side by side.

Each path produces three subplots:
    1. Position     vs time  (rad)
    2. Velocity     vs time  (rad/s)
    3. Acceleration vs time  (rad/s^2)

Each joint is a separate coloured line.  The two paths are shown
in separate figure windows so they can be compared directly.

Usage (called automatically from simulate.py):
    from plot import plot_trajectories
    plot_trajectories(t_raw, pos_raw, vel_raw, acc_raw,
                      t_opt, pos_opt, vel_opt, acc_opt)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# One distinct colour per joint (7 joints)
JOINT_COLORS = [
    '#E24B4A',   # joint 1 — red
    '#EF9F27',   # joint 2 — amber
    '#639922',   # joint 3 — green
    '#1D9E75',   # joint 4 — teal
    '#378ADD',   # joint 5 — blue
    '#7F77DD',   # joint 6 — purple
    '#D4537E',   # joint 7 — pink
]

JOINT_LABELS = [f'Joint {i+1}' for i in range(7)]


def _plot_one(fig, t, positions, velocities, accelerations, title_prefix):
    """
    Fill a figure with 3 vertically-stacked subplots:
        position / velocity / acceleration vs time.

    Args:
        fig           : matplotlib Figure to draw into
        t             : (N,) time array in seconds
        positions     : (N, 7) position array in rad
        velocities    : (N, 7) velocity array in rad/s
        accelerations : (N, 7) acceleration array in rad/s^2
        title_prefix  : string prefix for the figure suptitle
    """
    gs  = gridspec.GridSpec(3, 1, hspace=0.45)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    for j in range(7):
        c     = JOINT_COLORS[j]
        label = JOINT_LABELS[j]
        ax1.plot(t, positions[:, j],     color=c, label=label, linewidth=1.2)
        ax2.plot(t, velocities[:, j],    color=c, label=label, linewidth=1.2)
        ax3.plot(t, accelerations[:, j], color=c, label=label, linewidth=1.2)

    ax1.set_ylabel('Position (rad)')
    ax2.set_ylabel('Velocity (rad/s)')
    ax3.set_ylabel('Acceleration (rad/s²)')
    ax3.set_xlabel('Time (s)')

    for ax in (ax1, ax2, ax3):
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)

    # Legend on first subplot only, outside the plot area
    ax1.legend(loc='upper right', fontsize=8, ncol=4,
               framealpha=0.7, borderpad=0.4)

    n_waypoints = (len(t) // (len(t) // max(1, len(t) // 240)))
    fig.suptitle(
        f'{title_prefix}   —   {len(t)} frames',
        fontsize=11, fontweight='500', y=0.98
    )


def plot_trajectories(t_raw, pos_raw, vel_raw, acc_raw,
                      t_opt, pos_opt, vel_opt, acc_opt):
    """
    Open two figure windows — one for the raw BiRRT path and one
    for the optimised path — each showing position, velocity, and
    acceleration vs time for all 7 joints.

    Args:
        t_raw, t_opt     : (N,) time arrays in seconds
        pos_raw, pos_opt : (N, 7) position arrays in rad
        vel_raw, vel_opt : (N, 7) velocity arrays in rad/s
        acc_raw, acc_opt : (N, 7) acceleration arrays in rad/s^2
    """
    fig_raw = plt.figure(figsize=(12, 9))
    _plot_one(fig_raw, t_raw, pos_raw, vel_raw, acc_raw,
              'Raw BiRRT path')

    fig_opt = plt.figure(figsize=(12, 9))
    _plot_one(fig_opt, t_opt, pos_opt, vel_opt, acc_opt,
              'Optimised path')

    import os
    os.makedirs("plots", exist_ok=True)

    fig_raw.savefig("plots/raw_path.png", dpi=150, bbox_inches='tight')
    fig_opt.savefig("plots/optimised_path.png", dpi=150, bbox_inches='tight')

    plt.close('all')
    print("  Plots saved to plots/raw_path.png and plots/optimised_path.png")