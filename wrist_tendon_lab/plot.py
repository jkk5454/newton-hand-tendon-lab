"""Plot measured wrist geometry and the paired locked-winch experiments."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".runtime/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from validate import OUTPUT, joints, load, passive_names


def main():
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), layout="constrained")
    for row, (hand, title) in enumerate((("shadow", "Shadow Hand"), ("flex2", "Xynova Flex2"))):
        vbd = load(hand, "vbd")
        route = vbd["wrist_routing"]
        for scan, name in zip(route["geometry_scan"], route["joint_names"], strict=True):
            cable = int(np.argmax(np.ptp(scan["moment_arm_m_per_rad"], axis=0)))
            theta = np.degrees(scan["wrist_rad"])
            length = np.array(scan["bridge_length_m"])[:, cable] * 1000
            bend = np.degrees(np.asarray(scan["wrist_bend_rad"])[:, cable])
            arm = np.array(scan["moment_arm_m_per_rad"])[:, cable] * 1000
            label = f"{name}, {route['tendon_labels'][cable]}"
            axes[row, 0].plot(theta, length-length[len(theta)//2], label=label)
            axes[row, 1].plot(theta, bend)
            axes[row, 2].plot(theta, arm)
        axes[row, 0].legend(fontsize=7)
        names = passive_names(hand)
        native_ranges = [np.ptp(joints(load(hand, solver), names), axis=0) for solver in ("xpbd", "vbd")]
        digit = int(np.argmax(np.minimum(*native_ranges)))
        for solver, color in (("xpbd", "C0"), ("vbd", "C1")):
            for off, style in ((False, "-"), (True, "--")):
                d = load(hand, solver, off)
                values = np.degrees(joints(d, [names[digit]])).ravel()
                axes[row, 3].plot([r["t"] for r in d["history"]], values, color=color, ls=style,
                                 label=f"{solver.upper()}{' without cables' if off else ''}")
        axes[row, 3].legend(fontsize=7)
        for col, label in enumerate(("Bridge length change (mm)", "Wrist bend (deg)",
                                     "Geometric moment arm (mm/rad)", f"{names[digit]} angle (deg)")):
            ax = axes[row, col]
            ax.set(xlabel="Wrist angle (deg)" if col < 3 else "Time (s)", ylabel=label)
            ax.grid(alpha=.2)
        axes[row, 0].set_title(title, loc="left")
    fig.suptitle("Native spatial tendons with stationary forearm winches")
    fig.savefig(OUTPUT / "wrist_coupling.png", dpi=170)


if __name__ == "__main__":
    main()
