"""Draw the scalar fixture and its training-output error sensitivity."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.75), layout="constrained")
    a = np.linspace(-1.6, 1.6, 400)
    left.plot(a, a*a, color="#145c70", lw=2.5, label=r"$A=(0,0)$")
    left.plot(a, -(a+1)/2, color="#aa5429", lw=2.5, label=r"$B=(1,1/2)$")
    left.vlines(-.25, -.375, .0625, color="black", lw=2)
    left.annotate("最小差 7/16", xy=(-.25,-.15), xytext=(.24,.42),
                  arrowprops={"arrowstyle": "->", "color": "#444444"})
    left.set(title="同一机制下，两条终点曲线始终有序", xlabel=r"与训练观测相容的机制参数 $a$",
             ylabel="两步后的标量读出")
    left.legend(frameon=False, loc="upper center")
    eps = np.linspace(0, .32, 400)
    margin = (7-26*eps-17*eps**2)/16
    cut = (12*np.sqrt(2)-13)/17
    right.axhline(0, color="#555555", lw=1)
    right.plot(eps, margin, color="#145c70", lw=2.5)
    right.axvline(cut, color="#aa5429", ls="--", lw=1)
    right.scatter([cut], [0], color="#aa5429", zorder=3)
    right.annotate(r"$\epsilon^* \approx 0.23356$", xy=(cut, 0), xytext=(.138,.23),
                   arrowprops={"arrowstyle": "->", "color": "#444444"})
    right.set(title="观测误差增大时，可保证的优势缩小", xlabel=r"每条训练输出的最大绝对误差 $\epsilon$",
              ylabel=r"所有相容机制上 $A-B$ 的最小值")
    for ax in (left, right):
        ax.grid(axis="y", alpha=.18)
    fig.savefig(Path(__file__).with_name("decision-margin.png"), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
