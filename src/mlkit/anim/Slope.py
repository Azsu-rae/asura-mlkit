# pyright: basic

from typing import override

from manim import *
import numpy as np

xs = np.array([2, 3, 4, 5, 6])
ys = np.array([14, 19, 23, 27, 31])


class Slope(Scene):
    def __init__(self, init=(1, 0), end=None, xs=xs, ys=ys, **kwargs):
        super().__init__(**kwargs)
        self.xs = xs
        self.ys = ys
        self.init = init
        # default: least-squares fit (-> slope 4.2, intercept 6.0 for this data)
        self.end = end if end is not None else tuple(float(v) for v in np.polyfit(xs, ys, 1))

    @override
    def construct(self):
        axes = Axes(
            x_range=[0, 7, 1],
            y_range=[0, 40, 5],
            x_length=8,
            y_length=5.5,
            axis_config={"include_numbers": True},
        )

        a_0, b_0 = self.init
        a_1, b_1 = self.end

        m = ValueTracker(a_0)  # slope
        b = ValueTracker(b_0)  # intercept

        dots = VGroup(*[
            Dot(axes.c2p(x, y), radius=0.07, color=BLUE)
            for x, y in zip(self.xs, self.ys)
        ])
        dots.set_z_index(2)  # keep points above the line

        line = always_redraw(lambda: axes.plot(
            lambda x: m.get_value() * x + b.get_value(),
            x_range=[0, 7], color=YELLOW,
        ))

        self.add(axes, line)
        self.play(LaggedStartMap(FadeIn, dots, lag_ratio=0.15), run_time=2)
        self.play(m.animate.set_value(a_1), b.animate.set_value(b_1), run_time=3)
        self.wait()


if __name__ == "__main__":
    config.quality = "low_quality"
    config.preview = True
    Slope().render()
