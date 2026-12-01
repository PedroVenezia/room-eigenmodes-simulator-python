import numpy as np

from roommodes.gui import MainWindow


class _FakeGrid:
    center = (1.0, 2.0, 3.0)
    bounds = (0.0, 2.0, 0.0, 4.0, 0.0, 6.0)

    def clip(self, **_kwargs):
        return "clipped"


class _FakePlotter:
    def add_plane_widget(self, callback, **kwargs):
        self.callback = callback
        self.widget_options = kwargs

    def add_mesh(self, *_args, **_kwargs):
        pass


class _ClipPlaneHarness:
    _add_interactive_clip = MainWindow._add_interactive_clip

    def __init__(self):
        self._clip_plane_origin = None
        self._clip_plane_normal = None
        self.plotter = _FakePlotter()

    def _update_clip_plane_text(self, *_args):
        pass


def test_clip_plane_position_and_orientation_survive_widget_recreation():
    harness = _ClipPlaneHarness()
    grid = _FakeGrid()

    harness._add_interactive_clip(grid)
    first_options = harness.plotter.widget_options
    assert first_options["origin"] == grid.center
    assert first_options["normal"] == "x"

    first_callback = harness.plotter.callback
    first_callback((0.0, 1.0, 0.0), (1.5, 2.5, 3.5))
    harness._add_interactive_clip(grid)

    np.testing.assert_array_equal(
        harness.plotter.widget_options["origin"], (1.5, 2.5, 3.5)
    )
    np.testing.assert_array_equal(
        harness.plotter.widget_options["normal"], (0.0, 1.0, 0.0)
    )
