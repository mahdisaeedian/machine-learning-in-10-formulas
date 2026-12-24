"""Run the Streamlit demo without a browser and move its sliders."""

from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")
APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"


@pytest.fixture
def app():
    return testing.AppTest.from_file(str(APP), default_timeout=60).run()


def test_app_starts(app):
    assert not app.exception
    assert app.title[0].value == "Machine Learning in 10 Formulas"


def test_k_controls_overfitting(app):
    assert app.metric[0].value == "100.0%"  # k = 1 memorizes its data
    app.slider[0].set_value(15).run()
    assert not app.exception
    assert app.metric[0].value != "100.0%"


def test_gamma_slider_runs_at_both_ends(app):
    for gamma in (0.1, 300):
        app.select_slider[0].set_value(gamma).run()
        assert not app.exception


def test_learning_rate_above_the_limit_diverges(app):
    assert len(app.success) == 1
    app.slider[1].set_value(3.0).run()
    assert not app.exception
    assert len(app.error) == 1
