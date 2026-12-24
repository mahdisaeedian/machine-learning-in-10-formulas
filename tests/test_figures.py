"""Check that the command line, the figures and the GIFs all work."""

import numpy as np
from PIL import Image

from ten_formulas.animations import ANIMATIONS
from ten_formulas.cli import main
from ten_formulas.config import set_seed
from ten_formulas.demos import DEMOS
from ten_formulas.demos.attention import encode, random_words, train_head


def test_command_line_creates_every_image(tmp_path):
    output = tmp_path / "assets"
    main(["--animate", "--output-dir", str(output), "--dpi", "40"])
    assert len(list(output.glob("*.png"))) == len(DEMOS) == 10
    gifs = list(output.glob("*.gif"))
    assert len(gifs) == len(ANIMATIONS) == 2
    for gif in gifs:
        with Image.open(gif) as image:
            assert image.n_frames > 30


def test_only_runs_the_selected_demo(tmp_path):
    main(["--only", "pca", "--output-dir", str(tmp_path), "--dpi", "40"])
    assert [path.name for path in tmp_path.iterdir()] == ["03_pca.png"]


def test_attention_head_learns_to_reverse_words():
    set_seed()
    untrained, head = train_head()
    letters, reversals = random_words(500)
    X = encode(letters)
    accuracy = [
        np.mean(model.forward(X)[0].argmax(axis=-1) == reversals)
        for model in (untrained, head)
    ]
    assert accuracy[0] < 0.2
    assert accuracy[1] > 0.99
