import numpy as np

from train import build_model


def test_model_output_is_probability_over_10_digits():
    model = build_model()
    out = model.predict(np.zeros((2, 28, 28, 1), dtype="float32"), verbose=0)
    assert out.shape == (2, 10)
    np.testing.assert_allclose(out.sum(axis=1), 1.0, rtol=1e-5)


def test_model_trains_and_saves(tmp_path):
    import tensorflow as tf

    model = build_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
    x = np.random.rand(64, 28, 28, 1).astype("float32")
    y = np.random.randint(0, 10, 64)
    model.fit(x, y, epochs=1, verbose=0)
    path = tmp_path / "m.keras"
    model.save(path)
    reloaded = tf.keras.models.load_model(path)
    np.testing.assert_allclose(model.predict(x[:4], verbose=0),
                               reloaded.predict(x[:4], verbose=0), rtol=1e-4)
