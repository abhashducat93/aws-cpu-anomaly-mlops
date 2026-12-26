import numpy as np
from sklearn.ensemble import IsolationForest


def test_anomaly_model_training():
    data = np.array([
        [10],
        [12],
        [11],
        [13],
        [12],
        [100]
    ])

    model = IsolationForest(
        contamination=0.1,
        random_state=42
    )

    model.fit(data)

    predictions = model.predict(data)

    assert len(predictions) == len(data)
    assert -1 in predictions
    assert 1 in predictions
