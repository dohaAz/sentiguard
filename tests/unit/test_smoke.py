import fastapi
import mlflow
import pandera
import sklearn


def test_environnement():
    assert fastapi and mlflow and pandera and sklearn