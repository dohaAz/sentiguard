from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Texte = Annotated[str, Field(min_length=1, max_length=5000)]


class PredictRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    text: Texte = Field(examples=["Un film magnifique, je le recommande !"])


class BatchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    texts: list[Texte] = Field(min_length=1, max_length=100)


class Prediction(BaseModel):
    label: Literal[0, 1]
    sentiment: Literal["negatif", "positif"]
    proba: float = Field(ge=0, le=1, description="Probabilité que l'avis soit positif")


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: str
    model: str
    version: str = Field(description="Commit de l'image déployée ('dev' en local)")
