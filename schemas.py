"""Pydantic-схемы вопросов и теста."""

from pydantic import BaseModel, Field, field_validator, model_validator


class Question(BaseModel):
    question: str = Field(min_length=3)
    options: list[str] = Field(min_length=3, max_length=4)
    correct_index: int = Field(ge=0)
    explanation: str = Field(min_length=5)

    @field_validator("question", "explanation", mode="before")
    @classmethod
    def strip_required_text(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("correct_index", mode="before")
    @classmethod
    def reject_bool_index(cls, value):
        # В Python bool является подклассом int: не даём True/False стать 1/0
        if isinstance(value, bool):
            raise ValueError("correct_index должен быть целым числом")
        return value

    @field_validator("options", mode="before")
    @classmethod
    def clean_options(cls, value):
        if not isinstance(value, list):
            return value
        cleaned = [v.strip() if isinstance(v, str) else v for v in value]
        if any(not isinstance(v, str) or not v for v in cleaned):
            raise ValueError("Все варианты ответа должны быть непустыми строками")
        lowered = [v.lower() for v in cleaned]
        if len(set(lowered)) != len(lowered):
            raise ValueError("Варианты ответа не должны повторяться")
        return cleaned

    @model_validator(mode="after")
    def check_index_in_range(self):
        if self.correct_index >= len(self.options):
            raise ValueError("correct_index выходит за пределы массива options")
        return self


class Quiz(BaseModel):
    title: str = Field(default="Тест по материалу", min_length=1)
    questions: list[Question] = Field(min_length=1)

    @field_validator("title", mode="before")
    @classmethod
    def default_title(cls, value):
        if isinstance(value, str) and value.strip():
            return value.strip()
        return "Тест по материалу"
