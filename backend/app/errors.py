from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .rag.llm import LLMError


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(LLMError)
    async def llm_handler(_: Request, exc: LLMError):
        return JSONResponse(status_code=exc.status, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def validation_handler(_: Request, exc: RequestValidationError):
        # The frontend shows `data.detail` as text, so it must be a string
        # (FastAPI's default is a list of objects).
        parts = []
        for e in exc.errors():
            field = ".".join(str(p) for p in e["loc"] if p not in ("body", "query", "path", "form"))
            msg = e["msg"].removeprefix("Value error, ")
            parts.append(f"{field}: {msg}" if field else msg)
        return JSONResponse(
            status_code=422,
            content={"detail": "; ".join(parts) or "Invalid request.", "errors": jsonable(exc.errors())},
        )


def jsonable(errors: list[dict]) -> list[dict]:
    return [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in errors]
