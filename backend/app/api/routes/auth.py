"""
Authentication routes.

POST /api/v1/auth/register  — create account
POST /api/v1/auth/login     — exchange credentials for JWT
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.core.auth import UserStore, create_token

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=4, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str


def _get_user_store(request: Request) -> UserStore:
    return request.app.state.user_store


@router.post("/register", response_model=TokenResponse, status_code=201)
async def register(body: AuthRequest, request: Request) -> TokenResponse:
    store: UserStore = _get_user_store(request)
    try:
        user_id = store.register(body.username, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    token = create_token(user_id)
    return TokenResponse(access_token=token, user_id=user_id)


@router.post("/login", response_model=TokenResponse)
async def login(body: AuthRequest, request: Request) -> TokenResponse:
    store: UserStore = _get_user_store(request)
    user_id = store.verify(body.username, body.password)
    if user_id is None:
        raise HTTPException(status_code=401, detail="Invalid username or password")
    token = create_token(user_id)
    return TokenResponse(access_token=token, user_id=user_id)
