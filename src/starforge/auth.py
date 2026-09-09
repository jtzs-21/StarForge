"""多用户认证 —— 基于 fastapi-users(15.x) + SQLAlchemy + SQLite（独立用户库 starforge_users.db）。

照搬 fastapi-users 官方 examples/sqlalchemy 的标准写法，精简为：注册/登录/当前用户，
去掉重置密码/邮箱验证等非必需功能。提供 current_active_user 依赖，供受保护路由使用。
"""
import uuid
from collections.abc import AsyncGenerator

from fastapi import Depends
from fastapi_users import BaseUserManager, FastAPIUsers, UUIDIDMixin
from fastapi_users.authentication import AuthenticationBackend, BearerTransport, JWTStrategy
from fastapi_users.db import SQLAlchemyBaseUserTableUUID, SQLAlchemyUserDatabase
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from starforge.config import settings

DATABASE_URL = f"sqlite+aiosqlite:///{settings.users_db_path}"


class Base(DeclarativeBase):
    pass


class User(SQLAlchemyBaseUserTableUUID, Base):
    pass


engine = create_async_engine(DATABASE_URL)
async_session_maker = async_sessionmaker(engine, expire_on_commit=False)


async def create_db_and_tables() -> None:
    """应用启动时建 users 表（demo 无迁移系统，够用）。"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    async with async_session_maker() as session:
        yield session


async def get_user_db(session: AsyncSession = Depends(get_async_session)):
    yield SQLAlchemyUserDatabase(session, User)


class UserManager(UUIDIDMixin, BaseUserManager[User, uuid.UUID]):
    reset_password_token_secret = settings.auth_secret
    verification_token_secret = settings.auth_secret


async def get_user_manager(user_db: SQLAlchemyUserDatabase = Depends(get_user_db)):
    yield UserManager(user_db)


bearer_transport = BearerTransport(tokenUrl="auth/jwt/login")


def get_jwt_strategy() -> JWTStrategy:
    # auth_secret 为空时给个占位，让模块能 import；真正启用登录必须由 .env 配置。
    return JWTStrategy(secret=settings.auth_secret or "insecure-dev-secret",
                       lifetime_seconds=settings.auth_token_ttl)


auth_backend = AuthenticationBackend(
    name="jwt", transport=bearer_transport, get_strategy=get_jwt_strategy,
)

fastapi_users = FastAPIUsers[User, uuid.UUID](get_user_manager, [auth_backend])

current_active_user = fastapi_users.current_user(active=True)
current_user_optional = fastapi_users.current_user(optional=True)


def register_auth_routes(app):
    """挂载 /auth 路由：注册 + JWT 登录/登出 + /users（含 /users/me）。"""
    from starforge.schemas.auth import UserRead, UserCreate, UserUpdate

    app.include_router(
        fastapi_users.get_auth_router(auth_backend), prefix="/auth/jwt", tags=["auth"]
    )
    app.include_router(
        fastapi_users.get_register_router(UserRead, UserCreate),
        prefix="/auth", tags=["auth"],
    )
    app.include_router(
        fastapi_users.get_users_router(UserRead, UserUpdate),
        prefix="/users", tags=["users"],
    )
