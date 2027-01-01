import uuid
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from backend.api.auth import AuthOwner, createAccessToken, getCurrentOwner, hashPassword, verifyPassword
from backend.api.store import UserRecord

router = APIRouter(prefix="/api/auth", tags=["auth"])

class RegisterRequest(BaseModel):
	email: str
	password: str

class LoginRequest(BaseModel):
	email: str
	password: str

class AuthResponse(BaseModel):
	accessToken: str
	tokenType: str = "bearer"
	owner: AuthOwner

@router.post("/register", response_model=AuthResponse)
def registerUser(body: RegisterRequest, request: Request) -> AuthResponse:
	cleanedEmail = body.email.strip().lower()
	if "@" not in cleanedEmail or "." not in cleanedEmail:
		raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid email address")
	if len(body.password) < 8:
		raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Password must be at least 8 characters")
	store = request.app.state.store
	settings = request.app.state.settings
	if store.getUserByEmail(cleanedEmail) is not None:
		raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")
	user = UserRecord(userId=f"user_{uuid.uuid4().hex}", email=cleanedEmail, passwordHash=hashPassword(body.password), createdAt=datetime.now(timezone.utc).isoformat())
	store.createUser(user)
	token = createAccessToken(user.userId, user.email, False, settings.jwtSecretKey, settings.jwtExpireMinutes)
	return AuthResponse(accessToken=token, owner=AuthOwner(ownerId=user.userId, email=user.email, isGuest=False))

@router.post("/login", response_model=AuthResponse)
def loginUser(body: LoginRequest, request: Request) -> AuthResponse:
	cleanedEmail = body.email.strip().lower()
	store = request.app.state.store
	settings = request.app.state.settings
	user = store.getUserByEmail(cleanedEmail)
	if user is None or not verifyPassword(body.password, user.passwordHash):
		raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
	token = createAccessToken(user.userId, user.email, False, settings.jwtSecretKey, settings.jwtExpireMinutes)
	return AuthResponse(accessToken=token, owner=AuthOwner(ownerId=user.userId, email=user.email, isGuest=False))

@router.post("/guest", response_model=AuthResponse)
def createGuestSession(request: Request) -> AuthResponse:
	settings = request.app.state.settings
	guestId = f"guest_{uuid.uuid4().hex}"
	token = createAccessToken(guestId, "", True, settings.jwtSecretKey, settings.jwtExpireMinutes)
	return AuthResponse(accessToken=token, owner=AuthOwner(ownerId=guestId, email="", isGuest=True))

@router.get("/me", response_model=AuthOwner)
def readCurrentOwner(owner: AuthOwner = Depends(getCurrentOwner)) -> AuthOwner:
	return owner
