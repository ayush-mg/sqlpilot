import math
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone
import jwt
import redis
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from pydantic import BaseModel

class AuthOwner(BaseModel):
	ownerId: str
	email: str = ""
	isGuest: bool = False

passwordHasher = PasswordHash.recommended()
bearerScheme = HTTPBearer(auto_error=False)

def hashPassword(password: str) -> str:
	return passwordHasher.hash(password)

def verifyPassword(password: str, passwordHash: str) -> bool:
	return passwordHasher.verify(password, passwordHash)

def createAccessToken(ownerId: str, email: str, isGuest: bool, secretKey: str, expireMinutes: int = 1440) -> str:
	now = datetime.now(timezone.utc)
	payload = {"sub": ownerId, "email": email, "isGuest": isGuest, "iat": int(now.timestamp()), "exp": int((now + timedelta(minutes=expireMinutes)).timestamp())}
	return jwt.encode(payload, secretKey, algorithm="HS256")

def decodeAccessToken(token: str, secretKey: str) -> AuthOwner:
	try:
		payload = jwt.decode(token, secretKey, algorithms=["HS256"])
	except jwt.PyJWTError as exc:
		raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token") from exc
	ownerId = str(payload.get("sub", ""))
	if not ownerId:
		raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token subject")
	return AuthOwner(ownerId=ownerId, email=str(payload.get("email", "")), isGuest=bool(payload.get("isGuest", False)))

def getCurrentOwner(request: Request, credentials: HTTPAuthorizationCredentials | None = Depends(bearerScheme)) -> AuthOwner:
	if credentials is None or not credentials.credentials:
		raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing authentication token")
	settings = request.app.state.settings
	return decodeAccessToken(credentials.credentials, settings.jwtSecretKey)

class SlidingWindowRateLimiter:
	def __init__(self, maxRequests: int, windowSeconds: int = 60, redisUrl: str = "") -> None:
		self.maxRequests = maxRequests
		self.windowSeconds = windowSeconds
		self.redisClient = redis.Redis.from_url(redisUrl, decode_responses=True, socket_connect_timeout=1.5, socket_timeout=1.5) if redisUrl else None
		self.lock = threading.Lock()
		self.memoryWindows: dict[str, deque[float]] = {}
	def checkAndRecord(self, key: str) -> tuple[bool, int]:
		if self.redisClient is not None:
			try:
				nowMs = int(time.time() * 1000)
				windowStartMs = nowMs - (self.windowSeconds * 1000)
				redisKey = f"sqlpilot:ratelimit:{key}"
				pipe = self.redisClient.pipeline()
				pipe.zremrangebyscore(redisKey, 0, windowStartMs)
				pipe.zcard(redisKey)
				_, currentCount = pipe.execute()
				if int(currentCount) >= self.maxRequests:
					return False, self.windowSeconds
				member = f"{nowMs}:{uuid.uuid4().hex}"
				writePipe = self.redisClient.pipeline()
				writePipe.zadd(redisKey, {member: nowMs})
				writePipe.expire(redisKey, self.windowSeconds)
				writePipe.execute()
				return True, 0
			except Exception:
				pass
		now = time.monotonic()
		cutoff = now - float(self.windowSeconds)
		with self.lock:
			bucket = self.memoryWindows.setdefault(key, deque())
			while bucket and bucket[0] <= cutoff:
				bucket.popleft()
			if len(bucket) >= self.maxRequests:
				retryAfter = max(1, int(math.ceil(bucket[0] + float(self.windowSeconds) - now)))
				return False, retryAfter
			bucket.append(now)
			return True, 0
