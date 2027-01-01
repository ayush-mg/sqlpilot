import os
from pathlib import Path
from pydantic import BaseModel

defaultJwtSecret = "dev-only-insecure-secret-change-me-32bytes"

class Settings(BaseModel):
	appEnv: str = "development"
	jwtSecretKey: str = defaultJwtSecret
	jwtExpireMinutes: int = 1440
	guestDatasetTtlHours: int = 24
	dataDir: Path = Path("data/datasets")
	appMetaDbPath: Path = Path("data/appMeta.db")
	postgresUrl: str = ""
	redisUrl: str = ""
	geminiApiKey: str = ""
	geminiModel: str = "gemini-2.5-flash"
	corsOrigins: list[str] = ["http://localhost:5173", "http://localhost:3000"]
	maxUploadBytes: int = 15 * 1024 * 1024
	maxUploadFiles: int = 10
	chatRateLimitPerMin: int = 20
	runtimeCacheSize: int = 32
	def validateForRuntime(self) -> None:
		if self.appEnv.lower() == "production" and (len(self.jwtSecretKey) < 32 or self.jwtSecretKey == defaultJwtSecret):
			raise ValueError("Production requires a strong JWT_SECRET_KEY of at least 32 characters.")

def parseCorsOrigins(rawValue: str | None) -> list[str]:
	if not rawValue:
		return ["http://localhost:5173", "http://localhost:3000"]
	parsed = [item.strip() for item in rawValue.split(",") if item.strip()]
	return parsed or ["http://localhost:5173", "http://localhost:3000"]

def loadSettings() -> Settings:
	return Settings(
		appEnv=os.getenv("APP_ENV", "development"),
		jwtSecretKey=os.getenv("JWT_SECRET_KEY", defaultJwtSecret),
		jwtExpireMinutes=int(os.getenv("JWT_EXPIRE_MINUTES", "1440")),
		guestDatasetTtlHours=int(os.getenv("GUEST_DATASET_TTL_HOURS", "24")),
		dataDir=Path(os.getenv("DATA_DIR", "data/datasets")),
		appMetaDbPath=Path(os.getenv("APP_META_DB_PATH", "data/appMeta.db")),
		postgresUrl=os.getenv("POSTGRES_URL", ""),
		redisUrl=os.getenv("REDIS_URL", ""),
		geminiApiKey=os.getenv("GEMINI_API_KEY", ""),
		geminiModel=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
		corsOrigins=parseCorsOrigins(os.getenv("CORS_ORIGINS")),
		maxUploadBytes=int(os.getenv("MAX_UPLOAD_BYTES", str(15 * 1024 * 1024))),
		maxUploadFiles=int(os.getenv("MAX_UPLOAD_FILES", "10")),
		chatRateLimitPerMin=int(os.getenv("CHAT_RATE_LIMIT_PER_MIN", "20")),
		runtimeCacheSize=int(os.getenv("RUNTIME_CACHE_SIZE", "32")),
	)
