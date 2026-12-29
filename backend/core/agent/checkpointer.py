from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

def createMemoryCheckpointer() -> MemorySaver:
	return MemorySaver()

@asynccontextmanager
async def openPostgresCheckpointer(postgresUrl: str, maxSize: int = 20) -> AsyncIterator[AsyncPostgresSaver]:
	pool = AsyncConnectionPool(conninfo=postgresUrl, max_size=maxSize, open=False, kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row})
	await pool.open()
	try:
		checkpointer = AsyncPostgresSaver(pool)
		await checkpointer.setup()
		yield checkpointer
	finally:
		await pool.close()
