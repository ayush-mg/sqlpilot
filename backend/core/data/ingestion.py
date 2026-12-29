import csv
import math
import re
import sqlite3
from pathlib import Path
from pypdf import PdfReader
from backend.core.rag.dense import SchemaDoc

def sanitizeName(rawName: str, fallbackPrefix: str = "col") -> str:
	cleaned = re.sub(r"[^a-z0-9]+", "_", rawName.strip().lower()).strip("_")
	if not cleaned:
		cleaned = fallbackPrefix
	if cleaned[0].isdigit():
		cleaned = f"{fallbackPrefix}_{cleaned}"
	return cleaned

def inferColumnType(values: list[str]) -> str:
	nonEmpty = [val.strip() for val in values if val is not None and val.strip() != ""]
	if not nonEmpty:
		return "TEXT"
	isInt = True
	for val in nonEmpty:
		try:
			int(val)
		except ValueError:
			isInt = False
			break
	if isInt:
		return "INTEGER"
	isReal = True
	for val in nonEmpty:
		try:
			parsed = float(val)
			if not math.isfinite(parsed):
				isReal = False
				break
		except ValueError:
			isReal = False
			break
	if isReal:
		return "REAL"
	return "TEXT"

def convertCellValue(rawVal: str | None, sqlType: str) -> int | float | str | None:
	if rawVal is None or rawVal.strip() == "":
		return None
	cleaned = rawVal.strip()
	if sqlType == "INTEGER":
		return int(cleaned)
	if sqlType == "REAL":
		return float(cleaned)
	return cleaned

def deduplicateNames(names: list[str]) -> list[str]:
	used: set[str] = set()
	result: list[str] = []
	for name in names:
		candidate = name
		suffix = 2
		while candidate in used:
			candidate = f"{name}_{suffix}"
			suffix += 1
		used.add(candidate)
		result.append(candidate)
	return result

def ingestCsvFiles(csvPaths: list[Path], dbPath: Path) -> list[SchemaDoc]:
	dbPath.parent.mkdir(parents=True, exist_ok=True)
	if dbPath.exists():
		dbPath.unlink()
	docs: list[SchemaDoc] = []
	tableNames = deduplicateNames([sanitizeName(csvPath.stem, fallbackPrefix="tbl") for csvPath in csvPaths])
	conn = sqlite3.connect(dbPath)
	try:
		for csvPath, tableName in zip(csvPaths, tableNames):
			with csvPath.open("r", encoding="utf-8-sig", newline="") as handle:
				reader = csv.reader(handle)
				header = next(reader, None)
				if not header:
					continue
				rows = list(reader)
			colNames = deduplicateNames([sanitizeName(rawCol, fallbackPrefix="col") for rawCol in header])
			colTypes: list[str] = []
			for colIdx in range(len(colNames)):
				colValues = [row[colIdx] if colIdx < len(row) else "" for row in rows]
				sqlType = inferColumnType(colValues)
				colTypes.append(sqlType)
				samples: list[str] = []
				for val in colValues:
					trimmed = val.strip()
					if trimmed and trimmed not in samples:
						samples.append(trimmed)
					if len(samples) == 3:
						break
				sampleStr = ", ".join(samples) if samples else "none"
				docs.append(SchemaDoc(docId=f"{tableName}.{colNames[colIdx]}", text=f"{tableName}.{colNames[colIdx]} ({sqlType}): samples [{sampleStr}]"))
			colDefs = ", ".join(f'"{colName}" {sqlType}' for colName, sqlType in zip(colNames, colTypes))
			conn.execute(f'CREATE TABLE "{tableName}" ({colDefs})')
			if rows:
				placeholders = ", ".join("?" for _ in colNames)
				insertSql = f'INSERT INTO "{tableName}" VALUES ({placeholders})'
				convertedRows = [tuple(convertCellValue(row[colIdx] if colIdx < len(row) else None, colTypes[colIdx]) for colIdx in range(len(colNames))) for row in rows]
				conn.executemany(insertSql, convertedRows)
		conn.commit()
	finally:
		conn.close()
	return docs

def extractPdfGlossary(pdfPath: Path) -> list[SchemaDoc]:
	reader = PdfReader(pdfPath)
	docs: list[SchemaDoc] = []
	for pageIdx, page in enumerate(reader.pages, start=1):
		text = (page.extract_text() or "").strip()
		if text:
			docs.append(SchemaDoc(docId=f"pdf_{pdfPath.stem}_p{pageIdx}", text=text))
	return docs
