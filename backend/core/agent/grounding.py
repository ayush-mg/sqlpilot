import math
import re
from pydantic import BaseModel
from backend.core.agent.state import ExecutionFacts

class GroundingReport(BaseModel):
	isGrounded: bool
	extractedNumbers: list[float]
	ungroundedNumbers: list[float]

suffixMultipliers = {"k": 1000.0, "m": 1000000.0, "b": 1000000000.0}

def extractNumbersFromProse(text: str) -> list[float]:
	results: list[float] = []
	pattern = r"(-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*([KkMmBb])?"
	for numStr, suffix in re.findall(pattern, text):
		value = float(numStr.replace(",", ""))
		if suffix:
			value *= suffixMultipliers[suffix.lower()]
		results.append(value)
	return results

def collectFactNumbers(facts: ExecutionFacts, question: str = "") -> list[float]:
	allowed: list[float] = [float(facts.rowCount)]
	for row in facts.rows:
		for cell in row:
			if cell is None or isinstance(cell, bool):
				continue
			if isinstance(cell, (int, float)):
				allowed.append(float(cell))
			elif isinstance(cell, str):
				cleaned = cell.strip().replace(",", "")
				if cleaned:
					try:
						allowed.append(float(cleaned))
					except ValueError:
						pass
	allowed.extend(extractNumbersFromProse(question))
	return allowed

def isNumberSupported(candidate: float, allowedNumbers: list[float], relTol: float = 0.01, absTol: float = 0.05) -> bool:
	for ref in allowedNumbers:
		if math.isclose(candidate, ref, rel_tol=relTol, abs_tol=absTol):
			return True
		if math.isclose(candidate, ref * 100.0, rel_tol=relTol, abs_tol=absTol):
			return True
		if math.isclose(candidate * 100.0, ref, rel_tol=relTol, abs_tol=absTol):
			return True
	return False

def verifyNumericGrounding(answerText: str, facts: ExecutionFacts, question: str = "") -> GroundingReport:
	extracted = extractNumbersFromProse(answerText)
	allowed = collectFactNumbers(facts, question=question)
	ungrounded = [num for num in extracted if not isNumberSupported(num, allowed)]
	return GroundingReport(isGrounded=len(ungrounded) == 0, extractedNumbers=extracted, ungroundedNumbers=ungrounded)

def buildDeterministicFallbackAnswer(facts: ExecutionFacts) -> str:
	if not facts.succeeded:
		return f"Query could not be completed: {facts.errorMessage or 'Unknown error.'}"
	if facts.rowCount == 0 or not facts.rows:
		return "Query executed successfully and returned 0 rows."
	previewRows = facts.rows[:5]
	lines = [f"Query returned {facts.rowCount} row(s):"]
	for row in previewRows:
		rowPairs = ", ".join(f"{col}={val}" for col, val in zip(facts.columns, row))
		lines.append(f"- {rowPairs}")
	if facts.truncated or facts.rowCount > 5:
		lines.append(f"(Showing first {len(previewRows)} of {facts.rowCount} rows.)")
	return "\n".join(lines)
