import re
import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

polarityMap = {
	"top": "high",
	"highest": "high",
	"max": "high",
	"maximum": "high",
	"largest": "high",
	"most": "high",
	"best": "high",
	"asc": "asc",
	"ascending": "asc",
	"bottom": "low",
	"lowest": "low",
	"min": "low",
	"minimum": "low",
	"smallest": "low",
	"least": "low",
	"worst": "low",
	"desc": "desc",
	"descending": "desc",
	"not": "neg",
	"exclude": "neg",
	"excluding": "neg",
	"except": "neg",
	"without": "neg",
	"no": "neg",
}
aggregationMap = {
	"sum": "sum",
	"total": "sum",
	"avg": "avg",
	"average": "avg",
	"mean": "avg",
	"count": "count",
	"distinct": "distinct",
	"unique": "distinct",
	"median": "median",
}

def extractNumbers(text: str) -> set[float]:
	return {float(match) for match in re.findall(r"-?\d+(?:\.\d+)?", text)}

def extractSignalTokens(text: str) -> tuple[set[str], set[str]]:
	words = re.findall(r"[a-z]+", text.lower())
	polarityTokens = {polarityMap[word] for word in words if word in polarityMap}
	aggTokens = {aggregationMap[word] for word in words if word in aggregationMap}
	return polarityTokens, aggTokens

def extractQuotedLiterals(text: str) -> set[str]:
	singles = re.findall(r"'([^']*)'", text)
	doubles = re.findall(r'"([^"]*)"', text)
	return {val.strip().lower() for val in singles + doubles if val.strip()}

def collectSqlLiteral(node: exp.Expression | None, strLiterals: set[str], numLiterals: set[float]) -> None:
	if isinstance(node, exp.Literal):
		if node.is_string:
			cleaned = node.this.strip().lower()
			if cleaned:
				strLiterals.add(cleaned)
		else:
			try:
				numLiterals.add(float(node.this))
			except ValueError:
				pass

def extractSqlFilterLiterals(sql: str) -> tuple[set[str], set[float]]:
	try:
		tree = sqlglot.parse_one(sql, read="sqlite")
	except ParseError:
		return set(), set()
	strLiterals: set[str] = set()
	numLiterals: set[float] = set()
	binaryTypes = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.ILike)
	for node in tree.walk():
		if isinstance(node, binaryTypes):
			collectSqlLiteral(node.left, strLiterals, numLiterals)
			collectSqlLiteral(node.right, strLiterals, numLiterals)
		elif isinstance(node, exp.In):
			for item in node.expressions:
				collectSqlLiteral(item, strLiterals, numLiterals)
		elif isinstance(node, exp.Between):
			collectSqlLiteral(node.args.get("low"), strLiterals, numLiterals)
			collectSqlLiteral(node.args.get("high"), strLiterals, numLiterals)
		elif isinstance(node, exp.Limit):
			collectSqlLiteral(node.expression, strLiterals, numLiterals)
	return strLiterals, numLiterals

def isSemanticCacheSafe(incomingQuestion: str, cachedQuestion: str, cachedSql: str) -> tuple[bool, str]:
	incomingNums = extractNumbers(incomingQuestion)
	cachedNums = extractNumbers(cachedQuestion)
	if incomingNums != cachedNums:
		return False, "numeric_mismatch"
	if extractQuotedLiterals(incomingQuestion) != extractQuotedLiterals(cachedQuestion):
		return False, "quoted_literal_mismatch"
	inPolarity, inAgg = extractSignalTokens(incomingQuestion)
	cachedPolarity, cachedAgg = extractSignalTokens(cachedQuestion)
	if inPolarity != cachedPolarity:
		return False, "polarity_mismatch"
	if inAgg != cachedAgg:
		return False, "aggregation_mismatch"
	sqlStrings, sqlNums = extractSqlFilterLiterals(cachedSql)
	incomingLower = incomingQuestion.lower()
	cachedLower = cachedQuestion.lower()
	for lit in sqlStrings:
		if lit in cachedLower and lit not in incomingLower:
			return False, f"sql_string_literal_mismatch:{lit}"
	for num in sqlNums:
		if num in cachedNums and num not in incomingNums:
			return False, f"sql_number_literal_mismatch:{num}"
	return True, "ok"
