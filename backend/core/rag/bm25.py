import math
import re
from collections import Counter
from backend.core.rag.dense import SchemaDoc, SearchHit

def tokenizeIdentifier(rawText: str) -> list[str]:
	stepOne = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", rawText)
	stepTwo = re.sub(r"([a-z\d])([A-Z])", r"\1 \2", stepOne)
	stepThree = re.sub(r"([A-Za-z])(\d)", r"\1 \2", stepTwo)
	stepFour = re.sub(r"(\d)([A-Za-z])", r"\1 \2", stepThree)
	return [match.lower() for match in re.findall(r"[A-Za-z0-9]+", stepFour)]

class Bm25Retriever:
	def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
		self.k1 = k1
		self.b = b
		self.docs: list[SchemaDoc] = []
		self.docLengths: list[int] = []
		self.avgDocLength: float = 0.0
		self.docFreq: dict[str, int] = {}
		self.invertedIndex: dict[str, dict[int, int]] = {}
	def index(self, docs: list[SchemaDoc]) -> None:
		self.docs = list(docs)
		self.docLengths = []
		self.avgDocLength = 0.0
		self.docFreq = {}
		self.invertedIndex = {}
		if not self.docs:
			return
		for docIdx, doc in enumerate(self.docs):
			tokens = tokenizeIdentifier(doc.text)
			self.docLengths.append(len(tokens))
			termCounts = Counter(tokens)
			for term, tf in termCounts.items():
				self.docFreq[term] = self.docFreq.get(term, 0) + 1
				if term not in self.invertedIndex:
					self.invertedIndex[term] = {}
				self.invertedIndex[term][docIdx] = tf
		totalLength = sum(self.docLengths)
		self.avgDocLength = totalLength / len(self.docs)
	def computeIdf(self, term: str) -> float:
		totalDocs = len(self.docs)
		df = self.docFreq.get(term, 0)
		return math.log(((totalDocs - df + 0.5) / (df + 0.5)) + 1.0)
	def search(self, query: str, topK: int = 5) -> list[SearchHit]:
		if not self.docs or self.avgDocLength == 0 or topK <= 0:
			return []
		queryTokens = tokenizeIdentifier(query)
		if not queryTokens:
			return []
		scores: dict[int, float] = {}
		for term in queryTokens:
			postings = self.invertedIndex.get(term)
			if not postings:
				continue
			idf = self.computeIdf(term)
			for docIdx, tf in postings.items():
				docLen = self.docLengths[docIdx]
				normFactor = 1.0 - self.b + self.b * (docLen / self.avgDocLength)
				termScore = idf * ((tf * (self.k1 + 1.0)) / (tf + self.k1 * normFactor))
				scores[docIdx] = scores.get(docIdx, 0.0) + termScore
		ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:topK]
		return [SearchHit(docId=self.docs[docIdx].docId, text=self.docs[docIdx].text, score=score) for docIdx, score in ranked]
