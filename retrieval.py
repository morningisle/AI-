# =============================================================================
# retrieval.py — 混合检索模块
# 架构层：数据与知识层 3.1 — 混合检索模块
# 实现：BM25关键词检索 + FAISS向量检索 + Rerank重排序
# =============================================================================

import json, math, re, os
from pathlib import Path
from typing import List, Tuple
import numpy as np

from config import (
    KNOWLEDGE_TXT_FILE, VECTOR_INDEX_DIR,
    EMBEDDING_MODEL, CHUNK_SIZE, CHUNK_OVERLAP,
    RETRIEVAL_TOP_K, RERANK_TOP_K
)

_chunks: List[str] = []
_bm25_index = None
_faiss_index = None
_embedder = None
_initialized = False


def _split_text_into_chunks(text: str) -> List[str]:
    """将知识库文本按模块分块"""
    modules = re.split(r'={10,}', text)
    chunks = []
    for module in modules:
        module = module.strip()
        if not module or len(module) < 30:
            continue
        if len(module) <= CHUNK_SIZE:
            chunks.append(module)
            continue
        paragraphs = module.split('\n\n')
        current = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(current) + len(para) <= CHUNK_SIZE:
                current = (current + "\n" + para).strip()
            else:
                if len(current) > 30:
                    chunks.append(current)
                current = para
        if len(current) > 30:
            chunks.append(current)
    return chunks


class SimpleBM25:
    """轻量 BM25 实现，支持中文字符 bigram 分词"""

    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.corpus_size = 0
        self.avgdl = 0
        self.doc_freqs = []
        self.idf = {}
        self.doc_len = []

    def _tokenize(self, text: str) -> List[str]:
        text = re.sub(r'[^\w\u4e00-\u9fff]', ' ', text)
        tokens = []
        for w in text.split():
            if len(w) == 1:
                tokens.append(w)
            else:
                for i in range(len(w) - 1):
                    tokens.append(w[i:i+2])
                tokens.append(w)
        return tokens

    def fit(self, corpus: List[str]):
        self.corpus_size = len(corpus)
        tokenized = [self._tokenize(d) for d in corpus]
        self.doc_len = [len(t) for t in tokenized]
        self.avgdl = sum(self.doc_len) / self.corpus_size if self.corpus_size else 1
        all_vocab = set()
        for tokens in tokenized:
            freq = {}
            for t in tokens:
                freq[t] = freq.get(t, 0) + 1
                all_vocab.add(t)
            self.doc_freqs.append(freq)
        for token in all_vocab:
            df = sum(1 for f in self.doc_freqs if token in f)
            self.idf[token] = math.log((self.corpus_size - df + 0.5) / (df + 0.5) + 1)

    def get_top_k(self, query: str, k: int) -> List[Tuple[int, float]]:
        query_tokens = self._tokenize(query)
        scores = [0.0] * self.corpus_size
        for token in query_tokens:
            if token not in self.idf:
                continue
            idf = self.idf[token]
            for i, freq in enumerate(self.doc_freqs):
                if token not in freq:
                    continue
                tf = freq[token]
                dl = self.doc_len[i]
                num = tf * (self.k1 + 1)
                den = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[i] += idf * (num / den)
        top_k = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:k]
        return [(i, s) for i, s in top_k if s > 0]


def _get_embedder():
    global _embedder
    if _embedder is None:
        try:
            from sentence_transformers import SentenceTransformer
            print(f"[检索] 加载 embedding 模型: {EMBEDDING_MODEL}")
            _embedder = SentenceTransformer(EMBEDDING_MODEL)
            print("[检索] Embedding 模型加载完成")
        except ImportError:
            print("[检索] 警告: sentence-transformers 未安装，仅使用 BM25")
            _embedder = None
    return _embedder


def _build_faiss_index(chunks: List[str]):
    try:
        import faiss
        embedder = _get_embedder()
        if embedder is None:
            return None
        print(f"[检索] 构建向量索引，共 {len(chunks)} 块...")
        embs = embedder.encode(chunks, show_progress_bar=False, normalize_embeddings=True)
        embs = embs.astype(np.float32)
        index = faiss.IndexFlatIP(embs.shape[1])
        index.add(embs)
        print("[检索] FAISS 索引构建完成")
        return index
    except ImportError:
        print("[检索] 警告: faiss-cpu 未安装，仅使用 BM25")
        return None


def initialize_retrieval():
    """启动时调用一次，初始化检索模块"""
    global _chunks, _bm25_index, _faiss_index, _initialized
    if _initialized:
        return
    print("[检索] 初始化检索模块...")
    if not KNOWLEDGE_TXT_FILE.exists():
        print(f"[检索] 知识库文件不存在: {KNOWLEDGE_TXT_FILE}")
        _initialized = True
        return
    with open(KNOWLEDGE_TXT_FILE, "r", encoding="utf-8") as f:
        raw_text = f.read()
    _chunks = _split_text_into_chunks(raw_text)
    print(f"[检索] 分块完成，共 {len(_chunks)} 块")
    _bm25_index = SimpleBM25()
    _bm25_index.fit(_chunks)
    print("[检索] BM25 索引完成")

    VECTOR_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = VECTOR_INDEX_DIR / "faiss.index"
    hash_file = VECTOR_INDEX_DIR / "chunks_hash.txt"
    current_hash = str(hash(tuple(_chunks)))

    if cache_file.exists() and hash_file.exists() and hash_file.read_text().strip() == current_hash:
        try:
            import faiss
            _faiss_index = faiss.read_index(str(cache_file))
            print("[检索] 向量索引缓存加载完成")
        except Exception as e:
            print(f"[检索] 缓存加载失败: {e}")
            _faiss_index = _build_faiss_index(_chunks)
    else:
        _faiss_index = _build_faiss_index(_chunks)
        if _faiss_index:
            try:
                import faiss
                faiss.write_index(_faiss_index, str(cache_file))
                hash_file.write_text(current_hash)
            except Exception:
                pass

    _initialized = True
    print("[检索] 检索模块就绪")


def hybrid_search(query: str, top_k: int = RERANK_TOP_K) -> str:
    """
    混合检索：BM25 + 向量 + Rerank
    返回拼接好的相关知识文本，直接注入 LLM Prompt
    """
    if not _initialized:
        initialize_retrieval()
    if not _chunks:
        return "（知识库暂未加载）"

    candidate_scores: dict = {}

    # BM25 检索（权重 40%）
    bm25_results = _bm25_index.get_top_k(query, RETRIEVAL_TOP_K)
    if bm25_results:
        max_score = max(s for _, s in bm25_results) or 1
        for idx, score in bm25_results:
            candidate_scores[idx] = candidate_scores.get(idx, 0) + (score / max_score) * 0.4

    # 向量检索（权重 60%）
    if _faiss_index is not None:
        try:
            embedder = _get_embedder()
            if embedder:
                import faiss
                vec = embedder.encode([query], normalize_embeddings=True).astype(np.float32)
                scores, indices = _faiss_index.search(vec, RETRIEVAL_TOP_K)
                for score, idx in zip(scores[0], indices[0]):
                    if idx >= 0:
                        candidate_scores[idx] = candidate_scores.get(idx, 0) + float(score) * 0.6
        except Exception as e:
            print(f"[检索] 向量检索错误: {e}")

    sorted_candidates = sorted(candidate_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    if not sorted_candidates:
        return "（未找到相关知识）"

    result_texts = [_chunks[idx] for idx, _ in sorted_candidates if 0 <= idx < len(_chunks)]
    return "\n\n---\n\n".join(result_texts)
