"""Configuration loading: YAML + .env, with model routing per role."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class BackendCfg(BaseModel):
    base_url: str
    api_key_env: str | None = None
    api_key: str | None = None


class RoleCfg(BaseModel):
    backend: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 2048
    reasoning_effort: str | None = None
    seed: int | None = None


class EmbeddingsCfg(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    pooling: Literal["cls", "mean"] = "cls"
    query_prefix: str = ""
    batch_size: int = 32
    max_length: int = 512


class RerankCfg(BaseModel):
    enabled: bool = True
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    batch_size: int = 32
    max_length: int = 512


class RetrievalCfg(BaseModel):
    bm25_k: int = 50
    dense_k: int = 50
    rrf_k: int = 60
    top_n: int = 8
    context_blocks: int = 1
    counterevidence: bool = True
    chunk_max_tokens: int = 350


class PathsCfg(BaseModel):
    db: str = "data/policy.db"
    docs_dir: str = "data/docs"
    answers_dir: str = "data/answers"
    reports_dir: str = "reports"
    cache_dir: str = ".cache"


class EvalCfg(BaseModel):
    concurrency: int = 4


class PricingCfg(BaseModel):
    input: float = 0.0
    output: float = 0.0
    input_after: float | None = None
    output_after: float | None = None
    switch_date: str = "2027-01-01"


class _RawLLM(BaseModel):
    backends: dict[str, BackendCfg]
    roles: dict[str, RoleCfg]


class Config(BaseModel):
    llm: _RawLLM
    embeddings: EmbeddingsCfg = Field(default_factory=EmbeddingsCfg)
    rerank: RerankCfg = Field(default_factory=RerankCfg)
    retrieval: RetrievalCfg = Field(default_factory=RetrievalCfg)
    paths: PathsCfg = Field(default_factory=PathsCfg)
    eval: EvalCfg = Field(default_factory=EvalCfg)
    pricing: dict[str, PricingCfg] = Field(default_factory=dict)
    root: Path = Field(default_factory=Path.cwd, exclude=True)

    # -- helpers ----------------------------------------------------------
    def path(self, p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else self.root / pp

    @property
    def db_path(self) -> Path:
        return self.path(self.paths.db)

    def api_key(self, backend: str) -> str | None:
        b = self.llm.backends[backend]
        if b.api_key:
            return b.api_key
        if b.api_key_env:
            return os.environ.get(b.api_key_env)
        return None

    def role(self, name: str) -> RoleCfg:
        if name not in self.llm.roles:
            raise KeyError(f"unknown LLM role: {name}")
        return self.llm.roles[name]

    def cost_usd(self, model: str, tokens_in: int, tokens_out: int, on: date | None = None) -> float:
        p = self.pricing.get(model)
        if p is None:
            return 0.0
        on = on or date.today()
        cin, cout = p.input, p.output
        if p.input_after is not None or p.output_after is not None:
            try:
                switch = date.fromisoformat(p.switch_date)
                if on >= switch:
                    cin = p.input_after if p.input_after is not None else cin
                    cout = p.output_after if p.output_after is not None else cout
            except ValueError:
                pass
        return tokens_in / 1_000_000 * cin + tokens_out / 1_000_000 * cout


def find_root(start: Path | None = None) -> Path:
    env = os.environ.get("POLICYCHECK_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    cur = (start or Path.cwd()).resolve()
    for p in [cur, *cur.parents]:
        if (p / "config" / "default.yaml").exists():
            return p
    return cur


def load_config(root: Path | None = None, config_path: Path | None = None) -> Config:
    root = (root or find_root()).resolve()
    load_dotenv(root / ".env", override=False)
    cfg_file = config_path or (root / "config" / "default.yaml")
    if not cfg_file.exists():
        raise FileNotFoundError(f"config not found: {cfg_file}")
    raw = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    cfg = Config.model_validate(raw)
    cfg.root = root
    return cfg
