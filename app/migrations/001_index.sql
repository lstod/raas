CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    doc_id         text PRIMARY KEY,
    connector      text NOT NULL,
    path           text NOT NULL UNIQUE,
    title          text NOT NULL,
    content_hash   text NOT NULL,
    acl_hash       text NOT NULL,
    meta_hash      text NOT NULL,
    acl            text[] NOT NULL,
    effective_date date,
    supersedes     text,
    superseded     boolean NOT NULL DEFAULT false,
    version        int,
    doc_type       text,
    stat_size      bigint,
    stat_mtime_ns  bigint,
    updated_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX documents_supersedes ON documents (supersedes) WHERE supersedes IS NOT NULL;

CREATE TABLE chunks (
    chunk_id   text PRIMARY KEY,
    doc_id     text NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    n          int NOT NULL,
    title      text NOT NULL,
    text       text NOT NULL,
    tsv        tsvector NOT NULL,
    embedding  vector(384) NOT NULL,
    chunk_hash text NOT NULL,
    acl        text[] NOT NULL,
    superseded boolean NOT NULL DEFAULT false
);
CREATE INDEX chunks_doc ON chunks (doc_id);
CREATE INDEX chunks_tsv ON chunks USING gin (tsv);
CREATE INDEX chunks_acl ON chunks USING gin (acl);
CREATE INDEX chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE TABLE group_members (
    group_id  text NOT NULL,
    member_id text NOT NULL,
    PRIMARY KEY (group_id, member_id)
);
CREATE INDEX group_members_member ON group_members (member_id);

CREATE TABLE index_cursors (
    connector  text PRIMARY KEY,
    cursor     text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE index_runs (
    run_id      bigserial PRIMARY KEY,
    started_at  timestamptz NOT NULL,
    finished_at timestamptz,
    mode        text NOT NULL,
    stats       jsonb
);

CREATE TABLE embedding_cache (
    chunk_hash text PRIMARY KEY,
    embedding  vector(384) NOT NULL
);
