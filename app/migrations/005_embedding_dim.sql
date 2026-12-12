DO $$
DECLARE
    target_dim integer := {{EMBEDDING_DIM}};
    column_dim integer;
BEGIN
    SELECT atttypmod INTO column_dim FROM pg_attribute WHERE attrelid = 'chunks'::regclass AND attname = 'embedding';
    IF column_dim = target_dim THEN
        RETURN;
    END IF;
    IF EXISTS (SELECT 1 FROM chunks) OR EXISTS (SELECT 1 FROM embedding_cache) THEN
        RAISE EXCEPTION 'chunks.embedding is vector(%) and the index or embedding cache holds rows, so it cannot become vector(%). Re-index into a fresh database instead: python -m scripts.fresh_db, then python -m scripts.embedding_cache import --path <a cache of the configured embedder>, then python -m indexer.run (with --source runs/source-10x for the 10x corpus)', column_dim, target_dim;
    END IF;
    DROP INDEX chunks_embedding;
    EXECUTE format('ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(%s)', target_dim);
    EXECUTE format('ALTER TABLE embedding_cache ALTER COLUMN embedding TYPE vector(%s)', target_dim);
    CREATE INDEX chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 32, ef_construction = 200);
END
$$;
