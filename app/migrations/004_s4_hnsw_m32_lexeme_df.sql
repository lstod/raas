DROP INDEX chunks_embedding;
CREATE INDEX chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 32, ef_construction = 200);
CREATE TABLE lexeme_df (lexeme text PRIMARY KEY, ndoc integer NOT NULL);
CREATE TABLE lexeme_df_total (singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
                              n_chunks bigint NOT NULL, refreshed_at timestamptz NOT NULL DEFAULT now());
