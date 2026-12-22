-- The upsert key includes tenant_id so one tenant cannot overwrite another tenant's chunks.
-- The new index is created before the old constraint is dropped, so the table is never without a key.
CREATE UNIQUE INDEX IF NOT EXISTS chunks_tenant_doc_chunk_key ON chunks (tenant_id, doc_id, chunk_index);

ALTER TABLE chunks DROP CONSTRAINT IF EXISTS chunks_doc_id_chunk_index_key;
