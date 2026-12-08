create table if not exists rag.demo_sessions (
  token_hash text primary key, owner_id uuid not null, expires timestamptz not null
);
create table if not exists rag.rate_counters (
  key text primary key, count integer not null, expires timestamptz not null
);
create table if not exists rag.answer_cache (
  key text primary key, document_id uuid not null, mode text not null,
  embedding extensions.vector(768), result jsonb not null, expires timestamptz not null
);
create index if not exists answer_cache_lookup_idx on rag.answer_cache(document_id, mode, expires);
revoke all on all tables in schema rag from public, anon, authenticated;
