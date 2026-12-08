-- Private schema: PostgREST does not expose these tables to browser clients.
create extension if not exists vector with schema extensions;
create schema if not exists rag;
create table if not exists rag.documents (
  id uuid primary key,
  name text not null,
  owner_id uuid,
  created_at timestamptz default now()
);
create table if not exists rag.chunks (
  id uuid primary key,
  document_id uuid not null references rag.documents(id) on delete cascade,
  page integer not null,
  content text not null,
  embedding extensions.vector(768) not null,
  search tsvector generated always as (to_tsvector('english', content)) stored
);
create index if not exists chunks_document_idx on rag.chunks(document_id);
create index if not exists chunks_search_idx on rag.chunks using gin(search);
create index if not exists chunks_embedding_idx on rag.chunks using hnsw (embedding extensions.vector_cosine_ops);
create table if not exists rag.demo_sessions (
  token_hash text primary key,
  owner_id uuid not null,
  expires timestamptz not null
);
create table if not exists rag.rate_counters (
  key text primary key,
  count integer not null,
  expires timestamptz not null
);
create table if not exists rag.answer_cache (
  key text primary key,
  document_id uuid not null,
  mode text not null,
  embedding extensions.vector(768),
  result jsonb not null,
  expires timestamptz not null
);
create index if not exists answer_cache_lookup_idx on rag.answer_cache(document_id, mode, expires);
