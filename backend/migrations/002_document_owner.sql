alter table rag.documents add column if not exists owner_id uuid;
create index if not exists documents_owner_idx on rag.documents(owner_id);
