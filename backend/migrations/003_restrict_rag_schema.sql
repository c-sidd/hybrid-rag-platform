revoke all on schema rag from public, anon, authenticated;
revoke all on all tables in schema rag from public, anon, authenticated;
alter default privileges in schema rag revoke all on tables from public, anon, authenticated;
