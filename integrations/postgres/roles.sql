-- Disposable PostgreSQL only. Create these group roles in a fresh cluster.
BEGIN;
CREATE ROLE sk_owner NOLOGIN;
CREATE ROLE sk_authority NOLOGIN;
CREATE ROLE sk_writer NOLOGIN;
CREATE ROLE sk_observer NOLOGIN;
CREATE ROLE sk_auditor NOLOGIN;
CREATE ROLE sk_publisher NOLOGIN;
CREATE ROLE sk_reader NOLOGIN;
COMMIT;
