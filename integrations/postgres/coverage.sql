-- An isolated copy. This probe never changes the ledger or the audit contract.
BEGIN;
SET LOCAL ROLE sk_owner;
CREATE TABLE sk_guard.coverage_demo AS TABLE sk_guard.ledger;
ALTER TABLE sk_guard.coverage_demo ENABLE ROW LEVEL SECURITY;
CREATE POLICY even_orders ON sk_guard.coverage_demo
    FOR SELECT TO sk_observer USING (order_id % 2 = 0);
CREATE VIEW sk_guard.coverage_subset AS
    SELECT * FROM sk_guard.coverage_demo WHERE order_id % 2 = 0;
CREATE VIEW sk_guard.coverage_invoker WITH (security_invoker=true) AS
    SELECT * FROM sk_guard.coverage_demo;
GRANT SELECT ON sk_guard.coverage_demo, sk_guard.coverage_subset, sk_guard.coverage_invoker
    TO sk_observer;
COMMIT;
