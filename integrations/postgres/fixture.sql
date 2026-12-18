-- Synthetic source and isolated drafts. The operator bootstraps a head separately.
BEGIN;
SET LOCAL ROLE sk_owner;
CREATE TABLE sk_guard.ledger (
    window_id bigint NOT NULL, order_id bigint NOT NULL, price_cents bigint NOT NULL,
    PRIMARY KEY (window_id,order_id)
);
INSERT INTO sk_guard.ledger
SELECT 42, i, CASE WHEN i<=750 THEN 200 WHEN i<=990 THEN 2000 ELSE 12000 END
FROM generate_series(1,1000) AS i;
GRANT SELECT ON sk_guard.ledger TO sk_observer;

-- Simulate independent source rows for the writer. The writer cannot edit the ledger.
SET LOCAL ROLE sk_writer;
SELECT sk_guard.stage('orders','day'||t,rev,t,
        jsonb_agg(jsonb_build_object('order_id',i,'price_cents',
            CASE WHEN rev='swapped' AND i=1 THEN 12000
                 WHEN rev='swapped' AND i=1000 THEN 200
                 ELSE (CASE WHEN i<=750 THEN 200 WHEN i<=990 THEN 2000 ELSE 12000 END)
                    - CASE WHEN rev='old' THEN 1 ELSE 0 END END) ORDER BY i))
FROM generate_series(1,1000) AS i
CROSS JOIN (VALUES (40,'hist40'), (41,'hist41'), (42,'old'), (42,'swapped'), (42,'good')) v(t,rev)
GROUP BY t,rev ORDER BY t,rev;

SET LOCAL ROLE sk_owner;
CREATE VIEW sk_guard.orders_history AS
    SELECT window_id, order_id, price_cents FROM sk_guard.revision_rows
    WHERE dataset='orders' AND (scope,revision) IN (('day40','hist40'),('day41','hist41'));
-- The current view always tracks the head, including after publication.
CREATE VIEW sk_guard.orders_current AS
    SELECT window_id, order_id, price_cents FROM sk_guard.published
    WHERE dataset='orders' AND scope='day42';
CREATE VIEW sk_guard.orders_swapped AS
    SELECT window_id, order_id, price_cents FROM sk_guard.revision_rows
    WHERE dataset='orders' AND scope='day42' AND revision='swapped';
CREATE VIEW sk_guard.orders_good AS
    SELECT window_id, order_id, price_cents FROM sk_guard.revision_rows
    WHERE dataset='orders' AND scope='day42' AND revision='good';
GRANT SELECT ON sk_guard.orders_history, sk_guard.orders_current, sk_guard.orders_swapped,
    sk_guard.orders_good TO sk_observer;
COMMIT;
