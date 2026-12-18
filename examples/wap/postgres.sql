-- PostgreSQL 17. Run once in an empty, disposable database.
-- Inline UTF-8 payloads make the entire immutable revision visible in the demo.
CREATE TABLE revisions (
  dataset text NOT NULL, scope text NOT NULL, revision text NOT NULL,
  payload bytea NOT NULL, PRIMARY KEY (dataset, scope, revision)
);
CREATE TABLE heads (
  dataset text NOT NULL, scope text NOT NULL, revision text NOT NULL,
  generation bigint NOT NULL CHECK (generation >= 0),
  policy_digest bytea NOT NULL CHECK (octet_length(policy_digest) = 32),
  PRIMARY KEY (dataset, scope),
  FOREIGN KEY (dataset, scope, revision) REFERENCES revisions
);
CREATE TABLE audits (
  audit_id text PRIMARY KEY,
  dataset text NOT NULL, scope text NOT NULL,
  base_revision text NOT NULL, base_generation bigint NOT NULL,
  candidate_revision text NOT NULL, candidate_digest bytea NOT NULL,
  policy_digest bytea NOT NULL,
  verdict text NOT NULL CHECK (verdict IN ('pass','hold','reject')),
  FOREIGN KEY (dataset, scope, candidate_revision) REFERENCES revisions
);
CREATE TABLE receipts (
  audit_id text PRIMARY KEY REFERENCES audits,
  dataset text NOT NULL, scope text NOT NULL, generation bigint NOT NULL,
  UNIQUE (dataset, scope, generation)
);
CREATE VIEW published AS
  SELECT h.dataset, h.scope, h.revision, h.generation,
         convert_from(r.payload,'UTF8') AS payload
  FROM heads h JOIN revisions r USING (dataset, scope, revision);

CREATE FUNCTION deny_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  RAISE EXCEPTION 'append only';
END $$;
CREATE TRIGGER freeze_rows BEFORE UPDATE OR DELETE ON revisions
  FOR EACH ROW EXECUTE FUNCTION deny_change();
CREATE TRIGGER freeze_audits BEFORE UPDATE OR DELETE ON audits
  FOR EACH ROW EXECUTE FUNCTION deny_change();
CREATE TRIGGER freeze_receipts BEFORE UPDATE OR DELETE ON receipts
  FOR EACH ROW EXECUTE FUNCTION deny_change();

-- Invoke once per transaction, using READ COMMITTED. The caller must commit.
CREATE FUNCTION publish(p_dataset text, p_scope text, p_candidate text, p_id text)
RETURNS text LANGUAGE plpgsql AS $$
DECLARE next_gen bigint;
BEGIN
  PERFORM 1 FROM heads h WHERE h.dataset=p_dataset AND h.scope=p_scope FOR UPDATE;
  IF NOT FOUND THEN RETURN 'held'; END IF;

  IF EXISTS (SELECT 1 FROM receipts s JOIN audits a USING (audit_id)
             WHERE s.audit_id=p_id AND s.dataset=p_dataset AND s.scope=p_scope
               AND a.candidate_revision=p_candidate)
  THEN RETURN 'already_applied'; END IF;

  UPDATE heads h SET revision=a.candidate_revision, generation=h.generation+1
    FROM audits a JOIN revisions r ON r.dataset=a.dataset AND r.scope=a.scope
      AND r.revision=a.candidate_revision
    WHERE a.audit_id=p_id AND a.verdict='pass'
      AND h.dataset=p_dataset AND h.scope=p_scope
      AND a.dataset=h.dataset AND a.scope=h.scope
      AND a.base_revision=h.revision AND a.base_generation=h.generation
      AND a.candidate_revision=p_candidate AND p_candidate<>h.revision
      AND a.candidate_digest=sha256(r.payload) AND a.policy_digest=h.policy_digest
    RETURNING h.generation INTO next_gen;
  IF NOT FOUND THEN RETURN 'held'; END IF;
  INSERT INTO receipts VALUES (p_id,p_dataset,p_scope,next_gen);
  RETURN 'applied';
END $$;

-- Write. Only the view is consumer-facing. Generation 7 is the trusted seed.
INSERT INTO revisions VALUES
  ('sales','day1','v1','[10,20]'), ('sales','day1','v2','[10,21]'),
  ('sales','day1','v3','[11,20]');
INSERT INTO heads VALUES ('sales','day1','v1',7,sha256('rules_v1'));
SELECT * FROM published;

-- Audit. Stand-ins for trusted, authenticated audit results, including failures.
INSERT INTO audits VALUES
  ('ok2','sales','day1','v1',7,'v2',sha256('[10,21]'),sha256('rules_v1'),'pass'),
  ('ok3','sales','day1','v1',7,'v3',sha256('[11,20]'),sha256('rules_v1'),'pass'),
  ('wrong','sales','day1','v1',7,'v2',sha256('[11,20]'),sha256('rules_v1'),'pass'),
  ('old','sales','day1','v1',7,'v2',sha256('[10,21]'),sha256('rules_v0'),'pass'),
  ('wait','sales','day1','v1',7,'v2',sha256('[10,21]'),sha256('rules_v1'),'hold'),
  ('fail','sales','day1','v1',7,'v2',sha256('[10,21]'),sha256('rules_v1'),'reject');

-- Publish. In psql each SELECT is one transaction with autocommit enabled.
SELECT publish('sales','day1','v2','missing');
SELECT publish('sales','day1','v2','wrong');
SELECT publish('sales','day1','v2','old');
SELECT publish('sales','day1','v2','wait');
SELECT publish('sales','day1','v2','fail');
SELECT publish('sales','day1','v3','ok2');
SELECT publish('sales','day1','v2','ok2');
SELECT publish('sales','day1','v2','ok2'); -- retry after a lost reply
SELECT publish('sales','day1','v3','ok3'); -- stale parent
SELECT * FROM published;

-- Rollback is a separately audited publication, with a fresh generation.
INSERT INTO audits VALUES
  ('back','sales','day1','v2',8,'v1',sha256('[10,20]'),sha256('rules_v1'),'pass');
SELECT publish('sales','day1','v1','back');
SELECT publish('sales','day1','v3','ok3'); -- same base revision, wrong generation
SELECT publish('sales','day1','v2','ok2'); -- historical receipt, no new write
SELECT * FROM published;
SELECT * FROM receipts ORDER BY generation;
