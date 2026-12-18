-- MySQL 8.4. Run once in an empty, disposable database.
-- Binary fields preserve exact IDs and payload bytes.
CREATE TABLE revisions (
  dataset VARBINARY(64) NOT NULL, scope VARBINARY(64) NOT NULL,
  revision VARBINARY(64) NOT NULL, payload BLOB NOT NULL,
  PRIMARY KEY (dataset, scope, revision)
) ENGINE=InnoDB;
CREATE TABLE heads (
  dataset VARBINARY(64) NOT NULL, scope VARBINARY(64) NOT NULL,
  revision VARBINARY(64) NOT NULL, generation BIGINT UNSIGNED NOT NULL,
  policy_digest BINARY(32) NOT NULL, PRIMARY KEY (dataset, scope),
  FOREIGN KEY (dataset, scope, revision) REFERENCES revisions(dataset, scope, revision)
) ENGINE=InnoDB;
CREATE TABLE audits (
  audit_id VARBINARY(64) PRIMARY KEY,
  dataset VARBINARY(64) NOT NULL, scope VARBINARY(64) NOT NULL,
  base_revision VARBINARY(64) NOT NULL, base_generation BIGINT UNSIGNED NOT NULL,
  candidate_revision VARBINARY(64) NOT NULL, candidate_digest BINARY(32) NOT NULL,
  policy_digest BINARY(32) NOT NULL,
  verdict VARBINARY(8) NOT NULL CHECK (verdict IN ('pass','hold','reject')),
  FOREIGN KEY (dataset, scope, candidate_revision) REFERENCES revisions(dataset, scope, revision)
) ENGINE=InnoDB;
CREATE TABLE receipts (
  audit_id VARBINARY(64) PRIMARY KEY,
  dataset VARBINARY(64) NOT NULL, scope VARBINARY(64) NOT NULL,
  generation BIGINT UNSIGNED NOT NULL, UNIQUE (dataset, scope, generation),
  FOREIGN KEY (audit_id) REFERENCES audits(audit_id)
) ENGINE=InnoDB;
CREATE VIEW published AS
  SELECT h.dataset, h.scope, h.revision, h.generation,
         CONVERT(r.payload USING utf8mb4) AS payload
  FROM heads h JOIN revisions r USING (dataset, scope, revision);

CREATE TRIGGER freeze_rows_u BEFORE UPDATE ON revisions
  FOR EACH ROW SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='append only';
CREATE TRIGGER freeze_rows_d BEFORE DELETE ON revisions
  FOR EACH ROW SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='append only';
CREATE TRIGGER freeze_audits_u BEFORE UPDATE ON audits
  FOR EACH ROW SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='append only';
CREATE TRIGGER freeze_audits_d BEFORE DELETE ON audits
  FOR EACH ROW SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='append only';
CREATE TRIGGER freeze_receipts_u BEFORE UPDATE ON receipts
  FOR EACH ROW SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='append only';
CREATE TRIGGER freeze_receipts_d BEFORE DELETE ON receipts
  FOR EACH ROW SIGNAL SQLSTATE '45000' SET MESSAGE_TEXT='append only';

-- Owns its transaction. Always use a dedicated connection without pending work.
DELIMITER //
CREATE PROCEDURE publish(IN p_dataset VARBINARY(64), IN p_scope VARBINARY(64),
                         IN p_candidate VARBINARY(64), IN p_id VARBINARY(64))
SQL SECURITY INVOKER
BEGIN
  DECLARE prior_gen BIGINT UNSIGNED DEFAULT NULL;
  DECLARE outcome VARCHAR(24) DEFAULT 'held';
  DECLARE EXIT HANDLER FOR SQLEXCEPTION BEGIN ROLLBACK; RESIGNAL; END;
  START TRANSACTION;
  SELECT generation INTO prior_gen FROM heads
    WHERE dataset=p_dataset AND scope=p_scope FOR UPDATE;

  IF EXISTS (SELECT 1 FROM receipts s JOIN audits a USING (audit_id)
             WHERE s.audit_id=p_id AND s.dataset=p_dataset AND s.scope=p_scope
               AND a.candidate_revision=p_candidate)
  THEN SET outcome='already_applied';
  ELSE
    UPDATE heads h
      JOIN audits a ON a.dataset=h.dataset AND a.scope=h.scope
      JOIN revisions r ON r.dataset=a.dataset AND r.scope=a.scope
                       AND r.revision=a.candidate_revision
      SET h.revision=a.candidate_revision, h.generation=prior_gen+1
      WHERE a.audit_id=p_id AND a.verdict='pass'
        AND h.dataset=p_dataset AND h.scope=p_scope
        AND a.base_revision=h.revision AND a.base_generation=h.generation
        AND a.candidate_revision=p_candidate AND p_candidate<>h.revision
        AND a.candidate_digest=UNHEX(SHA2(r.payload,256)) AND a.policy_digest=h.policy_digest;
    IF ROW_COUNT()=1 THEN
      INSERT INTO receipts VALUES (p_id,p_dataset,p_scope,prior_gen+1);
      SET outcome='applied';
    END IF;
  END IF;
  COMMIT;
  SELECT outcome;
END//
DELIMITER ;

-- Write. Generation 7 is the trusted seed.
INSERT INTO revisions VALUES
  ('sales','day1','v1','[10,20]'), ('sales','day1','v2','[10,21]'),
  ('sales','day1','v3','[11,20]');
SET @policy=UNHEX(SHA2('rules_v1',256)), @v1=UNHEX(SHA2('[10,20]',256)),
    @v2=UNHEX(SHA2('[10,21]',256)), @v3=UNHEX(SHA2('[11,20]',256));
INSERT INTO heads VALUES ('sales','day1','v1',7,@policy);
SELECT * FROM published;

-- Audit. Stand-ins for trusted, authenticated audit results, including failures.
INSERT INTO audits VALUES
  ('ok2','sales','day1','v1',7,'v2',@v2,@policy,'pass'),
  ('ok3','sales','day1','v1',7,'v3',@v3,@policy,'pass'),
  ('wrong','sales','day1','v1',7,'v2',@v3,@policy,'pass'),
  ('old','sales','day1','v1',7,'v2',@v2,UNHEX(SHA2('rules_v0',256)),'pass'),
  ('wait','sales','day1','v1',7,'v2',@v2,@policy,'hold'),
  ('fail','sales','day1','v1',7,'v2',@v2,@policy,'reject');

CALL publish('sales','day1','v2','missing');
CALL publish('sales','day1','v2','wrong');
CALL publish('sales','day1','v2','old');
CALL publish('sales','day1','v2','wait');
CALL publish('sales','day1','v2','fail');
CALL publish('sales','day1','v3','ok2');
CALL publish('sales','day1','v2','ok2');
CALL publish('sales','day1','v2','ok2');
CALL publish('sales','day1','v3','ok3');
SELECT * FROM published;

-- Fresh approval for rollback. Stale generation 7 remains unusable.
INSERT INTO audits VALUES ('back','sales','day1','v2',8,'v1',@v1,@policy,'pass');
CALL publish('sales','day1','v1','back');
CALL publish('sales','day1','v3','ok3');
CALL publish('sales','day1','v2','ok2');
SELECT * FROM published;
SELECT * FROM receipts ORDER BY generation;
