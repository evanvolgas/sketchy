-- Reference protocol for small order batches in a fresh PostgreSQL 17 database.
-- This example deliberately stores whole sealed batches. See README before use.
BEGIN;
CREATE SCHEMA sk_guard AUTHORIZATION sk_owner;
SET LOCAL ROLE sk_owner;
SET LOCAL search_path = pg_catalog, sk_guard, pg_temp;
REVOKE ALL ON SCHEMA sk_guard FROM PUBLIC;

-- Keep the login's object ID even if it changes its name or uses SET ROLE.
CREATE FUNCTION sk_guard.actor() RETURNS oid LANGUAGE sql STABLE
SET search_path = pg_catalog, sk_guard, pg_temp AS $$
    SELECT oid FROM pg_roles WHERE rolname=session_user
$$;

CREATE TABLE sk_guard.revisions (
    dataset text NOT NULL CHECK (btrim(dataset) <> ''),
    scope text NOT NULL CHECK (btrim(scope) <> ''),
    revision text NOT NULL CHECK (btrim(revision) <> ''),
    tick bigint NOT NULL CHECK (tick >= 0),
    staged_by_id oid NOT NULL DEFAULT sk_guard.actor(),
    staged_by name NOT NULL DEFAULT session_user,
    staged_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    payload jsonb NOT NULL CHECK (jsonb_typeof(payload) = 'array'),
    row_count integer GENERATED ALWAYS AS (jsonb_array_length(payload)) STORED,
    digest text NOT NULL CHECK (digest ~ '^[0-9a-f]{64}$'),
    PRIMARY KEY (dataset, scope, revision)
);

CREATE TABLE sk_guard.heads (
    dataset text NOT NULL,
    scope text NOT NULL,
    revision text NOT NULL,
    generation bigint NOT NULL CHECK (generation >= 0),
    policy_digest text NOT NULL CHECK (policy_digest ~ '^[0-9a-f]{64}$'),
    policy_generation bigint NOT NULL DEFAULT 1 CHECK (policy_generation >= 1),
    ttl_seconds integer NOT NULL CHECK (ttl_seconds BETWEEN 1 AND 86400),
    require_attempt boolean NOT NULL DEFAULT true,
    active_attempt bigint,
    published_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (dataset, scope),
    FOREIGN KEY (dataset, scope, revision) REFERENCES sk_guard.revisions
);

-- Record each policy epoch, including an approval that restores a prior digest.
-- Inside SECURITY DEFINER current_user is the owner. Record the session instead.
CREATE TABLE sk_guard.authorizations (
    dataset text NOT NULL,
    scope text NOT NULL,
    policy_generation bigint NOT NULL,
    policy_digest text NOT NULL,
    ttl_seconds integer NOT NULL,
    require_attempt boolean NOT NULL,
    approved_by_id oid NOT NULL DEFAULT sk_guard.actor(),
    approved_by name NOT NULL DEFAULT session_user,
    approved_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (dataset, scope, policy_generation)
);
CREATE FUNCTION sk_guard.record_policy() RETURNS trigger LANGUAGE plpgsql
SET search_path = pg_catalog, sk_guard, pg_temp AS $$
BEGIN
    INSERT INTO sk_guard.authorizations(dataset,scope,policy_generation,policy_digest,ttl_seconds,require_attempt)
        VALUES(NEW.dataset,NEW.scope,NEW.policy_generation,NEW.policy_digest,NEW.ttl_seconds,NEW.require_attempt);
    RETURN NEW;
END $$;
CREATE TRIGGER policy_approval AFTER INSERT OR UPDATE OF policy_generation ON sk_guard.heads
    FOR EACH ROW EXECUTE FUNCTION sk_guard.record_policy();

-- One active attempt per head, including pending and unsuccessful ones.
-- The DB-issued attempt ID distinguishes separate runs of a deterministic audit.
CREATE TABLE sk_guard.attempts (
    attempt bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset text NOT NULL,
    scope text NOT NULL,
    candidate text NOT NULL,
    base_revision text NOT NULL,
    base_generation bigint NOT NULL,
    policy_digest text NOT NULL,
    policy_generation bigint NOT NULL,
    started_by_id oid NOT NULL DEFAULT sk_guard.actor(),
    started_by name NOT NULL DEFAULT session_user,
    started_at timestamptz NOT NULL,
    expires_at timestamptz NOT NULL,
    audit_id text CHECK (audit_id ~ '^[0-9a-f]{64}$'),
    verdict text CHECK (verdict IN ('pass', 'hold', 'reject')),
    receipt_digest text,
    decided_by name,
    decided_at timestamptz,
    revoked_by name,
    revoked_at timestamptz,
    FOREIGN KEY (dataset, scope, policy_generation) REFERENCES sk_guard.authorizations,
    CHECK ((revoked_by IS NULL) = (revoked_at IS NULL)),
    CHECK (num_nonnulls(verdict, receipt_digest, decided_by, decided_at) IN (0, 4)),
    CHECK ((audit_id IS NULL) = (verdict IS NULL)),
    FOREIGN KEY (dataset, scope, candidate) REFERENCES sk_guard.revisions,
    UNIQUE (dataset, scope, attempt)
);
ALTER TABLE sk_guard.heads ADD FOREIGN KEY (dataset, scope, active_attempt)
    REFERENCES sk_guard.attempts (dataset, scope, attempt);

CREATE UNIQUE INDEX active_attempt_idx ON sk_guard.heads(active_attempt)
    WHERE active_attempt IS NOT NULL;

CREATE TABLE sk_guard.publications (
    attempt bigint PRIMARY KEY,
    dataset text NOT NULL,
    scope text NOT NULL,
    generation bigint NOT NULL,
    published_at timestamptz NOT NULL,
    published_by_id oid NOT NULL DEFAULT sk_guard.actor(),
    published_by name NOT NULL DEFAULT session_user,
    FOREIGN KEY (dataset, scope, attempt) REFERENCES sk_guard.attempts (dataset, scope, attempt),
    UNIQUE (dataset, scope, generation)
);

CREATE VIEW sk_guard.revision_rows AS
    SELECT r.dataset, r.scope, r.revision, r.tick AS window_id, x.order_id, x.price_cents
    FROM sk_guard.revisions r CROSS JOIN LATERAL
        jsonb_to_recordset(r.payload) AS x(order_id bigint, price_cents bigint);

CREATE VIEW sk_guard.published WITH (security_barrier = true) AS
    SELECT h.dataset, h.scope, h.revision, h.generation, r.window_id, r.order_id, r.price_cents
    FROM sk_guard.heads h JOIN sk_guard.revision_rows r USING (dataset, scope, revision);

CREATE FUNCTION sk_guard.stage(d text, s text, rev text, t bigint, rows_json jsonb)
RETURNS text LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, sk_guard, pg_temp AS $$
DECLARE hash text;
BEGIN
    IF current_setting('server_encoding') <> 'UTF8' OR jsonb_typeof(rows_json) IS DISTINCT FROM 'array'
       OR octet_length(rows_json::text) > 8000000 THEN
        RAISE EXCEPTION 'expected an order array under the demo size limit on UTF8';
    END IF;
    IF EXISTS (
        SELECT FROM jsonb_array_elements(rows_json) e
        WHERE jsonb_typeof(e) IS DISTINCT FROM 'object'
           OR jsonb_typeof(e->'order_id') IS DISTINCT FROM 'number'
           OR NOT e ? 'price_cents'
           OR jsonb_typeof(e->'price_cents') NOT IN ('number','null')
           OR e - 'order_id' - 'price_cents' <> '{}'::jsonb
    ) THEN
        RAISE EXCEPTION 'invalid order shape';
    END IF;
    -- Seal the same ordered multiset as the Rust collector, including duplicates.
    SELECT COALESCE(jsonb_agg(to_jsonb(x) ORDER BY x.order_id,x.price_cents),'[]'::jsonb)
        INTO rows_json FROM jsonb_to_recordset(rows_json) AS x(order_id bigint, price_cents bigint);
    hash := encode(sha256(convert_to(rows_json::text, 'UTF8')), 'hex');
    INSERT INTO sk_guard.revisions(dataset,scope,revision,tick,payload,digest)
        VALUES(d,s,rev,t,rows_json,hash)
        ON CONFLICT (dataset,scope,revision) DO NOTHING;
    IF NOT FOUND AND NOT EXISTS (
        SELECT FROM sk_guard.revisions r
        WHERE (r.dataset,r.scope,r.revision) = (d,s,rev)
          AND r.tick=t AND r.digest=hash AND r.payload::text=rows_json::text
    ) THEN
        RAISE EXCEPTION 'revision already sealed with different data';
    END IF;
    RETURN hash;
END $$;

-- Bootstrap only from a separately verified initial batch.
CREATE FUNCTION sk_guard.bootstrap(d text, s text, rev text, gen bigint, policy text, ttl integer, bind_attempt boolean DEFAULT true)
RETURNS void LANGUAGE sql SECURITY DEFINER
SET search_path = pg_catalog, sk_guard, pg_temp AS $$
    INSERT INTO sk_guard.heads(dataset,scope,revision,generation,policy_digest,ttl_seconds,require_attempt)
        VALUES(d,s,rev,gen,policy,ttl,bind_attempt)
$$;

-- Even restoring a prior policy invalidates any previous attempt.
CREATE FUNCTION sk_guard.configure(d text, s text, policy text, ttl integer)
RETURNS bigint LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, sk_guard, pg_temp AS $$
DECLARE epoch bigint;
BEGIN
    UPDATE sk_guard.heads
        SET policy_digest=policy, ttl_seconds=ttl, policy_generation=policy_generation+1,
            active_attempt=NULL
        WHERE dataset=d AND scope=s
        RETURNING policy_generation INTO STRICT epoch;
    RETURN epoch;
END $$;

CREATE FUNCTION sk_guard.begin_audit(d text, s text, rev text)
RETURNS bigint LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, sk_guard, pg_temp AS $$
DECLARE h sk_guard.heads; id bigint; ts timestamptz;
BEGIN
    SELECT * INTO STRICT h FROM sk_guard.heads WHERE dataset=d AND scope=s FOR UPDATE;
    IF h.revision=rev THEN RAISE EXCEPTION 'candidate already visible'; END IF;
    ts := clock_timestamp();
    INSERT INTO sk_guard.attempts(dataset,scope,candidate,base_revision,base_generation,
                                  policy_digest,policy_generation,started_at,expires_at)
        VALUES(d,s,rev,h.revision,h.generation,h.policy_digest,h.policy_generation,ts,
               ts + make_interval(secs => h.ttl_seconds))
        RETURNING attempt INTO id;
    UPDATE sk_guard.heads SET active_attempt=id WHERE dataset=d AND scope=s;
    RETURN id;
END $$;

CREATE FUNCTION sk_guard.revoke_audit(id bigint)
RETURNS boolean LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, sk_guard, pg_temp AS $$
BEGIN
    UPDATE sk_guard.heads SET active_attempt=NULL WHERE active_attempt=id;
    IF NOT FOUND THEN RETURN false; END IF;
    UPDATE sk_guard.attempts SET revoked_at=clock_timestamp(), revoked_by=session_user WHERE attempt=id;
    RETURN true;
END $$;

-- A trusted audit job supplies a single-field or multi-field gate receipt,
-- never a multi-output gate release. The job authenticates its evidence.
CREATE FUNCTION sk_guard.decide(id bigint, receipt jsonb)
RETURNS text LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, sk_guard, pg_temp AS $$
DECLARE h sk_guard.heads; a sk_guard.attempts; r sk_guard.revisions;
        fingerprint text := encode(sha256(convert_to(receipt::text, 'UTF8')), 'hex');
        key text := receipt->>'audit_id'; v text := receipt->>'verdict';
BEGIN
    SELECT * INTO h FROM sk_guard.heads WHERE active_attempt=id FOR UPDATE;
    IF NOT FOUND THEN RETURN 'inactive'; END IF;
    SELECT * INTO STRICT a FROM sk_guard.attempts WHERE attempt=id;
    IF a.started_by_id IS DISTINCT FROM sk_guard.actor() THEN RETURN 'wrong_auditor'; END IF;
    SELECT * INTO STRICT r FROM sk_guard.revisions
        WHERE (dataset,scope,revision)=(a.dataset,a.scope,a.candidate);
    IF (h.require_attempt AND receipt #> '{collection,attempt_id}' IS DISTINCT FROM to_jsonb(a.attempt))
       OR jsonb_typeof(receipt->'audit_id') IS DISTINCT FROM 'string'
       OR key !~ '^[0-9a-f]{64}$' OR v IS NULL OR v NOT IN ('pass','hold','reject')
       OR (v='pass' AND (receipt->'holds' IS DISTINCT FROM '[]'::jsonb
                        OR receipt->'violations' IS DISTINCT FROM '[]'::jsonb))
       OR receipt->'identity' IS DISTINCT FROM jsonb_build_object(
           'dataset',a.dataset, 'scope',a.scope, 'base_revision',a.base_revision,
           'base_generation',a.base_generation, 'candidate_revision',a.candidate,
           'candidate_digest',r.digest, 'policy_digest',a.policy_digest,
           'tick',r.tick, 'expected_rows',r.row_count)
    THEN
        PERFORM sk_guard.revoke_audit(id);
        RETURN 'identity_mismatch';
    END IF;
    IF a.expires_at <= clock_timestamp() THEN RETURN 'expired'; END IF;
    IF a.verdict IS NOT NULL THEN
        IF a.receipt_digest=fingerprint THEN RETURN 'already_recorded'; END IF;
        -- A contradictory delivery must not leave an old pass live.
        PERFORM sk_guard.revoke_audit(id);
        RETURN 'conflict';
    END IF;
    UPDATE sk_guard.attempts SET audit_id=key, verdict=v, receipt_digest=fingerprint,
        decided_by=session_user, decided_at=clock_timestamp() WHERE attempt=id;
    RETURN 'recorded';
END $$;

CREATE FUNCTION sk_guard.publish(d text, s text, rev text, id bigint, key text)
RETURNS text LANGUAGE plpgsql SECURITY DEFINER
SET search_path = pg_catalog, sk_guard, pg_temp AS $$
DECLARE h sk_guard.heads; a sk_guard.attempts; ts timestamptz;
BEGIN
    SELECT * INTO h FROM sk_guard.heads WHERE dataset=d AND scope=s FOR UPDATE;
    IF NOT FOUND THEN RETURN 'held'; END IF;
    SELECT * INTO a FROM sk_guard.attempts
        WHERE attempt=id AND dataset=d AND scope=s AND candidate=rev AND audit_id=key;
    IF NOT FOUND THEN RETURN 'held'; END IF;
    IF EXISTS (SELECT FROM sk_guard.publications WHERE attempt=id) THEN
        RETURN 'already_applied';
    END IF;
    IF h.active_attempt IS DISTINCT FROM id OR a.verdict IS DISTINCT FROM 'pass'
       OR a.revoked_at IS NOT NULL OR h.generation<>a.base_generation
       OR h.revision<>a.base_revision OR h.policy_generation<>a.policy_generation
       OR h.policy_digest<>a.policy_digest THEN RETURN 'held'; END IF;
    -- The head is locked and its policy epoch still matches the audit.
    -- Job labels in the receipt cannot substitute for distinct login roles.
    IF NOT EXISTS (
        SELECT FROM sk_guard.revisions r JOIN sk_guard.authorizations z USING (dataset,scope)
        WHERE (r.dataset,r.scope,r.revision)=(d,s,rev) AND z.policy_generation=a.policy_generation
          AND z.policy_digest=a.policy_digest
          AND (SELECT count(DISTINCT actor_id) FROM unnest(ARRAY[
              r.staged_by_id,z.approved_by_id,a.started_by_id,sk_guard.actor()
          ]) AS actors(actor_id))=4
    ) THEN RETURN 'role_conflict'; END IF;
    ts := clock_timestamp();
    IF ts >= a.expires_at THEN RETURN 'expired'; END IF;
    UPDATE sk_guard.heads
        SET revision=rev, generation=h.generation+1, active_attempt=NULL, published_at=ts
        WHERE dataset=d AND scope=s;
    INSERT INTO sk_guard.publications(attempt,dataset,scope,generation,published_at)
        VALUES(id,d,s,h.generation+1,ts);
    RETURN 'applied';
END $$;

REVOKE ALL ON ALL TABLES IN SCHEMA sk_guard FROM PUBLIC;
REVOKE ALL ON ALL FUNCTIONS IN SCHEMA sk_guard FROM PUBLIC;
GRANT USAGE ON SCHEMA sk_guard TO sk_authority,sk_writer,sk_observer,sk_auditor,sk_publisher,sk_reader;
GRANT SELECT ON sk_guard.published TO sk_reader;
GRANT SELECT ON sk_guard.heads,sk_guard.revisions,sk_guard.revision_rows,sk_guard.attempts,
    sk_guard.authorizations,sk_guard.publications TO sk_observer;
GRANT EXECUTE ON FUNCTION sk_guard.stage TO sk_writer;
GRANT EXECUTE ON FUNCTION sk_guard.bootstrap,sk_guard.configure TO sk_authority;
GRANT EXECUTE ON FUNCTION sk_guard.begin_audit,sk_guard.decide TO sk_auditor;
GRANT EXECUTE ON FUNCTION sk_guard.revoke_audit TO sk_auditor,sk_authority;
GRANT EXECUTE ON FUNCTION sk_guard.publish TO sk_publisher;
COMMIT;
