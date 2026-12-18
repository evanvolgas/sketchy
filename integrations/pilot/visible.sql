-- Trusted observer only. Read the current head and publisher's own immutable
-- audit facts in one snapshot. A historical publication alone is insufficient.
SET ROLE sk_observer;
SELECT jsonb_build_object(
    'audit_id', a.audit_id, 'generation', h.generation,
    'identity', jsonb_build_object(
        'dataset', h.dataset, 'scope', h.scope,
        'base_revision', a.base_revision, 'base_generation', a.base_generation,
        'candidate_revision', r.revision, 'candidate_digest', r.digest,
        'policy_digest', a.policy_digest, 'tick', r.tick, 'expected_rows', r.row_count))
FROM sk_guard.heads h
JOIN sk_guard.publications p USING (dataset,scope,generation)
JOIN sk_guard.attempts a USING (dataset,scope,attempt)
JOIN sk_guard.revisions r USING (dataset,scope,revision)
WHERE h.dataset=:'dataset' AND h.scope=:'scope' AND a.candidate=h.revision
    AND a.verdict='pass' AND a.attempt=:'attempt'::bigint;
