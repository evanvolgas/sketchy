# Sourced by the isolated dbt fixture only. "admin" runs psql inside its
# throwaway container. Scenario and schema values are fixed by demo.sh.
guard_start() {
    admin < "$project/../postgres/roles.sql"
    admin < "$project/../postgres/guard.sql"
    local approved
    approved=$(jq -er .valid "$project/../pilot/approved.json")
    admin -v approved="$approved" <<'SQL' >/dev/null
SELECT jsonb_agg(jsonb_build_object('order_id',order_id,'price_cents',price_cents) ORDER BY order_id)::text AS payload FROM published.orders
\gset
SET SESSION AUTHORIZATION sk_writer;
SELECT sk_guard.stage('orders','demo','visible_41',41,:'payload'::jsonb);
RESET SESSION AUTHORIZATION;
SET SESSION AUTHORIZATION sk_authority;
SELECT sk_guard.bootstrap('orders','demo','visible_41',1,:'approved',300);
SQL
}
guard_stage() {
    local approved
    approved=$(jq -er --arg name "$scenario" '.[$name] | select(test("^[a-f0-9]{64}$"))' "$project/../pilot/approved.json")
    admin -v candidate="$schema" -v approved="$approved" <<'SQL' >/dev/null
SELECT COALESCE(jsonb_agg(jsonb_build_object('order_id',order_id,'price_cents',price_cents) ORDER BY order_id),'[]'::jsonb)::text AS payload FROM :"candidate".orders
\gset
SET SESSION AUTHORIZATION sk_writer;
SELECT sk_guard.stage('orders','demo',:'candidate',42,:'payload'::jsonb);
RESET SESSION AUTHORIZATION;
SET SESSION AUTHORIZATION sk_authority;
SELECT sk_guard.configure('orders','demo',:'approved',300);
SQL
    admin -c "SET SESSION AUTHORIZATION sk_auditor; SELECT sk_guard.begin_audit('orders','demo','$schema')"
}
guard_commit() {
    local receipt verdict outcome action=skipped visible
    receipt=$(jq -ce . "$dest/receipt.json")
    verdict=$(jq -er .verdict <<<"$receipt")
    outcome=$(admin -v id="$attempt" -v receipt="$receipt" <<'SQL'
SET SESSION AUTHORIZATION sk_auditor;
SELECT sk_guard.decide(:'id'::bigint,:'receipt'::jsonb);
SQL
)
    if [[ $scenario == empty ]]; then
        # The independent manifest still requires 1,000 rows. The guard
        # revokes this attempt before a verdict can be stored.
        [[ $verdict == reject && $outcome == identity_mismatch ]] || exit 1
        local revoked
        revoked=$(admin -v id="$attempt" -v receipt="$receipt" <<'SQL'
SELECT a.revoked_at IS NOT NULL AND a.verdict IS NULL AND h.active_attempt IS NULL
    AND r.row_count=0 AND jsonb_extract_path_text(:'receipt'::jsonb,'identity','expected_rows')='1000'
    AND r.digest=jsonb_extract_path_text(:'receipt'::jsonb,'identity','candidate_digest')
    AND a.policy_digest=jsonb_extract_path_text(:'receipt'::jsonb,'identity','policy_digest')
FROM sk_guard.attempts a JOIN sk_guard.heads h USING (dataset,scope)
JOIN sk_guard.revisions r ON (a.dataset,a.scope,a.candidate)=(r.dataset,r.scope,r.revision)
WHERE a.attempt=:'id'::bigint;
SQL
)
        [[ $revoked == t ]] || exit 1
    else
        [[ $outcome == recorded ]] || exit 1
    fi
    if [[ $verdict == pass ]]; then
        [[ $scenario == valid && $code == 0 ]] || exit 1
        action=$(admin -v id="$attempt" -v receipt="$receipt" -v candidate="$schema" <<'SQL'
SET SESSION AUTHORIZATION sk_publisher;
SELECT sk_guard.publish('orders','demo',:'candidate',:'id'::bigint,:'receipt'::jsonb->>'audit_id');
SQL
)
        [[ $action == applied ]] || exit 1
    fi
    visible=$(admin -c "SET ROLE sk_reader; SELECT revision, generation, count(*) FROM sk_guard.published GROUP BY 1,2")
    admin -v dataset=orders -v scope=demo -v attempt="$attempt" \
      < "$project/../pilot/visible.sql" > "$dest/visible.json"
    if [[ $scenario == valid ]]; then
        [[ -s "$dest/visible.json" ]] || exit 1
        [[ $visible == 'draft_42|2|1000' ]] || exit 1
    else
        [[ ! -s "$dest/visible.json" ]] || exit 1
        [[ $visible == 'visible_41|1|1000' ]] || exit 1
    fi
    jq -cn --arg scenario "$scenario" --arg verdict "$verdict" --arg action "$action" --arg visible "$visible" \
        --arg decision "$outcome" '{scenario:$scenario,verdict:$verdict,guard:$decision,publication:$action,visible:$visible}' |
        tee -a "$out/publications.jsonl"
}
