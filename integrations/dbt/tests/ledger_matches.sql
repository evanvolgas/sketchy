with draft as (
    select * from {{ ref('orders') }}
), ledger as (
    select * from {{ source('source_system', 'price_ledger') }}
)
select coalesce(draft.order_id, ledger.order_id) as order_id
from draft
full outer join ledger using (order_id)
where draft.order_id is null or ledger.order_id is null
   or draft.window_id is distinct from ledger.window_id
   or draft.price_cents is distinct from ledger.price_cents
