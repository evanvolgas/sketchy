select order_id
from {{ ref('orders') }}
group by order_id
having order_id is null or count(*) <> 1
