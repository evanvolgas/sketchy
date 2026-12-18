-- The faulty build swaps two prices, preserving every individual price count.
select order_id, window_id,
    {% if var('swap_prices', false) %}
    case order_id
        when 1 then 200
        when 2 then 100
        else price_cents
    end
    {% else %}
    price_cents
    {% endif %} as price_cents
from {{ source('source_system', 'orders_input') }}
