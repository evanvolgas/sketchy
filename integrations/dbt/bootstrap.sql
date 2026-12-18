-- Disposable synthetic demo database only.
\getenv builder_password DBT_ENV_SECRET_DEMO_PASSWORD
create role builder login password :'builder_password';
create role consumer nologin;
create schema input;
create schema published;
create table input.orders_input as
  select i as order_id, 42 as window_id, (1 + (i - 1) % 100) * 100 as price_cents
  from generate_series(1, 1000) as i;
-- The fixture makes both copies from one generator. Production needs an
-- independently trustworthy record from the order or payment system.
create table input.price_ledger as table input.orders_input;
create table published.orders as
  select order_id, 41 as window_id, price_cents from input.orders_input;
grant usage on schema input to builder;
grant select on all tables in schema input to builder;
grant usage on schema published to consumer;
grant select on published.orders to consumer;
\getenv auditor_password SKETCHY_DEMO_AUDITOR_PASSWORD
create role auditor login password :'auditor_password';
alter role auditor set default_transaction_read_only = on;
revoke temporary on database sketchy from public;
grant temporary on database sketchy to builder;
create table input.history as
  select order_id, t as window_id, price_cents
  from input.price_ledger cross join generate_series(40,41) as t;
grant usage on schema input to auditor;
grant select on input.price_ledger, input.history to auditor;
