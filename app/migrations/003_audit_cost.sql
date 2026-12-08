-- The run_sql cost layer's estimate (planner cost units, not ms). All three NULL: the layer did not run.
-- plan_cost set: an estimate was obtained. plan_cost NULL with cost_sqlstate set: the EXPLAIN failed
-- (57014 refused the query; anything else left the decision to real execution).
ALTER TABLE audit.tool_calls ADD COLUMN plan_cost double precision, ADD COLUMN plan_cost_capped double precision, ADD COLUMN cost_sqlstate text;
