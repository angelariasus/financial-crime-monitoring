// Fan-in and fan-out around a case: the subject's counterparties in the $lookback_days before
// the end of the case window, by direction, with the count, value and time span of their
// transfers and a sample of them.
// $case_id, $lookback_days, $max_transactions
MATCH (c:Case {case_id: $case_id})-[:CONCERNS]->(a:Account)
WITH a, c.window_end - $lookback_days * 1440 AS start, c.window_end AS end
MATCH (a)-[t:TRANSFER]-(cp:Account)
WHERE t.minute >= start AND t.minute < end AND cp <> a
WITH a, cp, t, CASE WHEN startNode(t) = a THEN 'out' ELSE 'in' END AS direction
ORDER BY t.minute, t.transaction_id
RETURN direction,
       cp.key AS counterparty,
       cp.high_degree AS high_degree,
       count(t) AS transfers,
       sum(t.amount_usd) AS usd,
       min(t.minute) AS first_minute,
       max(t.minute) AS last_minute,
       collect(t {.*, source: startNode(t).key, target: endNode(t).key})[..$max_transactions]
         AS sample
ORDER BY direction, usd DESC, counterparty
