// Other alerted accounts that share counterparties with $key within the time window. An account
// is alerted if it has a case whose window overlaps the time window or a rule or streaming alert
// in it. High-degree counterparties are left out: most accounts share them.
// $key, $start, $end, $limit, $max_shared
MATCH (a:Account {key: $key})-[t1:TRANSFER]-(cp:Account)-[t2:TRANSFER]-(b:Account)
WHERE t1.minute >= $start AND t1.minute < $end
  AND t2.minute >= $start AND t2.minute < $end
  AND NOT cp.high_degree AND cp <> a AND b <> a AND b <> cp
  AND (EXISTS { MATCH (c:Case)-[:CONCERNS]->(b)
                WHERE c.window_end > $start AND c.window_start < $end }
       OR EXISTS { MATCH (al:Alert)-[:RAISED_ON]->(b)
                   WHERE al.alert_minute >= $start AND al.alert_minute < $end })
WITH b, cp, collect(DISTINCT t1) + collect(DISTINCT t2) AS ts
ORDER BY cp.key
WITH b, collect(cp.key) AS shared, collect(ts) AS groups
RETURN b.key AS account,
       size(shared) AS shared_counterparties,
       shared[..$max_shared] AS counterparties,
       [t IN reduce(acc = [], g IN groups[..$max_shared] | acc + g)
        | t {.*, source: startNode(t).key, target: endNode(t).key}] AS transfers
ORDER BY shared_counterparties DESC, account
LIMIT $limit
