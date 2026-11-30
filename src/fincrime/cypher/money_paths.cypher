// Money paths from $source to $target: chains of transfers, each no earlier than the one before,
// within the time window and at most {{hops}} transfers long; high-degree accounts are not
// passed through. The first $limit found are returned.
// $source, $target, $start, $end, $limit; {{hops}} is a whole number set by the caller
MATCH (s:Account {key: $source}), (d:Account {key: $target})
MATCH p = (s)(()-[r:TRANSFER]->(x:Account)
              WHERE r.minute >= $start AND r.minute < $end
                AND (NOT x.high_degree OR x.key = $target)){1,{{hops}}}(d)
WHERE all(i IN range(0, size(r) - 2) WHERE r[i].minute <= r[i + 1].minute)
RETURN [t IN relationships(p) | t {.*, source: startNode(t).key, target: endNode(t).key}]
       AS path
LIMIT $limit
