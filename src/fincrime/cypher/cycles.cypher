// Cycles through $key: chains of 2 to {{hops}} transfers that leave the account and come back to
// it within the time window, each transfer no earlier than the one before when $ordered;
// high-degree accounts are not passed through. The first $limit found are returned.
// $key, $start, $end, $ordered, $limit; {{hops}} is a whole number set by the caller
MATCH (a:Account {key: $key})
MATCH p = (a)(()-[r:TRANSFER]->(x:Account)
              WHERE r.minute >= $start AND r.minute < $end
                AND (NOT x.high_degree OR x.key = $key)){2,{{hops}}}(a)
WHERE NOT $ordered OR all(i IN range(0, size(r) - 2) WHERE r[i].minute <= r[i + 1].minute)
RETURN [t IN relationships(p) | t {.*, source: startNode(t).key, target: endNode(t).key}]
       AS path
LIMIT $limit
