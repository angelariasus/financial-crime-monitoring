// One hop of a k-hop neighbourhood: the transfers of each frontier account within the time
// window, the $per_node largest of each. High-degree accounts are not expanded (they reach most
// of the graph), except the starting account itself.
// $frontier (account keys), $origin, $start, $end (epoch minutes), $per_node
UNWIND $frontier AS key
MATCH (a:Account {key: key})
WHERE NOT a.high_degree OR a.key = $origin
CALL (a) {
  MATCH (a)-[t:TRANSFER]-(:Account)
  WHERE t.minute >= $start AND t.minute < $end
  WITH DISTINCT t
  ORDER BY t.amount_usd DESC, t.transaction_id
  LIMIT $per_node
  RETURN t
}
RETURN DISTINCT t {.*, source: startNode(t).key, target: endNode(t).key} AS transfer
