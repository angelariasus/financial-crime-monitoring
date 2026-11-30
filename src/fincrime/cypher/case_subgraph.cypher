// The subgraph of a case: the subject's transfers within the case window, the transfers among
// its counterparties in the same window (none from high-degree accounts) and the alerts raised
// on any of these accounts in it.
// $case_id, $max_edges, $max_alerts
MATCH (c:Case {case_id: $case_id})-[:CONCERNS]->(a:Account)
CALL (a, c) {
  OPTIONAL MATCH (a)-[t:TRANSFER]-(cp:Account)
  WHERE t.minute >= c.window_start AND t.minute < c.window_end
  RETURN collect(DISTINCT t) AS own, collect(DISTINCT cp) AS cps
}
CALL (cps, a, c) {
  UNWIND cps AS x
  MATCH (x)-[t:TRANSFER]->(y:Account)
  WHERE y IN cps AND x <> a AND y <> a AND NOT x.high_degree
    AND t.minute >= c.window_start AND t.minute < c.window_end
  WITH DISTINCT t
  ORDER BY t.minute, t.transaction_id
  LIMIT $max_edges
  RETURN collect(t) AS among
}
CALL (cps, a, c) {
  UNWIND cps + [a] AS y
  WITH DISTINCT y AS x
  MATCH (al:Alert)-[:RAISED_ON]->(x)
  WHERE al.alert_minute >= c.window_start AND al.alert_minute < c.window_end
  WITH al, x
  ORDER BY al.alert_minute, al.alert_id
  LIMIT $max_alerts
  RETURN collect({alert: al {.alert_id, .scenario_id, .unit, .severity, .score, .source},
                  account: x.key}) AS alerts
}
RETURN c {.*, reasons: null, review_day: toString(c.review_day)} AS case,
       a.key AS subject,
       [t IN own + among | t {.*, source: startNode(t).key, target: endNode(t).key}]
         AS transfers,
       alerts
