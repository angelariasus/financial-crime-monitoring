// One account: holder, bank, cases, alerts, the attempts it is part of and activity totals.
// $key, $max_items
MATCH (a:Account {key: $key})
OPTIONAL MATCH (e:Entity)-[:HOLDS]->(a)
OPTIONAL MATCH (a)-[:HELD_AT]->(b:Bank)
CALL (a) {
  OPTIONAL MATCH (c:Case)-[:CONCERNS]->(a)
  WITH c ORDER BY c.review_day DESC
  RETURN collect(c {.case_id, .split, .rank, .priority, .within_capacity, .label_laundering,
                    review_day: toString(c.review_day)})[..$max_items] AS cases
}
CALL (a) {
  OPTIONAL MATCH (al:Alert)-[:RAISED_ON]->(a)
  WITH al ORDER BY al.alert_minute DESC
  RETURN collect(al {.alert_id, .scenario_id, .unit, .severity, .split, .alert_minute, .score,
                     .source})[..$max_items] AS alerts
}
CALL (a) {
  OPTIONAL MATCH (at:Attempt)-[:INVOLVES]->(a)
  RETURN collect(at {.*}) AS attempts
}
CALL (a) {
  OPTIONAL MATCH (a)-[t:TRANSFER]->()
  RETURN count(t) AS sent, sum(t.amount_usd) AS usd_sent,
         min(t.minute) AS first_sent, max(t.minute) AS last_sent
}
CALL (a) {
  OPTIONAL MATCH (a)<-[t:TRANSFER]-()
  RETURN count(t) AS received, sum(t.amount_usd) AS usd_received,
         min(t.minute) AS first_received, max(t.minute) AS last_received
}
RETURN a {.*} AS account, e {.*} AS entity, b {.*} AS bank, cases, alerts, attempts,
       {sent: sent, usd_sent: usd_sent, first_sent: first_sent, last_sent: last_sent,
        received: received, usd_received: usd_received, first_received: first_received,
        last_received: last_received} AS activity
