// One case: its properties and reason codes, the subject account, the rule alerts it includes
// and the subject's transfers within the case window.
// $case_id
MATCH (c:Case {case_id: $case_id})-[:CONCERNS]->(a:Account)
OPTIONAL MATCH (c)-[:INCLUDES]->(al:Alert)
WITH c, a, collect(al {.*}) AS alerts
CALL (a, c) {
  OPTIONAL MATCH (a)-[t:TRANSFER]-(:Account)
  WHERE t.minute >= c.window_start AND t.minute < c.window_end
  WITH DISTINCT t
  RETURN collect(t {.*, source: startNode(t).key, target: endNode(t).key}) AS transfers
}
RETURN c {.*, review_day: toString(c.review_day)} AS case,
       a {.*} AS account,
       alerts,
       transfers
