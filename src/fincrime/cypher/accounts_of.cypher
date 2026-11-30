// The properties the graph view shows for a set of accounts.
// $keys
UNWIND $keys AS key
MATCH (a:Account {key: key})
RETURN a {.key, .bank_id, .account, .high_degree, .screening_alert, .screening_score,
          cases: COUNT { (:Case)-[:CONCERNS]->(a) },
          alerts: COUNT { (:Alert)-[:RAISED_ON]->(a) }} AS account
