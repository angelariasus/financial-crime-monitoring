// Accounts whose key (<bank id>:<account>) or account number starts with $prefix.
// $prefix, $limit
CALL () {
  MATCH (a:Account) WHERE a.key STARTS WITH $prefix RETURN a
  UNION
  MATCH (a:Account) WHERE a.account STARTS WITH $prefix RETURN a
}
WITH a ORDER BY a.key LIMIT $limit
RETURN a {.key, .bank_id, .account, .high_degree, .screening_alert,
          cases: COUNT { (:Case)-[:CONCERNS]->(a) }} AS account
