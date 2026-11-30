// The latest streaming alerts synchronised into the graph, with the accounts they are raised on.
// $limit
MATCH (al:Alert)
WHERE al.source = 'stream'
WITH al
ORDER BY al.event_minute DESC, al.alert_id
LIMIT $limit
RETURN al {.*, accounts: [(al)-[:RAISED_ON]->(x) | x.key]} AS alert
