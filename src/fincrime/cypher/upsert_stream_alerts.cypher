// Incremental update, a batch at a time: each streaming alert becomes an Alert node raised on
// both ends of its transfer, and the transfer gets the streaming score.
// $rows (alert_id, transaction_id, event_minute, sender, receiver, amount_usd, score, model,
// rules, reasons as JSON), $run
UNWIND $rows AS row
MERGE (al:Alert {alert_id: row.alert_id})
SET al.source = 'stream', al.unit = 'transaction', al.run = $run,
    al.transaction_id = row.transaction_id, al.event_minute = row.event_minute,
    al.alert_minute = row.event_minute, al.amount_usd = row.amount_usd, al.score = row.score,
    al.model = row.model, al.rules = row.rules, al.reasons = row.reasons
WITH al, row
OPTIONAL MATCH (s:Account {key: row.sender})
OPTIONAL MATCH (r:Account {key: row.receiver})
FOREACH (x IN [y IN [s, r] WHERE y IS NOT NULL] | MERGE (al)-[:RAISED_ON]->(x))
WITH al, row
OPTIONAL MATCH ()-[t:TRANSFER {transaction_id: row.transaction_id}]->()
SET t.stream_score = row.score, t.stream_alert = true
RETURN count(al) AS alerts
