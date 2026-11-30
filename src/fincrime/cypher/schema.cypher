// Constraints and indexes of the investigation graph, created after the bulk import
// (fincrime graph-index); every statement is idempotent.
CREATE CONSTRAINT account_key IF NOT EXISTS FOR (n:Account) REQUIRE n.key IS UNIQUE;
CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.entity_id IS UNIQUE;
CREATE CONSTRAINT bank_id IF NOT EXISTS FOR (n:Bank) REQUIRE n.bank_id IS UNIQUE;
CREATE CONSTRAINT attempt_id IF NOT EXISTS FOR (n:Attempt) REQUIRE n.attempt_id IS UNIQUE;
CREATE CONSTRAINT case_id IF NOT EXISTS FOR (n:Case) REQUIRE n.case_id IS UNIQUE;
CREATE CONSTRAINT alert_id IF NOT EXISTS FOR (n:Alert) REQUIRE n.alert_id IS UNIQUE;
CREATE INDEX account_number IF NOT EXISTS FOR (n:Account) ON (n.account);
CREATE INDEX case_queue IF NOT EXISTS FOR (n:Case) ON (n.split, n.review_day);
CREATE INDEX alert_source IF NOT EXISTS FOR (n:Alert) ON (n.source);
CREATE INDEX transfer_id IF NOT EXISTS FOR ()-[r:TRANSFER]-() ON (r.transaction_id);
