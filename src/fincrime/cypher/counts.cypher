// What the graph holds: nodes by label and relationships by type.
CALL () {
  MATCH (n)
  UNWIND labels(n) AS kind
  RETURN 'node' AS what, kind, count(*) AS n
  UNION ALL
  MATCH ()-[r]->()
  RETURN 'relationship' AS what, type(r) AS kind, count(*) AS n
}
RETURN what, kind, n
ORDER BY what, kind
