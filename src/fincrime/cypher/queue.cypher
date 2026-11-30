// The ranked queue of a split, as the prioritisation produced it: by review day, then rank.
// $split, $day (ISO date or null), $capacity_only, $trigger (rules, model, screening or null),
// $typology (a labelled typology or null), $min_priority, $offset, $limit
MATCH (c:Case)
WHERE c.split = $split
  AND ($day IS NULL OR c.review_day = date($day))
  AND (NOT $capacity_only OR c.within_capacity)
  AND ($trigger IS NULL
       OR ($trigger = 'rules' AND c.trigger_rules)
       OR ($trigger = 'model' AND c.trigger_model)
       OR ($trigger = 'screening' AND c.trigger_screening))
  AND ($typology IS NULL OR $typology IN coalesce(c.label_typologies, []))
  AND coalesce(c.priority, 0.0) >= $min_priority
RETURN c {.*, reasons: null, review_day: toString(c.review_day)} AS case
ORDER BY c.review_day, c.rank
SKIP $offset
LIMIT $limit
