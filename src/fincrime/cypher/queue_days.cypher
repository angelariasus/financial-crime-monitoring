// The review days of a split's queue: cases, cases within capacity and the analyst minutes
// these take.
// $split
MATCH (c:Case)
WHERE c.split = $split
RETURN toString(c.review_day) AS review_day,
       count(*) AS cases,
       sum(CASE WHEN c.within_capacity THEN 1 ELSE 0 END) AS within_capacity,
       sum(CASE WHEN c.within_capacity THEN c.minutes ELSE 0 END) AS minutes
ORDER BY review_day
