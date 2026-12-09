-- neighbor_count recomputed with wildcard patterns (crane -> _rane, c_ane, ...); 0 rows = agrees with Python
WITH pos (i) AS (
    VALUES (1), (2), (3), (4), (5)
),
patterns AS (
    SELECT w.word_id,
           w.word,
           SUBSTR(w.word, 1, p.i - 1) || '_' || SUBSTR(w.word, p.i + 1) AS pattern
    FROM words w
    CROSS JOIN pos p
),
pattern_sizes AS (
    SELECT pattern, COUNT(*) AS n_words
    FROM patterns
    GROUP BY pattern
),
sql_counts AS (
    SELECT pt.word_id,
           pt.word,
           SUM(ps.n_words - 1) AS sql_neighbor_count
    FROM patterns pt
    JOIN pattern_sizes ps ON pt.pattern = ps.pattern
    GROUP BY pt.word_id, pt.word
)
SELECT s.word_id,
       s.word,
       f.neighbor_count AS python_neighbor_count,
       s.sql_neighbor_count
FROM sql_counts s
JOIN word_features f ON s.word_id = f.word_id
WHERE f.neighbor_count <> s.sql_neighbor_count
ORDER BY s.word
