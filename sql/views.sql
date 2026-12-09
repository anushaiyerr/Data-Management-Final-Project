-- Views for analysis and modeling (created by etl.py)

DROP VIEW IF EXISTS v_model_input;
DROP VIEW IF EXISTS v_solver_difficulty;

-- one row per answer word, one column per solver
CREATE VIEW v_solver_difficulty AS
SELECT
    w.word_id,
    w.word,
    CAST(AVG(CASE WHEN s.name = 'random'  THEN 1.0 * r.num_guesses END) AS DOUBLE PRECISION) AS random_guesses,
    CAST(AVG(CASE WHEN s.name = 'greedy'  THEN 1.0 * r.num_guesses END) AS DOUBLE PRECISION) AS greedy_guesses,
    CAST(AVG(CASE WHEN s.name = 'entropy' THEN 1.0 * r.num_guesses END) AS DOUBLE PRECISION) AS entropy_guesses,
    MAX(CASE WHEN s.name = 'random'  THEN CASE WHEN r.solved THEN 1 ELSE 0 END END) AS random_solved,
    MAX(CASE WHEN s.name = 'greedy'  THEN CASE WHEN r.solved THEN 1 ELSE 0 END END) AS greedy_solved,
    MAX(CASE WHEN s.name = 'entropy' THEN CASE WHEN r.solved THEN 1 ELSE 0 END END) AS entropy_solved,
    CAST(AVG(1.0 * r.num_guesses) AS DOUBLE PRECISION) AS mean_solver_guesses,
    COUNT(*) AS n_solvers
FROM solver_runs r
JOIN solvers s ON r.solver_id = s.solver_id
JOIN words w   ON r.word_id = w.word_id
GROUP BY w.word_id, w.word;

-- one row per 2022 puzzle; pct_1 ... pct_6 left out (leakage rule)
CREATE VIEW v_model_input AS
SELECT
    p.puzzle_id,
    p.puzzle_number,
    p.puzzle_date,
    CAST(SUBSTR(CAST(p.puzzle_date AS VARCHAR(10)), 6, 2) AS INTEGER) AS puzzle_month,
    (p.puzzle_number + 6) % 7 AS day_of_week,     -- 0 = Sunday
    w.word_id,
    w.word,
    h.avg_tries,
    h.pct_fail,
    h.n_reports,
    h.n_hard_mode,
    CAST(1.0 * h.n_hard_mode / h.n_reports AS DOUBLE PRECISION) AS hard_mode_share,
    f.zipf_freq,
    f.freq_count,
    f.n_vowels,
    f.n_unique_letters,
    CASE WHEN f.has_repeat THEN 1 ELSE 0 END AS has_repeat,
    f.n_rare_letters,
    f.letter_pos_score,
    f.neighbor_count,
    sd.random_guesses,
    sd.greedy_guesses,
    sd.entropy_guesses,
    sd.mean_solver_guesses
FROM human_results h
JOIN puzzles p            ON h.puzzle_id = p.puzzle_id
JOIN words w              ON p.word_id = w.word_id
JOIN word_features f      ON w.word_id = f.word_id
LEFT JOIN v_solver_difficulty sd ON w.word_id = sd.word_id
WHERE h.source = 'mcm2023'
  AND p.puzzle_date BETWEEN '2022-01-01' AND '2022-12-31';
