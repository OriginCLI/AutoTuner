CREATE TABLE experiments (
    experiment_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);

CREATE TABLE trials (
    trial_id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    sequence_number INTEGER NOT NULL CHECK (sequence_number >= 0),
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    record_json TEXT NOT NULL,
    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id),
    UNIQUE (experiment_id, sequence_number)
);

CREATE INDEX trials_by_status ON trials(status);
CREATE INDEX trials_by_experiment ON trials(experiment_id, sequence_number);

