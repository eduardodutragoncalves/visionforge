-- Credentials that are not tied to a project.
--
-- `ciphertext` is produced by the desktop app with the operating system's
-- credential store. The engine cannot decrypt it and never stores the plain
-- value: the desktop hands it over in memory while the app is open.

CREATE TABLE IF NOT EXISTS app_secrets (
    name TEXT PRIMARY KEY,
    ciphertext TEXT NOT NULL,
    hint TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
