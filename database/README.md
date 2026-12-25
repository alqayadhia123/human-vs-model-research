# DAL Research Database

## Purpose
A normalized PostgreSQL metadata store for provenance, notebook/source review, data inventory, schema profiles, feature-set versions, experiment configurations, fold assignments, model runs, metrics, artifacts, row-level prediction scores, and audit events.

**It does not store raw competition rows or feature values.** The canonical CSV/Parquet files remain in approved local/Kaggle input storage. The database stores hashes, paths, counts, schema metadata, and optional prediction scores keyed by row ID. Test labels are blocked by a database trigger.

## Technology choice
- PostgreSQL 15+ (matches the repository's existing `configs/experiment.yaml` database intent).
- Migration: `migrations/001_initial_schema.sql`.
- Initial source inventory: `seeds/001_research_sources.sql` (15 source records, plus four recorded runtime components).
- No managed database has been provisioned, no credentials have been created, and no paid service has been enabled.
- Runtime integration remains disabled until the owner selects and authorizes a database host and provides a secret through environment variable `DAL_DATABASE_URL`.

## Apply locally
1. Install PostgreSQL 15+ and create an empty database.
2. Set `DAL_DATABASE_URL` in the local shell; never commit it.
3. From the repository root run:

```bash
psql "$DAL_DATABASE_URL" -v ON_ERROR_STOP=1 -f database/migrations/001_initial_schema.sql
psql "$DAL_DATABASE_URL" -v ON_ERROR_STOP=1 -f database/seeds/001_research_sources.sql
```

4. Inspect tables with `\dt` and constraints with `\d+ table_name`.

## Core entities
- `research_sources`: Kaggle notebooks, papers, repositories, official rules and datasets; records version and license-review status.
- `software_dependencies`: package/version/license provenance per source.
- `data_assets`, `table_profiles`, `column_profiles`: file-level and table-level inventory without raw rows.
- `feature_sets`: versioned feature definitions and leakage-review state.
- `experiments`, `experiment_sources`, `experiment_inputs`, `experiment_folds`: reproducible experiment lineage and fixed splits.
- `model_runs`, `metric_results`: detection/attribution model registry and per-table/per-generator metrics, including explicitly undefined AUC pairs.
- `research_artifacts`, `row_predictions`: output hashes and scores; test labels are rejected.
- `audit_events`: append-oriented decision and provenance log.

## Mandatory controls
1. Competition training inputs must be verified official competition assets; external data assets cannot be attached as training/reference/validation/inference inputs.
2. Test and sample-submission assets cannot be training inputs.
3. Test and submission rows cannot carry observed labels in `row_predictions`.
4. G1–G9 are independent targets; no softmax or sum-to-one constraint is imposed.
5. `row_id` and table identity are lineage keys, never model features.
6. Undefined metric pairs are stored as `is_defined=false` with a reason; they are not silently converted to zero.
7. Raw competition rows are not stored in this database.
8. Use a restricted application role in production; do not grant UPDATE/DELETE on `audit_events` to the runtime role.

## Current status
Schema and seed scripts are prepared in source control only. Database creation, migration execution, connector setup, and integration tests are **not yet performed**.
