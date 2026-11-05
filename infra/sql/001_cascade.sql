CREATE SCHEMA IF NOT EXISTS cascade;

CREATE TABLE IF NOT EXISTS cascade.sim_runs (
  sim_run_id TEXT PRIMARY KEY, sim_start TIMESTAMPTZ NOT NULL, sim_end TIMESTAMPTZ,
  speed DOUBLE PRECISION, status TEXT NOT NULL, start_offset BIGINT,
  champion_version TEXT, config_hash TEXT, notes TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS cascade.flights (
  sim_run_id TEXT NOT NULL, flight_id TEXT NOT NULL, carrier TEXT, flight_number TEXT,
  tail_number TEXT, origin TEXT, dest TEXT, sched_dep_utc TIMESTAMPTZ, sched_arr_utc TIMESTAMPTZ,
  PRIMARY KEY (sim_run_id, flight_id));

CREATE TABLE IF NOT EXISTS cascade.predictions (
  prediction_id UUID PRIMARY KEY, sim_run_id TEXT NOT NULL, flight_id TEXT NOT NULL,
  snapshot_time TIMESTAMPTZ NOT NULL, horizon_min INT NOT NULL, trigger TEXT NOT NULL,
  model_name TEXT NOT NULL, model_version TEXT NOT NULL, model_alias TEXT NOT NULL,
  is_shadow BOOLEAN NOT NULL DEFAULT false,
  p_del15 REAL, delay_q50_min REAL, delay_q90_min REAL,
  feature_schema_version TEXT NOT NULL, features JSONB, max_source_time TIMESTAMPTZ,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now());
CREATE INDEX IF NOT EXISTS ix_pred_run_time ON cascade.predictions (sim_run_id, snapshot_time);
CREATE INDEX IF NOT EXISTS ix_pred_run_flight ON cascade.predictions (sim_run_id, flight_id);

CREATE TABLE IF NOT EXISTS cascade.labels (
  sim_run_id TEXT NOT NULL, flight_id TEXT NOT NULL, act_out_utc TIMESTAMPTZ,
  dep_delay_minutes REAL, del15 BOOLEAN, cancelled BOOLEAN NOT NULL DEFAULT false,
  diverted BOOLEAN NOT NULL DEFAULT false, label_available_at TIMESTAMPTZ,
  PRIMARY KEY (sim_run_id, flight_id));

CREATE TABLE IF NOT EXISTS cascade.monitoring_metrics (
  id BIGSERIAL PRIMARY KEY, sim_run_id TEXT, window_start TIMESTAMPTZ, window_end TIMESTAMPTZ,
  metric TEXT NOT NULL, slice TEXT NOT NULL DEFAULT 'all', model_version TEXT, model_alias TEXT,
  value DOUBLE PRECISION, computed_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS cascade.drift_reports (
  id BIGSERIAL PRIMARY KEY, sim_run_id TEXT, window_start TIMESTAMPTZ, window_end TIMESTAMPTZ,
  model_version TEXT, share_drifted DOUBLE PRECISION, drifted_features JSONB,
  report_uri TEXT, computed_at TIMESTAMPTZ NOT NULL DEFAULT now());

CREATE TABLE IF NOT EXISTS cascade.alerts (
  id BIGSERIAL PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  severity TEXT NOT NULL, rule TEXT NOT NULL, sim_run_id TEXT, message TEXT,
  payload JSONB, action TEXT, acknowledged BOOLEAN NOT NULL DEFAULT false);

-- P1
CREATE TABLE IF NOT EXISTS cascade.nas_events (
  id BIGSERIAL PRIMARY KEY, observed_at TIMESTAMPTZ NOT NULL, feed_update_time TEXT,
  airport TEXT, event_type TEXT NOT NULL, reason TEXT, avg_delay_min REAL, max_delay_min REAL,
  details JSONB, raw_ref TEXT);
CREATE TABLE IF NOT EXISTS cascade.live_metar (
  station_iata TEXT NOT NULL, obs_time_utc TIMESTAMPTZ NOT NULL, fltcat SMALLINT,
  vis_sm REAL, ceiling_ft REAL, wind_kt REAL, gust_kt REAL, wx_codes TEXT, raw_metar TEXT,
  PRIMARY KEY (station_iata, obs_time_utc));
