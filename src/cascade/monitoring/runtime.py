"""The monitor's production adapters: Postgres, the dead-letter topic, MLflow and MinIO.

``cascade.monitoring.job`` holds the logic and talks only to the protocols it defines; this module
is the one place that knows the real systems, so tests replace it whole. Each adapter opens what it
needs per call and closes it again: a pass runs every few wall seconds, and a connection held
across passes would outlive a Postgres restart.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta
from typing import Any

import pandas as pd

from cascade.common.config import Settings
from cascade.common.db import connect
from cascade.common.logs import get_logger
from cascade.monitoring import store
from cascade.monitoring.airflow import AirflowClient
from cascade.monitoring.alerts import Alert, dag_run_id, retrain_conf
from cascade.monitoring.drift import DriftResult
from cascade.monitoring.job import MonitorDeps, MonitorJob
from cascade.monitoring.performance import MetricValue
from cascade.monitoring.quality import LetterInfo, letter_info
from cascade.monitoring.reference import load_reference
from cascade.monitoring.windows import Window
from cascade.stream.sim_runs import SimRun, active_run, get_run, recent_runs

log = get_logger(__name__)

DLQ_TOPIC = "dlq.v1"


class PostgresStore:
    """``MonitorStore`` on the cascade database, as the owner role (the monitor writes)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def runs(self, sim_run_ids: Sequence[str] | None) -> list[SimRun]:
        """The named runs (unknown ids are logged and skipped), or the active ones."""
        with connect(self.settings.postgres) as connection:
            if sim_run_ids is None:
                grace = timedelta(hours=self.settings.monitoring.active_grace_hours)
                return recent_runs(connection, grace)
            found = []
            for sim_run_id in sim_run_ids:
                run = get_run(connection, sim_run_id)
                if run is None:
                    log.warning("monitor.unknown_run", sim_run_id=sim_run_id)
                else:
                    found.append(run)
            return found

    def done_windows(self, sim_run_id: str, family: str) -> set[datetime]:
        """See ``store.done_windows``."""
        with connect(self.settings.postgres) as connection:
            return store.done_windows(connection, sim_run_id, family)

    def window_rows(self, sim_run_id: str, window: Window) -> pd.DataFrame:
        """See ``store.window_rows``."""
        with connect(self.settings.postgres) as connection:
            return store.window_rows(connection, sim_run_id, window)

    def champion_requests(
        self, sim_run_id: str, window: Window
    ) -> Iterator[tuple[dict[str, Any], float | None, str, str]]:
        """See ``store.champion_requests``; the connection lives as long as the iteration."""
        with connect(self.settings.postgres) as connection:
            yield from store.champion_requests(connection, sim_run_id, window)

    def write_family(
        self, sim_run_id: str, window: Window, family: str, values: Sequence[MetricValue]
    ) -> int:
        """See ``store.write_family``."""
        with connect(self.settings.postgres) as connection:
            return store.write_family(connection, sim_run_id, window, family, values)

    def write_drift_report(
        self,
        sim_run_id: str,
        window: Window,
        *,
        model_version: str,
        share_drifted: float,
        features: dict[str, dict[str, Any]],
        report_uri: str | None,
    ) -> None:
        """See ``store.write_drift_report``."""
        with connect(self.settings.postgres) as connection:
            store.write_drift_report(
                connection,
                sim_run_id,
                window,
                model_version=model_version,
                share_drifted=share_drifted,
                features=features,
                report_uri=report_uri,
            )

    def rule_metrics(self, sim_run_id: str) -> pd.DataFrame:
        """See ``store.rule_metrics``."""
        with connect(self.settings.postgres) as connection:
            return store.rule_metrics(connection, sim_run_id)

    def record_alert(self, alert: Alert) -> int | None:
        """See ``store.insert_alert``."""
        with connect(self.settings.postgres) as connection:
            return store.insert_alert(connection, alert)

    def set_alert_action(self, alert_id: int, action: str) -> None:
        """See ``store.set_alert_action``."""
        with connect(self.settings.postgres) as connection:
            store.set_alert_action(connection, alert_id, action)

    def alerts_with_action(
        self, sim_run_id: str, actions: Sequence[str]
    ) -> list[tuple[int, str, str, str, str, dict[str, Any]]]:
        """See ``store.alerts_with_action``."""
        with connect(self.settings.postgres) as connection:
            return store.alerts_with_action(connection, sim_run_id, actions)

    def acknowledge_resolved(self, resolved: Sequence[tuple[str, str]]) -> int:
        """See ``store.acknowledge_resolved``."""
        with connect(self.settings.postgres) as connection:
            return store.acknowledge_resolved(connection, resolved)

    def active_run_id(self) -> str | None:
        """The newest run that has not ended, for service alerts."""
        with connect(self.settings.postgres) as connection:
            run = active_run(connection)
        return None if run is None else run.sim_run_id


def read_dead_letters(settings: Settings) -> list[LetterInfo]:
    """Read every letter still kept on ``dlq.v1``, from the start, without a consumer group.

    The topic is small by design (it holds failures only, for two weeks), so reading it whole on
    every pass is cheaper than tracking offsets, and it can never miss a letter written while the
    monitor was down. Partitions are assigned, not subscribed, so no group offsets are committed.
    """
    from confluent_kafka import OFFSET_BEGINNING, Consumer, TopicPartition

    timeout = float(settings.health.client_timeout_s)
    consumer = Consumer(
        {
            "bootstrap.servers": settings.kafka.bootstrap_servers,
            "group.id": "cascade-monitor-dlq-reader",
            "enable.auto.commit": False,
            "log_level": 3,
        }
    )
    letters: list[LetterInfo] = []
    try:
        metadata = consumer.list_topics(DLQ_TOPIC, timeout=timeout)
        topic = metadata.topics.get(DLQ_TOPIC)
        if topic is None or topic.error is not None:
            raise RuntimeError(f"{DLQ_TOPIC} not found")
        ends = {}
        for partition in topic.partitions:
            low, high = consumer.get_watermark_offsets(
                TopicPartition(DLQ_TOPIC, partition), timeout=timeout
            )
            if high > low:
                ends[partition] = high
        if not ends:
            return letters
        consumer.assign([TopicPartition(DLQ_TOPIC, p, OFFSET_BEGINNING) for p in ends])
        remaining = dict(ends)
        while remaining:
            message = consumer.poll(timeout)
            if message is None:
                log.warning("monitor.dlq_read_incomplete", left=sum(remaining.values()))
                break
            if message.error():
                continue
            try:
                letters.append(letter_info(json.loads(message.value() or b"{}")))
            except ValueError:
                letters.append(LetterInfo(None, None, True))
            offset = message.offset() or 0
            if offset + 1 >= remaining.get(message.partition() or 0, 0):
                remaining.pop(message.partition() or 0, None)
    finally:
        consumer.close()
    return letters


class S3ReportSaver:
    """Puts Evidently's HTML at ``s3://{reports bucket}/drift/{sim_run_id}/{window}.html``."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def key(self, sim_run_id: str, window: Window) -> str:
        """The object key of one window's report."""
        return f"drift/{sim_run_id}/{window.key.replace(':', '')}.html"

    def __call__(self, sim_run_id: str, window: Window, drift: DriftResult) -> str | None:
        """Upload the report and return its URI."""
        import tempfile
        from pathlib import Path

        import boto3

        if drift.snapshot is None:
            return None
        s3 = self.settings.s3
        if s3.access_key_id is None or s3.secret_access_key is None:
            raise ValueError("AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY are not set")
        client = boto3.client(
            "s3",
            endpoint_url=s3.endpoint_url,
            region_name=s3.region,
            aws_access_key_id=s3.access_key_id.get_secret_value(),
            aws_secret_access_key=s3.secret_access_key.get_secret_value(),
        )
        key = self.key(sim_run_id, window)
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "report.html"
            drift.save_html(str(path))
            client.upload_file(
                str(path), s3.buckets.reports, key, ExtraArgs={"ContentType": "text/html"}
            )
        return f"s3://{s3.buckets.reports}/{key}"


def trigger_retrain(settings: Settings, alert: Alert) -> str:
    """Start ``airflow.retrain_dag_id`` for a PerformanceDrop alert; return the DAG run id."""
    client = AirflowClient.from_settings(settings)
    try:
        return client.trigger(
            settings.airflow.retrain_dag_id,
            dag_run_id(alert),
            retrain_conf(alert),
            note=alert.message[:500],
        )
    finally:
        client.close()


def production_job(settings: Settings) -> MonitorJob:
    """The job wired to Postgres, MLflow, the dead-letter topic, MinIO and Airflow."""
    deps = MonitorDeps(
        reference=lambda version: load_reference(settings, version),
        dead_letters=lambda: read_dead_letters(settings),
        save_report=S3ReportSaver(settings),
        trigger_retrain=lambda alert: trigger_retrain(settings, alert),
    )
    return MonitorJob(settings, PostgresStore(settings), deps)
