# ADR-012: Frozen MinIO image

Status: accepted

## Context
Cascade needs an S3-compatible object store for MLflow artifacts, the DVC remote and reports
(01 §4), and the spec planned on MinIO. The pre-flight check on 2026-11-05 found no image to pin:
`minio/minio` and `minio/mc` were gone from Docker Hub (its API answered "object not found"),
`quay.io/minio/*` required authentication, and the GitHub repository was archived as no longer
maintained (project notes "Infra: MinIO"). 08 §1 requires a pinned tag for every service, so
T0.3 could not start without a choice.

## Decision
Use the frozen image `bitnamilegacy/minio:2025.7.23-debian-12-r5`, for both the `minio` service and
the `minio-init` job, which runs `mc` from the same image. It keeps the S3 API and ports the spec
was written for, and in exchange it is unmaintained. Decided on 2026-11-05, implemented in T0.3.

## Alternatives
These are the options the decision was made between.
- SeaweedFS (`chrislusf/seaweedfs`): maintained, but a different setup.
- RustFS (`rustfs/rustfs:1.0.4`): a newer project.

The upstream MinIO images were not an option, for the reasons in Context.

## Consequences
What T0.3 verified, on the running stack:
- `minio-init` creates the buckets `mlflow-artifacts`, `dvc` and `reports`, and `make check-core`
  confirms all three exist (`check_minio` in `src/cascade/common/health.py`). If that job fails,
  `make up-core` exits non-zero (project notes "Infra: `up --wait`").
- The MLflow round trip works: `make check-core` logs an artifact through the tracking server, reads
  the object straight from S3 and compares the bytes (`artifact_round_trip` in the same file).
- A marker in MinIO survived `docker compose down` without `-v` followed by `make up-core`
  (T0.3).
- The image runs as uid 1001. It is 99 MB compressed on Docker Hub and 399 MB on disk, and MinIO
  used 69 MiB at idle (08 §5).
- `tests/unit/test_compose_policy.py` fails if either service moves off this tag.

Not exercised yet: the DVC remote (T2.6), and real use of the `reports` bucket.

Risks:
- The image is unmaintained, so a bug or vulnerability in it will not be fixed upstream. Its ports
  are published on `127.0.0.1` only (08 §1).
- The tag could disappear as the upstream images did. A machine that already holds the image keeps
  working, but a new one could not pull it.

Why a later swap should be cheap: clients use only the S3 API plus an endpoint URL, namely
`s3.endpoint_url` for Cascade and `MLFLOW_S3_ENDPOINT_URL` for MLflow. A swap would change the
`minio` and `minio-init` services in `docker-compose.yml` (image, data path `/bitnami/minio/data`,
health path `/minio/health/live`, the `mc` bucket command), the `MINIO_ROOT_*` variables that
`scripts/init_env.py` ties to `AWS_*`, and the tag in the policy test. Objects already in the
`minio-data` volume would have to be copied across. No swap has been tried, so "cheap" is a reading
of how the clients connect, not a measurement.
