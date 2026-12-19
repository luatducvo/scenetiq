from scenetiq.application.errors import ConflictError, UnknownJobError
from scenetiq.application.jobs.job_runner import JobRunner
from scenetiq.application.use_cases.ports import SceneStore


class CancelJob:
    def __init__(self, store: SceneStore, runner: JobRunner) -> None:
        self._store = store
        self._runner = runner

    def run(self, job_id: str) -> None:
        record = self._store.get_job(job_id)
        if record is None:
            raise UnknownJobError
        if not record.unfinished:
            raise ConflictError(f"job is {record.status.value}")
        if not self._runner.cancel(job_id):
            raise ConflictError("job is already finishing")
