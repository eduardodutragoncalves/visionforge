from fastapi import APIRouter, HTTPException
from engine.orchestrator.core import orchestrator

router = APIRouter()

@router.post("/runs/{run_id}/stop")
async def stop_run(run_id: str):
    if not await orchestrator.request_training_stop(run_id):
        raise HTTPException(status_code=409, detail="This training worker can no longer be stopped from Training.")
    return {"status": "stopping", "run_id": run_id}
