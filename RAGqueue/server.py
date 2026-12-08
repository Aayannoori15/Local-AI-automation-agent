from fastapi import FastAPI,Query
from .client.rq_client import queue
from .queues.worker import process
app=FastAPI()

@app.get('/')
def root():
    return {'status':'app running'}

def enqueue(query: str = Query(...)):
    job=queue.enqueue(process,query)
    return {'status':'queued','job_id':job.id}

@app.get('/job_status')
def get_result(job_id:str):
    job=queue.fetch_job(job_id=job_id)
    result=job.return_value()
    return {'result':result}