from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
import logging
from ml import train
from datetime import datetime

# Initialize scheduler
scheduler = BackgroundScheduler()

logger = logging.getLogger("churnguard.scheduler")

def run_monthly_retrain_job():
    """
    Job wrapper to trigger model retraining.
    """
    logger.info(f"Scheduled Monthly Retraining started at {datetime.now().isoformat()}")
    try:
        # Run training pipeline with default parameters
        info = train.train_model(tuning_method='random')
        logger.info(f"Scheduled Monthly Retraining completed. Active version: {info.get('version')}, status: {info.get('status')}")
    except Exception as e:
        logger.error(f"Error during scheduled monthly retraining: {e}")

def start_scheduler():
    """
    Starts the background scheduler and registers the monthly retraining job.
    """
    if not scheduler.running:
        # Schedule to run on the 1st day of every month at midnight
        trigger = CronTrigger(day=1, hour=0, minute=0)
        
        # For demonstration and testing purposes, we also add a helper/fallback trigger 
        # or we just keep the monthly trigger as required by the diagram.
        scheduler.add_job(
            run_monthly_retrain_job,
            trigger=trigger,
            id="monthly_retrain_job",
            replace_existing=True
        )
        
        scheduler.start()
        print("APScheduler Monthly Retraining scheduler started successfully.")
    else:
        print("Scheduler is already running.")

def stop_scheduler():
    """
    Stops the background scheduler.
    """
    if scheduler.running:
        scheduler.shutdown()
        print("APScheduler Monthly Retraining scheduler stopped.")

def get_scheduler_jobs():
    """
    Returns lists of active jobs and their next run times.
    """
    jobs = []
    if scheduler.running:
        for job in scheduler.get_jobs():
            jobs.append({
                "id": job.id,
                "name": job.name,
                "next_run_time": job.next_run_time.isoformat() if job.next_run_time else None
            })
    return jobs
