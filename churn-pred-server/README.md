# ChurnGuard Prediction Server & UI

This directory contains the consolidated ChurnGuard system, containing both the FastAPI backend APIs and the built-in HTML/CSS/JS frontend interface.

## Architecture Overview

By using FastAPI's static mounting and Jinja2 templating, the application does not require any Node.js, Bun, Vite, or React compiling steps:

*   **Backend & APIs**: Managed in `app.py` and `api/routes.py`.
*   **HTML Templates**: Located in `templates/` (using Jinja2 template inheritance with `base.html`).
*   **Static Assets**: Located in `static/` (contains custom CSS in `static/css/style.css` and page-specific frontend scripts in `static/js/`).
*   **Machine Learning**: Preprocessing, training, and predicting logic is located under `ml/`.

## Running the Application

1.  Ensure you have python and the dependencies from `requirements.txt` installed:
    ```bash
    pip install -r requirements.txt
    ```
2.  Run the server:
    ```bash
    python app.py
    ```
3.  Access the web interface at `http://localhost:5000` (or the port specified in `config.py`).

## Making Updates

### Updating Styles
*   Global classes and utility styling can be updated directly via Tailwind CSS utility classes inside the HTML files in `templates/`.
*   Custom styling overrides are written in `static/css/style.css`.

### Updating Page Functionality
*   Each page has a corresponding javascript file under `static/js/` (e.g. `dashboard.js`, `customers.js`, `performance.js`, `retraining.js`). These handle data fetching from the API and rendering to the DOM.
