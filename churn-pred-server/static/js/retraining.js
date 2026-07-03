let pollInterval = null;

document.addEventListener('DOMContentLoaded', () => {
    fetchRetrainingData();

    // Form submit handler
    const form = document.getElementById('retrain-form');
    form.addEventListener('submit', (e) => {
        e.preventDefault();
        
        const btn = document.getElementById('btn-start-training');
        btn.disabled = true;
        btn.innerHTML = `<i data-lucide="loader" class="w-4 h-4 animate-spin"></i> Starting...`;
        lucide.createIcons();

        const payload = {
            iterations: parseInt(document.getElementById('config-estimators').value),
            maxDepth: parseInt(document.getElementById('config-max-depth').value),
            learningRate: parseFloat(document.getElementById('config-lr').value),
            algorithm: document.getElementById('config-algo').value,
            tuningMethod: document.getElementById('config-tuning').value
        };

        fetch('/api/start-retraining', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        })
        .then(r => r.json())
        .then(data => {
            fetchRetrainingData();
            startPolling();
        })
        .catch(err => {
            console.error("Retraining trigger error:", err);
            btn.disabled = false;
            btn.innerHTML = `<i data-lucide="play-circle" class="w-4 h-4"></i> Start Retraining`;
            lucide.createIcons();
        });
    });
});

function fetchRetrainingData() {
    fetch('/api/retraining')
        .then(r => r.json())
        .then(data => {
            updateStatusBadge(data.status);
            
            // Set header stats
            document.getElementById('status-last-training').textContent = data.lastTraining;
            document.getElementById('status-current-version').textContent = data.currentVersion;
            document.getElementById('status-current-accuracy').textContent = data.currentAccuracy > 0 ? `${data.currentAccuracy}%` : 'Pending';

            // Set detail cards
            document.getElementById('stat-data-available').textContent = data.availableTrainingData.toLocaleString();
            document.getElementById('stat-new-data').textContent = data.newDataSinceLastTrain.toLocaleString();
            document.getElementById('stat-quality').textContent = `${data.dataQualityScore}%`;

            // Render history table
            renderHistoryTable(data.history);

            if (data.status === 'running') {
                startPolling();
            } else {
                stopPolling();
                const btn = document.getElementById('btn-start-training');
                btn.disabled = false;
                btn.innerHTML = `<i data-lucide="play-circle" class="w-4 h-4"></i> Start Retraining`;
                lucide.createIcons();
            }
        })
        .catch(err => console.error("Error loading retraining status:", err));
}

function updateStatusBadge(status) {
    const badge = document.getElementById('training-status-badge');
    badge.className = "inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-semibold uppercase";

    if (status === 'idle') {
        badge.classList.add('border-slate-200', 'bg-slate-50', 'text-slate-600');
        badge.innerHTML = `Idle`;
    } else if (status === 'running') {
        badge.classList.add('border-indigo-200', 'bg-indigo-50', 'text-indigo-700');
        badge.innerHTML = `Training...`;
    } else {
        badge.classList.add('border-rose-200', 'bg-rose-50', 'text-rose-700');
        badge.innerHTML = `${status}`;
    }
    lucide.createIcons();
}

function renderHistoryTable(history) {
    const tbody = document.getElementById('history-table-body');
    tbody.innerHTML = '';

    if (!history || history.length === 0) {
        tbody.innerHTML = `
            <tr>
                <td colspan="5" class="py-4 px-4 text-center text-slate-500 font-semibold">
                    No training runs recorded yet.
                </td>
            </tr>
        `;
        return;
    }

    history.forEach(h => {
        const row = document.createElement('tr');
        row.className = 'border-b border-slate-200 last:border-0 hover:bg-slate-50';
        row.innerHTML = `
            <td class="py-4 px-4 font-bold text-slate-900">${h.version}</td>
            <td class="py-4 px-4 text-slate-500">${h.trainedAt}</td>
            <td class="py-4 px-4 text-slate-500">${h.duration}</td>
            <td class="py-4 px-4 font-bold text-emerald-600">${h.accuracy}%</td>
            <td class="py-4 px-4">
                <span class="inline-flex items-center gap-1.5 rounded bg-emerald-100 px-2.5 py-0.5 text-xs font-semibold text-emerald-700 capitalize">
                    ${h.status}
                </span>
            </td>
        `;
        tbody.appendChild(row);
    });
}

function startPolling() {
    if (pollInterval === null) {
        pollInterval = setInterval(fetchRetrainingData, 4000);
    }
}

function stopPolling() {
    if (pollInterval !== null) {
        clearInterval(pollInterval);
        pollInterval = null;
    }
}
