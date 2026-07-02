document.addEventListener('DOMContentLoaded', () => {
    fetch('/api/model-monitoring')
        .then(r => r.json())
        .then(data => {
            if (data.error) {
                console.error(data.error);
                return;
            }
            renderPerformanceMetrics(data);
            renderCharts(data.metricsOverTime, data.loss);
        })
        .catch(err => console.error("Error loading model monitoring:", err));
});

function renderPerformanceMetrics(data) {
    document.getElementById('model-version-header').textContent = data.version;
    
    // Set score cards
    document.getElementById('metric-accuracy').textContent = `${data.accuracy}%`;
    document.getElementById('metric-precision').textContent = `${data.precision}%`;
    document.getElementById('metric-recall').textContent = `${data.recall}%`;
    document.getElementById('metric-f1').textContent = `${data.f1}%`;
    
    // Set training details
    document.getElementById('detail-lastTrained').textContent = data.trainingDetails.lastTrained;
    document.getElementById('detail-samples').textContent = data.trainingDetails.samples.toLocaleString();
    document.getElementById('detail-validationSamples').textContent = data.trainingDetails.validationSamples.toLocaleString();
    document.getElementById('detail-duration').textContent = data.trainingDetails.duration;
    
    // Set model config
    document.getElementById('config-algorithm').textContent = data.configuration.algorithm;
    document.getElementById('config-features').textContent = data.configuration.features;
    document.getElementById('config-maxDepth').textContent = data.configuration.maxDepth;
    document.getElementById('config-learningRate').textContent = data.configuration.learningRate;
    
    // Set production stats
    document.getElementById('stat-predictions').textContent = data.productionStats.predictionsToday.toLocaleString();
    document.getElementById('stat-latency').textContent = `${data.productionStats.avgLatencyMs}ms`;
    document.getElementById('stat-uptime').textContent = `${data.productionStats.uptime}%`;
    document.getElementById('stat-lastPrediction').textContent = data.productionStats.lastPrediction;
}

function renderCharts(metricsData, lossData) {
    // 1. Metrics Over Time
    const metricsCtx = document.getElementById('metricsOverTimeChart').getContext('2d');
    new Chart(metricsCtx, {
        type: 'line',
        data: {
            labels: metricsData.map(d => d.label),
            datasets: [
                {
                    label: 'Accuracy',
                    data: metricsData.map(d => d.accuracy),
                    borderColor: '#6366f1',
                    borderWidth: 3,
                    tension: 0.4,
                    fill: false
                },
                {
                    label: 'Precision',
                    data: metricsData.map(d => d.precision),
                    borderColor: '#a855f7',
                    borderWidth: 3,
                    tension: 0.4,
                    fill: false
                },
                {
                    label: 'Recall',
                    data: metricsData.map(d => d.recall),
                    borderColor: '#22c55e',
                    borderWidth: 3,
                    tension: 0.4,
                    fill: false
                },
                {
                    label: 'F1 Score',
                    data: metricsData.map(d => d.f1),
                    borderColor: '#ef4444',
                    borderWidth: 3,
                    tension: 0.4,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#64748b', boxWidth: 12 }
                },
                tooltip: {
                    backgroundColor: '#ffffff',
                    titleColor: '#0f172a',
                    bodyColor: '#334155',
                    borderColor: '#e2e8f0',
                    borderWidth: 1,
                    borderRadius: 8
                }
            },
            scales: {
                y: {
                    grid: { display: false },
                    ticks: { color: '#64748b' },
                    suggestedMin: 80,
                    suggestedMax: 100
                },
                x: {
                    grid: { display: false },
                    ticks: { color: '#64748b' }
                }
            }
        }
    });

    // 2. Training vs Validation Loss
    const lossCtx = document.getElementById('lossChart').getContext('2d');
    new Chart(lossCtx, {
        type: 'line',
        data: {
            labels: lossData.map(d => d.epoch),
            datasets: [
                {
                    label: 'Training Loss',
                    data: lossData.map(d => d.training),
                    borderColor: '#6366f1',
                    borderWidth: 3,
                    tension: 0.4,
                    fill: false
                },
                {
                    label: 'Validation Loss',
                    data: lossData.map(d => d.validation),
                    borderColor: '#ef4444',
                    borderWidth: 3,
                    tension: 0.4,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#64748b', boxWidth: 12 }
                },
                tooltip: {
                    backgroundColor: '#ffffff',
                    titleColor: '#0f172a',
                    bodyColor: '#334155',
                    borderColor: '#e2e8f0',
                    borderWidth: 1,
                    borderRadius: 8
                }
            },
            scales: {
                y: {
                    grid: { display: false },
                    ticks: { color: '#64748b' }
                },
                x: {
                    grid: { display: false },
                    ticks: { color: '#64748b' },
                    title: { display: true, text: 'Epoch', color: '#64748b' }
                }
            }
        }
    });
}
