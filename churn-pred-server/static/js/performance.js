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
            renderPrAndThresholdCharts(data.pr_curve, data.threshold_curves, data.optimal_threshold);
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

function renderPrAndThresholdCharts(prData, thresholdData, optimalThreshold) {
    // 1. Precision-Recall Curve Chart
    const prCtx = document.getElementById('prCurveChart').getContext('2d');
    const sortedPrData = (prData || []).slice().sort((a, b) => a.recall - b.recall);
    
    new Chart(prCtx, {
        type: 'line',
        data: {
            labels: sortedPrData.map(d => d.recall.toFixed(2)),
            datasets: [{
                label: 'Precision',
                data: sortedPrData.map(d => d.precision),
                borderColor: '#8b5cf6',
                borderWidth: 3,
                tension: 0.3,
                fill: true,
                backgroundColor: 'rgba(139, 92, 246, 0.05)',
                pointRadius: 2
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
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
                    title: { display: true, text: 'Precision', color: '#64748b' },
                    grid: { display: false },
                    ticks: { color: '#64748b' },
                    min: 0,
                    max: 1
                },
                x: {
                    title: { display: true, text: 'Recall', color: '#64748b' },
                    grid: { display: false },
                    ticks: { color: '#64748b' },
                    min: 0,
                    max: 1
                }
            }
        }
    });

    // 2. Threshold Curve Chart
    const thCtx = document.getElementById('thresholdCurveChart').getContext('2d');
    const sortedThData = (thresholdData || []).slice().sort((a, b) => a.threshold - b.threshold);
    
    const costs = sortedThData.map(d => d.business_cost);
    const maxCost = Math.max(...costs, 1);
    const minCost = Math.min(...costs, 0);
    const costRange = maxCost - minCost;
    
    new Chart(thCtx, {
        type: 'line',
        data: {
            labels: sortedThData.map(d => d.threshold.toFixed(2)),
            datasets: [
                {
                    label: 'F1 Score',
                    data: sortedThData.map(d => d.f1),
                    borderColor: '#ef4444',
                    borderWidth: 2,
                    tension: 0.3,
                    fill: false,
                    pointRadius: 0
                },
                {
                    label: 'Recall',
                    data: sortedThData.map(d => d.recall),
                    borderColor: '#22c55e',
                    borderWidth: 2,
                    tension: 0.3,
                    fill: false,
                    pointRadius: 0
                },
                {
                    label: 'Normalized Business Cost',
                    data: sortedThData.map(d => (d.business_cost - minCost) / costRange),
                    borderColor: '#f59e0b',
                    borderWidth: 2.5,
                    borderDash: [5, 5],
                    tension: 0.3,
                    fill: false,
                    pointRadius: 0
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
                    borderRadius: 8,
                    callbacks: {
                        label: function(context) {
                            const index = context.dataIndex;
                            const item = sortedThData[index];
                            if (context.datasetIndex === 2) {
                                return `Total Business Cost: $${item.business_cost.toLocaleString()}`;
                            }
                            return `${context.dataset.label}: ${context.raw.toFixed(2)}`;
                        }
                    }
                }
            },
            scales: {
                y: {
                    grid: { display: false },
                    ticks: { color: '#64748b' },
                    min: 0,
                    max: 1
                },
                x: {
                    title: { display: true, text: 'Classification Probability Threshold', color: '#64748b' },
                    grid: { display: false },
                    ticks: { color: '#64748b' }
                }
            }
        }
    });
}
