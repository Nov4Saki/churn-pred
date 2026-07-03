let charts = {};

document.addEventListener('DOMContentLoaded', () => {
    loadDataQuality();
    loadEdaReport();
});

function refreshReport() {
    loadDataQuality();
    loadEdaReport();
}

function loadDataQuality() {
    fetch('/api/data-quality')
        .then(response => response.json())
        .then(data => {
            document.getElementById('quality-score').textContent = data.overall_score;
            document.getElementById('quality-score-bar').style.width = `${data.overall_score}%`;
            
            // Set badge color depending on readiness
            const badge = document.getElementById('readiness-badge');
            if (data.is_ready) {
                badge.className = "inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold bg-emerald-50 text-emerald-700 border border-emerald-200";
                badge.textContent = "Production Ready";
            } else {
                badge.className = "inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold bg-amber-50 text-amber-700 border border-amber-200";
                badge.textContent = "Review Needed";
            }

            document.getElementById('total-records').textContent = data.total_rows.toLocaleString();
            document.getElementById('completeness-score').textContent = `${data.completeness_score}%`;
            document.getElementById('duplicates-pct').textContent = `${data.duplicate_pct}%`;
            document.getElementById('outlier-rate').textContent = `${data.outlier_rate}%`;

            // Display issues list
            const container = document.getElementById('issues-container');
            const list = document.getElementById('issues-list');
            list.innerHTML = '';
            
            if (data.issues && data.issues.length > 0) {
                container.classList.remove('hidden');
                data.issues.forEach(issue => {
                    const li = document.createElement('li');
                    li.textContent = issue;
                    list.appendChild(li);
                });
            } else {
                container.classList.add('hidden');
            }
        })
        .catch(err => {
            console.error("Error fetching data quality metrics:", err);
        });
}

function loadEdaReport() {
    fetch('/api/eda-report')
        .then(response => response.json())
        .then(data => {
            if (data.error) {
                console.error("EDA Report returned error:", data.error);
                return;
            }
            
            // 1. Findings
            const findingsContainer = document.getElementById('findings-container');
            findingsContainer.innerHTML = '';
            if (data.findings && data.findings.length > 0) {
                data.findings.forEach(finding => {
                    const div = document.createElement('div');
                    div.className = "flex items-start gap-3 p-3 rounded-lg bg-slate-50 border border-slate-200/50 text-sm text-slate-700 leading-normal";
                    div.innerHTML = `
                        <div class="w-1.5 h-1.5 rounded-full bg-indigo-500 mt-2 shrink-0"></div>
                        <p>${finding}</p>
                    `;
                    findingsContainer.appendChild(div);
                });
            } else {
                findingsContainer.innerHTML = `<p class="text-sm text-slate-500">No findings detected.</p>`;
            }

            // 2. Bias check
            if (data.bias_check) {
                document.getElementById('disparity-ratio').textContent = `${data.bias_check.disparity_ratio}x`;
                document.getElementById('disparity-finding').textContent = data.bias_check.finding || "No significant spend bias detected.";
            }

            // Destroy existing charts to reload
            Object.values(charts).forEach(c => c.destroy());
            charts = {};

            // 3. Subscription Churn Chart
            if (data.subscription_churn && data.subscription_churn.length > 0) {
                const ctx = document.getElementById('subscriptionChurnChart').getContext('2d');
                charts.sub = new Chart(ctx, {
                    type: 'bar',
                    data: {
                        labels: data.subscription_churn.map(s => s.tier),
                        datasets: [{
                            label: 'Churn Rate (%)',
                            data: data.subscription_churn.map(s => s.rate),
                            backgroundColor: '#6366f1',
                            borderRadius: 6,
                            maxBarThickness: 45
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            legend: { display: false }
                        },
                        scales: {
                            y: { beginAtZero: true, title: { display: true, text: 'Percentage (%)' } }
                        }
                    }
                });
            }

            // 4. Tenure Cohort Churn Chart
            if (data.tenure_churn && data.tenure_churn.length > 0) {
                const ctx = document.getElementById('tenureChurnChart').getContext('2d');
                charts.tenure = new Chart(ctx, {
                    type: 'bar',
                    data: {
                        labels: data.tenure_churn.map(t => t.cohort),
                        datasets: [{
                            label: 'Churn Rate (%)',
                            data: data.tenure_churn.map(t => t.rate),
                            backgroundColor: '#10b981',
                            borderRadius: 6,
                            maxBarThickness: 45
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            legend: { display: false }
                        },
                        scales: {
                            y: { beginAtZero: true, title: { display: true, text: 'Percentage (%)' } }
                        }
                    }
                });
            }

            // 5. Monthly ARPU Trend Chart
            if (data.monthly_trends && data.monthly_trends.arpu) {
                const ctx = document.getElementById('arpuTrendChart').getContext('2d');
                const arpuData = data.monthly_trends.arpu;
                charts.arpu = new Chart(ctx, {
                    type: 'line',
                    data: {
                        labels: arpuData.months,
                        datasets: [
                            {
                                label: 'Retained Customers',
                                data: arpuData.retained,
                                borderColor: '#10b981',
                                backgroundColor: 'rgba(16, 185, 129, 0.05)',
                                fill: true,
                                tension: 0.3
                            },
                            {
                                label: 'Churned Customers',
                                data: arpuData.churned,
                                borderColor: '#ef4444',
                                backgroundColor: 'rgba(239, 68, 68, 0.05)',
                                fill: true,
                                tension: 0.3
                            }
                        ]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        scales: {
                            y: { title: { display: true, text: 'Average ARPU ($)' } }
                        }
                    }
                });
            }

            // 6. Monthly MOU (Voice) Trend Chart
            if (data.monthly_trends && data.monthly_trends.mou) {
                const ctx = document.getElementById('mouTrendChart').getContext('2d');
                const mouData = data.monthly_trends.mou;
                charts.mou = new Chart(ctx, {
                    type: 'line',
                    data: {
                        labels: mouData.months,
                        datasets: [
                            {
                                label: 'Retained Customers',
                                data: mouData.retained,
                                borderColor: '#10b981',
                                backgroundColor: 'rgba(16, 185, 129, 0.05)',
                                fill: true,
                                tension: 0.3
                            },
                            {
                                label: 'Churned Customers',
                                data: mouData.churned,
                                borderColor: '#ef4444',
                                backgroundColor: 'rgba(239, 68, 68, 0.05)',
                                fill: true,
                                tension: 0.3
                            }
                        ]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        scales: {
                            y: { title: { display: true, text: 'Average Minutes of Use (MOU)' } }
                        }
                    }
                });
            }

            // 7. Correlation Chart
            if (data.correlations && data.correlations.length > 0) {
                const ctx = document.getElementById('correlationChart').getContext('2d');
                const labels = data.correlations.map(c => c.feature);
                const values = data.correlations.map(c => c.correlation);
                const colors = values.map(v => v >= 0 ? '#6366f1' : '#f59e0b');

                charts.correlation = new Chart(ctx, {
                    type: 'bar',
                    data: {
                        labels: labels,
                        datasets: [{
                            label: 'Correlation Coefficient',
                            data: values,
                            backgroundColor: colors,
                            borderRadius: 4
                        }]
                    },
                    options: {
                        indexAxis: 'y',
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            legend: { display: false }
                        },
                        scales: {
                            x: {
                                min: -1.0,
                                max: 1.0,
                                title: { display: true, text: 'Pearson Correlation' }
                            }
                        }
                    }
                });
            }
        })
        .catch(err => {
            console.error("Error loading EDA insights:", err);
        });
}
