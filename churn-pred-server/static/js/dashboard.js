document.addEventListener('DOMContentLoaded', () => {
    // Fetch and render metrics
    fetch('/api/dashboard-metrics')
        .then(r => r.json())
        .then(data => {
            if (data.error) {
                console.error(data.error);
                return;
            }
            renderKpiCards(data);
            renderBusinessMetrics(data.businessMetrics);
            renderAlertBanner(data.performanceAlert);
            renderCharts(data.churnTrend, data.subscriptionDistribution);
            renderRiskSummary(data.riskBreakdown);
        })
        .catch(err => console.error("Error loading dashboard metrics:", err));
});

function renderKpiCards(data) {
    const kpiGrid = document.getElementById('kpi-grid');
    kpiGrid.innerHTML = ''; // Clear skeleton loader

    const kpis = [
        { label: "Total Customers", value: data.totalCustomers.value.toLocaleString(), delta: data.totalCustomers.delta, icon: "users", tone: "primary" },
        { label: "Churn Rate", value: `${data.churnRate.value}%`, delta: data.churnRate.delta, icon: "trending-up", tone: "accent" },
        { label: "Model Accuracy", value: `${data.modelAccuracy.value}%`, delta: data.modelAccuracy.delta, icon: "target", tone: "success" },
        { label: "Active Alerts", value: data.activeAlerts.value, delta: data.activeAlerts.delta, icon: "alert-triangle", tone: "destructive" }
    ];

    kpis.forEach(kpi => {
        const deltaColor = kpi.delta.isGood ? 'text-emerald-500' : 'text-rose-500';
        const deltaSymbol = kpi.delta.direction === 'up' ? '+' : '';
        const toneClasses = {
            primary: 'bg-indigo-600/10 text-indigo-500',
            accent: 'bg-violet-600/10 text-violet-500',
            success: 'bg-emerald-600/10 text-emerald-500',
            destructive: 'bg-rose-600/10 text-rose-500'
        };

        const kpiCard = document.createElement('div');
        kpiCard.className = 'premium-card p-6';
        kpiCard.innerHTML = `
            <div class="flex items-start justify-between gap-4">
                <p class="text-sm font-medium text-slate-500">${kpi.label}</p>
            </div>
            <p class="mt-4 text-3xl font-extrabold text-slate-900 leading-none">${kpi.value}</p>
            <p class="mt-3.5 text-xs">
                <span class="font-bold ${deltaColor}">${deltaSymbol}${kpi.delta.value}%</span>
                <span class="text-slate-500">vs last month</span>
            </p>
        `;
        kpiGrid.appendChild(kpiCard);
    });

    lucide.createIcons();
}

function renderAlertBanner(alert) {
    const banner = document.getElementById('performance-alert-banner');
    if (alert && alert.message) {
        document.getElementById('alert-title').textContent = alert.title;
        document.getElementById('alert-message').textContent = alert.message;
        banner.classList.remove('hidden');
    }
}

function renderRiskSummary(breakdown) {
    document.getElementById('risk-high').textContent = breakdown.high.toLocaleString();
    document.getElementById('risk-medium').textContent = breakdown.medium.toLocaleString();
    document.getElementById('risk-low').textContent = breakdown.low.toLocaleString();
}

function renderBusinessMetrics(metrics) {
    if (metrics) {
        document.getElementById('biz-rev-at-risk').textContent = `$${metrics.revenueAtRisk.toLocaleString()}`;
        document.getElementById('biz-saved-rev').textContent = `$${metrics.estimatedSavedRevenue.toLocaleString()}`;
        document.getElementById('biz-camp-cost').textContent = `$${metrics.campaignCost.toLocaleString()}`;
        document.getElementById('biz-roi').textContent = `${metrics.roi}%`;
    }
}

function renderCharts(trendData, subData) {
    // 1. Churn Trend Chart
    const trendCtx = document.getElementById('churnTrendChart').getContext('2d');
    new Chart(trendCtx, {
        type: 'line',
        data: {
            labels: trendData.map(d => d.month),
            datasets: [{
                label: 'Churn Rate %',
                data: trendData.map(d => d.rate),
                borderColor: '#6366f1',
                backgroundColor: (context) => {
                    const ctx = context.chart.ctx;
                    const gradient = ctx.createLinearGradient(0, 0, 0, 300);
                    gradient.addColorStop(0, 'rgba(99, 102, 241, 0.5)');
                    gradient.addColorStop(1, 'rgba(99, 102, 241, 0.0)');
                    return gradient;
                },
                borderWidth: 3,
                tension: 0.4,
                fill: true,
                pointBackgroundColor: '#818cf8',
                pointRadius: 4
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
                    borderRadius: 8,
                    padding: 10
                }
            },
            scales: {
                y: {
                    grid: { display: false },
                    ticks: { color: '#64748b' }
                },
                x: {
                    grid: { display: false },
                    ticks: { color: '#64748b' }
                }
            }
        }
    });

    // 2. Subscription Distribution Chart
    const subCtx = document.getElementById('subscriptionChart').getContext('2d');
    new Chart(subCtx, {
        type: 'bar',
        data: {
            labels: subData.map(d => d.tier),
            datasets: [{
                label: 'Churned Count',
                data: subData.map(d => d.churned),
                backgroundColor: 'rgba(139, 92, 246, 0.85)',
                hoverBackgroundColor: '#8b5cf6',
                borderRadius: 8,
                barThickness: 32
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
                    borderRadius: 8,
                    padding: 10
                }
            },
            scales: {
                y: {
                    grid: { display: false },
                    ticks: { color: '#64748b' }
                },
                x: {
                    grid: { display: false },
                    ticks: { color: '#64748b' }
                }
            }
        }
    });
}
