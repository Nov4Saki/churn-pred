let currentPage = 1;
let isFetching = false;
let hasMore = true;
let loadedCount = 0;
let sortDesc = true;

document.addEventListener('DOMContentLoaded', () => {
    // Initial fetch
    fetchCustomers(1, false);

    // Setup event listeners for filters (reset page and reload)
    document.getElementById('search-query').addEventListener('input', debounce(() => {
        resetAndFetch();
    }, 300));
    
    document.getElementById('filter-risk').addEventListener('change', resetAndFetch);
    document.getElementById('filter-subscription').addEventListener('change', resetAndFetch);
    
    // Toggle sort order
    document.getElementById('toggle-sort').addEventListener('click', () => {
        sortDesc = !sortDesc;
        const button = document.getElementById('toggle-sort');
        button.innerHTML = `<i data-lucide="arrow-up-down" class="w-4 h-4"></i> Sort by Risk (${sortDesc ? 'High to Low' : 'Low to High'})`;
        lucide.createIcons();
        resetAndFetch();
    });

    // Infinite Scroll event listener
    let lastScrollTime = 0;
    window.addEventListener('scroll', () => {
        const now = Date.now();
        if (now - lastScrollTime < 100) return; // throttle scroll calculations
        lastScrollTime = now;
        
        // If user scrolls within 150px of the bottom of the page
        if ((window.innerHeight + window.scrollY) >= document.body.offsetHeight - 150) {
            if (hasMore && !isFetching) {
                currentPage++;
                fetchCustomers(currentPage, true);
            }
        }
    });
});

function resetAndFetch() {
    currentPage = 1;
    loadedCount = 0;
    hasMore = true;
    fetchCustomers(1, false);
}

// Simple debounce helper to prevent hitting API on every keystroke
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

function fetchCustomers(page, isAppend = false) {
    if (isFetching) return;
    isFetching = true;

    const query = document.getElementById('search-query').value.trim();
    const risk = document.getElementById('filter-risk').value;
    const subscription = document.getElementById('filter-subscription').value;

    const tbody = document.getElementById('customers-table-body');
    const countEl = document.getElementById('results-count');

    if (!isAppend) {
        tbody.innerHTML = `
            <tr id="loading-row">
                <td colspan="6" class="px-6 py-12 text-center text-slate-500 font-semibold">
                    <div class="flex items-center justify-center gap-2">
                        <div class="animate-spin rounded-full h-5 w-5 border-2 border-indigo-600 border-t-transparent"></div>
                        Loading customers...
                    </div>
                </td>
            </tr>
        `;
    }

    const params = new URLSearchParams({
        page: page,
        limit: 20,
        search: query,
        risk: risk,
        subscription: subscription,
        sort_desc: sortDesc
    });

    fetch(`/api/customer-insights?${params.toString()}`)
        .then(r => r.json())
        .then(data => {
            if (data.error) {
                console.error(data.error);
                isFetching = false;
                return;
            }

            if (!isAppend) {
                tbody.innerHTML = '';
            } else {
                // Remove loading row if exists
                const loadingRow = document.getElementById('loading-row');
                if (loadingRow) loadingRow.remove();
            }

            const customers = data.customers || [];
            hasMore = data.has_more;
            loadedCount += customers.length;

            countEl.textContent = `Showing ${loadedCount} of ${data.total} customers (total sample: ${data.total_all})`;

            if (loadedCount === 0) {
                tbody.innerHTML = `
                    <tr>
                        <td colspan="6" class="px-6 py-12 text-center text-slate-500 font-semibold">
                            No customers match your filter query.
                        </td>
                    </tr>
                `;
                isFetching = false;
                return;
            }

            appendCustomersToTable(customers);
            isFetching = false;
        })
        .catch(err => {
            console.error("Error loading customer insights:", err);
            isFetching = false;
        });
}

function appendCustomersToTable(customers) {
    const tbody = document.getElementById('customers-table-body');
    
    const riskBadges = {
        high: 'bg-rose-100 text-rose-700',
        medium: 'bg-amber-100 text-amber-700',
        low: 'bg-emerald-100 text-emerald-700'
    };

    const riskBars = {
        high: 'bg-rose-500',
        medium: 'bg-amber-500',
        low: 'bg-emerald-500'
    };

    customers.forEach(c => {
        const probPercent = Math.round(c.churnProbability * 100);
        const row = document.createElement('tr');
        row.className = 'border-b border-slate-100 last:border-0 transition-colors hover:bg-indigo-50/60';
        row.innerHTML = `
            <td class="px-6 py-4">
                <p class="font-bold text-slate-900 text-base">${c.name}</p>
                <p class="text-xs text-slate-500 mt-0.5">${c.email}</p>
                <p class="text-[10px] text-slate-400 mt-0.5">ID: ${c.id}</p>
            </td>
            <td class="px-6 py-4">
                <span class="inline-flex rounded-full bg-slate-100 px-3 py-1 text-xs font-semibold text-slate-700 border border-slate-200">${c.subscription}</span>
            </td>
            <td class="px-6 py-4">
                <div class="flex items-center gap-3">
                    <div class="h-2 w-32 overflow-hidden rounded-full bg-slate-100 border border-slate-200">
                        <div class="h-full rounded-full ${riskBars[c.riskLevel]}" style="width: ${probPercent}%"></div>
                    </div>
                    <span class="text-sm font-bold tabular-nums text-slate-900">${probPercent}%</span>
                </div>
            </td>
            <td class="px-6 py-4">
                <span class="inline-flex rounded px-3 py-1 text-xs font-semibold capitalize ${riskBadges[c.riskLevel]}">${c.riskLevel}</span>
            </td>
            <td class="px-6 py-4 text-slate-500">${c.tenureMonths} months</td>
            <td class="px-6 py-4 font-bold text-slate-900 tabular-nums">$${c.monthlySpend.toFixed(2)}</td>
        `;
        tbody.appendChild(row);
    });
}

