/* ============================================================================
   RetailAI Dashboard Engine (v3.0) - PERFORMANCE OPTIMIZED
   Refactor: Reuse charts, Debounce inputs, GSAP lifecycle management
   ============================================================================ */

// --- Global State ---
let charts = { trend: null, error: null, pie: null, priceSim: null, promoSim: null };
const API_BASE = '';
let isUpdating = false;

// --- Chart Defaults ---
Chart.defaults.color = '#94a3b8';
Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.05)';
Chart.defaults.font.family = "'Outfit', sans-serif";
Chart.defaults.animation = { duration: 800, easing: 'easeInOutQuart' };

// --- Initialization ---
document.addEventListener('DOMContentLoaded', () => {
    initApp();
    setupEventListeners();
});

async function initApp() {
    try {
        const res = await fetch(`${API_BASE}/api/metadata`);
        const data = await res.json();
        
        // Populate Products
        const select = document.getElementById('product-select');
        select.innerHTML = ''; // Clear
        Object.entries(data.products).forEach(([id, name]) => {
            const opt = document.createElement('option');
            opt.value = id;
            opt.textContent = `${name} (${data.categories[id] || 'General'})`;
            select.appendChild(opt);
        });

        document.getElementById('model-badge').innerText = `Model: ${data.metrics.best_model} Active`;

        // Load Global Risks once
        loadGlobalStats();
        
        // Initial prediction
        runPrediction();

    } catch (err) {
        console.error("Initialization failed:", err);
        showStatus("Connection Error", false);
    }
}

// --- Event Listeners with Debounce ---
function setupEventListeners() {
    const configs = [
        { id: 'price-slider', label: 'price-value', suffix: '%' },
        { id: 'discount-slider', label: 'discount-value', suffix: '%' },
        { id: 'buffer-slider', label: 'buffer-value', suffix: '%' }
    ];

    // Debounce selections to prevent lag
    let timer;
    const handleChange = () => {
        clearTimeout(timer);
        timer = setTimeout(() => runPrediction(), 250);
    };

    configs.forEach(conf => {
        const slider = document.getElementById(conf.id);
        slider.addEventListener('input', (e) => {
            document.getElementById(conf.label).innerText = (e.target.value > 0 ? '+' : '') + e.target.value + conf.suffix;
            // Removed auto-refresh here so 'Run Forecast' button must be used
        });
    });

    // Auto-refresh when changing store or product
    document.getElementById('store-select').addEventListener('change', handleChange);
    document.getElementById('product-select').addEventListener('change', handleChange);
}

// --- Core Prediction Engine ---
async function runPrediction() {
    if (isUpdating) return;
    isUpdating = true;

    const storeId = document.getElementById('store-select').value;
    const productId = document.getElementById('product-select').value;
    const priceAdjustment = document.getElementById('price-slider').value;
    const discount = document.getElementById('discount-slider').value / 100;
    const safetyBuffer = document.getElementById('buffer-slider').value / 100;

    showStatus("Syncing AI...", false);

    try {
        const res = await fetch(`${API_BASE}/api/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                store_id: storeId, product_id: productId,
                price_pct_change: priceAdjustment,
                discount: discount,
                safety_buffer: safetyBuffer
            })
        });
        
        const data = await res.json();
        if (data.error) throw new Error(data.error);

        updateKPIs(data);
        updateTrendCharts(storeId, productId, priceAdjustment, discount);
        loadGlobalStats(storeId, productId, safetyBuffer);
        renderFactors(data.top_features);
        
        document.getElementById('product-display-name').innerText = data.product_name;
        showStatus("Forecast ", true);

    } catch (err) {
        showStatus(`Error: ${err.message}`, false);
    } finally {
        isUpdating = false;
    }
}

// --- Chart Update Logic (Performance Focused) ---
function updateTrendCharts(storeId, productId, priceAdjustment = 0, discount = 0) {
    fetch(`${API_BASE}/api/trend-data?store_id=${storeId}&product_id=${productId}&price_pct_change=${priceAdjustment}&discount=${discount}`)
        .then(res => res.json())
        .then(data => {
            // 1. Trend Chart
            const trendCtx = document.getElementById('trendChart').getContext('2d');
            if (charts.trend) {
                charts.trend.data.labels = data.dates;
                charts.trend.data.datasets[0].data = data.actual;
                charts.trend.data.datasets[1].data = data.predicted;
                charts.trend.update('none'); // Update without heavy animation if already exists
            } else {
                charts.trend = new Chart(trendCtx, {
                    type: 'line',
                    data: {
                        labels: data.dates,
                        datasets: [
                            { label: 'Actual', data: data.actual, borderColor: '#10b981', tension: 0.4, pointRadius: 0 },
                            { label: 'Predicted', data: data.predicted, borderColor: '#6366f1', borderDash: [5,5], tension: 0.4, pointRadius: 0 }
                        ]
                    },
                    options: getChartOptions(true, true) // grid + legend
                });
            }

            // 2. Error Chart — proper histogram with labels
            const errorCtx = document.getElementById('errorChart').getContext('2d');
            const errorData = processErrorBins(data.errors);
            if (charts.error) {
                charts.error.destroy();
            }
            charts.error = new Chart(errorCtx, {
                type: 'bar',
                data: {
                    labels: errorData.labels,
                    datasets: [{
                        label: 'Frequency',
                        data: errorData.counts,
                        backgroundColor: errorData.colors,
                        borderRadius: 4,
                        borderSkipped: false
                    }]
                },
                options: getChartOptions(true, false, 'Error (Units)', 'Frequency (Number of Days)')
            });
        });
}

function processErrorBins(errors) {
    const binCount = 10;
    const result = { labels: [], counts: new Array(binCount).fill(0), colors: [] };
    if (!errors || errors.length === 0) return result;
    
    const sorted = [...errors].sort((a, b) => a - b);
    const min = sorted[0];
    const max = sorted[sorted.length - 1];
    const range = (max - min) || 1;
    const step = range / binCount;
    
    // Create bin labels with the center value of each bin
    const binCenters = [];
    for (let i = 0; i < binCount; i++) {
        const center = min + step * (i + 0.5);
        result.labels.push(center.toFixed(0));
        binCenters.push(center);
    }
    
    // Fill bins
    errors.forEach(e => {
        let idx = Math.floor((e - min) / step);
        idx = Math.min(idx, binCount - 1);
        result.counts[idx]++;
    });
    
    // Value-based coloring: distance from zero determines color
    const maxAbsCenter = Math.max(...binCenters.map(c => Math.abs(c))) || 1;
    result.colors = binCenters.map(center => {
        const distFromZero = Math.abs(center) / maxAbsCenter;
        if (distFromZero < 0.3) return '#10b981'; // green — close to zero (accurate)
        if (distFromZero < 0.6) return '#f59e0b'; // yellow — moderate error
        return '#ef4444';                           // red — large error
    });
    
    return result;
}

function loadGlobalStats(storeId = 1, productId = 1, safetyBuffer = 0.15) {
    fetch(`${API_BASE}/api/risk-summary?store_id=${storeId}&product_id=${productId}&safety_buffer=${safetyBuffer}`)
        .then(res => res.json())
        .then(data => {
            const ctx = document.getElementById('inventoryPieChart').getContext('2d');
            
            const newData = [
                data.stockout_risk.LOW || 0, 
                data.stockout_risk.MEDIUM || 0, 
                data.stockout_risk.HIGH || 0
            ];
            
            const dynamicLabels = [
                `Optimal (${newData[0]}%)`, 
                `Warning (${newData[1]}%)`, 
                `Critical (${newData[2]}%)`
            ];
            
            if (charts.pie) {
                charts.pie.data.labels = dynamicLabels;
                charts.pie.data.datasets[0].data = newData;
                charts.pie.update();
            } else {
                charts.pie = new Chart(ctx, {
                    type: 'doughnut',
                    data: {
                        labels: dynamicLabels,
                        datasets: [{
                            data: newData,
                            backgroundColor: ['#10b981', '#f59e0b', '#ef4444'],
                            hoverOffset: 15,
                            borderWidth: 0
                        }]
                    },
                    options: {
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                            legend: {
                                display: true,
                                position: 'bottom',
                                labels: { color: '#94a3b8', padding: 20, font: { size: 11 } }
                            },
                            tooltip: {
                                callbacks: {
                                    label: function(context) {
                                        return ' ' + context.label + ': ' + context.parsed + '%';
                                    }
                                }
                            }
                        },
                        cutout: '75%'
                    }
                });
            }
        });
}

// --- What-If Analysis ---
async function runWhatIf() {
    const storeId = document.getElementById('store-select').value;
    const productId = document.getElementById('product-select').value;
    document.getElementById('sim-grid').style.display = 'grid';
    
    const res = await fetch(`${API_BASE}/api/what-if`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ store_id: storeId, product_id: productId })
    });
    const data = await res.json();

    // Elasticity Chart
    const ctx = document.getElementById('priceSimChart').getContext('2d');
    if (charts.priceSim) charts.priceSim.destroy();
    charts.priceSim = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.price_analysis.map(p => p.change_pct + '%'),
            datasets: [{
                label: 'Demand',
                data: data.price_analysis.map(p => p.demand),
                backgroundColor: data.price_analysis.map(p => 
                    p.change_pct < 0 ? '#10b981' : p.change_pct === 0 ? '#6366f1' : '#ef4444'
                ),
                borderRadius: 4
            }]
        },
        options: getChartOptions()
    });

    // Promotion Impact Chart
    const ctx2 = document.getElementById('promoSimChart').getContext('2d');
    if (charts.promoSim) charts.promoSim.destroy();
    charts.promoSim = new Chart(ctx2, {
        type: 'bar',
        data: {
            labels: data.discount_analysis.map(d => d.discount_pct + '%'),
            datasets: [{
                label: 'Demand',
                data: data.discount_analysis.map(d => d.demand),
                backgroundColor: data.discount_analysis.map((_, i) => {
                    const colors = ['#6366f1', '#818cf8', '#a78bfa', '#c4b5fd', '#ddd6fe'];
                    return colors[i % colors.length];
                }),
                borderRadius: 4
            }]
        },
        options: getChartOptions()
    });

    gsap.from("#sim-grid", { opacity: 0, y: 20, duration: 0.5 });
}

// --- UI & Animations ---
function updateKPIs(data) {
    animateKPI('kpi-demand-val', data.predicted_demand);
    animateKPI('kpi-stock-val', data.recommended_stock);
    animateKPI('kpi-safety-val', data.safety_stock);
    
    const riskVal = document.getElementById('kpi-risk-val');
    riskVal.innerText = data.stockout_risk;
    riskVal.className = `kpi-val risk-${data.stockout_risk.toLowerCase()}`;
    
    if (data.confidence) {
        document.getElementById('kpi-risk-detail').innerText = `Confidence: ${data.confidence}%`;
    }
}

function animateKPI(id, target) {
    const el = document.getElementById(id);
    const start = parseInt(el.innerText.replace(/,/g, '')) || 0;
    gsap.killTweensOf(el); // Kill previous
    gsap.to({ val: start }, {
        val: target,
        duration: 1.2,
        ease: "power2.out",
        onUpdate: function() {
            el.innerText = Math.round(this.targets()[0].val).toLocaleString();
        }
    });
}

function renderFactors(factors) {
    const list = document.getElementById('factors-list');
    list.innerHTML = '';
    if (!factors || factors.length === 0) {
        list.innerHTML = '<p style="color:#64748b; text-align:center; padding:20px;">No AI insights available</p>';
        return;
    }
    
    // Comprehensive icon + label map for all XGBoost features
    const featureConfig = {
        'price': { icon: 'tag', label: 'Product Price' },
        'discount': { icon: 'percent', label: 'Discount Rate' },
        'promotion': { icon: 'megaphone', label: 'Promotion Active' },
        'is_holiday': { icon: 'calendar', label: 'Holiday Effect' },
        'is_weekend': { icon: 'calendar-days', label: 'Weekend Effect' },
        'weekend_or_holiday': { icon: 'calendar-check', label: 'Weekend/Holiday' },
        'store_id': { icon: 'store', label: 'Store Location' },
        'product_id': { icon: 'box', label: 'Product ID' },
        'category_encoded': { icon: 'layers', label: 'Category' },
        'product_encoded': { icon: 'package', label: 'Product Type' },
        'day': { icon: 'calendar', label: 'Day of Month' },
        'month': { icon: 'calendar', label: 'Month' },
        'year': { icon: 'clock', label: 'Year' },
        'day_of_week': { icon: 'calendar-days', label: 'Day of Week' },
        'week_of_year': { icon: 'calendar-range', label: 'Week of Year' },
        'quarter': { icon: 'calendar-clock', label: 'Quarter' },
        'is_month_start': { icon: 'calendar', label: 'Month Start' },
        'is_month_end': { icon: 'calendar', label: 'Month End' },
        'season': { icon: 'sun', label: 'Season' },
        'day_of_year': { icon: 'calendar', label: 'Day of Year' },
        'sales_lag_1': { icon: 'history', label: 'Yesterday Sales' },
        'sales_lag_7': { icon: 'history', label: 'Last Week Sales' },
        'sales_lag_14': { icon: 'history', label: '2-Week Lag' },
        'sales_lag_30': { icon: 'history', label: 'Monthly Lag' },
        'rolling_mean_7': { icon: 'trending-up', label: '7-Day Avg Sales' },
        'rolling_mean_14': { icon: 'trending-up', label: '14-Day Avg Sales' },
        'rolling_mean_30': { icon: 'trending-up', label: '30-Day Avg Sales' },
        'rolling_std_7': { icon: 'activity', label: '7-Day Volatility' },
        'rolling_std_14': { icon: 'activity', label: '14-Day Volatility' },
        'rolling_std_30': { icon: 'activity', label: '30-Day Volatility' },
        'rolling_min_7': { icon: 'arrow-down', label: '7-Day Min Sales' },
        'rolling_max_7': { icon: 'arrow-up', label: '7-Day Max Sales' },
        'price_ratio': { icon: 'scale', label: 'Price Ratio' },
        'effective_price': { icon: 'badge-dollar-sign', label: 'Effective Price' },
        'price_discount_interaction': { icon: 'git-merge', label: 'Price x Discount' },
        'demand_volatility': { icon: 'zap', label: 'Demand Volatility' },
        'sales_momentum': { icon: 'rocket', label: 'Sales Momentum' },
        'days_since_promo': { icon: 'timer', label: 'Days Since Promo' }
    };

    factors.forEach(f => {
        const config = featureConfig[f.name] || { icon: 'cpu', label: f.name.replace(/_/g, ' ') };
        const pct = (f.importance * 100).toFixed(1);
        const barWidth = Math.round(f.importance * 100);
        
        const div = document.createElement('div');
        div.className = 'factor-pill';
        div.innerHTML = `
            <div class="factor-icon"><i data-lucide="${config.icon}"></i></div>
            <div class="factor-info" style="flex:1">
                <h4>${config.label}</h4>
                <div class="factor-bar-bg">
                    <div class="factor-bar-fill" style="width:${barWidth}%"></div>
                </div>
                <p>Weight: ${pct}%</p>
            </div>
        `;
        list.appendChild(div);
    });
    lucide.createIcons();
    gsap.from(".factor-pill", { scale: 0.9, y: 10, stagger: 0.06, duration: 0.3 });
}

function getChartOptions(grid = true, showLegend = false, xLabel = '', yLabel = '') {
    const opts = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { 
            legend: { 
                display: showLegend,
                labels: { color: '#94a3b8', padding: 16, font: { size: 11, family: "'Outfit', sans-serif" } }
            }
        },
        scales: {
            x: { grid: { display: false }, ticks: { font: { size: 10 } } },
            y: { grid: { display: grid, color: 'rgba(255,255,255,0.03)' }, ticks: { font: { size: 10 } } }
        }
    };
    if (xLabel) {
        opts.scales.x.title = { display: true, text: xLabel, color: '#94a3b8', font: { size: 10, family: "'Outfit', sans-serif" } };
    }
    if (yLabel) {
        opts.scales.y.title = { display: true, text: yLabel, color: '#94a3b8', font: { size: 10, family: "'Outfit', sans-serif" } };
    }
    return opts;
}

function showStatus(msg, ok) {
    const el = document.getElementById('status-text');
    el.innerText = msg;
    el.style.color = ok ? '#10b981' : '#ef4444';
}
