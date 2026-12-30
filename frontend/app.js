/* ═══════════════════════════════════════════
   TrustRAG-CDSS — Dashboard Controller
   ═══════════════════════════════════════════ */

document.addEventListener('DOMContentLoaded', () => {

    /* ── Element References ── */
    const form           = document.getElementById('patient-form');
    const analyzeBtn     = document.getElementById('analyze-btn');
    const emptyState     = document.getElementById('empty-state');
    const loadingPipeline= document.getElementById('loading-pipeline');
    const dashboardContent = document.getElementById('dashboard-content');
    const sidebar        = document.getElementById('sidebar');
    const sidebarToggle  = document.getElementById('sidebar-toggle');

    const modalOverlay   = document.getElementById('evidence-modal');
    const modalCloseBtn  = document.getElementById('modal-close-btn');

    /* ── Global State ── */
    let currentEvidence = [];
    let currentPatientData = null;
    let chatHistory = [];
    let reliabilityChartInstance = null;
    let branchChartInstance = null;
    let attributionChartInstance = null;

    const visitsContainer = document.getElementById('visits-container');
    const addVisitBtn = document.getElementById('add-visit-btn');
    if (addVisitBtn) {
        addVisitBtn.addEventListener('click', () => addVisitRow());
    }

    /* ── Sidebar Toggle ── */
    sidebarToggle.addEventListener('click', () => {
        sidebar.classList.toggle('collapsed');
    });

    /* ── Tab Switching ── */
    document.querySelectorAll('.ctab').forEach(tab => {
        tab.addEventListener('click', () => {
            const parent = tab.closest('.glass-card');
            parent.querySelectorAll('.ctab').forEach(t => t.classList.remove('active'));
            parent.querySelectorAll('.tab-pane').forEach(p => p.classList.add('hidden'));
            tab.classList.add('active');
            document.getElementById(tab.dataset.target).classList.remove('hidden');
        });
    });

    /* ── Modal ── */
    modalCloseBtn.addEventListener('click', () => modalOverlay.classList.remove('open'));
    modalOverlay.addEventListener('click', (e) => {
        if (e.target === modalOverlay) modalOverlay.classList.remove('open');
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && modalOverlay.classList.contains('open')) {
            modalOverlay.classList.remove('open');
        }
    });

    /* ── Non-blocking Error Banner ── */
    function showErrorBanner(message) {
        let banner = document.getElementById('error-banner');
        if (!banner) {
            banner = document.createElement('div');
            banner.id = 'error-banner';
            banner.setAttribute('role', 'alert');
            banner.style.cssText = 'margin: 0 0 16px 0; padding: 12px 16px; border-radius: 10px; background: rgba(239,68,68,0.15); border: 1px solid rgba(239,68,68,0.45); color: #fecaca; display: flex; justify-content: space-between; align-items: center; gap: 12px; font-size: 0.9rem;';
            const scrollArea = document.querySelector('.main-scroll');
            if (scrollArea) scrollArea.prepend(banner);
        }
        banner.innerHTML = `<span><i class="fa-solid fa-circle-exclamation"></i> <strong>Analysis Failed:</strong> ${escapeHtml(message)}</span><button type="button" style="background:none;border:none;color:inherit;cursor:pointer;font-size:1.1rem;" aria-label="Dismiss">&times;</button>`;
        banner.querySelector('button').addEventListener('click', () => banner.remove());
    }

    function clearErrorBanner() {
        const banner = document.getElementById('error-banner');
        if (banner) banner.remove();
    }

    /* ── Form Submit ── */
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        clearErrorBanner();

        const payload = buildPayload();

        // Swap button state
        analyzeBtn.querySelector('.btn-content').classList.add('hidden');
        analyzeBtn.querySelector('.btn-loader').classList.remove('hidden');
        analyzeBtn.disabled = true;

        // Show pipeline, hide other states
        emptyState.classList.add('hidden');
        dashboardContent.classList.add('hidden');
        loadingPipeline.classList.remove('hidden');
        resetPipeline();

        // Progress pipeline animation concurrently while request is in flight
        activateStep('retrieve');
        const timers = [
            setTimeout(() => { completeStep('retrieve'); activateStep('rank'); }, 350),
            setTimeout(() => { completeStep('rank'); activateStep('generate'); }, 800),
            setTimeout(() => { completeStep('generate'); activateStep('verify'); }, 1400),
        ];

        try {
            const response = await fetch('/api/diagnose', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || 'Server error');

            currentEvidence = data.evidence || [];
            currentPatientData = payload;
            chatHistory = [];
            resetChatHistoryUI();

            timers.forEach(clearTimeout);
            pipeSteps.forEach(step => completeStep(step));
            await delay(150);

            // Render results
            loadingPipeline.classList.add('hidden');
            dashboardContent.classList.remove('hidden');
            renderResults(data);

        } catch (err) {
            timers.forEach(clearTimeout);
            loadingPipeline.classList.add('hidden');
            emptyState.classList.remove('hidden');
            showErrorBanner(err.message || 'Unable to reach clinical API.');
        } finally {
            analyzeBtn.querySelector('.btn-content').classList.remove('hidden');
            analyzeBtn.querySelector('.btn-loader').classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    });

    /* ═══════════════════════ Helpers ═══════════════════════ */

    function buildPayload() {
        const visits = collectVisits();
        const payload = {
            age:      intVal('age'),
            gender:   document.getElementById('gender').value || null,
            symptoms: csvVal('symptoms'),
            history:  csvVal('history'),
            medications: csvVal('medications'),
            allergies: csvVal('allergies'),
            vitals: {
                systolic_bp:  intVal('sys_bp'),
                diastolic_bp: intVal('dia_bp'),
                heart_rate:   intVal('hr'),
                resp_rate:    intVal('rr'),
                spo2:         intVal('spo2'),
                lvef:         intVal('lvef'),
                map:          floatVal('map_bp')
            },
            labs: {
                fasting_glucose: floatVal('fbg'),
                hba1c:           floatVal('hba1c'),
                egfr:            floatVal('egfr'),
                nt_probnp:       floatVal('ntprobnp'),
                creatinine:      floatVal('creatinine'),
                potassium:       floatVal('potassium'),
                lactate:         floatVal('lactate')
            }
        };
        if (visits.length > 0) {
            payload.visits = visits;
        }
        return payload;
    }

    function addVisitRow(v = {}) {
        if (!visitsContainer) return;
        const safeNum = (val) => (val !== undefined && val !== null && val !== '' && Number.isFinite(Number(val))) ? String(Number(val)) : '';
        const row = document.createElement('div');
        row.className = 'visit-row';
        row.innerHTML = `
            <input type="number" class="v-hour" placeholder="Hr" min="0" max="47" value="${safeNum(v.hour)}">
            <input type="number" step="0.1" class="v-map" placeholder="MAP" value="${safeNum(v.map)}">
            <input type="number" step="0.1" class="v-hr" placeholder="HR" value="${safeNum(v.hr)}">
            <input type="number" step="0.1" class="v-lac" placeholder="Lac" value="${safeNum(v.lactate)}">
            <input type="number" step="0.1" class="v-cr" placeholder="Cr" value="${safeNum(v.creatinine)}">
            <input type="number" step="0.1" class="v-k" placeholder="K+" value="${safeNum(v.potassium)}">
            <button type="button" class="v-del" title="Remove">&times;</button>
        `;
        row.querySelector('.v-del').addEventListener('click', () => row.remove());
        visitsContainer.appendChild(row);
    }
    window.__addVisitRow = addVisitRow;
    window.__clearVisits = () => { if (visitsContainer) visitsContainer.innerHTML = ''; };

    function collectVisits() {
        if (!visitsContainer) return [];
        const rows = [];
        visitsContainer.querySelectorAll('.visit-row').forEach(r => {
            const num = cls => {
                const val = parseFloat(r.querySelector('.' + cls).value);
                return isNaN(val) ? null : val;
            };
            const hrVal = num('v-hour');
            if (hrVal === null) return;
            const entry = { hour: Math.max(0, Math.min(47, Math.round(hrVal))) };
            const map = num('v-map'), hr = num('v-hr'), lac = num('v-lac'), cr = num('v-cr'), k = num('v-k');
            if (map !== null) entry.map = map;
            if (hr !== null) entry.hr = hr;
            if (lac !== null) entry.lactate = lac;
            if (cr !== null) entry.creatinine = cr;
            if (k !== null) entry.potassium = k;
            rows.push(entry);
        });
        return rows;
    }

    function intVal(id)   { const v = parseInt(document.getElementById(id).value); return isNaN(v) ? null : v; }
    function floatVal(id) { const v = parseFloat(document.getElementById(id).value); return isNaN(v) ? null : v; }
    function csvVal(id)   { return document.getElementById(id).value.split(',').map(s => s.trim()).filter(Boolean); }

    function delay(ms) { return new Promise(r => setTimeout(r, ms)); }

    /* ── Pipeline animation ── */
    const pipeSteps = ['retrieve', 'rank', 'generate', 'verify'];

    function resetPipeline() {
        pipeSteps.forEach(s => {
            const el = document.getElementById('step-' + s);
            el.className = 'pipe-step';
        });
        document.querySelectorAll('.pipe-connector-fill').forEach(f => f.style.width = '0%');
    }

    function activateStep(id) {
        document.getElementById('step-' + id).classList.add('active');
    }

    function completeStep(id) {
        const el = document.getElementById('step-' + id);
        el.classList.remove('active');
        el.classList.add('done');
        // Fill the connector after this step
        const idx = pipeSteps.indexOf(id);
        const connectors = document.querySelectorAll('.pipe-connector-fill');
        if (idx < connectors.length) connectors[idx].style.width = '100%';
    }

    /* ═══════════════════════ Render Results ═══════════════════════ */

    function renderResults(data) {
        // ─ Mode badge ─
        const modeBadge = document.getElementById('mode-badge');
        const modeDot   = modeBadge.querySelector('.mode-dot');
        if (data.is_offline_mode) {
            modeDot.className = 'mode-dot offline';
            modeBadge.querySelector('span').textContent = 'Offline Mode';
        } else {
            modeDot.className = 'mode-dot online';
            modeBadge.querySelector('span').textContent = 'Gemini API Active';
        }

        document.getElementById('system-status').textContent =
            data.is_offline_mode ? 'Offline Rules Engine' : 'LLM Online';

        // ─ KPIs ─
        const confPct = Math.round(data.confidence_score * 100);
        const groundPct = Math.round(data.verification.grounding_rate * 100);
        animateCounter('kpi-confidence', confPct, '%');
        animateCounter('kpi-grounding',  groundPct, '%');
        document.getElementById('kpi-evidence').textContent = data.evidence.length;
        document.getElementById('kpi-hallucinations').textContent = data.verification.metrics.unsupported;

        const halluIcon = document.getElementById('kpi-hallu-icon');
        if (data.verification.metrics.unsupported === 0) {
            halluIcon.classList.add('safe');
            halluIcon.innerHTML = '<i class="fa-solid fa-circle-check"></i>';
        } else {
            halluIcon.classList.remove('safe');
            halluIcon.innerHTML = '<i class="fa-solid fa-triangle-exclamation"></i>';
        }

        // ─ Report ─
        let reportHTML = data.report || '';
        // Convert [DOC-XXX] to interactive badges
        reportHTML = reportHTML.replace(/\[(DOC-\d+)\]/g, (_, docId) => {
            return `<a href="#" class="citation-link" data-doc="${docId}">${docId}</a>`;
        });
        document.getElementById('report-view').innerHTML = renderSafeMarkdown(reportHTML);
        document.getElementById('raw-report-text').textContent = data.report || '';

        // Attach citation clicks
        document.querySelectorAll('.citation-link').forEach(link => {
            link.addEventListener('click', e => {
                e.preventDefault();
                openModal(e.currentTarget.dataset.doc);
            });
        });

        // ─ Evidence List ─
        const evContainer = document.getElementById('evidence-list');
        evContainer.innerHTML = '';
        (data.evidence || []).forEach(doc => {
            const div = document.createElement('div');
            div.className = 'ev-item';
            div.innerHTML = `
                <div class="ev-top">
                    <span class="ev-id">${escapeHtml(doc.id)}</span>
                    <span class="ev-score">${((doc.reliability_score || 0) * 100).toFixed(0)}%</span>
                </div>
                <div class="ev-title">${escapeHtml(doc.title)}</div>
                <div class="ev-meta">
                    <span class="ev-tag">${escapeHtml(doc.source)}</span>
                    <span class="ev-tag">${escapeHtml(doc.publication_year)}</span>
                </div>
            `;
            div.addEventListener('click', () => openModal(doc.id));
            evContainer.appendChild(div);
        });

        // ─ Claims ─
        const clContainer = document.getElementById('claims-list');
        clContainer.innerHTML = '';
        ((data.verification && data.verification.claims) || []).forEach(claim => {
            let cls = 'grounded';
            let icon = 'fa-circle-check';
            if (claim.status === 'Partially Grounded') { cls = 'partial'; icon = 'fa-triangle-exclamation'; }
            if (claim.status === 'Unsupported')         { cls = 'unsupported'; icon = 'fa-circle-xmark'; }

            let sourceHtml = '';
            if (claim.source_sentence) {
                sourceHtml = `<div class="claim-source" style="font-size: 0.85em; margin-top: 6px; padding-left: 8px; border-left: 2px solid var(--border); color: var(--text-2);"><strong>Source Evidence:</strong> <em>${escapeHtml(claim.source_sentence)}</em></div>`;
            }

            const div = document.createElement('div');
            div.className = 'claim-item ' + cls;
            div.innerHTML = `
                <div class="claim-sentence">${escapeHtml(claim.sentence)}</div>
                ${sourceHtml}
                <div class="claim-verdict">
                    <i class="fa-solid ${icon}"></i>
                    ${escapeHtml(claim.status)}
                </div>
            `;
            clContainer.appendChild(div);
        });

        // ─ Render Chart ─
        renderChart(data.evidence);

        // ─ Render TriC-MedNet Neural Panel ─
        if (data.tricmednet) {
            renderTriCMedNet(data.tricmednet);
        }
    }

    function renderTriCMedNet(tm) {
        const panel = document.getElementById('tricmednet-panel');
        if (!panel) return;
        panel.classList.remove('hidden');

        document.getElementById('tric-risk').textContent = (tm.mortality_risk * 100).toFixed(1) + '%';
        document.getElementById('tric-uncertainty').textContent = tm.epistemic_uncertainty.toFixed(3);
        document.getElementById('tric-threshold').textContent = tm.conformal_threshold.toFixed(3);
        document.getElementById('tric-kappa').textContent = tm.conflict_score.toFixed(3);
        document.getElementById('tric-missingness').textContent = (tm.missingness_rate * 100).toFixed(1) + '%';

        const actionInfo = tm.policy_action || { action: 'predict', detail: 'confident_evidence_grounded' };
        const badge = document.getElementById('tric-action-badge');
        const actName = String(actionInfo.action || 'predict').toLowerCase();
        badge.className = 'action-badge ' + actName;
        badge.textContent = actName.replace('_', ' ').toUpperCase();
        document.getElementById('tric-action-detail').textContent = actionInfo.detail || '--';

        // Branch reliability chart
        const bCanvas = document.getElementById('branch-reliability-chart');
        if (bCanvas) {
            if (branchChartInstance) branchChartInstance.destroy();
            const rel = tm.branch_reliability || {};
            branchChartInstance = new Chart(bCanvas.getContext('2d'), {
                type: 'bar',
                data: {
                    labels: ['Temporal (MG-SSM)', 'Evidence (PCER)', 'Completeness'],
                    datasets: [{
                        label: 'Branch Reliability (rho)',
                        data: [
                            Math.round((rel.temporal || 0) * 100),
                            Math.round((rel.evidence || 0) * 100),
                            Math.round((rel.completeness || 0) * 100)
                        ],
                        backgroundColor: ['rgba(37, 99, 235, 0.75)', 'rgba(16, 185, 129, 0.75)', 'rgba(99, 102, 241, 0.75)'],
                        borderRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { display: false } },
                    scales: { y: { min: 0, max: 100 } }
                }
            });
        }

        // Doubt attribution chart
        const aCanvas = document.getElementById('doubt-attribution-chart');
        if (aCanvas) {
            if (attributionChartInstance) attributionChartInstance.destroy();
            const sh = tm.attribution_shares || {};
            attributionChartInstance = new Chart(aCanvas.getContext('2d'), {
                type: 'doughnut',
                data: {
                    labels: ['Missing', 'Stale', 'Conflict', 'Retrieval', 'Inherent'],
                    datasets: [{
                        data: [
                            Math.round((sh.missing || 0) * 100),
                            Math.round((sh.stale || 0) * 100),
                            Math.round((sh.conflict || 0) * 100),
                            Math.round((sh.retrieval || 0) * 100),
                            Math.round((sh.inherent || 0) * 100)
                        ],
                        backgroundColor: ['#f59e0b', '#06b6d4', '#ef4444', '#6366f1', '#64748b']
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: { legend: { position: 'right', labels: { boxWidth: 10, font: { size: 11 } } } }
                }
            });
        }

        // VoI recommended next tests
        const voiList = document.getElementById('voi-tests-list');
        if (voiList) {
            voiList.innerHTML = '';
            const tests = tm.voi_top_tests || [];
            if (tests.length === 0) {
                voiList.innerHTML = '<div class="safety-item pass">All critical ICU features recently observed.</div>';
            } else {
                tests.forEach((t, idx) => {
                    const div = document.createElement('div');
                    div.className = 'voi-item';
                    div.innerHTML = `<span class="voi-rank">#${idx + 1} ${escapeHtml(t.feature)}</span><span class="voi-gain">&Delta;u: ${t.predicted_delta_u.toFixed(4)}</span>`;
                    voiList.appendChild(div);
                });
            }
        }

        // Pharmacovigilance safety alerts
        const safetyList = document.getElementById('safety-alerts-list');
        if (safetyList) {
            safetyList.innerHTML = '';
            const audit = tm.safety_audit || { safe: true, alerts: [] };
            if (audit.safe || !audit.alerts || audit.alerts.length === 0) {
                safetyList.innerHTML = '<div class="safety-item pass"><i class="fa-solid fa-shield-check"></i> PASS: No DDI, allergy, or renal/electrolyte contraindications detected.</div>';
            } else {
                audit.alerts.forEach(al => {
                    const sev = String(al.severity || 'Moderate').toLowerCase();
                    const div = document.createElement('div');
                    div.className = 'safety-item ' + sev;
                    div.innerHTML = `<strong>[${escapeHtml(al.severity)}] ${escapeHtml(al.drugs)}</strong><div>${escapeHtml(al.message)}</div>`;
                    safetyList.appendChild(div);
                });
            }
        }
    }

    /* ── Animated counter ── */
    function animateCounter(id, target, suffix) {
        const el = document.getElementById(id);
        let current = 0;
        const step = Math.max(1, Math.floor(target / 30));
        const timer = setInterval(() => {
            current += step;
            if (current >= target) { current = target; clearInterval(timer); }
            el.textContent = current + (suffix || '');
        }, 25);
    }

    /* ── Modal ── */
    function openModal(docId) {
        const doc = currentEvidence.find(d => d.id === docId);
        if (!doc) return;

        document.getElementById('modal-title').textContent = doc.title || doc.id;
        document.getElementById('modal-source').textContent = doc.source || 'Guideline';
        document.getElementById('modal-year').textContent = doc.publication_year || '';
        document.getElementById('modal-score').textContent = (doc.reliability_score * 100).toFixed(0) + '%';
        document.getElementById('modal-text').textContent = doc.content;

        const bd = doc.reliability_breakdown || {};
        animateBar('bar-sim',  'val-sim',  bd.similarity || 0);
        animateBar('bar-cred', 'val-cred', bd.credibility || 0);
        animateBar('bar-rec',  'val-rec',  bd.recency || 0);
        animateBar('bar-rel',  'val-rel',  bd.clinical_relevance || 0);

        modalOverlay.classList.add('open');
    }

    function animateBar(barId, valId, value) {
        const pct = Math.round(value * 100);
        document.getElementById(barId).style.width = pct + '%';
        document.getElementById(valId).textContent = pct + '%';
    }

    /* ── Escape & Sanitize HTML ── */
    function escapeHtml(str) {
        const div = document.createElement('div');
        div.textContent = str === null || str === undefined ? '' : String(str);
        return div.innerHTML;
    }

    function sanitizeHtml(rawHtml) {
        const doc = new DOMParser().parseFromString(rawHtml || '', 'text/html');
        const blockedTags = new Set(['SCRIPT', 'IFRAME', 'OBJECT', 'EMBED', 'FORM', 'STYLE', 'LINK', 'META', 'BASE', 'SVG', 'MATH']);
        const walk = (node) => {
            Array.from(node.children).forEach(el => {
                if (blockedTags.has(el.tagName)) {
                    el.remove();
                    return;
                }
                Array.from(el.attributes).forEach(attr => {
                    const name = attr.name.toLowerCase();
                    const val = attr.value.trim().toLowerCase();
                    if (name.startsWith('on') || name === 'style') {
                        el.removeAttribute(attr.name);
                    } else if ((name === 'href' || name === 'src' || name === 'action') &&
                               (val.startsWith('javascript:') || val.startsWith('vbscript:') || val.startsWith('data:'))) {
                        el.removeAttribute(attr.name);
                    }
                });
                walk(el);
            });
        };
        walk(doc.body);
        return doc.body.innerHTML;
    }

    function renderSafeMarkdown(mdText) {
        const parsed = typeof marked !== 'undefined' ? marked.parse(String(mdText || '')) : escapeHtml(mdText);
        return sanitizeHtml(parsed);
    }

    /* ── Interactive Reliability Chart ── */
    function renderChart(evidenceData) {
        const canvas = document.getElementById('reliability-chart');
        if (!canvas) return;
        
        const ctx = canvas.getContext('2d');
        if (reliabilityChartInstance) {
            reliabilityChartInstance.destroy();
        }

        const docs = evidenceData.slice(0, 5);
        const labels = docs.map(d => d.id);
        
        const similarities = docs.map(d => (d.reliability_breakdown.similarity * 100).toFixed(0));
        const authorities = docs.map(d => (d.reliability_breakdown.credibility * 100).toFixed(0));
        const recencies = docs.map(d => (d.reliability_breakdown.recency * 100).toFixed(0));
        const relevances = docs.map(d => (d.reliability_breakdown.clinical_relevance * 100).toFixed(0));
        const overallScores = docs.map(d => (d.reliability_score * 100).toFixed(0));

        reliabilityChartInstance = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Overall Reliability',
                        data: overallScores,
                        backgroundColor: 'rgba(99, 102, 241, 0.75)',
                        borderColor: 'rgb(99, 102, 241)',
                        borderWidth: 1.5,
                        borderRadius: 4,
                        barPercentage: 0.8
                    },
                    {
                        label: 'Semantic Similarity',
                        data: similarities,
                        backgroundColor: 'rgba(59, 130, 246, 0.4)',
                        borderColor: 'rgb(59, 130, 246)',
                        borderWidth: 1,
                        borderRadius: 3
                    },
                    {
                        label: 'Source Credibility',
                        data: authorities,
                        backgroundColor: 'rgba(163, 163, 255, 0.4)',
                        borderColor: 'rgb(163, 163, 255)',
                        borderWidth: 1,
                        borderRadius: 3
                    },
                    {
                        label: 'Recency Score',
                        data: recencies,
                        backgroundColor: 'rgba(34, 211, 238, 0.4)',
                        borderColor: 'rgb(34, 211, 238)',
                        borderWidth: 1,
                        borderRadius: 3
                    },
                    {
                        label: 'Clinical Relevance',
                        data: relevances,
                        backgroundColor: 'rgba(16, 185, 129, 0.4)',
                        borderColor: 'rgb(16, 185, 129)',
                        borderWidth: 1,
                        borderRadius: 3
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: {
                            color: '#94a3b8',
                            font: { family: 'Inter', size: 10, weight: '500' },
                            boxWidth: 10,
                            padding: 10
                        }
                    },
                    tooltip: {
                        backgroundColor: '#162040',
                        titleColor: '#ffffff',
                        bodyColor: '#94a3b8',
                        borderColor: 'rgba(100, 140, 255, 0.15)',
                        borderWidth: 1,
                        padding: 12,
                        callbacks: {
                            afterBody: function(context) {
                                const docIdx = context[0].dataIndex;
                                const doc = docs[docIdx];
                                return '\nSource: ' + doc.source + '\nYear: ' + doc.publication_year + '\nTitle: ' + doc.title;
                            }
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255, 255, 255, 0.04)' },
                        ticks: { color: '#94a3b8', font: { family: 'Inter', size: 10 } }
                    },
                    y: {
                        grid: { color: 'rgba(255, 255, 255, 0.04)' },
                        ticks: { color: '#94a3b8', font: { family: 'Inter', size: 10 } },
                        min: 0,
                        max: 100
                    }
                }
            }
        });
    }

    /* ═══════════════════════ Interactive Chat ═══════════════════════ */
    const chatInput = document.getElementById('chat-input');
    const chatSendBtn = document.getElementById('chat-send-btn');
    const chatHistoryEl = document.getElementById('chat-history');
    let chatInFlight = false;

    function resetChatHistoryUI() {
        if (!chatHistoryEl) return;
        chatHistoryEl.innerHTML = `
            <div class="chat-message assistant">
                <div class="msg-icon"><i class="fa-solid fa-robot"></i></div>
                <div class="msg-bubble">I have generated the clinical report based on the patient's data and retrieved guidelines. Do you have any follow-up questions?</div>
            </div>
        `;
    }

    if (chatSendBtn && chatInput) {
        chatSendBtn.addEventListener('click', sendChatMessage);
        chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendChatMessage();
            }
        });
    }

    async function sendChatMessage() {
        const text = chatInput.value.trim();
        if (!text || !currentPatientData || !currentEvidence || chatInFlight) return;

        chatInFlight = true;
        chatSendBtn.disabled = true;

        // Add User Message UI
        appendChatMessage(text, 'user');
        chatInput.value = '';

        // Add Loading bubble UI
        const loadingId = 'msg-' + Date.now();
        appendChatMessage('...', 'assistant', loadingId);

        try {
            const payload = {
                patient_data: currentPatientData,
                evidence: currentEvidence,
                chat_history: chatHistory,
                user_message: text
            };

            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();
            if (response.ok) {
                // Update history state
                chatHistory.push({ role: 'user', content: text });
                chatHistory.push({ role: 'assistant', content: data.response });

                // Update UI
                const loadingEl = document.getElementById(loadingId);
                if (loadingEl) {
                    loadingEl.querySelector('.msg-bubble').innerHTML = renderSafeMarkdown(data.response);
                }
                chatHistoryEl.scrollTop = chatHistoryEl.scrollHeight;
            } else {
                throw new Error(data.detail || 'Chat Error');
            }
        } catch (err) {
            console.error(err);
            const loadingEl = document.getElementById(loadingId);
            if (loadingEl) {
                loadingEl.querySelector('.msg-bubble').textContent = "Failed to connect to chat API.";
            }
        } finally {
            chatInFlight = false;
            chatSendBtn.disabled = false;
        }
    }

    function appendChatMessage(text, role, id = '') {
        const div = document.createElement('div');
        div.className = `chat-message ${role}`;
        if (id) div.id = id;

        const icon = role === 'user' ? 'fa-user-doctor' : 'fa-robot';
        
        div.innerHTML = `
            <div class="msg-icon"><i class="fa-solid ${icon}"></i></div>
            <div class="msg-bubble">${role === 'user' ? escapeHtml(text) : renderSafeMarkdown(text)}</div>
        `;
        
        chatHistoryEl.appendChild(div);
        chatHistoryEl.scrollTop = chatHistoryEl.scrollHeight;
    }

});

/* ═══════════════════════ Preset Loader ═══════════════════════ */

function loadPreset(type) {
    // Reset
    document.getElementById('patient-form').reset();
    if (window.__clearVisits) window.__clearVisits();

    const presets = {
        hypertension: {
            age: 52, gender: 'Male',
            symptoms: 'Persistent headache, dizziness, blurred vision',
            history: '',
            medications: '',
            allergies: '',
            sys_bp: 172, dia_bp: 108, hr: 88, rr: 18, spo2: 97,
            lvef: '', map_bp: 129, lactate: 1.1,
            fbg: 105, hba1c: 5.8, egfr: 85, ntprobnp: '', creatinine: 0.9, potassium: 4.1
        },
        hf: {
            age: 68, gender: 'Female',
            symptoms: 'Shortness of breath, ankle swelling, fatigue, orthopnea',
            history: 'Myocardial infarction, Hypertension',
            medications: 'Lisinopril 10mg, Metoprolol 25mg',
            allergies: 'Aspirin (causes rash)',
            sys_bp: 138, dia_bp: 82, hr: 96, rr: 24, spo2: 93,
            lvef: 32, map_bp: 101, lactate: 1.9,
            fbg: '', hba1c: '', egfr: 55, ntprobnp: 2800, creatinine: 1.2, potassium: 4.5
        },
        diabetes: {
            age: 58, gender: 'Male',
            symptoms: 'Increased thirst, frequent urination, fatigue',
            history: 'Obesity, Family history of diabetes',
            medications: '',
            allergies: 'Penicillin',
            sys_bp: 148, dia_bp: 92, hr: 78, rr: 16, spo2: 98,
            lvef: '', map_bp: 111, lactate: 1.3,
            fbg: 185, hba1c: 8.2, egfr: 62, ntprobnp: '', creatinine: 1.3, potassium: 4.3
        },
        asthma: {
            age: 24, gender: 'Female',
            symptoms: 'Severe wheezing, chest tightness, difficulty speaking',
            history: 'Asthma',
            medications: 'Albuterol inhaler PRN',
            allergies: 'Dust mites, NSAIDs',
            sys_bp: 128, dia_bp: 78, hr: 128, rr: 34, spo2: 87,
            lvef: '', map_bp: 95, lactate: 2.1,
            fbg: '', hba1c: '', egfr: '', ntprobnp: '', creatinine: 0.8, potassium: 4.0
        },
        sepsis_aki: {
            age: 71, gender: 'Male',
            symptoms: 'Fever, hypotension, oliguria, confusion',
            history: 'Sepsis, Acute Kidney Injury, Type 2 Diabetes',
            medications: 'Metformin, Vancomycin, Furosemide',
            allergies: 'Penicillin',
            sys_bp: 84, dia_bp: 50, hr: 118, rr: 26, spo2: 91,
            lvef: 52, map_bp: 61, lactate: 4.6,
            fbg: 192, hba1c: 7.4, egfr: 24, ntprobnp: 220, creatinine: 2.9, potassium: 5.3,
            visits: [
                { hour: 12, map: 72, hr: 98, lactate: 2.3, creatinine: 1.6, potassium: 4.5 },
                { hour: 24, map: 66, hr: 108, lactate: 3.4, creatinine: 2.2, potassium: 4.9 },
                { hour: 47, map: 61, hr: 118, lactate: 4.6, creatinine: 2.9, potassium: 5.3 }
            ]
        },
        hf_hyperk: {
            age: 74, gender: 'Female',
            symptoms: 'Dyspnea, peripheral edema, weakness',
            history: 'Heart Failure, Chronic Kidney Disease',
            medications: 'Lisinopril, Spironolactone',
            allergies: 'Sulfa',
            sys_bp: 108, dia_bp: 68, hr: 92, rr: 22, spo2: 92,
            lvef: 30, map_bp: 81, lactate: 1.8,
            fbg: 112, hba1c: '', egfr: 26, ntprobnp: 3400, creatinine: 2.4, potassium: 5.9,
            visits: [
                { hour: 18, map: 86, hr: 84, lactate: 1.4, creatinine: 1.9, potassium: 5.1 },
                { hour: 36, map: 82, hr: 88, lactate: 1.6, creatinine: 2.2, potassium: 5.5 },
                { hour: 47, map: 81, hr: 92, lactate: 1.8, creatinine: 2.4, potassium: 5.9 }
            ]
        }
    };

    const p = presets[type];
    if (!p) return;

    const setVal = (id, val) => { if (val !== undefined && val !== '') document.getElementById(id).value = val; };

    setVal('age',      p.age);
    setVal('gender',   p.gender);
    setVal('symptoms', p.symptoms);
    setVal('history',  p.history);
    setVal('medications', p.medications);
    setVal('allergies', p.allergies);
    setVal('sys_bp',   p.sys_bp);
    setVal('dia_bp',   p.dia_bp);
    setVal('hr',       p.hr);
    setVal('rr',       p.rr);
    setVal('spo2',     p.spo2);
    setVal('lvef',     p.lvef);
    setVal('map_bp',   p.map_bp);
    setVal('lactate',  p.lactate);
    setVal('fbg',      p.fbg);
    setVal('hba1c',    p.hba1c);
    setVal('egfr',     p.egfr);
    setVal('ntprobnp', p.ntprobnp);
    setVal('creatinine', p.creatinine);
    setVal('potassium', p.potassium);

    const det = document.getElementById('visits-details');
    if (p.visits && window.__addVisitRow) {
        if (det) det.open = true;
        p.visits.forEach(v => window.__addVisitRow(v));
    } else if (det) {
        det.open = false;
    }
}
