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
    let reliabilityChartInstance = null;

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

    /* ── Form Submit ── */
    form.addEventListener('submit', async (e) => {
        e.preventDefault();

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

        try {
            // Kick off step animation
            activateStep('retrieve');

            const response = await fetch('/api/diagnose', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            const data = await response.json();
            if (!response.ok) throw new Error(data.detail || 'Server error');

            currentEvidence = data.evidence || [];

            // Animate remaining steps sequentially
            await delay(400);  completeStep('retrieve'); activateStep('rank');
            await delay(500);  completeStep('rank');     activateStep('generate');
            await delay(600);  completeStep('generate'); activateStep('verify');
            await delay(500);  completeStep('verify');

            await delay(350);

            // Render results
            loadingPipeline.classList.add('hidden');
            dashboardContent.classList.remove('hidden');
            renderResults(data);

        } catch (err) {
            alert('Analysis Failed: ' + err.message);
            loadingPipeline.classList.add('hidden');
            emptyState.classList.remove('hidden');
        } finally {
            analyzeBtn.querySelector('.btn-content').classList.remove('hidden');
            analyzeBtn.querySelector('.btn-loader').classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    });

    /* ═══════════════════════ Helpers ═══════════════════════ */

    function buildPayload() {
        return {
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
                lvef:         intVal('lvef')
            },
            labs: {
                fasting_glucose: floatVal('fbg'),
                hba1c:           floatVal('hba1c'),
                egfr:            floatVal('egfr'),
                nt_probnp:       floatVal('ntprobnp')
            }
        };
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
        let reportHTML = data.report;
        // Convert [DOC-XXX] to interactive badges
        reportHTML = reportHTML.replace(/\[(DOC-\d+)\]/g, (_, docId) => {
            return `<a href="#" class="citation-link" data-doc="${docId}">${docId}</a>`;
        });
        document.getElementById('report-view').innerHTML = marked.parse(reportHTML);
        document.getElementById('raw-report-text').textContent = data.report;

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
        data.evidence.forEach(doc => {
            const div = document.createElement('div');
            div.className = 'ev-item';
            div.innerHTML = `
                <div class="ev-top">
                    <span class="ev-id">${doc.id}</span>
                    <span class="ev-score">${(doc.reliability_score * 100).toFixed(0)}%</span>
                </div>
                <div class="ev-title">${doc.title}</div>
                <div class="ev-meta">
                    <span class="ev-tag">${doc.source}</span>
                    <span class="ev-tag">${doc.publication_year}</span>
                </div>
            `;
            div.addEventListener('click', () => openModal(doc.id));
            evContainer.appendChild(div);
        });

        // ─ Claims ─
        const clContainer = document.getElementById('claims-list');
        clContainer.innerHTML = '';
        data.verification.claims.forEach(claim => {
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
                    ${claim.status}
                </div>
            `;
            clContainer.appendChild(div);
        });

        // ─ Render Chart ─
        renderChart(data.evidence);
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

        document.getElementById('modal-text').textContent = doc.content;

        animateBar('bar-rec',  'val-rec',  bd.recency);
        animateBar('bar-rel',  'val-rel',  bd.clinical_relevance);

        modalOverlay.classList.add('open');
    }

    function animateBar(barId, valId, value) {
        const pct = Math.round(value * 100);
        document.getElementById(barId).style.width = pct + '%';
        document.getElementById(valId).textContent = pct + '%';
    }

    /* ── Escape HTML ── */
    function escapeHtml(str) {
        const div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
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

    if (chatSendBtn && chatInput) {
        chatSendBtn.addEventListener('click', sendChatMessage);
        chatInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendChatMessage();
        });
    }

    async function sendChatMessage() {
        const text = chatInput.value.trim();
        if (!text || !currentPatientData || !currentEvidence) return;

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
                    loadingEl.querySelector('.msg-bubble').innerHTML = marked.parse(data.response);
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
        }
    }

    function appendChatMessage(text, role, id = '') {
        const div = document.createElement('div');
        div.className = `chat-message ${role}`;
        if (id) div.id = id;

        const icon = role === 'user' ? 'fa-user-doctor' : 'fa-robot';
        
        div.innerHTML = `
            <div class="msg-icon"><i class="fa-solid ${icon}"></i></div>
            <div class="msg-bubble">${role === 'user' ? escapeHtml(text) : marked.parse(text)}</div>
        `;
        
        chatHistoryEl.appendChild(div);
        chatHistoryEl.scrollTop = chatHistoryEl.scrollHeight;
    }

});

/* ═══════════════════════ Preset Loader ═══════════════════════ */

function loadPreset(type) {
    // Reset
    document.getElementById('patient-form').reset();

    const presets = {
        hypertension: {
            age: 52, gender: 'Male',
            symptoms: 'Persistent headache, dizziness, blurred vision',
            history: '',
            medications: '',
            allergies: '',
            sys_bp: 172, dia_bp: 108, hr: 88, rr: 18, spo2: 97,
            lvef: '', fbg: 105, hba1c: 5.8, egfr: 85, ntprobnp: ''
        },
        hf: {
            age: 68, gender: 'Female',
            symptoms: 'Shortness of breath, ankle swelling, fatigue, orthopnea',
            history: 'Myocardial infarction, Hypertension',
            medications: 'Lisinopril 10mg, Metoprolol 25mg',
            allergies: 'Aspirin (causes rash)',
            sys_bp: 138, dia_bp: 82, hr: 96, rr: 24, spo2: 93,
            lvef: 32, fbg: '', hba1c: '', egfr: 55, ntprobnp: 2800
        },
        diabetes: {
            age: 58, gender: 'Male',
            symptoms: 'Increased thirst, frequent urination, fatigue',
            history: 'Obesity, Family history of diabetes',
            medications: '',
            allergies: 'Penicillin',
            sys_bp: 148, dia_bp: 92, hr: 78, rr: 16, spo2: 98,
            lvef: '', fbg: 185, hba1c: 8.2, egfr: 62, ntprobnp: ''
        },
        asthma: {
            age: 24, gender: 'Female',
            symptoms: 'Severe wheezing, chest tightness, difficulty speaking',
            history: 'Asthma',
            medications: 'Albuterol inhaler PRN',
            allergies: 'Dust mites, NSAIDs',
            sys_bp: 128, dia_bp: 78, hr: 128, rr: 34, spo2: 87,
            lvef: '', fbg: '', hba1c: '', egfr: '', ntprobnp: ''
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
    setVal('fbg',      p.fbg);
    setVal('hba1c',    p.hba1c);
    setVal('egfr',     p.egfr);
    setVal('ntprobnp', p.ntprobnp);

    // Quick visual feedback on the sidebar
    document.getElementById('gender').value = p.gender || '';
}
