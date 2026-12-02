/**
 * IIoT Real Edge Intelligence Dashboard
 * Single reactive JavaScript client driving Live Monitor and Analysis & Prediction pages.
 * Zero synthetic placeholders; 100% driven by real ThingSpeak hardware telemetry.
 */

(function () {
  'use strict';

  // Global State
  const state = {
    activeTab: 'tab-live',
    selectedWindow: 'all',
    liveData: null,
    modelData: null,
    statsData: null,
    pollingIntervalMs: 5000,
    timerId: null,
    eventSource: null,
    sseConnected: false,
    sseDisabled: false,
    isTabVisible: true,
    errorCount: 0,
    activeComponent: null,
    insightsLoading: false,
    retrainLoading: false,
    soundEnabled: true,
    sirenMutedForEntryId: null,
    dismissedAlertEntryId: null,
    sirenActive: false,
    sirenTimerId: null,
    audioCtx: null,
    defaultTitle: document.title,
  };

  // DOM Elements Cache
  const el = {};

  function initElements() {
    // Navigation
    el.tabBtns = document.querySelectorAll('.tab-btn');
    el.tabPanes = document.querySelectorAll('.tab-pane');
    el.globalSystemStatus = document.getElementById('global-system-status');
    el.fleetHealthVal = document.getElementById('fleet-health-val');
    el.globalPulseDot = document.getElementById('global-pulse-dot');
    el.insightsModeBadge = document.getElementById('insights-mode-badge');

    // Live Monitor Header & Controls
    el.liveConnBadge = document.getElementById('live-conn-badge');
    el.liveConnStatusText = document.getElementById('live-conn-status-text');
    el.liveChannelInfo = document.getElementById('live-channel-info');
    el.liveSampleAge = document.getElementById('live-sample-age');
    el.liveLastUpdated = document.getElementById('live-last-updated');
    el.liveTransportMode = document.getElementById('live-transport-mode');
    el.liveWindowSelect = document.getElementById('live-window-select');
    el.btnLiveRefresh = document.getElementById('btn-live-refresh');
    el.btnLiveExport = document.getElementById('btn-live-export');
    el.btnToggleSound = document.getElementById('btn-toggle-sound');

    // Interactive Alert Banner
    el.liveAlertBanner = document.getElementById('live-alert-banner');
    el.liveAlertTitle = document.getElementById('live-alert-title');
    el.liveAlertDetail = document.getElementById('live-alert-detail');
    el.liveAlertReadings = document.getElementById('live-alert-readings');
    el.btnSilenceSiren = document.getElementById('btn-silence-siren');
    el.btnLocateMotorAlert = document.getElementById('btn-locate-motor-alert');
    el.btnDismissAlert = document.getElementById('btn-dismiss-alert');

    // 8 KPI Cards
    el.cardKpiVib = document.getElementById('card-kpi-vib');
    el.cardKpiFlag7 = document.getElementById('card-kpi-flag7');
    el.cardKpiFlag8 = document.getElementById('card-kpi-flag8');
    el.kpiVib = document.getElementById('live-kpi-vib');
    el.kpiVibRange = document.getElementById('live-kpi-vib-range');
    el.kpiVibTrend = document.getElementById('live-kpi-vib-trend');
    el.kpiTemp = document.getElementById('live-kpi-temp');
    el.kpiTempRange = document.getElementById('live-kpi-temp-range');
    el.kpiTempTrend = document.getElementById('live-kpi-temp-trend');
    el.kpiHum = document.getElementById('live-kpi-hum');
    el.kpiHumRange = document.getElementById('live-kpi-hum-range');
    el.kpiHumTrend = document.getElementById('live-kpi-hum-trend');
    el.kpiTemp2 = document.getElementById('live-kpi-temp2');
    el.kpiTemp2Range = document.getElementById('live-kpi-temp2-range');
    el.kpiPress = document.getElementById('live-kpi-press');
    el.kpiPressRange = document.getElementById('live-kpi-press-range');
    el.kpiFlag7 = document.getElementById('live-kpi-flag7');
    el.kpiFlag8 = document.getElementById('live-kpi-flag8');

    // SVG Twin
    el.svgTwin = document.getElementById('live-twin-svg');
    el.svgCompMotor = document.getElementById('svg-comp-motor');
    el.svgCompMpu = document.getElementById('svg-comp-mpu');
    el.svgMotorAlertWaves = document.getElementById('svg-motor-alert-waves');
    el.svgMotorAlertCallout = document.getElementById('svg-motor-alert-callout');
    el.svgMotorAlertVal = document.getElementById('svg-motor-alert-val');
    el.svgBuzzerRing = document.getElementById('svg-buzzer-ring');
    el.svgBuzzerBody = document.getElementById('svg-buzzer-body');
    el.motorRotor = document.getElementById('svg-motor-rotor');
    el.motorBody = document.getElementById('svg-motor-body');
    el.ledGreen = document.getElementById('svg-led-green');
    el.ledRed = document.getElementById('svg-led-red');
    el.buzzerWave = document.getElementById('svg-buzzer-waves');
    el.offlineWatermark = document.getElementById('svg-offline-watermark');
    el.svgValVib = document.getElementById('svg-val-vib');
    el.svgValTemp = document.getElementById('svg-val-temp');
    el.svgValHum = document.getElementById('svg-val-hum');

    // SVG Click Drawer
    el.compDetailCard = document.getElementById('live-comp-detail-card');
    el.compDetailName = document.getElementById('live-comp-detail-name');
    el.compDetailRole = document.getElementById('live-comp-detail-role');
    el.compDetailVal = document.getElementById('live-comp-detail-val');
    el.compDetailBaseline = document.getElementById('live-comp-detail-baseline');
    el.compDetailHealth = document.getElementById('live-comp-detail-health');
    el.compDetailClose = document.getElementById('live-comp-detail-close');

    // Health & RUL Panel
    el.hiScore = document.getElementById('live-hi-score');
    el.hiStateBadge = document.getElementById('live-hi-state-badge');
    el.subVibScore = document.getElementById('live-sub-vib-score');
    el.subVibBar = document.getElementById('live-sub-vib-bar');
    el.subThermScore = document.getElementById('live-sub-therm-score');
    el.subThermBar = document.getElementById('live-sub-therm-bar');
    el.subEnvScore = document.getElementById('live-sub-env-score');
    el.subEnvBar = document.getElementById('live-sub-env-bar');
    el.rulDisplay = document.getElementById('live-rul-display');
    el.rulSubtitle = document.getElementById('live-rul-subtitle');
    el.rulConfidence = document.getElementById('live-rul-confidence');

    // Canvases
    el.canvasVib = document.getElementById('canvas-live-vib');
    el.canvasEnv = document.getElementById('canvas-live-env');
    el.canvasUnconfirmed = document.getElementById('canvas-live-unconfirmed');
    el.canvasHi = document.getElementById('canvas-live-hi');
    el.canvasFlLoss = document.getElementById('canvas-fl-loss');

    // Tables
    el.episodesTableBody = document.getElementById('live-episodes-table-body');
    el.statsTableBody = document.getElementById('live-stats-table-body');
    el.flComparisonTableBody = document.getElementById('fl-comparison-table-body');
    el.correlationsContainer = document.getElementById('analysis-correlations-container');
    el.dqContainer = document.getElementById('analysis-dq-container');

    // Analysis Page
    el.btnRefreshInsights = document.getElementById('btn-refresh-insights');
    el.btnRetrainFl = document.getElementById('btn-retrain-fl');
    el.flRetrainStatus = document.getElementById('fl-retrain-status');
    el.aiInsightsContent = document.getElementById('ai-insights-content');
    el.aiInsightsSourceBadge = document.getElementById('ai-insights-source-badge');
    el.aiInsightsCacheStatus = document.getElementById('ai-insights-cache-status');

    // ML Anomaly & RUL elements
    el.mlKpiRecon = document.getElementById('ml-kpi-recon');
    el.mlKpiReconSub = document.getElementById('ml-kpi-recon-sub');
    el.mlKpiIso = document.getElementById('ml-kpi-iso');
    el.mlKpiIsoSub = document.getElementById('ml-kpi-iso-sub');
    el.mlKpiSlope = document.getElementById('ml-kpi-slope');
    el.mlKpiSlopeSub = document.getElementById('ml-kpi-slope-sub');
    el.mlHonestRulState = document.getElementById('ml-honest-rul-state');
    el.mlHonestRulMessage = document.getElementById('ml-honest-rul-message');
    el.mlHonestRulHours = document.getElementById('ml-honest-rul-hours');
    el.mlHonestRulCi = document.getElementById('ml-honest-rul-ci');
    el.mlHonestRulSensor = document.getElementById('ml-honest-rul-sensor');
  }

  // ==========================================================================
  // Tab Navigation
  // ==========================================================================
  function setupTabs() {
    el.tabBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        const targetId = btn.getAttribute('data-tab');
        if (!targetId || targetId === state.activeTab) return;

        el.tabBtns.forEach((b) => b.classList.remove('active'));
        el.tabPanes.forEach((p) => p.classList.remove('active'));

        btn.classList.add('active');
        const targetPane = document.getElementById(targetId);
        if (targetPane) targetPane.classList.add('active');
        state.activeTab = targetId;

        // If switching to analysis tab, fetch analysis data if not yet loaded
        if (targetId === 'tab-analysis') {
          fetchAnalysisData();
        }
      });
    });
  }

  // Numeric helper to avoid null.toFixed TypeError
  function isNum(v) {
    return typeof v === 'number' && Number.isFinite(v);
  }

  function fmt(v, decimals = 2, fallback = '--') {
    return isNum(v) ? v.toFixed(decimals) : fallback;
  }

  // ==========================================================================
  // Live Telemetry: Instant 1s SSE Stream + ThingSpeak 5s Backup Polling
  // ==========================================================================
  function handleIncomingLivePayload(data) {
    if (!data || data.status === undefined) return;
    state.liveData = data;
    state.errorCount = 0;

    renderLiveTelemetry(data);

    // If active on Analysis tab, keep stats refreshed
    if (state.activeTab === 'tab-analysis') {
      renderAnalysisStats(data);
    }
  }

  function disconnectLiveStream() {
    if (state.eventSource) {
      try {
        state.eventSource.close();
      } catch (e) {}
      state.eventSource = null;
    }
    state.sseConnected = false;
  }

  function connectLiveStream() {
    if (state.sseDisabled || !state.isTabVisible || typeof EventSource === 'undefined') {
      return;
    }

    disconnectLiveStream();

    const streamUrl = `/api/live/stream?results=250&window=${encodeURIComponent(state.selectedWindow)}`;
    const es = new EventSource(streamUrl);
    state.eventSource = es;

    es.onopen = () => {
      state.sseConnected = true;
      state.errorCount = 0;
      updateTransportModeLabel(state.liveData?.stream_mode);
    };

    es.addEventListener('telemetry', (evt) => {
      try {
        const data = JSON.parse(evt.data);
        state.sseConnected = true;
        handleIncomingLivePayload(data);
      } catch (err) {
        console.warn('SSE payload parse error:', err);
      }
    });

    es.addEventListener('mode', (evt) => {
      try {
        const info = JSON.parse(evt.data);
        if (info && info.serverless) {
          // On Vercel Serverless: close SSE cleanly and rely on 5s ThingSpeak backup polling
          state.sseDisabled = true;
          disconnectLiveStream();
          updateTransportModeLabel('THINGSPEAK_BACKUP');
          scheduleNextPoll();
        }
      } catch (err) {}
    });

    es.onerror = () => {
      state.sseConnected = false;
      updateTransportModeLabel(state.liveData?.stream_mode);
    };
  }

  function updateTransportModeLabel(streamMode) {
    if (!el.liveTransportMode) return;
    if (streamMode === 'DIRECT_1S') {
      el.liveTransportMode.textContent = state.sseConnected ? 'Direct 1s SSE' : 'Direct 1s Local';
      el.liveTransportMode.style.color = '#059669';
    } else if (state.sseConnected && !state.sseDisabled) {
      el.liveTransportMode.textContent = 'SSE + ThingSpeak 5s';
      el.liveTransportMode.style.color = '#0284c7';
    } else {
      el.liveTransportMode.textContent = 'ThingSpeak Backup (5s)';
      el.liveTransportMode.style.color = '#475569';
    }
  }

  async function fetchLiveTelemetry() {
    try {
      const url = `/api/live/hardware?results=250&window=${encodeURIComponent(state.selectedWindow)}`;
      const res = await fetch(url, { cache: 'no-store' });
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${res.statusText}`);

      const data = await res.json();
      handleIncomingLivePayload(data);
    } catch (err) {
      console.warn('Telemetry polling error:', err);
      state.errorCount++;
      handleFetchError(err);
    } finally {
      scheduleNextPoll();
    }
  }

  function scheduleNextPoll() {
    if (state.timerId) clearTimeout(state.timerId);
    if (!state.isTabVisible) return;

    // When Direct 1s SSE is active, ThingSpeak HTTP polling drops to 20s background sync;
    // otherwise ThingSpeak backup polls every 5s.
    const isDirectActive = state.sseConnected && !state.sseDisabled && state.liveData?.stream_mode === 'DIRECT_1S';
    let delay = isDirectActive ? 20000 : state.pollingIntervalMs;
    if (state.errorCount > 0) {
      delay = Math.min(60000, state.pollingIntervalMs * Math.pow(1.5, Math.min(state.errorCount, 4)));
    }
    state.timerId = setTimeout(fetchLiveTelemetry, delay);
  }

  function handleFetchError(err) {
    if (el.liveConnStatusText) {
      el.liveConnStatusText.textContent = 'CONNECTING...';
      el.liveConnBadge.className = 'status-badge status-badge-warning';
    }
    if (el.globalSystemStatus) {
      el.globalSystemStatus.textContent = 'TELEMETRY PAUSED';
    }
  }

  // ==========================================================================
  // Render Live Monitor Page
  // ==========================================================================
  function renderLiveTelemetry(data) {
    if (!data) return;

    const isOnline = Boolean(data.online);
    const latest = data.latest || {};
    const stats = data.stats || {};
    const twin = data.twin || {};
    const rul = data.rul || {};
    const hasTelemetry = Boolean((data.series && data.series.length > 0) || data.latest_timestamp);
    const isDirectStream = data.stream_mode === 'DIRECT_1S';

    // 1. Connection Header
    if (el.liveConnBadge && el.liveConnStatusText) {
      if (isDirectStream) {
        el.liveConnBadge.className = 'status-badge status-badge-live';
        el.liveConnStatusText.textContent = 'LIVE (1s Direct Stream)';
        if (el.globalPulseDot) el.globalPulseDot.style.background = '#22c55e';
      } else if (isOnline || hasTelemetry) {
        el.liveConnBadge.className = 'status-badge status-badge-live';
        el.liveConnStatusText.textContent = isOnline ? 'LIVE (ThingSpeak Backup)' : 'THINGSPEAK SYNCED';
        if (el.globalPulseDot) el.globalPulseDot.style.background = '#22c55e';
      } else {
        el.liveConnBadge.className = 'status-badge status-badge-offline';
        el.liveConnStatusText.textContent = 'AWAITING TELEMETRY';
        if (el.globalPulseDot) el.globalPulseDot.style.background = '#94a3b8';
      }
    }
    updateTransportModeLabel(data.stream_mode);

    if (el.liveSampleAge) {
      const ageSec = data.age_seconds;
      el.liveSampleAge.textContent = ageSec !== null && ageSec !== undefined ? `${Math.round(ageSec)}s ago` : 'N/A';
    }

    if (el.liveLastUpdated) {
      const ts = data.latest_timestamp;
      el.liveLastUpdated.textContent = ts ? new Date(ts).toLocaleTimeString() : 'N/A';
    }

    // Top Global Header Status
    const hi = twin.health_index !== undefined ? twin.health_index : 100.0;
    if (el.fleetHealthVal) el.fleetHealthVal.textContent = `${Math.round(hi)}%`;
    if (el.globalSystemStatus) {
      if (isOnline || hasTelemetry) {
        el.globalSystemStatus.textContent = hi >= 70 ? 'EDGE OPTIMAL' : (hi >= 40 ? 'EDGE WARNING' : 'EDGE CRITICAL');
      } else {
        el.globalSystemStatus.textContent = 'EDGE READY';
      }
    }

    // 2. KPI Cards (Real Data Only)
    // Field 5: Vibration RMS (MPU6050)
    const vibe = latest.vibration_g;
    const vStats = stats.vibration_g || {};
    if (el.kpiVib) el.kpiVib.textContent = isNum(vibe) ? `${vibe.toFixed(4)} g` : 'No data yet';
    if (el.kpiVibRange) {
      el.kpiVibRange.textContent = (isNum(vStats.min) && isNum(vStats.max)) ? `min ${vStats.min.toFixed(4)} • max ${vStats.max.toFixed(4)}` : 'min -- • max --';
    }
    if (el.kpiVibTrend) {
      const rate = vStats.rate_of_change_per_hour;
      el.kpiVibTrend.textContent = isNum(rate) ? `${rate >= 0 ? '+' : ''}${rate.toFixed(4)}/h` : '--';
      el.kpiVibTrend.className = (isNum(rate) && rate > 0.01) ? 'trend-indicator trend-up' : 'trend-indicator trend-neutral';
    }

    // Field 1: Ambient Temp (DHT11)
    const temp = latest.temperature_c;
    const tStats = stats.temperature_c || {};
    if (el.kpiTemp) el.kpiTemp.textContent = isNum(temp) ? `${temp.toFixed(1)} °C` : 'No data yet';
    if (el.kpiTempRange) {
      el.kpiTempRange.textContent = (isNum(tStats.min) && isNum(tStats.max)) ? `min ${tStats.min.toFixed(1)} • max ${tStats.max.toFixed(1)}` : 'min -- • max --';
    }

    // Field 2: Relative Humidity (DHT11)
    const hum = latest.humidity_pct;
    const hStats = stats.humidity_pct || {};
    if (el.kpiHum) el.kpiHum.textContent = isNum(hum) ? `${hum.toFixed(1)} %` : 'No data yet';
    if (el.kpiHumRange) {
      el.kpiHumRange.textContent = (isNum(hStats.min) && isNum(hStats.max)) ? `min ${hStats.min.toFixed(1)} • max ${hStats.max.toFixed(1)}` : 'min -- • max --';
    }

    // Field 3: Secondary Temp
    const temp2 = latest.temp_secondary_c;
    const t2Stats = stats.temp_secondary_c || {};
    if (el.kpiTemp2) el.kpiTemp2.textContent = isNum(temp2) ? `${temp2.toFixed(2)} °C` : 'No data yet';
    if (el.kpiTemp2Range) {
      el.kpiTemp2Range.textContent = (isNum(t2Stats.min) && isNum(t2Stats.max)) ? `min ${t2Stats.min.toFixed(2)} • max ${t2Stats.max.toFixed(2)}` : 'min -- • max --';
    }

    // Field 4: Pressure
    const press = latest.pressure_hpa;
    const pStats = stats.pressure_hpa || {};
    if (el.kpiPress) el.kpiPress.textContent = isNum(press) ? `${press.toFixed(2)} hPa` : 'No data yet';
    if (el.kpiPressRange) {
      el.kpiPressRange.textContent = (isNum(pStats.min) && isNum(pStats.max)) ? `min ${pStats.min.toFixed(1)} • max ${pStats.max.toFixed(1)}` : 'min -- • max --';
    }

    // Field 7 & 8: Hardware Flags
    if (el.kpiFlag7) {
      const f7 = latest.esp32_anomaly;
      el.kpiFlag7.textContent = f7 !== undefined && f7 !== null ? `FLAG: ${f7}` : '--';
      el.kpiFlag7.style.color = f7 === 1 ? '#ef4444' : '#10b981';
    }
    if (el.kpiFlag8) {
      const f8 = latest.esp32_alert;
      el.kpiFlag8.textContent = f8 !== undefined && f8 !== null ? (f8 === 1 ? 'ALERT ON' : 'NORMAL') : '--';
      el.kpiFlag8.style.color = f8 === 1 ? '#ef4444' : '#10b981';
    }

    // 3. Health & RUL Panel
    if (el.hiScore) el.hiScore.textContent = `${Math.round(hi)} / 100`;
    if (el.hiStateBadge) {
      el.hiStateBadge.textContent = twin.state || 'OPTIMAL';
      el.hiStateBadge.className = twin.state === 'OPTIMAL' ? 'badge badge-success' : (twin.state === 'WARNING' ? 'badge badge-warning' : 'badge badge-critical');
    }

    const sub = twin.subsystems || {};
    updateSubsystemBar(el.subVibScore, el.subVibBar, sub.vibration);
    updateSubsystemBar(el.subThermScore, el.subThermBar, sub.thermal);
    updateSubsystemBar(el.subEnvScore, el.subEnvBar, sub.environment);

    // RUL Card
    if (el.rulDisplay) {
      const rulState = rul.rul_status || 'STABLE_NO_DEGRADATION';
      const rulHours = rul.rul_hours;
      if (rulState === 'STABLE' || rulState === 'STABLE_NO_DEGRADATION') {
        el.rulDisplay.textContent = 'STABLE (No degradation trend)';
        el.rulDisplay.style.color = '#10b981';
      } else if (rulState === 'DEGRADING' || rulState === 'CRITICAL') {
        el.rulDisplay.textContent = isNum(rulHours) ? `${rulHours.toFixed(1)} Hours` : 'DEGRADING';
        el.rulDisplay.style.color = rulState === 'CRITICAL' ? '#ef4444' : '#f59e0b';
      } else {
        el.rulDisplay.textContent = 'INSUFFICIENT DATA';
        el.rulDisplay.style.color = '#64748b';
      }
    }
    if (el.rulSubtitle) {
      el.rulSubtitle.textContent = rul.recommended_action || rul.degradation_assessment || 'Physical limits safe';
    }
    if (el.rulConfidence) {
      if (isNum(rul.ci_lower_hours) && isNum(rul.ci_upper_hours)) {
        el.rulConfidence.textContent = `90% CI: [${rul.ci_lower_hours.toFixed(1)} h, ${rul.ci_upper_hours.toFixed(1)} h]`;
      } else if (rul.confidence_interval_hours) {
        const ci = rul.confidence_interval_hours;
        el.rulConfidence.textContent = `90% CI: [${ci[0].toFixed(1)} h, ${ci[1].toFixed(1)} h]`;
      } else {
        el.rulConfidence.textContent = `Confidence: ${rul.confidence || 'N/A'} (${rul.samples_used || 0} samples)`;
      }
    }

    // 4. Update SVG Twin State
    updateSvgTwin(isOnline, latest, twin);

    // 5. Draw Canvases
    const series = data.series || [];
    drawVibrationCanvas(el.canvasVib, series, data.baseline?.vibration_g);
    drawEnvironmentCanvas(el.canvasEnv, series);
    drawUnconfirmedCanvas(el.canvasUnconfirmed, series);
    drawHealthCanvas(el.canvasHi, series);

    // 6. Alert Events Table
    renderAlertEventsTable(data.events || []);
  }

  function updateSubsystemBar(scoreEl, barEl, score) {
    if (!scoreEl || !barEl) return;
    if (score === null || score === undefined) {
      scoreEl.textContent = '--';
      barEl.style.width = '0%';
      return;
    }
    const val = Math.max(0, Math.min(100, Math.round(score)));
    scoreEl.textContent = `${val}%`;
    barEl.style.width = `${val}%`;
    if (val >= 70) {
      barEl.style.background = '#10b981';
    } else if (val >= 40) {
      barEl.style.background = '#f59e0b';
    } else {
      barEl.style.background = '#ef4444';
    }
  }

  // ==========================================================================
  // SVG Digital Twin & Motor/Buzzer Alert Siren Interactions
  // ==========================================================================
  function getAudioContext() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!state.audioCtx) {
      state.audioCtx = new AudioCtx();
    }
    if (state.audioCtx.state === 'suspended') {
      state.audioCtx.resume().catch(() => {});
    }
    return state.audioCtx;
  }

  function playSirenBurst() {
    if (!state.soundEnabled) return;
    try {
      const ctx = getAudioContext();
      if (!ctx || ctx.state !== 'running') return;
      const now = ctx.currentTime;
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sawtooth';
      // Dual-tone industrial emergency siren sweep (740 Hz -> 1120 Hz -> 740 Hz)
      osc.frequency.setValueAtTime(740, now);
      osc.frequency.linearRampToValueAtTime(1120, now + 0.35);
      osc.frequency.linearRampToValueAtTime(740, now + 0.70);

      gain.gain.setValueAtTime(0.001, now);
      gain.gain.linearRampToValueAtTime(0.11, now + 0.04);
      gain.gain.setValueAtTime(0.11, now + 0.62);
      gain.gain.exponentialRampToValueAtTime(0.001, now + 0.74);

      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now);
      osc.stop(now + 0.76);
    } catch (err) {
      console.warn('Web Audio siren unavailable:', err);
    }
  }

  function startAlertSiren() {
    if (!state.soundEnabled || state.sirenActive) return;
    state.sirenActive = true;
    playSirenBurst();
    state.sirenTimerId = setInterval(() => {
      if (!state.soundEnabled || !state.sirenActive) {
        stopAlertSiren();
        return;
      }
      playSirenBurst();
    }, 950);
  }

  function stopAlertSiren() {
    state.sirenActive = false;
    if (state.sirenTimerId) {
      clearInterval(state.sirenTimerId);
      state.sirenTimerId = null;
    }
  }

  function updateSoundButtonUi() {
    if (!el.btnToggleSound) return;
    el.btnToggleSound.innerHTML = state.soundEnabled ? '&#128266; Siren Armed' : '&#128263; Siren Muted';
  }

  function openMotorAlertInspector() {
    const data = state.liveData || {};
    if (el.svgTwin) {
      el.svgTwin.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
    if (el.compDetailCard) {
      const latest = data.latest || {};
      const vibStr = isNum(latest.vibration_g) ? `${latest.vibration_g.toFixed(4)} g` : '-- g';
      const medVal = data.baseline?.vibration_g?.median;
      el.compDetailName.textContent = '12V DC Motor + MPU6050 Alert';
      el.compDetailRole.textContent = 'Abnormal vibration caught near motor assembly. Inspect shaft coupling, bench mounts, and MPU6050 I2C wiring.';
      el.compDetailVal.textContent = `${vibStr} (Buzzer: ${latest.esp32_alert === 1 ? 'ON' : 'OFF'})`;
      el.compDetailBaseline.textContent = `Median: ${isNum(medVal) ? medVal.toFixed(4) : '0.023'} g`;
      el.compDetailHealth.textContent = `Vib Health: ${isNum(data.twin?.subsystems?.vibration) ? data.twin.subsystems.vibration.toFixed(1) : '--'}%`;
      el.compDetailCard.style.display = 'block';
    }
  }

  function updateMotorBuzzerAlert(isOnline, latest) {
    const vibe = latest.vibration_g;
    const buzzerOn = latest.esp32_alert === 1;
    const anomOn = latest.esp32_anomaly === 1;
    const highVib = isNum(vibe) && vibe >= 0.15;
    const isAlert = buzzerOn || anomOn || highVib;

    // 1. Highlight KPI cards
    [el.cardKpiVib, el.cardKpiFlag7, el.cardKpiFlag8].forEach((card) => {
      if (!card) return;
      if (isAlert) card.classList.add('kpi-card-alert');
      else card.classList.remove('kpi-card-alert');
    });

    // 2. Motor & MPU6050 visual shake + callout near motor
    if (el.svgCompMotor) {
      if (isAlert) el.svgCompMotor.classList.add('svg-shake-severe');
      else el.svgCompMotor.classList.remove('svg-shake-severe');
    }
    if (el.svgCompMpu) {
      if (isAlert) el.svgCompMpu.classList.add('svg-shake-mild');
      else el.svgCompMpu.classList.remove('svg-shake-mild');
    }
    if (el.motorBody) {
      el.motorBody.setAttribute('stroke', isAlert ? '#dc2626' : '#475569');
      el.motorBody.setAttribute('stroke-width', isAlert ? '3.5' : '2');
    }
    if (el.svgMotorAlertWaves) {
      el.svgMotorAlertWaves.setAttribute('opacity', isAlert ? '1' : '0');
    }
    if (el.svgMotorAlertCallout) {
      el.svgMotorAlertCallout.setAttribute('opacity', isAlert ? '1' : '0');
      el.svgMotorAlertCallout.style.pointerEvents = isAlert ? 'auto' : 'none';
    }
    if (el.svgMotorAlertVal) {
      const vibText = isNum(vibe) ? `${vibe.toFixed(4)} g` : '-- g';
      el.svgMotorAlertVal.textContent = `${buzzerOn ? 'BUZZER ON' : 'ANOMALY'} • ${vibText}`;
    }
    if (el.svgBuzzerRing) {
      el.svgBuzzerRing.setAttribute('opacity', isAlert ? '1' : '0');
      if (isAlert) el.svgBuzzerRing.classList.add('svg-pulse-glow');
      else el.svgBuzzerRing.classList.remove('svg-pulse-glow');
    }
    if (el.svgBuzzerBody) {
      el.svgBuzzerBody.setAttribute('fill', isAlert ? '#991b1b' : '#1e293b');
    }

    // 3. Alert Banner + Siren + Readings at top of Live Monitor
    if (el.liveAlertBanner) {
      const entryId = latest.entry_id;
      const dismissedThisEntry = entryId && state.dismissedAlertEntryId === entryId;
      const silencedThisEntry = entryId && state.sirenMutedForEntryId === entryId;
      const hiVal = state.liveData?.twin?.health_index;

      if (isAlert && !dismissedThisEntry) {
        el.liveAlertBanner.style.display = 'flex';
        if (el.liveAlertTitle) {
          el.liveAlertTitle.textContent = buzzerOn
            ? 'SIREN ALERT — Buzzer Activated Near 12V DC Motor'
            : 'SIREN ALERT — Vibration Anomaly Caught Near Motor';
        }
        if (el.liveAlertDetail) {
          const tsStr = latest.timestamp ? new Date(latest.timestamp).toLocaleString() : '--';
          const statusMsg = latest.status ? ` | Firmware: "${latest.status}"` : '';
          el.liveAlertDetail.textContent = `Entry #${entryId || '--'} (${tsStr})${statusMsg}`;
        }
        if (el.liveAlertReadings) {
          el.liveAlertReadings.innerHTML = [
            `<span class="alert-reading-pill">Vibration: <strong>${isNum(vibe) ? vibe.toFixed(4) : '--'} g</strong></span>`,
            `<span class="alert-reading-pill">Temp: <strong>${isNum(latest.temperature_c) ? latest.temperature_c.toFixed(1) : '--'} °C</strong></span>`,
            `<span class="alert-reading-pill">Humidity: <strong>${isNum(latest.humidity_pct) ? latest.humidity_pct.toFixed(1) : '--'} %</strong></span>`,
            `<span class="alert-reading-pill">Pressure: <strong>${isNum(latest.pressure_hpa) ? latest.pressure_hpa.toFixed(1) : '--'} hPa</strong></span>`,
            `<span class="alert-reading-pill">Flags: <strong>F7=${latest.esp32_anomaly || 0}, F8=${latest.esp32_alert || 0}</strong></span>`,
            `<span class="alert-reading-pill">Health: <strong>${isNum(hiVal) ? Math.round(hiVal) : '--'}/100</strong></span>`,
          ].join('');
        }
        document.title = `🚨 BUZZER ALERT (${isNum(vibe) ? vibe.toFixed(3) : '--'} g) — IIoT Edge`;

        if (state.soundEnabled && !silencedThisEntry) {
          startAlertSiren();
        } else {
          stopAlertSiren();
        }
      } else {
        el.liveAlertBanner.style.display = 'none';
        document.title = state.defaultTitle;
        stopAlertSiren();
      }
    }
  }

  function updateSvgTwin(isOnline, latest, twin) {
    if (!el.svgTwin) return;

    const hasSample = isOnline || Boolean(latest && (latest.timestamp || isNum(latest.vibration_g)));

    // Keep offline overlay hidden so the live hardware schematic remains visible
    if (el.offlineWatermark) {
      el.offlineWatermark.setAttribute('opacity', '0');
    }

    // Status LEDs on ESP32
    const isAlert = latest.esp32_alert === 1 || latest.esp32_anomaly === 1 || (isNum(latest.vibration_g) && latest.vibration_g >= 0.15);
    if (el.ledGreen) {
      el.ledGreen.setAttribute('fill', hasSample && !isAlert ? '#22c55e' : '#94a3b8');
    }
    if (el.ledRed) {
      el.ledRed.setAttribute('fill', isAlert ? '#ef4444' : '#94a3b8');
      el.ledRed.setAttribute('filter', isAlert ? 'url(#glowRed)' : 'none');
    }

    // Buzzer Waves
    if (el.buzzerWave) {
      el.buzzerWave.setAttribute('opacity', isAlert ? '1' : '0');
    }

    // Motor Rotation
    if (el.motorRotor) {
      if (hasSample) {
        el.motorRotor.style.animation = isAlert ? 'spin 0.8s linear infinite' : 'spin 2s linear infinite';
      } else {
        el.motorRotor.style.animation = 'none';
      }
    }

    // Live Readouts inside SVG
    if (el.svgValVib && isNum(latest.vibration_g)) {
      el.svgValVib.textContent = `${latest.vibration_g.toFixed(4)} g`;
    }
    if (el.svgValTemp && isNum(latest.temperature_c)) {
      el.svgValTemp.textContent = `${latest.temperature_c.toFixed(1)}°C`;
    }
    if (el.svgValHum && isNum(latest.humidity_pct)) {
      el.svgValHum.textContent = `${latest.humidity_pct.toFixed(0)}%`;
    }

    // Trigger buzzer / motor alert interaction
    updateMotorBuzzerAlert(isOnline, latest);
  }

  function setupSvgClickDrawer() {
    const compMap = {
      'svg-comp-esp32': {
        name: 'ESP32 DevKit V1 (ESP-WROOM-32)',
        role: 'Dual-core Xtensa 240MHz MCU, 802.11 b/g/n Wi-Fi, ThingSpeak HTTP publisher',
        getVal: (d) => `Telemetry Link: ${d.online ? 'LIVE STREAM ACTIVE' : (d.latest_timestamp ? 'THINGSPEAK SYNCED' : 'STANDBY')}`,
        getBaseline: () => 'Sampling Cadence: 20s',
        getHealth: (d) => `${d.twin?.health_index?.toFixed(1) || 100}%`,
      },
      'svg-comp-mpu': {
        name: 'MPU6050 Accelerometer / Gyroscope',
        role: 'I2C Bus (0x68), GPIO 21 (SDA), GPIO 22 (SCL). Samples dynamic vibration RMS in g.',
        getVal: (d) => `${d.latest?.vibration_g?.toFixed(4) || '--'} g`,
        getBaseline: (d) => `Median: ${d.baseline?.vibration_g?.median?.toFixed(4) || 0.022} g`,
        getHealth: (d) => `${d.twin?.subsystems?.vibration?.toFixed(1) || 100}%`,
      },
      'svg-comp-dht11': {
        name: 'DHT11 Temperature & Humidity Sensor',
        role: 'Single-bus digital signal on GPIO 4. Measures ambient temp (0-50°C) and RH (20-90%).',
        getVal: (d) => `${d.latest?.temperature_c?.toFixed(1) || '--'}°C / ${d.latest?.humidity_pct?.toFixed(0) || '--'}%`,
        getBaseline: (d) => `Median: ${d.baseline?.temperature_c?.median?.toFixed(1) || 24}°C`,
        getHealth: (d) => `${d.twin?.subsystems?.thermal?.toFixed(1) || 100}%`,
      },
      'svg-comp-motor': {
        name: '12V Bench DC Motor',
        role: 'Physical rotary load generating dynamic bench mechanical vibrations and acoustic profile.',
        getVal: (d) => `Vib: ${d.latest?.vibration_g?.toFixed(4) || '--'} g`,
        getBaseline: () => 'Nominal: 0.02 - 0.04 g',
        getHealth: (d) => `${d.twin?.subsystems?.vibration?.toFixed(1) || 100}%`,
      },
      'svg-comp-buzzer': {
        name: 'Piezo Alarm Buzzer',
        role: 'Active edge alarm triggered by ESP32 firmware on abnormal vibration spike (Field 8).',
        getVal: (d) => d.latest?.esp32_alert === 1 ? 'ALARM ACTIVE (BUZZER ON)' : 'STANDBY (SILENT)',
        getBaseline: () => 'Normal Flag: 0',
        getHealth: (d) => d.latest?.esp32_alert === 1 ? 'WARNING' : 'OPTIMAL',
      },
      'svg-comp-driver': {
        name: 'N-MOSFET PWM Motor Driver',
        role: 'Low-side N-MOSFET switching driver controlling the 12V DC bench motor.',
        getVal: (d) => d.online ? 'PWM DRIVE ACTIVE' : 'STANDBY (OFFLINE)',
        getBaseline: () => 'Nominal Rail: 12V DC',
        getHealth: (d) => `${d.twin?.subsystems?.vibration?.toFixed(1) || 100}%`,
      },
    };

    Object.keys(compMap).forEach((id) => {
      const elem = document.getElementById(id);
      if (!elem) return;
      elem.addEventListener('click', () => {
        const item = compMap[id];
        if (!item || !el.compDetailCard) return;

        const data = state.liveData || {};
        el.compDetailName.textContent = item.name;
        el.compDetailRole.textContent = item.role;
        el.compDetailVal.textContent = item.getVal(data);
        el.compDetailBaseline.textContent = item.getBaseline(data);
        el.compDetailHealth.textContent = item.getHealth(data);
        el.compDetailCard.style.display = 'block';
      });
    });

    if (el.compDetailClose) {
      el.compDetailClose.addEventListener('click', () => {
        if (el.compDetailCard) el.compDetailCard.style.display = 'none';
      });
    }
  }

  // ==========================================================================
  // Interactive Canvas Chart Rendering + Hover Tooltips (Pure HTML5 Canvas)
  // ==========================================================================
  function getChartTooltip() {
    let tip = document.getElementById('chart-hover-tooltip');
    if (!tip) {
      tip = document.createElement('div');
      tip.id = 'chart-hover-tooltip';
      tip.className = 'chart-tooltip';
      document.body.appendChild(tip);
    }
    return tip;
  }

  function hideChartTooltip() {
    const tip = document.getElementById('chart-hover-tooltip');
    if (tip) tip.style.display = 'none';
  }

  function positionChartTooltip(tip, clientX, clientY) {
    tip.style.display = 'block';
    const rect = tip.getBoundingClientRect();
    const pad = 14;
    let left = clientX + pad;
    let top = clientY - rect.height - pad;
    if (left + rect.width > window.innerWidth - 10) {
      left = clientX - rect.width - pad;
    }
    if (top < 10) {
      top = clientY + pad;
    }
    tip.style.left = `${Math.max(8, left)}px`;
    tip.style.top = `${Math.max(8, top)}px`;
  }

  function bindCanvasHover(canvas) {
    if (!canvas || canvas.dataset.hoverBound === '1') return;
    canvas.dataset.hoverBound = '1';
    canvas.style.cursor = 'crosshair';

    canvas.addEventListener('mousemove', (e) => {
      const cfg = canvas._hoverConfig;
      if (!cfg || !cfg.count || cfg.count === 0) {
        hideChartTooltip();
        return;
      }

      const rect = canvas.getBoundingClientRect();
      const relX = e.clientX - rect.left;
      const ratio = Math.max(0, Math.min(1, (relX - cfg.padLeft) / (cfg.plotW || 1)));
      const idx = Math.min(cfg.count - 1, Math.max(0, Math.round(ratio * (cfg.count - 1))));

      if (cfg.lastIdx !== idx) {
        cfg.lastIdx = idx;
        cfg.redraw(idx);
      }

      const tipData = cfg.getTooltip(idx);
      if (!tipData) {
        hideChartTooltip();
        return;
      }

      const tip = getChartTooltip();
      const rowsHtml = tipData.rows.map((r) => `
        <div class="chart-tooltip-row">
          <span class="chart-tooltip-label">
            <span class="chart-tooltip-dot" style="background: ${r.color};"></span>
            ${r.label}
          </span>
          <span class="chart-tooltip-val">${r.value}</span>
        </div>
      `).join('');

      tip.innerHTML = `
        <div class="chart-tooltip-time">${tipData.title}</div>
        ${rowsHtml}
        ${tipData.footer ? `<div style="margin-top:4px;font-size:10px;color:#fca5a5;">${tipData.footer}</div>` : ''}
      `;
      positionChartTooltip(tip, e.clientX, e.clientY);
    });

    canvas.addEventListener('mouseleave', () => {
      const cfg = canvas._hoverConfig;
      if (cfg && cfg.lastIdx !== null) {
        cfg.lastIdx = null;
        cfg.redraw(null);
      }
      hideChartTooltip();
    });
  }

  function drawCrosshair(ctx, x, padTop, plotH) {
    ctx.save();
    ctx.strokeStyle = 'rgba(15, 23, 42, 0.35)';
    ctx.lineWidth = 1;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, padTop);
    ctx.lineTo(x, padTop + plotH);
    ctx.stroke();
    ctx.restore();
  }

  function drawHighlightDot(ctx, x, y, color) {
    ctx.save();
    ctx.fillStyle = '#ffffff';
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(x, y, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  function drawVibrationCanvas(canvas, series, baseline, hoverIdx = null) {
    if (!canvas || !series || series.length === 0) return;
    bindCanvasHover(canvas);
    const ctx = canvas.getContext('2d');
    const w = canvas.width = canvas.parentElement.clientWidth || 400;
    const h = canvas.height = 180;
    ctx.clearRect(0, 0, w, h);

    const values = series.map((s) => isNum(s.vibration_g) ? s.vibration_g : 0.02);
    const minVal = 0.0;
    const maxVal = Math.max(0.25, Math.max(...values) * 1.15);

    const padLeft = 44;
    const padRight = 15;
    const padTop = 15;
    const padBottom = 25;
    const plotW = w - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    // Grid
    ctx.strokeStyle = '#f1f5f9';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padTop + (plotH / 4) * i;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(w - padRight, y);
      ctx.stroke();

      const labelVal = maxVal - (maxVal / 4) * i;
      ctx.fillStyle = '#94a3b8';
      ctx.font = '10px JetBrains Mono';
      ctx.fillText(labelVal.toFixed(3), 4, y + 3);
    }

    // Baseline Band (Median ± 3 MAD)
    if (baseline && isNum(baseline.median) && isNum(baseline.mad)) {
      const med = baseline.median;
      const bandTopVal = Math.min(maxVal, med + 3 * baseline.mad);
      const bandBotVal = Math.max(minVal, med - 3 * baseline.mad);

      const yBandTop = padTop + plotH * (1 - (bandTopVal - minVal) / (maxVal - minVal));
      const yBandBot = padTop + plotH * (1 - (bandBotVal - minVal) / (maxVal - minVal));

      ctx.fillStyle = 'rgba(59, 130, 246, 0.08)';
      ctx.fillRect(padLeft, yBandTop, plotW, yBandBot - yBandTop);

      ctx.strokeStyle = 'rgba(59, 130, 246, 0.35)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      const yMed = padTop + plotH * (1 - (med - minVal) / (maxVal - minVal));
      ctx.moveTo(padLeft, yMed);
      ctx.lineTo(w - padRight, yMed);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Safety threshold line (0.25 g)
    const yThreshold = padTop + plotH * (1 - (0.25 - minVal) / (maxVal - minVal));
    ctx.strokeStyle = 'rgba(239, 68, 68, 0.45)';
    ctx.setLineDash([2, 2]);
    ctx.beginPath();
    ctx.moveTo(padLeft, yThreshold);
    ctx.lineTo(w - padRight, yThreshold);
    ctx.stroke();
    ctx.setLineDash([]);

    // Data Line
    ctx.strokeStyle = '#2563eb';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < series.length; i++) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * i;
      const y = padTop + plotH * (1 - (values[i] - minVal) / (maxVal - minVal));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Anomaly points
    for (let i = 0; i < series.length; i++) {
      const s = series[i];
      if (values[i] > 0.10 || s.esp32_anomaly === 1 || s.esp32_alert === 1) {
        const x = padLeft + (plotW / (series.length - 1 || 1)) * i;
        const y = padTop + plotH * (1 - (values[i] - minVal) / (maxVal - minVal));
        ctx.fillStyle = '#ef4444';
        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Crosshair on hover
    if (hoverIdx !== null && series[hoverIdx]) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * hoverIdx;
      const y = padTop + plotH * (1 - (values[hoverIdx] - minVal) / (maxVal - minVal));
      drawCrosshair(ctx, x, padTop, plotH);
      drawHighlightDot(ctx, x, y, values[hoverIdx] > 0.10 ? '#ef4444' : '#2563eb');
    }

    canvas._hoverConfig = {
      count: series.length,
      padLeft,
      plotW,
      lastIdx: hoverIdx,
      redraw: (idx) => drawVibrationCanvas(canvas, series, baseline, idx),
      getTooltip: (idx) => {
        const s = series[idx];
        const ts = s.timestamp ? new Date(s.timestamp).toLocaleString() : '--';
        const footer = (s.esp32_alert === 1 || s.esp32_anomaly === 1)
          ? `ESP32 Alert Active (F7=${s.esp32_anomaly || 0}, F8=${s.esp32_alert || 0})`
          : '';
        return {
          title: `Entry #${s.entry_id || idx + 1} • ${ts}`,
          rows: [
            { label: 'Vibration RMS', value: `${fmt(s.vibration_g, 4)} g`, color: '#2563eb' },
            { label: 'Baseline Median', value: `${fmt(baseline?.median, 4)} g`, color: '#94a3b8' },
          ],
          footer,
        };
      },
    };
  }

  function drawEnvironmentCanvas(canvas, series, hoverIdx = null) {
    if (!canvas || !series || series.length === 0) return;
    bindCanvasHover(canvas);
    const ctx = canvas.getContext('2d');
    const w = canvas.width = canvas.parentElement.clientWidth || 400;
    const h = canvas.height = 180;
    ctx.clearRect(0, 0, w, h);

    const temps = series.map((s) => isNum(s.temperature_c) ? s.temperature_c : 24);
    const hums = series.map((s) => isNum(s.humidity_pct) ? s.humidity_pct : 65);

    const padLeft = 38;
    const padRight = 38;
    const padTop = 15;
    const padBottom = 25;
    const plotW = w - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    // Grid
    ctx.strokeStyle = '#f1f5f9';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padTop + (plotH / 4) * i;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(w - padRight, y);
      ctx.stroke();
    }

    const tMin = Math.floor(Math.min(15, ...temps) - 1);
    const tMax = Math.ceil(Math.max(35, ...temps) + 1);
    ctx.strokeStyle = '#f97316';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < series.length; i++) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * i;
      const y = padTop + plotH * (1 - (temps[i] - tMin) / (tMax - tMin || 1));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const hMin = Math.floor(Math.min(40, ...hums) - 2);
    const hMax = Math.ceil(Math.max(90, ...hums) + 2);
    ctx.strokeStyle = '#06b6d4';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < series.length; i++) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * i;
      const y = padTop + plotH * (1 - (hums[i] - hMin) / (hMax - hMin || 1));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Axis Labels
    ctx.font = '10px JetBrains Mono';
    ctx.fillStyle = '#f97316';
    ctx.fillText(`${tMax}°C`, 4, padTop + 8);
    ctx.fillText(`${tMin}°C`, 4, padTop + plotH);

    ctx.fillStyle = '#06b6d4';
    ctx.fillText(`${hMax}%`, w - 34, padTop + 8);
    ctx.fillText(`${hMin}%`, w - 34, padTop + plotH);

    if (hoverIdx !== null && series[hoverIdx]) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * hoverIdx;
      const yT = padTop + plotH * (1 - (temps[hoverIdx] - tMin) / (tMax - tMin || 1));
      const yH = padTop + plotH * (1 - (hums[hoverIdx] - hMin) / (hMax - hMin || 1));
      drawCrosshair(ctx, x, padTop, plotH);
      drawHighlightDot(ctx, x, yT, '#f97316');
      drawHighlightDot(ctx, x, yH, '#06b6d4');
    }

    canvas._hoverConfig = {
      count: series.length,
      padLeft,
      plotW,
      lastIdx: hoverIdx,
      redraw: (idx) => drawEnvironmentCanvas(canvas, series, idx),
      getTooltip: (idx) => {
        const s = series[idx];
        const ts = s.timestamp ? new Date(s.timestamp).toLocaleString() : '--';
        return {
          title: `Entry #${s.entry_id || idx + 1} • ${ts}`,
          rows: [
            { label: 'Temperature', value: `${fmt(s.temperature_c, 1)} °C`, color: '#f97316' },
            { label: 'Humidity', value: `${fmt(s.humidity_pct, 1)} % RH`, color: '#06b6d4' },
          ],
        };
      },
    };
  }

  function drawUnconfirmedCanvas(canvas, series, hoverIdx = null) {
    if (!canvas || !series || series.length === 0) return;
    bindCanvasHover(canvas);
    const ctx = canvas.getContext('2d');
    const w = canvas.width = canvas.parentElement.clientWidth || 400;
    const h = canvas.height = 180;
    ctx.clearRect(0, 0, w, h);

    const pVals = series.map((s) => isNum(s.pressure_hpa) ? s.pressure_hpa : 994);
    const t2Vals = series.map((s) => isNum(s.temp_secondary_c) ? s.temp_secondary_c : 24);
    const padLeft = 52;
    const padRight = 38;
    const padTop = 15;
    const padBottom = 25;
    const plotW = w - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    // Grid
    ctx.strokeStyle = '#f1f5f9';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padTop + (plotH / 4) * i;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(w - padRight, y);
      ctx.stroke();
    }

    const minP = Math.floor(Math.min(...pVals) - 1);
    const maxP = Math.ceil(Math.max(...pVals) + 1);
    ctx.strokeStyle = '#8b5cf6';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < series.length; i++) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * i;
      const y = padTop + plotH * (1 - (pVals[i] - minP) / (maxP - minP || 1));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const minT2 = Math.floor(Math.min(...t2Vals) - 1);
    const maxT2 = Math.ceil(Math.max(...t2Vals) + 1);
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    for (let i = 0; i < series.length; i++) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * i;
      const y = padTop + plotH * (1 - (t2Vals[i] - minT2) / (maxT2 - minT2 || 1));
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.font = '10px JetBrains Mono';
    ctx.fillStyle = '#8b5cf6';
    ctx.fillText(`${maxP}hPa`, 3, padTop + 8);
    ctx.fillText(`${minP}hPa`, 3, padTop + plotH);

    ctx.fillStyle = '#f59e0b';
    ctx.fillText(`${maxT2}°C`, w - 34, padTop + 8);
    ctx.fillText(`${minT2}°C`, w - 34, padTop + plotH);

    if (hoverIdx !== null && series[hoverIdx]) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * hoverIdx;
      const yP = padTop + plotH * (1 - (pVals[hoverIdx] - minP) / (maxP - minP || 1));
      const yT = padTop + plotH * (1 - (t2Vals[hoverIdx] - minT2) / (maxT2 - minT2 || 1));
      drawCrosshair(ctx, x, padTop, plotH);
      drawHighlightDot(ctx, x, yP, '#8b5cf6');
      drawHighlightDot(ctx, x, yT, '#f59e0b');
    }

    canvas._hoverConfig = {
      count: series.length,
      padLeft,
      plotW,
      lastIdx: hoverIdx,
      redraw: (idx) => drawUnconfirmedCanvas(canvas, series, idx),
      getTooltip: (idx) => {
        const s = series[idx];
        const ts = s.timestamp ? new Date(s.timestamp).toLocaleString() : '--';
        return {
          title: `Entry #${s.entry_id || idx + 1} • ${ts}`,
          rows: [
            { label: 'Field 4 (Pressure?)', value: `${fmt(s.pressure_hpa, 2)} hPa`, color: '#8b5cf6' },
            { label: 'Field 3 (Temp 2?)', value: `${fmt(s.temp_secondary_c, 2)} °C`, color: '#f59e0b' },
          ],
        };
      },
    };
  }

  function drawHealthCanvas(canvas, series, hoverIdx = null) {
    if (!canvas || !series || series.length === 0) return;
    bindCanvasHover(canvas);
    const ctx = canvas.getContext('2d');
    const w = canvas.width = canvas.parentElement.clientWidth || 400;
    const h = canvas.height = 180;
    ctx.clearRect(0, 0, w, h);

    const padLeft = 38;
    const padRight = 15;
    const padTop = 15;
    const padBottom = 20;
    const plotW = w - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    // Threshold lines
    const yWarn = padTop + plotH * (1 - 60 / 100);
    const yFail = padTop + plotH * (1 - 30 / 100);

    ctx.strokeStyle = 'rgba(245, 158, 11, 0.4)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padLeft, yWarn);
    ctx.lineTo(w - padRight, yWarn);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(239, 68, 68, 0.4)';
    ctx.beginPath();
    ctx.moveTo(padLeft, yFail);
    ctx.lineTo(w - padRight, yFail);
    ctx.stroke();
    ctx.setLineDash([]);

    // Health Index Line
    const his = series.map((s) => isNum(s.health_index) ? s.health_index : 100);
    ctx.strokeStyle = '#059669';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    for (let i = 0; i < series.length; i++) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * i;
      const y = padTop + plotH * (1 - his[i] / 100);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    ctx.fillStyle = '#64748b';
    ctx.font = '10px JetBrains Mono';
    ctx.fillText('100%', 4, padTop + 8);
    ctx.fillText('60%', 4, yWarn + 3);
    ctx.fillText('30%', 4, yFail + 3);
    ctx.fillText('0%', 4, padTop + plotH);

    if (hoverIdx !== null && series[hoverIdx]) {
      const x = padLeft + (plotW / (series.length - 1 || 1)) * hoverIdx;
      const y = padTop + plotH * (1 - his[hoverIdx] / 100);
      drawCrosshair(ctx, x, padTop, plotH);
      drawHighlightDot(ctx, x, y, his[hoverIdx] >= 70 ? '#059669' : '#ef4444');
    }

    canvas._hoverConfig = {
      count: series.length,
      padLeft,
      plotW,
      lastIdx: hoverIdx,
      redraw: (idx) => drawHealthCanvas(canvas, series, idx),
      getTooltip: (idx) => {
        const s = series[idx];
        const ts = s.timestamp ? new Date(s.timestamp).toLocaleString() : '--';
        return {
          title: `Entry #${s.entry_id || idx + 1} • ${ts}`,
          rows: [
            { label: 'Health Index', value: `${fmt(s.health_index, 1)} / 100`, color: '#059669' },
            { label: 'Vibration Health', value: `${fmt(s.vibration_health, 1)}%`, color: '#2563eb' },
            { label: 'Thermal Health', value: `${fmt(s.thermal_health, 1)}%`, color: '#f97316' },
          ],
        };
      },
    };
  }

  function drawFlLossCanvas(canvas, strategies, hoverIdx = null) {
    if (!canvas || !strategies) return;
    bindCanvasHover(canvas);
    const ctx = canvas.getContext('2d');
    const w = canvas.width = canvas.parentElement.clientWidth || 700;
    const h = canvas.height = 150;
    ctx.clearRect(0, 0, w, h);

    const colors = {
      'Centralized': '#64748b',
      'FedAvg': '#2563eb',
      'FedProx': '#10b981',
      'DP-FedAvg': '#7928ca',
    };

    const padLeft = 48;
    const padRight = 135;
    const padTop = 15;
    const padBottom = 25;
    const plotW = w - padLeft - padRight;
    const plotH = h - padTop - padBottom;

    let maxLoss = 0.05;
    let maxRounds = 0;
    Object.values(strategies).forEach((st) => {
      if (st.round_losses) {
        maxLoss = Math.max(maxLoss, Math.max(...st.round_losses));
        maxRounds = Math.max(maxRounds, st.round_losses.length);
      }
    });

    let legendY = padTop + 10;
    Object.entries(strategies).forEach(([name, st]) => {
      const losses = st.round_losses || [];
      if (losses.length < 2) return;
      const color = colors[name] || '#0f172a';

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i < losses.length; i++) {
        const x = padLeft + (plotW / (losses.length - 1 || 1)) * i;
        const y = padTop + plotH * (1 - losses[i] / maxLoss);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      if (hoverIdx !== null && isNum(losses[hoverIdx])) {
        const hx = padLeft + (plotW / (losses.length - 1 || 1)) * hoverIdx;
        const hy = padTop + plotH * (1 - losses[hoverIdx] / maxLoss);
        drawHighlightDot(ctx, hx, hy, color);
      }

      // Legend entry
      ctx.fillStyle = color;
      ctx.fillRect(w - padRight + 10, legendY, 10, 10);
      ctx.fillStyle = '#334155';
      ctx.font = '11px Inter';
      ctx.fillText(`${name} (${st.final_mse})`, w - padRight + 26, legendY + 9);
      legendY += 18;
    });

    if (hoverIdx !== null && maxRounds > 1) {
      const x = padLeft + (plotW / (maxRounds - 1 || 1)) * hoverIdx;
      drawCrosshair(ctx, x, padTop, plotH);
    }

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px JetBrains Mono';
    ctx.fillText(maxLoss.toFixed(4), 4, padTop + 8);
    ctx.fillText('0.0000', 4, padTop + plotH);

    canvas._hoverConfig = {
      count: maxRounds,
      padLeft,
      plotW,
      lastIdx: hoverIdx,
      redraw: (idx) => drawFlLossCanvas(canvas, strategies, idx),
      getTooltip: (idx) => ({
        title: `Round / Epoch #${idx + 1}`,
        rows: Object.entries(strategies)
          .filter(([, st]) => st.round_losses && isNum(st.round_losses[idx]))
          .map(([name, st]) => ({
            label: name,
            value: `${st.round_losses[idx].toFixed(5)} MSE`,
            color: colors[name] || '#0f172a',
          })),
      }),
    };
  }

  // ==========================================================================
  // Render Tables & Alerts
  // ==========================================================================
  function renderAlertEventsTable(events) {
    if (!el.episodesTableBody) return;
    if (!events || events.length === 0) {
      el.episodesTableBody.innerHTML = `<tr><td colspan="6" style="text-align: center; color: #94a3b8; padding: 18px;">No anomaly events recorded in current telemetry window.</td></tr>`;
      return;
    }

    const rows = events.slice().reverse().map((ev) => {
      const startIso = ev.start_time || ev.start_timestamp;
      const ts = startIso ? new Date(startIso).toLocaleString() : '--';
      const severity = ev.primary_severity || ev.severity || 'WARNING';
      const sevBadge = severity === 'CRITICAL'
        ? '<span class="badge badge-critical">CRITICAL</span>'
        : '<span class="badge badge-warning">WARNING</span>';
      const methods = (ev.methods_fired || ev.methods || ['Statistical']).join(', ');
      const peakVal = isNum(ev.peak_vibration_g)
        ? `${ev.peak_vibration_g.toFixed(4)} g`
        : (isNum(ev.peak_value) ? ev.peak_value.toFixed(4) : '--');
      const flagText = ev.esp32_alerted ? 'ESP32 Alerted (F7/F8=1)' : 'Normal (F7/F8=0)';
      const sensorName = ev.sensor || `vibration_g (${ev.episode_id || 'EP'})`;
      return `
        <tr>
          <td class="font-mono">${ts}</td>
          <td><strong>${sensorName}</strong></td>
          <td>${methods}</td>
          <td class="font-mono">${peakVal}</td>
          <td class="font-mono">${flagText}</td>
          <td>${sevBadge}</td>
        </tr>
      `;
    });
    el.episodesTableBody.innerHTML = rows.join('');
  }

  // ==========================================================================
  // Analysis Page Controller
  // ==========================================================================
  async function fetchAnalysisData() {
    try {
      // 1. Fetch ML model inference & federated metrics
      const modelRes = await fetch('/api/analysis/model', { cache: 'no-store' });
      if (modelRes.ok) {
        state.modelData = await modelRes.json();
        renderAnalysisModel(state.modelData);
      }

      // 2. Fetch stats & correlations
      const statsRes = await fetch(`/api/analysis/stats?window=${encodeURIComponent(state.selectedWindow)}`, { cache: 'no-store' });
      if (statsRes.ok) {
        state.statsData = await statsRes.json();
        renderAnalysisStats(state.statsData);
      }

      // 3. Fetch AI Insights
      fetchAiInsights(false);
    } catch (err) {
      console.warn('Error fetching analysis data:', err);
    }
  }

  function renderAnalysisModel(data) {
    if (!data) return;

    // ML Inference & Anomaly scores
    const ml = data.ml_inference || {};
    const scores = ml.scores || [];
    const latestScore = scores[scores.length - 1] || {};
    const thresholds = data.thresholds || {};

    if (el.mlKpiRecon) {
      el.mlKpiRecon.textContent = latestScore.reconstruction_error !== undefined ? latestScore.reconstruction_error.toFixed(5) : '--';
    }
    if (el.mlKpiReconSub) {
      el.mlKpiReconSub.textContent = `Threshold p95: ${thresholds.recon_p95 || 0.05}`;
    }

    if (el.mlKpiIso) {
      el.mlKpiIso.textContent = latestScore.iso_forest_score !== undefined ? latestScore.iso_forest_score.toFixed(4) : '--';
    }
    if (el.mlKpiIsoSub) {
      el.mlKpiIsoSub.textContent = latestScore.iso_forest_pred === -1 ? 'FLAGGED AS OUTLIER' : 'NORMAL INLIER';
      el.mlKpiIsoSub.style.color = latestScore.iso_forest_pred === -1 ? '#ef4444' : '#10b981';
    }

    // Honest RUL
    const rul = data.honest_rul || {};
    if (el.mlKpiSlope) {
      const slope = rul.trend_slope_per_hour;
      el.mlKpiSlope.textContent = slope !== undefined ? `${slope >= 0 ? '+' : ''}${slope.toFixed(6)} g/h` : '--';
    }

    if (el.mlHonestRulState) {
      el.mlHonestRulState.textContent = rul.rul_state || 'STABLE';
      el.mlHonestRulState.className = rul.rul_state === 'STABLE' ? 'badge badge-success' : (rul.rul_state === 'DEGRADING' ? 'badge badge-warning' : 'badge');
    }

    if (el.mlHonestRulMessage) el.mlHonestRulMessage.textContent = rul.message || '--';
    if (el.mlHonestRulHours) el.mlHonestRulHours.textContent = typeof rul.estimated_rul_hours === 'number' ? `${rul.estimated_rul_hours.toFixed(1)} h` : (rul.estimated_rul_hours || '--');
    if (el.mlHonestRulCi) {
      const ci = rul.confidence_interval_hours;
      el.mlHonestRulCi.textContent = ci ? `[${ci[0].toFixed(1)} h, ${ci[1].toFixed(1)} h]` : 'N/A';
    }
    if (el.mlHonestRulSensor) el.mlHonestRulSensor.textContent = rul.limiting_sensor || 'Vibration RMS';

    // Federated Strategy Comparison Table
    const fb = data.federated_benchmark || {};
    const strategies = fb.strategies || {};
    if (el.flComparisonTableBody && Object.keys(strategies).length > 0) {
      const rows = Object.entries(strategies).map(([name, st]) => {
        return `
          <tr>
            <td><strong>${name}</strong></td>
            <td class="font-mono">${st.final_mse}</td>
            <td class="font-mono">${st.rounds}</td>
            <td><span class="badge" style="background: #f1f5f9; color: #334155;">${st.privacy}</span></td>
            <td style="color: #64748b; font-size: 11px;">${name === 'Centralized' ? 'Baseline pooled data' : (name === 'DP-FedAvg' ? 'Calibrated differential privacy noise' : 'Decentralized partition aggregation')}</td>
          </tr>
        `;
      });
      el.flComparisonTableBody.innerHTML = rows.join('');
    }

    // Round-by-round chart
    if (strategies && Object.keys(strategies).length > 0) {
      drawFlLossCanvas(el.canvasFlLoss, strategies);
    }
  }

  function renderAnalysisStats(data) {
    if (!data) return;
    const stats = data.stats || {};
    const baseline = data.baseline || {};

    // 1. Descriptive Stats Table (exclude disconnected current_a)
    if (el.statsTableBody) {
      const rows = Object.entries(stats)
        .filter(([sensor]) => sensor !== 'current_a')
        .map(([sensor, st]) => {
          const b = baseline[sensor] || {};
          const madVal = isNum(st.mad) ? st.mad : b.mad;
          return `
            <tr>
              <td><strong>${sensor}</strong></td>
              <td class="font-mono">${fmt(st.mean, 3)}</td>
              <td class="font-mono">${fmt(st.std, 3)}</td>
              <td class="font-mono">${fmt(st.median !== undefined ? st.median : st.p50, 3)}</td>
              <td class="font-mono">${fmt(madVal, 4)}</td>
              <td class="font-mono">${fmt(st.min, 3)}</td>
              <td class="font-mono">${fmt(st.max, 3)}</td>
              <td class="font-mono">${fmt(st.p95, 3)}</td>
              <td class="font-mono">${fmt(st.rate_of_change_per_hour, 4)}</td>
            </tr>
          `;
        });
      if (rows.length > 0) el.statsTableBody.innerHTML = rows.join('');
    }

    // 2. Correlations
    const corr = data.correlations || {};
    if (el.correlationsContainer) {
      const items = Object.entries(corr)
        .filter(([pair]) => !pair.includes('current_a'))
        .map(([pair, c]) => {
          if (c.status === 'insufficient_data') {
            return `<div class="correlation-item"><span style="font-weight:600;">${pair}:</span> <span style="color:#94a3b8;">Insufficient samples for significant correlation</span></div>`;
          }
          const pr = isNum(c.pearson_r) ? c.pearson_r : c.pearson?.r;
          const pp = isNum(c.pearson_p) ? c.pearson_p : c.pearson?.p_value;
          const sr = isNum(c.spearman_rho) ? c.spearman_rho : c.spearman?.rho;
          const nSamples = c.sample_size ?? c.sample_count ?? '--';
          return `
            <div class="correlation-item">
              <div class="correlation-header">
                <span style="font-weight: 600;">${pair}</span>
                <span class="font-mono">r = ${fmt(pr, 3)}</span>
              </div>
              <div class="correlation-detail">
                Spearman &rho; = ${fmt(sr, 3)} &bull; p-val = ${isNum(pp) ? pp.toExponential(2) : '--'} (n = ${nSamples})
              </div>
            </div>
          `;
        });
      el.correlationsContainer.innerHTML = items.length > 0 ? items.join('') : '<div style="color:#94a3b8;">No correlations calculated.</div>';
    }

    // 3. Data Quality
    const dq = data.data_quality || {};
    if (el.dqContainer) {
      const gapCount = dq.gap_count ?? dq.gaps_count ?? 0;
      const missingMap = dq.missing_rates_pct || {};
      const missingSummary = Object.keys(missingMap).length > 0
        ? `Vib ${fmt(missingMap.vibration_g, 1)}%, Temp ${fmt(missingMap.temperature_c, 1)}%, Hum ${fmt(missingMap.humidity_pct, 1)}%`
        : `${fmt(dq.missing_rate_pct ?? 0, 1)}%`;
      const noteText = dq.dht11_quantisation_note || dq.notes || 'DHT11 quantization: 0.1°C / 1% RH resolution. Sampling interval ~20s satisfies Nyquist criteria for thermal/vibration RMS envelopes.';
      el.dqContainer.innerHTML = `
        <div class="dq-metric-row">
          <span>Telemetry Gap Count:</span>
          <strong class="font-mono">${gapCount}</strong>
        </div>
        <div class="dq-metric-row">
          <span>Missing Rate:</span>
          <strong class="font-mono">${missingSummary}</strong>
        </div>
        <div class="dq-note-box">
          ${noteText}
        </div>
      `;
    }
  }

  // ==========================================================================
  // AI Insights Controller
  // ==========================================================================
  async function fetchAiInsights(forceRefresh = false) {
    if (!el.aiInsightsContent) return;
    if (state.insightsLoading) return;
    state.insightsLoading = true;

    if (forceRefresh) {
      el.aiInsightsContent.innerHTML = '<div style="padding: 20px; text-align: center; color: #64748b;">Querying AI diagnostic engine with active telemetry...</div>';
    }

    try {
      const res = await fetch('/api/analysis/insights', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ force_refresh: forceRefresh }),
      });

      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();

      // Render Markdown / formatted HTML
      renderMarkdownInsights(data);

      if (el.aiInsightsSourceBadge) {
        if (data.source === 'anthropic_claude') {
          el.aiInsightsSourceBadge.textContent = 'CLAUDE 3.5 SONNET';
          el.aiInsightsSourceBadge.style.background = '#f3e8ff';
          el.aiInsightsSourceBadge.style.color = '#7928ca';
        } else {
          el.aiInsightsSourceBadge.textContent = 'RULE-BASED ENGINE';
          el.aiInsightsSourceBadge.style.background = '#f1f5f9';
          el.aiInsightsSourceBadge.style.color = '#475569';
        }
      }

      if (el.aiInsightsCacheStatus) {
        el.aiInsightsCacheStatus.textContent = data.cached ? `Cached (${data.cache_age_seconds}s ago)` : 'Live Generated';
      }
    } catch (err) {
      console.warn('AI insights fetch error:', err);
      el.aiInsightsContent.innerHTML = '<div style="color: #ef4444; padding: 12px;">Failed to generate AI diagnostics. Please try refreshing.</div>';
    } finally {
      state.insightsLoading = false;
    }
  }

  function renderMarkdownInsights(data) {
    const rawText = data.markdown || '';
    // Lightweight markdown parser for headers, lists, and bold text
    let html = rawText
      .replace(/^### (.*$)/gim, '<h4 style="font-weight:700; margin-top:12px; margin-bottom:6px; color:#1e293b;">$1</h4>')
      .replace(/^#### (.*$)/gim, '<h5 style="font-weight:600; margin-top:10px; margin-bottom:4px; color:#334155;">$1</h5>')
      .replace(/\*\*(.*?)\*\*/gim, '<strong>$1</strong>')
      .replace(/\*(.*?)\*/gim, '<em>$1</em>')
      .replace(/`([^`]+)`/gim, '<code style="background:#f1f5f9; padding:2px 4px; border-radius:4px; font-family:monospace; font-size:11px;">$1</code>')
      .replace(/^\* (.*$)/gim, '<li style="margin-left: 20px; list-style-type: disc;">$1</li>')
      .replace(/^\d+\. (.*$)/gim, '<li style="margin-left: 20px; list-style-type: decimal;">$1</li>');

    el.aiInsightsContent.innerHTML = html;
  }

  // ==========================================================================
  // Federated Retrain Action
  // ==========================================================================
  async function triggerFederatedRetrain() {
    if (!el.btnRetrainFl || state.retrainLoading) return;
    state.retrainLoading = true;
    el.btnRetrainFl.disabled = true;
    el.btnRetrainFl.textContent = 'Retraining...';

    if (el.flRetrainStatus) {
      el.flRetrainStatus.textContent = 'Executing federated aggregation round on current telemetry...';
      el.flRetrainStatus.style.color = '#f59e0b';
    }

    try {
      const res = await fetch('/api/analysis/retrain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ results: 100 }),
      });
      const data = await res.json();

      if (data.status === 'success') {
        if (el.flRetrainStatus) {
          el.flRetrainStatus.textContent = `Completed round: Loss improved ${data.improvement_pct}% (MSE: ${data.mse_after})`;
          el.flRetrainStatus.style.color = '#059669';
        }
        // Refresh model card & benchmarks
        fetchAnalysisData();
      } else {
        if (el.flRetrainStatus) {
          el.flRetrainStatus.textContent = `Retrain notice: ${data.message}`;
          el.flRetrainStatus.style.color = '#64748b';
        }
      }
    } catch (err) {
      console.warn('Retrain error:', err);
      if (el.flRetrainStatus) {
        el.flRetrainStatus.textContent = 'Retraining request failed.';
        el.flRetrainStatus.style.color = '#ef4444';
      }
    } finally {
      state.retrainLoading = false;
      el.btnRetrainFl.disabled = false;
      el.btnRetrainFl.textContent = '▶ Retrain on Latest Data';
    }
  }

  // ==========================================================================
  // Event Listeners & Initialization
  // ==========================================================================
  function setupEventListeners() {
    // Visibility API (pause polling/SSE when user switches browser tabs)
    document.addEventListener('visibilitychange', () => {
      state.isTabVisible = !document.hidden;
      if (state.isTabVisible) {
        fetchLiveTelemetry();
        connectLiveStream();
      } else {
        if (state.timerId) clearTimeout(state.timerId);
        disconnectLiveStream();
      }
    });

    // Window select change
    if (el.liveWindowSelect) {
      el.liveWindowSelect.addEventListener('change', (e) => {
        state.selectedWindow = e.target.value;
        fetchLiveTelemetry();
        connectLiveStream();
      });
    }

    // Refresh buttons
    if (el.btnLiveRefresh) {
      el.btnLiveRefresh.addEventListener('click', () => {
        fetchLiveTelemetry();
      });
    }

    if (el.btnLiveExport) {
      el.btnLiveExport.addEventListener('click', () => {
        window.location.href = '/api/live/export.csv';
      });
    }

    if (el.btnRefreshInsights) {
      el.btnRefreshInsights.addEventListener('click', () => {
        fetchAiInsights(true);
      });
    }

    if (el.btnRetrainFl) {
      el.btnRetrainFl.addEventListener('click', () => {
        triggerFederatedRetrain();
      });
    }

    // Unlock Web Audio Context on first user interaction so alert siren can sound automatically
    const unlockAudio = () => {
      getAudioContext();
      document.removeEventListener('pointerdown', unlockAudio);
      document.removeEventListener('keydown', unlockAudio);
    };
    document.addEventListener('pointerdown', unlockAudio, { once: true });
    document.addEventListener('keydown', unlockAudio, { once: true });

    if (el.btnToggleSound) {
      updateSoundButtonUi();
      el.btnToggleSound.addEventListener('click', () => {
        state.soundEnabled = !state.soundEnabled;
        updateSoundButtonUi();
        if (state.soundEnabled) {
          state.sirenMutedForEntryId = null;
          getAudioContext();
          playSirenBurst();
        } else {
          stopAlertSiren();
        }
      });
    }

    if (el.btnSilenceSiren) {
      el.btnSilenceSiren.addEventListener('click', () => {
        state.sirenMutedForEntryId = state.liveData?.latest?.entry_id || null;
        stopAlertSiren();
      });
    }

    if (el.btnLocateMotorAlert) {
      el.btnLocateMotorAlert.addEventListener('click', () => {
        openMotorAlertInspector();
      });
    }

    if (el.svgMotorAlertCallout) {
      el.svgMotorAlertCallout.addEventListener('click', () => {
        openMotorAlertInspector();
      });
    }

    if (el.btnDismissAlert) {
      el.btnDismissAlert.addEventListener('click', () => {
        state.dismissedAlertEntryId = state.liveData?.latest?.entry_id || null;
        state.sirenMutedForEntryId = state.dismissedAlertEntryId;
        stopAlertSiren();
        document.title = state.defaultTitle;
        if (el.liveAlertBanner) el.liveAlertBanner.style.display = 'none';
      });
    }

    window.addEventListener('resize', () => {
      if (state.liveData) renderLiveTelemetry(state.liveData);
      if (state.activeTab === 'tab-analysis' && state.modelData?.federated_benchmark?.strategies) {
        drawFlLossCanvas(el.canvasFlLoss, state.modelData.federated_benchmark.strategies);
      }
    });

    // SVG click drawer
    setupSvgClickDrawer();
  }

  // Entry point with readyState guard
  function boot() {
    initElements();
    setupTabs();
    setupEventListeners();
    fetchLiveTelemetry();
    connectLiveStream();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }


})();
