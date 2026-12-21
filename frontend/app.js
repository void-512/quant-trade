const state = {
  currency: "USD",
  posFilter: "all",
  capitalHistory: [],
  chart: null,
  pendingConfirm: null,
  strategy: { k_tranches: null, n_max: null, h_star: null },
};

function applyStrategyParams(params) {
  if (!params) return;
  if (params.k_tranches != null) state.strategy.k_tranches = Number(params.k_tranches);
  if (params.n_max != null) state.strategy.n_max = Number(params.n_max);
  if (params.h_star != null) state.strategy.h_star = Number(params.h_star);
  if (state.strategy.k_tranches != null) {
    document.getElementById("trancheCapLabel").textContent = String(state.strategy.k_tranches);
  }
  if (state.strategy.h_star != null) {
    const h = String(state.strategy.h_star);
    document.getElementById("sellHorizonLabel").textContent = h;
    document.getElementById("lotsHorizonHeading").textContent = h;
    document.getElementById("lotsHorizonSub").textContent = h;
  }
}

const fmtUsd = (v) =>
  Number(v || 0).toLocaleString("en-US", { style: "currency", currency: "USD" });

const fmtPct = (v) => {
  const n = Number(v || 0);
  return `${n >= 0 ? "+" : ""}${n.toFixed(2)}%`;
};

const fmtDate = (iso) => {
  if (!iso) return "-";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString();
};

function showToast(msg, kind = "info") {
  const box = document.getElementById("toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${kind === "ok" ? "toast-ok" : kind === "err" ? "toast-err" : ""}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

function showLoginScreen(errMsg = "") {
  document.getElementById("appShell").classList.add("hidden");
  document.getElementById("loginOverlay").classList.remove("hidden");
  const errEl = document.getElementById("loginError");
  if (errMsg) {
    errEl.textContent = errMsg;
    errEl.classList.remove("hidden");
  } else {
    errEl.textContent = "";
    errEl.classList.add("hidden");
  }
  const pwdInput = document.getElementById("loginPassword");
  if (pwdInput) {
    pwdInput.value = "";
    pwdInput.focus();
  }
}

function showAppShell() {
  document.getElementById("loginOverlay").classList.add("hidden");
  document.getElementById("appShell").classList.remove("hidden");
  document.getElementById("loginError").classList.add("hidden");
}

async function api(path, opts = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json().catch(() => ({}));
  if (res.status === 401 && !path.startsWith("/api/auth/")) {
    showLoginScreen("Session expired. Please sign in again.");
  }
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function openConfirm(title, body, onConfirm) {
  document.getElementById("modalTitle").textContent = title;
  document.getElementById("modalBody").textContent = body;
  state.pendingConfirm = onConfirm;
  document.getElementById("confirmModal").classList.remove("hidden");
}

function closeConfirm() {
  document.getElementById("confirmModal").classList.add("hidden");
  state.pendingConfirm = null;
}

function renderCapitalChart() {
  const canvas = document.getElementById("capitalChart");
  if (!canvas || typeof Chart === "undefined") return;

  const isDark = document.documentElement.getAttribute("data-theme") !== "light";
  const gridColor = isDark ? "rgba(255,255,255,0.08)" : "rgba(16,42,67,0.08)";
  const textColor = isDark ? "#8ea0b8" : "#627d98";

  const labels = state.capitalHistory.map((p) => {
    const d = new Date(p.recorded_at);
    return Number.isNaN(d.getTime()) ? p.recorded_at : d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  });
  const values = state.capitalHistory.map((p) =>
    state.currency === "CAD" ? p.nav_cad : p.nav_usd
  );

  if (state.chart) state.chart.destroy();
  state.chart = new Chart(canvas, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: `Total Capital (${state.currency})`,
          data: values,
          borderColor: "#3b82f6",
          backgroundColor: "rgba(59, 130, 246, 0.14)",
          fill: true,
          tension: 0.25,
          pointRadius: values.length > 40 ? 0 : 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { color: textColor, maxTicksLimit: 8 }, grid: { color: gridColor } },
        y: {
          ticks: {
            color: textColor,
            callback: (v) => `$${Number(v).toLocaleString()}`,
          },
          grid: { color: gridColor },
        },
      },
    },
  });
}

async function loadDashboard() {
  const d = await api("/api/dashboard");
  const snap = d.latest_snapshot;
  const run = d.latest_run;

  const slots = d.slots || {};
  applyStrategyParams(slots);
  const trActive = Number(slots.active_sets || 0);
  const trMax = state.strategy.k_tranches;
  const trMaxTxt = trMax != null ? String(trMax) : "-";
  const deployableCash = slots.deployable_cash_usd;
  const nextBudget = slots.next_set_budget_usd;

  const retEl = document.getElementById("kpiReturnDollar");
  if (snap) {
    const navUsd = Number(snap.nav_usd || 0);
    const navCad = Number(snap.nav_cad || 0);
    const pnl = Number(snap.cumulative_pnl_usd || 0);
    const retPct = Number(snap.cumulative_return_pct || 0);
    const reserve = Number(snap.cash_usd || 0) + Number(snap.sgov_value_usd || 0);
    const reservePct = navUsd > 0 ? (reserve / navUsd) * 100 : 0;

    document.getElementById("kpiNavUsd").textContent = fmtUsd(navUsd);
    document.getElementById("kpiNavCad").textContent = `CAD ${fmtUsd(navCad)}`;

    retEl.textContent = `${pnl >= 0 ? "+" : ""}${fmtUsd(pnl)}`;
    retEl.className = `kpi-value ${pnl >= 0 ? "pos-green" : "neg-red"}`;
    document.getElementById("kpiReturnPct").textContent =
      d.baseline_nav_usd != null ? `${fmtPct(retPct)} vs launch (${fmtUsd(d.baseline_nav_usd)})` : "-";

    document.getElementById("kpiReserveUsd").textContent = fmtUsd(reserve);
    document.getElementById("kpiReservePct").textContent = navUsd > 0 ? `${reservePct.toFixed(1)}% of NAV` : "-";
  } else {
    document.getElementById("kpiNavUsd").textContent = "-";
    document.getElementById("kpiNavCad").textContent = "-";
    retEl.textContent = "-";
    retEl.className = "kpi-value";
    document.getElementById("kpiReturnPct").textContent = "-";
    document.getElementById("kpiReserveUsd").textContent = "-";
    document.getElementById("kpiReservePct").textContent = "-";
  }

  document.getElementById("kpiSlotsActive").textContent = `${trActive} / ${trMaxTxt}`;
  document.getElementById("kpiNextBudget").textContent =
    nextBudget != null ? `Next Set Budget: ${fmtUsd(nextBudget)}` : "Next Set Budget: -";

  // Header status badges
  const qtBadge = document.getElementById("qtBadge");
  if (d.questrade?.connected) {
    qtBadge.textContent = `Questrade: Connected (${d.questrade.account_id})`;
    qtBadge.className = "pill pill-ok";
  } else {
    qtBadge.textContent = d.questrade?.has_refresh_token ? "Questrade: Token Pending" : "Questrade: Not Connected";
    qtBadge.className = "pill pill-warn";
  }
  const nextRun = d.scheduler?.strategy_next_run;
  document.getElementById("nextRunBadge").textContent = `Next Run: ${nextRun ? fmtDate(nextRun) : "-"}`;

  // Composition bar
  if (snap) {
    const eq = Number(snap.equity_value_usd || 0);
    const sgov = Number(snap.sgov_value_usd || 0);
    const cash = Number(snap.cash_usd || 0);
    const tot = eq + sgov + cash;
    document.getElementById("compEqBar").style.width = tot > 0 ? `${(eq / tot) * 100}%` : "0%";
    document.getElementById("compSgovBar").style.width = tot > 0 ? `${(sgov / tot) * 100}%` : "0%";
    document.getElementById("compCashBar").style.width = tot > 0 ? `${(cash / tot) * 100}%` : "0%";
    document.getElementById("compEqText").textContent = fmtUsd(eq);
    document.getElementById("compSgovText").textContent = fmtUsd(sgov);
    document.getElementById("compCashText").textContent = fmtUsd(cash);
  } else {
    document.getElementById("compEqBar").style.width = "0%";
    document.getElementById("compSgovBar").style.width = "0%";
    document.getElementById("compCashBar").style.width = "0%";
    document.getElementById("compEqText").textContent = "-";
    document.getElementById("compSgovText").textContent = "-";
    document.getElementById("compCashText").textContent = "-";
  }

  document.getElementById("trancheText").textContent = `${trActive} / ${trMaxTxt} sets active`;
  document.getElementById("trancheFill").style.width = `${trMax ? Math.min(100, (trActive / trMax) * 100) : 0}%`;
  document.getElementById("slotDeployableCash").textContent =
    deployableCash != null ? fmtUsd(deployableCash) : "-";
  document.getElementById("slotNextBudget").textContent =
    nextBudget != null ? fmtUsd(nextBudget) : "-";

  // Latest run summary
  const sumEl = document.getElementById("latestRunSummary");
  const nMaxTxt = state.strategy.n_max != null ? String(state.strategy.n_max) : "-";
  if (run) {
    sumEl.innerHTML = `
      <div class="stat-item"><span>Run #${run.id}</span><strong>${run.status}</strong></div>
      <div class="stat-item"><span>Signal Date</span><strong>${run.signal_date || "-"}</strong></div>
      <div class="stat-item"><span>Active Equities</span><strong>${run.active_equity_count} / ${nMaxTxt}</strong></div>
      <div class="stat-item"><span>SGOV Target</span><strong>${fmtUsd(run.sgov_allocation_usd)} (${(run.sgov_weight * 100).toFixed(1)}%)</strong></div>
    `;
  } else {
    sumEl.innerHTML = `<div class="muted">No strategy runs recorded yet.</div>`;
  }

  state.capitalHistory = d.capital_history || [];
  renderCapitalChart();
}

function suggBadgeClass(status) {
  if (status === "ACCEPTED") return "badge-ok";
  if (status === "PARTIAL") return "badge-partial";
  if (status === "EXPIRED") return "badge-closed";
  return "badge-pending";
}

async function loadSuggestions() {
  const data = await api("/api/suggestions");
  const slots = data.slots || {};
  applyStrategyParams(slots);
  const buyRows = data.buy || [];
  const sellRows = data.sell || [];
  const statusBadge = document.getElementById("suggStatusBadge");

  const cashTxt = slots.deployable_cash_usd != null ? fmtUsd(slots.deployable_cash_usd) : "-";
  const budgetTxt = slots.next_set_budget_usd != null ? fmtUsd(slots.next_set_budget_usd) : "-";
  const kTranchesTxt = state.strategy.k_tranches != null ? String(state.strategy.k_tranches) : "-";
  document.getElementById("suggMeta").textContent =
    `Valid For: ${data.valid_for_date || "-"} | Active Slots: ${slots.active_sets || 0} / ${kTranchesTxt} | Deployable Cash: ${cashTxt} | Next Set Budget: ${budgetTxt}`;

  statusBadge.textContent = `${buyRows.length} BUY · ${sellRows.length} SELL`;
  statusBadge.className = buyRows.length || sellRows.length ? "badge badge-ok" : "badge badge-hold";

  const buyBody = document.getElementById("buySuggestionsBody");
  if (!buyRows.length) {
    buyBody.innerHTML = `<tr><td colspan="6" class="muted">No active BUY suggestions for ${data.valid_for_date || "today"}.</td></tr>`;
  } else {
    buyBody.innerHTML = buyRows
      .map(
        (b) => `
        <tr>
          <td><strong>${b.symbol}</strong><div class="muted small-text">${b.sector}</div></td>
          <td>#${b.tranche_set_id ?? "-"}</td>
          <td><strong>${b.filled_shares}</strong> / ${b.target_shares} sh</td>
          <td>${fmtUsd(b.ref_price)}</td>
          <td>${fmtUsd(b.target_usd)}</td>
          <td><span class="badge ${suggBadgeClass(b.status)}">${b.status}</span></td>
        </tr>`
      )
      .join("");
  }

  const sellBody = document.getElementById("sellSuggestionsBody");
  if (!sellRows.length) {
    const hTxt = state.strategy.h_star != null ? String(state.strategy.h_star) : "-";
    sellBody.innerHTML = `<tr><td colspan="9" class="muted">No matured ${hTxt}-trading-day lots due for exit.</td></tr>`;
  } else {
    sellBody.innerHTML = sellRows
      .map(
        (s) => `
        <tr>
          <td><strong>${s.symbol}</strong><div class="muted small-text">${s.sector}</div></td>
          <td>Lot #${s.lot_id ?? "-"} · Set #${s.tranche_set_id ?? "-"}</td>
          <td><strong>${s.remaining_shares}</strong> sh</td>
          <td>${s.filled_shares} / ${s.target_shares} sh</td>
          <td>${s.entry_date}</td>
          <td>${s.target_sell_date}</td>
          <td>${s.trading_days_held}d</td>
          <td>${fmtUsd(s.ref_price)}</td>
          <td><span class="badge ${suggBadgeClass(s.status)}">${s.status}</span></td>
        </tr>`
      )
      .join("");
  }
}

async function loadPositions() {
  const data = await api(`/api/lots?status=${state.posFilter}`);
  applyStrategyParams(data.strategy);
  const s = data.summary || {};
  const hasOpen = Number(s.open_count || 0) > 0;
  document.getElementById("lifecyclePills").innerHTML = `
    <span class="pill">Open Lots: ${s.open_count || 0}</span>
    <span class="pill ${Number(s.matured_count || 0) > 0 ? "pill-warn" : ""}">Matured: ${s.matured_count || 0}</span>
    <span class="pill">Closed: ${s.closed_count || 0}</span>
    <span class="pill ${hasOpen ? (s.total_unrealized_pnl_usd >= 0 ? "pill-ok" : "pill-warn") : ""}">Unrealized: ${hasOpen ? fmtUsd(s.total_unrealized_pnl_usd) : "-"}</span>
  `;

  const body = document.getElementById("positionsBody");
  const rows = data.lots || [];
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="9" class="muted">No execution-confirmed lots recorded yet.</td></tr>`;
    return;
  }

  body.innerHTML = rows
    .map((lot) => {
      const isOpen = lot.status === "OPEN";
      const pnlCls = lot.unrealized_pnl_usd >= 0 ? "pos-green" : "neg-red";
      const daysLabel = isOpen
        ? lot.is_matured
          ? `<span class="badge badge-sell">MATURED</span>`
          : `${lot.trading_days_remaining}d`
        : "0d";
      const pxCell = isOpen
        ? `${fmtUsd(lot.entry_price)} → ${fmtUsd(lot.current_price)}`
        : fmtUsd(lot.entry_price);
      const pnlCell = isOpen
        ? `${lot.unrealized_pnl_usd >= 0 ? "+" : ""}${fmtUsd(lot.unrealized_pnl_usd)} (${fmtPct(lot.unrealized_pnl_pct)})`
        : "-";
      return `
        <tr>
          <td><strong>${lot.symbol}</strong><div class="muted small-text">${lot.sector}</div></td>
          <td>#${lot.set_id}</td>
          <td><span class="badge ${isOpen ? "badge-open" : "badge-closed"}">${lot.status}</span></td>
          <td><strong>${lot.remaining_shares}</strong> / ${lot.initial_shares}</td>
          <td>${lot.entry_date}</td>
          <td>${lot.target_sell_date}</td>
          <td>${daysLabel}</td>
          <td>${pxCell}</td>
          <td class="${isOpen ? pnlCls : "muted"}">${pnlCell}</td>
        </tr>
      `;
    })
    .join("");
}

async function loadSettingsAndLogs() {
  const [cfg, runsData] = await Promise.all([api("/api/settings"), api("/api/runs?limit=25")]);
  applyStrategyParams(runsData.strategy);
  const nMaxTxt = state.strategy.n_max != null ? String(state.strategy.n_max) : "-";

  document.querySelectorAll('input[name="days"]').forEach((cb) => {
    cb.checked = (cfg.schedule_days || []).includes(cb.value);
  });
  document.getElementById("schedTime").value = cfg.schedule_time || "18:35";
  document.getElementById("schedTz").value = cfg.schedule_timezone || "America/New_York";
  document.getElementById("minAdjUsd").value = cfg.min_adj_usd ?? 2.5;
  document.getElementById("qtAccountId").value = cfg.questrade_account_id || "";
  document.getElementById("qtCredMeta").textContent =
    `API Server: ${cfg.questrade?.api_server || "-"} | Token Expires: ${cfg.questrade?.token_expires_at ? fmtDate(cfg.questrade.token_expires_at) : "-"}${cfg.questrade?.last_error ? ` | Error: ${cfg.questrade.last_error}` : ""}`;
  document.getElementById("notifyEmail").value = cfg.notification_email || "";
  document.getElementById("notifyEmailEnabled").checked = Boolean(cfg.notification_email_enabled);
  document.getElementById("notifyMeta").textContent = cfg.resend_configured
    ? "Resend API key configured in .env"
    : "RESEND_API_KEY not configured in .env";

  document.getElementById("runsBody").innerHTML = (runsData.strategy_runs || [])
    .map(
      (r) => `
      <tr>
        <td>#${r.id}</td>
        <td>${fmtDate(r.run_at)}</td>
        <td>${r.signal_date}</td>
        <td><span class="badge badge-ok">${r.status}</span></td>
        <td>${r.active_equity_count}/${nMaxTxt}</td>
        <td>${r.orders_count}</td>
      </tr>`
    )
    .join("");

  document.getElementById("logsBody").innerHTML = (runsData.sync_logs || [])
    .map(
      (l) => `
      <tr>
        <td>${fmtDate(l.created_at)}</td>
        <td>${l.source}</td>
        <td><span class="badge ${l.status === "OK" ? "badge-ok" : l.status === "ERROR" ? "badge-error" : "badge-warn"}">${l.status}</span></td>
        <td>${l.message}</td>
      </tr>`
    )
    .join("");
}

async function refreshAll() {
  await Promise.all([loadDashboard(), loadSuggestions(), loadPositions(), loadSettingsAndLogs()]);
}

document.addEventListener("DOMContentLoaded", () => {
  // Tabs
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Theme toggle
  const themeBtn = document.getElementById("themeToggle");
  themeBtn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    themeBtn.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
    renderCapitalChart();
  });

  // Currency toggle
  document.getElementById("ccyUsdBtn").addEventListener("click", () => {
    state.currency = "USD";
    document.getElementById("ccyUsdBtn").className = "btn btn-sm btn-primary";
    document.getElementById("ccyCadBtn").className = "btn btn-sm btn-ghost";
    renderCapitalChart();
  });
  document.getElementById("ccyCadBtn").addEventListener("click", () => {
    state.currency = "CAD";
    document.getElementById("ccyCadBtn").className = "btn btn-sm btn-primary";
    document.getElementById("ccyUsdBtn").className = "btn btn-sm btn-ghost";
    renderCapitalChart();
  });

  // Lifecycle filters
  document.querySelectorAll(".filter-pos").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.posFilter = btn.dataset.filter;
      document.querySelectorAll(".filter-pos").forEach((b) => (b.className = "btn btn-sm btn-ghost filter-pos"));
      btn.className = "btn btn-sm btn-primary filter-pos";
      loadPositions();
    });
  });

  // Action buttons
  document.getElementById("btnSync").addEventListener("click", async (e) => {
    const btn = e.currentTarget;
    btn.disabled = true;
    try {
      const res = await api("/api/sync", { method: "POST" });
      showToast(res.message || "Sync complete", res.status === "OK" ? "ok" : "err");
      await refreshAll();
    } catch (err) {
      showToast(err.message, "err");
    } finally {
      btn.disabled = false;
    }
  });

  const runStrategyHandler = async () => {
    closeConfirm();
    try {
      const run = await api("/api/runs/run", {
        method: "POST",
      });
      showToast(`Strategy run #${run.id}: ${run.notes || "Completed"}`, "ok");
      await refreshAll();
    } catch (err) {
      showToast(err.message, "err");
    }
  };

  document.getElementById("btnRunStrategy").addEventListener("click", () => {
    openConfirm(
      "Run Strategy",
      "Run ensemble inference now to generate updated target allocations and buy/sell suggestions?",
      runStrategyHandler
    );
  });

  document.getElementById("btnLogout").addEventListener("click", async () => {
    try {
      await api("/api/auth/logout", { method: "POST" });
    } catch (_err) {
      // Ignore logout errors and force login screen
    }
    if (state.chart) {
      state.chart.destroy();
      state.chart = null;
    }
    showLoginScreen();
  });

  document.getElementById("loginForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = document.getElementById("btnLogin");
    const errEl = document.getElementById("loginError");
    const pwd = document.getElementById("loginPassword").value;
    btn.disabled = true;
    errEl.classList.add("hidden");
    try {
      await api("/api/auth/login", {
        method: "POST",
        body: JSON.stringify({ password: pwd }),
      });
      showAppShell();
      await refreshAll();
    } catch (err) {
      errEl.textContent = err.message || "Invalid password";
      errEl.classList.remove("hidden");
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("modalCancel").addEventListener("click", closeConfirm);
  document.getElementById("modalConfirm").addEventListener("click", () => {
    if (state.pendingConfirm) state.pendingConfirm();
  });

  // Schedule form
  document.getElementById("scheduleForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const days = Array.from(document.querySelectorAll('input[name="days"]:checked')).map((c) => c.value);
    try {
      await api("/api/settings", {
        method: "PUT",
        body: JSON.stringify({
          schedule_days: days,
          schedule_time: document.getElementById("schedTime").value,
          schedule_timezone: document.getElementById("schedTz").value,
          min_adj_usd: Number(document.getElementById("minAdjUsd").value),
        }),
      });
      showToast("Strategy schedule settings updated", "ok");
      await refreshAll();
    } catch (err) {
      showToast(err.message, "err");
    }
  });

  // Questrade credentials form
  document.getElementById("questradeForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const res = await api("/api/settings", {
        method: "PUT",
        body: JSON.stringify({
          questrade_account_id: document.getElementById("qtAccountId").value,
          questrade_refresh_token: document.getElementById("qtRefreshToken").value,
        }),
      });
      document.getElementById("qtRefreshToken").value = "";
      if (res.token_verified === true) {
        showToast("Questrade token verified & rotated", "ok");
      } else if (res.token_verified === false) {
        showToast("Questrade token saved, but OAuth2 verification failed", "err");
      } else {
        showToast("Questrade account ID saved", "ok");
      }
      await refreshAll();
    } catch (err) {
      showToast(err.message, "err");
    }
  });

  // Email notifications form
  document.getElementById("notificationForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      await api("/api/settings", {
        method: "PUT",
        body: JSON.stringify({
          notification_email: document.getElementById("notifyEmail").value,
          notification_email_enabled: document.getElementById("notifyEmailEnabled").checked,
        }),
      });
      showToast("Notification email settings saved", "ok");
      await refreshAll();
    } catch (err) {
      showToast(err.message, "err");
    }
  });

  api("/api/auth/status")
    .then((res) => {
      if (res.authenticated) {
        showAppShell();
        return refreshAll();
      }
      showLoginScreen();
      return null;
    })
    .catch(() => showLoginScreen());
});
