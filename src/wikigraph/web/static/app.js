"use strict";

(() => {
  const SVG_NS = "http://www.w3.org/2000/svg";

  const state = {
    namespace: "default",
    wikiEnabled: false,
    query: "",
    overlapMode: "plausible",
    linkAxes: true,
    timeline: null,
    validPoints: [],
    knownPoints: [],
    validIndex: null, // null => live (Now)
    knownIndex: null, // null => live (Now)
    graphData: null,
    nodePositions: new Map(),
    manualNodeIds: new Set(),
    needsAutoFit: true,
    edgeLabelMode: "auto", // "auto" | "all" | "off"
    selectedEntityId: null,
    activeTab: "inspector",
    conflictFilter: "actionable",
    pan: { x: 0, y: 0 },
    zoom: 1,
    draggingNode: null,
    panning: null,
  };

  const els = {
    namespaceSelect: document.getElementById("namespace-select"),
    searchForm: document.getElementById("search-form"),
    queryInput: document.getElementById("query-input"),
    clearQueryBtn: document.getElementById("clear-query-btn"),
    completenessPill: document.getElementById("completeness-pill"),
    inboxJumpBtn: document.getElementById("inbox-jump-btn"),
    inboxBadge: document.getElementById("inbox-badge"),
    syncWikiBtn: document.getElementById("sync-wiki-btn"),
    graphMetrics: document.getElementById("graph-metrics"),
    canvasWrap: document.getElementById("canvas-wrap"),
    graphSvg: document.getElementById("graph-svg"),
    graphViewport: document.getElementById("graph-viewport"),
    graphEdges: document.getElementById("graph-edges"),
    graphNodes: document.getElementById("graph-nodes"),
    graphEmpty: document.getElementById("graph-empty"),
    graphEmptyTitle: document.getElementById("graph-empty-title"),
    graphEmptyBody: document.getElementById("graph-empty-body"),
    edgeLabelsBtn: document.getElementById("edge-labels-btn"),
    zoomInBtn: document.getElementById("zoom-in-btn"),
    zoomOutBtn: document.getElementById("zoom-out-btn"),
    zoomResetBtn: document.getElementById("zoom-reset-btn"),
    asOfReadout: document.getElementById("as-of-readout"),
    linkAxesCheckbox: document.getElementById("link-axes-checkbox"),
    resetNowBtn: document.getElementById("reset-now-btn"),
    validSlider: document.getElementById("valid-slider"),
    knownSlider: document.getElementById("known-slider"),
    validOutput: document.getElementById("valid-output"),
    knownOutput: document.getElementById("known-output"),
    milestonesStrip: document.getElementById("milestones-strip"),
    tabButtons: Array.from(document.querySelectorAll('[role="tab"]')),
    tabInboxCount: document.getElementById("tab-inbox-count"),
    panelInspector: document.getElementById("panel-inspector"),
    panelMarkdown: document.getElementById("panel-markdown"),
    panelInbox: document.getElementById("panel-inbox"),
    inspectorEmpty: document.getElementById("inspector-empty"),
    inspectorContent: document.getElementById("inspector-content"),
    markdownEmpty: document.getElementById("markdown-empty"),
    markdownContent: document.getElementById("markdown-content"),
    inboxList: document.getElementById("inbox-list"),
    conflictFilterBtns: Array.from(document.querySelectorAll("[data-conflict-filter]")),
    traceDialog: document.getElementById("claim-trace-dialog"),
    traceDialogTitle: document.getElementById("trace-dialog-title"),
    traceDialogBody: document.getElementById("trace-dialog-body"),
    toastRegion: document.getElementById("toast-region"),
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      node.setAttribute(k, String(v));
    }
    return node;
  }

  function showToast(message, isError = false) {
    const toast = el("div", isError ? "toast toast-error" : "toast", message);
    els.toastRegion.appendChild(toast);
    window.setTimeout(() => {
      toast.remove();
    }, 3600);
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (!resp.ok) {
      let detail = `Request failed (${resp.status})`;
      try {
        const body = await resp.json();
        if (body && body.detail) detail = String(body.detail);
      } catch (_err) {
        // Keep status message
      }
      throw new Error(detail);
    }
    return resp.json();
  }

  function formatShortTs(ts) {
    if (!ts) return "Now";
    if (ts.length >= 16) return `${ts.slice(0, 10)} ${ts.slice(11, 16)}Z`;
    return ts;
  }

  function formatTemporalSummary(temporal) {
    if (!temporal) return "valid: unspecified";
    const vf = temporal.valid_from;
    const vu = temporal.valid_until;
    const fmtBound = (b) => {
      if (!b || !b.raw) {
        return b && b.start ? b.start.slice(0, 10) : null;
      }
      return b.precision === "day" && b.start ? b.start.slice(0, 10) : b.raw;
    };
    const startStr = fmtBound(vf);
    const endStr = fmtBound(vu);
    let text = "valid: unspecified";
    if (startStr && endStr) text = `valid: ${startStr} -> ${endStr}`;
    else if (startStr) text = `valid: ${startStr} -> ongoing`;
    else if (endStr) text = `valid: unspecified -> ${endStr}`;
    else if (temporal.observed_at) text = `observed: ${temporal.observed_at.slice(0, 10)}`;
    if (temporal.certainty) text += ` (${temporal.certainty})`;
    return text;
  }

  function currentValidAt() {
    if (state.validIndex === null || state.validIndex >= state.validPoints.length) return null;
    return state.validPoints[state.validIndex] || null;
  }

  function currentKnownAt() {
    if (state.knownIndex === null || state.knownIndex >= state.knownPoints.length) return null;
    return state.knownPoints[state.knownIndex] || null;
  }

  function syncSliderCss(slider, labelText) {
    slider.style.setProperty("--attr-min", slider.min || "0");
    slider.style.setProperty("--attr-max", slider.max || "100");
    slider.style.setProperty("--control-value", slider.value);
    slider.setAttribute("aria-valuetext", labelText);
  }

  function updateTimeReadout() {
    const vAt = currentValidAt();
    const kAt = currentKnownAt();
    const vText = vAt ? formatShortTs(vAt) : "Now (live)";
    const kText = kAt ? formatShortTs(kAt) : "Now (live)";

    els.validOutput.textContent = vText;
    els.knownOutput.textContent = kText;
    syncSliderCss(els.validSlider, vText);
    syncSliderCss(els.knownSlider, kText);

    if (!vAt && !kAt) {
      els.asOfReadout.textContent = `Live state · overlap: ${state.overlapMode}`;
    } else {
      els.asOfReadout.textContent = `valid_at=${vAt ? vAt.slice(0, 10) : "now"} · known_at=${kAt ? kAt.slice(0, 10) : "now"} · ${state.overlapMode}`;
    }
  }

  function buildAxisPoints(rawPoints) {
    const unique = Array.from(new Set(rawPoints || [])).sort();
    return unique;
  }

  function setupSlidersFromTimeline(timeline) {
    state.timeline = timeline;
    state.validPoints = buildAxisPoints([
      ...(timeline.valid_axis_points || []),
      ...(timeline.known_axis_points || []),
    ]);
    state.knownPoints = buildAxisPoints(timeline.known_axis_points || []);

    // Last tick on each slider represents live "Now"
    const vMax = state.validPoints.length;
    const kMax = state.knownPoints.length;

    els.validSlider.min = "0";
    els.validSlider.max = String(Math.max(0, vMax));
    els.validSlider.value = String(vMax);
    els.validSlider.disabled = vMax === 0;

    els.knownSlider.min = "0";
    els.knownSlider.max = String(Math.max(0, kMax));
    els.knownSlider.value = String(kMax);
    els.knownSlider.disabled = kMax === 0;

    state.validIndex = null;
    state.knownIndex = null;
    updateTimeReadout();
    renderMilestones(timeline.milestones || []);
  }

  function renderMilestones(milestones) {
    els.milestonesStrip.replaceChildren();
    if (!milestones.length) return;

    const seen = new Set();
    for (const ms of milestones.slice(-14)) {
      const key = `${ms.date}:${ms.label}`;
      if (seen.has(key)) continue;
      seen.add(key);

      const btn = el("button", `milestone-btn kind-${ms.kind}`);
      btn.type = "button";
      btn.appendChild(el("span", "milestone-date", ms.date));
      btn.appendChild(el("span", "", ms.label));
      btn.addEventListener("click", () => {
        jumpToTimestamp(ms.timestamp, ms.axis);
      });
      els.milestonesStrip.appendChild(btn);
    }
  }

  function findClosestIndex(points, targetTs) {
    if (!points.length) return null;
    let bestIdx = 0;
    for (let i = 0; i < points.length; i += 1) {
      if (points[i] <= targetTs) bestIdx = i;
      else break;
    }
    return bestIdx;
  }

  function jumpToTimestamp(ts, axis) {
    if (axis === "valid" || state.linkAxes || axis === "both") {
      const idx = findClosestIndex(state.validPoints, ts);
      if (idx !== null) {
        state.validIndex = idx;
        els.validSlider.value = String(idx);
      }
    }
    if (axis === "known" || state.linkAxes || axis === "both") {
      const idx = findClosestIndex(state.knownPoints, ts);
      if (idx !== null) {
        state.knownIndex = idx;
        els.knownSlider.value = String(idx);
      }
    }
    updateTimeReadout();
    refreshGraphAndSelection();
  }

  function switchTab(tabId) {
    state.activeTab = tabId;
    for (const btn of els.tabButtons) {
      const active = btn.id === `tab-${tabId}`;
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
    els.panelInspector.hidden = tabId !== "inspector";
    els.panelMarkdown.hidden = tabId !== "markdown";
    els.panelInbox.hidden = tabId !== "inbox";
    if (tabId === "inbox") {
      loadConflicts();
    }
  }

  function applyViewportTransform() {
    els.graphViewport.setAttribute(
      "transform",
      `translate(${state.pan.x.toFixed(2)}, ${state.pan.y.toFixed(2)}) scale(${state.zoom.toFixed(3)})`
    );
  }

  function nodeRadius(node) {
    return Math.min(28, 16 + Math.min(node.degree || 0, 6) * 1.6);
  }

  function nodeBoxHalfExtents(node) {
    const r = nodeRadius(node);
    const nameLen = (node.canonical_name || "").length;
    const typeLen = (node.entity_type || "").length;
    const labelW = Math.max(96, Math.min(210, Math.max(nameLen * 7.4, typeLen * 6.2) + 28));
    return {
      r,
      hw: Math.max(r + 14, labelW / 2 + 10),
      topH: r + 14,
      botH: r + 40,
    };
  }

  function rectsOverlap(a, b, pad = 0) {
    return !(
      a.x2 + pad <= b.x1 ||
      b.x2 + pad <= a.x1 ||
      a.y2 + pad <= b.y1 ||
      b.y2 + pad <= a.y1
    );
  }

  function resolveNodeOverlaps(nodes, positions) {
    if (nodes.length <= 1) return;
    const boxes = nodes.map((node) => ({
      id: node.id,
      pinned: state.manualNodeIds.has(node.id),
      ...nodeBoxHalfExtents(node),
    }));

    for (let iter = 0; iter < 55; iter += 1) {
      let moved = false;
      for (let i = 0; i < boxes.length; i += 1) {
        const a = boxes[i];
        const pa = positions.get(a.id);
        if (!pa) continue;
        for (let j = i + 1; j < boxes.length; j += 1) {
          const b = boxes[j];
          const pb = positions.get(b.id);
          if (!pb) continue;
          if (a.pinned && b.pinned) continue;

          const minDx = a.hw + b.hw;
          const minDy = (a.botH + b.topH + a.topH + b.botH) / 2;
          let dx = pa.x - pb.x;
          let dy = pa.y - pb.y;

          const overlapX = minDx - Math.abs(dx);
          const overlapY = minDy - Math.abs(dy);
          if (overlapX > 0 && overlapY > 0) {
            if (Math.abs(dx) < 0.01 && Math.abs(dy) < 0.01) {
              const angle = ((i * 37 + j * 53) % 360) * (Math.PI / 180);
              dx = Math.cos(angle);
              dy = Math.sin(angle);
            }
            // Push apart along the shallower overlap axis with gentle diagonal damping
            let shiftX = 0;
            let shiftY = 0;
            if (overlapX < overlapY) {
              shiftX = (dx >= 0 ? 1 : -1) * (overlapX + 4);
              shiftY = (dy >= 0 ? 1 : -1) * Math.min(overlapY * 0.12, 8);
            } else {
              shiftY = (dy >= 0 ? 1 : -1) * (overlapY + 4);
              shiftX = (dx >= 0 ? 1 : -1) * Math.min(overlapX * 0.12, 8);
            }

            if (a.pinned) {
              pb.x -= shiftX;
              pb.y -= shiftY;
            } else if (b.pinned) {
              pa.x += shiftX;
              pa.y += shiftY;
            } else {
              pa.x += shiftX * 0.52;
              pa.y += shiftY * 0.52;
              pb.x -= shiftX * 0.52;
              pb.y -= shiftY * 0.52;
            }
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
  }

  function fitGraphToView(nodes) {
    if (!nodes || !nodes.length) {
      state.zoom = 1;
      state.pan = { x: 0, y: 0 };
      applyViewportTransform();
      return;
    }
    const rect = els.canvasWrap.getBoundingClientRect();
    const viewW = Math.max(rect.width || 760, 320);
    const viewH = Math.max(rect.height || 460, 260);

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;

    for (const node of nodes) {
      const p = state.nodePositions.get(node.id);
      if (!p) continue;
      const ext = nodeBoxHalfExtents(node);
      minX = Math.min(minX, p.x - ext.hw);
      maxX = Math.max(maxX, p.x + ext.hw);
      minY = Math.min(minY, p.y - ext.topH);
      maxY = Math.max(maxY, p.y + ext.botH);
    }

    if (!Number.isFinite(minX)) return;
    const pad = 28;
    const contentW = Math.max(maxX - minX, 140);
    const contentH = Math.max(maxY - minY, 100);
    const scaleX = (viewW - pad * 2) / contentW;
    const scaleY = (viewH - pad * 2) / contentH;
    const zoom = Math.max(0.22, Math.min(1.15, Math.min(scaleX, scaleY)));

    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    state.zoom = zoom;
    state.pan = {
      x: viewW / 2 - cx * zoom,
      y: viewH / 2 - cy * zoom,
    };
    applyViewportTransform();
  }

  function truncateLabel(text, maxLen = 28) {
    if (!text || text.length <= maxLen) return text || "";
    return `${text.slice(0, maxLen - 1)}…`;
  }

  function renderGraph(data) {
    state.graphData = data;
    const rect = els.canvasWrap.getBoundingClientRect();
    const width = Math.max(rect.width || 760, 420);
    const height = Math.max(rect.height || 460, 320);

    // Update topbar & metrics
    const comp = data.epistemic_summary ? data.epistemic_summary.completeness : "insufficient";
    els.completenessPill.textContent = `Completeness: ${comp}`;
    els.completenessPill.className = `pill pill-${comp}`;

    const stats = data.graph_stats || {};
    els.graphMetrics.textContent =
      `${stats.node_count || 0} entities · ${stats.edge_count || 0} relations · ` +
      `${stats.total_matched_claims || 0} grounded claims · ${stats.connected_components || 0} components`;

    const openInbox = stats.open_inbox_conflicts || 0;
    els.inboxBadge.textContent = String(openInbox);
    els.tabInboxCount.textContent = String(openInbox);
    els.inboxBadge.classList.toggle("has-open", openInbox > 0);
    els.tabInboxCount.classList.toggle("has-open", openInbox > 0);

    const nodes = data.nodes || [];
    const edges = data.edges || [];

    // Scale virtual canvas proportionally to entity count so dense graphs never crush together
    const n = nodes.length;
    const worldW = Math.max(width * 1.05, Math.ceil(Math.sqrt(Math.max(n, 1)) * 285));
    const worldH = Math.max(height * 1.05, Math.ceil(Math.sqrt(Math.max(n, 1)) * 210));

    // Preserve user-dragged or existing coordinates across time-travel steps; de-overlap new layouts
    const nextPositions = new Map();
    let hasNewNodes = false;
    for (const node of nodes) {
      const existing = state.nodePositions.get(node.id);
      if (existing) {
        nextPositions.set(node.id, existing);
      } else {
        hasNewNodes = true;
        nextPositions.set(node.id, {
          x: node.x * worldW,
          y: node.y * worldH,
        });
      }
    }
    if (hasNewNodes && !state.draggingNode) {
      resolveNodeOverlaps(nodes, nextPositions);
    }
    state.nodePositions = nextPositions;

    els.graphEdges.replaceChildren();
    els.graphNodes.replaceChildren();

    if (!nodes.length) {
      els.graphEmpty.hidden = false;
      return;
    }
    els.graphEmpty.hidden = true;

    // Build focus set when an entity is selected
    const selectedId = state.selectedEntityId;
    const hasActiveSelection =
      Boolean(selectedId) && nodes.some((nd) => nd.id === selectedId);
    const focusedNodeIds = new Set();
    const focusedEdgeIds = new Set();
    if (hasActiveSelection) {
      focusedNodeIds.add(selectedId);
      for (const edge of edges) {
        if (edge.source === selectedId || edge.target === selectedId) {
          focusedEdgeIds.add(edge.claim_id);
          focusedNodeIds.add(edge.source);
          focusedNodeIds.add(edge.target);
        }
      }
    }

    // Collect node bounding boxes so edge labels avoid sitting on top of nodes
    const nodeBoxById = new Map();
    const obstacleBoxes = [];
    for (const node of nodes) {
      const p = state.nodePositions.get(node.id);
      if (!p) continue;
      const ext = nodeBoxHalfExtents(node);
      const box = {
        x1: p.x - ext.hw * 0.88,
        y1: p.y - ext.topH,
        x2: p.x + ext.hw * 0.88,
        y2: p.y + ext.botH,
      };
      nodeBoxById.set(node.id, ext);
      obstacleBoxes.push(box);
    }

    // Group parallel edges between same (source, target) to fan curves cleanly
    const pairCounts = new Map();
    const sourceSpokeCounts = new Map();
    for (const edge of edges) {
      const pairKey = `${edge.source}::${edge.target}`;
      pairCounts.set(pairKey, (pairCounts.get(pairKey) || 0) + 1);
      sourceSpokeCounts.set(edge.source, (sourceSpokeCounts.get(edge.source) || 0) + 1);
    }
    const pairSeen = new Map();
    const sourceSpokeSeen = new Map();

    // Prioritize selected & disputed edge labels so they win label slots first
    const preparedEdges = edges.map((edge) => {
      const pairKey = `${edge.source}::${edge.target}`;
      const totalInPair = pairCounts.get(pairKey) || 1;
      const idxInPair = pairSeen.get(pairKey) || 0;
      pairSeen.set(pairKey, idxInPair + 1);

      const spokeIdx = sourceSpokeSeen.get(edge.source) || 0;
      sourceSpokeSeen.set(edge.source, spokeIdx + 1);
      const spokeTotal = sourceSpokeCounts.get(edge.source) || 1;

      const isFocused = focusedEdgeIds.has(edge.claim_id);
      const isDisputed = edge.status === "disputed" || edge.has_conflict;
      const priority = (isFocused ? 4 : 0) + (isDisputed ? 2 : 0);

      return { edge, idxInPair, totalInPair, spokeIdx, spokeTotal, isFocused, isDisputed, priority };
    });

    const placedLabelBoxes = [];
    const labelVisibility = new Map();
    const sortedForLabels = [...preparedEdges].sort((a, b) => b.priority - a.priority);
    const denseEdgeGraph = edges.length > 18;

    for (const item of sortedForLabels) {
      const { edge, idxInPair, totalInPair, spokeIdx, spokeTotal, isFocused, isDisputed } = item;
      const p1 = state.nodePositions.get(edge.source);
      const p2 = state.nodePositions.get(edge.target);
      if (!p1 || !p2) continue;

      const r1 = (nodeBoxById.get(edge.source) || { r: 22 }).r;
      const r2 = (nodeBoxById.get(edge.target) || { r: 22 }).r;
      const geom = computeEdgeGeometry(p1, p2, idxInPair, totalInPair, spokeIdx, spokeTotal, r1, r2);
      item.geom = geom;

      const qualKeys = Object.keys(edge.qualifiers || {});
      const fullLabel = qualKeys.length
        ? `${edge.predicate} [${qualKeys.map((k) => `${k}=${edge.qualifiers[k]}`).join(",")}]`
        : edge.predicate;
      const shortLabel = truncateLabel(fullLabel, 28);
      const approxW = Math.min(200, shortLabel.length * 6.3 + 12);
      item.fullLabel = fullLabel;
      item.shortLabel = shortLabel;
      item.approxW = approxW;

      if (state.edgeLabelMode === "off") {
        labelVisibility.set(edge.claim_id, false);
        continue;
      }
      if (state.edgeLabelMode === "all") {
        labelVisibility.set(edge.claim_id, true);
        continue;
      }

      // Auto mode: always show focused labels; otherwise place only when collision-free
      const box = {
        x1: geom.labelX - approxW / 2,
        y1: geom.labelY - 9,
        x2: geom.labelX + approxW / 2,
        y2: geom.labelY + 9,
      };
      const hitsLabel = placedLabelBoxes.some((b) => rectsOverlap(box, b, 4));
      const hitsNode = obstacleBoxes.some((b) => rectsOverlap(box, b, 2));

      if (isFocused || (!hitsLabel && !hitsNode && (!denseEdgeGraph || isDisputed || placedLabelBoxes.length < 18))) {
        placedLabelBoxes.push(box);
        labelVisibility.set(edge.claim_id, true);
      } else {
        labelVisibility.set(edge.claim_id, false);
      }
    }

    for (const item of preparedEdges) {
      const { edge, geom, fullLabel, shortLabel, approxW, isFocused, isDisputed } = item;
      if (!geom) continue;

      const edgeClasses = ["graph-edge"];
      if (!labelVisibility.get(edge.claim_id)) edgeClasses.push("label-hidden");
      if (hasActiveSelection) {
        edgeClasses.push(isFocused ? "is-focused" : "is-dimmed");
      }

      const g = svgEl("g", { class: edgeClasses.join(" "), "data-claim-id": edge.claim_id });
      const titleEl = svgEl("title", {});
      titleEl.textContent = `${edge.source_name} — ${fullLabel} -> ${edge.target_name}`;
      g.appendChild(titleEl);

      const statusClass = isDisputed
        ? "is-disputed"
        : edge.status === "superseded"
          ? "is-superseded"
          : "is-active";
      const markerId =
        statusClass === "is-disputed"
          ? "arrow-disputed"
          : statusClass === "is-superseded"
            ? "arrow-superseded"
            : "arrow-active";

      const hit = svgEl("path", { d: geom.d, class: "edge-hit" });
      const path = svgEl("path", {
        d: geom.d,
        class: `edge-path ${statusClass}`,
        "marker-end": `url(#${markerId})`,
      });

      const rectBg = svgEl("rect", {
        x: geom.labelX - approxW / 2,
        y: geom.labelY - 9,
        width: approxW,
        height: 17,
        rx: 3,
        class: "edge-label-bg",
      });
      const text = svgEl("text", {
        x: geom.labelX,
        y: geom.labelY + 3,
        "text-anchor": "middle",
        class: "edge-label",
      });
      text.textContent = shortLabel;

      const openTrace = (ev) => {
        ev.stopPropagation();
        openClaimTraceDialog(edge.claim_id);
      };
      hit.addEventListener("click", openTrace);
      path.addEventListener("click", openTrace);

      g.append(hit, path, rectBg, text);
      els.graphEdges.appendChild(g);
    }

    for (const node of nodes) {
      const pos = state.nodePositions.get(node.id);
      if (!pos) continue;
      const radius = nodeRadius(node);
      const classes = ["graph-node"];
      if (node.has_open_conflict) classes.push("has-conflict");
      if (node.id === state.selectedEntityId) classes.push("is-selected");
      if (hasActiveSelection && !focusedNodeIds.has(node.id)) classes.push("is-dimmed");

      const g = svgEl("g", {
        class: classes.join(" "),
        transform: `translate(${pos.x.toFixed(1)}, ${pos.y.toFixed(1)})`,
        "data-entity-id": node.id,
        tabindex: "0",
        role: "button",
        "aria-label": `${node.canonical_name} (${node.entity_type})`,
      });

      if (node.literal_claims && node.literal_claims.length > 0) {
        g.appendChild(svgEl("circle", { r: radius + 4, class: "node-type-ring" }));
      }
      g.appendChild(svgEl("circle", { r: radius, class: "node-circle" }));

      const label = svgEl("text", {
        x: 0,
        y: radius + 16,
        "text-anchor": "middle",
        class: "node-label",
      });
      label.textContent = node.canonical_name;

      const sub = svgEl("text", {
        x: 0,
        y: radius + 29,
        "text-anchor": "middle",
        class: "node-sublabel",
      });
      sub.textContent = node.entity_type;

      g.append(label, sub);

      g.addEventListener("pointerdown", (ev) => {
        ev.stopPropagation();
        state.draggingNode = {
          id: node.id,
          startClientX: ev.clientX,
          startClientY: ev.clientY,
          origX: pos.x,
          origY: pos.y,
          moved: false,
        };
      });

      g.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          selectEntity(node.id);
        }
      });

      els.graphNodes.appendChild(g);
    }

    if (state.needsAutoFit) {
      state.needsAutoFit = false;
      fitGraphToView(nodes);
    } else {
      applyViewportTransform();
    }
  }

  function computeEdgeGeometry(
    p1,
    p2,
    idxInPair,
    totalInPair,
    spokeIdx = 0,
    spokeTotal = 1,
    r1 = 22,
    r2 = 22
  ) {
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    const dist = Math.hypot(dx, dy) || 1;
    const sx = p1.x + (dx / dist) * (r1 + 4);
    const sy = p1.y + (dy / dist) * (r1 + 4);
    const ex = p2.x - (dx / dist) * (r2 + 8);
    const ey = p2.y - (dy / dist) * (r2 + 8);

    // Stagger label positions along high-degree hub spokes so labels don't cluster at one ring
    const tPattern = [0.5, 0.38, 0.64];
    const t = spokeTotal > 4 ? tPattern[spokeIdx % tPattern.length] : 0.5;

    if (totalInPair === 1) {
      return {
        d: `M ${sx.toFixed(1)} ${sy.toFixed(1)} L ${ex.toFixed(1)} ${ey.toFixed(1)}`,
        labelX: sx + (ex - sx) * t,
        labelY: sy + (ey - sy) * t - 6,
      };
    }

    const offsetStep = 40;
    const curveOffset = (idxInPair - (totalInPair - 1) / 2) * offsetStep;
    const nx = -dy / dist;
    const ny = dx / dist;
    const cx = (sx + ex) / 2 + nx * curveOffset;
    const cy = (sy + ey) / 2 + ny * curveOffset;

    const u = 1 - t;
    return {
      d: `M ${sx.toFixed(1)} ${sy.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`,
      labelX: u * u * sx + 2 * u * t * cx + t * t * ex,
      labelY: u * u * sy + 2 * u * t * cy + t * t * ey,
    };
  }

  function renderClaimCard(claim) {
    const card = el("article", `claim-item status-${claim.status}`);

    const head = el("div", "claim-head");
    head.appendChild(el("span", "predicate-code", `${claim.predicate} -> ${claim.object.value}`));

    const badges = el("div", "claim-badges");
    badges.appendChild(el("span", `mini-tag tag-${claim.status}`, claim.status));
    if (claim.temporal && claim.temporal.certainty) {
      badges.appendChild(
        el("span", `mini-tag tag-${claim.temporal.certainty}`, claim.temporal.certainty)
      );
    }
    for (const [k, v] of Object.entries(claim.qualifiers || {})) {
      badges.appendChild(el("span", "mini-tag", `${k}=${v}`));
    }
    head.appendChild(badges);
    card.appendChild(head);

    card.appendChild(el("p", "claim-statement", claim.statement));
    card.appendChild(
      el(
        "div",
        "claim-meta-line",
        `${formatTemporalSummary(claim.temporal)} · conf ${Number(claim.confidence).toFixed(2)} · ${claim.claim_id}`
      )
    );

    if (claim.evidence && claim.evidence.length > 0) {
      const evList = el("div", "evidence-list");
      for (const ev of claim.evidence) {
        const quote = el("blockquote", "evidence-quote");
        quote.appendChild(el("p", "", `"${ev.excerpt}"`));
        const loc =
          ev.line_start !== null && ev.line_start !== undefined
            ? `line ${ev.line_start}`
            : `chars ${ev.char_start}-${ev.char_end}`;
        quote.appendChild(
          el("footer", "", `${ev.uri} (${ev.source_type}, ${loc}) · ${ev.evidence_span_id}`)
        );
        evList.appendChild(quote);
      }
      card.appendChild(evList);
    }

    const actions = el("div", "claim-actions");
    const traceBtn = el("button", "btn btn-ghost btn-sm", "Trace provenance");
    traceBtn.type = "button";
    traceBtn.addEventListener("click", () => openClaimTraceDialog(claim.claim_id));
    actions.appendChild(traceBtn);
    card.appendChild(actions);

    return card;
  }

  async function selectEntity(entityId) {
    state.selectedEntityId = entityId;
    if (state.graphData) {
      renderGraph(state.graphData);
    }

    const params = new URLSearchParams({
      namespace: state.namespace,
      overlap_mode: state.overlapMode,
    });
    const vAt = currentValidAt();
    const kAt = currentKnownAt();
    if (vAt) params.set("valid_at", vAt);
    if (kAt) params.set("known_at", kAt);

    try {
      const data = await apiFetch(`/api/entities/${encodeURIComponent(entityId)}?${params}`);
      renderEntityInspector(data);
      renderEntityMarkdown(data);
      if (state.activeTab === "inbox") {
        switchTab("inspector");
      }
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function renderEntityInspector(data) {
    els.inspectorEmpty.hidden = true;
    els.inspectorContent.hidden = false;
    els.inspectorContent.replaceChildren();

    const header = el("div", "entity-header");
    const titleRow = el("div", "entity-title-row");
    titleRow.appendChild(el("h2", "entity-title", data.entity.canonical_name));
    titleRow.appendChild(el("span", "entity-type-tag", data.entity.entity_type));
    header.appendChild(titleRow);

    if (data.aliases && data.aliases.length > 1) {
      header.appendChild(el("div", "entity-aliases", `Aliases: ${data.aliases.join(", ")}`));
    }
    els.inspectorContent.appendChild(header);

    // Outgoing grounded claims at current (valid_at, known_at)
    els.inspectorContent.appendChild(
      el("h3", "section-heading", `Grounded claims (${data.outgoing_claims.length})`)
    );
    if (!data.outgoing_claims.length) {
      els.inspectorContent.appendChild(
        el("p", "placeholder-copy", "No outgoing claims valid at this timestamp.")
      );
    } else {
      for (const c of data.outgoing_claims) {
        els.inspectorContent.appendChild(renderClaimCard(c));
      }
    }

    // Incoming references
    if (data.incoming_claims && data.incoming_claims.length > 0) {
      els.inspectorContent.appendChild(
        el("h3", "section-heading", `Incoming references (${data.incoming_claims.length})`)
      );
      for (const c of data.incoming_claims) {
        const card = renderClaimCard(c);
        els.inspectorContent.appendChild(card);
      }
    }

    // Pending unverified observations
    if (data.observations && data.observations.length > 0) {
      els.inspectorContent.appendChild(
        el("h3", "section-heading", `Pending observations (${data.observations.length})`)
      );
      for (const obs of data.observations) {
        const item = el("div", "claim-item");
        item.appendChild(el("div", "predicate-code", `${obs.predicate} -> ${obs.object_text}`));
        item.appendChild(el("p", "claim-statement", obs.statement));
        item.appendChild(
          el("div", "claim-meta-line", `unverified · confidence ${Number(obs.confidence).toFixed(2)}`)
        );
        els.inspectorContent.appendChild(item);
      }
    }

    // Full entity timeline history
    if (data.history && data.history.length > 0) {
      els.inspectorContent.appendChild(
        el("h3", "section-heading", `Chronological ledger (${data.history.length})`)
      );
      for (const entry of data.history) {
        const row = el("div", "claim-item status-" + entry.status);
        const top = el("div", "claim-head");
        const objLabel = (entry.object && entry.object.value) || "";
        top.appendChild(el("span", "predicate-code", `${entry.predicate} -> ${objLabel}`));
        top.appendChild(el("span", `mini-tag tag-${entry.status}`, entry.status));
        row.appendChild(top);
        row.appendChild(el("p", "claim-statement", entry.statement));
        row.appendChild(
          el(
            "div",
            "claim-meta-line",
            `recorded ${formatShortTs(entry.system_from)} · ${entry.claim_id}`
          )
        );
        els.inspectorContent.appendChild(row);
      }
    }
  }

  function renderEntityMarkdown(data) {
    els.markdownEmpty.hidden = true;
    els.markdownContent.hidden = false;
    els.markdownContent.replaceChildren();

    const bar = el("div", "md-header-bar");
    bar.appendChild(el("span", "md-path", data.rel_path));
    const copyBtn = el("button", "btn btn-secondary btn-sm", "Copy Markdown");
    copyBtn.type = "button";
    copyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(data.markdown);
        showToast("Copied Markdown to clipboard");
      } catch (_err) {
        showToast("Clipboard unavailable in this browser context", true);
      }
    });
    bar.appendChild(copyBtn);

    const pre = el("pre", "md-source", data.markdown);
    els.markdownContent.append(bar, pre);
  }

  async function openClaimTraceDialog(claimId) {
    try {
      const data = await apiFetch(`/api/claims/${encodeURIComponent(claimId)}`);
      els.traceDialogTitle.textContent = `Trace ${data.claim.id}`;
      els.traceDialogBody.replaceChildren();

      els.traceDialogBody.appendChild(el("p", "claim-statement", data.claim.statement));
      els.traceDialogBody.appendChild(
        el(
          "div",
          "claim-meta-line",
          `predicate: ${data.claim.predicate} · kind: ${data.claim.kind} · status: ${data.current_version.status} · domain: ${data.claim.domain_category}`
        )
      );

      // Verbatim evidence
      els.traceDialogBody.appendChild(
        el("h2", "section-heading", `Verbatim evidence (${data.evidence.length})`)
      );
      const evList = el("div", "evidence-list");
      for (const ev of data.evidence) {
        const quote = el("blockquote", "evidence-quote");
        quote.appendChild(el("p", "", `"${ev.excerpt}"`));
        quote.appendChild(
          el(
            "footer",
            "",
            `${ev.uri} (${ev.source_type}) · chars ${ev.char_start}-${ev.char_end} · ${ev.evidence_span_id}`
          )
        );
        evList.appendChild(quote);
      }
      if (!data.evidence.length) {
        evList.appendChild(el("p", "placeholder-copy", "Derived via parent claims (inferred)."));
      }
      els.traceDialogBody.appendChild(evList);

      // Bi-temporal version history table
      els.traceDialogBody.appendChild(
        el("h2", "section-heading", `Bi-temporal versions (${data.version_history.length})`)
      );
      const table = el("table", "version-table");
      const thead = el("thead");
      const hrow = el("tr");
      for (const col of ["Ver", "Status", "Valid from", "Valid until", "System interval"]) {
        hrow.appendChild(el("th", "", col));
      }
      thead.appendChild(hrow);
      table.appendChild(thead);

      const tbody = el("tbody");
      for (const ver of data.version_history) {
        const tr = el("tr");
        tr.appendChild(el("td", "", `v${ver.version_no}`));
        tr.appendChild(el("td", "", ver.status));
        tr.appendChild(
          el("td", "", (ver.valid_from && ver.valid_from.raw_expression) || "unspecified")
        );
        tr.appendChild(
          el("td", "", (ver.valid_until && ver.valid_until.raw_expression) || "ongoing")
        );
        const sysEnd = ver.system_until ? formatShortTs(ver.system_until) : "current";
        tr.appendChild(el("td", "", `${formatShortTs(ver.system_from)} -> ${sysEnd}`));
        tbody.appendChild(tr);
      }
      table.appendChild(tbody);
      els.traceDialogBody.appendChild(table);

      // Audit events
      if (data.events && data.events.length > 0) {
        els.traceDialogBody.appendChild(
          el("h2", "section-heading", `Audit trail (${data.events.length})`)
        );
        for (const ev of data.events) {
          els.traceDialogBody.appendChild(
            el(
              "div",
              "claim-meta-line",
              `${formatShortTs(ev.recorded_at)} · ${ev.event_type} by ${ev.actor_type}:${ev.actor_id}`
            )
          );
        }
      }

      els.traceDialog.showModal();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function loadConflicts() {
    const params = new URLSearchParams({
      namespace: state.namespace,
      status: state.conflictFilter,
    });
    const kAt = currentKnownAt();
    if (kAt) params.set("known_at", kAt);

    try {
      const data = await apiFetch(`/api/conflicts?${params}`);
      const openCount = (data.counts.open || 0) + (data.counts.proposed || 0);
      els.inboxBadge.textContent = String(openCount);
      els.tabInboxCount.textContent = String(openCount);
      els.inboxBadge.classList.toggle("has-open", openCount > 0);
      els.tabInboxCount.classList.toggle("has-open", openCount > 0);
      renderConflicts(data.conflicts || []);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function renderConflicts(conflicts) {
    els.inboxList.replaceChildren();
    if (!conflicts.length) {
      const box = el("div", "panel-placeholder");
      box.appendChild(el("p", "placeholder-title", "No conflicts in this filter"));
      box.appendChild(
        el(
          "p",
          "placeholder-copy",
          "Every scoped predicate in this namespace currently agrees or has already been resolved."
        )
      );
      els.inboxList.appendChild(box);
      return;
    }

    for (const cnf of conflicts) {
      const card = el("article", `conflict-card status-${cnf.status}`);

      const head = el("div", "conflict-head");
      head.appendChild(el("span", "predicate-code", `${cnf.conflict_type} · ${cnf.conflict_id}`));
      const badges = el("div", "claim-badges");
      badges.appendChild(el("span", `mini-tag tag-${cnf.status === "open" ? "disputed" : "active"}`, cnf.status));
      badges.appendChild(el("span", "mini-tag", `severity: ${cnf.severity}`));
      head.appendChild(badges);
      card.appendChild(head);

      card.appendChild(el("p", "conflict-summary", cnf.summary));

      if (cnf.proposed_resolution) {
        const pr = cnf.proposed_resolution;
        const banner = el(
          "div",
          "proposal-banner",
          `Proposed by ${cnf.proposed_by || pr.proposed_by || "agent"}: ${pr.action}` +
            (pr.winner_claim_id ? ` (winner: ${pr.winner_claim_id})` : "") +
            (pr.rationale ? ` — ${pr.rationale}` : "")
        );
        card.appendChild(banner);
      }

      const contendersWrap = el("div", "contender-list");
      const noteInput = el("input", "resolution-note-input");
      noteInput.type = "text";
      noteInput.placeholder = "Resolution note (audit trail)...";
      noteInput.setAttribute("aria-label", `Resolution note for ${cnf.conflict_id}`);

      const isActionable = cnf.status === "open" || cnf.status === "proposed";

      for (const ct of cnf.contenders || []) {
        const box = el("div", "contender-box");
        const top = el("div", "contender-top");
        top.appendChild(
          el("span", "predicate-code", `${ct.subject.canonical_name} · ${ct.predicate} -> ${ct.object.value}`)
        );
        top.appendChild(el("span", "mini-tag", `authority ${ct.max_authority_weight}`));
        box.appendChild(top);

        box.appendChild(el("p", "claim-statement", ct.statement));
        box.appendChild(
          el("div", "claim-meta-line", `${formatTemporalSummary(ct.temporal)} · ${ct.claim_id}`)
        );

        for (const ev of ct.evidence || []) {
          const quote = el("blockquote", "evidence-quote");
          quote.appendChild(el("p", "", `"${ev.excerpt}"`));
          quote.appendChild(
            el("footer", "", `${ev.uri} (${ev.source_type}, weight ${ev.authority_weight})`)
          );
          box.appendChild(quote);
        }

        if (isActionable) {
          const row = el("div", "contender-actions");
          const winBtn = el("button", "btn btn-primary btn-sm", "Accept this claim");
          winBtn.type = "button";
          winBtn.addEventListener("click", () => {
            resolveConflict(cnf.conflict_id, "accept_winner", ct.claim_id, noteInput.value);
          });
          row.appendChild(winBtn);
          box.appendChild(row);
        }

        contendersWrap.appendChild(box);
      }
      card.appendChild(contendersWrap);

      if (isActionable) {
        const controls = el("div", "resolution-controls");
        controls.appendChild(noteInput);

        const btnRow = el("div", "resolution-btn-row");
        const coexistBtn = el("button", "btn btn-secondary btn-sm", "Coexist / Refine");
        coexistBtn.type = "button";
        coexistBtn.addEventListener("click", () =>
          resolveConflict(cnf.conflict_id, "coexist_refine", null, noteInput.value)
        );

        const retractBtn = el("button", "btn btn-danger btn-sm", "Retract all");
        retractBtn.type = "button";
        retractBtn.addEventListener("click", () =>
          resolveConflict(cnf.conflict_id, "retract_all", null, noteInput.value)
        );

        const dismissBtn = el("button", "btn btn-ghost btn-sm", "Dismiss");
        dismissBtn.type = "button";
        dismissBtn.addEventListener("click", () =>
          resolveConflict(cnf.conflict_id, "dismiss", null, noteInput.value)
        );

        btnRow.append(coexistBtn, retractBtn, dismissBtn);
        controls.appendChild(btnRow);
        card.appendChild(controls);
      } else if (cnf.resolved_at) {
        card.appendChild(
          el(
            "div",
            "claim-meta-line",
            `Resolved by ${cnf.resolved_by || "human"} on ${formatShortTs(cnf.resolved_at)}` +
              (cnf.resolution_note ? ` — ${cnf.resolution_note}` : "")
          )
        );
      }

      els.inboxList.appendChild(card);
    }
  }

  async function resolveConflict(conflictId, action, winnerClaimId, note) {
    try {
      const payload = {
        action,
        winner_claim_id: winnerClaimId,
        resolved_by: "observatory-human",
        resolution_note: (note || "").trim(),
      };
      const result = await apiFetch(`/api/conflicts/${encodeURIComponent(conflictId)}/resolve`, {
        method: "POST",
        body: JSON.stringify(payload),
      });

      const wikiExport = result.wiki_export;
      const wikiMsg = wikiExport
        ? ` · Wiki synced (${wikiExport.written_files.length} updated)`
        : "";
      showToast(`Conflict ${conflictId} ${result.resolution.status}${wikiMsg}`);

      await refreshAllForNamespace({ keepSelection: true });
      await loadConflicts();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function loadGraph() {
    const params = new URLSearchParams({
      namespace: state.namespace,
      overlap_mode: state.overlapMode,
    });
    const vAt = currentValidAt();
    const kAt = currentKnownAt();
    if (vAt) params.set("valid_at", vAt);
    if (kAt) params.set("known_at", kAt);
    if (state.query) params.set("query", state.query);

    const data = await apiFetch(`/api/graph?${params}`);
    renderGraph(data);
    return data;
  }

  async function refreshGraphAndSelection() {
    try {
      const data = await loadGraph();
      if (state.selectedEntityId) {
        const stillPresent = (data.nodes || []).some((n) => n.id === state.selectedEntityId);
        if (stillPresent) {
          await selectEntity(state.selectedEntityId);
        }
      }
      if (state.activeTab === "inbox") {
        await loadConflicts();
      }
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function refreshAllForNamespace({ keepSelection = false } = {}) {
    if (!keepSelection) {
      state.selectedEntityId = null;
      state.nodePositions.clear();
      state.manualNodeIds.clear();
      state.needsAutoFit = true;
      els.inspectorContent.hidden = true;
      els.inspectorEmpty.hidden = false;
      els.markdownContent.hidden = true;
      els.markdownEmpty.hidden = false;
    }

    const timeline = await apiFetch(
      `/api/timeline-bounds?namespace=${encodeURIComponent(state.namespace)}`
    );
    setupSlidersFromTimeline(timeline);
    await refreshGraphAndSelection();
  }

  function wireInteractions() {
    // Namespace switch
    els.namespaceSelect.addEventListener("change", () => {
      state.namespace = els.namespaceSelect.value;
      state.pan = { x: 0, y: 0 };
      state.zoom = 1;
      state.needsAutoFit = true;
      refreshAllForNamespace({ keepSelection: false }).catch((err) => showToast(err.message, true));
    });

    // Search filter
    els.searchForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      state.query = els.queryInput.value.trim();
      els.clearQueryBtn.hidden = !state.query;
      state.nodePositions.clear();
      state.manualNodeIds.clear();
      state.needsAutoFit = true;
      refreshGraphAndSelection();
    });

    els.clearQueryBtn.addEventListener("click", () => {
      els.queryInput.value = "";
      state.query = "";
      els.clearQueryBtn.hidden = true;
      state.nodePositions.clear();
      state.manualNodeIds.clear();
      state.needsAutoFit = true;
      refreshGraphAndSelection();
    });

    // Inbox jump & Wiki sync
    els.inboxJumpBtn.addEventListener("click", () => switchTab("inbox"));

    els.syncWikiBtn.addEventListener("click", async () => {
      try {
        els.syncWikiBtn.disabled = true;
        const res = await apiFetch("/api/wiki/export", {
          method: "POST",
          body: JSON.stringify({ namespace: state.namespace, incremental: true }),
        });
        showToast(
          `Wiki exported (${res.written_files.length} written, ${res.skipped_files.length} unchanged)`
        );
      } catch (err) {
        showToast(err.message, true);
      } finally {
        els.syncWikiBtn.disabled = false;
      }
    });

    // Tabs
    for (const btn of els.tabButtons) {
      btn.addEventListener("click", () => {
        switchTab(btn.id.replace("tab-", ""));
      });
    }

    // Conflict status chips
    for (const chip of els.conflictFilterBtns) {
      chip.addEventListener("click", () => {
        state.conflictFilter = chip.dataset.conflictFilter || "actionable";
        for (const c of els.conflictFilterBtns) {
          c.classList.toggle("is-active", c === chip);
        }
        loadConflicts();
      });
    }

    // Time-Travel sliders (debounced live graph refresh)
    let sliderTimer = null;
    const scheduleRefresh = () => {
      if (sliderTimer) window.clearTimeout(sliderTimer);
      sliderTimer = window.setTimeout(() => {
        refreshGraphAndSelection();
      }, 90);
    };

    els.validSlider.addEventListener("input", () => {
      const val = Number(els.validSlider.value);
      state.validIndex = val >= state.validPoints.length ? null : val;
      if (state.linkAxes) {
        const targetTs = currentValidAt();
        if (targetTs === null) {
          state.knownIndex = null;
          els.knownSlider.value = String(state.knownPoints.length);
        } else {
          const kIdx = findClosestIndex(state.knownPoints, targetTs);
          state.knownIndex = kIdx;
          if (kIdx !== null) els.knownSlider.value = String(kIdx);
        }
      }
      updateTimeReadout();
      scheduleRefresh();
    });

    els.knownSlider.addEventListener("input", () => {
      const val = Number(els.knownSlider.value);
      state.knownIndex = val >= state.knownPoints.length ? null : val;
      if (state.linkAxes) {
        const targetTs = currentKnownAt();
        if (targetTs === null) {
          state.validIndex = null;
          els.validSlider.value = String(state.validPoints.length);
        } else {
          const vIdx = findClosestIndex(state.validPoints, targetTs);
          state.validIndex = vIdx;
          if (vIdx !== null) els.validSlider.value = String(vIdx);
        }
      }
      updateTimeReadout();
      scheduleRefresh();
    });

    els.linkAxesCheckbox.addEventListener("change", () => {
      state.linkAxes = els.linkAxesCheckbox.checked;
    });

    for (const radio of document.querySelectorAll('input[name="overlap-mode"]')) {
      radio.addEventListener("change", () => {
        if (radio.checked) {
          state.overlapMode = radio.value;
          updateTimeReadout();
          refreshGraphAndSelection();
        }
      });
    }

    els.resetNowBtn.addEventListener("click", () => {
      state.validIndex = null;
      state.knownIndex = null;
      els.validSlider.value = String(state.validPoints.length);
      els.knownSlider.value = String(state.knownPoints.length);
      updateTimeReadout();
      refreshGraphAndSelection();
    });

    // Edge label density toggle + Zoom & pan + node dragging
    if (els.edgeLabelsBtn) {
      els.edgeLabelsBtn.addEventListener("click", () => {
        const order = ["auto", "all", "off"];
        const labels = { auto: "Labels: Auto", all: "Labels: All", off: "Labels: Off" };
        const next = order[(order.indexOf(state.edgeLabelMode) + 1) % order.length];
        state.edgeLabelMode = next;
        els.edgeLabelsBtn.textContent = labels[next];
        if (state.graphData) renderGraph(state.graphData);
      });
    }

    els.zoomInBtn.addEventListener("click", () => {
      state.zoom = Math.min(3.0, state.zoom * 1.2);
      applyViewportTransform();
    });
    els.zoomOutBtn.addEventListener("click", () => {
      state.zoom = Math.max(0.18, state.zoom / 1.2);
      applyViewportTransform();
    });
    els.zoomResetBtn.addEventListener("click", () => {
      state.nodePositions.clear();
      state.manualNodeIds.clear();
      state.needsAutoFit = true;
      if (state.graphData) {
        renderGraph(state.graphData);
      } else {
        state.zoom = 1;
        state.pan = { x: 0, y: 0 };
        applyViewportTransform();
      }
    });

    els.canvasWrap.addEventListener("pointerdown", (ev) => {
      if (state.draggingNode) return;
      const onBackground = ev.target === els.canvasWrap || ev.target === els.graphSvg;
      state.panning = {
        startX: ev.clientX,
        startY: ev.clientY,
        origPanX: state.pan.x,
        origPanY: state.pan.y,
        moved: false,
        onBackground,
      };
      els.canvasWrap.classList.add("is-panning");
    });

    window.addEventListener("pointermove", (ev) => {
      if (state.draggingNode) {
        const dx = (ev.clientX - state.draggingNode.startClientX) / state.zoom;
        const dy = (ev.clientY - state.draggingNode.startClientY) / state.zoom;
        if (Math.hypot(dx, dy) > 3) {
          state.draggingNode.moved = true;
          state.manualNodeIds.add(state.draggingNode.id);
        }
        state.nodePositions.set(state.draggingNode.id, {
          x: state.draggingNode.origX + dx,
          y: state.draggingNode.origY + dy,
        });
        if (state.graphData) renderGraph(state.graphData);
      } else if (state.panning) {
        const dx = ev.clientX - state.panning.startX;
        const dy = ev.clientY - state.panning.startY;
        if (Math.hypot(dx, dy) > 4) state.panning.moved = true;
        state.pan.x = state.panning.origPanX + dx;
        state.pan.y = state.panning.origPanY + dy;
        applyViewportTransform();
      }
    });

    window.addEventListener("pointerup", () => {
      if (state.draggingNode) {
        const dragged = state.draggingNode;
        state.draggingNode = null;
        if (!dragged.moved) {
          selectEntity(dragged.id);
        }
      }
      if (state.panning) {
        const panned = state.panning;
        state.panning = null;
        els.canvasWrap.classList.remove("is-panning");
        if (!panned.moved && panned.onBackground && state.selectedEntityId && state.graphData) {
          state.selectedEntityId = null;
          renderGraph(state.graphData);
        }
      }
    });

    els.canvasWrap.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const factor = ev.deltaY < 0 ? 1.1 : 0.91;
        const nextZoom = Math.max(0.18, Math.min(3.0, state.zoom * factor));
        const rect = els.canvasWrap.getBoundingClientRect();
        const mouseX = ev.clientX - rect.left;
        const mouseY = ev.clientY - rect.top;
        // Zoom smoothly around cursor position
        const worldX = (mouseX - state.pan.x) / state.zoom;
        const worldY = (mouseY - state.pan.y) / state.zoom;
        state.zoom = nextZoom;
        state.pan.x = mouseX - worldX * nextZoom;
        state.pan.y = mouseY - worldY * nextZoom;
        applyViewportTransform();
      },
      { passive: false }
    );

    // Safari fallback for <dialog closedby="any"> (Modern Web Guidance)
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const outside = (ev, dlg) => {
        const r = dlg.getBoundingClientRect();
        return (
          ev.clientX < r.left ||
          ev.clientX > r.right ||
          ev.clientY < r.top ||
          ev.clientY > r.bottom
        );
      };
      let pressedOutside = false;
      els.traceDialog.addEventListener("pointerdown", (ev) => {
        pressedOutside = outside(ev, els.traceDialog);
      });
      els.traceDialog.addEventListener("pointerup", (ev) => {
        if (pressedOutside && outside(ev, els.traceDialog)) {
          els.traceDialog.close();
        }
      });
    }
    els.traceDialog.addEventListener("close", () => {
      els.traceDialog.returnValue = "";
    });
  }

  async function init() {
    wireInteractions();
    try {
      const [health, nsResp] = await Promise.all([
        apiFetch("/api/health"),
        apiFetch("/api/namespaces"),
      ]);
      state.wikiEnabled = Boolean(health.wiki_enabled);
      els.syncWikiBtn.hidden = !state.wikiEnabled;

      const namespaces = nsResp.namespaces || [];
      els.namespaceSelect.replaceChildren();
      if (!namespaces.length) {
        const opt = el("option", "", health.default_namespace || "default");
        opt.value = health.default_namespace || "default";
        els.namespaceSelect.appendChild(opt);
        state.namespace = opt.value;
      } else {
        for (const ns of namespaces) {
          const opt = el(
            "option",
            "",
            `${ns.slug} (${ns.entity_count} entities, ${ns.open_conflict_count} conflicts)`
          );
          opt.value = ns.slug;
          els.namespaceSelect.appendChild(opt);
        }
        const preferred = namespaces.find((n) => n.slug === health.default_namespace);
        state.namespace = preferred ? preferred.slug : namespaces[0].slug;
        els.namespaceSelect.value = state.namespace;
      }

      await refreshAllForNamespace({ keepSelection: false });
      await loadConflicts();
    } catch (err) {
      els.graphMetrics.textContent = "Unable to connect to WikiGraph API";
      showToast(err.message, true);
    }
  }

  init();
})();
