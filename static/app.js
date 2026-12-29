(function () {
  "use strict";

  const STATUS_LABELS = {
    answered: "Answered",
    incomplete_evidence: "Incomplete Evidence",
    not_found: "Not Found",
    needs_clarification: "Needs Clarification",
  };

  const form = document.getElementById("ask-form");
  const repoInput = document.getElementById("repo-url");
  const questionInput = document.getElementById("question");
  const charCount = document.getElementById("char-count");
  const submitBtn = document.getElementById("submit-btn");

  const loadingPanel = document.getElementById("loading-panel");
  const errorPanel = document.getElementById("error-panel");
  const errorMessage = document.getElementById("error-message");
  const resultPanel = document.getElementById("result-panel");

  const statusBadge = document.getElementById("status-badge");
  const repoCommitLink = document.getElementById("repo-commit-link");
  const droppedNotice = document.getElementById("dropped-notice");
  const clarificationBox = document.getElementById("clarification-box");
  const clarificationText = document.getElementById("clarification-text");
  const answerBox = document.getElementById("answer-box");
  const answerText = document.getElementById("answer-text");
  const missingContextText = document.getElementById("missing-context-text");

  const citationsSection = document.getElementById("citations-section");
  const citationsList = document.getElementById("citations-list");
  const filesReadList = document.getElementById("files-read-list");
  const decisionsList = document.getElementById("decisions-list");

  function updateCharCount() {
    charCount.textContent = questionInput.value.length + " / 500";
  }

  function isSafeGitHubUrl(url) {
    return typeof url === "string" && url.startsWith("https://github.com/");
  }

  function showError(msg) {
    errorMessage.textContent = msg;
    errorPanel.classList.remove("hidden");
  }

  function clearPanels() {
    errorPanel.classList.add("hidden");
    resultPanel.classList.add("hidden");
    droppedNotice.classList.add("hidden");
    clarificationBox.classList.add("hidden");
    answerBox.classList.add("hidden");
    missingContextText.classList.add("hidden");
    citationsSection.classList.add("hidden");
  }

  function setLoading(isLoading) {
    submitBtn.disabled = isLoading;
    loadingPanel.classList.toggle("hidden", !isLoading);
  }

  function makeElement(tag, className, text) {
    const el = document.createElement(tag);
    if (className) el.className = className;
    if (typeof text === "string") el.textContent = text;
    return el;
  }

  function renderCitations(citations) {
    citationsList.replaceChildren();
    if (!Array.isArray(citations) || citations.length === 0) {
      citationsSection.classList.add("hidden");
      return;
    }

    citations.forEach(function (c) {
      const card = makeElement("article", "citation-card");
      const top = makeElement("div", "citation-top");

      const range =
        c.start_line === c.end_line
          ? "L" + c.start_line
          : "L" + c.start_line + "-L" + c.end_line;
      top.appendChild(makeElement("span", "citation-path", c.path + " (" + range + ")"));

      if (isSafeGitHubUrl(c.url)) {
        const link = makeElement("a", "citation-link", "Open on GitHub");
        link.href = c.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        top.appendChild(link);
      }

      const pre = makeElement("pre", "citation-quote");
      const code = makeElement("code", "", c.quote);
      pre.appendChild(code);

      card.appendChild(top);
      card.appendChild(pre);
      if (c.reason) {
        card.appendChild(makeElement("p", "citation-reason", c.reason));
      }
      citationsList.appendChild(card);
    });

    citationsSection.classList.remove("hidden");
  }

  function renderFilesRead(files) {
    filesReadList.replaceChildren();
    if (!Array.isArray(files) || files.length === 0) {
      filesReadList.appendChild(makeElement("li", "trace-item-meta", "No files were read."));
      return;
    }

    files.forEach(function (f) {
      const li = document.createElement("li");
      li.appendChild(makeElement("span", "mono", f.path));
      li.appendChild(
        makeElement(
          "div",
          "trace-item-meta",
          f.line_count + " lines · " + f.size_bytes + " bytes — " + f.reason
        )
      );
      filesReadList.appendChild(li);
    });
  }

  function renderDecisions(decisions) {
    decisionsList.replaceChildren();
    if (!Array.isArray(decisions) || decisions.length === 0) {
      decisionsList.appendChild(makeElement("li", "trace-item-meta", "No decisions recorded."));
      return;
    }

    decisions.forEach(function (d) {
      const li = document.createElement("li");
      const title = makeElement("strong", "", d.action);
      li.appendChild(title);
      li.appendChild(document.createTextNode(" — " + d.reason));

      const extras = [];
      if (Array.isArray(d.files) && d.files.length > 0) {
        extras.push("Files: " + d.files.join(", "));
      }
      if (d.note) {
        extras.push(d.note);
      }
      if (extras.length > 0) {
        li.appendChild(makeElement("div", "trace-item-meta", extras.join(" | ")));
      }
      decisionsList.appendChild(li);
    });
  }

  function renderResult(data) {
    const status = STATUS_LABELS[data.status] ? data.status : "incomplete_evidence";
    statusBadge.className = "badge badge-" + status;
    statusBadge.textContent = STATUS_LABELS[status];

    const shortSha = (data.commit_sha || "").slice(0, 7);
    const commitUrl =
      data.repo && data.commit_sha
        ? "https://github.com/" + data.repo + "/commit/" + data.commit_sha
        : "";
    repoCommitLink.textContent = data.repo + (shortSha ? " @ " + shortSha : "");
    if (isSafeGitHubUrl(commitUrl)) {
      repoCommitLink.href = commitUrl;
    } else {
      repoCommitLink.removeAttribute("href");
    }

    if (data.dropped_citations_count > 0) {
      const count = data.dropped_citations_count;
      droppedNotice.textContent =
        count === 1
          ? "1 citation was dropped because it could not be verified against fetched lines."
          : count +
            " citations were dropped because they could not be verified against fetched lines.";
      droppedNotice.classList.remove("hidden");
    }

    if (data.status === "needs_clarification") {
      clarificationText.textContent = data.clarification_question || "";
      clarificationBox.classList.remove("hidden");
    } else {
      answerText.textContent = data.answer || "";
      answerBox.classList.remove("hidden");
      if (data.missing_context) {
        missingContextText.textContent = "Missing context: " + data.missing_context;
        missingContextText.classList.remove("hidden");
      }
    }

    renderCitations(data.citations);
    renderFilesRead(data.files_read);
    renderDecisions(data.decisions);
    resultPanel.classList.remove("hidden");
  }

  document.querySelectorAll("[data-repo]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      repoInput.value = btn.getAttribute("data-repo") || "";
      repoInput.focus();
    });
  });

  questionInput.addEventListener("input", updateCharCount);

  form.addEventListener("submit", async function (event) {
    event.preventDefault();
    clearPanels();

    const repoUrl = repoInput.value.trim();
    const question = questionInput.value.trim();
    if (!repoUrl || !question) {
      showError("Please enter both a public GitHub repo URL and a question.");
      return;
    }
    if (question.length > 500) {
      showError("Question must be 500 characters or fewer.");
      return;
    }

    setLoading(true);
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repo_url: repoUrl, question: question }),
      });

      let payload = null;
      try {
        payload = await response.json();
      } catch (_err) {
        payload = null;
      }

      if (!response.ok) {
        const detail =
          payload && typeof payload.detail === "string"
            ? payload.detail
            : "Server returned HTTP " + response.status + ".";
        showError(detail);
        return;
      }

      renderResult(payload);
    } catch (_err) {
      showError("Could not reach the server. Please try again.");
    } finally {
      setLoading(false);
    }
  });

  updateCharCount();

  // --- Interactive mouse-repelling dot-grid background ---
  (function initDotGrid() {
    const canvas = document.getElementById("bg-canvas");
    if (!canvas || !canvas.getContext) return;

    const ctx = canvas.getContext("2d");
    const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    const DOT_COLOR = "#D8D2EC";
    const SPACING = 24;
    const DOT_RADIUS = 1.8;
    const REPEL_RADIUS = 100;
    const MAX_PUSH = 18;
    const LERP = 0.14;

    let width = 0;
    let height = 0;
    let dots = [];
    let pointerX = -9999;
    let pointerY = -9999;
    let rafId = null;
    let resizeTimer = null;

    function buildGrid() {
      const dpr = window.devicePixelRatio || 1;
      width = window.innerWidth;
      height = window.innerHeight;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      dots = [];
      const cols = Math.ceil(width / SPACING) + 1;
      const rows = Math.ceil(height / SPACING) + 1;
      for (let r = 0; r < rows; r += 1) {
        const y = r * SPACING + SPACING * 0.5;
        for (let c = 0; c < cols; c += 1) {
          const x = c * SPACING + SPACING * 0.5;
          dots.push({ ox: x, oy: y, x: x, y: y });
        }
      }
    }

    function drawStatic() {
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = DOT_COLOR;
      ctx.beginPath();
      for (let i = 0; i < dots.length; i += 1) {
        const d = dots[i];
        ctx.moveTo(d.ox + DOT_RADIUS, d.oy);
        ctx.arc(d.ox, d.oy, DOT_RADIUS, 0, Math.PI * 2);
      }
      ctx.fill();
    }

    function stepFrame() {
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = DOT_COLOR;
      ctx.beginPath();

      for (let i = 0; i < dots.length; i += 1) {
        const d = dots[i];
        const dx = d.ox - pointerX;
        const dy = d.oy - pointerY;
        const dist = Math.hypot(dx, dy);

        let targetX = d.ox;
        let targetY = d.oy;
        if (dist > 0.001 && dist < REPEL_RADIUS) {
          const strength = (1 - dist / REPEL_RADIUS) * MAX_PUSH;
          targetX = d.ox + (dx / dist) * strength;
          targetY = d.oy + (dy / dist) * strength;
        }

        d.x += (targetX - d.x) * LERP;
        d.y += (targetY - d.y) * LERP;

        ctx.moveTo(d.x + DOT_RADIUS, d.y);
        ctx.arc(d.x, d.y, DOT_RADIUS, 0, Math.PI * 2);
      }

      ctx.fill();
      rafId = window.requestAnimationFrame(stepFrame);
    }

    function startOrStop() {
      if (rafId !== null) {
        window.cancelAnimationFrame(rafId);
        rafId = null;
      }
      buildGrid();
      if (reducedMotionQuery.matches) {
        drawStatic();
      } else {
        rafId = window.requestAnimationFrame(stepFrame);
      }
    }

    window.addEventListener("mousemove", function (event) {
      pointerX = event.clientX;
      pointerY = event.clientY;
    });

    window.addEventListener("mouseleave", function () {
      pointerX = -9999;
      pointerY = -9999;
    });

    window.addEventListener("resize", function () {
      window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(startOrStop, 120);
    });

    if (typeof reducedMotionQuery.addEventListener === "function") {
      reducedMotionQuery.addEventListener("change", startOrStop);
    }

    startOrStop();
  })();
})();
