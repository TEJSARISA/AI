const form = document.getElementById("analyzer-form");
const resumeInput = document.getElementById("resume");
const fileName = document.getElementById("file-name");
const analyzeButton = document.getElementById("analyze-button");
const resultsSection = document.getElementById("results-section");
const statusBanner = document.getElementById("status-banner");
const downloadButton = document.getElementById("download-improved-resume");
const afterScoreCard = document.getElementById("after-score-card");
const downloadCard = document.getElementById("download-card");

let downloadableResume = null;

resumeInput.addEventListener("change", () => {
    const [selectedFile] = resumeInput.files;
    fileName.textContent = selectedFile ? `Selected file: ${selectedFile.name}` : "No file selected yet.";
});

form.addEventListener("submit", async (event) => {
    event.preventDefault();
    setLoading(true);
    showStatus("Analyzing your resume...", "success");

    try {
        const response = await fetch("/analyze", {
            method: "POST",
            body: new FormData(form),
        });

        const payload = await parseResponsePayload(response);
        if (!response.ok) {
            throw new Error(payload.error || "Analysis failed. Please try again.");
        }

        renderResults(payload);
        showStatus("Analysis complete.", "success");
    } catch (error) {
        showStatus(error.message || "Something went wrong while analyzing the resume.", "error");
    } finally {
        setLoading(false);
    }
});

downloadButton.addEventListener("click", () => {
    if (!downloadableResume) {
        return;
    }
    downloadImprovedResumePdf();
});

async function parseResponsePayload(response) {
    const contentType = response.headers.get("content-type") || "";
    if (contentType.includes("application/json")) {
        return await response.json();
    }

    const rawText = await response.text();
    return {
        error: rawText.includes("<!doctype html>")
            ? "The server returned an unexpected error. Please try again."
            : rawText,
    };
}

async function downloadImprovedResumePdf() {
    try {
        showStatus("Preparing your resume PDF...", "success");
        const response = await fetch("/download-resume-pdf", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({
                text: downloadableResume.text,
                filename: downloadableResume.filename,
                pdf_style: downloadableResume.pdf_style || null,
                source_pdf_base64: downloadableResume.source_pdf_base64 || "",
                strict_format_mode: Boolean(downloadableResume.strict_format_mode),
            }),
        });

        if (!response.ok) {
            const payload = await parseResponsePayload(response);
            throw new Error(payload.error || "Could not generate the resume PDF.");
        }

        const blob = await response.blob();
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = downloadableResume.pdf_filename || `${downloadableResume.filename}.pdf`;
        anchor.click();
        URL.revokeObjectURL(url);
        showStatus("Resume PDF downloaded.", "success");
    } catch (error) {
        showStatus(error.message || "Could not generate the resume PDF.", "error");
    }
}

function renderResults(data) {
    resultsSection.hidden = false;
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });

    setText("source-name", `Source: ${data.source_name}`);
    setText("resume-score", `${Math.round(data.ats_score_before ?? data.resume_score)}`);
    setText("score-band", data.match_level || data.ats_label || "Weak");
    setText("skill-match", formatPercent(data.skill_match_percentage));
    setText("alignment-score", formatPercent(findBreakdownPercent(data.ats_breakdown, "Semantic Match")));
    setText("analysis-summary", data.summary || "No summary available.");
    updateProgressBar("resume-score-bar", data.ats_score_before ?? data.resume_score);
    renderBreakdown(data.ats_breakdown || []);
    renderRoadmap(data.ats_roadmap || null);

    setTagList("matched-skills", data.matched_skills, "tag");
    setTagList("missing-skills", data.missing_skills, "tag missing");
    setBulletList("suggestions", data.suggestions);

    downloadableResume = data.improved_resume;

    if (data.improved_resume) {
        afterScoreCard.hidden = false;
        downloadCard.hidden = false;
        setText("after-score", `${Math.round(data.ats_score_after ?? 0)}`);
        setText("score-improvement", formatSignedScore(data.score_improvement ?? 0));
        setText("after-score-band", data.match_level_after || classifyMatchLevel(data.ats_score_after ?? 0));
        setText("improved-summary", data.improved_resume.summary || "Tailored resume draft ready to download.");
        setText("improved-preview", data.improved_resume.preview || data.improved_resume.text || "");
        updateProgressBar("after-score-bar", data.ats_score_after ?? 0);
        downloadButton.textContent = data.improved_resume.strict_format_mode
            ? "Download Original Format PDF"
            : "Download Resume PDF";
    } else {
        afterScoreCard.hidden = true;
        downloadCard.hidden = true;
        setText("after-score", "0");
        setText("after-score-band", "Weak");
        setText("score-improvement", "0");
        setText("improved-summary", "");
        setText("improved-preview", "");
    }
}

function updateProgressBar(elementId, value) {
    const scoreBar = document.getElementById(elementId);
    const safeValue = Math.max(0, Math.min(100, Math.round(value || 0)));
    scoreBar.style.width = `${safeValue}%`;
}

function setTagList(elementId, items, className) {
    const container = document.getElementById(elementId);
    container.innerHTML = "";

    if (!items || items.length === 0) {
        const emptyTag = document.createElement("span");
        emptyTag.className = className;
        emptyTag.textContent = "No items detected";
        container.appendChild(emptyTag);
        return;
    }

    items.forEach((item) => {
        const tag = document.createElement("span");
        tag.className = className;
        tag.textContent = item;
        container.appendChild(tag);
    });
}

function setBulletList(elementId, items) {
    const list = document.getElementById(elementId);
    list.innerHTML = "";

    (items || []).forEach((item) => {
        const listItem = document.createElement("li");
        listItem.textContent = item;
        list.appendChild(listItem);
    });
}

function renderBreakdown(items) {
    const container = document.getElementById("ats-breakdown");
    container.innerHTML = "";

    items.forEach((item) => {
        const row = document.createElement("div");
        row.className = "breakdown-item";

        const top = document.createElement("div");
        top.className = "breakdown-top";

        const title = document.createElement("strong");
        title.textContent = item.name;

        const score = document.createElement("span");
        score.textContent = `${Math.round(item.percent)}%`;

        const note = document.createElement("p");
        note.className = "breakdown-note";
        note.textContent = item.note;

        const track = document.createElement("div");
        track.className = "mini-track";

        const bar = document.createElement("div");
        bar.className = "mini-bar";
        bar.style.width = `${Math.max(0, Math.min(100, Math.round(item.percent || 0)))}%`;

        track.appendChild(bar);
        top.appendChild(title);
        top.appendChild(score);
        row.appendChild(top);
        row.appendChild(track);
        row.appendChild(note);
        container.appendChild(row);
    });
}

function renderRoadmap(roadmap) {
    if (!roadmap) {
        setText("roadmap-gap", "");
        setBulletList("roadmap-actions", []);
        setBulletList("roadmap-quick-wins", []);
        return;
    }

    const gap = Number(roadmap.gap_to_target || 0);
    const current = Number(roadmap.current_score || 0);
    const target = Number(roadmap.target_score || 90);
    const message = gap > 0
        ? `Current ATS score: ${current}. You need ${gap} more points to reach ${target}+.`
        : `Current ATS score: ${current}. This resume is already in the ${target}+ target range.`;

    setText("roadmap-gap", message);
    setBulletList("roadmap-actions", roadmap.priority_actions || []);
    setBulletList("roadmap-quick-wins", roadmap.quick_wins || []);
}

function setText(elementId, value) {
    const element = document.getElementById(elementId);
    element.textContent = value;
}

function formatPercent(value) {
    return `${Math.round(Number(value) || 0)}%`;
}

function formatSignedScore(value) {
    const rounded = Math.round(Number(value) || 0);
    return rounded > 0 ? `+${rounded}` : `${rounded}`;
}

function findBreakdownPercent(items, name) {
    const match = (items || []).find((item) => item.name === name);
    return match ? match.percent : 0;
}

function classifyMatchLevel(score) {
    const rounded = Math.round(Number(score) || 0);
    if (rounded >= 80) {
        return "Strong";
    }
    if (rounded >= 60) {
        return "Medium";
    }
    return "Weak";
}

function showStatus(message, type) {
    statusBanner.textContent = message;
    statusBanner.className = `status-banner ${type}`;
}

function setLoading(isLoading) {
    analyzeButton.disabled = isLoading;
    analyzeButton.textContent = isLoading ? "Analyzing..." : "Analyze Resume";
}
