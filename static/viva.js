(() => {
    const startPanel = document.getElementById("vivaStartPanel");
    const startButton = document.getElementById("startVivaBtn");
    const studentName = document.getElementById("vivaStudentName");
    const status = document.getElementById("vivaStatus");
    const sessionPanel = document.getElementById("vivaSessionPanel");
    const reportPanel = document.getElementById("vivaReportPanel");
    const answerForm = document.getElementById("vivaAnswerForm");
    const answerInput = document.getElementById("vivaAnswer");
    const submitButton = document.getElementById("submitVivaAnswer");
    const followUpButton = document.getElementById("generateFollowUpBtn");
    const continueButton = document.getElementById("continueVivaBtn");
    const feedbackPanel = document.getElementById("vivaFeedback");

    let sessionId = null;
    let questionToken = null;
    let pendingNextQuestion = null;
    let activeQuestion = "";

    async function postJson(path, payload) {
        const response = await fetch(path, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            credentials: "same-origin",
            body: JSON.stringify(payload)
        });

        let data;
        try {
            data = await response.json();
        } catch {
            throw new Error("The server returned an invalid response.");
        }

        if (!response.ok) {
            throw new Error(data.error || "The Viva request failed.");
        }
        return data;
    }

    function setFormBusy(busy) {
        answerInput.disabled = busy;
        submitButton.disabled = busy;
        submitButton.setAttribute("aria-busy", String(busy));
    }

    function renderList(elementId, values) {
        const list = document.getElementById(elementId);
        list.replaceChildren();

        (Array.isArray(values) ? values : []).forEach((value) => {
            const item = document.createElement("li");
            item.textContent = String(value);
            list.appendChild(item);
        });
    }

    function renderQuestion(question, token, number) {
        activeQuestion = question;
        questionToken = token;
        document.getElementById("vivaQuestion").textContent = question;
        document.getElementById("vivaProgressText").textContent =
            `Question ${number} of 5`;
        document.getElementById("vivaProgress").value = number;
        answerInput.value = "";
        answerInput.focus();
        setFormBusy(false);
    }

    function renderEvaluation(evaluation) {
        const labels = {
            correct: "Correct",
            partially_correct: "Partially correct",
            incorrect: "Needs more work"
        };
        document.getElementById("vivaCorrectness").textContent =
            labels[evaluation.correctness] || "Answer evaluated";
        document.getElementById("vivaMarks").textContent =
            `${evaluation.marks_awarded}/${evaluation.max_marks} marks`;
        document.getElementById("vivaFeedbackText").textContent =
            evaluation.feedback;
        renderList("vivaUnderstood", evaluation.understood_points);
        renderList("vivaMissing", evaluation.missing_points);
        feedbackPanel.hidden = false;
    }

    function appendHistory(question, answer, evaluation) {
        const entry = document.createElement("li");
        entry.className = "viva-history-item";

        const questionText = document.createElement("strong");
        questionText.textContent = question;

        const answerText = document.createElement("p");
        answerText.textContent = answer;

        const marks = document.createElement("span");
        marks.textContent =
            `${evaluation.marks_awarded}/${evaluation.max_marks} marks`;

        const feedback = document.createElement("p");
        feedback.textContent = evaluation.feedback;

        entry.append(questionText, answerText, marks, feedback);
        document.getElementById("vivaHistory").appendChild(entry);
    }

    function restoreHistory(history) {
        const list = document.getElementById("vivaHistory");
        list.replaceChildren();
        (Array.isArray(history) ? history : []).forEach((attempt) => {
            appendHistory(attempt.question, attempt.answer, attempt);
        });
    }

    function restoreSession(data) {
        restoreHistory(data.history);
        feedbackPanel.hidden = true;
        followUpButton.hidden = true;
        continueButton.hidden = true;
        renderQuestion(data.question, data.question_token, data.question_number);

        if (data.awaiting_follow_up) {
            renderEvaluation(data.latest_evaluation);
            setFormBusy(true);
            followUpButton.textContent =
                `Continue with a follow-up (${data.follow_ups_used + 1} of ${data.max_follow_ups})`;
            followUpButton.hidden = false;
            return;
        }

        if (data.active_question_type === "follow_up") {
            document.getElementById("vivaProgressText").textContent =
                `Question ${data.question_number} of ${data.total_questions} · Follow-up ${data.follow_ups_used} of ${data.max_follow_ups}`;
        }
    }

    async function startViva() {
        startButton.disabled = true;
        startButton.setAttribute("aria-busy", "true");
        status.textContent = "Preparing questions from your flowchart evaluation...";

        try {
            const data = await postJson("/api/viva/start", {
                student_name: studentName.value.trim()
            });
            sessionId = data.session_id;
            startPanel.hidden = true;
            sessionPanel.hidden = false;
            reportPanel.hidden = true;
            document.getElementById("vivaStudentSummary").textContent =
                data.student_name ? `Student: ${data.student_name}` : "";
            if (data.resumed) {
                restoreSession(data);
            } else {
                restoreHistory([]);
                renderQuestion(
                    data.question,
                    data.question_token,
                    data.question_number
                );
            }
            status.textContent = "";
        } catch (error) {
            status.textContent = error.message;
        } finally {
            startButton.disabled = false;
            startButton.removeAttribute("aria-busy");
        }
    }

    async function submitAnswer(event) {
        event.preventDefault();
        const answer = answerInput.value.trim();
        if (!answer || !sessionId || !questionToken || submitButton.disabled) {
            return;
        }

        setFormBusy(true);
        followUpButton.hidden = true;
        continueButton.hidden = true;
        status.textContent = "Evaluating your answer...";

        try {
            const data = await postJson("/api/viva/answer", {
                session_id: sessionId,
                question_token: questionToken,
                answer
            });

            renderEvaluation(data.evaluation);
            appendHistory(activeQuestion, answer, data.evaluation);
            questionToken = null;
            status.textContent = "";

            if (data.follow_up_available) {
                followUpButton.textContent =
                    `Continue with a follow-up (${data.follow_ups_used + 1} of ${data.max_follow_ups})`;
                followUpButton.hidden = false;
            } else if (data.viva_completed) {
                await completeViva();
            } else {
                pendingNextQuestion = {
                    question: data.next_question,
                    token: data.question_token,
                    number: data.question_number
                };
                continueButton.hidden = false;
            }
        } catch (error) {
            status.textContent = error.message;
            setFormBusy(false);
        }
    }

    async function requestFollowUp() {
        followUpButton.disabled = true;
        followUpButton.setAttribute("aria-busy", "true");
        status.textContent = "Preparing a follow-up question...";

        try {
            const data = await postJson("/api/viva/follow-up", {
                session_id: sessionId
            });
            followUpButton.hidden = true;
            document.getElementById("vivaProgressText").textContent =
                `Question ${data.question_number} of 5 · Follow-up ${data.follow_up_number} of ${data.max_follow_ups}`;
            renderQuestion(data.question, data.question_token, data.question_number);
            status.textContent = "";
        } catch (error) {
            status.textContent = error.message;
        } finally {
            followUpButton.disabled = false;
            followUpButton.removeAttribute("aria-busy");
        }
    }

    function continueViva() {
        if (!pendingNextQuestion) return;
        const next = pendingNextQuestion;
        pendingNextQuestion = null;
        continueButton.hidden = true;
        feedbackPanel.hidden = true;
        renderQuestion(next.question, next.token, next.number);
    }

    async function completeViva() {
        status.textContent = "Preparing your final report...";
        setFormBusy(true);

        try {
            const data = await postJson("/api/viva/complete", {
                session_id: sessionId
            });
            renderReport(data.report);
            sessionPanel.hidden = true;
            reportPanel.hidden = false;
            status.textContent = "";
            reportPanel.scrollIntoView({ behavior: "smooth", block: "start" });
        } catch (error) {
            status.textContent = error.message;
            setFormBusy(false);
        }
    }

    function renderReport(report) {
        document.getElementById("vivaReportTitle").textContent =
            report.student_name
                ? `${report.student_name}'s Viva Assessment Report`
                : "Viva Assessment Report";
        document.getElementById("vivaFinalMarks").textContent =
            `${report.marks_obtained}/${report.total_marks} marks`;
        document.getElementById("vivaPerformanceSummary").textContent =
            report.performance_summary;
        document.getElementById("vivaOverallUnderstanding").textContent =
            report.overall_understanding;
        renderList("vivaStrongConcepts", report.strong_concepts);
        renderList("vivaWeakConcepts", report.weak_concepts);
        renderList("vivaCommonMistakes", report.common_mistakes);
        renderList("vivaSuggestions", report.suggestions);

        const questionMarks = document.getElementById("vivaQuestionMarks");
        questionMarks.replaceChildren();
        report.question_wise_marks.forEach((item) => {
            const row = document.createElement("li");
            const question = document.createElement("span");
            question.textContent =
                `Question ${item.question_number}: ${item.question}`;
            const score = document.createElement("strong");
            score.textContent =
                `${item.marks_awarded}/${item.max_marks}`;
            row.append(question, score);
            questionMarks.appendChild(row);
        });
    }

    startButton.addEventListener("click", startViva);
    answerForm.addEventListener("submit", submitAnswer);
    followUpButton.addEventListener("click", requestFollowUp);
    continueButton.addEventListener("click", continueViva);
})();
