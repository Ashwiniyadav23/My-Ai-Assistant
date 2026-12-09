(() => {
    const input = document.getElementById("userInput");
    const voiceButton = document.getElementById("voiceInputBtn");
    const status = document.getElementById("voiceStatus");
    const SpeechRecognition =
        window.SpeechRecognition || window.webkitSpeechRecognition;

    let recognition = null;
    let listening = false;
    let activeSpeechButton = null;

    function setStatus(message, isError = false) {
        status.textContent = message;
        status.classList.toggle("voice-status-error", isError);
    }

    function appendTranscript(transcript) {
        const existingText = input.value.trim();
        input.value = existingText
            ? `${existingText} ${transcript.trim()}`
            : transcript.trim();
        input.dispatchEvent(new Event("input", { bubbles: true }));
        input.focus();
    }

    function updateVoiceButton() {
        voiceButton.classList.toggle("is-listening", listening);
        voiceButton.setAttribute(
            "aria-label",
            listening ? "Stop voice input" : "Start voice input"
        );
        voiceButton.title = listening ? "Stop voice input" : "Start voice input";
        voiceButton.querySelector("span:last-child").textContent =
            listening ? "Listening" : "Speak";
    }

    function stopListening() {
        if (recognition && listening) {
            recognition.stop();
        }
    }

    function startListening() {
        if (!SpeechRecognition) {
            setStatus(
                "Speech recognition is not supported in this browser. You can still type your question.",
                true
            );
            return;
        }

        recognition = new SpeechRecognition();
        recognition.lang = navigator.language || "en-US";
        recognition.continuous = false;
        recognition.interimResults = true;

        let finalTranscript = "";
        let recognitionError = "";

        recognition.onstart = () => {
            listening = true;
            updateVoiceButton();
            setStatus("Listening… Speak your question.");
        };

        recognition.onresult = (event) => {
            let interimTranscript = "";

            for (let index = event.resultIndex; index < event.results.length; index += 1) {
                const transcript = event.results[index][0].transcript;
                if (event.results[index].isFinal) {
                    finalTranscript += `${transcript} `;
                } else {
                    interimTranscript += transcript;
                }
            }

            if (interimTranscript) {
                setStatus(`Hearing: ${interimTranscript}`);
            }
        };

        recognition.onerror = (event) => {
            const messages = {
                "not-allowed": "Microphone access was denied. Allow microphone access or type your question.",
                "service-not-allowed": "Speech recognition is blocked by the browser.",
                "audio-capture": "No microphone was found. Connect a microphone or type your question.",
                "no-speech": "No speech was detected. Try again or type your question.",
                network: "Speech recognition needs a network connection in this browser.",
            };
            recognitionError =
                messages[event.error] || "Speech recognition failed. Please try again.";
        };

        recognition.onend = () => {
            listening = false;
            updateVoiceButton();

            if (finalTranscript.trim()) {
                appendTranscript(finalTranscript);
                setStatus("Speech added to your message. Review it, then press Send.");
            } else if (recognitionError) {
                setStatus(recognitionError, true);
            } else {
                setStatus("");
            }

            recognition = null;
        };

        try {
            recognition.start();
        } catch {
            listening = false;
            updateVoiceButton();
            recognition = null;
            setStatus("Could not start speech recognition. Please try again.", true);
        }
    }

    function resetSpeechButton(button) {
        button.textContent = "🔊 Listen";
        button.setAttribute("aria-label", "Listen to assistant response");
        button.setAttribute("aria-pressed", "false");
    }

    function stopSpeaking() {
        const previousButton = activeSpeechButton;
        activeSpeechButton = null;
        if (
            previousButton
            || window.speechSynthesis.speaking
            || window.speechSynthesis.pending
        ) {
            window.speechSynthesis.cancel();
        }
        if (previousButton) {
            resetSpeechButton(previousButton);
        }
    }

    function addPlaybackButton(messageElement, text) {
        if (!window.speechSynthesis || !window.SpeechSynthesisUtterance) {
            return;
        }

        const button = document.createElement("button");
        button.type = "button";
        button.className = "speech-playback-button";
        button.textContent = "🔊 Listen";
        button.setAttribute("aria-label", "Listen to assistant response");
        button.setAttribute("aria-pressed", "false");

        button.addEventListener("click", () => {
            if (activeSpeechButton === button) {
                stopSpeaking();
                setStatus("");
                return;
            }

            stopSpeaking();
            const utterance = new window.SpeechSynthesisUtterance(text);
            utterance.lang = navigator.language || "en-US";
            utterance.onend = () => {
                if (activeSpeechButton === button) {
                    activeSpeechButton = null;
                    resetSpeechButton(button);
                    setStatus("");
                }
            };
            utterance.onerror = () => {
                if (activeSpeechButton === button) {
                    activeSpeechButton = null;
                    resetSpeechButton(button);
                    setStatus("Could not play this response aloud.", true);
                }
            };

            activeSpeechButton = button;
            button.textContent = "Stop speaking";
            button.setAttribute("aria-label", "Stop speaking");
            button.setAttribute("aria-pressed", "true");
            setStatus("Reading the assistant response aloud.");
            window.speechSynthesis.speak(utterance);
        });

        messageElement.appendChild(button);
    }

    voiceButton.addEventListener("click", () => {
        if (listening) {
            stopListening();
        } else {
            startListening();
        }
    });

    if (!SpeechRecognition) {
        voiceButton.disabled = true;
        voiceButton.title = "Speech recognition is not supported in this browser";
        voiceButton.setAttribute(
            "aria-label",
            "Speech recognition is not supported in this browser"
        );
        setStatus("Voice input is not supported in this browser. You can still type.");
    }

    window.chatVoice = { addPlaybackButton };
})();
