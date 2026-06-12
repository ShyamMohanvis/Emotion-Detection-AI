// Global API URL configuration
const API_BASE = ""; // Empty string for same-host routing

// Chart instances
let pieChartInstance = null;
let barChartInstance = null;
let lineChartInstance = null;

// Webcam tracking variables
let webcamStream = null;
let webcamIntervalId = null;
const WEBCAM_INTERVAL_MS = 250; // Every 250ms query backend

// Emotion colors matching our design system
const EMOTION_COLORS = {
    "Happy": "rgba(0, 255, 136, 0.75)",
    "Sad": "rgba(0, 184, 255, 0.75)",
    "Angry": "rgba(255, 74, 90, 0.75)",
    "Fear": "rgba(255, 159, 67, 0.75)",
    "Surprise": "rgba(255, 107, 107, 0.75)",
    "Neutral": "rgba(154, 154, 171, 0.75)",
    "Disgust": "rgba(191, 85, 236, 0.75)"
};

const EMOTION_BORDERS = {
    "Happy": "rgba(0, 255, 136, 1)",
    "Sad": "rgba(0, 184, 255, 1)",
    "Angry": "rgba(255, 74, 90, 1)",
    "Fear": "rgba(255, 159, 67, 1)",
    "Surprise": "rgba(255, 107, 107, 1)",
    "Neutral": "rgba(154, 154, 171, 1)",
    "Disgust": "rgba(191, 85, 236, 1)"
};

document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initImageUpload();
    initVideoUpload();
    initWebcam();
});

// TABS SYSTEM
function initTabs() {
    const tabs = document.querySelectorAll(".tab-btn");
    const contents = document.querySelectorAll(".tab-content");

    tabs.forEach(tab => {
        tab.addEventListener("click", () => {
            tabs.forEach(t => t.classList.remove("active"));
            contents.forEach(c => c.classList.remove("active"));

            tab.classList.add("active");
            const activeTabContent = document.getElementById(tab.dataset.tab);
            if (activeTabContent) {
                activeTabContent.classList.add("active");
            }

            // Stop webcam if switching tabs
            if (tab.dataset.tab !== "webcam-tab") {
                stopWebcamStream();
            }
        });
    });
}

// IMAGE UPLOAD PIPELINE
function initImageUpload() {
    const dropzone = document.getElementById("imageDropzone");
    const fileInput = document.getElementById("imageInput");
    const previewContainer = document.getElementById("imagePreviewContainer");
    const previewImage = document.getElementById("imagePreview");
    const resetBtn = document.getElementById("resetImageBtn");
    const samplesWrapper = document.getElementById("imageSamplesWrapper");
    const sampleButtons = document.querySelectorAll(".sample-btn");

    // Click triggers file selector
    dropzone.addEventListener("click", (e) => {
        if (e.target !== fileInput) fileInput.click();
    });

    // Drag-over styling
    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.add("dragover");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.remove("dragover");
        }, false);
    });

    dropzone.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleImageFile(files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleImageFile(e.target.files[0]);
        }
    });

    resetBtn.addEventListener("click", () => {
        previewContainer.classList.add("hidden");
        dropzone.classList.remove("hidden");
        if (samplesWrapper) samplesWrapper.classList.remove("hidden");
        fileInput.value = "";
        resetAnalytics();
    });

    // Quick Try click handlers
    sampleButtons.forEach(btn => {
        btn.addEventListener("click", (e) => {
            e.stopPropagation(); // Avoid triggering dropzone select
            const sampleName = btn.dataset.sample;
            handleSampleImage(sampleName);
        });
    });

    function handleSampleImage(sampleName) {
        dropzone.classList.add("hidden");
        if (samplesWrapper) samplesWrapper.classList.add("hidden");
        previewContainer.classList.remove("hidden");
        
        showLoadingPlaceholder("Retrieving cached sample telemetry...");
        previewImage.src = `/samples/${sampleName}`;

        fetch(`${API_BASE}/api/analyze-sample`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ sample_name: sampleName })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                previewImage.src = data.image_data;
                if (data.predictions.length > 0) {
                    displayAnalytics(data.predictions);
                } else {
                    displayNoFaceAnalytics();
                }
            } else {
                alert(`Error: ${data.error}`);
                resetBtn.click();
            }
        })
        .catch(err => {
            console.error("Sample processing failed", err);
            alert("Connection error. Ensure Flask is active.");
            resetBtn.click();
        });
    }

    function handleImageFile(file) {
        if (!file.type.startsWith("image/")) {
            alert("Please upload an image file!");
            return;
        }

        // Hide dropzone, show preview
        dropzone.classList.add("hidden");
        if (samplesWrapper) samplesWrapper.classList.add("hidden");
        previewContainer.classList.remove("hidden");
        
        // Show raw image first in preview
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
        };
        reader.readAsDataURL(file);

        // Upload
        const formData = new FormData();
        formData.append("image", file);

        showLoadingPlaceholder("Analyzing image expressions...");

        fetch(`${API_BASE}/api/upload-image`, {
            method: "POST",
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                // Update preview image to the annotated BGR image from server
                previewImage.src = data.image_data;
                
                // Load metrics and charts
                if (data.predictions.length > 0) {
                    displayAnalytics(data.predictions);
                } else {
                    displayNoFaceAnalytics();
                }
            } else {
                alert(`Error: ${data.error}`);
                resetBtn.click();
            }
        })
        .catch(err => {
            console.error("Upload failed", err);
            alert("Server connection failed. Make sure the Flask backend is running on port 5000.");
            resetBtn.click();
        });
    }
}

// VIDEO UPLOAD PIPELINE
function initVideoUpload() {
    const dropzone = document.getElementById("videoDropzone");
    const fileInput = document.getElementById("videoInput");
    const previewContainer = document.getElementById("videoPreviewContainer");
    const loader = document.getElementById("videoLoader");
    const result = document.getElementById("videoResult");
    const player = document.getElementById("videoPlayer");
    const downloadBtn = document.getElementById("downloadVideoBtn");
    const resetBtn = document.getElementById("resetVideoBtn");

    dropzone.addEventListener("click", (e) => {
        if (e.target !== fileInput) fileInput.click();
    });

    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.add("dragover");
        }, false);
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            dropzone.classList.remove("dragover");
        }, false);
    });

    dropzone.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            handleVideoFile(files[0]);
        }
    });

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            handleVideoFile(e.target.files[0]);
        }
    });

    resetBtn.addEventListener("click", () => {
        previewContainer.classList.add("hidden");
        dropzone.classList.remove("hidden");
        loader.classList.remove("hidden");
        result.classList.add("hidden");
        player.src = "";
        fileInput.value = "";
        resetAnalytics();
    });

    function handleVideoFile(file) {
        if (!file.type.startsWith("video/")) {
            alert("Please upload a valid video file!");
            return;
        }

        dropzone.classList.add("hidden");
        previewContainer.classList.remove("hidden");
        loader.classList.remove("hidden");
        result.classList.add("hidden");

        const formData = new FormData();
        formData.append("video", file);

        // Setup progressive progress tracker
        let step = 1;
        const statusTexts = [
            "Step 1/4: Transferring video payload to engine...",
            "Step 2/4: Aligning facial frames & running ViT classification...",
            "Step 3/4: Compiling dynamic timeline analytics...",
            "Step 4/4: Synthesizing annotated video download package..."
        ];
        
        const loaderTitle = loader.querySelector("p");
        const loaderSubtext = loader.querySelector(".loading-subtext");
        
        if (loaderTitle) loaderTitle.innerText = statusTexts[0];
        if (loaderSubtext) loaderSubtext.innerText = "Connecting to pipeline...";

        const progressInterval = setInterval(() => {
            if (step < statusTexts.length) {
                if (loaderTitle) loaderTitle.innerText = statusTexts[step];
                if (loaderSubtext) {
                    if (step === 1) loaderSubtext.innerText = "Extracting video track frames at source resolution...";
                    else if (step === 2) loaderSubtext.innerText = "Constructing temporal sequences and plotting distribution curves...";
                    else if (step === 3) loaderSubtext.innerText = "Finalizing OpenCV video encoder compiler...";
                }
                step++;
            }
        }, 2500);

        showLoadingPlaceholder("Processing video stream...");

        fetch(`${API_BASE}/api/upload-video`, {
            method: "POST",
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            clearInterval(progressInterval);
            if (data.success) {
                // Show player and download button
                loader.classList.add("hidden");
                result.classList.remove("hidden");
                
                const outputUrl = `${API_BASE}/outputs/${data.output_filename}`;
                player.src = outputUrl;
                downloadBtn.href = outputUrl;
                
                // Display video analytics
                displayVideoAnalytics(data.analytics);
            } else {
                alert(`Error: ${data.error}`);
                resetBtn.click();
            }
        })
        .catch(err => {
            clearInterval(progressInterval);
            console.error("Video processing failed", err);
            alert("Server connection failed. Video processing requires a running server.");
            resetBtn.click();
        });
    }
}

// LIVE WEBCAM PIPELINE
function initWebcam() {
    const startBtn = document.getElementById("startWebcamBtn");
    const stopBtn = document.getElementById("stopWebcamBtn");
    const previewContainer = document.getElementById("webcamPreviewContainer");
    const placeholder = document.getElementById("webcamPlaceholder");
    const videoElement = document.getElementById("webcamElement");
    const canvasElement = document.getElementById("webcamCanvas");
    const canvasCtx = canvasElement.getContext("2d");

    startBtn.addEventListener("click", async () => {
        try {
            webcamStream = await navigator.mediaDevices.getUserMedia({
                video: { width: 640, height: 480 }
            });
            
            videoElement.srcObject = webcamStream;
            videoElement.play();
            
            startBtn.parentElement.classList.add("hidden");
            if (placeholder) placeholder.classList.add("hidden");
            previewContainer.classList.remove("hidden");
            
            // Make sure video feed is visible
            videoElement.classList.remove("hidden");
            canvasElement.classList.add("hidden");
            document.getElementById("resumeWebcamBtn").style.display = "none";
            document.getElementById("captureWebcamBtn").style.display = "inline-block";
            
            // Adjust canvas sizing
            canvasElement.width = 640;
            canvasElement.height = 480;
            
            showLoadingPlaceholder("Ready to capture. Click 'Capture Frame'.");
        } catch (err) {
            console.error("Webcam opening error", err);
            alert("Could not access webcam. Please check your camera permissions.");
        }
    });

    const captureBtn = document.getElementById("captureWebcamBtn");
    const resumeBtn = document.getElementById("resumeWebcamBtn");

    stopBtn.addEventListener("click", stopWebcamStream);
    
    captureBtn.addEventListener("click", captureWebcamFrame);
    
    resumeBtn.addEventListener("click", () => {
        canvasElement.classList.add("hidden");
        videoElement.classList.remove("hidden");
        resumeBtn.style.display = "none";
        captureBtn.style.display = "inline-block";
        resetAnalytics();
        showLoadingPlaceholder("Ready to capture. Click 'Capture Frame'.");
    });

    function captureWebcamFrame() {
        if (!webcamStream) return;
        
        // Draw video frame onto a temporary hidden canvas
        const tempCanvas = document.createElement("canvas");
        tempCanvas.width = 640;
        tempCanvas.height = 480;
        const tempCtx = tempCanvas.getContext("2d");
        
        // Mirror webcam logic on draw
        tempCtx.translate(640, 0);
        tempCtx.scale(-1, 1);
        tempCtx.drawImage(videoElement, 0, 0, 640, 480);
        
        const base64Image = tempCanvas.toDataURL("image/jpeg", 0.75);
        showLoadingPlaceholder("Analyzing captured frame...");
        
        fetch(`${API_BASE}/api/webcam-frame`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ image: base64Image })
        })
        .then(res => res.json())
        .then(data => {
            if (data.success && webcamStream) {
                // Hide video, show canvas with captured result
                videoElement.classList.add("hidden");
                canvasElement.classList.remove("hidden");
                
                // Show resume button, hide capture button
                document.getElementById("resumeWebcamBtn").style.display = "inline-block";
                document.getElementById("captureWebcamBtn").style.display = "none";

                // Draw processed frame returned from server directly on the visible canvas
                const img = new Image();
                img.onload = () => {
                    canvasCtx.clearRect(0, 0, 640, 480);
                    canvasCtx.drawImage(img, 0, 0, 640, 480);
                };
                img.src = data.image_data;
                
                // Show analytics
                if (data.predictions.length > 0) {
                    displayAnalytics(data.predictions);
                } else {
                    displayNoFaceAnalytics();
                }
            } else {
                alert(`Error: ${data.error}`);
            }
        })
        .catch(err => {
            console.error("Webcam capture error", err);
            alert("Error connecting to the server for analysis.");
        });
    }
}

function stopWebcamStream() {
    const startBtn = document.getElementById("startWebcamBtn");
    const previewContainer = document.getElementById("webcamPreviewContainer");
    const placeholder = document.getElementById("webcamPlaceholder");
    
    if (webcamStream) {
        webcamStream.getTracks().forEach(track => track.stop());
        webcamStream = null;
    }
    
    startBtn.parentElement.classList.remove("hidden");
    if (placeholder) placeholder.classList.remove("hidden");
    previewContainer.classList.add("hidden");
    resetAnalytics();
}

// ANALYTICS & CHARTS
function showLoadingPlaceholder(message) {
    const placeholder = document.getElementById("analyticsPlaceholder");
    const content = document.getElementById("analyticsContent");
    
    content.classList.add("hidden");
    placeholder.classList.remove("hidden");
    placeholder.querySelector("p").innerText = message;
    placeholder.querySelector("span").innerText = "Awaiting model response...";
}

function resetAnalytics() {
    const placeholder = document.getElementById("analyticsPlaceholder");
    const content = document.getElementById("analyticsContent");
    
    content.classList.add("hidden");
    placeholder.classList.remove("hidden");
    placeholder.querySelector("p").innerText = "Waiting for data analysis...";
    placeholder.querySelector("span").innerText = "Upload an image/video or start webcam to view analytics.";
}

function displayNoFaceAnalytics() {
    const placeholder = document.getElementById("analyticsPlaceholder");
    const content = document.getElementById("analyticsContent");
    
    content.classList.add("hidden");
    placeholder.classList.remove("hidden");
    placeholder.querySelector("p").innerText = "No Face Detected";
    placeholder.querySelector("span").innerText = "Could not locate any faces in this frame. Position clearly and try again.";
}

function displayAnalytics(predictions) {
    const placeholder = document.getElementById("analyticsPlaceholder");
    const content = document.getElementById("analyticsContent");
    
    placeholder.classList.add("hidden");
    content.classList.remove("hidden");
    document.getElementById("timelineChartWrapper").classList.add("hidden"); // Hide line chart for single frames
    
    // We aggregate predictions of the first/primary face detected
    const primaryFace = predictions[0];
    const dominant = primaryFace.dominant;
    const confidence = primaryFace.confidence;
    const emotions = primaryFace.emotions; // object e.g., {"Happy": 0.8, "Sad": 0.1, ...}
    
    // Update metric cards
    document.getElementById("valDominant").innerText = dominant;
    document.getElementById("valConfidence").innerText = `${Number(confidence).toFixed(1)}%`;
    document.getElementById("valFaces").innerText = predictions.length;
    
    // Create datasets
    const labels = Object.keys(emotions);
    const dataValues = Object.values(emotions).map(val => val * 100); // convert to percentages
    
    const colors = labels.map(label => EMOTION_COLORS[label] || "rgba(255, 255, 255, 0.4)");
    const borders = labels.map(label => EMOTION_BORDERS[label] || "rgba(255, 255, 255, 1)");
    
    renderPieChart(labels, dataValues, colors, borders);
    renderBarChart(labels, dataValues, colors, borders);
}

function displayVideoAnalytics(analytics) {
    const placeholder = document.getElementById("analyticsPlaceholder");
    const content = document.getElementById("analyticsContent");
    
    placeholder.classList.add("hidden");
    content.classList.remove("hidden");
    document.getElementById("timelineChartWrapper").classList.remove("hidden");
    
    const dominant = analytics.dominant_emotion;
    const percentages = analytics.emotion_percentages;
    const timeline = analytics.timeline;
    
    // Find average confidence across the video run
    let totalConf = 0;
    timeline.forEach(t => totalConf += t.confidence);
    const avgConfidence = timeline.length > 0 ? (totalConf / timeline.length) : 0;
    
    document.getElementById("valDominant").innerText = dominant;
    document.getElementById("valConfidence").innerText = `${Number(avgConfidence).toFixed(1)}%`;
    document.getElementById("valFaces").innerText = analytics.total_faces_detected;
    
    // Prepare data for distribution charts
    const labels = Object.keys(percentages);
    const dataValues = Object.values(percentages);
    const colors = labels.map(label => EMOTION_COLORS[label] || "rgba(255, 255, 255, 0.4)");
    const borders = labels.map(label => EMOTION_BORDERS[label] || "rgba(255, 255, 255, 1)");
    
    renderPieChart(labels, dataValues, colors, borders);
    renderBarChart(labels, dataValues, colors, borders);
    
    // Prepare timeline line chart data
    if (timeline.length > 0) {
        const timeLabels = timeline.map(point => point.time);
        
        // Group predictions per emotion dynamically
        const datasetEmotions = Object.keys(timeline[0].emotions);
        const lineDatasets = datasetEmotions.map(emotion => {
            return {
                label: emotion,
                data: timeline.map(point => point.emotions[emotion] * 100),
                borderColor: EMOTION_BORDERS[emotion] || "rgba(255, 255, 255, 1)",
                backgroundColor: "transparent",
                borderWidth: 2,
                tension: 0.3,
                pointRadius: 0
            };
        });
        
        renderLineChart(timeLabels, lineDatasets);
    }
}

// Chart.js Generators
function renderPieChart(labels, data, colors, borders) {
    if (pieChartInstance) {
        pieChartInstance.destroy();
    }
    
    const ctx = document.getElementById("pieChart").getContext("2d");
    pieChartInstance = new Chart(ctx, {
        type: "doughnut",
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: colors,
                borderColor: borders,
                borderWidth: 1.5
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: {
                    position: "right",
                    labels: {
                        color: "#9a9aab",
                        font: { family: "'Inter', sans-serif" }
                    }
                }
            },
            cutout: "65%"
        }
    });
}

function renderBarChart(labels, data, colors, borders) {
    if (barChartInstance) {
        barChartInstance.destroy();
    }
    
    const ctx = document.getElementById("barChart").getContext("2d");
    barChartInstance = new Chart(ctx, {
        type: "bar",
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: colors,
                borderColor: borders,
                borderWidth: 1.5,
                borderRadius: 5
            }]
        },
        options: {
            responsive: true,
            indexAxis: "y",
            scales: {
                x: {
                    grid: { color: "rgba(255, 255, 255, 0.05)" },
                    ticks: { color: "#9a9aab" },
                    max: 100
                },
                y: {
                    grid: { display: false },
                    ticks: { color: "#9a9aab" }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}

function renderLineChart(timeLabels, datasets) {
    if (lineChartInstance) {
        lineChartInstance.destroy();
    }
    
    const ctx = document.getElementById("lineChart").getContext("2d");
    lineChartInstance = new Chart(ctx, {
        type: "line",
        data: {
            labels: timeLabels,
            datasets: datasets
        },
        options: {
            responsive: true,
            scales: {
                x: {
                    grid: { color: "rgba(255, 255, 255, 0.03)" },
                    ticks: {
                        color: "#9a9aab",
                        callback: function(value) {
                            return value + "s";
                        }
                    },
                    title: {
                        display: true,
                        text: "Video Duration",
                        color: "#9a9aab"
                    }
                },
                y: {
                    grid: { color: "rgba(255, 255, 255, 0.05)" },
                    ticks: { color: "#9a9aab" },
                    max: 100,
                    min: 0,
                    title: {
                        display: true,
                        text: "Confidence (%)",
                        color: "#9a9aab"
                    }
                }
            },
            plugins: {
                legend: {
                    position: "bottom",
                    labels: {
                        color: "#9a9aab",
                        boxWidth: 12,
                        padding: 15
                    }
                }
            }
        }
    });
}
