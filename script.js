// Local FastAPI prediction endpoint
const API_URL = "/predict";

// Grab references to HTML elements
const form = document.getElementById("predictionForm");
const predictBtn = document.getElementById("predictBtn");
const fillSampleBtn = document.getElementById("fillSampleBtn");
const resetBtn = document.getElementById("resetBtn");

const isConnectingSelect = document.getElementById("IsConnecting");
const connectionTimeInput = document.getElementById("ConnectionTimeMinutes");

const emptyState = document.getElementById("emptyState");
const loadingState = document.getElementById("loadingState");
const errorState = document.getElementById("errorState");
const errorMessage = document.getElementById("errorMessage");
const resultState = document.getElementById("resultState");
const resultBadge = document.getElementById("resultBadge");
const resultTitle = document.getElementById("resultTitle");
const resultSubtext = document.getElementById("resultSubtext");
const summaryList = document.getElementById("summaryList");

// Helper function to toggle which result panel is visible
function showPanel(panelToShow) {
    [emptyState, loadingState, errorState, resultState].forEach((panel) => {
        panel.classList.add("hidden");
    });
    panelToShow.classList.remove("hidden");
}

// Keep ConnectionTimeMinutes at 0 when the flight is not connecting
isConnectingSelect.addEventListener("change", () => {
    if (isConnectingSelect.value === "0") {
        connectionTimeInput.value = "0";
    } else if (Number(connectionTimeInput.value) === 0) {
        connectionTimeInput.value = "45";
    }
});

// Fill realistic sample baggage data with one click
fillSampleBtn.addEventListener("click", () => {
    const sampleData = {
        Airport: "BOM",
        Airline: "Vistara",
        RouteType: "Domestic",
        FlightDistanceKm: 1150,
        IsConnecting: "1",
        ConnectionTimeMinutes: 45,
        NumberOfTransfers: 1,
        TransferChanges: 1,
        BaggageWeightKg: 19.5,
        LastScanStage: "Arrived",
        ScanGapHours: 2.0,
        ArrivalDelayMinutes: 25,
        WeatherSeverity: "Clear",
        StaffingLevel: "High",
        AirportLoad: "Low",
        ClaimFiledHoursAfterArrival: 1.0,
        ClaimHour: 13
    };

    Object.entries(sampleData).forEach(([fieldName, value]) => {
        const element = document.getElementById(fieldName);
        if (element) {
            element.value = value;
        }
    });
});

// Reset the result panel back to ready state when form is reset
resetBtn.addEventListener("click", () => {
    showPanel(emptyState);
});

// Build the exact 17-feature JSON payload expected by the ML model
function buildPayload() {
    return {
        Airport: document.getElementById("Airport").value,
        RouteType: document.getElementById("RouteType").value,
        IsConnecting: Number(document.getElementById("IsConnecting").value),
        ConnectionTimeMinutes: Number(document.getElementById("ConnectionTimeMinutes").value),
        ArrivalDelayMinutes: Number(document.getElementById("ArrivalDelayMinutes").value),
        ScanGapHours: Number(document.getElementById("ScanGapHours").value),
        LastScanStage: document.getElementById("LastScanStage").value,
        WeatherSeverity: document.getElementById("WeatherSeverity").value,
        StaffingLevel: document.getElementById("StaffingLevel").value,
        AirportLoad: document.getElementById("AirportLoad").value,
        TransferChanges: Number(document.getElementById("TransferChanges").value),
        ClaimFiledHoursAfterArrival: Number(document.getElementById("ClaimFiledHoursAfterArrival").value),
        FlightDistanceKm: Number(document.getElementById("FlightDistanceKm").value),
        BaggageWeightKg: Number(document.getElementById("BaggageWeightKg").value),
        NumberOfTransfers: Number(document.getElementById("NumberOfTransfers").value),
        Airline: document.getElementById("Airline").value,
        ClaimHour: Number(document.getElementById("ClaimHour").value)
    };
}

// Display the API prediction and submitted summary cleanly
function displayPrediction(apiData, payload) {
    const isRecovered = Number(apiData.prediction) === 1;

    resultState.classList.remove("is-recovered", "is-not-recovered");
    resultState.classList.add(isRecovered ? "is-recovered" : "is-not-recovered");

    resultBadge.textContent = isRecovered ? "Likely Recovered" : "High Delay Risk";
    resultTitle.textContent = apiData.result || (isRecovered
        ? "Recovered within 48 hours"
        : "Not recovered within 48 hours");

    resultSubtext.textContent = isRecovered
        ? "Based on current flight and scan conditions, this bag is predicted to be found within 48 hours."
        : "Based on current conditions, recovery may take longer than 48 hours. Escalate tracking with airline support.";

    // Render key summary items safely using textContent
    const summaryItems = [
        ["Airport", payload.Airport],
        ["Airline", payload.Airline],
        ["Route", payload.RouteType],
        ["Last Scan", payload.LastScanStage],
        ["Scan Gap", `${payload.ScanGapHours} hrs`],
        ["Arrival Delay", `${payload.ArrivalDelayMinutes} min`],
        ["Weather", payload.WeatherSeverity],
        ["Airport Load", payload.AirportLoad]
    ];

    summaryList.innerHTML = "";
    summaryItems.forEach(([label, value]) => {
        const li = document.createElement("li");
        const strong = document.createElement("strong");
        strong.textContent = `${label}: `;
        li.appendChild(strong);
        li.appendChild(document.createTextNode(String(value)));
        summaryList.appendChild(li);
    });

    showPanel(resultState);
}

// Handle form submission and call the Render FastAPI endpoint
form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const payload = buildPayload();

    // Show loading animation and prevent duplicate clicks
    showPanel(loadingState);
    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting...";

    // 30-second timeout for API request
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 30000);

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload),
            signal: controller.signal
        });

        if (!response.ok) {
            const errorText = await response.text();
            throw new Error(`API returned status ${response.status}${errorText ? `: ${errorText}` : ""}`);
        }

        const data = await response.json();

        if (typeof data.prediction === "undefined") {
            throw new Error("Unexpected response format from the API.");
        }

        displayPrediction(data, payload);
    } catch (error) {
        if (error.name === "AbortError") {
            errorMessage.textContent = "The request timed out. Please verify your FastAPI server is running on http://localhost:8000.";
        } else if (error instanceof TypeError) {
            errorMessage.textContent = "Network or CORS error while connecting to http://localhost:8000/predict. Make sure FastAPI is running on port 8000 and CORS is enabled in app.py.";
        } else {
            errorMessage.textContent = error.message || "Something went wrong while fetching the prediction.";
        }
        showPanel(errorState);
    } finally {
        clearTimeout(timeoutId);
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict Recovery";
    }
});
