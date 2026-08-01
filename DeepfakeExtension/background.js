chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.action === "predict_deepfake") {
        fetch("http://localhost:5000/api/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ image_base64: request.imageBase64 })
        })
        .then(response => response.json())
        .then(data => sendResponse({ success: true, data: data }))
        .catch(error => sendResponse({ success: false, error: error.message }));

        return true; // Keep message channel open for asynchronous response
    }
});