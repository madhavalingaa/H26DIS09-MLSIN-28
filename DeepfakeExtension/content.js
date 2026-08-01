console.log("WhatsApp Deepfake Detector Active");

// Inject interactive CSS
const style = document.createElement('style');
style.innerHTML = `
  .df-scan-btn {
    position: absolute !important;
    top: 8px !important;
    left: 8px !important;
    z-index: 2147483647 !important;
    pointer-events: all !important;
    background: #ff4d4d !important;
    color: white !important;
    border: 2px solid white !important;
    padding: 6px 12px !important;
    border-radius: 6px !important;
    cursor: pointer !important;
    font-size: 12px !important;
    font-weight: bold !important;
    box-shadow: 0 3px 6px rgba(0,0,0,0.4) !important;
  }
  .df-scan-btn:hover {
    background: #e60000 !important;
  }
`;
document.head.appendChild(style);

const observer = new MutationObserver(() => {
    const images = document.querySelectorAll('img[src*="blob:"]');

    images.forEach((img) => {
        if (img.dataset.dfScanned) return;
        img.dataset.dfScanned = "true";

        const container = img.closest('[data-testid*="msg-"]') || img.parentElement;
        if (!container) return;

        container.style.position = "relative";

        const btn = document.createElement('button');
        btn.className = 'df-scan-btn';
        btn.innerText = "🔍 Check Deepfake";

        btn.addEventListener('mousedown', async (e) => {
            e.preventDefault();
            e.stopPropagation();

            btn.innerText = "⏳ Reading Image...";
            btn.style.background = "#ff9800";

            try {
                // Convert image element to Base64 using Canvas
                const canvas = document.createElement('canvas');
                canvas.width = img.naturalWidth || img.clientWidth || 300;
                canvas.height = img.naturalHeight || img.clientHeight || 300;
                
                const ctx = canvas.getContext('2d');
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
                
                const base64Image = canvas.toDataURL('image/jpeg', 0.9);

                btn.innerText = "🌐 Analyzing...";

                // Send Base64 image to background service worker
                chrome.runtime.sendMessage(
                    { action: "predict_deepfake", imageBase64: base64Image },
                    (response) => {
                        if (!response || !response.success) {
                            btn.innerText = "❌ Backend Error";
                            btn.style.background = "#555";
                            console.error("Error:", response ? response.error : "No response");
                            return;
                        }

                        const data = response.data;
                        if (data.error) {
                            btn.innerText = `⚠️ ${data.error}`;
                            btn.style.background = "#f0ad4e";
                            return;
                        }

                        if (data.is_fake) {
                            btn.style.background = "#d9534f";
                            btn.innerText = `🚨 FAKE (${data.confidence.toFixed(1)}%)`;
                        } else {
                            btn.style.background = "#5cb85c";
                            btn.innerText = `✅ REAL (${data.confidence.toFixed(1)}%)`;
                        }
                    }
                );
            } catch (err) {
                btn.innerText = "❌ Canvas Failed";
                console.error(err);
            }
        }, true);

        container.appendChild(btn);
    });
});

observer.observe(document.body, { childList: true, subtree: true });