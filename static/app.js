function switchTab(tab) {
  document
    .querySelectorAll(".tab-content")
    .forEach((el) => el.classList.remove("show"));
  document
    .querySelectorAll(".tab-btn")
    .forEach((el) => el.classList.remove("active"));
  document.getElementById(tab).classList.add("show");
  event.target.classList.add("active");
}

function showAlert(message, type) {
  const alert = document.getElementById("alert");
  alert.textContent = message;
  alert.className = `alert ${type} show`;
  setTimeout(() => alert.classList.remove("show"), 5000);
}

// Single prediction
document.getElementById("singleForm").addEventListener("submit", async (e) => {
  e.preventDefault();

  const loading = document.getElementById("singleLoading");
  const result = document.getElementById("singleResult");

  loading.classList.add("show");
  result.classList.remove("show");

  const formData = new FormData(e.target);
  const data = Object.fromEntries(formData);

  // Convert string values to numbers
  Object.keys(data).forEach((key) => {
    if (key !== "ocean_proximity") {
      data[key] = parseFloat(data[key]);
    }
  });

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });

    const json = await response.json();
    loading.classList.remove("show");

    if (json.success) {
      document.getElementById("priceDisplay").textContent =
        json.prediction_formatted;
      result.classList.add("show");
    } else {
      showAlert("Error: " + json.error, "error");
    }
  } catch (err) {
    loading.classList.remove("show");
    showAlert("Error connecting to server", "error");
  }
});

// Batch upload
document.getElementById("batchForm").addEventListener("submit", async (e) => {
  e.preventDefault();

  const loading = document.getElementById("batchLoading");
  loading.classList.add("show");

  const formData = new FormData(e.target);

  try {
    const response = await fetch("/predict_csv", {
      method: "POST",
      body: formData,
    });

    loading.classList.remove("show");

    if (response.ok) {
      const blob = await response.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "predictions.csv";
      a.click();
      showAlert("Predictions downloaded successfully!", "success");
      document.getElementById("batchForm").reset();
    } else {
      showAlert("Error uploading file", "error");
    }
  } catch (err) {
    loading.classList.remove("show");
    showAlert("Error: " + err.message, "error");
  }
});
