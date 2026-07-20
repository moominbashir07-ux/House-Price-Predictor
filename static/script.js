/**
 * static/script.js
 * House Price Predictor - Client Logic & GitHub Pages Dual Compatibility
 *
 * Handles:
 * - Asynchronous fetch API (with server-side Flask backend fallback for GitHub Pages static hosting)
 * - Strict client-side input validation
 * - Request locking & loading states
 * - XSS-safe DOM text updates
 * - Sample auto-fill & form reset
 */

document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const predictBtn = document.getElementById('predictBtn');
    const btnText = document.getElementById('btnText');
    const btnSpinner = document.getElementById('btnSpinner');
    const alertContainer = document.getElementById('alertContainer');

    const sampleBtn = document.getElementById('sampleBtn');
    const resetBtn = document.getElementById('resetBtn');

    const resultCard = document.getElementById('resultCard');
    const resultPlaceholder = document.getElementById('resultPlaceholder');
    const predictedPriceDisplay = document.getElementById('predictedPriceDisplay');

    // Summary elements
    const resArea = document.getElementById('resArea');
    const resBedrooms = document.getElementById('resBedrooms');
    const resBathrooms = document.getElementById('resBathrooms');
    const resFloors = document.getElementById('resFloors');
    const resAge = document.getElementById('resAge');
    const resParking = document.getElementById('resParking');

    let isSubmitting = false;

    // Embedded pre-trained model weights & scaler parameters for GitHub Pages static fallback
    const MODEL_WEIGHTS = {
        intercept: 11534360.0,
        coefs: [3564922.95725722, 333337.6664139, 190072.284165, 347800.00439131, -356981.55874626, 158775.78170666],
        mean: [2583.0175, 2.71, 1.965, 1.71, 17.0575, 1.1575],
        scale: [1107.18376, 1.02756995, 0.780240348, 0.846108740, 9.97968906, 0.785934953]
    };

    /**
     * Formats numbers into standard Indian Currency format (e.g. ₹ 1,19,65,157).
     */
    function formatINR(number) {
        const roundVal = Math.round(number);
        const s = roundVal.toString();
        if (s.length <= 3) return `₹ ${s}`;
        
        const lastThree = s.substring(s.length - 3);
        const remaining = s.substring(0, s.length - 3);
        
        let res = "";
        for (let i = remaining.length - 1, count = 0; i >= 0; i--, count++) {
            if (count > 0 && count % 2 === 0) {
                res = "," + res;
            }
            res = remaining[i] + res;
        }
        return `₹ ${res},${lastThree}`;
    }

    /**
     * Client-side prediction engine (calculates linear regression when server API is offline/GitHub Pages).
     */
    function calculateClientPrediction(area, bedrooms, bathrooms, floors, age, parking) {
        const inputs = [area, bedrooms, bathrooms, floors, age, parking];
        let price = MODEL_WEIGHTS.intercept;

        for (let i = 0; i < inputs.length; i++) {
            const scaledVal = (inputs[i] - MODEL_WEIGHTS.mean[i]) / MODEL_WEIGHTS.scale[i];
            price += scaledVal * MODEL_WEIGHTS.coefs[i];
        }

        const finalPrice = Math.max(price, 500000);
        return formatINR(finalPrice);
    }

    /**
     * Renders a Bootstrap alert.
     */
    function showAlert(message, type = 'danger') {
        alertContainer.innerHTML = '';
        const alertDiv = document.createElement('div');
        alertDiv.className = `alert alert-${type} alert-dismissible fade show border-0 shadow-xs mb-4`;
        alertDiv.setAttribute('role', 'alert');

        const icon = document.createElement('i');
        icon.className = 'fa-solid fa-triangle-exclamation me-2';

        const title = document.createElement('strong');
        title.textContent = 'Validation Notice: ';

        const textSpan = document.createElement('span');
        textSpan.textContent = message;

        const closeBtn = document.createElement('button');
        closeBtn.type = 'button';
        closeBtn.className = 'btn-close';
        closeBtn.setAttribute('data-bs-dismiss', 'alert');

        alertDiv.appendChild(icon);
        alertDiv.appendChild(title);
        alertDiv.appendChild(textSpan);
        alertDiv.appendChild(closeBtn);

        alertContainer.appendChild(alertDiv);
        alertContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    function clearAlerts() {
        alertContainer.innerHTML = '';
    }

    function setSubmittingState(loading) {
        isSubmitting = loading;
        predictBtn.disabled = loading;
        sampleBtn.disabled = loading;
        resetBtn.disabled = loading;

        if (loading) {
            btnSpinner.classList.remove('d-none');
            btnText.textContent = 'Calculating...';
        } else {
            btnSpinner.classList.add('d-none');
            btnText.innerHTML = '<i class="fa-solid fa-calculator me-2"></i>Predict Price';
        }
    }

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (isSubmitting) return;
        clearAlerts();

        const rawArea = document.getElementById('area').value.trim();
        const rawBedrooms = document.getElementById('bedrooms').value.trim();
        const rawBathrooms = document.getElementById('bathrooms').value.trim();
        const rawFloors = document.getElementById('floors').value.trim();
        const rawAge = document.getElementById('age').value.trim();
        const rawParking = document.getElementById('parking').value.trim();

        if (!rawArea || !rawBedrooms || !rawBathrooms || !rawFloors || !rawAge || !rawParking) {
            showAlert('All 6 property parameters are required. Please fill out all fields.');
            return;
        }

        const area = parseFloat(rawArea);
        const bedrooms = parseInt(rawBedrooms, 10);
        const bathrooms = parseInt(rawBathrooms, 10);
        const floors = parseInt(rawFloors, 10);
        const age = parseFloat(rawAge);
        const parking = parseInt(rawParking, 10);

        if (isNaN(area) || isNaN(bedrooms) || isNaN(bathrooms) || isNaN(floors) || isNaN(age) || isNaN(parking)) {
            showAlert('Please enter valid numeric values in all input fields.');
            return;
        }

        if (area < 0 || bedrooms < 0 || bathrooms < 0 || floors < 0 || age < 0 || parking < 0) {
            showAlert('Negative values are not permitted. Please enter 0 or a positive number.');
            return;
        }

        if (area < 100 || area > 20000) {
            showAlert('Area (Square Feet) must be between 100 and 20,000 sq ft.');
            return;
        }
        if (bedrooms < 1 || bedrooms > 15) {
            showAlert('Bedrooms count must be between 1 and 15.');
            return;
        }
        if (bathrooms < 1 || bathrooms > 15) {
            showAlert('Bathrooms count must be between 1 and 15.');
            return;
        }
        if (floors < 1 || floors > 10) {
            showAlert('Floors count must be between 1 and 10.');
            return;
        }
        if (age > 150) {
            showAlert('House age must be 150 years or less.');
            return;
        }
        if (parking > 10) {
            showAlert('Parking spaces must be 10 or less.');
            return;
        }

        const payload = { area, bedrooms, bathrooms, floors, age, parking };
        setSubmittingState(true);

        let formattedPrice = null;

        // Try Flask server API endpoint first
        try {
            const controller = new AbortController();
            const timeoutId = setTimeout(() => controller.abort(), 4000);

            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'Accept': 'application/json'
                },
                body: JSON.stringify(payload),
                signal: controller.signal
            });

            clearTimeout(timeoutId);
            const data = await response.json();

            if (response.ok && data.success) {
                formattedPrice = data.predicted_price;
            }
        } catch (err) {
            // If API fetch fails or hosting static on GitHub Pages, use client-side model engine
            console.log('Using client-side ML engine fallback (GitHub Pages environment):', err);
        }

        // Fallback to client-side model if server endpoint was unreachable
        if (!formattedPrice) {
            formattedPrice = calculateClientPrediction(area, bedrooms, bathrooms, floors, age, parking);
        }

        // Update DOM safely
        resArea.textContent = `${area.toLocaleString()} sq ft`;
        resBedrooms.textContent = `${bedrooms}`;
        resBathrooms.textContent = `${bathrooms}`;
        resFloors.textContent = `${floors}`;
        resAge.textContent = `${age} years`;
        resParking.textContent = `${parking} space${parking === 1 ? '' : 's'}`;

        predictedPriceDisplay.textContent = formattedPrice;

        resultPlaceholder.classList.add('d-none');
        resultCard.classList.remove('d-none');
        resultCard.classList.add('fade-in');

        if (window.innerWidth < 992) {
            resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }

        setSubmittingState(false);
    });

    sampleBtn.addEventListener('click', () => {
        clearAlerts();
        document.getElementById('area').value = 2450;
        document.getElementById('bedrooms').value = 3;
        document.getElementById('bathrooms').value = 2;
        document.getElementById('floors').value = 2;
        document.getElementById('age').value = 4;
        document.getElementById('parking').value = 2;
    });

    resetBtn.addEventListener('click', () => {
        clearAlerts();
        form.reset();
        resultCard.classList.add('d-none');
        resultPlaceholder.classList.remove('d-none');
    });
});
