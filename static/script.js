/**
 * static/script.js
 * House Price Predictor - Phase 3 Production Hardened Client Logic
 *
 * Features:
 * - Asynchronous fetch API with 10-second timeout control (AbortController)
 * - Strict client-side validation (type safety, empty checks, negative numbers, bounds)
 * - Duplicate request lock (disables submit button and form during active requests)
 * - Safe DOM text injection using textContent to prevent XSS
 * - Sample preset auto-fill & form reset handlers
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

    // Feature summary elements
    const resArea = document.getElementById('resArea');
    const resBedrooms = document.getElementById('resBedrooms');
    const resBathrooms = document.getElementById('resBathrooms');
    const resFloors = document.getElementById('resFloors');
    const resAge = document.getElementById('resAge');
    const resParking = document.getElementById('resParking');

    let isSubmitting = false;

    /**
     * Safely renders a Bootstrap alert message without XSS risk.
     */
    function showAlert(message, type = 'danger') {
        alertContainer.innerHTML = ''; // Clear existing alerts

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
        closeBtn.setAttribute('aria-label', 'Close');

        alertDiv.appendChild(icon);
        alertDiv.appendChild(title);
        alertDiv.appendChild(textSpan);
        alertDiv.appendChild(closeBtn);

        alertContainer.appendChild(alertDiv);
        alertContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    /**
     * Clears all alerts from the DOM.
     */
    function clearAlerts() {
        alertContainer.innerHTML = '';
    }

    /**
     * Controls button and form lock state to prevent duplicate submissions.
     */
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

    /**
     * Form submission handler using fetch() and AbortController timeout.
     */
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        if (isSubmitting) return; // Prevent duplicate clicks
        clearAlerts();

        // Extract input values
        const rawArea = document.getElementById('area').value.trim();
        const rawBedrooms = document.getElementById('bedrooms').value.trim();
        const rawBathrooms = document.getElementById('bathrooms').value.trim();
        const rawFloors = document.getElementById('floors').value.trim();
        const rawAge = document.getElementById('age').value.trim();
        const rawParking = document.getElementById('parking').value.trim();

        // 1. Validation: Field existence
        if (!rawArea || !rawBedrooms || !rawBathrooms || !rawFloors || !rawAge || !rawParking) {
            showAlert('All 6 property parameters are required. Please fill out all fields.');
            return;
        }

        // 2. Validation: Numeric parsing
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

        // 3. Validation: Non-negative values
        if (area < 0 || bedrooms < 0 || bathrooms < 0 || floors < 0 || age < 0 || parking < 0) {
            showAlert('Negative values are not permitted. Please enter 0 or a positive number.');
            return;
        }

        // 4. Validation: Feature parameter bounds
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

        // AbortController with 10-second request timeout
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 10000);

        try {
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
                // Update text content safely
                resArea.textContent = `${area.toLocaleString()} sq ft`;
                resBedrooms.textContent = `${bedrooms}`;
                resBathrooms.textContent = `${bathrooms}`;
                resFloors.textContent = `${floors}`;
                resAge.textContent = `${age} years`;
                resParking.textContent = `${parking} space${parking === 1 ? '' : 's'}`;

                predictedPriceDisplay.textContent = data.predicted_price;

                // Show result card smoothly
                resultPlaceholder.classList.add('d-none');
                resultCard.classList.remove('d-none');
                resultCard.classList.add('fade-in');

                if (window.innerWidth < 992) {
                    resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
                }
            } else {
                showAlert(data.error || 'Prediction calculation failed. Please review your inputs.');
            }
        } catch (err) {
            clearTimeout(timeoutId);
            if (err.name === 'AbortError') {
                showAlert('Request timed out. The server took too long to respond. Please try again.');
            } else {
                console.error('Fetch error:', err);
                showAlert('Connection error. Unable to communicate with the prediction server.');
            }
        } finally {
            setSubmittingState(false);
        }
    });

    /**
     * Auto-fill sample values
     */
    sampleBtn.addEventListener('click', () => {
        clearAlerts();
        document.getElementById('area').value = 2450;
        document.getElementById('bedrooms').value = 3;
        document.getElementById('bathrooms').value = 2;
        document.getElementById('floors').value = 2;
        document.getElementById('age').value = 4;
        document.getElementById('parking').value = 2;
    });

    /**
     * Reset form handler
     */
    resetBtn.addEventListener('click', () => {
        clearAlerts();
        form.reset();

        resultCard.classList.add('d-none');
        resultPlaceholder.classList.remove('d-none');
    });
});
