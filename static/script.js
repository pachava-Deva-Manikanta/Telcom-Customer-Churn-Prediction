const form = document.getElementById('churnForm');
const submitBtn = document.getElementById('submitBtn');
const resultCard = document.getElementById('resultCard');

form.addEventListener('submit', async (e) => {
  e.preventDefault();

  // Button loading state
  submitBtn.disabled = true;
  submitBtn.querySelector('.btn-text').textContent = 'Analyzing...';
  submitBtn.querySelector('.btn-icon').textContent = '⟳';

  // Build payload
  const formData = new FormData(form);
  const payload = {};
  formData.forEach((value, key) => {
    // Coerce numeric fields
    if (['tenure', 'SeniorCitizen'].includes(key)) {
      payload[key] = parseInt(value);
    } else if (['MonthlyCharges', 'TotalCharges'].includes(key)) {
      payload[key] = parseFloat(value);
    } else {
      payload[key] = value;
    }
  });

  try {
    const response = await fetch('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });

    if (!response.ok) {
      const err = await response.json();
      throw new Error(err.detail || 'Prediction failed');
    }

    const data = await response.json();
    renderResult(data);

  } catch (err) {
    alert('Error: ' + err.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.querySelector('.btn-text').textContent = 'Run Prediction';
    submitBtn.querySelector('.btn-icon').textContent = '→';
  }
});

function renderResult(data) {
  const { churn_prediction, churn_probability, risk_level, message } = data;
  const pct = (churn_probability * 100).toFixed(1);

  // Verdict
  document.getElementById('resultIcon').textContent = churn_prediction ? '⚠️' : '✅';
  document.getElementById('resultVerdict').textContent = churn_prediction
    ? 'Likely to Churn'
    : 'Likely to Stay';

  // Risk badge
  const badge = document.getElementById('riskBadge');
  badge.textContent = risk_level + ' Risk';
  badge.className = 'risk-badge risk-' + risk_level.toLowerCase();

  // Probability bar
  const fill = document.getElementById('probFill');
  const thumb = document.getElementById('probThumb');
  const colorMap = { Low: '#4fffb0', Medium: '#ffb74f', High: '#ff4f6a' };
  fill.style.background = colorMap[risk_level];
  fill.style.width = `${pct}%`;
  thumb.style.left = `calc(${pct}% - 9px)`;
  thumb.style.borderColor = colorMap[risk_level];
  thumb.style.boxShadow = `0 0 10px ${colorMap[risk_level]}88`;

  document.getElementById('probValue').textContent = pct + '%';
  document.getElementById('probValue').style.color = colorMap[risk_level];
  document.getElementById('resultMessage').textContent = message;

  // Show card
  resultCard.classList.remove('hidden');
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
}