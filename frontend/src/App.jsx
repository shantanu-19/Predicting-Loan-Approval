import React, { useState } from 'react';
import './index.css';

function App() {
  const [formData, setFormData] = useState({
    Gender: 1, // Male
    Married: 1, // Yes
    Dependents: 0,
    Education: 0, // Graduate
    Self_Employed: 0, // No
    ApplicantIncome: 5000,
    CoapplicantIncome: 0,
    LoanAmount: 150,
    Loan_Amount_Term: 360,
    Credit_History: 1.0,
    Property_Area: 1 // Semiurban
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleChange = (e) => {
    const { name, value, type } = e.target;
    let parsedValue = value;
    
    if (type === 'number' || type === 'select-one') {
      parsedValue = parseFloat(value);
    }
    
    setFormData(prev => ({
      ...prev,
      [name]: parsedValue
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch('http://localhost:8080/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(formData),
      });

      if (!response.ok) {
        throw new Error('Failed to get prediction from the server.');
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || 'An error occurred.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      <header>
        <h1>Smart Loan Predictor</h1>
        <p>Advanced AI to evaluate your loan application instantly</p>
      </header>

      <main className="main-content">
        <div className="card form-container">
          <form onSubmit={handleSubmit}>
            <div className="grid-2">
              <div className="form-group">
                <label>Gender</label>
                <select className="form-control" name="Gender" value={formData.Gender} onChange={handleChange}>
                  <option value={1}>Male</option>
                  <option value={0}>Female</option>
                </select>
              </div>
              
              <div className="form-group">
                <label>Married</label>
                <select className="form-control" name="Married" value={formData.Married} onChange={handleChange}>
                  <option value={1}>Yes</option>
                  <option value={0}>No</option>
                </select>
              </div>
            </div>

            <div className="grid-2">
              <div className="form-group">
                <label>Dependents</label>
                <select className="form-control" name="Dependents" value={formData.Dependents} onChange={handleChange}>
                  <option value={0}>0</option>
                  <option value={1}>1</option>
                  <option value={2}>2</option>
                  <option value={3}>3+</option>
                </select>
              </div>
              
              <div className="form-group">
                <label>Education</label>
                <select className="form-control" name="Education" value={formData.Education} onChange={handleChange}>
                  <option value={0}>Graduate</option>
                  <option value={1}>Not Graduate</option>
                </select>
              </div>
            </div>

            <div className="grid-2">
              <div className="form-group">
                <label>Self Employed</label>
                <select className="form-control" name="Self_Employed" value={formData.Self_Employed} onChange={handleChange}>
                  <option value={1}>Yes</option>
                  <option value={0}>No</option>
                </select>
              </div>
              
              <div className="form-group">
                <label>Credit History</label>
                <select className="form-control" name="Credit_History" value={formData.Credit_History} onChange={handleChange}>
                  <option value={1.0}>Good (1.0)</option>
                  <option value={0.0}>Bad (0.0)</option>
                </select>
              </div>
            </div>

            <div className="grid-2">
              <div className="form-group">
                <label>Applicant Income (₹)</label>
                <input type="number" className="form-control" name="ApplicantIncome" value={formData.ApplicantIncome} onChange={handleChange} required />
              </div>
              
              <div className="form-group">
                <label>Co-applicant Income (₹)</label>
                <input type="number" className="form-control" name="CoapplicantIncome" value={formData.CoapplicantIncome} onChange={handleChange} required />
              </div>
            </div>

            <div className="grid-2">
              <div className="form-group">
                <label>Loan Amount (k₹)</label>
                <input type="number" className="form-control" name="LoanAmount" value={formData.LoanAmount} onChange={handleChange} required />
              </div>
              
              <div className="form-group">
                <label>Loan Amount Term (days)</label>
                <input type="number" className="form-control" name="Loan_Amount_Term" value={formData.Loan_Amount_Term} onChange={handleChange} required />
              </div>
            </div>

            <div className="form-group">
              <label>Property Area</label>
              <select className="form-control" name="Property_Area" value={formData.Property_Area} onChange={handleChange}>
                <option value={2}>Urban</option>
                <option value={1}>Semiurban</option>
                <option value={0}>Rural</option>
              </select>
            </div>

            <button type="submit" className="btn" disabled={loading}>
              {loading ? 'Analyzing...' : 'Predict Approval'}
            </button>
          </form>
        </div>

        <div className="result-container">
          {loading && (
            <div className="card result-card">
              <div className="spinner"></div>
              <p>Our AI model is evaluating your application...</p>
            </div>
          )}

          {!loading && !result && !error && (
            <div className="card result-card" style={{ opacity: 0.7 }}>
              <div className="icon">📊</div>
              <p>Fill out the form to see your loan prediction result.</p>
            </div>
          )}

          {!loading && error && (
            <div className="card result-card">
              <div className="icon">⚠️</div>
              <p className="status-rejected">{error}</p>
              <p className="result-prob" style={{marginTop: '1rem'}}>Ensure the backend API is running on port 8080.</p>
            </div>
          )}

          {!loading && result && (
            <div className="card result-card">
              <div className="icon">{result.status === 'Approved' ? '✅' : '❌'}</div>
              <h2 className="result-title">Prediction Status</h2>
              <div className={`result-value ${result.status === 'Approved' ? 'status-approved' : 'status-rejected'}`}>
                {result.status}
              </div>
              {result.probability !== null && (
                <p className="result-prob">
                  Confidence: {(result.probability * 100).toFixed(1)}%
                </p>
              )}
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
