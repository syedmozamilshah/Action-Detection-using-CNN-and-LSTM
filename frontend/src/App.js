import React, { useState } from 'react';
import './App.css';

const API_URL = 'https://syedmozamilsherazi--action-recognition-api-web-app.modal.run/predict';

function App() {
  const [currentPage, setCurrentPage] = useState('landing');
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragActive, setDragActive] = useState(false);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleSubmit = async () => {
    if (!selectedFile) {
      setError('Please select an image first');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await fetch(API_URL, {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error('Failed to get prediction');
      }

      const data = await response.json();
      setResult({
        action: data.predicted_action,
        confidence: (data.confidence * 100).toFixed(1)
      });
    } catch (err) {
      setError(err.message || 'Something went wrong');
    } finally {
      setLoading(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setDragActive(true);
  };

  const handleDragLeave = () => {
    setDragActive(false);
  };

  const resetUpload = () => {
    setSelectedFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
  };

  const actions = [
    { name: 'Running', icon: '🏃' },
    { name: 'Climbing', icon: '🧗' },
    { name: 'Reading', icon: '📖' },
    { name: 'Drinking', icon: '🥤' },
    { name: 'Applauding', icon: '👏' },
    { name: 'Waving', icon: '👋' },
    { name: 'Brushing Teeth', icon: '🪥' },
    { name: 'Riding Bike', icon: '🚴' },
  ];

  // Landing Page
  if (currentPage === 'landing') {
    return (
      <div className="landing">
        <nav className="nav">
          <div className="logo">
            <span className="logo-icon">🎯</span>
            <span>ActionAI</span>
          </div>
          <button className="nav-btn" onClick={() => setCurrentPage('app')}>
            Try Now
          </button>
        </nav>

        <section className="hero">
          <div className="hero-content">
            <div className="hero-badge">CNN + LSTM Powered</div>
            <h1>Recognize Human Actions<br />from Images</h1>
            <p>
              Advanced deep learning model trained on Stanford-40 dataset. 
              Upload any image and instantly identify the action being performed.
            </p>
            <div className="hero-buttons">
              <button className="btn-primary" onClick={() => setCurrentPage('app')}>
                Start Recognition
                <span>→</span>
              </button>
              <a href="#features" className="btn-secondary">Learn More</a>
            </div>
          </div>
          <div className="hero-visual">
            <div className="visual-card">
              <div className="visual-preview">
                <div className="preview-placeholder">
                  <span>🖼️</span>
                </div>
              </div>
              <div className="visual-result">
                <div className="result-label">Detected Action</div>
                <div className="result-value">Running</div>
                <div className="result-conf">94.5% confidence</div>
              </div>
            </div>
          </div>
        </section>

        <section id="features" className="features">
          <h2>Supported Actions</h2>
          <p className="features-subtitle">Our model can recognize these 8 human actions with high accuracy</p>
          <div className="actions-grid">
            {actions.map((action, i) => (
              <div key={i} className="action-card">
                <span className="action-icon">{action.icon}</span>
                <span className="action-name">{action.name}</span>
              </div>
            ))}
          </div>
        </section>

        <section className="tech">
          <h2>How It Works</h2>
          <div className="tech-grid">
            <div className="tech-card">
              <div className="tech-number">01</div>
              <h3>Upload Image</h3>
              <p>Select or drag & drop any image containing a person performing an action</p>
            </div>
            <div className="tech-card">
              <div className="tech-number">02</div>
              <h3>CNN Processing</h3>
              <p>ResNet50 extracts spatial features from the image for analysis</p>
            </div>
            <div className="tech-card">
              <div className="tech-number">03</div>
              <h3>LSTM Classification</h3>
              <p>LSTM network processes features to classify the action</p>
            </div>
            <div className="tech-card">
              <div className="tech-number">04</div>
              <h3>Get Results</h3>
              <p>Receive instant prediction with confidence score</p>
            </div>
          </div>
        </section>

        <section className="stats">
          <div className="stat">
            <div className="stat-value">8</div>
            <div className="stat-label">Action Classes</div>
          </div>
          <div className="stat">
            <div className="stat-value">~85%</div>
            <div className="stat-label">Test Accuracy</div>
          </div>
          <div className="stat">
            <div className="stat-value">GPU</div>
            <div className="stat-label">Accelerated</div>
          </div>
          <div className="stat">
            <div className="stat-value">&lt;2s</div>
            <div className="stat-label">Response Time</div>
          </div>
        </section>

        <footer className="footer">
          <p>Built with TensorFlow & Keras | Deployed on Modal.com</p>
          <p className="footer-author">By Syed Mozamil Shah — Reg ID: 221418</p>
        </footer>
      </div>
    );
  }

  // App Page
  return (
    <div className="app-page">
      <nav className="nav nav-app">
        <div className="logo" onClick={() => setCurrentPage('landing')} style={{ cursor: 'pointer' }}>
          <span className="logo-icon">🎯</span>
          <span>ActionAI</span>
        </div>
        <button className="nav-btn-outline" onClick={() => setCurrentPage('landing')}>
          ← Back
        </button>
      </nav>

      <main className="main">
        <div className="app-container">
          <div className="app-header">
            <h1>Action Recognition</h1>
            <p>Upload an image to detect the human action</p>
          </div>

          <div 
            className={`upload-zone ${dragActive ? 'drag-active' : ''} ${preview ? 'has-preview' : ''}`}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
          >
            {preview ? (
              <div className="preview-container">
                <img src={preview} alt="Preview" className="preview-image" />
                <button className="remove-btn" onClick={resetUpload}>×</button>
              </div>
            ) : (
              <div className="upload-content">
                <div className="upload-icon">
                  <svg width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                    <polyline points="17,8 12,3 7,8" />
                    <line x1="12" y1="3" x2="12" y2="15" />
                  </svg>
                </div>
                <p className="upload-text">Drag & drop your image here</p>
                <p className="upload-or">or</p>
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  id="file-input"
                  hidden
                />
                <label htmlFor="file-input" className="browse-button">
                  Browse Files
                </label>
                <p className="upload-hint">Supports JPG, PNG, WebP</p>
              </div>
            )}
          </div>

          <button 
            className={`analyze-btn ${loading ? 'loading' : ''}`}
            onClick={handleSubmit}
            disabled={!selectedFile || loading}
          >
            {loading ? (
              <>
                <span className="spinner"></span>
                Analyzing...
              </>
            ) : (
              'Analyze Image'
            )}
          </button>

          {error && (
            <div className="error-message">
              <span>⚠️</span> {error}
            </div>
          )}

          {result && (
            <div className="result-card">
              <div className="result-header">
                <span className="result-icon">✓</span>
                <span>Action Detected</span>
              </div>
              <div className="result-action">
                {result.action.replace(/_/g, ' ')}
              </div>
              <div className="result-confidence">
                <div className="confidence-bar">
                  <div 
                    className="confidence-fill" 
                    style={{ width: `${result.confidence}%` }}
                  ></div>
                </div>
                <span className="confidence-text">{result.confidence}% confidence</span>
              </div>
            </div>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
