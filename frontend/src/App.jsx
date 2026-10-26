import React, { useState, useEffect } from 'react';
import axios from 'axios';
import {
  Home,
  TrendingUp,
  MapPin,
  CheckCircle2,
  AlertCircle,
  Activity,
  Layers,
  Sparkles,
  RefreshCw,
  Info,
  DollarSign,
  ArrowRight,
  ShieldCheck,
  Zap,
} from 'lucide-react';

// API Base URL - using Vite proxy or direct fallback
const API_BASE = 'http://127.0.0.1:8000';

// Preset property profiles for rapid testing
const PRESETS = {
  bay_area: {
    name: 'Bay Area Coastal',
    MedInc: 8.3,
    HouseAge: 25.0,
    AveRooms: 6.5,
    AveBedrms: 1.05,
    Population: 1100.0,
    AveOccup: 2.6,
    Latitude: 37.85,
    Longitude: -122.25,
  },
  suburban_la: {
    name: 'Suburban Los Angeles',
    MedInc: 4.8,
    HouseAge: 32.0,
    AveRooms: 5.6,
    AveBedrms: 1.1,
    Population: 1650.0,
    AveOccup: 3.1,
    Latitude: 34.15,
    Longitude: -118.3,
  },
  central_valley: {
    name: 'Central Valley Starter',
    MedInc: 2.9,
    HouseAge: 18.0,
    AveRooms: 4.8,
    AveBedrms: 1.08,
    Population: 1400.0,
    AveOccup: 3.4,
    Latitude: 36.75,
    Longitude: -119.8,
  },
};

const DEFAULT_FORM = {
  MedInc: 3.87,
  HouseAge: 28.0,
  AveRooms: 5.4,
  AveBedrms: 1.1,
  Population: 1425.0,
  AveOccup: 3.0,
  Latitude: 34.2,
  Longitude: -118.5,
};

export default function App() {
  const [formData, setFormData] = useState(DEFAULT_FORM);
  const [fieldErrors, setFieldErrors] = useState({});
  const [loading, setLoading] = useState(false);
  const [prediction, setPrediction] = useState(null);
  const [apiError, setApiError] = useState(null);

  // Model metadata and health status from backend
  const [modelInfo, setModelInfo] = useState(null);
  const [healthStatus, setHealthStatus] = useState(null);
  const [activeTab, setActiveTab] = useState('models');

  // Fetch initial service health and real model metrics
  useEffect(() => {
    fetchHealth();
    fetchModelInfo();
  }, []);

  const fetchHealth = async () => {
    try {
      const res = await axios.get(`${API_BASE}/health`);
      setHealthStatus(res.data);
    } catch (err) {
      console.error('Health check failed:', err);
      setHealthStatus({ status: 'offline', model_loaded: false });
    }
  };

  const fetchModelInfo = async () => {
    try {
      const res = await axios.get(`${API_BASE}/model-info`);
      setModelInfo(res.data);
    } catch (err) {
      console.error('Failed to fetch model info:', err);
    }
  };

  // Client-side validation against physical California bounds
  const validateField = (name, value) => {
    const num = parseFloat(value);
    if (isNaN(num)) return 'Must be a valid number';

    switch (name) {
      case 'MedInc':
        if (num < 0.1 || num > 20.0) return 'Must be between $1,000 and $200,000 (0.1 - 20.0)';
        break;
      case 'HouseAge':
        if (num < 1 || num > 100) return 'Must be between 1 and 100 years';
        break;
      case 'AveRooms':
        if (num < 0.5 || num > 50) return 'Must be between 0.5 and 50 rooms';
        break;
      case 'AveBedrms':
        if (num < 0.1 || num > 20) return 'Must be between 0.1 and 20 bedrooms';
        break;
      case 'Population':
        if (num < 1 || num > 50000) return 'Must be between 1 and 50,000 residents';
        break;
      case 'AveOccup':
        if (num < 0.2 || num > 50) return 'Must be between 0.2 and 50 occupants';
        break;
      case 'Latitude':
        if (num < 32.0 || num > 43.0) return 'California latitude bounds: 32.0 to 43.0';
        break;
      case 'Longitude':
        if (num < -125.0 || num > -113.0) return 'California longitude bounds: -125.0 to -113.0';
        break;
      default:
        break;
    }
    return null;
  };

  const handleInputChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({ ...prev, [name]: value }));

    const error = validateField(name, value);
    setFieldErrors((prev) => ({ ...prev, [name]: error }));
  };

  const handlePresetSelect = (presetKey) => {
    const preset = PRESETS[presetKey];
    if (preset) {
      const { name, ...values } = preset;
      setFormData(values);
      setFieldErrors({});
      setPrediction(null);
      setApiError(null);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setApiError(null);

    // Validate all fields
    const errors = {};
    Object.keys(formData).forEach((key) => {
      const err = validateField(key, formData[key]);
      if (err) errors[key] = err;
    });

    if (Object.keys(errors).length > 0) {
      setFieldErrors(errors);
      return;
    }

    setLoading(true);
    try {
      // Cast all to numbers
      const payload = Object.keys(formData).reduce((acc, key) => {
        acc[key] = parseFloat(formData[key]);
        return acc;
      }, {});

      const res = await axios.post(`${API_BASE}/predict`, payload);
      setPrediction(res.data);
    } catch (err) {
      console.error('Prediction request failed:', err);
      if (err.response?.data?.detail) {
        if (Array.isArray(err.response.data.detail)) {
          // Pydantic validation errors
          const errorMsg = err.response.data.detail
            .map((item) => `${item.loc?.slice(-1)[0]}: ${item.msg}`)
            .join(' | ');
          setApiError(errorMsg);
        } else {
          setApiError(String(err.response.data.detail));
        }
      } else {
        setApiError('Unable to connect to the prediction backend service. Is the server running?');
      }
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 selection:bg-indigo-500 selection:text-white">
      {/* Background ambient gradient glow */}
      <div className="fixed inset-0 overflow-hidden pointer-events-none -z-10">
        <div className="absolute -top-40 -left-40 w-96 h-96 bg-indigo-600/15 rounded-full blur-3xl"></div>
        <div className="absolute top-1/3 -right-40 w-96 h-96 bg-cyan-600/10 rounded-full blur-3xl"></div>
        <div className="absolute -bottom-40 left-1/3 w-96 h-96 bg-purple-600/15 rounded-full blur-3xl"></div>
      </div>

      {/* Top Navigation Bar */}
      <header className="border-b border-slate-800/80 bg-slate-950/70 backdrop-blur-md sticky top-0 z-50">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-indigo-600 to-indigo-400 flex items-center justify-center shadow-lg shadow-indigo-500/20">
              <Home className="w-5 h-5 text-white" />
            </div>
            <div>
              <span className="font-bold text-lg text-white tracking-tight flex items-center gap-2">
                HouseVal <span className="text-xs px-2 py-0.5 rounded-full bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 font-medium">Production ML</span>
              </span>
              <p className="text-xs text-slate-400 hidden sm:block">California Housing Valuation Platform</p>
            </div>
          </div>

          <div className="flex items-center space-x-4">
            <div className="flex items-center space-x-2 text-xs px-3 py-1.5 rounded-full bg-slate-900 border border-slate-800">
              <div
                className={`w-2 h-2 rounded-full ${
                  healthStatus?.status === 'healthy' ? 'bg-emerald-400 animate-pulse' : 'bg-red-400'
                }`}
              ></div>
              <span className="text-slate-300 font-medium">
                {healthStatus?.status === 'healthy' ? 'API Online' : 'Connecting...'}
              </span>
            </div>

            <a
              href={`${API_BASE}/docs`}
              target="_blank"
              rel="noreferrer"
              className="text-xs text-slate-400 hover:text-indigo-400 font-medium transition flex items-center gap-1"
            >
              Swagger Docs <ArrowRight className="w-3 h-3" />
            </a>
          </div>
        </div>
      </header>

      {/* Main Container */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 space-y-8">
        {/* Hero Section */}
        <div className="text-center max-w-3xl mx-auto space-y-3 pt-2">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-950/60 border border-indigo-800/50 text-indigo-300 text-xs font-medium">
            <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
            <span>End-to-End Scikit-Learn Pipeline & FastAPI Integration</span>
          </div>
          <h1 className="text-3xl sm:text-4xl lg:text-5xl font-extrabold text-white tracking-tight">
            California House Price <span className="text-transparent bg-clip-text bg-gradient-to-r from-indigo-400 via-sky-300 to-indigo-200">Intelligence</span>
          </h1>
          <p className="text-slate-400 text-sm sm:text-base leading-relaxed">
            Enter census block metrics or pick a real-world regional profile to run real-time inference through our cross-validated Random Forest pipeline.
          </p>
        </div>

        {/* Preset Selector */}
        <div className="flex flex-wrap items-center justify-center gap-2 pt-1">
          <span className="text-xs text-slate-400 font-medium mr-1 flex items-center gap-1">
            <Zap className="w-3.5 h-3.5 text-amber-400" /> Quick Presets:
          </span>
          {Object.entries(PRESETS).map(([key, preset]) => (
            <button
              key={key}
              type="button"
              onClick={() => handlePresetSelect(key)}
              className="text-xs px-3.5 py-1.5 rounded-lg bg-slate-900/90 hover:bg-slate-800 text-slate-300 hover:text-white border border-slate-800 hover:border-slate-700 transition font-medium cursor-pointer"
            >
              {preset.name}
            </button>
          ))}
          <button
            type="button"
            onClick={() => {
              setFormData(DEFAULT_FORM);
              setFieldErrors({});
              setPrediction(null);
            }}
            className="text-xs px-2.5 py-1.5 rounded-lg bg-slate-900 text-slate-400 hover:text-slate-200 border border-slate-800/80 transition cursor-pointer flex items-center gap-1"
            title="Reset to Medians"
          >
            <RefreshCw className="w-3 h-3" /> Reset
          </button>
        </div>

        {/* Main Grid: Form (Left) & Prediction Output / Model Info (Right) */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Left Column: Input Form (7 cols) */}
          <div className="lg:col-span-7 bg-slate-900/60 backdrop-blur-xl border border-slate-800/80 rounded-2xl p-6 sm:p-7 shadow-xl space-y-6">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-4">
              <div className="flex items-center space-x-2.5">
                <div className="p-2 rounded-lg bg-indigo-500/10 text-indigo-400">
                  <Sliders className="w-5 h-5" />
                </div>
                <div>
                  <h2 className="text-lg font-semibold text-white">Property & Block Parameters</h2>
                  <p className="text-xs text-slate-400">Features processed by ColumnTransformer with median imputation & scaling</p>
                </div>
              </div>
            </div>

            {apiError && (
              <div className="p-4 rounded-xl bg-red-950/40 border border-red-800/60 flex items-start gap-3 text-red-200 text-xs">
                <AlertCircle className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <p className="font-semibold text-red-300">Inference Request Failed</p>
                  <p className="text-red-300/90">{apiError}</p>
                </div>
              </div>
            )}

            <form onSubmit={handleSubmit} className="space-y-5">
              {/* Group 1: Socio-Economic */}
              <div className="space-y-3">
                <span className="text-xs font-semibold text-indigo-400 uppercase tracking-wider flex items-center gap-1.5">
                  <DollarSign className="w-3.5 h-3.5" /> Economic & Structure
                </span>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {/* MedInc */}
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5 flex justify-between">
                      <span>Median Income ($10k)</span>
                      <span className="text-slate-500 text-[11px]">0.1 - 20.0</span>
                    </label>
                    <input
                      type="number"
                      step="0.01"
                      name="MedInc"
                      value={formData.MedInc}
                      onChange={handleInputChange}
                      className={`w-full px-3.5 py-2.5 rounded-xl bg-slate-950/70 border ${
                        fieldErrors.MedInc ? 'border-red-500' : 'border-slate-800 focus:border-indigo-500'
                      } text-white text-sm focus:outline-none transition`}
                      placeholder="e.g. 3.87 ($38,700)"
                      required
                    />
                    {fieldErrors.MedInc && <p className="text-[11px] text-red-400 mt-1">{fieldErrors.MedInc}</p>}
                  </div>

                  {/* HouseAge */}
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5 flex justify-between">
                      <span>Median House Age</span>
                      <span className="text-slate-500 text-[11px]">1 - 100 yrs</span>
                    </label>
                    <input
                      type="number"
                      step="1"
                      name="HouseAge"
                      value={formData.HouseAge}
                      onChange={handleInputChange}
                      className={`w-full px-3.5 py-2.5 rounded-xl bg-slate-950/70 border ${
                        fieldErrors.HouseAge ? 'border-red-500' : 'border-slate-800 focus:border-indigo-500'
                      } text-white text-sm focus:outline-none transition`}
                      placeholder="e.g. 28"
                      required
                    />
                    {fieldErrors.HouseAge && <p className="text-[11px] text-red-400 mt-1">{fieldErrors.HouseAge}</p>}
                  </div>

                  {/* AveRooms */}
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5 flex justify-between">
                      <span>Avg Rooms / Home</span>
                      <span className="text-slate-500 text-[11px]">0.5 - 50.0</span>
                    </label>
                    <input
                      type="number"
                      step="0.1"
                      name="AveRooms"
                      value={formData.AveRooms}
                      onChange={handleInputChange}
                      className={`w-full px-3.5 py-2.5 rounded-xl bg-slate-950/70 border ${
                        fieldErrors.AveRooms ? 'border-red-500' : 'border-slate-800 focus:border-indigo-500'
                      } text-white text-sm focus:outline-none transition`}
                      placeholder="e.g. 5.4"
                      required
                    />
                    {fieldErrors.AveRooms && <p className="text-[11px] text-red-400 mt-1">{fieldErrors.AveRooms}</p>}
                  </div>

                  {/* AveBedrms */}
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5 flex justify-between">
                      <span>Avg Bedrooms / Home</span>
                      <span className="text-slate-500 text-[11px]">0.1 - 20.0</span>
                    </label>
                    <input
                      type="number"
                      step="0.05"
                      name="AveBedrms"
                      value={formData.AveBedrms}
                      onChange={handleInputChange}
                      className={`w-full px-3.5 py-2.5 rounded-xl bg-slate-950/70 border ${
                        fieldErrors.AveBedrms ? 'border-red-500' : 'border-slate-800 focus:border-indigo-500'
                      } text-white text-sm focus:outline-none transition`}
                      placeholder="e.g. 1.09"
                      required
                    />
                    {fieldErrors.AveBedrms && <p className="text-[11px] text-red-400 mt-1">{fieldErrors.AveBedrms}</p>}
                  </div>
                </div>
              </div>

              {/* Group 2: Demographics & Geo */}
              <div className="space-y-3 pt-2">
                <span className="text-xs font-semibold text-sky-400 uppercase tracking-wider flex items-center gap-1.5">
                  <MapPin className="w-3.5 h-3.5" /> Demographics & Coordinates
                </span>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {/* Population */}
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5 flex justify-between">
                      <span>Block Population</span>
                      <span className="text-slate-500 text-[11px]">1 - 50,000</span>
                    </label>
                    <input
                      type="number"
                      step="10"
                      name="Population"
                      value={formData.Population}
                      onChange={handleInputChange}
                      className={`w-full px-3.5 py-2.5 rounded-xl bg-slate-950/70 border ${
                        fieldErrors.Population ? 'border-red-500' : 'border-slate-800 focus:border-indigo-500'
                      } text-white text-sm focus:outline-none transition`}
                      placeholder="e.g. 1425"
                      required
                    />
                    {fieldErrors.Population && <p className="text-[11px] text-red-400 mt-1">{fieldErrors.Population}</p>}
                  </div>

                  {/* AveOccup */}
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5 flex justify-between">
                      <span>Avg Household Occupancy</span>
                      <span className="text-slate-500 text-[11px]">0.2 - 50.0</span>
                    </label>
                    <input
                      type="number"
                      step="0.1"
                      name="AveOccup"
                      value={formData.AveOccup}
                      onChange={handleInputChange}
                      className={`w-full px-3.5 py-2.5 rounded-xl bg-slate-950/70 border ${
                        fieldErrors.AveOccup ? 'border-red-500' : 'border-slate-800 focus:border-indigo-500'
                      } text-white text-sm focus:outline-none transition`}
                      placeholder="e.g. 3.0"
                      required
                    />
                    {fieldErrors.AveOccup && <p className="text-[11px] text-red-400 mt-1">{fieldErrors.AveOccup}</p>}
                  </div>

                  {/* Latitude */}
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5 flex justify-between">
                      <span>Latitude (°N)</span>
                      <span className="text-slate-500 text-[11px]">32.0 to 43.0</span>
                    </label>
                    <input
                      type="number"
                      step="0.01"
                      name="Latitude"
                      value={formData.Latitude}
                      onChange={handleInputChange}
                      className={`w-full px-3.5 py-2.5 rounded-xl bg-slate-950/70 border ${
                        fieldErrors.Latitude ? 'border-red-500' : 'border-slate-800 focus:border-indigo-500'
                      } text-white text-sm focus:outline-none transition`}
                      placeholder="e.g. 34.2"
                      required
                    />
                    {fieldErrors.Latitude && <p className="text-[11px] text-red-400 mt-1">{fieldErrors.Latitude}</p>}
                  </div>

                  {/* Longitude */}
                  <div>
                    <label className="block text-xs font-medium text-slate-300 mb-1.5 flex justify-between">
                      <span>Longitude (°W)</span>
                      <span className="text-slate-500 text-[11px]">-125.0 to -113.0</span>
                    </label>
                    <input
                      type="number"
                      step="0.01"
                      name="Longitude"
                      value={formData.Longitude}
                      onChange={handleInputChange}
                      className={`w-full px-3.5 py-2.5 rounded-xl bg-slate-950/70 border ${
                        fieldErrors.Longitude ? 'border-red-500' : 'border-slate-800 focus:border-indigo-500'
                      } text-white text-sm focus:outline-none transition`}
                      placeholder="e.g. -118.5"
                      required
                    />
                    {fieldErrors.Longitude && <p className="text-[11px] text-red-400 mt-1">{fieldErrors.Longitude}</p>}
                  </div>
                </div>
              </div>

              {/* Submit Button */}
              <button
                type="submit"
                disabled={loading}
                className="w-full mt-4 py-3.5 px-4 rounded-xl font-semibold text-white bg-gradient-to-r from-indigo-600 via-indigo-500 to-sky-500 hover:from-indigo-500 hover:to-sky-400 active:scale-[0.99] transition duration-200 shadow-lg shadow-indigo-600/25 flex items-center justify-center space-x-2 cursor-pointer disabled:opacity-60 disabled:cursor-not-allowed"
              >
                {loading ? (
                  <>
                    <RefreshCw className="w-5 h-5 animate-spin text-white" />
                    <span>Executing ML Pipeline...</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="w-5 h-5" />
                    <span>Estimate House Value</span>
                  </>
                )}
              </button>
            </form>
          </div>

          {/* Right Column: Prediction Result & Performance Dashboard (5 cols) */}
          <div className="lg:col-span-5 space-y-6">
            {/* Prediction Output Card */}
            <div className="bg-gradient-to-b from-slate-900/90 to-slate-900/50 backdrop-blur-xl border border-slate-800 rounded-2xl p-6 sm:p-7 shadow-xl space-y-5">
              <div className="flex items-center justify-between border-b border-slate-800/80 pb-4">
                <span className="text-xs font-semibold text-indigo-400 uppercase tracking-wider flex items-center gap-1.5">
                  <Activity className="w-4 h-4" /> Valuation Output
                </span>
                <span className="text-xs text-slate-400">Target Metric: Median House Value</span>
              </div>

              {prediction ? (
                <div className="space-y-5 animate-fadeIn">
                  <div className="p-6 rounded-2xl bg-gradient-to-br from-indigo-950/70 via-slate-900 to-slate-900/90 border border-indigo-700/40 text-center space-y-2 shadow-inner">
                    <p className="text-xs text-indigo-300 font-medium tracking-wide">ESTIMATED PROPERTY VALUE</p>
                    <p className="text-4xl sm:text-5xl font-black text-transparent bg-clip-text bg-gradient-to-r from-white via-indigo-100 to-sky-200 tracking-tight">
                      {prediction.formatted_price}
                    </p>
                    <p className="text-xs text-slate-400 pt-1">
                      Raw Target Value: <span className="text-slate-200 font-mono font-medium">{prediction.predicted_raw}</span> ($100k units)
                    </p>
                  </div>

                  <div className="space-y-2 text-xs">
                    <div className="flex justify-between py-2 border-b border-slate-800/60">
                      <span className="text-slate-400">Serving Algorithm:</span>
                      <span className="text-white font-medium">{prediction.model_name}</span>
                    </div>
                    <div className="flex justify-between py-2 border-b border-slate-800/60">
                      <span className="text-slate-400">Pipeline Preprocessing:</span>
                      <span className="text-white font-medium">SimpleImputer + StandardScaler</span>
                    </div>
                    <div className="flex justify-between py-2">
                      <span className="text-slate-400">Inference Status:</span>
                      <span className="text-emerald-400 font-medium flex items-center gap-1">
                        <CheckCircle2 className="w-3.5 h-3.5" /> 200 OK Validated
                      </span>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-12 px-4 text-center space-y-3">
                  <div className="w-12 h-12 rounded-2xl bg-slate-800/60 flex items-center justify-center mx-auto text-slate-500">
                    <Home className="w-6 h-6" />
                  </div>
                  <h3 className="text-sm font-semibold text-slate-300">Ready for Inference</h3>
                  <p className="text-xs text-slate-500 max-w-xs mx-auto">
                    Fill the form or click one of the quick regional presets above to generate a valuation estimate.
                  </p>
                </div>
              )}
            </div>

            {/* Real Model Performance Section */}
            <div className="bg-slate-900/60 backdrop-blur-xl border border-slate-800/80 rounded-2xl p-6 shadow-xl space-y-4">
              <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                <div className="flex items-center space-x-2">
                  <TrendingUp className="w-4 h-4 text-emerald-400" />
                  <h3 className="text-sm font-semibold text-white">Production Model Performance</h3>
                </div>
                <span className="text-[11px] text-slate-400 bg-slate-800 px-2 py-0.5 rounded-full font-mono">
                  {modelInfo?.model_name || 'Loading...'}
                </span>
              </div>

              {modelInfo ? (
                <div className="space-y-4">
                  {/* Real Metrics 3-Card Grid */}
                  <div className="grid grid-cols-3 gap-3">
                    <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80 text-center">
                      <p className="text-[10px] text-slate-400 font-medium">Test R² Score</p>
                      <p className="text-lg font-bold text-indigo-400 mt-0.5 font-mono">
                        {modelInfo.metrics.r2.toFixed(4)}
                      </p>
                      <span className="text-[9px] text-slate-500">Variance explained</span>
                    </div>
                    <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80 text-center">
                      <p className="text-[10px] text-slate-400 font-medium">Test MAE</p>
                      <p className="text-lg font-bold text-sky-400 mt-0.5 font-mono">
                        {modelInfo.metrics.mae.toFixed(4)}
                      </p>
                      <span className="text-[9px] text-slate-500">~${Math.round(modelInfo.metrics.mae * 100000).toLocaleString()}</span>
                    </div>
                    <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80 text-center">
                      <p className="text-[10px] text-slate-400 font-medium">Test RMSE</p>
                      <p className="text-lg font-bold text-emerald-400 mt-0.5 font-mono">
                        {modelInfo.metrics.rmse.toFixed(4)}
                      </p>
                      <span className="text-[9px] text-slate-500">~${Math.round(modelInfo.metrics.rmse * 100000).toLocaleString()}</span>
                    </div>
                  </div>

                  {/* Benchmark Comparison Table */}
                  {modelInfo.all_models && (
                    <div className="space-y-2 pt-1">
                      <p className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider">
                        Held-Out Test Set Comparison
                      </p>
                      <div className="overflow-hidden rounded-xl border border-slate-800 text-xs">
                        <table className="w-full text-left">
                          <thead className="bg-slate-950/80 text-slate-400 text-[11px]">
                            <tr>
                              <th className="py-2 px-3">Model</th>
                              <th className="py-2 px-2 text-right">R²</th>
                              <th className="py-2 px-2 text-right">MAE</th>
                              <th className="py-2 px-3 text-right">RMSE</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60 bg-slate-900/40 font-mono">
                            {Object.entries(modelInfo.all_models).map(([name, m]) => (
                              <tr
                                key={name}
                                className={
                                  name === modelInfo.model_name
                                    ? 'bg-indigo-950/40 text-indigo-200 font-semibold'
                                    : 'text-slate-300'
                                }
                              >
                                <td className="py-2 px-3 font-sans flex items-center gap-1.5">
                                  {name === modelInfo.model_name && (
                                    <span className="w-1.5 h-1.5 rounded-full bg-indigo-400"></span>
                                  )}
                                  {name}
                                </td>
                                <td className="py-2 px-2 text-right">{m.r2.toFixed(4)}</td>
                                <td className="py-2 px-2 text-right">{m.mae.toFixed(4)}</td>
                                <td className="py-2 px-3 text-right">{m.rmse.toFixed(4)}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {/* Training Metadata Footer */}
                  <div className="text-[11px] text-slate-500 flex flex-wrap justify-between pt-1 border-t border-slate-800/60">
                    <span>Evaluated on 4,125 held-out test blocks</span>
                    <span>5-Fold Cross Validation</span>
                  </div>
                </div>
              ) : (
                <div className="py-6 text-center text-xs text-slate-500">
                  <RefreshCw className="w-4 h-4 animate-spin mx-auto mb-2 text-slate-400" />
                  Loading real benchmark metrics from /model-info...
                </div>
              )}
            </div>
          </div>
        </div>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-800/80 mt-16 py-6 text-center text-xs text-slate-500">
        <p>
          Full Stack Machine Learning Portfolio Project • FastAPI + Scikit-Learn + React + Tailwind CSS
        </p>
      </footer>
    </div>
  );
}
