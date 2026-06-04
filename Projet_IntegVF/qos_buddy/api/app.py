from __future__ import annotations

import os

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from qos_buddy.agents.dso3_agent import DSO3Agent

from .stream_service import QoSBuddyStreamService
from .forecast_stream_service import ForecastingStreamService


workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Services
service = QoSBuddyStreamService(workspace_root=workspace_root)
forecast_service = ForecastingStreamService(workspace_root=workspace_root)



agent = DSO3Agent()



def _inverse_transform_features(scaler, rows: np.ndarray, columns: list[str]) -> np.ndarray:
    """Avoid sklearn warning: scaler fitted with DataFrame feature names."""
    df = pd.DataFrame(np.asarray(rows), columns=columns)
    out = scaler.inverse_transform(df)
    return np.asarray(out)


app = FastAPI(title="QoS Buddy API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/dso3/recommendation")
def get_dso3_recommendation(payload: dict):
    return agent.generate_event_recommendation(payload)

@app.on_event("startup")
async def on_startup() -> None:
    await service.initialize()
    await forecast_service.initialize()
    service.set_forecast_ingest(forecast_service.ingest_telemetry_row)


@app.on_event("shutdown")
async def on_shutdown() -> None:
    await service.stop_stream()
    await forecast_service.stop_stream()


@app.get("/health")
async def health() -> dict:
    try:
        status = await service.status()
        forecast_status = await forecast_service.status()
        return {
            "ok": True,
            "normal_stream": status,
            "forecast_stream": forecast_status,
        }
    except Exception as e:
        print(f"[API] health check error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Health check failed: {str(e)}")


@app.post("/api/stream/start")
async def start_stream(
    rows_per_second: float = Query(default=2.0, ge=0.1, le=50.0),
    max_rows: int | None = Query(default=None, ge=10),
    loop: bool = Query(default=True),
) -> dict:
    try:
        await service.start_stream(rows_per_second=rows_per_second, max_rows=max_rows, loop=loop)
        return {"started": True, "error": None}
    except Exception as e:
        print(f"[API] start_stream error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to start stream: {str(e)}")


@app.post("/api/stream/stop")
async def stop_stream() -> dict:
    try:
        await service.stop_stream()
        return {"stopped": True, "error": None}
    except Exception as e:
        print(f"[API] stop_stream error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to stop stream: {str(e)}")


@app.get("/api/stream/status")
async def stream_status() -> dict:
    return await service.status()


@app.get("/api/stream/metrics")
async def stream_metrics(limit: int = Query(default=120, ge=1, le=1000)) -> list[dict]:
    return await service.list_metrics(limit=limit)


@app.get("/api/stream/events")
async def stream_events():
    return StreamingResponse(service.broker.subscribe(), media_type="text/event-stream")


@app.post("/api/forecast-stream/start")
async def start_forecast_stream() -> dict:
    try:
        await forecast_service.start_stream()
        return {"started": True, "error": None}
    except Exception as e:
        print(f"[API] start_forecast_stream error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to start forecast stream: {str(e)}")


@app.post("/api/forecast-stream/stop")
async def stop_forecast_stream() -> dict:
    try:
        await forecast_service.stop_stream()
        return {"stopped": True, "error": None}
    except Exception as e:
        print(f"[API] stop_forecast_stream error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to stop forecast stream: {str(e)}")


@app.get("/api/forecast-stream/status")
async def forecast_stream_status() -> dict:
    return await forecast_service.status()


@app.get("/api/forecast-stream/events")
async def forecast_stream_events():
    async def event_generator():
        runtime = forecast_service._runtime
        if runtime is None:
            return
        
        last_idx = 0
        
        while forecast_service.is_running:
            try:
                current_reports = runtime.dso4_consumer.generated_reports
                
                for report_event in current_reports[last_idx:]:
                    anomaly_event = report_event.recommendation_event.anomaly_event
                    # Dans la boucle event_generator, remplacez la construction de event_data par :

                    reconstruction_error = float(anomaly_event.reconstruction_error)
                    threshold = float(anomaly_event.threshold)

                    # Score normalisé entre 0 et 1 (peut dépasser 1, on clamp)
                    # normalized_score = min(1.0, reconstruction_error / threshold) if threshold > 0 else 1.0
                    import numpy as np

                    ratio = reconstruction_error / threshold
                    normalized_score = 1 / (1 + np.exp(-np.log1p(ratio)))

                    event_data = {
                        "type": "forecast_anomaly",
                        "id": anomaly_event.event_id,          # must always be set
                        "forecastIndex": getattr(anomaly_event, "forecast_index", 1),
                        "network": anomaly_event.network_type,
                        "timestamp": anomaly_event.timestamp.isoformat() if hasattr(anomaly_event.timestamp, 'isoformat') else str(anomaly_event.timestamp),
                        "metric": "latency_ms",
                        "reconstruction_error": reconstruction_error,
                        "threshold": threshold,
                        "severity_score": normalized_score,
                        "severity": anomaly_event.severity_label,
                    }
                    
                    import json
                    yield f"data: {json.dumps(event_data)}\n\n"
                
                last_idx = len(current_reports)
                
                import asyncio
                await asyncio.sleep(2)
            
            except Exception as e:
                print(f"[API] forecast event stream error: {e}")
                break
    
    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/anomalies")
async def anomalies() -> list[dict]:
    return await forecast_service.list_anomalies()


@app.get("/api/anomalies/{anomaly_id}")
async def anomaly_report(anomaly_id: str) -> dict:
    result = await forecast_service.get_anomaly_report(anomaly_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Anomaly report not found")
    return result


@app.get("/api/daily-reports")
async def daily_reports() -> list[dict]:
    return await forecast_service.list_daily_reports()


@app.get("/api/daily-reports/{report_id}")
async def daily_report(report_id: str) -> dict:
    result = await forecast_service.get_daily_report(report_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Daily report not found")
    return result

@app.get("/api/forecast-stream/predictions")
async def get_forecast_predictions() -> dict:
    if forecast_service._runtime is None:
        raise HTTPException(status_code=503, detail="Forecast service not initialized")
    
    runtime = forecast_service._runtime
    
    predictions_by_network = {}
    
    for network, buffer in runtime._buffer_by_network.items():
        if len(buffer) < 30:
            continue
        
        X = np.array([list(buffer)])
        
        try:
            model = runtime.forecasting_agent.models[network]
            y_pred = model.predict(X, verbose=0)
            
            scaler = runtime.scalers[network]
            y_pred_unnormalized = _inverse_transform_features(
                scaler, y_pred[0], runtime.numeric_cols
            )
            
            predictions_by_network[network] = {
                "timestamps": [],
                "predictions": {}
            }
            
            last_ts = runtime._last_timestamp_by_network.get(network)
            
            from datetime import timedelta
            
            for step_idx, pred_row in enumerate(y_pred_unnormalized):
                if last_ts:
                    pred_ts = last_ts + timedelta(seconds=6 * (step_idx + 1))
                    predictions_by_network[network]["timestamps"].append(
                        pred_ts.strftime("%Y-%m-%d %H:%M:%S")
                    )
                
                for feat_idx, col in enumerate(runtime.numeric_cols):
                    if col not in predictions_by_network[network]["predictions"]:
                        predictions_by_network[network]["predictions"][col] = []
                    predictions_by_network[network]["predictions"][col].append(
                        float(pred_row[feat_idx])
                    )
        
        except Exception as e:
            print(f"Error getting predictions for {network}: {e}")
            continue
    
    return {
        "status": "success",
        "predictions": predictions_by_network,
        "timestamp": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }


@app.get("/api/forecast-stream/latest-prediction/{network}")
async def get_latest_prediction(network: str) -> dict:
    if forecast_service._runtime is None:
        raise HTTPException(status_code=503, detail="Forecast service not initialized")

    runtime = forecast_service._runtime

    if network not in runtime._buffer_by_network:
        raise HTTPException(status_code=404, detail=f"Network {network} not found")

    buffer = runtime._buffer_by_network[network]

    if len(buffer) < 30:
        raise HTTPException(status_code=400, detail="Not enough data for prediction")

    X = np.array([list(buffer)])

    try:
        model = runtime.forecasting_agent.models[network]
        y_pred = model.predict(X, verbose=0)

        scaler = runtime.scalers[network]
        y_pred_unnormalized = _inverse_transform_features(
            scaler, y_pred[0], runtime.numeric_cols
        )

        predictions = {}
        timestamps = []

        last_ts = runtime._last_timestamp_by_network.get(network)
        from datetime import timedelta

        # FIX: Retourner des arrays simples, pas des dicts
        for step_idx, pred_row in enumerate(y_pred_unnormalized):
            if last_ts:
                pred_ts = last_ts + timedelta(seconds=6 * (step_idx + 1))
                timestamps.append(pred_ts.strftime("%Y-%m-%d %H:%M:%S"))

            for feat_idx, col in enumerate(runtime.numeric_cols):
                if col not in predictions:
                    predictions[col] = []
                predictions[col].append(float(pred_row[feat_idx]))

        return {
            "status": "success",
            "network": network,
            "timestamps": timestamps,
            "predictions": predictions,  # SIMPLE ARRAYS: {"latency_ms": [11.74, 11.91, 12.05]}
            "forecast_horizon": len(timestamps),
            "numeric_cols": runtime.numeric_cols,
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast error: {str(e)}")

@app.get("/api/forecast-stream/comparison/{network}")
async def get_forecast_comparison(network: str) -> dict:
    if forecast_service._runtime is None:
        raise HTTPException(status_code=503, detail="Forecast service not initialized")
    
    runtime = forecast_service._runtime
    
    if network not in runtime._buffer_by_network:
        raise HTTPException(status_code=404, detail=f"Network {network} not found")
    
    buffer = runtime._buffer_by_network[network]
    scaler = runtime.scalers[network]
    
    y_actual_scaled = np.array(list(buffer))
    y_actual = _inverse_transform_features(scaler, y_actual_scaled, runtime.numeric_cols)
    
    X = np.array([list(buffer)])
    
    try:
        model = runtime.forecasting_agent.models[network]
        y_pred = model.predict(X, verbose=0)
        y_pred_unnormalized = _inverse_transform_features(
            scaler, y_pred[0], runtime.numeric_cols
        )
        
        last_ts = runtime._last_timestamp_by_network.get(network)
        from datetime import timedelta
        
        comparison = {}
        timestamps_past = []
        timestamps_future = []
        
        for i, row in enumerate(y_actual):
            if last_ts:
                past_ts = last_ts - timedelta(seconds=6 * (len(y_actual) - i))
                timestamps_past.append(past_ts.strftime("%Y-%m-%d %H:%M:%S"))
            
            for feat_idx, col in enumerate(runtime.numeric_cols):
                if col not in comparison:
                    comparison[col] = {"actual": [], "predicted": []}
                comparison[col]["actual"].append(float(row[feat_idx]))
        
        for step_idx, pred_row in enumerate(y_pred_unnormalized):
            if last_ts:
                pred_ts = last_ts + timedelta(seconds=6 * (step_idx + 1))
                timestamps_future.append(pred_ts.strftime("%Y-%m-%d %H:%M:%S"))
            
            for feat_idx, col in enumerate(runtime.numeric_cols):
                comparison[col]["predicted"].append(float(pred_row[feat_idx]))
        
        return {
            "status": "success",
            "network": network,
            "timestamps_past": timestamps_past,
            "timestamps_future": timestamps_future,
            "comparison": comparison,
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comparison error: {str(e)}")