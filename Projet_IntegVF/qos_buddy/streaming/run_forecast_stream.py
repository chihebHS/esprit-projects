"""
Point d'entrée pour le streaming basé sur Forecasting.
"""

from __future__ import annotations

import asyncio

from .forecast_stream_service import ForecastingStreamService


async def run_forecast_stream():
    """Lance le service de streaming basé sur forecasting."""
    service = ForecastingStreamService(workspace_root=".")

    try:
        await service.start_stream()
        print("\n✅ Streaming forecast is running (ctrl+c to stop)...\n")
        
        while service.is_running:
            status = await service.status()
            print(f"Status: {status['runtime_status']}")
            await asyncio.sleep(30)  # Affiche le status toutes les 30 sec

    except KeyboardInterrupt:
        print("\n⏹️  Stopping...")
    finally:
        await service.stop_stream()


if __name__ == "__main__":
    asyncio.run(run_forecast_stream())