import requests


def get_weather(city: str) -> str:
    try:
        geo_res = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1},
            timeout=10,
        )
        geo_res.raise_for_status()
        results = geo_res.json().get("results")
        if not results:
            return f"Could not find weather location for '{city}'."

        place = results[0]
        lat, lon = place["latitude"], place["longitude"]
        location = f"{place['name']}, {place.get('country', '')}".strip(", ")

        weather_res = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
            },
            timeout=10,
        )
        weather_res.raise_for_status()
        current = weather_res.json()["current"]

        return (
            f"Current weather in {location}: "
            f"{current['temperature_2m']}°C, "
            f"Humidity: {current['relative_humidity_2m']}%, "
            f"Wind: {current['wind_speed_10m']} km/h."
        )
    except requests.exceptions.RequestException as err:
        return f"Weather lookup failed: {err}"