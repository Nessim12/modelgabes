from pystac_client import Client
URL = "https://earth-search.aws.element84.com/v1"
catalog = Client.open(URL)
bbox = [10.05, 33.85, 10.18, 33.98]
search = catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime="2024-01-01/2026-04-18", query={"eo:cloud_cover": {"lt": 5}}, sortby=[{"field": "properties.datetime", "direction": "desc"}])
item = next(search.items())
print("Available assets:", item.assets.keys())
