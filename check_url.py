import requests
from pystac_client import Client

def check_url():
    URL = "https://earth-search.aws.element84.com/v1"
    catalog = Client.open(URL)
    bbox = [10.05, 33.85, 10.18, 33.98]
    search = catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime="2024-01-01/2026-04-18", query={"eo:cloud_cover": {"lt": 5}}, sortby=[{"field": "properties.datetime", "direction": "desc"}])
    item = next(search.items())
    visual_url = item.assets["visual"].href
    print(f"Checking Visual URL: {visual_url}")
    
    try:
        r = requests.head(visual_url, timeout=10)
        print(f"Header Response: {r.status_code}")
        print(f"Content Length: {r.headers.get('Content-Length')}")
    except Exception as e:
        print(f"Error checking URL: {e}")

if __name__ == "__main__":
    check_url()
