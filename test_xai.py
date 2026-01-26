#!/usr/bin/env python3
"""
Script untuk testing endpoint /predict_with_xai
"""
import requests
import json

# URL endpoint
url = "http://127.0.0.1:5000/predict_with_xai"

# Data test (contoh sensor values)
test_data = {
    "data": [[244, 231, 118, 218, 424, 75, 398, 182, 43, 32]]
}

print("="*60)
print("Testing /predict_with_xai endpoint")
print("="*60)
print(f"URL: {url}")
print(f"Request data: {test_data}")
print("="*60)

try:
    # Kirim POST request
    response = requests.post(url, json=test_data)
    
    # Check response status
    print(f"\nStatus Code: {response.status_code}")
    
    if response.status_code == 200:
        result = response.json()
        
        print("\n✅ RESPONSE SUCCESS!")
        print("="*60)
        print(f"Input Features: {result['input_features']}")
        print(f"Classification: {result['classification']}")
        print(f"Regression Value: {result['regression_value']:.2f}")
        print(f"Synchronized Value: {result['synchronized_value']:.2f}")
        print(f"Timestamp: {result['timestamp']}")
        print(f"Status: {result['status']}")
        print("="*60)
        
        # Save HTML files
        classification_html = "xai_classification.html"
        regression_html = "xai_regression.html"
        
        with open(classification_html, "w", encoding="utf-8") as f:
            f.write(result['xai_classification_html'])
        
        with open(regression_html, "w", encoding="utf-8") as f:
            f.write(result['xai_regression_html'])
        
        print(f"\n💾 HTML XAI files saved:")
        print(f"   📄 Classification: {classification_html}")
        print(f"   📄 Regression: {regression_html}")
        print(f"\n📂 Open the HTML files in browser to view visualizations")
        
    else:
        print(f"\n❌ ERROR: {response.status_code}")
        print(response.json())
        
except requests.exceptions.ConnectionError:
    print("\n❌ ERROR: Cannot connect to API server")
    print("Make sure the server is running: python api.py")
except Exception as e:
    print(f"\n❌ ERROR: {str(e)}")

print("\n" + "="*60)
