#!/usr/bin/env python3
"""
T-NOSE Device Simulator
Simulasi mesin e-nose yang mengirim data sensor ke API secara berkala
"""
import requests
import json
import time
import random
import datetime
import numpy as np

class TNoseDeviceSimulator:
    def __init__(self, api_url, device_id="e-nose_1"):
        """
        Initialize simulator
        
        Args:
            api_url: URL API endpoint
            device_id: ID device e-nose
        """
        self.api_url = api_url  # Gunakan URL yang diberikan di parameter
        self.device_id = device_id
        self.running = False
        self.prediction_count = 0
        
    def generate_sensor_data(self, quality_level='random'):
        """
        Generate random sensor data yang mirip dengan data real
        
        Args:
            quality_level: 'A', 'C', 'D', 'E', 'F', atau 'random'
        
        Returns:
            List of 10 sensor values (MQ9, MQ4, TGS2602, MQ6, MQ5, TGS2620, MQ138, MQ3, TGS822, MQ7)
        """
        # Base patterns untuk tiap kualitas
        # Urutan: [MQ9, MQ4, TGS2602, MQ6, MQ5, TGS2620, MQ138, MQ3, TGS822, MQ7]
        patterns = {
            'A': [200, 190, 100, 180, 350, 60, 320, 150, 35, 25],
            'C': [244, 231, 118, 218, 424, 75, 398, 182, 43, 32],
            'D': [280, 260, 140, 240, 460, 85, 420, 200, 50, 38],
            'E': [320, 290, 160, 270, 500, 95, 460, 230, 60, 45],
            'F': [380, 340, 190, 310, 580, 110, 530, 270, 75, 55]
        }
        
        # Pilih pattern
        if quality_level == 'random':
            quality_level = random.choice(['A', 'C', 'D', 'E', 'F'])
        
        base_pattern = patterns.get(quality_level, patterns['C'])
        
        # Tambahkan variasi random ±10%
        sensor_data = []
        for value in base_pattern:
            variation = random.uniform(-0.1, 0.1)  # ±10%
            new_value = value * (1 + variation)
            sensor_data.append(round(new_value, 2))
        
        return sensor_data
    
    def send_prediction(self, sensor_data):
        """
        Kirim data sensor ke API untuk prediksi
        
        Args:
            sensor_data: List of 10 sensor values
            
        Returns:
            dict: Response dari API
        """
        endpoint = f"{self.api_url}/predict"
        
        payload = {
            "data": [sensor_data]
        }
        
        try:
            response = requests.post(
                endpoint,
                json=payload,
                headers={'Content-Type': 'application/json'},
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                return {
                    'success': True,
                    'data': result
                }
            else:
                return {
                    'success': False,
                    'error': f"HTTP {response.status_code}: {response.text}"
                }
                
        except requests.exceptions.RequestException as e:
            return {
                'success': False,
                'error': f"Connection error: {str(e)}"
            }
    
    def log_prediction(self, sensor_data, result):
        """
        Log hasil prediksi ke console dan file
        
        Args:
            sensor_data: Input sensor data
            result: Response dari API
        """
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        print("\n" + "="*70)
        print(f"🔬 T-NOSE Device: {self.device_id}")
        print(f"📅 Timestamp: {timestamp}")
        print("="*70)
        
        if result['success']:
            data = result['data']
            print(f"✅ Prediction Success!")
            print(f"📊 Classification: {data.get('classification', 'N/A')}")
            print(f"📈 Regression Value: {data['regression_value']:.2f}")
            print(f"🎯 Sensor Data: {sensor_data}")
            
            # Log to file
            log_entry = {
                'timestamp': timestamp,
                'device_id': self.device_id,
                'sensor_data': sensor_data,
                'classification': data.get('classification', 'N/A'),
                'regression_value': data['regression_value']
            }
            
            with open('device_log.json', 'a', encoding='utf-8') as f:
                f.write(json.dumps(log_entry) + '\n')
                
        else:
            print(f"❌ Prediction Failed!")
            print(f"Error: {result['error']}")
        
        print("="*70)
    
    def run_continuous(self, interval=5, quality_pattern='random', max_iterations=None):
        """
        Jalankan simulator secara kontinyu
        
        Args:
            interval: Interval waktu antar pengiriman (detik)
            quality_pattern: Pattern kualitas ('random', 'A', 'C', 'D', 'E', 'F', atau list)
            max_iterations: Maksimal iterasi (None = unlimited)
        """
        self.running = True
        iteration = 0
        
        print("\n" + "🚀"*35)
        print("T-NOSE DEVICE SIMULATOR STARTED")
        print("🚀"*35)
        print(f"Device ID: {self.device_id}")
        print(f"API URL: {self.api_url}")
        print(f"Interval: {interval} seconds")
        print(f"Quality Pattern: {quality_pattern}")
        print(f"Press Ctrl+C to stop")
        print("🚀"*35 + "\n")
        
        try:
            while self.running:
                # Generate sensor data
                if isinstance(quality_pattern, list):
                    # Cycle through list
                    quality = quality_pattern[iteration % len(quality_pattern)]
                else:
                    quality = quality_pattern
                
                sensor_data = self.generate_sensor_data(quality)
                
                # Send to API
                result = self.send_prediction(sensor_data)
                
                # Log result
                self.log_prediction(sensor_data, result)
                
                self.prediction_count += 1
                iteration += 1
                
                # Check max iterations
                if max_iterations and iteration >= max_iterations:
                    print(f"\n✅ Reached max iterations ({max_iterations}). Stopping...")
                    break
                
                # Wait for next iteration
                print(f"\n⏳ Waiting {interval} seconds for next prediction...")
                time.sleep(interval)
                
        except KeyboardInterrupt:
            print("\n\n⛔ Simulator stopped by user")
        finally:
            self.stop()
    
    def run_single(self, sensor_data=None, quality_level='random'):
        """
        Jalankan single prediction
        
        Args:
            sensor_data: Custom sensor data (optional)
            quality_level: Quality level jika sensor_data None
        """
        if sensor_data is None:
            sensor_data = self.generate_sensor_data(quality_level)
        
        print(f"\n🔬 Sending single prediction to API...")
        result = self.send_prediction(sensor_data)
        self.log_prediction(sensor_data, result)
        
        return result
    
    def stop(self):
        """Stop simulator"""
        self.running = False
        print(f"\n📊 Total predictions sent: {self.prediction_count}")
        print("✅ Simulator stopped\n")


def main():
    """Main function untuk testing"""
    import sys
    
    # Konfigurasi
    API_URL = "http://127.0.0.1:5000"  # Default ke local server
    DEVICE_ID = "e-nose_1"
    
    # Parse command line arguments
    if len(sys.argv) > 1:
        API_URL = sys.argv[1]
    
    # Buat simulator
    simulator = TNoseDeviceSimulator(API_URL, DEVICE_ID)
    
    # Menu
    print("\n" + "="*70)
    print("T-NOSE DEVICE SIMULATOR")
    print("="*70)
    print(f"API URL: {API_URL}")
    print(f"Device ID: {DEVICE_ID}")
    print("="*70)
    print("\nPilih mode:")
    print("1. Single Prediction (sekali)")
    print("2. Continuous Random (acak terus)")
    print("3. Continuous Pattern A -> C -> D -> E -> F")
    print("4. Continuous with Custom Interval")
    print("5. Exit")
    print("="*70)
    
    choice = input("\nPilihan (1-5): ").strip()
    
    if choice == '1':
        # Single prediction
        print("\nGenerate sensor data? (y/n)")
        gen = input().strip().lower()
        if gen == 'y':
            quality = input("Quality level (A/C/D/E/F/random): ").strip().upper()
            if quality not in ['A', 'C', 'D', 'E', 'F']:
                quality = 'random'
            simulator.run_single(quality_level=quality)
        else:
            sensor_data = []
            print("Masukkan 10 nilai sensor:")
            for i in range(10):
                val = float(input(f"Sensor {i+1}: "))
                sensor_data.append(val)
            simulator.run_single(sensor_data=sensor_data)
    
    elif choice == '2':
        # Continuous random
        interval = int(input("Interval (detik, default 5): ") or "5")
        max_iter = input("Max iterations (kosongkan untuk unlimited): ").strip()
        max_iter = int(max_iter) if max_iter else None
        simulator.run_continuous(interval=interval, quality_pattern='random', max_iterations=max_iter)
    
    elif choice == '3':
        # Pattern A -> C -> D -> E -> F
        interval = int(input("Interval (detik, default 5): ") or "5")
        pattern = ['A', 'C', 'D', 'E', 'F']
        simulator.run_continuous(interval=interval, quality_pattern=pattern, max_iterations=None)
    
    elif choice == '4':
        # Custom
        interval = int(input("Interval (detik): "))
        quality = input("Quality pattern (A/C/D/E/F/random): ").strip().upper()
        if quality not in ['A', 'C', 'D', 'E', 'F']:
            quality = 'random'
        max_iter = input("Max iterations (kosongkan untuk unlimited): ").strip()
        max_iter = int(max_iter) if max_iter else None
        simulator.run_continuous(interval=interval, quality_pattern=quality, max_iterations=max_iter)
    
    elif choice == '5':
        print("Exit.")
        return
    
    else:
        print("Invalid choice!")


if __name__ == "__main__":
    main()
