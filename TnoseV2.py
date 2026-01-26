#!/usr/bin/env python3
import serial
import serial.tools.list_ports
import time
import logging
from datetime import datetime
import joblib
from sklearn import preprocessing
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import requests
import json
import os
import threading
import subprocess
import platform
from flask import Flask, request, jsonify
from tkinter import *
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from tkinter import filedialog

running = False
dir_path = os.path.dirname(os.path.realpath(__file__))
global df
df = pd.DataFrame(columns=['A0','A1','A2','A3','A4','A5','A6','A7','A8','A9'])
global status_sampling
status = 'Not connected'

# Port Serial
port = ''
status_sampling = False

# Default sampling interval in minutes
sampling_interval_minutes = 1

# Sensor configuration
sensor_config = {
    'A0': {'name': 'A0', 'enabled': True},
    'A1': {'name': 'A1', 'enabled': True},
    'A2': {'name': 'A2', 'enabled': True},
    'A3': {'name': 'A3', 'enabled': True},
    'A4': {'name': 'A4', 'enabled': True},
    'A5': {'name': 'A5', 'enabled': True},
    'A6': {'name': 'A6', 'enabled': True},
    'A7': {'name': 'A7', 'enabled': True},
    'A8': {'name': 'A8', 'enabled': True},
    'A9': {'name': 'A9', 'enabled': True},
}

# Common sensor types for dropdown
sensor_types = [
    'OFF',
    'Default',
    'Custom'
]

global classifier
global regressor

ser = None

def check_port_before_operation():
    """Check if COM port is available before any operation"""
    global port
    available_ports = get_available_ports()
    
    if port not in available_ports:
        messagebox.showerror("COM Port Error", 
            f"COM port not found or not available!\n\nAvailable ports: {', '.join(available_ports) if available_ports else 'None'}\n\nPlease check your device connection and configure the correct COM port in Options tab.")
        return False
    
    # Try to reconnect if not connected
    if ser is None or not ser.is_open:
        success = connect_serial(port)
        if not success:
            return False
    
    return True

def inhale():
    if ser:
        ser.write(bytes('1', 'utf-8'))
   
def exhale():
    if ser:
        ser.write(bytes('2', 'utf-8'))

def stop():
    if ser:
        ser.write(bytes('3', 'utf-8'))

def get_available_ports():
    """Get list of available COM ports"""
    ports = serial.tools.list_ports.comports()
    available_ports = []
    for port in ports:
        available_ports.append(port.device)
    return available_ports

def open_device_manager():
    """Open Device Manager based on OS"""
    try:
        system = platform.system()
        if system == "Windows":
            subprocess.run(["devmgmt.msc"], shell=True)
        elif system == "Darwin":  # macOS
            subprocess.run(["open", "/Applications/Utilities/System Information.app"])
        elif system == "Linux":
            # Try different device manager applications
            try:
                subprocess.run(["gnome-device-manager"])
            except FileNotFoundError:
                try:
                    subprocess.run(["hardinfo"])
                except FileNotFoundError:
                    messagebox.showinfo("Info", "Please check your system's device manager manually")
    except Exception as e:
        messagebox.showerror("Error", f"Could not open device manager: {str(e)}")

def refresh_ports():
    """FIXED: Refresh the COM port dropdown with auto-selection"""
    global port
    ports = get_available_ports()
    
    if ports:
        # Create display names with port descriptions
        port_display = []
        port_values = []
        
        for port_device in ports:
            # Find port info for description
            port_info = None
            for p in serial.tools.list_ports.comports():
                if p.device == port_device:
                    port_info = p
                    break
            
            if port_info and port_info.description:
                display_name = f"{port_device} - {port_info.description}"
            else:
                display_name = port_device
            
            port_display.append(display_name)
            port_values.append(port_device)
        
        port_dropdown['values'] = port_display
        
        # Auto-select first available port if current port is not available
        if not port or port not in port_values:
            port = port_values[0]  # Set global port to first available
            port_dropdown.set(port_display[0])  # Display with description
            sysLog.insert(END, f'Port otomatis dipilih: {port} - {getTime()}\n')
            sysLog.see(END)
        else:
            # Current port is still available, find its display name
            try:
                index = port_values.index(port)
                port_dropdown.set(port_display[index])
            except ValueError:
                # Fallback to first port
                port = port_values[0]
                port_dropdown.set(port_display[0])
    else:
        # No ports available
        port_dropdown['values'] = ['None - No ports available']
        port_dropdown.set('None - No ports available')
        port = ''  # Clear global port
        sysLog.insert(END, f'Tidak ada port tersedia - {getTime()}\n')
        sysLog.see(END)

def get_port_from_dropdown():
    """Extract actual port name from dropdown display value"""
    selected = port_dropdown.get()
    if selected and ' - ' in selected:
        return selected.split(' - ')[0]
    elif selected and selected != 'None - No ports available':
        return selected
    return ''

def connect_serial(port_name):
    try:
        if __name__ == '__main__':
            global status
            global ser
            
            # Check if port exists
            available_ports = get_available_ports()
            if port_name not in available_ports:
                status = 'Port not found'
                update_status_label()
                return False
            
            ser = serial.Serial(port_name, 9600, timeout=1)
            ser.reset_input_buffer()
            status = 'Connected'
            update_status_label()
            return True
    except serial.SerialException as e:
        status = 'Connection failed'
        update_status_label()
        return False
    except Exception as e:
        status = 'Not connected'
        update_status_label()
        return False

def update_status_label():
    try:
        status_label.config(text="System Status: " + status)
    except NameError:
        # status_label belum didefinisikan, skip update
        pass

def toggle_buttons(enabled):
    """Enable or disable all main buttons, options tab, and sampling interval"""
    buttons_to_toggle = [samplingbutton, predictingbutton, flushingbutton, testingbutton]
    state = "normal" if enabled else "disabled"
    
    for button in buttons_to_toggle:
        try:
            button.config(state=state)
        except:
            pass
    
    # Enable/disable sampling interval text widget
    try:
        samplingInterval.config(state=state)
        if enabled:
            samplingInterval.config(bg="white", fg="blue")
        else:
            samplingInterval.config(bg="#f0f0f0", fg="gray")
    except:
        pass
    
    # Enable/disable options tab
    if enabled:
        notebook.tab(1, state="normal")  # Enable Options tab
    else:
        notebook.tab(1, state="disabled")  # Disable Options tab

def validate_sampling_interval(event=None):
    """FIXED: Validate and save sampling interval when Enter is pressed - prevent newline"""
    global sampling_interval_minutes
    try:
        # Get value from text widget
        interval_text = samplingInterval.get("1.0", "end-1c").strip()
        interval_value = float(interval_text)
        
        # Validate range (minimum 0.5 minutes, maximum 60 minutes)
        if interval_value < 0.5:
            messagebox.showwarning("Invalid Input", "Sampling interval must be at least 0.5 minutes")
            samplingInterval.delete("1.0", END)
            samplingInterval.insert("1.0", f"{sampling_interval_minutes}")
            return "break"  # Prevent default Enter behavior
        elif interval_value > 60:
            messagebox.showwarning("Invalid Input", "Sampling interval cannot exceed 60 minutes")
            samplingInterval.delete("1.0", END)
            samplingInterval.insert("1.0", f"{sampling_interval_minutes}")
            return "break"  # Prevent default Enter behavior
        
        # Save the new interval
        sampling_interval_minutes = interval_value
        
        # FIXED: Keep the number visible after validation - just format it properly
        samplingInterval.delete("1.0", END)
        samplingInterval.insert("1.0", f"{sampling_interval_minutes}")
        
        # Log the change
        sysLog.insert(END, f'Sampling interval diubah menjadi {sampling_interval_minutes} menit - {getTime()}\n')
        sysLog.see(END)  # Auto-scroll to bottom
        
        # Show success message briefly
        root.after(100, lambda: messagebox.showinfo("Success", f"Sampling interval set to {sampling_interval_minutes} minutes"))
        
        return "break"  # FIXED: Prevent default Enter behavior (newline)
        
    except ValueError:
        # Show error for invalid input
        messagebox.showerror("Invalid Input", "Please enter a valid number for sampling interval")
        # Reset to previous valid value
        samplingInterval.delete("1.0", END)
        samplingInterval.insert("1.0", f"{sampling_interval_minutes}")
        return "break"  # Prevent default Enter behavior

def get_enabled_columns():
    """Get list of enabled sensor columns"""
    return [pin for pin, config in sensor_config.items() if config['enabled']]

def get_sensor_names():
    """Get mapping of pin to sensor name"""
    return {pin: config['name'] for pin, config in sensor_config.items() if config['enabled']}

def create_dataframe():
    """Create dataframe with only enabled sensors"""
    enabled_columns = get_enabled_columns()
    return pd.DataFrame(columns=enabled_columns)

def getTime():
    now = datetime.now()
    dt_string = now.strftime("%Y-%m-%d_%H-%M-%S") 
    return dt_string

def getLabel(x):
    """Convert numeric class to label - matches API format"""
    if x == 0:
        return 'A'
    elif x == 1:
        return 'C'
    elif x == 2:
        return 'D'
    elif x == 3:
        return 'E'
    elif x == 4:
        return 'F'
    else:
        return 'Unknown'

def getSensorData(text):
    enabled_columns = get_enabled_columns()
    data = {sensor: 0 for sensor in enabled_columns}
    
    x = text.split('@')
    for i in x:
        y = i.split(':')
        if len(y) < 2:
            continue
        
        key, value = y[0], float(y[1])
        
        # Only include enabled sensors
        if key in sensor_config and sensor_config[key]['enabled']:
            data[key] = value
    
    return pd.DataFrame([data])

def sinkronisasi_tvc(kelas, tvc):
    """Synchronize TVC value with class prediction"""
    if kelas == 'A':
        if tvc >= 3:
            tvc = 2.99
    elif kelas == 'C':
        if tvc < 3:
            tvc = 3.0
        elif tvc >= 4:
            tvc = 3.99
    elif kelas == 'D':
        if tvc < 4:
            tvc = 4.0
        elif tvc >= 5:
            tvc = 4.99
    elif kelas == 'E':
        if tvc < 5:
            tvc = 5.0
        elif tvc >= 6:
            tvc = 5.99
    elif kelas == 'F':
        if tvc < 6:
            tvc = 6.0
    return tvc

def flushing():
    # Check port before operation
    if not check_port_before_operation():
        return
        
    global running
    running = True
    
    # Disable buttons during operation
    toggle_buttons(False)
    
    # Update GUI safely from thread
    def update_gui_safe(func):
        root.after(0, func)
    
    def log_message(msg):
        sysLog.insert(END, msg + '\n')
        sysLog.see(END)  # Auto-scroll to bottom
    
    update_gui_safe(lambda: log_message('mulai flushing - ' + getTime()))
    update_gui_safe(lambda: log_message('membersihkan gas - ' + getTime()))
    
    exhale()
    time.sleep(60)
    print("step 2 finished - flush air")
    stop()
    time.sleep(5)
    
    update_gui_safe(lambda: log_message('akhir flushing - ' + getTime()))
    
    # Re-enable buttons
    update_gui_safe(lambda: toggle_buttons(True))
    running = False

def testing():
    # Check port before operation
    if not check_port_before_operation():
        return
        
    global running
    if running:
        return
        
    running = True
    toggle_buttons(False)
    
    def update_gui_safe(func):
        root.after(0, func)
    
    def log_message(msg):
        sysLog.insert(END, msg + '\n')
        sysLog.see(END)  # Auto-scroll to bottom
    
    update_gui_safe(lambda: log_message('mulai testing - ' + getTime()))
    print("testing")
    time.sleep(2)  # Simulate testing process
    update_gui_safe(lambda: log_message('testing selesai - ' + getTime()))
    
    # Re-enable buttons
    update_gui_safe(lambda: toggle_buttons(True))
    running = False

def prediction():
    # Check port before operation
    if not check_port_before_operation():
        return
        
    import datetime
    global running
    if running:
        messagebox.showwarning("Warning", "Another process is running. Please wait...")
        return
        
    running = True
    toggle_buttons(False)
    
    # Update GUI safely from thread
    def update_gui_safe(func):
        root.after(0, func)
    
    def update_status():
        # status_sample["text"] = '-'
        tvc["text"] = '-'
        multiclass["text"] = '-'
    
    def log_message(msg):
        sysLog.insert(END, msg + '\n')
        sysLog.see(END)  # Auto-scroll to bottom
    
    update_gui_safe(update_status)
    update_gui_safe(lambda: log_message('mulai sampling - ' + getTime()))
    
    status_sampling = True
    stop()
    time.sleep(3)
    
    update_gui_safe(lambda: log_message('menyedot gas - ' + getTime()))
    inhale()
    
    # Use the sampling interval from GUI
    sleep_time = int(sampling_interval_minutes * 60)  # Convert minutes to seconds
    time.sleep(sleep_time)
    stop()
    print("step 1 finished - suck air sample")
    time.sleep(60)

    def hide_widgets():
        # status_sample.pack_forget()
        tvc.pack_forget()
        multiclass.pack_forget()
    
    update_gui_safe(hide_widgets)

    global line
    df = create_dataframe()
    if(ser):
        update_gui_safe(lambda: log_message('Membaca data sensor...'))
        count = 0
        while (count<=60):
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8').rstrip()
                print(line)
                df=pd.concat([getSensorData(line),df])
                print('df:',df)
                data = line.split('@')
                
                def update_data_display():
                    try:
                        Label(rightFrame, text=data[1], font=("Arial", 12)).grid(row=1, column=0, padx=10, pady=2)
                        Label(rightFrame, text=data[2], font=("Arial", 12)).grid(row=1, column=1, padx=10, pady=2)
                        Label(rightFrame, text='Last data: '
                              +getTime()
                              ,font=("Arial", 10)).grid(row=2, column=0, columnspan=2, padx=10, pady=2)
                    except:
                        pass
                
                update_gui_safe(update_data_display)
                count=count+1
    
    df = df.iloc[1: , :]
    sensor_means = df.mean()
    data_file = pd.DataFrame([sensor_means])
    
    # Get enabled columns for API call
    enabled_columns = get_enabled_columns()
    features = data_file.loc[:,enabled_columns]
    
    x_new = features.values.tolist()
    input_json = json.dumps({"data": x_new})
    headers = {'Content-Type':'application/json'}
    
    # Call API for prediction
    endpoint = 'http://127.0.0.1:5000/predict'
    
    def show_results(classification, regression_value, sync_value):
        # status_sample.config(text=f": {classification}")
        tvc.config(text=f": {regression_value:.2f}")
        multiclass.config(text=f": {classification}")
        # status_sample.grid(row=2, column=2, padx=12, pady=2, sticky="e")
        tvc.grid(row=3, column=2, padx=12, pady=2, sticky="e")
        multiclass.grid(row=4, column=2, padx=12, pady=2, sticky="e")
    
    try:
        update_gui_safe(lambda: log_message('Mengirim data ke API...'))
        predictions = requests.post(endpoint, input_json, headers=headers, timeout=10)
        
        if predictions.ok:
            hasil = predictions.json()
            print('Hasil prediksi:')
            print(hasil)
            
            classification = hasil.get('classification', 'Unknown')
            regression_value = hasil.get('regression_value', 0.0)
            synchronized_value = hasil.get('synchronized_value', 0.0)
            
            update_gui_safe(lambda: show_results(classification, regression_value, synchronized_value))
            update_gui_safe(lambda: log_message(f'Prediksi: {classification}, TVC: {synchronized_value:.2f}'))
        else:
            update_gui_safe(lambda: log_message(f'API Error: {predictions.status_code}'))
            messagebox.showerror("API Error", f"Failed to get prediction: {predictions.status_code}")
    except requests.exceptions.ConnectionError:
        update_gui_safe(lambda: log_message('Gagal koneksi ke API - pastikan api.py sudah berjalan'))
        messagebox.showerror("Connection Error", "Cannot connect to API server.\n\nPlease make sure api.py is running on port 5000")
    except Exception as e:
        update_gui_safe(lambda: log_message(f'Error: {str(e)}'))
        messagebox.showerror("Error", f"Prediction failed: {str(e)}")

    time.sleep(5)
    update_gui_safe(lambda: log_message('membersihkan gas - ' + getTime()))
    exhale()    
    time.sleep(60)
    stop()
        
    print("step 2 finished - flush air")
    update_gui_safe(lambda: log_message('akhir sampling - ' + getTime()))
    if status_sampling == False:
        update_gui_safe(lambda: log_message('sampling dibatalkan - ' + getTime()))
        stop()
    
    # Re-enable buttons
    update_gui_safe(lambda: toggle_buttons(True))
    running = False

def sample():
    def update_gui_safe(func):
        root.after(0, func)
    
    def hide_widgets():
        # status_sample.pack_forget()
        tvc.pack_forget()
        multiclass.pack_forget()
    
    update_gui_safe(hide_widgets)
    
    global line
    df = create_dataframe()
    if(ser):
        def log_message(msg):
            sysLog.insert(END, msg + '\n')
            sysLog.see(END)  # Auto-scroll to bottom
        
        update_gui_safe(lambda: log_message('Membaca data sensor...'))
        count = 0
        while (count<=60):
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8').rstrip()
                df=pd.concat([getSensorData(line),df])
                data = line.split('@')
                
                def update_data_display():
                    try:
                        Label(rightFrame, text=data[0], font=("Arial", 12)).grid(row=1, column=0, padx=10, pady=2)
                        Label(rightFrame, text=data[1], font=("Arial", 12)).grid(row=1, column=1, padx=10, pady=2)
                        Label(rightFrame, text='Last data: '
                              +getTime()
                              ,font=("Arial", 10)).grid(row=2, column=0, columnspan=2, padx=10, pady=2)
                    except:
                        pass
                
                update_gui_safe(update_data_display)
                count=count+1
    df = df.iloc[1: , :]
    return df

def start_sampling():
    if not running:
        threading.Thread(target=sampling, daemon=True).start()

def start_prediction():
    if not running:
        threading.Thread(target=prediction, daemon=True).start()

def start_flushing():
    if not running:
        threading.Thread(target=flushing, daemon=True).start()

def start_testing():
    if not running:
        threading.Thread(target=testing, daemon=True).start()

def start():
    if not running:
        threading.Thread(target=sampling, daemon=True).start()

def btnflush():
    if not running:
        threading.Thread(target=flushing, daemon=True).start()

def sampling():
    # Check port before operation
    if not check_port_before_operation():
        return
        
    import datetime
    global running
    if running:
        messagebox.showwarning("Warning", "Another process is running. Please wait...")
        return
        
    running = True
    toggle_buttons(False)
    
    # Update GUI safely from thread
    def update_gui_safe(func):
        root.after(0, func)
    
    def update_status():
        # status_sample["text"] = '-'
        tvc["text"] = '-'
        multiclass["text"] = '-'
    
    def log_message(msg):
        sysLog.insert(END, msg + '\n')
        sysLog.see(END)  # Auto-scroll to bottom
    
    update_gui_safe(update_status)
    update_gui_safe(lambda: log_message(f'mulai sampling - interval {sampling_interval_minutes} menit - ' + getTime()))
    
    status_sampling = True
    stop()
    time.sleep(3)
    
    update_gui_safe(lambda: log_message('menyedot gas - ' + getTime()))
    inhale()
    
    # Use the sampling interval from GUI
    sleep_time = int(sampling_interval_minutes * 60)  # Convert minutes to seconds
    time.sleep(sleep_time)
    stop()
    print("step 1 finished - suck air sample")
    time.sleep(20)
        
    update_gui_safe(lambda: log_message('mengambil data - ' + getTime()))
    count = 0
    while (count<=20):
        if ser and ser.in_waiting > 0:
            line = ser.readline().decode('utf-8').rstrip()
            print(line)
        count += 1
        time.sleep(1)
    sampling_data = sample()
    
    # Save with sensor names as headers
    sensor_names = get_sensor_names()
    sampling_data_named = sampling_data.rename(columns=sensor_names)
    sampling_data_named.to_csv('sampling_'+getTime()+'.csv', index=False)
    
    time.sleep(5)
    update_gui_safe(lambda: log_message('membersihkan gas - ' + getTime()))

    exhale()    
    time.sleep(70)
    stop()
        
    print("step 2 finished - flush air")
    update_gui_safe(lambda: log_message('akhir sampling - ' + getTime()))
    if status_sampling == False:
        update_gui_safe(lambda: log_message('sampling dibatalkan - ' + getTime()))
        stop()
    
    # Re-enable buttons
    update_gui_safe(lambda: toggle_buttons(True))
    running = False

def save_config():
    """FIXED: Save sensor configuration - now works even without port connection"""
    global port, sensor_config
    
    # Save port - extract actual port name from dropdown
    selected_port = get_port_from_dropdown()
    if selected_port and selected_port != '':
        port = selected_port
        
    # Save sensor configurations
    for pin in sensor_config.keys():
        sensor_name = sensor_entries[pin]['name'].get().strip()
        sensor_enabled = sensor_vars[pin].get()
        
        if sensor_dropdowns[pin].get() == 'OFF':
            sensor_config[pin]['enabled'] = False
            sensor_config[pin]['name'] = 'OFF'
        else:
            sensor_config[pin]['enabled'] = sensor_enabled
            sensor_config[pin]['name'] = sensor_name if sensor_name else pin
    
    # Update global df structure
    global df
    df = create_dataframe()
    
    # Only attempt port connection if port is selected and available
    connection_status = "Configuration saved successfully!"
    if selected_port and selected_port in get_available_ports():
        success = connect_serial(port)
        if success:
            connection_status = f"Configuration saved and connected to {port}!"
        else:
            connection_status = f"Configuration saved but failed to connect to {port}"
    else:
        connection_status = f"Configuration saved! but failed to connect please select port to connect."
    
    messagebox.showinfo("Configuration", f"{connection_status}\nEnabled sensors: {len(get_enabled_columns())}")
    sysLog.insert(END, f'Konfigurasi disimpan - Port: {port} - {getTime()}\n')
    sysLog.see(END)  # Auto-scroll to bottom

def on_sensor_type_change(pin, var):
    """Handle sensor type dropdown change"""
    selected = var.get()
    if selected == 'OFF':
        sensor_vars[pin].set(False)
        sensor_entries[pin]['name'].delete(0, END)
        sensor_entries[pin]['name'].insert(0, 'OFF')
        sensor_entries[pin]['name'].config(state='disabled')
    elif selected == 'Default':
        sensor_vars[pin].set(True)
        sensor_entries[pin]['name'].config(state='disabled')
        sensor_entries[pin]['name'].delete(0, END)
        sensor_entries[pin]['name'].insert(0, pin)  # Use original pin name (A0, A1, etc.)
    elif selected == 'Custom':
        sensor_vars[pin].set(True)
        sensor_entries[pin]['name'].config(state='normal')
        sensor_entries[pin]['name'].delete(0, END)
        # Don't insert anything, let user type custom name
    else:
        sensor_vars[pin].set(True)
        sensor_entries[pin]['name'].config(state='normal')
        sensor_entries[pin]['name'].delete(0, END)
        sensor_entries[pin]['name'].insert(0, selected)

def on_checkbox_change(pin):
    """FIXED: Handle checkbox change - sync with sensor type dropdown"""
    enabled = sensor_vars[pin].get()
    if not enabled:
        # If checkbox is unchecked, set dropdown to OFF
        sensor_dropdowns[pin].set('OFF')
        sensor_entries[pin]['name'].delete(0, END)
        sensor_entries[pin]['name'].insert(0, 'OFF')
        sensor_entries[pin]['name'].config(state='disabled')
    else:
        # If checkbox is checked, set to Default if currently OFF
        if sensor_dropdowns[pin].get() == 'OFF':
            sensor_dropdowns[pin].set('Default')
            sensor_entries[pin]['name'].delete(0, END)
            sensor_entries[pin]['name'].insert(0, pin)
            sensor_entries[pin]['name'].config(state='disabled')

def export_sensor_config():
    """FIXED: Export sensor configuration to .hbb file with actual sensor names"""
    try:
        # Open file dialog to save configuration
        file_path = filedialog.asksaveasfilename(
            title="Export Sensor Configuration",
            defaultextension=".hbb",
            filetypes=[("TNose", "*.hbb"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        # Prepare configuration data - get current values from GUI
        config_data = {}
        for pin in sensor_config.keys():
            # Get current sensor name from GUI entry field
            current_sensor_name = sensor_entries[pin]['name'].get().strip()
            current_enabled = sensor_vars[pin].get()
            current_type = sensor_dropdowns[pin].get()
            
            config_data[pin] = {
                'enabled': current_enabled,
                'name': current_sensor_name if current_sensor_name else pin,  # Use actual name from GUI
                'type': current_type
            }
        
        # Write to file
        with open(file_path, 'w') as f:
            f.write("# T-NOSE Sensor Configuration File\n")
            f.write(f"# Generated on: {getTime()}\n")
            f.write("# Format: PIN=ENABLED,NAME,TYPE\n")
            f.write("\n")
            
            for pin, config in config_data.items():
                enabled = "1" if config['enabled'] else "0"
                name = config['name']  # This now contains the actual sensor name from GUI
                sensor_type = config['type']
                f.write(f"{pin}={enabled},{name},{sensor_type}\n")
        
        messagebox.showinfo("Export Success", f"Sensor configuration exported to:\n{file_path}")
        sysLog.insert(END, f'Konfigurasi sensor diekspor ke {file_path} - {getTime()}\n')
        sysLog.see(END)
        
    except Exception as e:
        messagebox.showerror("Export Error", f"Failed to export configuration:\n{str(e)}")

def import_sensor_config():
    """Import sensor configuration from .hbb file"""
    try:
        # Open file dialog to load configuration
        file_path = filedialog.askopenfilename(
            title="Import Sensor Configuration",
            filetypes=[("TNose", "*.hbb"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        # Read and parse the file
        imported_config = {}
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line.startswith('#') or not line:
                    continue
                
                if '=' in line:
                    pin, config_str = line.split('=', 1)
                    pin = pin.strip()
                    
                    if pin in sensor_config:
                        parts = config_str.split(',')
                        if len(parts) >= 3:
                            enabled = parts[0].strip() == "1"
                            name = parts[1].strip()
                            sensor_type = parts[2].strip()
                            
                            imported_config[pin] = {
                                'enabled': enabled,
                                'name': name,
                                'type': sensor_type
                            }
        
        # Apply imported configuration to GUI
        for pin, config in imported_config.items():
            if pin in sensor_config:
                # Update sensor type dropdown
                sensor_dropdowns[pin].set(config['type'])
                
                # Update enabled checkbox
                sensor_vars[pin].set(config['enabled'])
                
                # Update name entry
                sensor_entries[pin]['name'].delete(0, END)
                if config['type'] == 'OFF':
                    sensor_entries[pin]['name'].insert(0, 'OFF')
                    sensor_entries[pin]['name'].config(state='disabled')
                elif config['type'] == 'Default':
                    sensor_entries[pin]['name'].insert(0, pin)
                    sensor_entries[pin]['name'].config(state='disabled')
                else:
                    sensor_entries[pin]['name'].insert(0, config['name'])
                    sensor_entries[pin]['name'].config(state='normal')
        
        messagebox.showinfo("Import Success", f"Sensor configuration imported from:\n{file_path}\n\nPlease click 'Save Configuration' to apply changes.")
        sysLog.insert(END, f'Konfigurasi sensor diimpor dari {file_path} - {getTime()}\n')
        sysLog.see(END)
        
    except Exception as e:
        messagebox.showerror("Import Error", f"Failed to import configuration:\n{str(e)}")

def Close():
    stop()
    root.destroy()

# Create main window
root = Tk()
root.wm_title("TNOSE")
base_path = os.path.dirname(__file__)
icon_path = os.path.join(base_path, "image", "tnose.ico")
root.iconbitmap(icon_path)
root.geometry("1024x700")
root.resizable(0, 0)
root.grid_columnconfigure(0,weight=1)
root.attributes('-fullscreen', False)

# Create notebook for tabs
notebook = ttk.Notebook(root)
notebook.pack(fill='both', expand=True, padx=10, pady=10)

# Main tab
main_frame = ttk.Frame(notebook)
notebook.add(main_frame, text='Main')

# Options tab
options_frame = ttk.Frame(notebook)
notebook.add(options_frame, text='Options')

# Main tab content
leftFrame = Frame(main_frame, width=700, height=500)
leftFrame.grid(row=0, column=0, padx=50, pady=2, sticky='ew')

try:
    from PIL import Image, ImageTk
    imageEx = PhotoImage(file=dir_path+'/image/t-nose.gif')
    Label(leftFrame, image=imageEx).grid(row=0, column=0, padx=80, pady=20, columnspan=4, rowspan=2, sticky='ew')
except:
    Label(leftFrame, text="T-NOSE", font=("Arial", 20)).grid(row=0, column=0, padx=80, pady=20, columnspan=4, rowspan=2, sticky='ew')

# label_prediksi = tk.Label(leftFrame, text="Prediksi Sampel", font=("Arial", 12))
# label_prediksi.grid(row=2, column=0, columnspan=2, padx=12, pady=2, sticky='w')

label_nilai_tvc = tk.Label(leftFrame, text="Nilai Prediksi", font=("Arial", 12))
label_nilai_tvc.grid(row=3, column=0, columnspan=2, padx=12, pady=2, sticky='w')

label_multiclass = tk.Label(leftFrame, text="Prediksi Kategori", font=("Arial", 12))
label_multiclass.grid(row=4, column=0, columnspan=2, padx=12, pady=2, sticky='w')

# status_sample = Label(leftFrame, text=': ', font=("Arial", 12), fg="#0000FF")
# status_sample.grid(row=2, column=2, padx=12, pady=2, sticky="e")

tvc = Label(leftFrame, text=": ", font=("Arial", 12), fg="#0000FF")
tvc.grid(row=3, column=2, padx=12, pady=2, sticky="e")

multiclass = Label(leftFrame, text=": ", font=("Arial", 12), fg="#0000FF")
multiclass.grid(row=4, column=2, padx=12, pady=2, sticky="e")

Label(leftFrame, text="Sampling Interval (menit) :", font=("Arial", 12)).grid(row=5, column=0, padx=12, pady=2, columnspan=2, sticky='w')
samplingInterval = Text(leftFrame, width=5, height=1, takefocus=0, bg="white", fg="blue")
samplingInterval.grid(row=5, column=2, pady=2, sticky='')
samplingInterval.insert(0.0, f"{sampling_interval_minutes}")

# FIXED: Bind Enter key to validate sampling interval - prevent newline
samplingInterval.bind('<Return>', validate_sampling_interval)

samplingbutton = Button(leftFrame, text="Sampling", command=start_sampling, height=3)
samplingbutton.grid(row=6, column=0, columnspan=2, padx=5, pady=10, sticky="we")

testingbutton = Button(leftFrame, text="Testing", command=start_testing, height=3)
testingbutton.grid(row=6, column=2, padx=5, pady=2, sticky="we", columnspan=3)

flushingbutton = Button(leftFrame, text="Flushing", command=start_flushing, height=3)
flushingbutton.grid(row=7, column=0, columnspan=2, padx=5, pady=10, sticky="we")

predictingbutton = Button(leftFrame, text="Predict", command=start_prediction, height=3)
predictingbutton.grid(row=7, column=2, padx=5, pady=2, sticky="we", columnspan=3)

closebutton = Button(leftFrame, text="Close", command=Close, height=3)
closebutton.grid(row=8, column=0, columnspan=4, padx=5, pady=2, sticky="we")

rightFrame = Frame(main_frame, width=600, height=500)
rightFrame.grid(row=0, column=1, padx=40, pady=20, sticky='ew')

status_label = Label(rightFrame, text="System Status: " + status, font=("Arial", 14))
status_label.grid(row=0, column=0, pady=2, columnspan=2, sticky="w")

sysLog = Text(rightFrame, width=50, height=29, takefocus=0, bg="white", fg="blue")
sysLog.grid(row=3, column=0, padx=5, pady=2, columnspan=2)

# Options tab content
options_main_frame = Frame(options_frame)
options_main_frame.pack(fill='both', expand=True, padx=20, pady=20)

# Port configuration
port_frame = LabelFrame(options_main_frame, text="Port Configuration", font=("Arial", 12))
port_frame.pack(fill='x', pady=(0, 20))

# Port selection frame - reorganized layout
port_selection_frame = Frame(port_frame)
port_selection_frame.grid(row=0, column=0, padx=10, pady=10, sticky='w')

Label(port_selection_frame, text="Serial Port:", font=("Arial", 11)).pack(side=LEFT, padx=(0, 5))

# FIXED: COM port dropdown with auto-selection
port_dropdown = ttk.Combobox(port_selection_frame, font=("Arial", 11), state="readonly", width=25)
port_dropdown.pack(side=LEFT, padx=5)

# FIXED: Refresh ports button with auto-selection
Button(port_selection_frame, text="refresh", command=refresh_ports, font=("Arial", 12), width=6).pack(side=LEFT, padx=5)

# Device Manager button - moved to the right
Button(port_selection_frame, text="Device Manager", command=open_device_manager, 
       fg="black", font=("Arial", 10)).pack(side=LEFT, padx=(20, 0))

# Sensor configuration
sensor_frame = LabelFrame(options_main_frame, text="Sensor Configuration", font=("Arial", 12))
sensor_frame.pack(fill='both', expand=True, pady=(0, 20))

# Import/Export buttons frame
import_export_frame = Frame(sensor_frame)
import_export_frame.pack(fill='x', padx=10, pady=5)

Button(import_export_frame, text="Import Settings", command=import_sensor_config, 
        fg="black", font=("Arial", 10)).pack(side=LEFT, padx=(0, 10))

Button(import_export_frame, text="Export Settings", command=export_sensor_config, 
        fg="black", font=("Arial", 10)).pack(side=LEFT)

# Create scrollable frame for sensors
canvas = Canvas(sensor_frame)
scrollbar = Scrollbar(sensor_frame, orient="vertical", command=canvas.yview)
scrollable_frame = Frame(canvas)

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

# Headers
Label(scrollable_frame, text="Pin", font=("Arial", 11, "bold")).grid(row=0, column=0, padx=5, pady=5)
Label(scrollable_frame, text="Sensor Type", font=("Arial", 11, "bold")).grid(row=0, column=1, padx=5, pady=5)
Label(scrollable_frame, text="Sensor Name", font=("Arial", 11, "bold")).grid(row=0, column=2, padx=5, pady=5)
Label(scrollable_frame, text="Enabled", font=("Arial", 11, "bold")).grid(row=0, column=3, padx=5, pady=5)

sensor_vars = {}
sensor_entries = {}
sensor_dropdowns = {}

# Create sensor configuration rows
for i, (pin, config) in enumerate(sensor_config.items(), 1):
    # Pin label
    Label(scrollable_frame, text=pin, font=("Arial", 10)).grid(row=i, column=0, padx=5, pady=2)
    
    # Sensor type dropdown
    sensor_type_var = StringVar()
    # Set default value based on current config
    if not config['enabled']:
        sensor_type_var.set('OFF')
    elif config['name'] == pin:  # If sensor name matches pin name, it's default
        sensor_type_var.set('Default')
    else:
        sensor_type_var.set('Custom')
    
    dropdown = ttk.Combobox(scrollable_frame, textvariable=sensor_type_var, values=sensor_types, state="readonly", width=12)
    dropdown.grid(row=i, column=1, padx=5, pady=2)
    sensor_dropdowns[pin] = sensor_type_var
    
    # Sensor name entry
    name_entry = Entry(scrollable_frame, font=("Arial", 10), width=15)
    name_entry.grid(row=i, column=2, padx=5, pady=2)
    
    # Set initial state based on sensor type
    if not config['enabled']:
        name_entry.insert(0, 'OFF')
        name_entry.config(state='disabled')
    elif config['name'] == pin:
        name_entry.insert(0, config['name'])
        name_entry.config(state='disabled')
    else:
        name_entry.insert(0, config['name'])
        name_entry.config(state='normal')
    
    # Enable/disable checkbox
    enabled_var = BooleanVar(value=config['enabled'])
    enabled_check = Checkbutton(scrollable_frame, variable=enabled_var, 
                               command=lambda p=pin: on_checkbox_change(p))  # FIXED: Add callback
    enabled_check.grid(row=i, column=3, padx=5, pady=2)
    
    sensor_vars[pin] = enabled_var
    sensor_entries[pin] = {'name': name_entry}
    
    # Bind dropdown change event
    sensor_type_var.trace('w', lambda name, index, mode, pin=pin, var=sensor_type_var: on_sensor_type_change(pin, var))

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# Save button
save_button = Button(options_main_frame, text="Save Configuration", command=save_config, height=2, fg="black", font=("Arial", 12))
save_button.pack(pady=10)

# FIXED: Initialize COM ports dropdown with auto-selection
refresh_ports()

# Initialize system log - don't attempt connection at startup
sysLog.insert(0.0, 'system ready - ' + getTime() + '\n')

root.mainloop()
