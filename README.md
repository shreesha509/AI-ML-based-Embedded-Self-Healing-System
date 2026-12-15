 
# AI/ML-Based Embedded Self-Healing System

### An Intelligent Edge-Computing Framework for Predictive Fault Detection, Embedded Diagnostics and Autonomous Sensor Recovery

<p align="center">
  <b>ESP32 · TinyML · MATLAB · Autoencoders · FreeRTOS · Streamlit</b>
</p>

---

## 1. Project Overview

The **AI/ML-Based Embedded Self-Healing System** is an intelligent condition-monitoring framework designed to detect abnormal operating conditions and communication failures in embedded industrial monitoring systems.

The system combines sensor-level data acquisition, machine learning-based anomaly detection, embedded fault diagnosis and autonomous recovery mechanisms using an ESP32 microcontroller.

Two monitoring applications are implemented:

- **Thermal monitoring:** Uses a DS18B20 digital temperature sensor to identify abnormal temperature patterns and sensor communication or power failures.
- **Motor vibration monitoring:** Uses an MPU6050 accelerometer to identify abnormal vibration patterns and I²C communication failures.

Machine learning models are developed and evaluated in MATLAB. Their trained parameters are exported into C++ header files and executed directly on the ESP32, enabling edge-based inference without requiring cloud-based prediction.

A Python Streamlit dashboard provides live thermal telemetry, anomaly monitoring, fault diagnosis and recovery information.

## 2. System Architecture

The architecture follows an edge-intelligence approach, where sensing, feature extraction, inference and fault-handling logic operate locally on the ESP32.

### High-Level Architecture

```mermaid
flowchart TB
    A["Physical System / Motor"] --> B["Sensor Acquisition"]

    B --> C1["DS18B20<br/>Temperature"]
    B --> C2["MPU6050<br/>3-Axis Vibration"]

    C1 --> D1["Thermal Feature Extraction"]
    C2 --> D2["Vibration Feature Extraction"]

    D1 --> E1["Temperature Autoencoder<br/>6 → 3 → 6"]
    D2 --> E2["Vibration Autoencoder<br/>18 → 9 → 18"]

    E1 --> F1["Reconstruction Error / MSE"]
    E2 --> F2["Reconstruction Error / MSE"]

    F1 --> G1["Thermal Anomaly Decision"]
    F2 --> G2["Vibration Anomaly Decision"]

    C1 --> H1["1-Wire Communication<br/>Health Monitoring"]
    C2 --> H2["I2C Communication<br/>Health Monitoring"]

    H1 --> I["Fault Diagnosis and Recovery"]
    H2 --> I

    G1 --> J["Embedded Alerts"]
    G2 --> J
    I --> J

    I --> K["Bus Reset / Sensor Reinitialization<br/>or Safe State"]

    J --> L["Serial Telemetry"]
    L --> M["Streamlit Dashboard<br/>Thermal Monitoring"]
```

*The thermal and vibration monitoring paths are separate firmware implementations within the project, rather than one combined simultaneous sensor application.*

## 3. Technologies and Hardware

| Category | Technologies |
|---|---|
| Microcontroller | ESP32-WROOM-32 |
| Temperature Sensor | DS18B20 |
| Vibration Sensor | MPU6050 |
| Temperature Interface | 1-Wire |
| Vibration Interface | I²C |
| Machine Learning | Dense Autoencoders |
| Algorithm Evaluation | Isolation Forest comparison |
| Model Development | MATLAB |
| Embedded Programming | C++ / Arduino IDE |
| Real-Time Execution | FreeRTOS task |
| Dashboard | Python, Streamlit |
| Data Visualization | Plotly |
| Serial Communication | PySerial |
| Data Processing | MATLAB, Pandas |

## 4. Machine Learning Architecture

The project uses an **unsupervised reconstruction-based anomaly detection approach** with dense autoencoders.

The models are trained using normal operating data. During inference, the autoencoder attempts to reconstruct incoming feature vectors.

If the reconstruction error exceeds the configured threshold, the observation is flagged as anomalous.

### 4.1 Temperature Autoencoder

<pre>
Input Layer          Hidden Layer          Output Layer

  6 Features   →       3 Neurons      →       6 Features
                      (tanh)
</pre>

The temperature model uses six extracted features:

1. Valid temperature reading ratio.
2. Timeout or missing reading count.
3. Maximum consecutive timeout streak.
4. Mean temperature.
5. Temperature standard deviation.
6. Maximum temperature variation.

**Model configuration:**

- Architecture: 6 → 3 → 6
- Activation: Hyperbolic tangent
- Training: 3,000 epochs
- Learning rate: 0.005
- Anomaly threshold: 95th percentile of normal validation reconstruction errors.

### 4.2 Motor Vibration Autoencoder

<pre>
Input Layer          Hidden Layer          Output Layer

 18 Features   →       9 Neurons      →      18 Features
                      (tanh)
</pre>

The vibration model processes three acceleration axes: X, Y and Z.

Six statistical features are extracted from each axis:

1. Root Mean Square (RMS).
2. Standard deviation.
3. Variance.
4. Peak-to-peak value.
5. Maximum absolute amplitude.
6. Crest factor.

This produces 18 input features per 100-sample window.

**Model configuration:**

- Architecture: 18 → 9 → 18
- Activation: Hyperbolic tangent
- Training: 2,000 epochs
- Learning rate: 0.001
- Anomaly threshold: 95th percentile of normal validation reconstruction errors.

### 4.3 Anomaly Detection Principle

The reconstruction error is calculated using Mean Squared Error:

\[
MSE=\frac{1}{n}\sum_{i=1}^{n}(x_i-\hat{x}_i)^2
\]

Where:

- \(x_i\): Normalized input feature.
- \(\hat{x}_i\): Reconstructed feature.
- \(n\): Number of input features.

The decision mechanism is:

```mermaid
flowchart TD
    A["Sensor Feature Vector"] --> B["Normalization"]
    B --> C["Autoencoder Inference"]
    C --> D["Feature Reconstruction"]
    D --> E["Calculate MSE"]
    E --> F{"MSE > Threshold?"}
    F -->|No| G["NORMAL"]
    F -->|Yes| H["ANOMALY DETECTED"]
```

## 5. MATLAB-Based Model Development

MATLAB is used for the machine learning development and dataset-processing pipeline.

The workflow includes:

1. Loading normal and abnormal datasets.
2. Checking missing values, invalid samples and signal quality.
3. Preprocessing and normalization.
4. Dividing sensor data into time windows.
5. Extracting statistical features.
6. Training dense autoencoders using normal data.
7. Determining anomaly thresholds using validation reconstruction errors.
8. Evaluating performance using accuracy, precision, recall, specificity, F1-score and confusion matrices.
9. Comparing temperature anomaly detection against an Isolation Forest implementation.
10. Exporting trained model parameters into C++ header files.

### Model Deployment Pipeline

```mermaid
flowchart LR
    A["CSV Datasets"] --> B["MATLAB Preprocessing"]
    B --> C["Feature Extraction"]
    C --> D["Autoencoder Training"]
    D --> E["Validation and Threshold Selection"]
    E --> F["Model Weights and Biases"]
    F --> G["C++ Header Export"]
    G --> H["ESP32 Firmware"]
    H --> I["On-Device Inference"]
```

The exported files include:

- `temp_autoencoder_model.h`
- `mpu_autoencoder_model.h`

The ESP32 performs the normalization, forward pass and reconstruction-error calculation using the exported parameters.

## 6. Embedded Self-Healing Mechanism

A key part of the project is its ability to distinguish between an abnormal physical condition and a sensor communication failure.

These are handled through separate diagnostic paths.

### 6.1 Thermal Monitoring and Recovery

**Hardware:** ESP32-WROOM-32 + DS18B20

- The DS18B20 communicates with the ESP32 through the 1-Wire protocol using GPIO 4.
- Temperature samples are collected at a configured 750 ms interval.
- Invalid readings, including disconnected-sensor and power-related readings, are rejected.
- A ten-sample window is used to calibrate the ambient temperature baseline.
- The embedded temperature autoencoder evaluates the extracted features.
- A thermal anomaly is reported when the reconstruction error exceeds its threshold and the temperature rise condition is satisfied.

**Communication fault handling:**

1. Invalid sensor readings are detected.
2. Two consecutive communication errors trigger recovery.
3. The firmware resets the 1-Wire bus.
4. The DS18B20 is reinitialized and checked.
5. Up to three recovery attempts are performed.
6. If recovery fails, the ESP32 enters Safe State.
7. The operator can reconnect the sensor and issue a reset command.

### 6.2 Motor Vibration Monitoring and Recovery

**Hardware:** ESP32-WROOM-32 + MPU6050

- The MPU6050 communicates through I²C using GPIO 21 (SDA) and GPIO 22 (SCL).
- Accelerometer readings are collected at 100 Hz.
- A 100-sample window is used for vibration analysis.
- Eighteen statistical features are extracted.
- The embedded autoencoder calculates the reconstruction error.
- An abnormal vibration pattern triggers a fault alert and onboard LED indication.

**I²C communication fault handling:**

1. Failed I²C transactions or incomplete sensor reads are detected.
2. Three consecutive errors trigger recovery.
3. The I²C peripheral is stopped.
4. Nine SCL clock pulses are generated to attempt bus release.
5. The I²C interface is restarted.
6. The MPU6050 is reinitialized and its identity is checked.
7. Up to three recovery attempts are performed.
8. If recovery fails, the firmware enters Safe State.

The firmware uses a FreeRTOS monitoring task pinned to ESP32 Core 1.

### Recovery State Flow

```mermaid
flowchart TD
    A["Continuous Sensor Monitoring"] --> B{"Sensor Communication Healthy?"}
    B -->|Yes| C["Acquire Samples"]
    C --> D["Run TinyML Inference"]
    D --> E{"Anomaly Detected?"}
    E -->|Yes| F["Raise Fault Alert"]
    E -->|No| A
    F --> A

    B -->|No| G["Count Consecutive Errors"]
    G --> H{"Error Limit Reached?"}
    H -->|No| A
    H -->|Yes| I["Initiate Bus Recovery"]
    I --> J["Reset Interface and Reinitialize Sensor"]
    J --> K{"Sensor Responding?"}
    K -->|Yes| L["Clear Error State and Resume Monitoring"]
    L --> A
    K -->|No| M{"Retry Limit Reached?"}
    M -->|No| I
    M -->|Yes| N["Enter Safe State"]
```

**Important:** Recovery applies to the sensor communication interface and sensor initialization. A physical motor fault is detected and reported; the system does not automatically repair the motor.

## 7. Fault Injection and Testing

The firmware includes serial commands to demonstrate communication-fault handling.

| Command | Function |
|---|---|
| `F` | Inject a simulated communication fault |
| `R` | Clear the injected fault and reset monitoring |

The fault-injection mechanism allows the recovery sequence to be tested without physically disconnecting the sensor.

For the simulated firmware fault, the injected software fault is cleared during a recovery retry so that successful recovery can be demonstrated.

A real persistent hardware disconnection is handled separately and can result in Safe State if communication cannot be restored.

## 8. Streamlit Monitoring Dashboard

The project includes a Python-based Streamlit dashboard for the DS18B20 thermal-monitoring firmware.

The dashboard communicates with the ESP32 over USB serial using PySerial.

### Dashboard Features

- COM port selection and serial connection management.
- Live temperature display.
- Ambient baseline monitoring.
- TinyML reconstruction-error monitoring.
- Configured anomaly threshold display.
- 1-Wire communication health status.
- Thermal anomaly alerts.
- Sensor disconnection and Safe State indication.
- Recovery count and recovery time.
- Temperature and reconstruction-error plots using Plotly.
- Fault diagnosis and operator guidance.
- Event and recovery history.
- Demo mode for demonstrating dashboard behaviour without hardware.

### Dashboard Data Flow

```mermaid
flowchart LR
    A["ESP32 Thermal Firmware"] --> B["USB Serial"]
    B --> C["Python PySerial Worker"]
    C --> D["Telemetry Parsing"]
    D --> E["Streamlit Application"]
    E --> F["Live Metrics"]
    E --> G["Plotly Charts"]
    E --> H["Fault Diagnosis"]
    E --> I["Recovery History"]
```

The dashboard is currently implemented for the thermal-monitoring firmware. The MPU6050 vibration firmware reports its monitoring and recovery information through the serial interface.

## 9. Repository Structure

```text
AI-ML-based-Embedded-Self-Healing-System/
│
├── dashboard/
│   ├── app.py
│   └── requirements.txt
│
├── sketch_dec3a/
│   ├── sketch_dec3a.ino
│   ├── temp_autoencoder_model.h
│   └── sketch_dec4a/
│       ├── sketch_dec4a.ino
│       ├── temp_autoencoder_model.h
│       └── mpu_autoencoder_model.h
│
├── sketchmpu6050_dec3a/
│   ├── sketchmpu6050_dec3a.ino
│   └── temp_autoencoder_model.h
│
├── aiml_5thsemproject.ino
│
├── Data_1.csv
├── Data_2.csv
├── TEMPDATA_converted.csv
│
├── preprocess_motor_data.m
├── clean_motor_data.m
├── extract_motor_features.m
├── training_code.m
├── motor_autoencoder_model.m
├── abnormal_trainin_code.m
├── evaluvate_motor_model.m
│
├── prepare_temp_features.m
├── train_temp_autoencoder.m
├── export_temp_model_to_cpp.m
├── evaluate_temp_model.m
├── compare_isolation_forest.m
│
├── temp_autoencoder_model.h
└── mpu_autoencoder_model.h
```

## 10. How to Run

### A. Hardware Setup

**Thermal monitoring**

- Connect DS18B20 DATA to ESP32 GPIO 4.
- Connect VCC to 3.3 V and GND to GND.
- Use a 4.7 kΩ pull-up resistor between DATA and 3.3 V.

**Vibration monitoring**

- Connect MPU6050 SDA to GPIO 21.
- Connect MPU6050 SCL to GPIO 22.
- Connect VCC and GND appropriately.

### B. Upload ESP32 Firmware

1. Open the relevant `.ino` sketch in Arduino IDE.
2. Install the required sensor libraries for the selected firmware.
3. Select the ESP32 board and COM port.
4. Upload the firmware.
5. Open Serial Monitor at 115200 baud.

Choose the thermal or vibration firmware independently according to the sensor being tested.

### C. Run the Dashboard

Navigate to the dashboard directory:

```powershell
cd dashboard
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Launch the application:

```powershell
streamlit run app.py
```

Select the correct ESP32 COM port and click **Connect**.

Use Demo Mode to explore dashboard behaviour without connecting the hardware.

## 11. Current Functional Capabilities

| Functionality | Implementation |
|---|---|
| Temperature monitoring | DS18B20 + ESP32 |
| Motor vibration monitoring | MPU6050 + ESP32 |
| Temperature anomaly detection | Embedded autoencoder |
| Vibration anomaly detection | Embedded autoencoder |
| Model training and evaluation | MATLAB |
| On-device ML inference | C++ model headers |
| Thermal sensor communication recovery | 1-Wire reset and reinitialization |
| MPU6050 communication recovery | I²C bus recovery |
| Recovery retry mechanism | Implemented in firmware |
| Safe State handling | Implemented in firmware |
| Fault injection | Serial commands |
| Live thermal dashboard | Streamlit |
| Telemetry visualization | Plotly |

## 12. Limitations and Future Scope

The current implementation establishes an embedded anomaly-detection and communication-recovery prototype.

Potential future improvements include:

- Integrating thermal and vibration monitoring into a unified firmware architecture.
- Adding a unified dashboard for both sensor branches.
- Extending fault diagnosis with additional operating parameters.
- Implementing actuator-level corrective control for supported industrial applications.
- Expanding datasets with diverse operating conditions and independently verified fault labels.
- Conducting extended real-world validation under different environmental and load conditions.
- Adding remote monitoring and secure industrial communication interfaces.

## 13. Conclusion

This project demonstrates how machine learning and embedded systems can be combined to build intelligent monitoring nodes capable of detecting abnormal operating behaviour and responding to communication failures.

By deploying trained autoencoders directly on the ESP32, the system performs local anomaly inference without depending on cloud processing. Its communication recovery mechanisms, retry logic and Safe State handling improve resilience against sensor-interface failures.

The combination of MATLAB-based model development, ESP32 edge inference, FreeRTOS-based monitoring and a Streamlit telemetry dashboard provides a foundation for intelligent predictive-maintenance and self-healing embedded-system research.

---

## Author

**Shreesha Kumar P**

B.E. Electronics and Communication Engineering

GitHub: [@shreesha509](https://github.com/shreesha509)

**Project Repository:**  
[AI-ML-Based Embedded Self-Healing System](https://github.com/shreesha509/AI-ML-based-Embedded-Self-Healing-System)
