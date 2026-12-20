\# 🚗 SmartCrash AI – Intelligent Accident Detection \& Emergency Alert System



\### AI-powered vehicle crash detection and emergency response support



SmartCrash AI is an intelligent accident detection software prototype designed to identify potential road accidents using machine learning and simulated vehicle sensor data.



The project aims to reduce emergency response delays by detecting possible crashes, providing an alert confirmation countdown, recording incident information and displaying location details for emergency response support.



\---



\## 🎯 Problem Statement



Road accidents can result in serious injuries and loss of life. Delays in identifying accidents and notifying emergency responders can make the situation worse.



SmartCrash AI aims to address this challenge through an AI-powered accident detection and alert platform.



\## 💡 Our Solution



SmartCrash AI uses machine learning to classify vehicle sensor patterns into three categories:



\- 🚨 Crash

\- ⚠️ Near Miss

\- ✅ Normal Driving



When a crash is detected, the prototype initiates a 10-second countdown, allowing the user to cancel a false alert.



If the countdown is not cancelled, the system records the incident and demonstrates an emergency notification workflow.



\## ✨ Key Features



\### 1. AI-Based Crash Detection

\- Uses a trained XGBoost machine-learning model.

\- Analyses accelerometer, gyroscope and GPS speed features.

\- Classifies driving events into Crash, Near Miss and Normal Driving.

\- Uses an experimental crash probability threshold.



\### 2. Emergency Alert Simulation

\- Automatic crash alert workflow.

\- 10-second cancellation countdown.

\- Incident recording after countdown completion.

\- Simulated control-room acknowledgement.



\### 3. Location Support

\- Requests browser-based location access.

\- Displays available latitude and longitude.

\- Provides a Google Maps location link.

\- Uses demonstration coordinates when browser location is unavailable.



\### 4. Occupant and Impact Information

\- Manual occupant information input.

\- Impact severity indication.

\- Incident information displayed on the dashboard.



\### 5. Incident Management

\- Stores incident records using SQLite.

\- Displays previous incident information.

\- Tracks incident acknowledgement status.



\### 6. Analytics and Reports

\- Interactive dashboard.

\- Crash detection statistics.

\- Incident analytics and visualisations.

\- PDF and Excel report generation.



\---



\## 🧠 Machine Learning Model



The project uses the XGBoost classification algorithm.



\### Input Features



The model uses vehicle sensor-related features, including:



\- Accelerometer X, Y and Z statistics.

\- Gyroscope X, Y and Z statistics.

\- GPS speed statistics.

\- Engineered sensor magnitude and variability features.

\- Vehicle size information.



\### Classification Output



| Class | Prediction |

|---|---|

| 0 | Crash |

| 1 | Near Miss |

| 2 | Normal Driving |



\### Model Performance



The experimental model achieved approximately 78.9% overall accuracy on its held-out evaluation data.



The crash class achieved approximately:

\- Precision: 89.9%

\- Recall: 95.0%



These are experimental evaluation results and do not establish real-world safety or reliability.



\---



\## 🛠️ Technology Stack



| Technology | Purpose |

|---|---|

| Python | Main programming language |

| Streamlit | Interactive dashboard |

| XGBoost | Machine learning classification |

| Scikit-learn | Model evaluation and preprocessing |

| Pandas | Data processing |

| NumPy | Numerical operations |

| Plotly | Data visualisation |

| SQLite | Incident database |

| OpenCV | Computer vision library availability |

| ReportLab | PDF report generation |

| OpenPyXL | Excel report generation |



\---



\## 📂 Project Structure



```text

SmartCrashAI/

│

├── app.py

├── requirements.txt

├── inspect\_dataset.py

├── test\_installation.py

│

├── config/

│

├── data/

│   ├── raw/

│   └── processed/

│

├── models/

│

├── reports/

│

├── src/

│   └── crash detection modules

│

├── tests/

│

├── training/

│   ├── prepare\_dataset.py

│   ├── train\_crash\_model.py

│   ├── train\_model\_v2.py

│   ├── train\_model\_v3.py

│   ├── validate\_dataset.py

│   └── model evaluation scripts

│

└── README.md

```



\---



\## ⚙️ Installation and Setup



\### Prerequisites



\- Python 3.10 or later (a compatible Python version is recommended).

\- pip package manager.

\- Git.



\### Step 1: Clone the Repository



```bash

git clone https://github.com/masskani250-eng/SmartcrashAi.git

```



\### Step 2: Navigate to the Project



```bash

cd SmartcrashAi

```



\### Step 3: Create a Virtual Environment



```bash

python -m venv .venv

```



\### Step 4: Activate the Environment



\*\*Windows PowerShell:\*\*



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



\### Step 5: Install Dependencies



```bash

pip install -r requirements.txt

```



\### Step 6: Run the Application



```bash

streamlit run app.py

```



The application will open in your browser, usually at:



```text

http://localhost:8501

```



\---



\## 📊 Dataset



The project uses the VZCrash dataset.



\*\*Dataset:\*\* VZCrash  

\*\*Source:\*\* https://huggingface.co/datasets/vzc-research-chapter/VZCrash



The dataset contains driving-related sensor information and event categories used for machine-learning experimentation.



\*\*Dataset licence:\*\* CC BY-NC 4.0 (Attribution-NonCommercial 4.0 International).



Dataset attribution must be retained. The dataset's non-commercial restrictions apply to its use and redistribution.



\---



\## 🚧 Current Prototype Limitations



SmartCrash AI is currently a software-based demonstration prototype.



The following capabilities are not yet implemented:



\- Physical vehicle-mounted crash detection hardware.

\- Direct connection to certified vehicle crash sensors.

\- Dedicated vehicle GPS hardware.

\- Live cellular communication module.

\- Real-time SMS or telephone emergency calls.

\- Direct integration with India's 112 emergency response system.

\- Live camera-based occupant monitoring.

\- Automatic medical diagnosis or injury prediction.



The current application uses synthetic sensor profiles for selected demonstration scenarios and dataset-based replay for the Near Miss scenario.



Browser location is used for demonstration and is not equivalent to dedicated vehicle GPS.



The impact severity indicator is experimental and should not be interpreted as a medical assessment.



\*\*SmartCrash AI is not a certified automotive safety system and must not be used as a replacement for existing vehicle safety equipment or emergency services.\*\*



\---



\## 🔮 Future Scope



\- Develop a physical vehicle-mounted prototype.

\- Integrate accelerometer and gyroscope hardware.

\- Add dedicated GPS and cellular connectivity.

\- Explore authorised emergency response integration.

\- Improve crash detection using real-world sensor recordings.

\- Develop advanced occupant monitoring capabilities.

\- Conduct extensive real-world testing and safety validation.

\- Explore integration with vehicle manufacturers and emergency response organisations.



\---



\## 🌍 Expected Impact



SmartCrash AI aims to contribute to road safety by:



\- Reducing delays in identifying potential accidents.

\- Supporting faster incident reporting.

\- Providing useful location information.

\- Improving awareness of possible crash events.

\- Creating a foundation for future intelligent emergency response systems.



\---



\## 👨‍💻 Project Information



\*\*Project Name:\*\* SmartCrash AI  

\*\*Project Concept:\*\* AI-Based Accident Detection and Emergency Alert System  

\*\*Repository:\*\* https://github.com/masskani250-eng/SmartcrashAi



\*\*Developed as a hackathon prototype.\*\*



\---



\## 📜 Disclaimer



This project is developed for educational, research and demonstration purposes.



Its machine-learning predictions are experimental and have not been certified for real-world accident detection. Emergency alerts shown in the application are simulated and do not contact actual emergency services.



The project should not be relied upon for life-critical decisions.

