# 🏠 House Price Prediction System

An AI-powered desktop application that predicts house prices based on property features and location. Built as a final-year college project using Python, scikit-learn, and Tkinter.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📸 Screenshots

<img width="1050" height="880" alt="WhatsApp Image 2026-07-04 at 8 15 10 PM" src="https://github.com/user-attachments/assets/d8d798e1-3a10-4def-82ad-8d54d142ee2d" />

---

## ✨ Features

- **📊 Synthetic Dataset Generator** – Creates 500+ realistic housing records.
- **🧹 Data Preprocessing** – Handles missing values, removes duplicates, encodes categorical variables, and scales features.
- **📈 Data Visualization** – Generates 5 key graphs (Area vs Price, Correlation Heatmap, Price Distribution, etc.) saved automatically.
- **🤖 Machine Learning Model** – Uses **Linear Regression** with an 80:20 train-test split.
- **📦 Model Persistence** – Saves the trained model, scaler, and encoder using `pickle` for future use.
- **🖥️ Modern GUI** – Built with Tkinter featuring:
  - Input fields for Area, Bedrooms, Bathrooms, Age, Parking.
  - Dropdown for Location selection.
  - **Dark/Light Mode** toggle.
  - **Prediction History** panel.
  - **Export Report to PDF** functionality.
- **⚠️ Error Handling** – Validates user inputs and provides clear error messages.

---

## 🛠️ Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Language** | Python 3.8+ |
| **Data Handling** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | Scikit-learn (Linear Regression, StandardScaler, LabelEncoder) |
| **GUI Framework** | Tkinter (ttk) |
| **PDF Generation** | ReportLab |
| **Model Serialization** | Pickle |

---

## 📁 Project Structure

HousePricePrediction/
│
├── dataset/
│ └── housing.csv # Generated dataset (500+ records)
│
├── model/
│ └── house_model.pkl # Trained model + scaler + encoder
│
├── graphs/ # Saved visualizations
│ ├── area_vs_price.png
│ ├── bedrooms_vs_price.png
│ ├── location_avg_price.png
│ ├── correlation_heatmap.png
│ └── price_distribution.png
│
├── reports/ # Exported PDF prediction reports
│
├── train_model.py # Data generation, EDA, training & saving
├── gui.py # Main GUI application
├── predict.py # (Optional) Command-line prediction
├── requirements.txt # Python dependencies
└── README.md # Project documentation


---

## 🚀 Installation & Setup

Follow these steps to run the project on your local machine:

### 1. Clone the Repository
```bash
git clone https://github.com/diyakarmakar133348-ai/House-price-Prediction-system.git
cd House-price-Prediction-system
2. Install Dependencies
Make sure you have Python 3.8+ installed. Then run:

bash
pip install -r requirements.txt
Note: Tkinter comes pre-installed with Python on Windows/macOS. For Linux, run sudo apt-get install python3-tk.

3. Train the Model
This step generates the dataset, creates visualizations, trains the model, and saves it.

bash
python train_model.py
You should see output like:

text
Dataset generated and saved to dataset/housing.csv
Model Evaluation:
R² Score: 0.85
Model and preprocessors saved to 'model/house_model.pkl'
4. Launch the GUI Application
bash
python gui.py
5. (Optional) Command-Line Prediction
You can also test the model directly via terminal:

bash
python predict.py 1200 3 2 10 1 Downtown
🖱️ How to Use the GUI
Enter Property Details – Fill in Area, Bedrooms, Bathrooms, Age, and Parking.

Select Location – Choose from the dropdown (e.g., Downtown, Suburb, etc.).

Click "Predict Price" – The estimated price, confidence score, and property summary will appear.

Toggle Theme – Use the Dark/Light Mode button in the top-right corner.

View History – All predictions are stored in the history panel at the bottom.

Export Report – Click "Export Report (PDF)" to save the prediction history as a PDF file.

📊 Model Performance
After training, the model achieves the following metrics on the test set:

Metric	Score
R² Score	~0.85
Mean Absolute Error (MAE)	~15,000
Mean Squared Error (MSE)	~500,000,000
Note: Scores may vary slightly due to the random generation of the dataset.

📈 Visualizations Generated
Running train_model.py automatically creates these graphs in the graphs/ folder:

Area vs Price – Scatter plot showing price trends based on square footage.

Bedrooms vs Price – Box plot illustrating price distribution by bedroom count.

Location-wise Average Prices – Bar chart comparing average prices across locations.

Correlation Heatmap – Matrix showing feature correlations.

Price Distribution – Histogram with KDE of the target variable.

🤝 Contributing
This is a college project, but suggestions and improvements are welcome!
Feel free to fork the repository and submit a pull request.

📜 License
This project is for educational purposes only. You are free to use, modify, and distribute it with proper attribution.

👩‍💻 Author
Diya Karmakar – GitHub


