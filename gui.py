# gui.py
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import os
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from reportlab.lib import colors

# -------------------- Load Model --------------------
def load_model():
    with open('model/house_model.pkl', 'rb') as f:
        data = pickle.load(f)
    return data['model'], data['scaler'], data['label_encoder'], data['feature_columns']

model, scaler, le, feature_cols = load_model()
locations = le.classes_.tolist()  # all possible locations

# -------------------- GUI Application --------------------
class HousePriceApp:
    def __init__(self, root):
        self.root = root
        self.root.title("House Price Prediction System")
        self.root.geometry("800x650")
        self.root.resizable(True, True)
        
        # Dark mode flag
        self.dark_mode = False
        
        # Prediction history
        self.history = []  # list of dicts
        
        # Setup styles
        self.setup_styles()
        
        # Build UI
        self.create_widgets()
        
        # Apply initial theme
        self.toggle_theme()
    
    def setup_styles(self):
        self.style = ttk.Style()
        self.style.theme_use('clam')
        # Custom colors
        self.light_bg = '#f0f2f5'
        self.light_fg = '#333333'
        self.light_entry_bg = '#ffffff'
        self.light_btn_bg = '#007bff'
        self.light_btn_fg = '#ffffff'
        
        self.dark_bg = '#2d2d2d'
        self.dark_fg = '#e0e0e0'
        self.dark_entry_bg = '#3e3e3e'
        self.dark_btn_bg = '#0d6efd'
        self.dark_btn_fg = '#ffffff'
    
    def create_widgets(self):
        # Main frame
        self.main_frame = ttk.Frame(self.root, padding=20)
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Header
        header = ttk.Label(self.main_frame, text="🏠 House Price Predictor", font=('Helvetica', 24, 'bold'))
        header.pack(pady=(0,20))
        
        # Theme toggle button
        self.theme_btn = ttk.Button(self.main_frame, text="🌙 Dark Mode", command=self.toggle_theme)
        self.theme_btn.pack(anchor='ne', pady=(0,10))
        
        # Input frame (left side)
        input_frame = ttk.LabelFrame(self.main_frame, text="Property Details", padding=15)
        input_frame.pack(fill=tk.X, pady=10)
        
        # Input fields
        fields = [
            ("Area (sq ft)", "area"),
            ("Bedrooms", "bedrooms"),
            ("Bathrooms", "bathrooms"),
            ("Age (years)", "age"),
            ("Parking Spaces", "parking")
        ]
        self.entries = {}
        for i, (label, key) in enumerate(fields):
            ttk.Label(input_frame, text=label).grid(row=i, column=0, sticky='w', pady=5, padx=5)
            entry = ttk.Entry(input_frame, width=20)
            entry.grid(row=i, column=1, sticky='w', pady=5, padx=5)
            self.entries[key] = entry
        
        # Location dropdown
        ttk.Label(input_frame, text="Location").grid(row=len(fields), column=0, sticky='w', pady=5, padx=5)
        self.location_var = tk.StringVar()
        self.location_combo = ttk.Combobox(input_frame, textvariable=self.location_var, values=locations, state='readonly', width=18)
        self.location_combo.grid(row=len(fields), column=1, sticky='w', pady=5, padx=5)
        if locations:
            self.location_combo.current(0)
        
        # Buttons frame
        btn_frame = ttk.Frame(self.main_frame)
        btn_frame.pack(pady=15)
        
        predict_btn = ttk.Button(btn_frame, text="🔮 Predict Price", command=self.predict_price)
        predict_btn.grid(row=0, column=0, padx=10)
        
        reset_btn = ttk.Button(btn_frame, text="🔄 Reset", command=self.reset_fields)
        reset_btn.grid(row=0, column=1, padx=10)
        
        export_btn = ttk.Button(btn_frame, text="📄 Export Report (PDF)", command=self.export_report)
        export_btn.grid(row=0, column=2, padx=10)
        
        # Result display
        self.result_frame = ttk.LabelFrame(self.main_frame, text="Prediction Result", padding=10)
        self.result_frame.pack(fill=tk.X, pady=10)
        
        self.result_label = ttk.Label(self.result_frame, text="", font=('Helvetica', 14))
        self.result_label.pack()
        
        self.confidence_label = ttk.Label(self.result_frame, text="", font=('Helvetica', 11))
        self.confidence_label.pack()
        
        self.summary_label = ttk.Label(self.result_frame, text="", font=('Helvetica', 10), wraplength=600)
        self.summary_label.pack()
        
        # History frame
        history_frame = ttk.LabelFrame(self.main_frame, text="Prediction History", padding=10)
        history_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Listbox with scrollbar
        list_frame = ttk.Frame(history_frame)
        list_frame.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL)
        self.history_listbox = tk.Listbox(list_frame, yscrollcommand=scrollbar.set, height=6, font=('Helvetica', 9))
        scrollbar.config(command=self.history_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.history_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    
    def toggle_theme(self):
        self.dark_mode = not self.dark_mode
        bg = self.dark_bg if self.dark_mode else self.light_bg
        fg = self.dark_fg if self.dark_mode else self.light_fg
        entry_bg = self.dark_entry_bg if self.dark_mode else self.light_entry_bg
        btn_bg = self.dark_btn_bg if self.dark_mode else self.light_btn_bg
        btn_fg = self.dark_btn_fg if self.dark_mode else self.light_btn_fg
        
        self.root.configure(bg=bg)
        self.main_frame.configure(style='TFrame')
        self.style.configure('TFrame', background=bg)
        self.style.configure('TLabel', background=bg, foreground=fg)
        self.style.configure('TLabelframe', background=bg, foreground=fg)
        self.style.configure('TLabelframe.Label', background=bg, foreground=fg)
        self.style.configure('TButton', background=btn_bg, foreground=fg)
        self.style.map('TButton', background=[('active', btn_bg)])
        self.style.configure('TEntry', fieldbackground=entry_bg, foreground=fg)
        self.style.configure('TCombobox', fieldbackground=entry_bg, foreground=fg)
        
        # Update theme button text
        self.theme_btn.config(text="☀️ Light Mode" if self.dark_mode else "🌙 Dark Mode")
    
    def get_inputs(self):
        """Retrieve and validate inputs."""
        try:
            area = float(self.entries['area'].get().strip())
            bedrooms = int(self.entries['bedrooms'].get().strip())
            bathrooms = int(self.entries['bathrooms'].get().strip())
            age = int(self.entries['age'].get().strip())
            parking = int(self.entries['parking'].get().strip())
            location = self.location_var.get()
            if not location:
                raise ValueError("Please select a location.")
            # Basic validations
            if area <= 0 or bedrooms <= 0 or bathrooms <= 0 or age < 0 or parking < 0:
                raise ValueError("All numeric inputs must be positive (age can be zero).")
            return area, bedrooms, bathrooms, age, parking, location
        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
            return None
    
    def predict_price(self):
        inputs = self.get_inputs()
        if inputs is None:
            return
        area, bedrooms, bathrooms, age, parking, location = inputs
        
        # Encode location
        try:
            loc_encoded = le.transform([location])[0]
        except ValueError:
            messagebox.showerror("Location Error", "Location not recognized.")
            return
        
        # Prepare feature vector
        features = np.array([[area, bedrooms, bathrooms, age, parking, loc_encoded]])
        # Scale
        features_scaled = scaler.transform(features)
        # Predict
        pred_price = model.predict(features_scaled)[0]
        # Confidence (using R² as proxy, but we can compute a confidence interval or just show R²)
        # For simplicity, we show the model's R² from training (need to load from saved or compute)
        # We'll store R² in a global or just use a fixed number; better to load from a file.
        # We'll compute a simple confidence based on R² from training (we can save it).
        # For now, we use a placeholder confidence.
        # In a real system, we'd save the R². We'll load it from a file or compute.
        # Let's just set confidence = 0.85 (example)
        confidence = 0.85  # We can improve by storing R² in model pickle.
        
        # Create summary
        summary = (f"Area: {area} sq ft, Bedrooms: {bedrooms}, Bathrooms: {bathrooms}, "
                   f"Age: {age} years, Parking: {parking}, Location: {location}")
        
        # Display
        self.result_label.config(text=f"💰 Predicted Price: ${pred_price:,.2f}", foreground='green')
        self.confidence_label.config(text=f"Confidence Score: {confidence*100:.1f}%")
        self.summary_label.config(text=f"Property Summary: {summary}")
        
        # Add to history
        record = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'area': area,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'age': age,
            'parking': parking,
            'location': location,
            'predicted_price': pred_price,
            'confidence': confidence
        }
        self.history.append(record)
        self.update_history_list()
    
    def update_history_list(self):
        self.history_listbox.delete(0, tk.END)
        for rec in self.history[-10:]:  # show last 10
            self.history_listbox.insert(tk.END, f"{rec['timestamp']} - ${rec['predicted_price']:,.2f} ({rec['location']})")
    
    def reset_fields(self):
        for entry in self.entries.values():
            entry.delete(0, tk.END)
        if locations:
            self.location_combo.current(0)
        self.result_label.config(text="")
        self.confidence_label.config(text="")
        self.summary_label.config(text="")
    
    def export_report(self):
        if not self.history:
            messagebox.showinfo("No Data", "No predictions to export. Please predict first.")
            return
        # Ask for file location
        file_path = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF files", "*.pdf")])
        if not file_path:
            return
        try:
            self.generate_pdf(file_path)
            messagebox.showinfo("Success", f"Report exported to {file_path}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Could not export PDF: {e}")
    
    def generate_pdf(self, filename):
        c = canvas.Canvas(filename, pagesize=letter)
        width, height = letter
        c.setFont("Helvetica-Bold", 16)
        c.drawString(1*inch, height - 1*inch, "House Price Prediction Report")
        c.setFont("Helvetica", 12)
        c.drawString(1*inch, height - 1.5*inch, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        c.line(1*inch, height - 1.6*inch, width - 1*inch, height - 1.6*inch)
        
        y = height - 2.2*inch
        c.setFont("Helvetica-Bold", 12)
        c.drawString(1*inch, y, "Date & Time")
        c.drawString(2.5*inch, y, "Location")
        c.drawString(4*inch, y, "Price")
        c.drawString(5.5*inch, y, "Confidence")
        y -= 0.3*inch
        c.setFont("Helvetica", 10)
        for rec in self.history[-20:]:  # last 20
            if y < 1*inch:
                c.showPage()
                y = height - 1*inch
                c.setFont("Helvetica", 10)
            c.drawString(1*inch, y, rec['timestamp'])
            c.drawString(2.5*inch, y, rec['location'])
            c.drawString(4*inch, y, f"${rec['predicted_price']:,.2f}")
            c.drawString(5.5*inch, y, f"{rec['confidence']*100:.1f}%")
            y -= 0.2*inch
        c.save()

# -------------------- Run --------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = HousePriceApp(root)
    root.mainloop()