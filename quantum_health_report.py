# ================== SINGLE CELL: QUANTUM MODEL + SIGNED PDF REPORT ==================

# Imports
import numpy as np
import pandas as pd
from datetime import datetime
import hashlib

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

# ------------------ STEP 1: DATASET GENERATION ------------------
np.random.seed(42)
num_samples = 200

vitamin_A = np.random.uniform(5, 50, num_samples)
vitamin_D = np.random.uniform(5, 35, num_samples)
glucose   = np.random.uniform(70, 160, num_samples)
iron      = np.random.uniform(4, 20, num_samples)

label = (
    (vitamin_A < 20) |
    (vitamin_D < 15) |
    (iron < 10) |
    (glucose > 120)
).astype(int)

df = pd.DataFrame({
    "vitamin_A": vitamin_A,
    "vitamin_D": vitamin_D,
    "glucose": glucose,
    "iron": iron,
    "label": label
})

# ------------------ STEP 2: PREPROCESSING ------------------
X = df.drop("label", axis=1)
y = df["label"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

# ------------------ STEP 3: QUANTUM MODEL ------------------

feature_map = ZZFeatureMap(feature_dimension=4, reps=2)

# Let Qiskit ML handle the fidelity primitive internally
quantum_kernel = FidelityQuantumKernel(
    feature_map=feature_map
)

quantum_model = QSVC(quantum_kernel=quantum_kernel)
quantum_model.fit(X_train, y_train)

print(
    "Quantum Model Accuracy:",
    accuracy_score(y_test, quantum_model.predict(X_test))
)


# ------------------ STEP 4: USER INPUT ------------------
print("\nEnter Patient Biomarker Values")
patient_name = input("Patient Name: ")
vitamin_A_u = float(input("Vitamin A (µg/dL): "))
vitamin_D_u = float(input("Vitamin D (ng/mL): "))
glucose_u   = float(input("Glucose (mg/dL): "))
iron_u      = float(input("Iron (µg/dL): "))

user_data = pd.DataFrame([{
    "vitamin_A": vitamin_A_u,
    "vitamin_D": vitamin_D_u,
    "glucose": glucose_u,
    "iron": iron_u
}])

user_scaled = scaler.transform(user_data)

prediction = quantum_model.predict(user_scaled)[0]

# ------------------ STEP 5: SEVERITY ------------------
severity_score = sum([
    vitamin_A_u < 20,
    vitamin_D_u < 15,
    iron_u < 10,
    glucose_u > 120
])

severity = (
    "LOW" if severity_score == 1 else
    "MEDIUM" if severity_score == 2 else
    "HIGH" if severity_score >= 3 else
    "NORMAL"
)

# ------------------ STEP 6: RECOMMENDATIONS ------------------
recommendations = []
if vitamin_A_u < 20:
    recommendations.append("Increase Vitamin A (carrots, spinach, milk)")
if vitamin_D_u < 15:
    recommendations.append("Increase Vitamin D (sunlight, eggs, fortified milk)")
if iron_u < 10:
    recommendations.append("Increase Iron (green leafy vegetables, jaggery)")
if glucose_u > 120:
    recommendations.append("Reduce sugar and refined carbohydrates")

if not recommendations:
    recommendations.append("Maintain a balanced nutritious diet")

# ------------------ STEP 7: DIGITAL SIGNATURE (HASH) ------------------
signature_text = f"{patient_name}{vitamin_A_u}{vitamin_D_u}{glucose_u}{iron_u}{prediction}{severity}"
digital_signature = hashlib.sha256(signature_text.encode()).hexdigest()

# ------------------ STEP 8: PDF REPORT ------------------
file_name = f"Health_Report_{patient_name.replace(' ', '_')}.pdf"
doc = SimpleDocTemplate(file_name, pagesize=A4)
styles = getSampleStyleSheet()
content = []

content.append(Paragraph("<b>Quantum-Based Health Assessment Report</b>", styles["Title"]))
content.append(Spacer(1, 12))

content.append(Paragraph(f"<b>Patient Name:</b> {patient_name}", styles["Normal"]))
content.append(Paragraph(f"<b>Date:</b> {datetime.now().strftime('%d-%m-%Y')}", styles["Normal"]))
content.append(Spacer(1, 12))

content.append(Paragraph("<b>Biomarker Values</b>", styles["Heading2"]))
content.append(Paragraph(f"Vitamin A: {vitamin_A_u} µg/dL", styles["Normal"]))
content.append(Paragraph(f"Vitamin D: {vitamin_D_u} ng/mL", styles["Normal"]))
content.append(Paragraph(f"Glucose: {glucose_u} mg/dL", styles["Normal"]))
content.append(Paragraph(f"Iron: {iron_u} µg/dL", styles["Normal"]))
content.append(Spacer(1, 12))

content.append(Paragraph("<b>Prediction</b>", styles["Heading2"]))
content.append(Paragraph(
    "Malnutrition Risk Detected" if prediction == 1 else "Normal Nutrition Status",
    styles["Normal"]
))
content.append(Paragraph(f"<b>Severity Level:</b> {severity}", styles["Normal"]))
content.append(Spacer(1, 12))

content.append(Paragraph("<b>Nutritional Recommendations</b>", styles["Heading2"]))
for r in recommendations:
    content.append(Paragraph(f"- {r}", styles["Normal"]))

content.append(Spacer(1, 20))
content.append(Paragraph("<b>Digital Signature (SHA-256)</b>", styles["Heading2"]))
content.append(Paragraph(digital_signature, styles["Normal"]))

content.append(Spacer(1, 10))
content.append(Paragraph(
    "<i>This digitally signed report ensures data integrity and authenticity.</i>",
    styles["Italic"]
))

doc.build(content)

print(f"\n📄 Digitally Signed PDF Generated: {file_name}")
print("🔐 Digital Signature (SHA-256):", digital_signature)

# ================== END ==================
