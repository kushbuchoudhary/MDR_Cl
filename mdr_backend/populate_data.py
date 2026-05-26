#!/usr/bin/env python3
"""
Populate MongoDB with sample data for testing and demonstration
"""
import os
import sys
from datetime import datetime, timedelta
from pymongo import MongoClient
from bson.objectid import ObjectId

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

from app import create_app, mongo

def populate_sample_data():
    """Populate MongoDB with realistic sample data"""
    app = create_app()
    
    with app.app_context():
        # Connect to MongoDB
        db = mongo.db
        
        print("\n" + "="*60)
        print("POPULATING SAMPLE DATA")
        print("="*60)
        
        # Get existing admin user ID for references
        admin = db.users.find_one({"email": "admin@hospital.com"})
        if not admin:
            print("✗ Admin user not found. Run setup.py first.")
            return
        
        admin_id = admin["_id"]
        
        # Clear existing sample data (keep users).
        # Note: registered patients are also backed up to data/patients_registry.json
        # and will be restored into MongoDB on the next app startup.
        collections_to_clear = ["patients", "contacts", "alerts", "predictions"]
        for coll in collections_to_clear:
            count = db[coll].delete_many({})
            print(f"✓ Cleared {coll} collection ({count.deleted_count} documents)")
        
        # Sample Patients
        print("\n--- Adding Sample Patients ---")
        patients_data = [
            {
                "name": "John Smith",
                "email": "john.smith@example.com",
                "age": 35,
                "gender": "M",
                "phone": "555-0101",
                "mdr_status": "confirmed",
                "created_at": datetime.utcnow(),
                "last_checked": datetime.utcnow(),
                "created_by": admin_id,
                "risk_level": "high",
                "medical_history": ["TB", "MDR-TB"],
                "medications": ["Isoniazid", "Rifampicin"]
            },
            {
                "name": "Sarah Johnson",
                "email": "sarah.johnson@example.com",
                "age": 42,
                "gender": "F",
                "phone": "555-0102",
                "mdr_status": "suspected",
                "created_at": datetime.utcnow() - timedelta(days=5),
                "last_checked": datetime.utcnow(),
                "created_by": admin_id,
                "risk_level": "medium",
                "medical_history": ["Respiratory infection"],
                "medications": ["Amoxicillin", "Clavulanic acid"]
            },
            {
                "name": "Michael Chen",
                "email": "michael.chen@example.com",
                "age": 28,
                "gender": "M",
                "phone": "555-0103",
                "mdr_status": "under_observation",
                "created_at": datetime.utcnow() - timedelta(days=10),
                "last_checked": datetime.utcnow(),
                "created_by": admin_id,
                "risk_level": "low",
                "medical_history": ["Common cold"],
                "medications": ["Paracetamol"]
            }
        ]
        
        result = db.patients.insert_many(patients_data)
        print(f"✓ Added {len(result.inserted_ids)} patients")
        patient_ids = result.inserted_ids
        
        # Sample Contacts
        print("\n--- Adding Sample Contacts ---")
        contacts_data = []
        
        # Contacts for John Smith (high risk)
        for i, contact_name in enumerate(["Alice Brown", "Bob Wilson", "Carol Davis"]):
            contacts_data.append({
                "patient_id": patient_ids[0],
                "contact_name": contact_name,
                "contact_phone": f"555-010{4+i}",
                "contact_date": datetime.utcnow() - timedelta(days=i),
                "contact_duration": 30 + (i * 15),  # minutes
                "location": "Hospital Room 101",
                "risk_score": 0.75 - (i * 0.1),
                "status": "monitored",
                "created_at": datetime.utcnow() - timedelta(days=i),
                "notes": f"Close contact during treatment phase {i+1}"
            })
        
        # Contacts for Sarah Johnson (medium risk)
        for i, contact_name in enumerate(["Eve Martinez", "Frank Davis"]):
            contacts_data.append({
                "patient_id": patient_ids[1],
                "contact_name": contact_name,
                "contact_phone": f"555-011{4+i}",
                "contact_date": datetime.utcnow() - timedelta(days=i+1),
                "contact_duration": 20 + (i * 10),
                "location": "Clinic Waiting Area",
                "risk_score": 0.45 - (i * 0.05),
                "status": "monitored",
                "created_at": datetime.utcnow() - timedelta(days=i+1),
                "notes": f"Potential exposure {i+1}"
            })
        
        result = db.contacts.insert_many(contacts_data)
        print(f"✓ Added {len(result.inserted_ids)} contacts")
        
        # Sample Alerts
        print("\n--- Adding Sample Alerts ---")
        alerts_data = [
            {
                "patient_id": patient_ids[0],
                "alert_type": "high_risk_contact",
                "severity": "critical",
                "title": "High-Risk Contact Detected",
                "message": "John Smith had prolonged contact with Alice Brown (risk: 0.75)",
                "created_at": datetime.utcnow() - timedelta(hours=2),
                "resolved": False,
                "resolved_at": None,
                "action_taken": None
            },
            {
                "patient_id": patient_ids[1],
                "alert_type": "status_update",
                "severity": "high",
                "title": "Patient Status Update Required",
                "message": "Sarah Johnson needs follow-up assessment",
                "created_at": datetime.utcnow() - timedelta(hours=6),
                "resolved": True,
                "resolved_at": datetime.utcnow() - timedelta(hours=3),
                "action_taken": "Assessment completed, results normal"
            },
            {
                "patient_id": patient_ids[0],
                "alert_type": "medication_reminder",
                "severity": "medium",
                "title": "Medication Compliance Reminder",
                "message": "John Smith medication adherence check due",
                "created_at": datetime.utcnow() - timedelta(hours=12),
                "resolved": False,
                "resolved_at": None,
                "action_taken": None
            },
            {
                "patient_id": patient_ids[2],
                "alert_type": "routine_check",
                "severity": "low",
                "title": "Routine Monitoring Due",
                "message": "Michael Chen routine check scheduled",
                "created_at": datetime.utcnow() - timedelta(hours=24),
                "resolved": False,
                "resolved_at": None,
                "action_taken": None
            }
        ]
        
        result = db.alerts.insert_many(alerts_data)
        print(f"✓ Added {len(result.inserted_ids)} alerts")
        
        # Sample Risk Predictions
        print("\n--- Adding Sample Risk Predictions ---")
        predictions_data = [
            {
                "patient_id": patient_ids[0],
                "prediction_date": datetime.utcnow(),
                "risk_score": 0.82,
                "confidence": 0.91,
                "factors": {
                    "age": 0.15,
                    "medical_history": 0.35,
                    "contacts": 0.22,
                    "compliance": 0.10
                },
                "predicted_by": admin_id,
                "model_version": "1.0.0"
            },
            {
                "patient_id": patient_ids[1],
                "prediction_date": datetime.utcnow(),
                "risk_score": 0.58,
                "confidence": 0.85,
                "factors": {
                    "age": 0.18,
                    "medical_history": 0.22,
                    "contacts": 0.12,
                    "compliance": 0.06
                },
                "predicted_by": admin_id,
                "model_version": "1.0.0"
            },
            {
                "patient_id": patient_ids[2],
                "prediction_date": datetime.utcnow(),
                "risk_score": 0.25,
                "confidence": 0.88,
                "factors": {
                    "age": 0.05,
                    "medical_history": 0.08,
                    "contacts": 0.08,
                    "compliance": 0.04
                },
                "predicted_by": admin_id,
                "model_version": "1.0.0"
            }
        ]
        
        result = db.predictions.insert_many(predictions_data)
        print(f"✓ Added {len(result.inserted_ids)} risk predictions")
        
        # Print summary
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        stats = {
            "patients": db.patients.count_documents({}),
            "contacts": db.contacts.count_documents({}),
            "alerts": db.alerts.count_documents({}),
            "predictions": db.predictions.count_documents({})
        }
        
        for key, count in stats.items():
            print(f"✓ {key.capitalize()}: {count}")
        
        print("\n✓ Sample data population complete!")

if __name__ == "__main__":
    populate_sample_data()
