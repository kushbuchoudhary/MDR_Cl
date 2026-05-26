"""
services/video_analysis_service.py — Complete video processing pipeline.
Handles frame extraction, person detection, face recognition, contact detection, and risk prediction.
OPTIMIZED FOR REAL-TIME DETECTION AND SPEED.
"""

import logging
import os
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np

from app import mongo, socketio
from services.detect_service import detect_persons
from services.face_service import get_embedding
from services.tracking_service import init_tracker, update_tracker
from services.risk_service import predict_risk
from models.patient_model import Patient

logger = logging.getLogger(__name__)


def process_video_file(video_path: str, user_id: str = None, camera_id: str = "cam_01", ward: str = "general_ward") -> Dict:
    """
    OPTIMIZED DETECTION: Find registered MDR patients in video, then track 
    ONLY their contacts with other people.
    """
    
    # Ensure we have an absolute path
    video_path = os.path.abspath(video_path)
    
    start_time = datetime.utcnow()
    results = {
        "status": "processing",
        "registered_patients_found": [],
        "contacts_of_patients": [],
        "total_unique_contacts": 0,
        "high_risk_contacts": 0,
        "person_detections": 0,
        "unique_tracks": 0,
        "frames_processed": 0,
        "video_metadata": {},
        "processing_time_seconds": 0,
    }
    
    try:
        # ════════════════════════════════════════════════════════════════════
        # STEP 1: LOAD REGISTERED PATIENTS
        # ════════════════════════════════════════════════════════════════════
        logger.info("📋 Loading registered patients...")
        registered_patients = Patient.get_all_active()
        
        if not registered_patients:
            logger.warning("⚠️ No registered patients found in database!")
            socketio.emit("detection_event", {
                "timestamp": datetime.utcnow().isoformat(),
                "event": "⚠️ WARNING: No registered patients in database. Cannot identify MDR patients.",
            })
        else:
            logger.info("✓ Loaded %d registered patients", len(registered_patients))
            socketio.emit("detection_event", {
                "timestamp": datetime.utcnow().isoformat(),
                "event": f"✓ Loaded {len(registered_patients)} registered MDR patients",
            })

        # ════════════════════════════════════════════════════════════════════
        # STEP 2: VALIDATE VIDEO FILE
        # ════════════════════════════════════════════════════════════════════
        if not os.path.exists(video_path):
            msg = f"Video file not found: {video_path}"
            logger.error(msg)
            results["status"] = "error"
            results["error"] = msg
            socketio.emit("detection_error", {"error": msg})
            return results

        logger.info("📹 Opening video: %s", os.path.basename(video_path))
        
        cap = cv2.VideoCapture(video_path)
        clip = None
        if not cap.isOpened():
            logger.warning("cv2 failed to open video, trying moviepy")
            try:
                from moviepy.editor import VideoFileClip
                clip = VideoFileClip(video_path)
                fps = clip.fps
                duration = clip.duration
                total_frames = int(fps * duration)
                results["video_metadata"] = {
                    "frames": total_frames,
                    "fps": round(float(fps), 2),
                    "duration_seconds": round(duration, 2),
                }
                logger.info("✓ Video loaded with moviepy: %d frames @ %.1f fps", total_frames, fps)
                socketio.emit("detection_event", {
                    "timestamp": datetime.utcnow().isoformat(),
                    "event": f"✓ Video loaded: {total_frames} frames @ {fps:.1f} fps",
                })
            except Exception as e:
                msg = f"Cannot open video with cv2 or moviepy: {video_path}, error: {e}"
                logger.error(msg)
                results["status"] = "error"
                results["error"] = msg
                socketio.emit("detection_error", {"error": msg})
                return results
        else:
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            results["video_metadata"] = {
                "frames": total_frames,
                "fps": round(float(fps), 2),
                "duration_seconds": round(total_frames / fps, 2) if fps else None,
            }
            
            logger.info("✓ Video: %d frames @ %.1f fps", total_frames, fps)
            socketio.emit("detection_event", {
                "timestamp": datetime.utcnow().isoformat(),
                "event": f"✓ Video loaded: {total_frames} frames @ {fps:.1f} fps",
            })

        if total_frames == 0:
            msg = "Video has no frames or is corrupted"
            logger.error(msg)
            results["status"] = "error"
            results["error"] = msg
            return results

        # ════════════════════════════════════════════════════════════════════
        # STEP 3: INITIALIZE DETECTION
        # ════════════════════════════════════════════════════════════════════
        logger.info("🔧 Initializing YOLOv8 + DeepSORT + FaceNet...")
        socketio.emit("detection_event", {
            "timestamp": datetime.utcnow().isoformat(),
            "event": "🔧 Loading detection models...",
        })

        tracker = init_tracker()
        
        logger.info("✓ Detection models loaded")
        socketio.emit("detection_event", {
            "timestamp": datetime.utcnow().isoformat(),
            "event": "✓ Detection models ready",
        })

        # ════════════════════════════════════════════════════════════════════
        # STEP 4: PROCESS VIDEO FRAMES
        # ════════════════════════════════════════════════════════════════════
        logger.info("▶️ Starting frame-by-frame analysis...")
        socketio.emit("detection_event", {
            "timestamp": datetime.utcnow().isoformat(),
            "event": "▶️ Analyzing video for registered patients...",
        })

        frame_idx = 0
        patient_track_ids = {}
        contact_with_patients = {}
        recorded_contact_keys = set()
        seen_track_ids = set()
        frame_step = max(1, int(round(fps / 4.0)))
        sampled_frames = max(1, (total_frames + frame_step - 1) // frame_step)
        progress_every = max(1, sampled_frames // 20)
        sampled_idx = 0

        for frame_num in range(0, total_frames, frame_step):
            if clip:
                frame = clip.get_frame(frame_num / fps)
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                frame_small = cv2.resize(frame_bgr, (416, 312))
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                if not ret:
                    logger.info("No more frames to read at frame_num %d", frame_num)
                    break
                frame_small = cv2.resize(frame, (416, 312))

            frame_idx = frame_num + 1
            sampled_idx += 1
            logger.info("Processing frame %d", frame_idx)

            # 4A: DETECT PERSONS
            try:
                detections = detect_persons(frame_small)
                results["frames_processed"] += 1
                results["person_detections"] += len(detections)
                logger.info("Frame %d: %d detections", frame_idx, len(detections))
                if not detections:
                    continue
            except Exception as e:
                logger.debug("Detection error: %s", e)
                continue

            # 4B: TRACK PERSONS
            try:
                tracks = update_tracker(tracker, detections, frame_small)
            except Exception as e:
                logger.debug("Tracking error: %s", e)
                continue

            for track in tracks:
                if not track.is_confirmed():
                    continue
                track_id = str(track.track_id)
                if track_id in seen_track_ids:
                    continue
                seen_track_ids.add(track_id)
                results["unique_tracks"] = len(seen_track_ids)
                socketio.emit("detection", {
                    "track_id": track_id,
                    "is_mdr": False,
                    "risk_score": 0.0,
                })

            # 4C: IDENTIFY REGISTERED PATIENTS (Face Recognition)
            for track in tracks:
                if not track.is_confirmed():
                    continue

                track_id = str(track.track_id)
                
                if track_id in patient_track_ids:
                    continue

                try:
                    bbox = track.to_ltrb()
                    x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
                    
                    y1 = max(0, y1)
                    x1 = max(0, x1)
                    y2 = min(frame_small.shape[0], y2)
                    x2 = min(frame_small.shape[1], x2)
                    
                    if y2 <= y1 or x2 <= x1:
                        continue

                    face_roi = frame_small[y1:y2, x1:x2]

                    embeddings = get_embedding(face_roi)
                    if not embeddings:
                        continue

                    embedding = embeddings[0]

                    # Log distances to help debug
                    _log_face_distances(embedding, registered_patients)

                    matched_patient = _match_face_to_patient(embedding, registered_patients)
                    
                    if matched_patient:
                        patient_track_ids[track_id] = matched_patient
                        logger.info("🎯 REGISTERED PATIENT FOUND: %s (Track ID: %s)", 
                                  matched_patient.name, track_id)
                        
                        socketio.emit("detection_event", {
                            "timestamp": datetime.utcnow().isoformat(),
                            "event": f"🎯 REGISTERED PATIENT DETECTED: {matched_patient.name}",
                        })
                        
                        socketio.emit("detection", {
                            "track_id": track_id,
                            "is_mdr": True,
                            "risk_score": 0.95,
                        })

                        if matched_patient.id not in [p['id'] for p in results["registered_patients_found"]]:
                            results["registered_patients_found"].append({
                                "id": matched_patient.id,
                                "name": matched_patient.name,
                                "patient_id": matched_patient.patient_id,
                                "track_id": track_id,
                                "frame_detected": frame_idx,
                            })

                except Exception as e:
                    logger.debug("Face recognition error: %s", e)
                    continue

            # 4D: DETECT CONTACTS OF REGISTERED PATIENTS ONLY
            for patient_track_id, patient_obj in patient_track_ids.items():
                patient_track = None
                for t in tracks:
                    if str(t.track_id) == patient_track_id:
                        patient_track = t
                        break
                
                if not patient_track or not patient_track.is_confirmed():
                    continue

                for other_track in tracks:
                    if not other_track.is_confirmed():
                        continue
                    
                    other_id = str(other_track.track_id)
                    
                    if other_id == patient_track_id:
                        continue
                    
                    p_bbox = patient_track.to_ltrb()
                    o_bbox = other_track.to_ltrb()
                    
                    p_cx = (p_bbox[0] + p_bbox[2]) / 2
                    p_cy = (p_bbox[1] + p_bbox[3]) / 2
                    o_cx = (o_bbox[0] + o_bbox[2]) / 2
                    o_cy = (o_bbox[1] + o_bbox[3]) / 2
                    
                    pixel_dist = ((p_cx - o_cx)**2 + (p_cy - o_cy)**2)**0.5
                    normalized_dist = pixel_dist / 416
                    
                    distance_meters = _calculate_distance(
                        patient_track.to_ltrb(),
                        other_track.to_ltrb(),
                        frame_small.shape,
                    )
                    from services.threshold_service import get_effective_thresholds
                    thresholds = get_effective_thresholds(ward=ward, patient_id=str(patient_obj.patient_id or patient_obj.id))
                    max_distance = float(thresholds.get("distance_meters", 2.0))
                    min_duration = float(thresholds.get("duration_seconds", 30))

                    if distance_meters <= max_distance:
                        contact_key = (patient_track_id, other_id)
                        
                        if contact_key not in contact_with_patients:
                            contact_with_patients[contact_key] = 1
                        else:
                            contact_with_patients[contact_key] += 1
                        
                        duration_frames = contact_with_patients[contact_key] * frame_step
                        duration_seconds = duration_frames / fps
                        
                        if duration_frames % 80 == 0:
                            logger.info(
                                "👥 Proximity: Patient %s (Track %s) ↔ Person (Track %s) for %.1fs",
                                patient_obj.name, patient_track_id, other_id, duration_seconds
                            )
                            label = (
                                "Contact recorded"
                                if duration_seconds >= min_duration
                                else f"Proximity (need {min_duration:.0f}s to record)"
                            )
                            socketio.emit("detection_event", {
                                "timestamp": datetime.utcnow().isoformat(),
                                "event": (
                                    f"👥 {label}: {patient_obj.name} ↔ Person {other_id} "
                                    f"({duration_seconds:.1f}s)"
                                ),
                            })
                        
                        if duration_seconds >= min_duration and contact_key not in recorded_contact_keys:
                            recorded_contact_keys.add(contact_key)
                            risk_features = {
                                "contact_duration_seconds": float(duration_seconds),
                                "distance_meters": float(distance_meters),
                                "mask_status": 0,
                                "zone_multiplier": 1.5,
                                "mdr_patient_present": 1,
                                "repeated_contact_count": int(contact_with_patients[contact_key]),
                                "same_room_duration": float(duration_seconds),
                                "ventilation_score": 0.5,
                            }
                            risk_pred = predict_risk(risk_features)
                            risk_score = float(risk_pred.get("risk_score", 0.0))
                            risk_level = risk_pred.get("risk_level", "Unknown")
                            shap_reasons = risk_pred.get("shap_reasons", [])
                            if risk_score >= float(thresholds.get("high_risk_score", 0.61)):
                                results["high_risk_contacts"] += 1
                            
                            contact_doc = {
                                "timestamp": datetime.utcnow(),
                                "mdr_patient_id": patient_obj.id,
                                "mdr_patient_name": patient_obj.name,
                                "person_a_id": str(patient_obj.patient_id or patient_obj.id),
                                "person_a_name": patient_obj.name,
                                "person_b_id": other_id,
                                "person_b_name": f"Track {other_id}",
                                "person_b_is_mdr": False,
                                "other_person_track_id": other_id,
                                "duration_seconds": round(float(duration_seconds), 2),
                                "contact_duration_seconds": duration_seconds,
                                "distance_meters": round(float(distance_meters), 2),
                                "distance_normalized": normalized_dist,
                                "mask_status": 0,
                                "zone_multiplier": float(risk_features.get("zone_multiplier", 1.5)),
                                "mdr_patient_present": 1,
                                "repeated_contact_count": int(contact_with_patients[contact_key]),
                                "same_room_duration": float(duration_seconds),
                                "ventilation_score": 0.5,
                                "risk_score": round(risk_score, 4),
                                "risk_level": risk_level,
                                "shap_reasons": shap_reasons,
                                "zone": ward or "general_ward",
                                "camera_id": camera_id or "video_upload",
                                "video_source": os.path.basename(video_path),
                            }
                            
                            try:
                                mongo.db.contacts.insert_one(contact_doc)
                                results["contacts_of_patients"].append(contact_doc)

                                msg = (
                                    f"{contact_doc['risk_level'].upper()} contact: {patient_obj.name} "
                                    f"with Person {other_id} ({duration_seconds:.1f}s)"
                                )
                                logger.warning("⚠️ %s", msg)
                                socketio.emit("detection_event", {
                                    "timestamp": datetime.utcnow().isoformat(),
                                    "event": f"✅ Recorded — {msg}",
                                })
                                if risk_score >= float(thresholds.get("high_risk_score", 0.61)):
                                    from services.alert_service import trigger_alert
                                    trigger_alert(
                                        alert_type="high_risk",
                                        entity_key=f"video_{contact_key}",
                                        message=msg,
                                        risk_score=risk_score,
                                        socketio=socketio,
                                    )
                                    socketio.emit("new_alert", {
                                        "message": msg,
                                        "risk_score": risk_score,
                                        "risk_level": risk_level,
                                    })
                            except Exception as e:
                                logger.error("Contact insert error: %s", e)

            # 4E: PROGRESS UPDATE
            if sampled_idx % progress_every == 0 or sampled_idx == sampled_frames:
                progress = (sampled_idx / sampled_frames) * 100 if sampled_frames else 0
                logger.info("📊 Progress: %.1f%% | Patients found: %d | Contacts: %d",
                           progress, len(results["registered_patients_found"]), 
                           len(results["contacts_of_patients"]))
                socketio.emit("detection_progress", {
                    "progress": progress,
                    "persons_detected": results["person_detections"],
                    "unique_tracks": results["unique_tracks"],
                    "patients_detected": len(results["registered_patients_found"]),
                    "contacts": len(results["contacts_of_patients"]),
                })

        # ════════════════════════════════════════════════════════════════════
        # STEP 5: FINALIZE RESULTS
        # ════════════════════════════════════════════════════════════════════
        if cap:
            cap.release()
        if clip:
            clip.close()

        end_time = datetime.utcnow()
        results["processing_time_seconds"] = (end_time - start_time).total_seconds()
        results["status"] = "complete"
        results["total_unique_contacts"] = len(contact_with_patients)
        results["unique_tracks"] = len(seen_track_ids)

        from services.threshold_service import get_effective_thresholds
        final_thresholds = get_effective_thresholds(ward=ward)
        min_duration_final = float(final_thresholds.get("duration_seconds", 30))

        logger.info(
            "✅ DETECTION COMPLETE: %d patients found | %d recorded contacts | %.1fs",
            len(results["registered_patients_found"]),
            len(results["contacts_of_patients"]),
            results["processing_time_seconds"]
        )

        socketio.emit("detection_complete", {
            "timestamp": datetime.utcnow().isoformat(),
            "results": {
                "patients_detected": len(results["registered_patients_found"]),
                "patients_names": [p["name"] for p in results["registered_patients_found"]],
                "contacts_found": len(results["contacts_of_patients"]),
                "proximity_pairs": len(contact_with_patients),
                "min_duration_seconds": min_duration_final,
                "person_detections": results["person_detections"],
                "unique_tracks": results["unique_tracks"],
                "processing_time": results["processing_time_seconds"],
            }
        })

        return results

    except Exception as e:
        logger.error("❌ FATAL ERROR: %s", e, exc_info=True)
        results["status"] = "error"
        results["error"] = str(e)
        socketio.emit("detection_error", {"error": f"Processing failed: {str(e)}"})
        return results


def _log_face_distances(embedding: np.ndarray, patients: List) -> None:
    """Log face distances for debugging — helps tune the threshold."""
    try:
        for patient in patients:
            for stored_embedding in (patient.embeddings or []):
                distance = np.linalg.norm(np.array(embedding) - np.array(stored_embedding))
                logger.info("📏 Face distance to '%s': %.4f (threshold: 1.3)", 
                           patient.name, distance)
    except Exception:
        pass


def _match_face_to_patient(embedding: np.ndarray, patients: List) -> Optional['Patient']:
    """
    Match a face embedding to a registered patient using Euclidean distance.
    Threshold = 1.3 (raised from 0.6 — real measured distance was 1.2069).
    """
    try:
        if embedding is None or len(patients) == 0:
            return None

        best_match = None
        best_distance = 1.3  # ← KEY FIX: was 0.6, real distance measured at 1.2069

        for patient in patients:
            for stored_embedding in (patient.embeddings or []):
                distance = np.linalg.norm(np.array(embedding) - np.array(stored_embedding))
                if distance < best_distance:
                    best_distance = distance
                    best_match = patient

        return best_match
    except Exception as exc:
        logger.debug("match_face_to_patient error: %s", exc)
        return None


def _calculate_distance(ltrb1: tuple, ltrb2: tuple, frame_shape: tuple) -> float:
    """Calculate distance between two bounding boxes in frame-space."""
    try:
        x1_c = (ltrb1[0] + ltrb1[2]) / 2
        y1_c = (ltrb1[1] + ltrb1[3]) / 2
        x2_c = (ltrb2[0] + ltrb2[2]) / 2
        y2_c = (ltrb2[1] + ltrb2[3]) / 2

        pixel_distance = np.sqrt((x1_c - x2_c)**2 + (y1_c - y2_c)**2)
        frame_width = frame_shape[1]
        distance_meters = (pixel_distance / frame_width) * 2.0

        return distance_meters
    except Exception as exc:
        logger.debug("calculate_distance error: %s", exc)
        return 5.0
