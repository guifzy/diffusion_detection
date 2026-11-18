"""Conservative ROI validation and global tracking; not biometric identification."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

POLICY_VERSION = 'validated_regions_v3_candidate'
DEFAULTS = {
    'min_landmarks': 468,
    'min_eye_width_ratio': .18,
    'max_eye_width_ratio': .8,
    'min_mouth_eye_ratio': .15,
    'max_mouth_eye_ratio': 1.6,
    'duplicate_iou': .35,
    'duplicate_containment': .8,
    'max_gap_s': 1.,
    'max_scale_ratio': 2.,
    'max_center_distance': .75,
    'min_appearance_similarity': .3,
    'detector_min_confidence': .8,
    'detector_min_windows': 2,
    'mesh_detector_iou': .15,
}


def policy_fingerprint():
    payload = {'version': POLICY_VERSION, 'parameters': DEFAULTS,
               'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def area(box):
    return float(np.prod(np.maximum(np.asarray(box[2:]) - box[:2], 0)))


def overlap(left, right):
    intersection = float(np.prod(np.maximum(np.minimum(left[2:], right[2:]) - np.maximum(left[:2], right[:2]), 0)))
    a, b = area(left), area(right)
    return intersection / max(a + b - intersection, 1e-12), intersection / max(min(a, b), 1e-12)


def validation_reason(candidate, policy=None):
    p = policy or DEFAULTS
    points = candidate.get('points', candidate.get('landmarks', []))
    box = np.asarray(candidate.get('bbox', []), float)
    if box.shape != (4,) or not np.isfinite(box).all() or area(box) <= 0:
        return 'invalid_bbox'
    if len(points) < p['min_landmarks']:
        return detector_validation_reason(candidate, p)
    coordinates = {point['point_id']: np.array([point['px'], point['py']], float) for point in points}
    if len(coordinates) < p['min_landmarks']:
        return 'duplicate_mesh_anchors'
    if not {33, 263, 13, 14}.issubset(coordinates):
        return 'missing_anatomical_anchors'
    xy = np.array(list(coordinates.values()))
    if not np.isfinite(xy).all():
        return 'nonfinite_mesh'
    eye_a, eye_b = coordinates[33], coordinates[263]
    eyes = (eye_a + eye_b) / 2
    eye_distance = np.linalg.norm(eye_b - eye_a)
    if not p['min_eye_width_ratio'] <= eye_distance / max(box[2] - box[0], 1) <= p['max_eye_width_ratio']:
        return 'degenerate_eye_geometry'
    mouth = (coordinates[13] + coordinates[14]) / 2
    eye_axis = (eye_b - eye_a) / max(eye_distance, 1e-12)
    vertical = np.array([-eye_axis[1], eye_axis[0]])
    # Magnitude allows head roll; geometry is only a plausibility filter.
    separation = abs(np.dot(mouth - eyes, vertical)) / max(eye_distance, 1e-12)
    if not p['min_mouth_eye_ratio'] <= separation <= p['max_mouth_eye_ratio']:
        return 'degenerate_mouth_geometry'
    detector_box = candidate.get('detector_bbox')
    if detector_box is not None and overlap(box, np.asarray(detector_box, float))[0] < p['mesh_detector_iou']:
        return 'mesh_detector_disagreement'
    return None


def detector_validation_reason(candidate, policy):
    points = candidate.get('detector_keypoints', [])
    if len(points) != 6:
        return 'unconfirmed_mesh'
    confidence = candidate.get('confidence')
    if confidence is None or not np.isfinite(confidence) or confidence < policy['detector_min_confidence']:
        return 'weak_detector_evidence'
    if len(set(candidate.get('detection_windows', []))) < policy['detector_min_windows']:
        return 'uncorroborated_detector'
    box = np.asarray(candidate['bbox'], float)
    xy = np.asarray(points, float)
    if xy.shape != (6, 2) or not np.isfinite(xy).all():
        return 'invalid_detector_keypoints'
    normalized = (xy - box[:2]) / (box[2:] - box[:2])
    if (normalized < -.25).any() or (normalized > 1.25).any():
        return 'detector_keypoints_outside_box'
    # Eyes may project onto one another in profile; nose/mouth must still separate.
    eyes = normalized[:2].mean(axis=0)
    nose, mouth = normalized[2], normalized[3]
    if not .08 <= np.linalg.norm(mouth-eyes) <= 1.:
        return 'degenerate_detector_geometry'
    if not .02 <= np.linalg.norm(mouth-nose) <= .65:
        return 'degenerate_detector_geometry'
    if np.ptp(normalized, axis=0).max() < .25:
        return 'degenerate_detector_geometry'
    return None


def validated_candidates(candidates, max_faces=10, policy=None):
    p = policy or DEFAULTS
    valid, rejected = [], []
    for candidate in candidates:
        reason = validation_reason(candidate, p)
        if reason:
            rejected.append({'bbox': candidate['bbox'], 'reason': reason, 'source': candidate.get('source')})
        else:
            valid.append(candidate)
    meshes = [c for c in valid if len(c.get('points', c.get('landmarks', []))) >= p['min_landmarks']]
    confirmed = []
    for candidate in valid:
        is_mesh = len(candidate.get('points', candidate.get('landmarks', []))) >= p['min_landmarks']
        covered = not is_mesh and any(
            overlap(candidate['bbox'], mesh['bbox'])[1] >= p['duplicate_containment']
            and area(mesh['bbox']) >= .4 * area(candidate['bbox']) for mesh in meshes)
        if covered:
            rejected.append({'bbox': candidate['bbox'], 'reason': 'detector_covered_by_mesh', 'source': candidate.get('source')})
        else:
            confirmed.append(candidate)
    # Larger confirmed faces take precedence over nested eye/ear detections.
    kept = []
    for candidate in sorted(confirmed, key=lambda c: (-area(c['bbox']), -(c.get('confidence') or 0))):
        if any(iou >= p['duplicate_iou'] or contained >= p['duplicate_containment']
               for iou, contained in (overlap(candidate['bbox'], old['bbox']) for old in kept)):
            rejected.append({'bbox': candidate['bbox'], 'reason': 'duplicate_or_nested', 'source': candidate.get('source')})
        elif len(kept) < max_faces:
            kept.append(candidate)
        else:
            rejected.append({'bbox': candidate['bbox'], 'reason': 'max_faces', 'source': candidate.get('source')})
    return sorted(kept, key=lambda c: tuple(c['bbox'])), rejected


def appearance(frame, box):
    x1, y1, x2, y2 = np.asarray(box, int)
    h, w = frame.shape[:2]
    crop = frame[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    histogram = cv2.calcHist([hsv], [0,1], None, [12,8], [0,180,0,256]).ravel()
    return histogram / max(float(np.linalg.norm(histogram)), 1e-12)


class RegionTracker:
    def __init__(self, policy=None):
        self.policy = dict(policy or DEFAULTS)
        self.active = {}
        self.next_id = 1
        self.last_timestamp = None

    def assign(self, candidates, timestamp_s, frame=None):
        if not np.isfinite(timestamp_s) or (self.last_timestamp is not None and timestamp_s <= self.last_timestamp):
            raise ValueError('Tracking requires finite strictly increasing timestamps')
        self.last_timestamp = timestamp_s
        p = self.policy
        self.active = {key: value for key, value in self.active.items() if timestamp_s - value['time'] <= p['max_gap_s']}
        keys = sorted(self.active)
        histograms = [appearance(frame, c['bbox']) if frame is not None else None for c in candidates]
        costs = np.full((len(keys), len(candidates)), 1e6)
        for i, key in enumerate(keys):
            old = self.active[key]
            a = np.asarray(old['bbox'], float)
            for j, candidate in enumerate(candidates):
                b = np.asarray(candidate['bbox'], float)
                scale = np.sqrt(area(b) / max(area(a), 1e-12))
                distance = np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2) / max(min(np.sqrt(area(a)), np.sqrt(area(b))), 1)
                iou, _ = overlap(a, b)
                if not 1/p['max_scale_ratio'] <= scale <= p['max_scale_ratio'] or distance > p['max_center_distance']:
                    continue
                similarity = float(np.dot(old['appearance'], histograms[j])) if old['appearance'] is not None and histograms[j] is not None else 1.
                if similarity < p['min_appearance_similarity']:
                    continue
                costs[i,j] = (1-iou) + distance + .5*(1-similarity)
        assigned = {}
        if costs.size:
            rows, columns = linear_sum_assignment(costs)
            assigned = {int(j): keys[int(i)] for i,j in zip(rows,columns) if costs[i,j] < 1e6}
        ids = []
        for j, candidate in enumerate(candidates):
            key = assigned.get(j)
            if key is None:
                key = self.next_id
                self.next_id += 1
            self.active[key] = {'bbox': candidate['bbox'], 'time': timestamp_s, 'appearance': histograms[j]}
            ids.append(key)
        return ids
