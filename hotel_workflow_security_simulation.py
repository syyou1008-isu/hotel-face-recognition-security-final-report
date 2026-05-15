from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple
import uuid

DEFAULT_IMAGE_DIR = Path("images")
DEFAULT_IMAGE_NAMES = {
    "alice_enroll": "alice_enroll",
    "alice_presented": "alice_checkin",
    "bob_presented": "bob_checkin",
}
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ============================================================
# Data model
# ============================================================


@dataclass
class Guest:
    guest_id: str
    name: str
    enrolled_face_id: str


@dataclass
class Reservation:
    reservation_id: str
    guest_id: str
    assigned_room: str
    active: bool = True


@dataclass
class VerificationToken:
    token_id: str
    guest_id: str
    reservation_id: str
    assigned_room: str
    issued_at: datetime
    expires_at: datetime
    used: bool = False


@dataclass
class Credential:
    credential_id: str
    guest_id: str
    reservation_id: str
    room: str
    issued_from_token_id: str
    issued_at: datetime
    expires_at: datetime
    active: bool = True


@dataclass
class WorkflowResult:
    stage: str
    success: bool
    message: str
    token_id: Optional[str] = None
    credential_id: Optional[str] = None
    access_granted: bool = False


@dataclass
class ImageVerificationResult:
    enrolled_image: str
    presented_image: str
    success: bool
    distance: Optional[float]
    threshold: float
    message: str
    backend: str = "none"


@dataclass
class AttackReport:
    attack: str
    violated_property: str
    secure_result: WorkflowResult
    vulnerable_result: WorkflowResult
    consequence: str


# ============================================================
# Shared base system
# ============================================================


class BaseHotelSystem:
    """
    Shared in-memory hotel workflow model.

    In the default text-only experiment, face recognition is intentionally
    abstracted as simple identity comparison:

        presented_face_id == enrolled_face_id

    The image experiment uses the same workflow with image file paths replacing
    these identifiers and ImageVerificationMixin performing real image matching.
    The important question is what the system does with a successful
    verification result after the match.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.guests: Dict[str, Guest] = {}
        self.reservations: Dict[str, Reservation] = {}
        self.tokens: Dict[str, VerificationToken] = {}
        self.credentials: Dict[str, Credential] = {}

    # -------------------------------
    # 1. Enroll / Link
    # -------------------------------

    def enroll_guest(self, guest_id: str, name: str, enrolled_face_id: str) -> None:
        self.guests[guest_id] = Guest(
            guest_id=guest_id,
            name=name,
            enrolled_face_id=enrolled_face_id,
        )

    def link_reservation(self, reservation_id: str, guest_id: str, assigned_room: str) -> None:
        if guest_id not in self.guests:
            raise ValueError(f"Cannot link reservation. Unknown guest: {guest_id}")

        self.reservations[reservation_id] = Reservation(
            reservation_id=reservation_id,
            guest_id=guest_id,
            assigned_room=assigned_room,
        )

    # -------------------------------
    # Face matching abstraction
    # -------------------------------

    def face_matches(self, enrolled_face_id: str, presented_face_id: str) -> bool:
        return enrolled_face_id == presented_face_id

    def presented_face_for_guest(self, guest_id: str) -> str:
        presented_faces = getattr(self, "presented_faces", None)
        if presented_faces and guest_id in presented_faces:
            return presented_faces[guest_id]
        return self.guests[guest_id].enrolled_face_id

    # -------------------------------
    # Helper methods
    # -------------------------------

    def now(self) -> datetime:
        return datetime.now(timezone.utc)

    def expire_token(self, token_id: str) -> None:
        token = self.tokens[token_id]
        token.expires_at = self.now() - timedelta(seconds=1)

    def expire_credential(self, credential_id: str) -> None:
        credential = self.credentials[credential_id]
        credential.expires_at = self.now() - timedelta(seconds=1)
        credential.active = False

    def revoke_credential(self, credential_id: str) -> None:
        self.credentials[credential_id].active = False

    def cancel_reservation(self, reservation_id: str) -> None:
        self.reservations[reservation_id].active = False

    def change_room(self, reservation_id: str, new_room: str) -> None:
        self.reservations[reservation_id].assigned_room = new_room

    def room_floor(self, room: str) -> str:
        return room[0]


# ============================================================
# Secure implementation
# ============================================================


class SecureHotelSystem(BaseHotelSystem):
    """
    Secure workflow implementation.

    Security-critical design:
    - Verification tokens are bound to guest_id + reservation_id + assigned_room.
    - Tokens are one-time use and expire.
    - Credentials are issued only for the room assigned to the verified reservation.
    - Access checks the credential room, reservation status, and expiration.
    """

    def __init__(self) -> None:
        super().__init__(name="secure")

    # -------------------------------
    # 2. Verification
    # -------------------------------

    def verify(self, reservation_id: str, presented_face_id: str) -> WorkflowResult:
        reservation = self.reservations.get(reservation_id)
        if reservation is None:
            return WorkflowResult("verification", False, "Reservation not found.")
        if not reservation.active:
            return WorkflowResult("verification", False, "Reservation is not active.")

        guest = self.guests[reservation.guest_id]
        if not self.face_matches(guest.enrolled_face_id, presented_face_id):
            return WorkflowResult("verification", False, "Face verification failed.")

        # SECURITY CRITICAL:
        # The token records exactly which guest, reservation, and room were
        # verified. Later stages must not reinterpret this token for another
        # reservation or another room.
        token = VerificationToken(
            token_id=str(uuid.uuid4()),
            guest_id=guest.guest_id,
            reservation_id=reservation.reservation_id,
            assigned_room=reservation.assigned_room,
            issued_at=self.now(),
            expires_at=self.now() + timedelta(minutes=5),
        )
        self.tokens[token.token_id] = token

        return WorkflowResult(
            stage="verification",
            success=True,
            message="Face verified and token issued.",
            token_id=token.token_id,
        )

    # -------------------------------
    # 3. Authorization / Issuance
    # -------------------------------

    def authorize_and_issue(
        self,
        token_id: str,
        requested_reservation_id: str,
        requested_room: str,
    ) -> WorkflowResult:
        token = self.tokens.get(token_id)
        if token is None:
            return WorkflowResult("authorization", False, "Token not found.")

        # SECURITY CRITICAL: replay resistance.
        # A verification token can be consumed only once.
        if token.used:
            return WorkflowResult("authorization", False, "Replay blocked: token already used.")

        # SECURITY CRITICAL: expired tokens cannot create new credentials.
        if self.now() > token.expires_at:
            return WorkflowResult("authorization", False, "Replay blocked: token expired.")

        reservation = self.reservations.get(requested_reservation_id)
        if reservation is None:
            return WorkflowResult("authorization", False, "Requested reservation not found.")
        if not reservation.active:
            return WorkflowResult("authorization", False, "Requested reservation is not active.")

        # SECURITY CRITICAL: reservation binding.
        # A token for Alice's reservation cannot be used for Bob's reservation.
        if token.reservation_id != requested_reservation_id:
            return WorkflowResult("authorization", False, "Reservation binding violation blocked.")

        # SECURITY CRITICAL: token binding.
        # The user in the token must match the user who owns the reservation.
        if token.guest_id != reservation.guest_id:
            return WorkflowResult("authorization", False, "Token binding violation blocked.")

        # SECURITY CRITICAL: credential binding.
        # The issued credential must match the room assigned by the reservation.
        if requested_room != reservation.assigned_room:
            return WorkflowResult("authorization", False, "Wrong room assignment blocked.")

        credential = Credential(
            credential_id=str(uuid.uuid4()),
            guest_id=token.guest_id,
            reservation_id=reservation.reservation_id,
            room=reservation.assigned_room,
            issued_from_token_id=token.token_id,
            issued_at=self.now(),
            expires_at=self.now() + timedelta(hours=24),
        )
        self.credentials[credential.credential_id] = credential

        # SECURITY CRITICAL:
        # Mark the token as used after credential issuance.
        token.used = True

        return WorkflowResult(
            stage="authorization",
            success=True,
            message="Credential issued.",
            credential_id=credential.credential_id,
        )

    # -------------------------------
    # 4. Access
    # -------------------------------

    def access(self, credential_id: str, requested_room: str) -> WorkflowResult:
        credential = self.credentials.get(credential_id)
        if credential is None:
            return WorkflowResult("access", False, "Credential not found.")

        # SECURITY CRITICAL: expired or revoked credentials must not open doors.
        if not credential.active or self.now() > credential.expires_at:
            return WorkflowResult("access", False, "Access denied: credential expired or revoked.")

        reservation = self.reservations.get(credential.reservation_id)
        if reservation is None or not reservation.active:
            return WorkflowResult("access", False, "Access denied: reservation is not active.")

        # SECURITY CRITICAL: credential binding.
        # A credential for room 101 must not open room 202.
        if credential.room != requested_room:
            return WorkflowResult("access", False, "Access denied: wrong room.")

        return WorkflowResult(
            stage="access",
            success=True,
            message="Access granted.",
            credential_id=credential_id,
            access_granted=True,
        )

    def access_elevator(self, credential_id: str, requested_floor: str) -> WorkflowResult:
        credential = self.credentials.get(credential_id)
        if credential is None:
            return WorkflowResult("access", False, "Credential not found.")

        if not credential.active or self.now() > credential.expires_at:
            return WorkflowResult("access", False, "Elevator denied: credential expired or revoked.")

        reservation = self.reservations.get(credential.reservation_id)
        if reservation is None or not reservation.active:
            return WorkflowResult("access", False, "Elevator denied: reservation is not active.")

        if self.room_floor(credential.room) != requested_floor:
            return WorkflowResult("access", False, "Elevator denied: wrong floor.")

        return WorkflowResult(
            stage="access",
            success=True,
            message="Elevator access granted.",
            credential_id=credential_id,
            access_granted=True,
        )


# ============================================================
# Vulnerable implementation
# ============================================================


class VulnerableHotelSystem(BaseHotelSystem):
    """
    Deliberately vulnerable workflow implementation.
    This class intentionally omits binding checks so that attacks can be demonstrated. 
    """

    def __init__(self) -> None:
        super().__init__(name="vulnerable")

    def verify(self, reservation_id: str, presented_face_id: str) -> WorkflowResult:
        reservation = self.reservations.get(reservation_id)
        if reservation is None:
            return WorkflowResult("verification", False, "Reservation not found.")

        guest = self.guests[reservation.guest_id]
        if not self.face_matches(guest.enrolled_face_id, presented_face_id):
            return WorkflowResult("verification", False, "Face verification failed.")

        # VULNERABILITY:
        # The token exists, but later stages will not strictly enforce what it
        # is bound to. This makes the verification result transferable.
        token = VerificationToken(
            token_id=str(uuid.uuid4()),
            guest_id=guest.guest_id,
            reservation_id=reservation.reservation_id,
            assigned_room=reservation.assigned_room,
            issued_at=self.now(),
            expires_at=self.now() + timedelta(minutes=5),
        )
        self.tokens[token.token_id] = token

        return WorkflowResult(
            stage="verification",
            success=True,
            message="Face verified and weak token issued.",
            token_id=token.token_id,
        )

    def authorize_and_issue(
        self,
        token_id: str,
        requested_reservation_id: str,
        requested_room: str,
    ) -> WorkflowResult:
        token = self.tokens.get(token_id)
        if token is None:
            return WorkflowResult("authorization", False, "Token not found.")

        # VULNERABILITY:
        # No token.used check, so the same token can be replayed.

        # VULNERABILITY:
        # No expiration check, so old tokens can still issue credentials.

        reservation = self.reservations.get(requested_reservation_id)
        if reservation is None:
            return WorkflowResult("authorization", False, "Requested reservation not found.")

        # VULNERABILITY:
        # The system does not check that token.reservation_id equals
        # requested_reservation_id.
        #
        # VULNERABILITY:
        # The system does not check that token.guest_id owns the requested
        # reservation.
        #
        # VULNERABILITY:
        # The system trusts requested_room instead of the PMS assigned room.
        credential = Credential(
            credential_id=str(uuid.uuid4()),
            guest_id=token.guest_id,
            reservation_id=requested_reservation_id,
            room=requested_room,
            issued_from_token_id=token.token_id,
            issued_at=self.now(),
            expires_at=self.now() + timedelta(hours=24),
        )
        self.credentials[credential.credential_id] = credential

        return WorkflowResult(
            stage="authorization",
            success=True,
            message="Credential issued without binding checks.",
            credential_id=credential.credential_id,
        )

    def access(self, credential_id: str, requested_room: str) -> WorkflowResult:
        credential = self.credentials.get(credential_id)
        if credential is None:
            return WorkflowResult("access", False, "Credential not found.")

        # VULNERABILITY:
        # The system does not check credential expiration, revocation,
        # reservation status, or whether the credential room equals the room
        # being requested.
        return WorkflowResult(
            stage="access",
            success=True,
            message="Access granted without room/status checks.",
            credential_id=credential_id,
            access_granted=True,
        )

    def access_elevator(self, credential_id: str, requested_floor: str) -> WorkflowResult:
        credential = self.credentials.get(credential_id)
        if credential is None:
            return WorkflowResult("access", False, "Credential not found.")

        return WorkflowResult(
            stage="access",
            success=True,
            message="Elevator access granted without floor/status checks.",
            credential_id=credential_id,
            access_granted=True,
        )


# ============================================================
# Image-based AI face verification
# ============================================================


def _largest_face_box(cv2_module, gray_image) -> Optional[Tuple[int, int, int, int]]:
    cascade_path = (
        Path(cv2_module.data.haarcascades) / "haarcascade_frontalface_default.xml"
    )
    cascade = cv2_module.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        return None

    faces = cascade.detectMultiScale(
        gray_image,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(48, 48),
    )
    if len(faces) == 0:
        return None
    return max(faces, key=lambda box: box[2] * box[3])


def _normalized_face_patch(cv2_module, image_path: Path):
    image = cv2_module.imread(str(image_path))
    if image is None:
        return None, f"Image could not be loaded: {image_path}"

    gray = cv2_module.cvtColor(image, cv2_module.COLOR_BGR2GRAY)
    face_box = _largest_face_box(cv2_module, gray)
    if face_box is None:
        return None, f"No face detected in image: {image_path}"

    x, y, width, height = face_box
    face = gray[y : y + height, x : x + width]
    face = cv2_module.resize(face, (160, 160))
    face = cv2_module.equalizeHist(face)
    return face, None


def _opencv_face_distance(enrolled_path: Path, presented_path: Path) -> ImageVerificationResult:
    """
    Local AI/vision fallback for environments where dlib-based face_recognition
    cannot be installed. OpenCV's Haar cascade is a trained face detector; ORB
    and histogram features provide a lightweight identity-similarity score.
    """

    try:
        import cv2  # type: ignore
    except ImportError:
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=0.6,
            backend="missing",
            message=(
                "Image verification requires either 'face_recognition' or "
                "'opencv-python'. Install with: python -m pip install opencv-python"
            ),
        )

    enrolled_face, enrolled_error = _normalized_face_patch(cv2, enrolled_path)
    if enrolled_error:
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=0.6,
            backend="opencv-haar-orb",
            message=enrolled_error,
        )

    presented_face, presented_error = _normalized_face_patch(cv2, presented_path)
    if presented_error:
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=0.6,
            backend="opencv-haar-orb",
            message=presented_error,
        )

    histogram_a = cv2.calcHist([enrolled_face], [0], None, [64], [0, 256])
    histogram_b = cv2.calcHist([presented_face], [0], None, [64], [0, 256])
    cv2.normalize(histogram_a, histogram_a)
    cv2.normalize(histogram_b, histogram_b)
    histogram_correlation = cv2.compareHist(
        histogram_a,
        histogram_b,
        cv2.HISTCMP_CORREL,
    )
    histogram_distance = max(0.0, min(1.0, (1.0 - histogram_correlation) / 2.0))

    orb = cv2.ORB_create(nfeatures=500)
    _, descriptors_a = orb.detectAndCompute(enrolled_face, None)
    _, descriptors_b = orb.detectAndCompute(presented_face, None)

    if descriptors_a is None or descriptors_b is None:
        distance = histogram_distance
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(descriptors_a, descriptors_b)
        if not matches:
            distance = histogram_distance
        else:
            best_matches = sorted(matches, key=lambda match: match.distance)[:25]
            orb_distance = sum(match.distance for match in best_matches) / (
                len(best_matches) * 100.0
            )
            orb_distance = max(0.0, min(1.0, orb_distance))
            distance = (0.65 * orb_distance) + (0.35 * histogram_distance)

    return ImageVerificationResult(
        enrolled_image=str(enrolled_path),
        presented_image=str(presented_path),
        success=False,
        distance=float(distance),
        threshold=0.6,
        backend="opencv-haar-orb",
        message="OpenCV AI face verification score computed.",
    )


def _load_resized_rgb_image_array(image_path: Path):
    import numpy as np
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    return np.array(image)


def _face_encodings_from_augmented_image(image_path: Path) -> List[object]:
    import numpy as np
    import face_recognition  # type: ignore
    from PIL import Image, ImageEnhance

    base_image = Image.fromarray(_load_resized_rgb_image_array(image_path))
    variants = [
        base_image,
        ImageEnhance.Brightness(base_image).enhance(0.96),
        ImageEnhance.Brightness(base_image).enhance(1.04),
        ImageEnhance.Contrast(base_image).enhance(0.96),
        ImageEnhance.Contrast(base_image).enhance(1.04),
    ]

    encodings = []
    for variant in variants:
        detected = face_recognition.face_encodings(np.array(variant))
        if len(detected) == 1:
            encodings.append(detected[0])
    return encodings


class MLFaceMatchModel:
    """
    Supervised ML face-matching component.

    The pretrained face_recognition model extracts 128-dimensional face
    embeddings. This class trains a logistic-regression classifier on embedding
    differences so the final same-person decision is made by an explicit ML
    model rather than a raw hard-coded equality check.
    """

    def __init__(self) -> None:
        self.classifier = None
        self.backend = "face_recognition+sklearn-logistic-regression"

    def fit(self, enrolled_path: Path, negative_path: Optional[Path]) -> None:
        import numpy as np
        from sklearn.linear_model import LogisticRegression

        enrolled_encodings = _face_encodings_from_augmented_image(enrolled_path)
        if len(enrolled_encodings) < 2:
            raise ValueError(f"Not enough face encodings for ML training: {enrolled_path}")

        features = []
        labels = []
        anchor = enrolled_encodings[0]

        for encoding in enrolled_encodings[1:]:
            features.append(np.abs(anchor - encoding))
            labels.append(1)

        if negative_path and negative_path.exists():
            for encoding in _face_encodings_from_augmented_image(negative_path):
                features.append(np.abs(anchor - encoding))
                labels.append(0)

        if len(set(labels)) < 2:
            raise ValueError("ML face matcher needs both positive and negative examples.")

        self.classifier = LogisticRegression(class_weight="balanced", max_iter=1000)
        self.classifier.fit(np.array(features), np.array(labels))

    def predict(self, enrolled_path: Path, presented_path: Path) -> Tuple[bool, float, float]:
        import numpy as np
        import face_recognition  # type: ignore

        if self.classifier is None:
            raise ValueError("ML face matcher has not been trained.")

        enrolled_image = _load_resized_rgb_image_array(enrolled_path)
        presented_image = _load_resized_rgb_image_array(presented_path)
        enrolled_encodings = face_recognition.face_encodings(enrolled_image)
        presented_encodings = face_recognition.face_encodings(presented_image)
        if len(enrolled_encodings) != 1 or len(presented_encodings) != 1:
            raise ValueError(
                "ML face matcher expects exactly one face in each verification image."
            )

        feature = np.abs(enrolled_encodings[0] - presented_encodings[0]).reshape(1, -1)
        match_probability = float(self.classifier.predict_proba(feature)[0][1])
        face_distance = float(
            face_recognition.face_distance(
                [enrolled_encodings[0]],
                presented_encodings[0],
            )[0]
        )
        return match_probability >= 0.5, match_probability, face_distance


_ML_FACE_MODEL_CACHE = {}


def _get_ml_face_match_model(enrolled_path: Path, negative_path: Optional[Path]) -> MLFaceMatchModel:
    cache_key = (
        str(enrolled_path.resolve()),
        str(negative_path.resolve()) if negative_path else "",
    )
    if cache_key not in _ML_FACE_MODEL_CACHE:
        model = MLFaceMatchModel()
        model.fit(enrolled_path, negative_path)
        _ML_FACE_MODEL_CACHE[cache_key] = model
    return _ML_FACE_MODEL_CACHE[cache_key]


def _extract_single_face_embedding(image_path: Path):
    import face_recognition  # type: ignore

    encodings = face_recognition.face_encodings(_load_resized_rgb_image_array(image_path))
    if len(encodings) != 1:
        return None
    return encodings[0]


def _parse_identity_file(identity_file: Path, image_dir: Path) -> Dict[str, List[Path]]:
    identities: Dict[str, List[Path]] = {}
    with identity_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 2 or not parts[1].lstrip("-").isdigit():
                continue
            image_path = image_dir / parts[0]
            if image_path.exists():
                identities.setdefault(parts[1], []).append(image_path)
    return identities


def _scan_identity_directories(image_dir: Path) -> Dict[str, List[Path]]:
    identities: Dict[str, List[Path]] = {}
    for directory in image_dir.iterdir():
        if not directory.is_dir():
            continue
        images = [
            path
            for extension in IMAGE_EXTENSIONS
            for path in directory.glob(f"*{extension}")
        ]
        if images:
            identities[directory.name] = sorted(images)
    return identities


def _scan_flat_images(image_dir: Path) -> List[Path]:
    images = [
        path
        for extension in IMAGE_EXTENSIONS
        for path in image_dir.glob(f"*{extension}")
    ]
    return sorted(images)


def _load_identity_dataset(
    image_dir: Path,
    identity_file: Optional[Path],
    max_identities: int,
    images_per_identity: int,
    seed: int,
) -> Dict[str, List[Path]]:
    identities = (
        _parse_identity_file(identity_file, image_dir)
        if identity_file
        else _scan_identity_directories(image_dir)
    )
    eligible = {
        identity: images
        for identity, images in identities.items()
        if len(images) >= 2
    }
    if len(eligible) < 2:
        raise ValueError(
            "Need at least two identities with at least two images each. "
            "Provide CelebA/CelebA-Dialog images plus an identity file, or use "
            "an image directory organized as one subfolder per identity."
        )

    rng = random.Random(seed)
    selected_ids = sorted(eligible)
    rng.shuffle(selected_ids)
    selected_ids = selected_ids[:max_identities]
    return {
        identity: sorted(eligible[identity])[:images_per_identity]
        for identity in selected_ids
    }


def _build_self_pair_examples(
    image_paths: List[Path],
    pair_count: int,
    seed: int,
) -> List[Tuple[Path, Path, int]]:
    if len(image_paths) < 2:
        raise ValueError("Self-pair mode needs at least two face images.")

    rng = random.Random(seed)
    shuffled_images = list(image_paths)
    rng.shuffle(shuffled_images)

    per_class = max(1, pair_count // 2)
    positive_pairs = [(path, path, 1) for path in shuffled_images[:per_class]]
    negative_pairs = []
    while len(negative_pairs) < per_class:
        left, right = rng.sample(shuffled_images, 2)
        negative_pairs.append((left, right, 0))

    examples = positive_pairs + negative_pairs
    rng.shuffle(examples)
    return examples


def _build_pair_examples(
    identities: Dict[str, List[Path]],
    pair_count: int,
    seed: int,
) -> List[Tuple[Path, Path, int]]:
    rng = random.Random(seed)
    identity_ids = list(identities)
    positive_pairs: List[Tuple[Path, Path, int]] = []
    negative_pairs: List[Tuple[Path, Path, int]] = []

    for identity, images in identities.items():
        for index, left in enumerate(images):
            for right in images[index + 1 :]:
                positive_pairs.append((left, right, 1))

    while len(negative_pairs) < max(pair_count, len(positive_pairs)):
        left_id, right_id = rng.sample(identity_ids, 2)
        negative_pairs.append(
            (
                rng.choice(identities[left_id]),
                rng.choice(identities[right_id]),
                0,
            )
        )

    rng.shuffle(positive_pairs)
    rng.shuffle(negative_pairs)
    per_class = max(1, pair_count // 2)
    examples = positive_pairs[:per_class] + negative_pairs[:per_class]
    rng.shuffle(examples)
    return examples


def train_dataset_face_verifier(
    image_dir: Path,
    identity_file: Optional[Path],
    output_dir: Path,
    max_identities: int,
    images_per_identity: int,
    pair_count: int,
    seed: int,
    self_pair_positives: bool,
) -> None:
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
    from sklearn.model_selection import train_test_split

    if self_pair_positives:
        flat_images = _scan_flat_images(image_dir)
        rng = random.Random(seed)
        rng.shuffle(flat_images)
        flat_images = flat_images[:max_identities]
        examples = _build_self_pair_examples(flat_images, pair_count, seed)
        dataset_source = "self-pair duplicate baseline"
        identities_used = 0
        images_considered = len(flat_images)
    else:
        identities = _load_identity_dataset(
            image_dir=image_dir,
            identity_file=identity_file,
            max_identities=max_identities,
            images_per_identity=images_per_identity,
            seed=seed,
        )
        examples = _build_pair_examples(identities, pair_count, seed)
        dataset_source = "identity-labeled verification"
        identities_used = len(identities)
        images_considered = sum(len(images) for images in identities.values())

    embedding_cache = {}
    features = []
    labels = []
    skipped_pairs = 0
    for left_path, right_path, label in examples:
        for path in (left_path, right_path):
            if path not in embedding_cache:
                embedding_cache[path] = _extract_single_face_embedding(path)
        left_embedding = embedding_cache[left_path]
        right_embedding = embedding_cache[right_path]
        if left_embedding is None or right_embedding is None:
            skipped_pairs += 1
            continue
        features.append(np.abs(left_embedding - right_embedding))
        labels.append(label)

    if len(set(labels)) < 2:
        raise ValueError("Not enough valid positive and negative face pairs after detection.")

    test_size = max(2, math.ceil(len(labels) * 0.25))
    if len(labels) - test_size < 2:
        test_size = 0.5

    x_train, x_test, y_train, y_test = train_test_split(
        np.array(features),
        np.array(labels),
        test_size=test_size,
        random_state=seed,
        stratify=np.array(labels),
    )
    classifier = LogisticRegression(class_weight="balanced", max_iter=1000)
    classifier.fit(x_train, y_train)

    probabilities = classifier.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="binary",
        zero_division=0,
    )
    metrics = {
        "dataset_source": dataset_source,
        "identities_used": identities_used,
        "images_considered": images_considered,
        "valid_pairs": len(labels),
        "skipped_pairs": skipped_pairs,
        "train_pairs": len(y_train),
        "test_pairs": len(y_test),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_accept_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_reject_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
    }

    output_dir.mkdir(exist_ok=True)
    metrics_path = output_dir / "dataset_verifier_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["metric", "value"])
        for metric, value in metrics.items():
            writer.writerow([metric, value])

    predictions_path = output_dir / "dataset_verifier_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["true_label", "predicted_label", "match_probability"])
        for true_label, predicted_label, probability in zip(y_test, predictions, probabilities):
            writer.writerow([int(true_label), int(predicted_label), float(probability)])

    print("\n=== Large-Dataset ML Face Verifier ===")
    print(f"Image directory:   {image_dir}")
    print(f"Dataset source:    {dataset_source}")
    print(f"Identity file:     {identity_file if identity_file else 'not used'}")
    print(f"Identities used:   {metrics['identities_used']:.0f}")
    print(f"Valid pairs:       {metrics['valid_pairs']:.0f}")
    print(f"Skipped pairs:     {metrics['skipped_pairs']:.0f}")
    print(f"Accuracy:          {metrics['accuracy']:.3f}")
    print(f"ROC-AUC:           {metrics['roc_auc']:.3f}")
    print(f"False accept rate: {metrics['false_accept_rate']:.3f}")
    print(f"False reject rate: {metrics['false_reject_rate']:.3f}")
    print(f"Generated dataset verifier artifacts in: {output_dir}/")


def verify_face_images_with_ml_model(
    enrolled_image: str,
    presented_image: str,
    negative_image: Optional[str],
) -> ImageVerificationResult:
    enrolled_path = Path(enrolled_image)
    presented_path = Path(presented_image)
    negative_path = Path(negative_image) if negative_image else None

    if not enrolled_path.exists():
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=0.5,
            backend="file-check",
            message=f"Enrollment image not found: {enrolled_path}",
        )
    if not presented_path.exists():
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=0.5,
            backend="file-check",
            message=f"Presented image not found: {presented_path}",
        )

    try:
        model = _get_ml_face_match_model(enrolled_path, negative_path)
        success, match_probability, face_distance = model.predict(enrolled_path, presented_path)
    except Exception as error:
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=0.5,
            backend="ml-face-match-error",
            message=f"ML face matcher failed: {error}",
        )

    return ImageVerificationResult(
        enrolled_image=str(enrolled_path),
        presented_image=str(presented_path),
        success=success,
        distance=face_distance,
        threshold=0.5,
        backend=model.backend,
        message=(
            "ML face matcher accepted the image pair. "
            if success
            else "ML face matcher rejected the image pair. "
        )
        + f"Match probability={match_probability:.4f}; face distance={face_distance:.4f}.",
    )


def verify_face_images(
    enrolled_image: str,
    presented_image: str,
    threshold: float = 0.6,
) -> ImageVerificationResult:
    """
    Compare two face images with an AI/vision backend.

    Preferred backend: the dlib-based face_recognition package.
    Fallback backend: OpenCV's trained Haar face detector with ORB and
    histogram feature comparison, which is easier to run on Python 3.14/Windows.
    """

    enrolled_path = Path(enrolled_image)
    presented_path = Path(presented_image)

    if not enrolled_path.exists():
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=threshold,
            backend="file-check",
            message=f"Enrollment image not found: {enrolled_path}",
        )
    if not presented_path.exists():
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=threshold,
            backend="file-check",
            message=f"Presented image not found: {presented_path}",
        )

    try:
        import face_recognition  # type: ignore
    except ImportError:
        result = _opencv_face_distance(enrolled_path, presented_path)
        result.threshold = threshold
        if result.distance is not None:
            result.success = result.distance <= threshold
            result.message = (
                "Face verification succeeded with OpenCV AI backend."
                if result.success
                else "Face verification failed with OpenCV AI backend."
            )
        return result

    enrolled_image_data = face_recognition.load_image_file(str(enrolled_path))
    presented_image_data = face_recognition.load_image_file(str(presented_path))

    enrolled_encodings = face_recognition.face_encodings(enrolled_image_data)
    if len(enrolled_encodings) != 1:
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=threshold,
            backend="face_recognition",
            message=f"Expected one face in enrollment image, found {len(enrolled_encodings)}.",
        )

    presented_encodings = face_recognition.face_encodings(presented_image_data)
    if len(presented_encodings) != 1:
        return ImageVerificationResult(
            enrolled_image=str(enrolled_path),
            presented_image=str(presented_path),
            success=False,
            distance=None,
            threshold=threshold,
            backend="face_recognition",
            message=f"Expected one face in presented image, found {len(presented_encodings)}.",
        )

    distance = float(
        face_recognition.face_distance(
            [enrolled_encodings[0]],
            presented_encodings[0],
        )[0]
    )
    success = distance <= threshold
    return ImageVerificationResult(
        enrolled_image=str(enrolled_path),
        presented_image=str(presented_path),
        success=success,
        distance=distance,
        threshold=threshold,
        backend="face_recognition",
        message=(
            "Face verification succeeded."
            if success
            else "Face verification failed: image distance is above threshold."
        ),
    )


class ImageVerificationMixin:
    image_threshold: float
    negative_image: Optional[str]

    def face_matches(self, enrolled_face_id: str, presented_face_id: str) -> bool:
        if getattr(self, "negative_image", None):
            model = getattr(self, "_ml_face_model", None)
            model_enrolled_image = getattr(self, "_ml_face_model_enrolled_image", None)
            if model is None or model_enrolled_image != enrolled_face_id:
                model = _get_ml_face_match_model(Path(enrolled_face_id), Path(self.negative_image))
                self._ml_face_model = model
                self._ml_face_model_enrolled_image = enrolled_face_id
            success, _, _ = model.predict(Path(enrolled_face_id), Path(presented_face_id))
            return success
        return verify_face_images(
            enrolled_image=enrolled_face_id,
            presented_image=presented_face_id,
            threshold=self.image_threshold,
        ).success


class ImageSecureHotelSystem(ImageVerificationMixin, SecureHotelSystem):
    def __init__(self, image_threshold: float, negative_image: Optional[str] = None) -> None:
        super().__init__()
        self.image_threshold = image_threshold
        self.negative_image = negative_image
        self._ml_face_model = None
        self._ml_face_model_enrolled_image = None


class ImageVulnerableHotelSystem(ImageVerificationMixin, VulnerableHotelSystem):
    def __init__(self, image_threshold: float, negative_image: Optional[str] = None) -> None:
        super().__init__()
        self.image_threshold = image_threshold
        self.negative_image = negative_image
        self._ml_face_model = None
        self._ml_face_model_enrolled_image = None


# ============================================================
# Test setup
# ============================================================


def build_demo_system(system_class) -> BaseHotelSystem:
    system = system_class()

    # Enroll / Link stage:
    # Alice and Bob are enrolled with simple face identifiers.
    system.enroll_guest("guest_alice", "Alice", "face_alice")
    system.enroll_guest("guest_bob", "Bob", "face_bob")

    # Each guest has a reservation and assigned room.
    system.link_reservation("res_alice", "guest_alice", "101")
    system.link_reservation("res_bob", "guest_bob", "202")

    return system


def build_image_demo_system(
    system_class,
    alice_enroll_image: str,
    alice_presented_image: str,
    bob_enroll_image: Optional[str] = None,
) -> BaseHotelSystem:
    system = system_class()

    system.enroll_guest("guest_alice", "Alice", alice_enroll_image)
    system.enroll_guest("guest_bob", "Bob", bob_enroll_image or "bob_image_not_used")
    system.link_reservation("res_alice", "guest_alice", "101")
    system.link_reservation("res_bob", "guest_bob", "202")
    system.presented_faces = {
        "guest_alice": alice_presented_image,
    }

    return system


def issue_normal_credential(system: BaseHotelSystem) -> WorkflowResult:
    verified = system.verify("res_alice", system.presented_face_for_guest("guest_alice"))
    if not verified.success:
        return verified

    return system.authorize_and_issue(
        token_id=verified.token_id,
        requested_reservation_id="res_alice",
        requested_room="101",
    )


# ============================================================
# Attack simulations
# ============================================================


def simulate_replay_attack(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: use one valid verification token twice.

    Secure expectation:
    - First issuance succeeds.
    - Second issuance fails because the token is already consumed.

    Vulnerable behavior:
    - Second issuance succeeds, creating an extra credential.
    """

    presented_face = system.presented_face_for_guest("guest_alice")
    verified = system.verify("res_alice", presented_face)
    if not verified.success:
        return verified

    first_issue = system.authorize_and_issue(verified.token_id, "res_alice", "101")
    if not first_issue.success:
        return first_issue

    second_issue = system.authorize_and_issue(verified.token_id, "res_alice", "101")
    return second_issue


def simulate_cross_reservation_misuse(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: verify Alice, then try to use Alice's token for Bob's reservation.

    Secure expectation:
    - Blocked because token.reservation_id is res_alice, not res_bob.

    Vulnerable behavior:
    - Credential may be issued for Bob's reservation using Alice's token.
    """

    presented_face = system.presented_face_for_guest("guest_alice")
    verified = system.verify("res_alice", presented_face)
    if not verified.success:
        return verified

    return system.authorize_and_issue(
        token_id=verified.token_id,
        requested_reservation_id="res_bob",
        requested_room="202",
    )


def simulate_wrong_room_assignment(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: verify Alice for her reservation, then request a credential for
    room 999 instead of Alice's assigned room 101.

    Secure expectation:
    - Blocked because credential room must equal the PMS assigned room.

    Vulnerable behavior:
    - Credential is issued for the attacker-chosen room.
    """

    presented_face = system.presented_face_for_guest("guest_alice")
    verified = system.verify("res_alice", presented_face)
    if not verified.success:
        return verified

    return system.authorize_and_issue(
        token_id=verified.token_id,
        requested_reservation_id="res_alice",
        requested_room="999",
    )


def simulate_unauthorized_access(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: obtain a valid Alice credential for room 101, then use it to enter
    Bob's room 202.

    Secure expectation:
    - Blocked because credential.room is 101 and requested_room is 202.

    Vulnerable behavior:
    - Access is granted because room binding is not checked.
    """

    issued = issue_normal_credential(system)
    if not issued.success:
        return issued

    return system.access(
        credential_id=issued.credential_id,
        requested_room="202",
    )


def simulate_expired_credential_reuse(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: use a credential after it has expired or been revoked.

    Secure expectation:
    - Blocked because the credential is inactive/expired.

    Vulnerable behavior:
    - Access is granted because expiration and active status are ignored.
    """

    issued = issue_normal_credential(system)
    if not issued.success:
        return issued

    system.expire_credential(issued.credential_id)

    return system.access(
        credential_id=issued.credential_id,
        requested_room="101",
    )


def simulate_combined_token_reservation_room_attack(system: BaseHotelSystem) -> WorkflowResult:
    """
    Combined attack: verify Alice, replay that verification context against
    Bob's reservation, request an attacker-chosen room, then try to enter it.

    Secure expectation:
    - Blocked at authorization because the token is bound to Alice's reservation.

    Vulnerable behavior:
    - Credential issuance succeeds for the wrong reservation and room.
    - Access succeeds because the door check ignores credential binding.
    """

    presented_face = system.presented_face_for_guest("guest_alice")
    verified = system.verify("res_alice", presented_face)
    if not verified.success:
        return verified

    issued = system.authorize_and_issue(
        token_id=verified.token_id,
        requested_reservation_id="res_bob",
        requested_room="999",
    )
    if not issued.success:
        return issued

    return system.access(
        credential_id=issued.credential_id,
        requested_room="999",
    )


def simulate_canceled_reservation_attack(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: verify Alice, cancel her reservation, then try to issue a room
    credential from the old verification result.

    Secure expectation:
    - Blocked because the requested reservation is no longer active.

    Vulnerable behavior:
    - Credential issuance succeeds because reservation active status is ignored.
    """

    presented_face = system.presented_face_for_guest("guest_alice")
    verified = system.verify("res_alice", presented_face)
    if not verified.success:
        return verified

    system.cancel_reservation("res_alice")

    return system.authorize_and_issue(
        token_id=verified.token_id,
        requested_reservation_id="res_alice",
        requested_room="101",
    )


def simulate_room_change_stale_token_attack(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: verify Alice for room 101, change her reservation to room 303,
    then try to issue a credential for the old room.

    Secure expectation:
    - Blocked because credential issuance must follow the current PMS room.

    Vulnerable behavior:
    - Credential is issued for the stale room because requested_room is trusted.
    """

    presented_face = system.presented_face_for_guest("guest_alice")
    verified = system.verify("res_alice", presented_face)
    if not verified.success:
        return verified

    system.change_room("res_alice", "303")

    return system.authorize_and_issue(
        token_id=verified.token_id,
        requested_reservation_id="res_alice",
        requested_room="101",
    )


def simulate_shared_room_cross_reservation_attack(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: Alice and Bob are assigned the same shared room, but Alice's token
    is used to request Bob's reservation context.

    Secure expectation:
    - Blocked because shared rooms still require reservation/token binding.

    Vulnerable behavior:
    - Credential issuance succeeds because the reservation binding is ignored.
    """

    system.change_room("res_bob", "101")

    presented_face = system.presented_face_for_guest("guest_alice")
    verified = system.verify("res_alice", presented_face)
    if not verified.success:
        return verified

    return system.authorize_and_issue(
        token_id=verified.token_id,
        requested_reservation_id="res_bob",
        requested_room="101",
    )


def simulate_elevator_floor_misuse(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: obtain Alice's valid room-101 credential, then request elevator
    access to Bob's floor.

    Secure expectation:
    - Blocked because elevator access must be bound to the assigned room floor.

    Vulnerable behavior:
    - Elevator access succeeds because floor binding is not checked.
    """

    issued = issue_normal_credential(system)
    if not issued.success:
        return issued

    return system.access_elevator(
        credential_id=issued.credential_id,
        requested_floor="2",
    )


def simulate_mobile_key_revocation_attack(system: BaseHotelSystem) -> WorkflowResult:
    """
    Attack: use a mobile key after it has been explicitly revoked.

    Secure expectation:
    - Blocked because revoked credentials must not open doors.

    Vulnerable behavior:
    - Access succeeds because credential active status is ignored.
    """

    issued = issue_normal_credential(system)
    if not issued.success:
        return issued

    system.revoke_credential(issued.credential_id)

    return system.access(
        credential_id=issued.credential_id,
        requested_room="101",
    )


# ============================================================
# Evaluation runner
# ============================================================


def run_attack_on_both_systems(
    attack_name: str,
    violated_property: str,
    consequence: str,
    attack_function,
) -> AttackReport:
    secure_system = build_demo_system(SecureHotelSystem)
    vulnerable_system = build_demo_system(VulnerableHotelSystem)

    secure_result = attack_function(secure_system)
    vulnerable_result = attack_function(vulnerable_system)

    return AttackReport(
        attack=attack_name,
        violated_property=violated_property,
        secure_result=secure_result,
        vulnerable_result=vulnerable_result,
        consequence=consequence,
    )


def run_attack_on_both_image_systems(
    attack_name: str,
    violated_property: str,
    consequence: str,
    attack_function,
    alice_enroll_image: str,
    alice_presented_image: str,
    image_threshold: float,
    bob_enroll_image: Optional[str] = None,
) -> AttackReport:
    secure_system = build_image_demo_system(
        lambda: ImageSecureHotelSystem(image_threshold, bob_enroll_image),
        alice_enroll_image,
        alice_presented_image,
        bob_enroll_image,
    )
    vulnerable_system = build_image_demo_system(
        lambda: ImageVulnerableHotelSystem(image_threshold, bob_enroll_image),
        alice_enroll_image,
        alice_presented_image,
        bob_enroll_image,
    )

    secure_result = attack_function(secure_system)
    vulnerable_result = attack_function(vulnerable_system)

    return AttackReport(
        attack=attack_name,
        violated_property=violated_property,
        secure_result=secure_result,
        vulnerable_result=vulnerable_result,
        consequence=consequence,
    )


def attack_specs():
    return [
        {
            "attack_name": "Replay attack / token reuse",
            "violated_property": "Replay resistance",
            "consequence": "One verification can create multiple credentials.",
            "attack_function": simulate_replay_attack,
        },
        {
            "attack_name": "Cross-reservation misuse",
            "violated_property": "Reservation binding and token binding",
            "consequence": "A token from one reservation can be used for another reservation.",
            "attack_function": simulate_cross_reservation_misuse,
        },
        {
            "attack_name": "Wrong room assignment",
            "violated_property": "Credential binding",
            "consequence": "A credential can be issued for a room not assigned by the PMS.",
            "attack_function": simulate_wrong_room_assignment,
        },
        {
            "attack_name": "Unauthorized access to another room",
            "violated_property": "Credential binding",
            "consequence": "A valid credential can open a room the guest was never assigned.",
            "attack_function": simulate_unauthorized_access,
        },
        {
            "attack_name": "Expired credential reuse",
            "violated_property": "Replay resistance",
            "consequence": "An old or revoked credential can still open a room.",
            "attack_function": simulate_expired_credential_reuse,
        },
        {
            "attack_name": "Combined token, reservation, and room misuse",
            "violated_property": "Replay resistance, reservation binding, and credential binding",
            "consequence": "A single verified identity can be transformed into access for another reservation and room.",
            "attack_function": simulate_combined_token_reservation_room_attack,
        },
        {
            "attack_name": "Canceled reservation credential issuance",
            "violated_property": "Reservation status binding",
            "consequence": "A canceled reservation can still produce a room credential.",
            "attack_function": simulate_canceled_reservation_attack,
        },
        {
            "attack_name": "Room change stale-token misuse",
            "violated_property": "Reservation-room binding and credential binding",
            "consequence": "A stale verification context can issue access for a previous room assignment.",
            "attack_function": simulate_room_change_stale_token_attack,
        },
        {
            "attack_name": "Shared room cross-reservation misuse",
            "violated_property": "Reservation binding and token binding",
            "consequence": "A shared room assignment can be misused to transfer verification across reservations.",
            "attack_function": simulate_shared_room_cross_reservation_attack,
        },
        {
            "attack_name": "Elevator floor authorization misuse",
            "violated_property": "Credential-floor binding",
            "consequence": "A room credential can authorize access to an unrelated hotel floor.",
            "attack_function": simulate_elevator_floor_misuse,
        },
        {
            "attack_name": "Mobile key revocation bypass",
            "violated_property": "Credential revocation binding",
            "consequence": "A revoked mobile key can still open the assigned room.",
            "attack_function": simulate_mobile_key_revocation_attack,
        },
    ]


def attack_succeeded(result: WorkflowResult) -> bool:
    return result.success or result.access_granted


def result_label(result: WorkflowResult) -> str:
    return "attack succeeded" if attack_succeeded(result) else "blocked"


def calculate_metrics(reports: List[AttackReport]) -> Dict[str, float]:
    total_attacks = len(reports)
    secure_blocked = sum(1 for report in reports if not attack_succeeded(report.secure_result))
    vulnerable_succeeded = sum(
        1 for report in reports if attack_succeeded(report.vulnerable_result)
    )
    unauthorized_access_cases = sum(
        1 for report in reports if report.vulnerable_result.access_granted
    )
    unauthorized_issuance_cases = sum(
        1
        for report in reports
        if report.vulnerable_result.success and not report.vulnerable_result.access_granted
    )

    return {
        "total_attacks": total_attacks,
        "secure_blocked": secure_blocked,
        "secure_block_rate": secure_blocked / total_attacks,
        "vulnerable_succeeded": vulnerable_succeeded,
        "vulnerable_success_rate": vulnerable_succeeded / total_attacks,
        "vulnerable_unauthorized_issuance_cases": unauthorized_issuance_cases,
        "vulnerable_unauthorized_access_cases": unauthorized_access_cases,
    }


def print_report(reports: List[AttackReport]) -> None:
    print("\n=== Hotel Face-Recognition Workflow Security Simulation ===")
    print("Goal: test workflow binding, not face-recognition accuracy.")

    for report in reports:
        print("\n---")
        print(f"Attack: {report.attack}")
        print(f"Violated property: {report.violated_property}")
        print(f"Security consequence: {report.consequence}")
        print(
            "Secure system:     "
            f"success={report.secure_result.success}, "
            f"access_granted={report.secure_result.access_granted}, "
            f"message='{report.secure_result.message}'"
        )
        print(
            "Vulnerable system: "
            f"success={report.vulnerable_result.success}, "
            f"access_granted={report.vulnerable_result.access_granted}, "
            f"message='{report.vulnerable_result.message}'"
        )

    print("\n=== Summary Table ===")
    print(
        "| Attack | Property violated | Secure result | Vulnerable result | Consequence |"
    )
    print("| --- | --- | --- | --- | --- |")

    for report in reports:
        print(
            f"| {report.attack} "
            f"| {report.violated_property} "
            f"| {result_label(report.secure_result)} "
            f"| {result_label(report.vulnerable_result)} "
            f"| {report.consequence} |"
        )

    metrics = calculate_metrics(reports)
    print("\n=== Evaluation Metrics ===")
    print(f"Total attacks evaluated: {metrics['total_attacks']:.0f}")
    print(f"Secure system block rate: {metrics['secure_block_rate']:.0%}")
    print(f"Vulnerable system attack success rate: {metrics['vulnerable_success_rate']:.0%}")
    print(
        "Vulnerable unauthorized credential issuance cases: "
        f"{metrics['vulnerable_unauthorized_issuance_cases']:.0f}"
    )
    print(
        "Vulnerable unauthorized room access cases: "
        f"{metrics['vulnerable_unauthorized_access_cases']:.0f}"
    )


def write_report_artifacts(reports: List[AttackReport], output_dir: Path) -> None:
    output_dir.mkdir(exist_ok=True)
    metrics = calculate_metrics(reports)

    csv_path = output_dir / "attack_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "attack",
                "violated_property",
                "secure_result",
                "secure_message",
                "vulnerable_result",
                "vulnerable_message",
                "consequence",
            ]
        )
        for report in reports:
            writer.writerow(
                [
                    report.attack,
                    report.violated_property,
                    result_label(report.secure_result),
                    report.secure_result.message,
                    result_label(report.vulnerable_result),
                    report.vulnerable_result.message,
                    report.consequence,
                ]
            )

    metrics_path = output_dir / "evaluation_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["metric", "value"])
        for metric, value in metrics.items():
            writer.writerow([metric, value])

    workflow_diagram = """flowchart LR
    A[Enroll and link guest to reservation] --> B[Face verification]
    B --> C[Verification token]
    C --> D[Authorization and credential issuance]
    D --> E[Room and elevator access check]
    C -. binding checks .-> C1[guest_id + reservation_id + assigned_room + expiry + one-time use]
    D -. binding checks .-> D1[reservation status + current PMS room]
    E -. binding checks .-> E1[credential room/floor + active credential + active reservation]
"""
    (output_dir / "workflow_diagram.mmd").write_text(workflow_diagram, encoding="utf-8")

    attack_flow = """flowchart LR
    A[Valid face verification] --> B[Weak or reused token]
    B --> C[Wrong reservation or room request]
    C --> D[Unauthorized credential issuance]
    D --> E[Unauthorized room or elevator access]
    B -. secure system blocks .-> F[Replay, token, or reservation binding failure]
    C -. secure system blocks .-> G[Credential, room, or floor binding failure]
    E -. secure system blocks .-> H[Access or revocation denied]
"""
    (output_dir / "attack_flow_diagram.mmd").write_text(attack_flow, encoding="utf-8")

    markdown_path = output_dir / "final_evaluation_report.md"
    lines = [
        "# Final Evaluation Report",
        "",
        "This simulation evaluates workflow-level security for a facial recognition-based hotel check-in and room access system. In image mode, the AI component extracts face embeddings with a pretrained face-recognition model and trains a supervised logistic-regression verifier on embedding differences before the workflow-security tests run.",
        "",
        "## Metrics",
        "",
        f"- Total attacks evaluated: {metrics['total_attacks']:.0f}",
        f"- Secure system block rate: {metrics['secure_block_rate']:.0%}",
        f"- Vulnerable system attack success rate: {metrics['vulnerable_success_rate']:.0%}",
        f"- Vulnerable unauthorized credential issuance cases: {metrics['vulnerable_unauthorized_issuance_cases']:.0f}",
        f"- Vulnerable unauthorized room access cases: {metrics['vulnerable_unauthorized_access_cases']:.0f}",
        "",
        "## Attack Results",
        "",
        "| Attack | Property violated | Secure result | Vulnerable result | Consequence |",
        "| --- | --- | --- | --- | --- |",
    ]
    for report in reports:
        lines.append(
            f"| {report.attack} | {report.violated_property} | "
            f"{result_label(report.secure_result)} | "
            f"{result_label(report.vulnerable_result)} | {report.consequence} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "The secure implementation blocks every tested attack because each workflow stage enforces the context created by the previous stage. The vulnerable implementation allows all tested attacks because verification outcomes are transferable across reservations, rooms, floors, or time. These results support the conclusion that correct biometric matching alone is insufficient when downstream workflow binding is weak.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_default_reports() -> List[AttackReport]:
    return [run_attack_on_both_systems(**spec) for spec in attack_specs()]


def build_image_reports(
    alice_enroll_image: str,
    alice_presented_image: str,
    image_threshold: float,
    bob_enroll_image: Optional[str] = None,
) -> List[AttackReport]:
    return [
        run_attack_on_both_image_systems(
            **spec,
            alice_enroll_image=alice_enroll_image,
            alice_presented_image=alice_presented_image,
            image_threshold=image_threshold,
            bob_enroll_image=bob_enroll_image,
        )
        for spec in attack_specs()
    ]


def run_default_experiment() -> None:
    reports = build_default_reports()

    print_report(reports)
    write_report_artifacts(reports, Path("results_final"))
    print("\nGenerated final artifacts in: results_final/")


def print_image_result(title: str, result: ImageVerificationResult) -> None:
    print(f"\n{title}")
    print(f"Enrollment image: {result.enrolled_image}")
    print(f"Presented image:  {result.presented_image}")
    print(f"AI backend:       {result.backend}")
    print(f"Threshold:        {result.threshold}")
    if result.distance is not None:
        print(f"Face distance:    {result.distance:.4f}")
    print(f"Verification:     {'success' if result.success else 'failed'}")
    print(f"Message:          {result.message}")


def run_image_experiment(
    alice_enroll_image: str,
    alice_presented_image: str,
    bob_presented_image: Optional[str],
    image_threshold: float,
) -> None:
    print("\n=== Image-Based ML Face Verification ===")

    alice_match = verify_face_images_with_ml_model(
        enrolled_image=alice_enroll_image,
        presented_image=alice_presented_image,
        negative_image=bob_presented_image,
    )
    print_image_result(
        "Positive ML check: Alice enrollment vs Alice check-in",
        alice_match,
    )

    if bob_presented_image:
        bob_mismatch = verify_face_images_with_ml_model(
            enrolled_image=alice_enroll_image,
            presented_image=bob_presented_image,
            negative_image=bob_presented_image,
        )
        print_image_result(
            "Negative ML check: Alice enrollment vs Bob check-in",
            bob_mismatch,
        )

    if not alice_match.success:
        print("\nWorkflow security experiment skipped because image verification failed.")
        return

    print("\nImage verification succeeded. Running workflow security experiment...")
    reports = build_image_reports(
        alice_enroll_image=alice_enroll_image,
        alice_presented_image=alice_presented_image,
        image_threshold=image_threshold,
        bob_enroll_image=bob_presented_image,
    )
    print_report(reports)
    write_report_artifacts(reports, Path("results_image"))
    print("\nGenerated image-based artifacts in: results_image/")


def _find_default_image(image_dir: Path, stem: str) -> Optional[str]:
    for extension in IMAGE_EXTENSIONS:
        candidate = image_dir / f"{stem}{extension}"
        if candidate.exists():
            return str(candidate)
    return None


def _resolve_image_arg(
    value: Optional[str],
    image_dir: Path,
    default_key: str,
) -> Optional[str]:
    if value:
        return value
    return _find_default_image(image_dir, DEFAULT_IMAGE_NAMES[default_key])


def _image_args_requested(args: argparse.Namespace) -> bool:
    return any(
        [
            args.image_demo,
            args.alice_enroll,
            args.alice_presented,
            args.bob_presented,
        ]
    )


def _default_image_args_available(image_dir: Path) -> bool:
    return (
        _resolve_image_arg(None, image_dir, "alice_enroll") is not None
        and _resolve_image_arg(None, image_dir, "alice_presented") is not None
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Hotel face-recognition workflow security simulation."
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help=(
            "Run only the deterministic text-only workflow experiment, even "
            "when default demo images are present."
        ),
    )
    parser.add_argument(
        "--image-demo",
        action="store_true",
        help=(
            "Run real image-based face verification before workflow-security "
            "tests. Also enabled automatically when image paths are provided "
            "or default images exist in --image-dir."
        ),
    )
    parser.add_argument(
        "--image-dir",
        default=str(DEFAULT_IMAGE_DIR),
        help=(
            "Directory for default face images. Looks for alice_enroll, "
            "alice_checkin, and bob_checkin with common image extensions. "
            "Default: images."
        ),
    )
    parser.add_argument(
        "--alice-enroll",
        help="Path to Alice's enrollment face image.",
    )
    parser.add_argument(
        "--alice-presented",
        help="Path to Alice's presented check-in face image.",
    )
    parser.add_argument(
        "--bob-presented",
        help="Optional path to Bob's check-in image for a negative check.",
    )
    parser.add_argument(
        "--image-threshold",
        type=float,
        default=0.6,
        help="Face distance threshold. Lower is stricter. Default: 0.6.",
    )
    parser.add_argument(
        "--train-dataset-verifier",
        action="store_true",
        help=(
            "Train and evaluate a larger face-verification ML classifier from "
            "a CelebA/CelebA-Dialog-style identity dataset."
        ),
    )
    parser.add_argument(
        "--dataset-image-dir",
        type=Path,
        help=(
            "Directory containing face images. Use with --identity-file for "
            "CelebA-style metadata, or organize images in identity subfolders."
        ),
    )
    parser.add_argument(
        "--identity-file",
        type=Path,
        help="Optional CelebA-style identity file with rows: image_name identity_id.",
    )
    parser.add_argument(
        "--dataset-output-dir",
        type=Path,
        default=Path("results_dataset"),
        help="Output directory for large-dataset verifier metrics.",
    )
    parser.add_argument(
        "--max-identities",
        type=int,
        default=100,
        help="Maximum identities to sample from the dataset. Default: 100.",
    )
    parser.add_argument(
        "--images-per-identity",
        type=int,
        default=4,
        help="Maximum images per identity. Default: 4.",
    )
    parser.add_argument(
        "--pair-count",
        type=int,
        default=1000,
        help="Maximum sampled same/different image pairs. Default: 1000.",
    )
    parser.add_argument(
        "--self-pair-positives",
        action="store_true",
        help=(
            "Use each image paired with itself as the positive class, and "
            "different images as the negative class. This works without "
            "identity labels but is an easier duplicate-matching baseline."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for dataset sampling. Default: 7.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.train_dataset_verifier:
        if not args.dataset_image_dir:
            raise SystemExit(
                "--train-dataset-verifier requires --dataset-image-dir. "
                "For CelebA, also pass --identity-file list_identity_celeba.txt."
            )
        train_dataset_face_verifier(
            image_dir=args.dataset_image_dir,
            identity_file=args.identity_file,
            output_dir=args.dataset_output_dir,
            max_identities=args.max_identities,
            images_per_identity=args.images_per_identity,
            pair_count=args.pair_count,
            seed=args.seed,
            self_pair_positives=args.self_pair_positives,
        )
        return

    if args.text_only:
        run_default_experiment()
        return

    image_dir = Path(args.image_dir)
    if _image_args_requested(args) or _default_image_args_available(image_dir):
        alice_enroll = _resolve_image_arg(args.alice_enroll, image_dir, "alice_enroll")
        alice_presented = _resolve_image_arg(
            args.alice_presented,
            image_dir,
            "alice_presented",
        )
        bob_presented = _resolve_image_arg(args.bob_presented, image_dir, "bob_presented")

        if not alice_enroll or not alice_presented:
            raise SystemExit(
                "Image mode requires Alice enrollment and check-in images. "
                "Provide --alice-enroll and --alice-presented, or place files "
                "like images/alice_enroll.jpg and images/alice_checkin.jpg."
            )
        run_image_experiment(
            alice_enroll_image=alice_enroll,
            alice_presented_image=alice_presented,
            bob_presented_image=bob_presented,
            image_threshold=args.image_threshold,
        )
        return

    run_default_experiment()


if __name__ == "__main__":
    main()
