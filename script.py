

import jwt

SECRET_KEY = "my-secret-key"
ALGORITHM = "HS256"

print("=" * 60)
print("        PyJWT Refactored — Demo Script")
print("=" * 60)

# ------------------------------------------------------------------
# 1. Basic encode and decode
# ------------------------------------------------------------------
print("\n--- 1. Basic Encode and Decode ---")

payload = {"sub": "user123", "name": "Eshal", "role": "admin"}
token = jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)
print(f"Encoded Token:\n{token}\n")

decoded = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
print(f"Decoded Payload:\n{decoded}")

# ------------------------------------------------------------------
# 2. Token with expiration
# ------------------------------------------------------------------
print("\n--- 2. Token with Expiration ---")

from datetime import datetime, timezone, timedelta

expiring_payload = {
    "sub": "user456",
    "name": "Umaima",
    "exp": datetime.now(tz=timezone.utc) + timedelta(seconds=30),
}
expiring_token = jwt.encode(expiring_payload, SECRET_KEY, algorithm=ALGORITHM)
print(f"Token with 30s expiry:\n{expiring_token}\n")

decoded_expiring = jwt.decode(expiring_token, SECRET_KEY, algorithms=[ALGORITHM])
print(f"Decoded (still valid):\n{decoded_expiring}")

# ------------------------------------------------------------------
# 3. Expired token handling
# ------------------------------------------------------------------
print("\n--- 3. Expired Token Handling ---")

expired_payload = {
    "sub": "user789",
    "exp": datetime.now(tz=timezone.utc) - timedelta(seconds=10),
}
expired_token = jwt.encode(expired_payload, SECRET_KEY, algorithm=ALGORITHM)

try:
    jwt.decode(expired_token, SECRET_KEY, algorithms=[ALGORITHM])
except jwt.ExpiredSignatureError:
    print("Caught ExpiredSignatureError — token has expired as expected.")

# ------------------------------------------------------------------
# 4. Invalid signature handling
# ------------------------------------------------------------------
print("\n--- 4. Invalid Signature Handling ---")

try:
    jwt.decode(token, "wrong-secret", algorithms=[ALGORITHM])
except jwt.InvalidSignatureError:
    print("Caught InvalidSignatureError — wrong key detected as expected.")

# ------------------------------------------------------------------
# 5. Missing required claim
# ------------------------------------------------------------------
print("\n--- 5. Missing Required Claim ---")

no_exp_token = jwt.encode({"sub": "user123"}, SECRET_KEY, algorithm=ALGORITHM)
try:
    jwt.decode(
        no_exp_token,
        SECRET_KEY,
        algorithms=[ALGORITHM],
        options={"require": ["exp"]},
    )
except jwt.MissingRequiredClaimError as e:
    print(f"Caught MissingRequiredClaimError: {e}")

# ------------------------------------------------------------------
# 6. Audience validation
# ------------------------------------------------------------------
print("\n--- 6. Audience Validation ---")

aud_token = jwt.encode(
    {"sub": "user123", "aud": "my-app"},
    SECRET_KEY,
    algorithm=ALGORITHM,
)
decoded_aud = jwt.decode(
    aud_token, SECRET_KEY, algorithms=[ALGORITHM], audience="my-app"
)
print(f"Audience validated successfully:\n{decoded_aud}")

try:
    jwt.decode(
        aud_token, SECRET_KEY, algorithms=[ALGORITHM], audience="wrong-app"
    )
except jwt.InvalidAudienceError:
    print("Caught InvalidAudienceError — wrong audience detected as expected.")

# ------------------------------------------------------------------
# 7. Get unverified header
# ------------------------------------------------------------------
print("\n--- 7. Unverified Header Inspection ---")

header = jwt.get_unverified_header(token)
print(f"Token header: {header}")

print("\n" + "=" * 60)
print("        All demonstrations completed successfully.")
print("=" * 60)