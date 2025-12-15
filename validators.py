import re
from datetime import datetime
from typing import Optional


def normalize_phone(phone: str) -> Optional[str]:
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    if len(digits) == 11 and digits.startswith('1'):
        digits = digits[1:]
    if len(digits) != 10:
        return None
    return f"({digits[0:3]}) {digits[3:6]}-{digits[6:10]}"


def validate_phone(phone: str) -> bool:
    if not phone:
        return False
    digits = re.sub(r"\D", "", phone)
    return len(digits) == 10 or (len(digits) == 11 and digits.startswith('1'))


def normalize_email(email: str) -> Optional[str]:
    if not email:
        return None
    email = email.strip()
    if validate_email(email):
        return email
    return None


def validate_email(email: str) -> bool:
    if not email:
        return False
    return re.match(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$", email) is not None


def validate_vin(vin: str) -> bool:
    if not vin:
        return False
    vin = vin.strip().upper()
    if len(vin) != 17:
        return False
    if re.search(r"[IOQ]", vin):
        return False
    return True


def normalize_currency(value: str) -> Optional[str]:
    if not value:
        return None
    v = re.sub(r"[^0-9.]", "", value)
    try:
        f = float(v)
        return f"{f:,.2f}"
    except Exception:
        return None


def validate_date(date_str: str) -> bool:
    if not date_str:
        return False
    for fmt in ["%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y", "%Y-%m-%d"]:
        try:
            datetime.strptime(date_str.strip(), fmt)
            return True
        except Exception:
            continue
    return False
