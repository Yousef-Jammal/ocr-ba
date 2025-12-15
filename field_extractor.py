"""
Field Extractor for Car Contracts
=================================
Rule-based extraction for specific car deal fields.
Works with OCR output to extract structured data.
"""

import re
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from validators import (
    normalize_phone, validate_phone,
    normalize_email, validate_email,
    validate_vin, normalize_currency, validate_date
)


@dataclass
class ExtractedField:
    """A single extracted field"""
    name: str
    value: str
    normalized: Optional[str]
    confidence: float
    valid: bool
    source_bbox: Optional[Tuple[int, int, int, int]] = None


class CarContractFieldExtractor:
    """
    Extract specific fields from car contract OCR text.
    Uses regex patterns and context keywords.
    """
    
    # Common patterns
    VIN_PATTERN = r'[A-HJ-NPR-Z0-9]{17}'
    PHONE_PATTERN = r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
    EMAIL_PATTERN = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    DATE_PATTERN = r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}'
    CURRENCY_PATTERN = r'\$\s*[\d,]+\.?\d*'
    
    # Field extraction rules
    FIELD_RULES = {
        # Buyer information
        'buyer_name': {
            'patterns': [
                r'(?:Buyer|Purchaser)[:\s]+([A-Za-z\s]+?)(?:\n|,|$)',
                r'Name[:\s]+([A-Za-z\s]+?)(?:\n|,|$)',
                r'(?:Buyer\'s Name|Customer)[:\s]+([A-Za-z\s]+?)(?:\n|,|$)'
            ],
            'context': ['buyer', 'purchaser', 'customer', 'name'],
            'required': True
        },
        'buyer_address': {
            'patterns': [
                r'(?:Address|Street)[:\s]+(.+?)(?:\n|$)',
                r'(?:Buyer Address|Residence)[:\s]+(.+?)(?:\n|$)'
            ],
            'context': ['address', 'street', 'residence'],
            'required': True
        },
        'buyer_phone': {
            'patterns': [
                r'(?:Phone|Tel|Telephone)[:\s]*(' + PHONE_PATTERN + r')',
                r'(?:Buyer Phone|Contact)[:\s]*(' + PHONE_PATTERN + r')',
                PHONE_PATTERN
            ],
            'context': ['phone', 'tel', 'contact'],
            'required': True,
            'validator': validate_phone,
            'normalizer': normalize_phone
        },
        'buyer_email': {
            'patterns': [
                r'(?:Email|E-mail)[:\s]*(' + EMAIL_PATTERN + r')',
                EMAIL_PATTERN
            ],
            'context': ['email', 'e-mail'],
            'required': False,
            'validator': validate_email,
            'normalizer': normalize_email
        },
        
        # Vehicle information
        'vehicle_vin': {
            'patterns': [
                r'(?:VIN|V\.I\.N\.|Vehicle ID)[:\s#]*(' + VIN_PATTERN + r')',
                VIN_PATTERN
            ],
            'context': ['vin', 'vehicle identification', 'v.i.n'],
            'required': True,
            'validator': validate_vin
        },
        'vehicle_year': {
            'patterns': [
                r'(?:Year|Model Year|Yr)[:\s]+(\d{4})',
                r'(\d{4})\s+(?:' + '|'.join([
                    'Honda', 'Toyota', 'Ford', 'Chevrolet', 'Chevy', 'Nissan', 'BMW',
                    'Mercedes', 'Audi', 'Volkswagen', 'VW', 'Hyundai', 'Kia', 'Mazda',
                    'Subaru', 'Jeep', 'Dodge', 'Ram', 'GMC', 'Chrysler', 'Buick',
                    'Cadillac', 'Lincoln', 'Lexus', 'Acura', 'Infiniti', 'Volvo',
                    'Tesla', 'Porsche', 'Land Rover', 'Jaguar'
                ]) + r')'
            ],
            'context': ['year', 'model year'],
            'required': True
        },
        'vehicle_make': {
            'patterns': [
                r'(?:Make)[:\s]+(\w+)',
                r'(?:' + '|'.join([
                    'Honda', 'Toyota', 'Ford', 'Chevrolet', 'Chevy', 'Nissan', 'BMW',
                    'Mercedes', 'Audi', 'Volkswagen', 'VW', 'Hyundai', 'Kia', 'Mazda',
                    'Subaru', 'Jeep', 'Dodge', 'Ram', 'GMC', 'Chrysler', 'Buick',
                    'Cadillac', 'Lincoln', 'Lexus', 'Acura', 'Infiniti', 'Volvo',
                    'Tesla', 'Porsche', 'Land Rover', 'Jaguar'
                ]) + r')'
            ],
            'context': ['make', 'manufacturer'],
            'required': True
        },
        'vehicle_model': {
            'patterns': [
                r'(?:Model)[:\s]+(\w+(?:\s+\w+)?)',
            ],
            'context': ['model'],
            'required': True
        },
        'vehicle_mileage': {
            'patterns': [
                r'(?:Mileage|Odometer|Miles)[:\s]+(\d{1,3}(?:,\d{3})*|\d+)',
                r'(\d{1,3}(?:,\d{3})*)\s*(?:miles|mi)'
            ],
            'context': ['mileage', 'odometer', 'miles'],
            'required': True
        },
        
        # Financial information
        'cash_price': {
            'patterns': [
                r'(?:Cash Price|Sale Price|Vehicle Price)[:\s]*(' + CURRENCY_PATTERN + r')',
                r'(?:Total Cash Price)[:\s]*(' + CURRENCY_PATTERN + r')'
            ],
            'context': ['cash price', 'sale price', 'vehicle price'],
            'required': True,
            'normalizer': normalize_currency
        },
        'down_payment': {
            'patterns': [
                r'(?:Down Payment|Downpayment|Cash Down)[:\s]*(' + CURRENCY_PATTERN + r')',
            ],
            'context': ['down payment', 'cash down', 'deposit'],
            'required': False,
            'normalizer': normalize_currency
        },
        'trade_in': {
            'patterns': [
                r'(?:Trade[-\s]?In|Trade Allowance)[:\s]*(' + CURRENCY_PATTERN + r')',
            ],
            'context': ['trade', 'trade-in', 'allowance'],
            'required': False,
            'normalizer': normalize_currency
        },
        'total_amount': {
            'patterns': [
                r'(?:Total|Amount Due|Balance Due|Total Due)[:\s]*(' + CURRENCY_PATTERN + r')',
                r'(?:Grand Total)[:\s]*(' + CURRENCY_PATTERN + r')'
            ],
            'context': ['total', 'amount due', 'balance'],
            'required': True,
            'normalizer': normalize_currency
        },
        'sales_tax': {
            'patterns': [
                r'(?:Sales Tax|Tax)[:\s]*(' + CURRENCY_PATTERN + r')',
            ],
            'context': ['sales tax', 'tax'],
            'required': False,
            'normalizer': normalize_currency
        },
        
        # Dates
        'contract_date': {
            'patterns': [
                r'(?:Date|Contract Date|Sale Date)[:\s]*(' + DATE_PATTERN + r')',
            ],
            'context': ['date', 'contract date'],
            'required': True,
            'validator': validate_date
        },
        
        # Dealer information
        'dealer_name': {
            'patterns': [
                r'(?:Dealer|Dealership|Seller)[:\s]+([A-Za-z\s&\']+?)(?:\n|,|$)',
            ],
            'context': ['dealer', 'dealership', 'seller'],
            'required': False
        },
        'salesperson': {
            'patterns': [
                r'(?:Salesperson|Sales Rep|Sales Associate)[:\s]+([A-Za-z\s]+?)(?:\n|,|$)',
            ],
            'context': ['salesperson', 'sales rep'],
            'required': False
        }
    }
    
    def __init__(self):
        self.extracted_fields: Dict[str, ExtractedField] = {}
    
    def extract_all(self, text: str) -> Dict[str, Any]:
        """
        Extract all fields from OCR text.
        
        Args:
            text: OCR extracted text
            
        Returns:
            Dictionary with all extracted fields organized by category
        """
        results = {
            'buyer_info': {},
            'vehicle_info': {},
            'financial': {},
            'dates': {},
            'dealer_info': {},
            'raw_extractions': {},
            'missing_required': []
        }
        
        # Extract each field
        for field_name, rules in self.FIELD_RULES.items():
            value = self._extract_field(text, rules)
            
            if value:
                # Normalize if normalizer exists
                normalized = value
                if 'normalizer' in rules and rules['normalizer']:
                    normalized = rules['normalizer'](value) or value
                
                # Validate if validator exists
                valid = True
                if 'validator' in rules and rules['validator']:
                    valid = rules['validator'](value)
                
                field = ExtractedField(
                    name=field_name,
                    value=value,
                    normalized=normalized,
                    confidence=0.8,  # Default confidence
                    valid=valid
                )
                
                self.extracted_fields[field_name] = field
                
                # Categorize
                if field_name.startswith('buyer_'):
                    results['buyer_info'][field_name.replace('buyer_', '')] = normalized
                elif field_name.startswith('vehicle_'):
                    results['vehicle_info'][field_name.replace('vehicle_', '')] = normalized
                elif field_name in ['cash_price', 'down_payment', 'trade_in', 'total_amount', 'sales_tax']:
                    results['financial'][field_name] = normalized
                elif field_name.endswith('_date'):
                    results['dates'][field_name] = normalized
                elif field_name.startswith('dealer_') or field_name == 'salesperson':
                    results['dealer_info'][field_name.replace('dealer_', '')] = normalized
                
                results['raw_extractions'][field_name] = {
                    'value': value,
                    'normalized': normalized,
                    'valid': valid
                }
            
            elif rules.get('required'):
                results['missing_required'].append(field_name)
        
        return results
    
    def _extract_field(self, text: str, rules: Dict) -> Optional[str]:
        """Extract a single field using rules"""
        
        # Try each pattern
        for pattern in rules['patterns']:
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                # Return first capturing group if exists, otherwise full match
                return match.group(1) if match.lastindex else match.group(0)
        
        return None
    
    def get_summary(self) -> Dict[str, Any]:
        """Get extraction summary"""
        total = len(self.FIELD_RULES)
        extracted = len(self.extracted_fields)
        valid = sum(1 for f in self.extracted_fields.values() if f.valid)
        
        return {
            'total_fields': total,
            'extracted': extracted,
            'valid': valid,
            'missing': total - extracted,
            'extraction_rate': extracted / total if total > 0 else 0,
            'validity_rate': valid / extracted if extracted > 0 else 0
        }


def extract_car_contract_fields(text: str) -> Dict[str, Any]:
    """
    Convenience function to extract all car contract fields.
    
    Args:
        text: OCR extracted text
        
    Returns:
        Dictionary with extracted and categorized fields
    """
    extractor = CarContractFieldExtractor()
    return extractor.extract_all(text)
